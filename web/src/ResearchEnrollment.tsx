import { useEffect, useRef, useState } from "react";
import { useAction, useMutation, useQuery } from "convex/react";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  analyzeFaceFrame,
  getPoseTargets,
  loadFaceLandmarker,
  scaleRangeForPose,
  type FaceGuidanceResult,
  type PoseTarget,
} from "./faceGuidance";

const JPEG_QUALITY = 0.96;
const MAX_UPLOAD_FRAMES = 32;
const FRAMES_PER_STEP = 5;
const RESERVED_PER_STEP = 4;
const MIN_PER_STEP = 3;
const MIN_CAPTURE_GAP_MS = 420;
const NEUTRAL_SAMPLE_COUNT = 12;
const EMA_ALPHA = 0.18;

type ResearchBucket = "frontal" | "left_34" | "left" | "right_34" | "right" | "vertical" | "down";

type ResearchStep = PoseTarget & {
  id: string;
  uploadBucket: ResearchBucket;
  shortLabel: string;
  symbol: string;
};

const POSE_TARGETS = Object.fromEntries(getPoseTargets().map((target) => [target.bucket, target])) as Record<string, PoseTarget>;
const RESEARCH_STEPS: ResearchStep[] = [
  { ...POSE_TARGETS.frontal, id: "frontal", uploadBucket: "frontal", shortLabel: "Straight", symbol: "◎", title: "Look straight", instruction: "Face the camera and hold still" },
  { ...POSE_TARGETS.left_34, id: "left-34", uploadBucket: "left_34", shortLabel: "Partial left", symbol: "↙", title: "Turn partly left", instruction: "Turn halfway toward your left shoulder" },
  { ...POSE_TARGETS.left, id: "left", uploadBucket: "left", shortLabel: "Full left", symbol: "←", title: "Turn fully left", instruction: "Show a deeper left profile while keeping both eyes visible if possible" },
  { ...POSE_TARGETS.right_34, id: "right-34", uploadBucket: "right_34", shortLabel: "Partial right", symbol: "↘", title: "Turn partly right", instruction: "Turn halfway toward your right shoulder" },
  { ...POSE_TARGETS.right, id: "right", uploadBucket: "right", shortLabel: "Full right", symbol: "→", title: "Turn fully right", instruction: "Show a deeper right profile while keeping both eyes visible if possible" },
  { ...POSE_TARGETS.up, id: "up", uploadBucket: "vertical", shortLabel: "Chin up", symbol: "↑", title: "Lift your chin", instruction: "Look slightly upward without leaning away" },
  { ...POSE_TARGETS.down, id: "down", uploadBucket: "down", shortLabel: "Chin down", symbol: "↓", title: "Lower your chin", instruction: "Look slightly downward while keeping your face in the frame" },
];

type ResearchGuidance = {
  poseBucket: ResearchBucket;
  yaw: number;
  pitch: number;
  roll: number;
  relativeYaw: number;
  relativePitch: number;
  relativeRoll: number;
  centerOffset: number;
  scale: number;
  brightnessMean: number;
  brightnessStd: number;
  blurScore: number;
  stability: number;
  faceCount: number;
  guideOk: boolean;
  holdProgress: number;
  neutralCalibrated: boolean;
  captureEligible: boolean;
  poseTrusted: boolean;
  phase: string;
  sequenceProgress: number;
  qualityScore: number;
};

type Candidate = {
  blob: Blob;
  stepId: string;
  bucket: ResearchBucket;
  timestampMs: number;
  score: number;
  guidance: ResearchGuidance;
};

type UploadPlan = {
  uploads: Array<{ objectKey: string; url: string; contentType: string }>;
};

function clamp(value: number, low: number, high: number) {
  return Math.min(high, Math.max(low, value));
}

function median(values: number[]): number {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function qualityScore(result: FaceGuidanceResult): number {
  const light = 1 - Math.min(1, Math.abs(result.brightnessMean - 135) / 100);
  const contrast = clamp((result.brightnessStd - 18) / 35, 0, 1);
  const sharpness = clamp((result.blurScore - 28) / 140, 0, 1);
  const stability = clamp(1 - result.stability / 0.018, 0, 1);
  const center = clamp(1 - result.centerOffset / 0.25, 0, 1);
  return light * 0.2 + contrast * 0.12 + sharpness * 0.28 + stability * 0.25 + center * 0.15;
}

function poseMatchesBucket(bucket: ResearchBucket, yaw: number, pitch: number, roll: number): boolean {
  if (Math.abs(roll) > 20) return false;
  if (bucket === "frontal") return Math.abs(yaw) <= 14 && Math.abs(pitch) <= 16;
  if (bucket === "left_34") return yaw >= -36 && yaw <= -12 && Math.abs(pitch) <= 22;
  if (bucket === "left") return yaw <= -32 && Math.abs(pitch) <= 24;
  if (bucket === "right_34") return yaw >= 12 && yaw <= 36 && Math.abs(pitch) <= 22;
  if (bucket === "right") return yaw >= 32 && Math.abs(pitch) <= 24;
  if (bucket === "vertical") return pitch >= 14 && Math.abs(yaw) <= 24;
  return pitch <= -14 && Math.abs(yaw) <= 24;
}

function countForStep(candidates: Candidate[], stepId: string): number {
  return candidates.filter((candidate) => candidate.stepId === stepId).length;
}

function hasMinimumCoverage(candidates: Candidate[]): boolean {
  return RESEARCH_STEPS.every((step) => countForStep(candidates, step.id) >= MIN_PER_STEP);
}

function selectUploadCandidates(candidates: Candidate[]): Candidate[] {
  const selected = new Set<Candidate>();
  for (const step of RESEARCH_STEPS) {
    candidates
      .filter((candidate) => candidate.stepId === step.id)
      .sort((a, b) => b.score - a.score)
      .slice(0, RESERVED_PER_STEP)
      .forEach((candidate) => selected.add(candidate));
  }
  for (const candidate of [...candidates].sort((a, b) => b.score - a.score)) {
    if (selected.size >= MAX_UPLOAD_FRAMES) break;
    selected.add(candidate);
  }
  return [...selected]
    .slice(0, MAX_UPLOAD_FRAMES)
    .sort((a, b) => a.timestampMs - b.timestampMs);
}

async function sha256Hex(blob: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
}

function mapCoverPoint(
  point: { x: number; y: number },
  video: HTMLVideoElement | null,
  container: HTMLElement | null,
): { x: number; y: number } {
  if (!video || !container || !video.videoWidth || !video.videoHeight || !container.clientWidth || !container.clientHeight) {
    return point;
  }
  const videoAspect = video.videoWidth / video.videoHeight;
  const containerAspect = container.clientWidth / container.clientHeight;
  if (videoAspect > containerAspect) {
    const renderedWidth = container.clientHeight * videoAspect;
    const cropX = (renderedWidth - container.clientWidth) / 2;
    return { x: (point.x * renderedWidth - cropX) / container.clientWidth, y: point.y };
  }
  const renderedHeight = container.clientWidth / videoAspect;
  const cropY = (renderedHeight - container.clientHeight) / 2;
  return { x: point.x, y: (point.y * renderedHeight - cropY) / container.clientHeight };
}

function drawTrackerOverlay(
  canvas: HTMLCanvasElement,
  result: FaceGuidanceResult,
  video: HTMLVideoElement,
  container: HTMLElement,
  captured: boolean,
) {
  const width = Math.max(1, canvas.clientWidth);
  const height = Math.max(1, canvas.clientHeight);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, width, height);
  context.lineJoin = "round";
  context.lineCap = "round";
  context.setLineDash([2, 4]);
  context.lineWidth = captured ? 0.6 : 0.42;
  context.strokeStyle = captured ? "rgba(100,242,140,.42)" : "rgba(120,199,255,.28)";
  context.beginPath();
  for (const path of result.meshPaths) {
    if (!path.points.length) continue;
    const first = mapCoverPoint(path.points[0], video, container);
    context.moveTo(first.x * width, first.y * height);
    for (let index = 1; index < path.points.length; index += 1) {
      const point = mapCoverPoint(path.points[index], video, container);
      context.lineTo(point.x * width, point.y * height);
    }
  }
  context.stroke();
  context.setLineDash([]);
  for (const point of result.livePoints) {
    const mapped = mapCoverPoint(point, video, container);
    context.beginPath();
    context.arc(mapped.x * width, mapped.y * height, point.emphasis === "anchor" ? 1.7 : 0.85, 0, Math.PI * 2);
    context.fillStyle = point.emphasis === "anchor"
      ? (captured ? "#dfffe6" : "#fff")
      : (captured ? "rgba(100,242,140,.68)" : "rgba(120,199,255,.5)");
    context.fill();
    if (point.emphasis === "anchor") {
      context.lineWidth = 0.9;
      context.strokeStyle = captured ? "rgba(100,242,140,.95)" : "rgba(120,199,255,.85)";
      context.stroke();
    }
  }
}

function guidanceCopy(
  capturing: boolean,
  guidance: FaceGuidanceResult | null,
  step: ResearchStep,
  neutralSamples: number,
  neutralReady: boolean,
  advancing: boolean,
): { primary: string; secondary: string } {
  if (!capturing) return { primary: "Research tracker ready", secondary: "Seven guided poses · multiple frames per pose" };
  if (!neutralReady) {
    return {
      primary: neutralSamples ? "Hold straight for calibration" : "Look straight at the camera",
      secondary: `Step 1 of ${RESEARCH_STEPS.length} · calibration ${neutralSamples}/${NEUTRAL_SAMPLE_COUNT}`,
    };
  }
  if (advancing) return { primary: `${step.title} captured`, secondary: "Moving to the next pose" };
  if (!guidance) return { primary: "Loading face tracker", secondary: step.instruction };
  if (!guidance.guideOk) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    if (guidance.scale > 0 && guidance.scale < scaleRange[0]) return { primary: "Move closer", secondary: step.instruction };
    if (guidance.scale > scaleRange[1]) return { primary: "Move back", secondary: step.instruction };
  }
  return { primary: guidance.prompt.replace(/\.$/, ""), secondary: step.instruction };
}

export default function ResearchEnrollment() {
  const createSession = useMutation(api.researchEnrollment.createSession);
  const createUploadUrls = useAction(api.researchR2.createFrameUploadUrls);
  const markFramesUploaded = useMutation(api.researchEnrollment.markFramesUploaded);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cameraRef = useRef<HTMLElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const landmarkerRef = useRef<Awaited<ReturnType<typeof loadFaceLandmarker>> | null>(null);
  const previousLandmarksRef = useRef<any[] | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);
  const candidatesRef = useRef<Candidate[]>([]);
  const neutralSamplesRef = useRef<Array<{ yaw: number; pitch: number; roll: number }>>([]);
  const neutralRef = useRef<{ yaw: number; pitch: number; roll: number } | null>(null);
  const smoothedRef = useRef<{ yaw: number; pitch: number; roll: number } | null>(null);
  const lastCaptureAtRef = useRef(-999999);
  const captureBusyRef = useRef(false);
  const capturingRef = useRef(false);
  const uploadingRef = useRef(false);
  const currentStepIndexRef = useRef(0);
  const advancingRef = useRef(false);
  const advanceTimeoutRef = useRef<number | null>(null);
  const captureFlashTimeoutRef = useRef<number | null>(null);

  const [participantLabel, setParticipantLabel] = useState("");
  const [cameraReady, setCameraReady] = useState(false);
  const [trackerReady, setTrackerReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [currentStepIndex, setCurrentStepIndex] = useState(0);
  const [stepFrameCount, setStepFrameCount] = useState(0);
  const [candidateCount, setCandidateCount] = useState(0);
  const [neutralSampleCount, setNeutralSampleCount] = useState(0);
  const [guidance, setGuidance] = useState<FaceGuidanceResult | null>(null);
  const [advancing, setAdvancing] = useState(false);
  const [captureFlash, setCaptureFlash] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<Id<"researchEnrollmentSessions"> | null>(null);

  const session = useQuery(api.researchEnrollment.getSession, sessionId ? { sessionId } : "skip");
  const benchmark = useQuery(api.researchEnrollment.getBenchmark, sessionId ? { sessionId } : "skip");
  const currentStep = RESEARCH_STEPS[Math.min(currentStepIndex, RESEARCH_STEPS.length - 1)];
  const copy = guidanceCopy(capturing, guidance, currentStep, neutralSampleCount, Boolean(neutralRef.current), advancing);
  const captureTone = uploading
    ? "busy"
    : capturing && guidance
      ? (guidance.ok ? "ready" : "adjust")
      : trackerReady
        ? "ready"
        : "idle";

  useEffect(() => {
    let canceled = false;
    async function initialize() {
      try {
        const [stream, landmarker] = await Promise.all([
          navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user", width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30, max: 30 } },
            audio: false,
          }),
          loadFaceLandmarker(),
        ]);
        if (canceled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        landmarkerRef.current = landmarker;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setCameraReady(true);
        setTrackerReady(true);
      } catch (exc) {
        setError(exc instanceof Error ? exc.message : "Camera or face tracker could not start");
      }
    }
    void initialize();
    return () => {
      canceled = true;
      capturingRef.current = false;
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      if (advanceTimeoutRef.current !== null) window.clearTimeout(advanceTimeoutRef.current);
      if (captureFlashTimeoutRef.current !== null) window.clearTimeout(captureFlashTimeoutRef.current);
      const stream = videoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  function resetCaptureState() {
    candidatesRef.current = [];
    neutralSamplesRef.current = [];
    neutralRef.current = null;
    smoothedRef.current = null;
    previousLandmarksRef.current = null;
    stableSinceRef.current = null;
    lastCaptureAtRef.current = -999999;
    currentStepIndexRef.current = 0;
    advancingRef.current = false;
    if (advanceTimeoutRef.current !== null) window.clearTimeout(advanceTimeoutRef.current);
    advanceTimeoutRef.current = null;
    if (captureFlashTimeoutRef.current !== null) window.clearTimeout(captureFlashTimeoutRef.current);
    captureFlashTimeoutRef.current = null;
    setCurrentStepIndex(0);
    setStepFrameCount(0);
    setCandidateCount(0);
    setNeutralSampleCount(0);
    setGuidance(null);
    setAdvancing(false);
    setCaptureFlash(false);
    setSessionId(null);
    setError(null);
  }

  function startScan() {
    if (!cameraReady || !trackerReady || capturingRef.current || uploadingRef.current || !participantLabel.trim()) return;
    resetCaptureState();
    startedAtRef.current = performance.now();
    capturingRef.current = true;
    setCapturing(true);
    rafRef.current = requestAnimationFrame(scanLoop);
  }

  function stopScanLoop() {
    capturingRef.current = false;
    setCapturing(false);
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
  }

  function scheduleNextStep(stepIndex: number) {
    if (advancingRef.current) return;
    advancingRef.current = true;
    setAdvancing(true);
    advanceTimeoutRef.current = window.setTimeout(() => {
      const nextIndex = stepIndex + 1;
      if (nextIndex >= RESEARCH_STEPS.length) {
        stopScanLoop();
        const selected = selectUploadCandidates(candidatesRef.current);
        if (!hasMinimumCoverage(selected)) {
          setAdvancing(false);
          setError("Not enough usable frames were captured for every pose. Improve lighting and repeat the guided scan.");
          return;
        }
        void uploadResearchScan(selected);
        return;
      }
      currentStepIndexRef.current = nextIndex;
      previousLandmarksRef.current = null;
      stableSinceRef.current = null;
      smoothedRef.current = null;
      lastCaptureAtRef.current = -999999;
      setCurrentStepIndex(nextIndex);
      setStepFrameCount(countForStep(candidatesRef.current, RESEARCH_STEPS[nextIndex].id));
      advancingRef.current = false;
      setAdvancing(false);
    }, 650);
  }

  async function captureCandidate(
    result: FaceGuidanceResult,
    step: ResearchStep,
    stepIndex: number,
    relative: { yaw: number; pitch: number; roll: number },
    elapsed: number,
    score: number,
  ) {
    if (captureBusyRef.current || advancingRef.current) return;
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    captureBusyRef.current = true;
    try {
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const context = canvas.getContext("2d");
      if (!context) return;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
      if (!blob || currentStepIndexRef.current !== stepIndex || advancingRef.current) return;
      const poseTrusted = poseMatchesBucket(step.uploadBucket, relative.yaw, relative.pitch, relative.roll);
      if (!poseTrusted) return;
      const existingStepCount = countForStep(candidatesRef.current, step.id);
      const guidanceMetadata: ResearchGuidance = {
        poseBucket: step.uploadBucket,
        yaw: result.yaw,
        pitch: result.pitch,
        roll: result.roll,
        relativeYaw: relative.yaw,
        relativePitch: relative.pitch,
        relativeRoll: relative.roll,
        centerOffset: result.centerOffset,
        scale: result.scale,
        brightnessMean: result.brightnessMean,
        brightnessStd: result.brightnessStd,
        blurScore: result.blurScore,
        stability: result.stability,
        faceCount: result.faceCount,
        guideOk: result.guideOk,
        holdProgress: result.holdProgress,
        neutralCalibrated: true,
        captureEligible: true,
        poseTrusted: true,
        phase: step.id,
        sequenceProgress: clamp((stepIndex + (existingStepCount + 1) / FRAMES_PER_STEP) / RESEARCH_STEPS.length, 0, 1),
        qualityScore: score,
      };
      candidatesRef.current.push({
        blob,
        stepId: step.id,
        bucket: step.uploadBucket,
        timestampMs: Math.round(elapsed),
        score,
        guidance: guidanceMetadata,
      });
      lastCaptureAtRef.current = elapsed;
      const nextStepCount = countForStep(candidatesRef.current, step.id);
      setStepFrameCount(nextStepCount);
      setCandidateCount(candidatesRef.current.length);
      setCaptureFlash(true);
      if (captureFlashTimeoutRef.current !== null) window.clearTimeout(captureFlashTimeoutRef.current);
      captureFlashTimeoutRef.current = window.setTimeout(() => setCaptureFlash(false), 280);
      if (nextStepCount >= FRAMES_PER_STEP) scheduleNextStep(stepIndex);
    } finally {
      captureBusyRef.current = false;
    }
  }

  function scanLoop(now: number) {
    if (!capturingRef.current) return;
    const video = videoRef.current;
    const camera = cameraRef.current;
    const overlay = overlayCanvasRef.current;
    const landmarker = landmarkerRef.current;
    const stepIndex = currentStepIndexRef.current;
    const step = RESEARCH_STEPS[stepIndex];
    if (!video || !camera || !overlay || !landmarker || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      rafRef.current = requestAnimationFrame(scanLoop);
      return;
    }
    const elapsed = now - startedAtRef.current;
    const analysis = analyzeFaceFrame(
      landmarker,
      video,
      step,
      previousLandmarksRef.current,
      stableSinceRef.current,
      now,
    );
    previousLandmarksRef.current = analysis.landmarks;
    stableSinceRef.current = analysis.stableSince;
    const result = analysis.result;
    setGuidance(result);
    drawTrackerOverlay(overlay, result, video, camera, captureFlash);

    const baseQuality = (
      result.faceCount === 1
      && result.guideOk
      && result.brightnessMean >= 65
      && result.brightnessMean <= 215
      && result.brightnessStd >= 18
      && result.blurScore >= 28
    );

    if (!neutralRef.current) {
      if (stepIndex === 0 && baseQuality && result.stability <= 0.012 && Math.abs(result.yaw) <= 24 && Math.abs(result.pitch) <= 24) {
        neutralSamplesRef.current.push({ yaw: result.yaw, pitch: result.pitch, roll: result.roll });
        setNeutralSampleCount(neutralSamplesRef.current.length);
        if (neutralSamplesRef.current.length >= NEUTRAL_SAMPLE_COUNT) {
          neutralRef.current = {
            yaw: median(neutralSamplesRef.current.map((sample) => sample.yaw)),
            pitch: median(neutralSamplesRef.current.map((sample) => sample.pitch)),
            roll: median(neutralSamplesRef.current.map((sample) => sample.roll)),
          };
          previousLandmarksRef.current = null;
          stableSinceRef.current = null;
          smoothedRef.current = null;
        }
      }
      rafRef.current = requestAnimationFrame(scanLoop);
      return;
    }

    const neutral = neutralRef.current;
    const rawRelative = {
      yaw: result.yaw - neutral.yaw,
      pitch: result.pitch - neutral.pitch,
      roll: result.roll - neutral.roll,
    };
    const previousSmooth = smoothedRef.current ?? rawRelative;
    const relative = {
      yaw: previousSmooth.yaw + (rawRelative.yaw - previousSmooth.yaw) * EMA_ALPHA,
      pitch: previousSmooth.pitch + (rawRelative.pitch - previousSmooth.pitch) * EMA_ALPHA,
      roll: previousSmooth.roll + (rawRelative.roll - previousSmooth.roll) * EMA_ALPHA,
    };
    smoothedRef.current = relative;
    const score = qualityScore(result);
    const captureEligible = (
      result.ok
      && baseQuality
      && result.stability <= 0.012
      && poseMatchesBucket(step.uploadBucket, relative.yaw, relative.pitch, relative.roll)
      && elapsed - lastCaptureAtRef.current >= MIN_CAPTURE_GAP_MS
      && score >= 0.46
    );
    if (captureEligible) void captureCandidate(result, step, stepIndex, relative, elapsed, score);
    rafRef.current = requestAnimationFrame(scanLoop);
  }

  async function uploadResearchScan(candidates: Candidate[]) {
    uploadingRef.current = true;
    setUploading(true);
    setAdvancing(false);
    try {
      const created = await createSession({
        participantLabel: participantLabel.trim(),
        sourceName: "Research phone guided multi-frame scan",
        deviceLabel: navigator.userAgent.slice(0, 120),
        targetCount: candidates.length,
      });
      setSessionId(created);
      const plan = await createUploadUrls({
        sessionId: created,
        frames: candidates.map((candidate) => ({
          contentType: candidate.blob.type || "image/jpeg",
          poseBucket: candidate.bucket,
          timestampMs: candidate.timestampMs,
          guidance: candidate.guidance,
        })),
      }) as UploadPlan;
      const manifests = await Promise.all(plan.uploads.map(async (upload, index) => {
        const candidate = candidates[index];
        const [response, sha256] = await Promise.all([
          fetch(upload.url, {
            method: "PUT",
            headers: { "Content-Type": upload.contentType },
            body: candidate.blob,
          }),
          sha256Hex(candidate.blob),
        ]);
        if (!response.ok) throw new Error(`Upload failed for research frame ${index + 1}`);
        return { objectKey: upload.objectKey, sizeBytes: candidate.blob.size, sha256 };
      }));
      await markFramesUploaded({ sessionId: created, frames: manifests });
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "Research scan upload failed");
    } finally {
      uploadingRef.current = false;
      setUploading(false);
    }
  }

  function restart() {
    stopScanLoop();
    resetCaptureState();
  }

  function downloadBenchmark() {
    if (!benchmark?.reportJson || !sessionId) return;
    const blob = new Blob([benchmark.reportJson], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `research-enrollment-${sessionId}.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  const status = session?.status ?? null;

  return (
    <main className="student-shell research-guided-shell">
      <section className={`phone-camera ${captureTone}`} ref={cameraRef}>
        <video ref={videoRef} className="student-video" muted playsInline />
        <div className="camera-scrim" />
        <div className="phone-topbar">
          <span>SmartCampus</span>
          <strong>{participantLabel.trim() || "Research benchmark"}</strong>
        </div>
        <div className="research-mode-label">Research only · does not replace enrollment</div>
        <div className={`capture-frame ${captureFlash ? "captured" : ""}`} aria-hidden="true">
          <span /><span /><span /><span />
        </div>
        {captureFlash ? <div className="capture-flash" /> : null}
        <canvas className="tracker-overlay" aria-hidden="true" ref={overlayCanvasRef} />

        <div className={capturing ? "student-guidance active research-guidance" : "student-guidance idle research-guidance"}>
          {capturing ? (
            <>
              <div className="research-step-dots" aria-hidden="true">
                {RESEARCH_STEPS.map((step, index) => (
                  <i key={step.id} className={index < currentStepIndex ? "done" : index === currentStepIndex ? "active" : ""} />
                ))}
              </div>
              <div className="pose-cue research-pose-cue"><i>{currentStep.symbol}</i></div>
              <div className="research-step-title">
                <b>Step {currentStepIndex + 1} of {RESEARCH_STEPS.length}</b>
                <span>{currentStep.title}</span>
              </div>
              <div className="research-frame-dots" aria-label={`${stepFrameCount} of ${FRAMES_PER_STEP} frames captured for this pose`}>
                {Array.from({ length: FRAMES_PER_STEP }, (_, index) => <i key={index} className={index < stepFrameCount ? "done" : ""} />)}
              </div>
            </>
          ) : null}
          <span className={guidance?.ok ? "ready" : "adjust"}>{copy.primary}</span>
          <small className="guidance-secondary">{copy.secondary}</small>
          {capturing && neutralRef.current ? <small className="research-total-count">{candidateCount} total research frames kept</small> : null}
        </div>

        {!capturing && !sessionId && !uploading ? (
          <div className="name-gate research-name-gate">
            <div>
              <span>Research label</span>
              <input
                value={participantLabel}
                onChange={(event) => setParticipantLabel(event.target.value)}
                placeholder="Participant or student ID"
                autoComplete="off"
                autoFocus
              />
              <p>Seven clear poses. The tracker captures five good frames at each pose, then uploads the best 28–32 frames for benchmark comparisons.</p>
              <button disabled={!participantLabel.trim() || !cameraReady || !trackerReady} onClick={startScan}>
                {!cameraReady || !trackerReady ? "Loading camera and tracker…" : "Start guided research scan"}
              </button>
            </div>
          </div>
        ) : null}

        {uploading ? (
          <div className="sweep-upload-overlay">
            <div className="upload-card research-upload-card">
              <strong>Uploading research frames</strong>
              <span>{Math.min(candidateCount, MAX_UPLOAD_FRAMES)} high-quality frames selected</span>
              <div className="research-upload-pulse" />
            </div>
          </div>
        ) : null}

        {error ? (
          <div className="sweep-error-overlay">
            <div className="error-card">
              <div className="error-icon">✕</div>
              <h2>Research scan failed</h2>
              <p>{error}</p>
              <button onClick={restart} className="error-btn">Try again</button>
            </div>
          </div>
        ) : null}

        {sessionId && status && !uploading ? (
          <div className="research-result-overlay">
            <div className={`research-result-card ${status}`}>
              <div className="research-result-icon">{status === "failed" ? "✕" : status === "completed" ? "✓" : "…"}</div>
              <h2>{status === "completed" ? "Benchmark ready" : status === "failed" ? "Benchmark failed" : "Research scan uploaded"}</h2>
              <p>
                {status === "completed" && session?.benchmark
                  ? `${session.benchmark.strategyCount} enrollment strategies generated from ${session.benchmark.frameCount} accepted frames.`
                  : session?.error ?? session?.latestRejectionReason ?? "The shared Jetson face pipeline is processing the isolated research dataset."}
              </p>
              {status === "completed" ? (
                <button type="button" onClick={downloadBenchmark} disabled={!benchmark?.reportJson}>Download benchmark JSON</button>
              ) : null}
              {status === "failed" ? <button type="button" onClick={restart}>Try again</button> : null}
            </div>
          </div>
        ) : null}
      </section>
    </main>
  );
}
