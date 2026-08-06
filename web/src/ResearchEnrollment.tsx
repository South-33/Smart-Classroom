import { useEffect, useMemo, useRef, useState } from "react";
import { useAction, useMutation, useQuery } from "convex/react";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  analyzeFaceFrame,
  getPoseTargets,
  loadFaceLandmarker,
  type FaceGuidanceResult,
} from "./faceGuidance";

const JPEG_QUALITY = 0.96;
const MAX_UPLOAD_FRAMES = 32;
const MAX_CANDIDATE_POOL = 64;
const MIN_UPLOAD_FRAMES = 16;
const MIN_CAPTURE_GAP_MS = 260;
const POSE_HOLD_MS = 350;
const EMA_ALPHA = 0.18;

const PHASES = [
  { id: "calibrate", seconds: 3.5, prompt: "Look forward and hold still for calibration" },
  { id: "left", seconds: 5.0, prompt: "Slowly turn your head left" },
  { id: "cross-right", seconds: 8.0, prompt: "Move smoothly through center to the right" },
  { id: "center", seconds: 2.5, prompt: "Return to center" },
  { id: "vertical", seconds: 6.0, prompt: "Look slightly up, then slightly down" },
  { id: "circle", seconds: 7.0, prompt: "Make slow circular head movements" },
  { id: "finish", seconds: 3.0, prompt: "Finish facing forward and hold still" },
] as const;

const TOTAL_SEQUENCE_MS = PHASES.reduce((sum, phase) => sum + phase.seconds * 1000, 0);
const FRONTAL_TARGET = getPoseTargets().find((target) => target.bucket === "frontal") ?? getPoseTargets()[0];

type ResearchBucket = "frontal" | "left_34" | "left" | "right_34" | "right" | "vertical" | "down";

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
  bucket: ResearchBucket;
  cell: string;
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

function phaseAt(elapsedMs: number) {
  let cursor = 0;
  for (const phase of PHASES) {
    const end = cursor + phase.seconds * 1000;
    if (elapsedMs < end) return { ...phase, startMs: cursor, endMs: end };
    cursor = end;
  }
  return { ...PHASES[PHASES.length - 1], startMs: TOTAL_SEQUENCE_MS - 3000, endMs: TOTAL_SEQUENCE_MS };
}

function classifyPose(yaw: number, pitch: number, previous: ResearchBucket | null): ResearchBucket {
  const verticalEnter = previous === "vertical" ? 10 : 14;
  const downEnter = previous === "down" ? -10 : -14;
  if (Math.abs(yaw) <= 26 && pitch >= verticalEnter) return "vertical";
  if (Math.abs(yaw) <= 26 && pitch <= downEnter) return "down";
  if (previous === "left" && yaw <= -30) return "left";
  if (previous === "right" && yaw >= 30) return "right";
  if (previous === "left_34" && yaw <= -10 && yaw > -38) return "left_34";
  if (previous === "right_34" && yaw >= 10 && yaw < 38) return "right_34";
  if (yaw <= -36) return "left";
  if (yaw <= -12) return "left_34";
  if (yaw >= 36) return "right";
  if (yaw >= 12) return "right_34";
  return "frontal";
}

function poseCell(bucket: ResearchBucket, yaw: number, pitch: number): string {
  const yawCell = Math.round(yaw / 10);
  const pitchCell = Math.round(pitch / 10);
  return `${bucket}:${yawCell}:${pitchCell}`;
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

function qualityScore(result: FaceGuidanceResult): number {
  const light = 1 - Math.min(1, Math.abs(result.brightnessMean - 135) / 100);
  const contrast = clamp((result.brightnessStd - 18) / 35, 0, 1);
  const sharpness = clamp((result.blurScore - 28) / 140, 0, 1);
  const stability = clamp(1 - result.stability / 0.018, 0, 1);
  const center = clamp(1 - result.centerOffset / 0.25, 0, 1);
  return light * 0.2 + contrast * 0.12 + sharpness * 0.28 + stability * 0.25 + center * 0.15;
}

async function sha256Hex(blob: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
}

function coverageOf(candidates: Candidate[]) {
  const counts = new Map<ResearchBucket, number>();
  for (const candidate of candidates) counts.set(candidate.bucket, (counts.get(candidate.bucket) ?? 0) + 1);
  return counts;
}

function hasMinimumCoverage(candidates: Candidate[]) {
  const coverage = coverageOf(candidates);
  return (
    candidates.length >= MIN_UPLOAD_FRAMES
    && (coverage.get("frontal") ?? 0) >= 2
    && ((coverage.get("left") ?? 0) + (coverage.get("left_34") ?? 0)) >= 2
    && ((coverage.get("right") ?? 0) + (coverage.get("right_34") ?? 0)) >= 2
    && (coverage.get("vertical") ?? 0) >= 1
    && (coverage.get("down") ?? 0) >= 1
  );
}

function selectUploadCandidates(candidates: Candidate[]): Candidate[] {
  const byCell = new Map<string, Candidate[]>();
  for (const candidate of candidates) {
    const cell = byCell.get(candidate.cell) ?? [];
    cell.push(candidate);
    cell.sort((a, b) => b.score - a.score);
    byCell.set(candidate.cell, cell.slice(0, 2));
  }
  const diverse = [...byCell.values()].flat();
  const reservedTargets: Record<ResearchBucket, number> = {
    frontal: 3,
    left_34: 2,
    left: 2,
    right_34: 2,
    right: 2,
    vertical: 2,
    down: 2,
  };
  const selected = new Set<Candidate>();
  for (const bucket of Object.keys(reservedTargets) as ResearchBucket[]) {
    const strongest = diverse
      .filter((candidate) => candidate.bucket === bucket)
      .sort((a, b) => b.score - a.score)
      .slice(0, reservedTargets[bucket]);
    strongest.forEach((candidate) => selected.add(candidate));
  }
  for (const candidate of [...diverse].sort((a, b) => b.score - a.score)) {
    if (selected.size >= MAX_UPLOAD_FRAMES) break;
    selected.add(candidate);
  }
  return [...selected]
    .slice(0, MAX_UPLOAD_FRAMES)
    .sort((a, b) => a.timestampMs - b.timestampMs);
}

function trimCandidatePool(candidates: Candidate[]): Candidate[] {
  if (candidates.length <= MAX_CANDIDATE_POOL) return candidates;
  const protectedCandidates = new Set<Candidate>();
  for (const bucket of ["frontal", "left_34", "left", "right_34", "right", "vertical", "down"] as ResearchBucket[]) {
    candidates
      .filter((candidate) => candidate.bucket === bucket)
      .sort((a, b) => b.score - a.score)
      .slice(0, 2)
      .forEach((candidate) => protectedCandidates.add(candidate));
  }
  for (const candidate of [...candidates].sort((a, b) => b.score - a.score)) {
    if (protectedCandidates.size >= MAX_CANDIDATE_POOL) break;
    protectedCandidates.add(candidate);
  }
  return [...protectedCandidates].sort((a, b) => a.timestampMs - b.timestampMs);
}

export default function ResearchEnrollment() {
  const createSession = useMutation(api.researchEnrollment.createSession);
  const createUploadUrls = useAction(api.researchR2.createFrameUploadUrls);
  const markFramesUploaded = useMutation(api.researchEnrollment.markFramesUploaded);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const landmarkerRef = useRef<Awaited<ReturnType<typeof loadFaceLandmarker>> | null>(null);
  const previousLandmarksRef = useRef<any[] | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);
  const candidatesRef = useRef<Candidate[]>([]);
  const neutralSamplesRef = useRef<Array<{ yaw: number; pitch: number; roll: number }>>([]);
  const neutralRef = useRef<{ yaw: number; pitch: number; roll: number } | null>(null);
  const smoothedRef = useRef<{ yaw: number; pitch: number; roll: number } | null>(null);
  const bucketRef = useRef<ResearchBucket | null>(null);
  const bucketSinceRef = useRef<number | null>(null);
  const lastCaptureAtRef = useRef(-999999);
  const captureBusyRef = useRef(false);
  const extendingRef = useRef(false);

  const [participantLabel, setParticipantLabel] = useState("");
  const [cameraReady, setCameraReady] = useState(false);
  const [trackerReady, setTrackerReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [prompt, setPrompt] = useState("Enter a research label to begin");
  const [detail, setDetail] = useState("This scan is isolated from active enrollment.");
  const [elapsedMs, setElapsedMs] = useState(0);
  const [candidateCount, setCandidateCount] = useState(0);
  const [currentBucket, setCurrentBucket] = useState<ResearchBucket>("frontal");
  const [error, setError] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<Id<"researchEnrollmentSessions"> | null>(null);
  const session = useQuery(
    api.researchEnrollment.getSession,
    sessionId ? { sessionId } : "skip",
  );
  const benchmark = useQuery(
    api.researchEnrollment.getBenchmark,
    sessionId ? { sessionId } : "skip",
  );

  const coverage = useMemo(() => coverageOf(candidatesRef.current), [candidateCount]);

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
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      const stream = videoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  function resetCaptureState() {
    candidatesRef.current = [];
    neutralSamplesRef.current = [];
    neutralRef.current = null;
    smoothedRef.current = null;
    bucketRef.current = null;
    bucketSinceRef.current = null;
    previousLandmarksRef.current = null;
    stableSinceRef.current = null;
    lastCaptureAtRef.current = -999999;
    extendingRef.current = false;
    setCandidateCount(0);
    setElapsedMs(0);
    setCurrentBucket("frontal");
    setSessionId(null);
    setError(null);
  }

  function startScan() {
    if (!cameraReady || !trackerReady || capturing || uploading || !participantLabel.trim()) return;
    resetCaptureState();
    startedAtRef.current = performance.now();
    setCapturing(true);
    setPrompt(PHASES[0].prompt);
    setDetail("Hold a neutral pose while the phone calibrates relative head movement.");
    rafRef.current = requestAnimationFrame(scanLoop);
  }

  async function captureCandidate(
    result: FaceGuidanceResult,
    bucket: ResearchBucket,
    smoothed: { yaw: number; pitch: number; roll: number },
    elapsed: number,
    phase: ReturnType<typeof phaseAt>,
    holdProgress: number,
    score: number,
    poseTrusted: boolean,
  ) {
    if (captureBusyRef.current) return;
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
      if (!blob) return;
      const neutral = neutralRef.current;
      if (!neutral) return;
      const guidance: ResearchGuidance = {
        poseBucket: bucket,
        yaw: result.yaw,
        pitch: result.pitch,
        roll: result.roll,
        relativeYaw: smoothed.yaw,
        relativePitch: smoothed.pitch,
        relativeRoll: smoothed.roll,
        centerOffset: result.centerOffset,
        scale: result.scale,
        brightnessMean: result.brightnessMean,
        brightnessStd: result.brightnessStd,
        blurScore: result.blurScore,
        stability: result.stability,
        faceCount: result.faceCount,
        guideOk: result.guideOk,
        holdProgress,
        neutralCalibrated: true,
        captureEligible: true,
        poseTrusted,
        phase: phase.id,
        sequenceProgress: clamp(elapsed / TOTAL_SEQUENCE_MS, 0, 1),
        qualityScore: score,
      };
      const candidate: Candidate = {
        blob,
        bucket,
        cell: poseCell(bucket, smoothed.yaw, smoothed.pitch),
        timestampMs: Math.round(elapsed),
        score,
        guidance,
      };
      const cellCandidates = candidatesRef.current.filter((item) => item.cell === candidate.cell);
      const shouldKeep = cellCandidates.length < 2 || score > Math.min(...cellCandidates.map((item) => item.score)) + 0.015;
      if (!shouldKeep) return;
      let next = [...candidatesRef.current, candidate];
      const sameCell = next.filter((item) => item.cell === candidate.cell).sort((a, b) => b.score - a.score);
      if (sameCell.length > 2) {
        const remove = new Set(sameCell.slice(2));
        next = next.filter((item) => !remove.has(item));
      }
      candidatesRef.current = trimCandidatePool(next);
      lastCaptureAtRef.current = elapsed;
      setCandidateCount(candidatesRef.current.length);
    } finally {
      captureBusyRef.current = false;
    }
  }

  function scanLoop(now: number) {
    const video = videoRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !landmarker || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      rafRef.current = requestAnimationFrame(scanLoop);
      return;
    }
    const elapsed = now - startedAtRef.current;
    const phase = phaseAt(elapsed);
    const analysis = analyzeFaceFrame(
      landmarker,
      video,
      FRONTAL_TARGET,
      previousLandmarksRef.current,
      stableSinceRef.current,
      now,
    );
    previousLandmarksRef.current = analysis.landmarks;
    stableSinceRef.current = analysis.stableSince;
    const result = analysis.result;
    setElapsedMs(elapsed);
    setPrompt(phase.prompt);

    const baseQuality = (
      result.faceCount === 1
      && result.guideOk
      && result.brightnessMean >= 65
      && result.brightnessMean <= 215
      && result.brightnessStd >= 18
      && result.blurScore >= 28
    );

    if (!neutralRef.current) {
      if (baseQuality && result.stability <= 0.012 && Math.abs(result.yaw) <= 24 && Math.abs(result.pitch) <= 24) {
        neutralSamplesRef.current.push({ yaw: result.yaw, pitch: result.pitch, roll: result.roll });
        if (neutralSamplesRef.current.length >= 12) {
          neutralRef.current = {
            yaw: median(neutralSamplesRef.current.map((sample) => sample.yaw)),
            pitch: median(neutralSamplesRef.current.map((sample) => sample.pitch)),
            roll: median(neutralSamplesRef.current.map((sample) => sample.roll)),
          };
          startedAtRef.current = now;
          setElapsedMs(0);
          setPrompt(PHASES[0].prompt);
          setDetail("Calibration locked. Move slowly; the sharpest diverse frames are kept automatically.");
        } else {
          setDetail(`Calibrating neutral pose ${neutralSamplesRef.current.length}/12`);
        }
      } else {
        setDetail("Keep one face centered, well lit, and still for calibration.");
      }
      rafRef.current = requestAnimationFrame(scanLoop);
      return;
    }

    const neutral = neutralRef.current;
    const relative = {
      yaw: result.yaw - neutral.yaw,
      pitch: result.pitch - neutral.pitch,
      roll: result.roll - neutral.roll,
    };
    const previousSmooth = smoothedRef.current ?? relative;
    const smoothed = {
      yaw: previousSmooth.yaw + (relative.yaw - previousSmooth.yaw) * EMA_ALPHA,
      pitch: previousSmooth.pitch + (relative.pitch - previousSmooth.pitch) * EMA_ALPHA,
      roll: previousSmooth.roll + (relative.roll - previousSmooth.roll) * EMA_ALPHA,
    };
    smoothedRef.current = smoothed;
    const bucket = classifyPose(smoothed.yaw, smoothed.pitch, bucketRef.current);
    if (bucket !== bucketRef.current) {
      bucketRef.current = bucket;
      bucketSinceRef.current = now;
    }
    const heldMs = now - (bucketSinceRef.current ?? now);
    const holdProgress = clamp(heldMs / POSE_HOLD_MS, 0, 1);
    setCurrentBucket(bucket);

    const score = qualityScore(result);
    const captureEligible = (
      baseQuality
      && result.stability <= 0.016
      && holdProgress >= 1
      && Math.abs(smoothed.roll) <= 22
      && elapsed - lastCaptureAtRef.current >= MIN_CAPTURE_GAP_MS
    );
    const poseTrusted = (
      captureEligible
      && result.stability <= 0.012
      && holdProgress >= 1
      && poseMatchesBucket(bucket, smoothed.yaw, smoothed.pitch, smoothed.roll)
    );
    if (captureEligible && score >= 0.46) {
      void captureCandidate(result, bucket, smoothed, elapsed, phase, holdProgress, score, poseTrusted);
    }

    const coverageNow = coverageOf(candidatesRef.current);
    setDetail(
      `Kept ${candidatesRef.current.length} frames · `
      + `F ${coverageNow.get("frontal") ?? 0} · `
      + `L ${(coverageNow.get("left") ?? 0) + (coverageNow.get("left_34") ?? 0)} · `
      + `R ${(coverageNow.get("right") ?? 0) + (coverageNow.get("right_34") ?? 0)} · `
      + `U ${coverageNow.get("vertical") ?? 0} · D ${coverageNow.get("down") ?? 0}`
    );

    if (elapsed >= TOTAL_SEQUENCE_MS) {
      const selected = selectUploadCandidates(candidatesRef.current);
      if (hasMinimumCoverage(selected)) {
        setCapturing(false);
        rafRef.current = null;
        void uploadResearchScan(selected);
        return;
      }
      extendingRef.current = true;
      setPrompt("Fill the missing angles slowly, then finish facing forward");
      if (elapsed >= TOTAL_SEQUENCE_MS + 15000) {
        setCapturing(false);
        rafRef.current = null;
        setError("The scan did not capture enough diverse, usable poses. Improve lighting and repeat the full sequence.");
        return;
      }
    }
    rafRef.current = requestAnimationFrame(scanLoop);
  }

  async function uploadResearchScan(candidates: Candidate[]) {
    setUploading(true);
    setPrompt("Uploading isolated research frames");
    setDetail("No production biometric template is being changed.");
    try {
      const created = await createSession({
        participantLabel: participantLabel.trim(),
        sourceName: "Research phone scan",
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
      setPrompt("Research scan uploaded");
      setDetail("The Jetson will generate the enrollment-side benchmark between live camera batches.");
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : "Research scan upload failed");
    } finally {
      setUploading(false);
    }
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

  const progress = clamp(elapsedMs / TOTAL_SEQUENCE_MS, 0, 1);
  const status = session?.status ?? null;

  return (
    <main className="research-shell">
      <section className="research-card">
        <header>
          <span className="research-badge">Temporary research mode</span>
          <h1>Continuous face-enrollment scan</h1>
          <p>Captures a pose-diverse research dataset without replacing active production enrollment.</p>
        </header>

        <div className="research-camera">
          <video ref={videoRef} muted playsInline />
          <div className="research-reticle" aria-hidden="true" />
          <div className="research-prompt">
            <strong>{prompt}</strong>
            <span>{detail}</span>
          </div>
          {capturing ? <div className="research-pose-chip">{currentBucket.replace("_", " ")}</div> : null}
        </div>

        <div className="research-progress" aria-hidden="true">
          <span style={{ width: `${progress * 100}%` }} />
        </div>

        {!capturing && !sessionId ? (
          <div className="research-controls">
            <label>
              Research label
              <input
                value={participantLabel}
                onChange={(event) => setParticipantLabel(event.target.value)}
                placeholder="Participant or student ID"
                disabled={uploading}
              />
            </label>
            <button onClick={startScan} disabled={!participantLabel.trim() || !cameraReady || !trackerReady || uploading}>
              {!cameraReady || !trackerReady ? "Loading camera and tracker…" : "Start continuous scan"}
            </button>
          </div>
        ) : null}

        <div className="research-metrics">
          <span><b>{candidateCount}</b> curated frames</span>
          <span><b>{coverage.get("frontal") ?? 0}</b> frontal</span>
          <span><b>{(coverage.get("left") ?? 0) + (coverage.get("left_34") ?? 0)}</b> left</span>
          <span><b>{(coverage.get("right") ?? 0) + (coverage.get("right_34") ?? 0)}</b> right</span>
        </div>

        {status ? (
          <div className={`research-status ${status}`}>
            <strong>{status.replaceAll("_", " ")}</strong>
            {status === "completed" && session?.benchmark
              ? (
                <>
                  <span>{session.benchmark.strategyCount} benchmark strategies generated from {session.benchmark.frameCount} accepted frames.</span>
                  <button type="button" onClick={downloadBenchmark} disabled={!benchmark?.reportJson}>
                    Download benchmark JSON
                  </button>
                </>
              )
              : <span>{session?.error ?? session?.latestRejectionReason ?? "Waiting for the shared Jetson face pipeline."}</span>}
          </div>
        ) : null}

        {error ? <div className="research-error">{error}</div> : null}

        <footer>
          Enrollment-side comparison only. Recognition improvement must be validated later against real doorway footage before any candidate is promoted.
        </footer>
      </section>
    </main>
  );
}
