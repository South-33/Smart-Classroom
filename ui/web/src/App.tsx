import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "@smartcampus/backend/api";
import type { Id } from "@smartcampus/backend/dataModel";
import {
  analyzeFaceFrame,
  scaleRangeForPose,
  getPoseTargets,
  loadFaceLandmarker,
  type FaceGuidanceResult,
  type PoseBucket,
  type PoseTarget,
} from "./faceGuidance";
import {
  isEnrollmentTerminal,
  isEnrollmentWaitingForWorker,
  userFacingEnrollmentRejection,
} from "./enrollment/domain";
import { requestCameraStream, waitForFirstCameraFrame } from "./enrollment/camera";
import { isSweepFrameStable } from "./enrollment/capturePolicy";
import { shouldAnalyzeMediaFrame } from "./enrollment/framePacing";

type EnrollmentSession = {
  session_id: string;
  status: string;
  latest_rejection_reason: string | null;
};

type HostedSessionStatus = {
  status: "created" | "uploading" | "uploaded" | "processing" | "completed" | "failed" | "canceled";
  frameCount: number;
  acceptedCount: number;
  targetCount: number;
  savedEmbeddingCount: number;
  latestRejectionReason?: string;
};

type SessionStateSetter = Dispatch<SetStateAction<EnrollmentSession | null>>;

type CapturedFrame = {
  blob: Blob;
  processingBlob: Blob;
  step: string;
  timestampMs: number;
  guidance?: FaceGuidanceResult;
};
type FrameGuidanceMetadata = {
  poseBucket?: string;
  yaw?: number;
  pitch?: number;
  roll?: number;
  centerOffset?: number;
  scale?: number;
  brightnessMean?: number;
  brightnessStd?: number;
  blurScore?: number;
  stability?: number;
  faceCount?: number;
  guideOk?: boolean;
  holdProgress?: number;
  captureEligible?: boolean;
  poseTrusted?: boolean;
};
type UploadProgress = {
  phase: "idle" | "creating" | "preparing" | "uploading" | "marking" | "uploaded" | "processing" | "completed" | "failed";
  message: string;
  current: number;
  total: number;
  detail?: string;
};
type EnrollmentUploadPlan = {
  uploads: Array<{
    objectKey: string;
    url: string;
    contentType: string;
    expiresIn: number;
    processing?: {
      objectKey: string;
      url: string;
      contentType: string;
      expiresIn: number;
      variant: string;
    };
  }>;
};
function browserCapability(): string {
  return `${crypto.randomUUID()}${crypto.randomUUID()}`;
}

function cleanEnvValue(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.trim().replace(/^['"]|['"]$/g, "").trim();
}

const CONVEX_URL = cleanEnvValue(import.meta.env.VITE_CONVEX_URL);
const convexClient = CONVEX_URL ? new ConvexReactClient(CONVEX_URL) : null;
const ENROLLMENT_JPEG_QUALITY = 0.96;
const ENROLLMENT_PROCESSING_MAX_SIDE = 720;
const ENROLLMENT_PROCESSING_JPEG_QUALITY = 0.96;
const ENROLLMENT_PROCESSING_VARIANT = "jpeg-max720-v1";
const POSE_TARGET_BY_BUCKET = Object.fromEntries(
  getPoseTargets().map((target) => [target.bucket, target]),
) as Record<PoseBucket, PoseTarget>;
const SWEEP_BUCKET_ORDER: PoseBucket[] = ["left", "left_34", "frontal", "right_34", "right", "up", "down"];
const TARGET_FRAME_COUNT = SWEEP_BUCKET_ORDER.length;
const SWEEP_MIN_BLUR_SCORE = 55;
const SWEEP_FINAL_SELECTION_GRACE_MS = 500;
const SWEEP_REPLACEMENT_SCORE_DELTA = 2_000_000;
type SweepPoseMatch = { bucket: PoseBucket; poseScore: number };

function uploadPoseBucket(bucket: PoseBucket): string {
  return bucket === "up" ? "vertical" : bucket;
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs = 30000): Promise<Response> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timeout);
  }
}

async function mapWithConcurrency<T, R>(
  items: T[],
  limit: number,
  task: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIndex = 0;
  async function worker() {
    while (true) {
      const index = nextIndex;
      nextIndex += 1;
      if (index >= items.length) return;
      results[index] = await task(items[index], index);
    }
  }
  const workerCount = Math.min(Math.max(1, limit), items.length);
  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  return results;
}

async function promiseWithTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  let timeout: number | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_resolve, reject) => {
        timeout = window.setTimeout(() => reject(new Error(`${label} timed out`)), timeoutMs);
      }),
    ]);
  } finally {
    if (timeout !== undefined) window.clearTimeout(timeout);
  }
}

function mapCoverPoint(
  point: { x: number; y: number },
  video: HTMLVideoElement | null,
  container: HTMLElement | null
): { x: number; y: number } {
  if (!video || !container || !video.videoWidth || !video.videoHeight || !container.clientWidth || !container.clientHeight) {
    return point;
  }
  const videoAspect = video.videoWidth / video.videoHeight;
  const containerAspect = container.clientWidth / container.clientHeight;
  if (videoAspect > containerAspect) {
    const renderedWidth = container.clientHeight * videoAspect;
    const cropX = (renderedWidth - container.clientWidth) / 2;
    return {
      x: (point.x * renderedWidth - cropX) / container.clientWidth,
      y: point.y,
    };
  }
  const renderedHeight = container.clientWidth / videoAspect;
  const cropY = (renderedHeight - container.clientHeight) / 2;
  return {
    x: point.x,
    y: (point.y * renderedHeight - cropY) / container.clientHeight,
  };
}

function centeredRangeCloseness(value: number, range: [number, number]): number {
  const midpoint = (range[0] + range[1]) / 2;
  const halfWidth = Math.max((range[1] - range[0]) / 2, 1);
  return Math.max(0, 1 - Math.abs(value - midpoint) / halfWidth);
}

function neutralAxisCloseness(value: number, maxAbs: number): number {
  return Math.max(0, 1 - Math.abs(value) / Math.max(maxAbs, 1));
}

function weightedPoseScore(...parts: Array<[number, number]>): number {
  return Math.max(0, Math.min(100, Math.round(parts.reduce((total, [closeness, weight]) => total + closeness * weight, 0) * 100)));
}

function sweepFrameQualityOk(result: FaceGuidanceResult): boolean {
  const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
  return result.faceCount === 1
    && result.brightnessMean >= 65
    && result.brightnessMean <= 215
    && result.brightnessStd >= 18
    && result.blurScore >= SWEEP_MIN_BLUR_SCORE
    && isSweepFrameStable(result.stability)
    && result.scale >= scaleRange[0]
    && result.scale <= scaleRange[1]
    && result.centerOffset < 0.22;
}

function sweepFrameGuideClass(result: FaceGuidanceResult | null): string {
  if (!result || result.faceCount !== 1) return "";
  const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
  if (result.scale < scaleRange[0]) return "face-too-far";
  if (result.scale > scaleRange[1]) return "face-too-close";
  if (result.centerOffset >= 0.22) return "face-off-center";
  return "face-framed";
}

function sweepPoseMatches(result: FaceGuidanceResult): SweepPoseMatch[] {
  const { yaw, pitch, roll } = result;
  return [
    {
      bucket: "frontal" as const,
      match: yaw >= -12 && yaw <= 12 && pitch >= -14 && pitch <= 14 && roll >= -10 && roll <= 10,
      poseScore: weightedPoseScore(
        [neutralAxisCloseness(yaw, 12), 0.45],
        [neutralAxisCloseness(pitch, 14), 0.35],
        [neutralAxisCloseness(roll, 10), 0.2],
      ),
    },
    {
      bucket: "left_34" as const,
      match: yaw >= -30 && yaw <= -14 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [-30, -14]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "left" as const,
      match: yaw >= -65 && yaw <= -38 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [-65, -38]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "right_34" as const,
      match: yaw >= 14 && yaw <= 30 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [14, 30]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "right" as const,
      match: yaw >= 38 && yaw <= 65 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [38, 65]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "up" as const,
      match: pitch >= POSE_TARGET_BY_BUCKET.up.pitch[0]
        && pitch <= POSE_TARGET_BY_BUCKET.up.pitch[1]
        && yaw >= POSE_TARGET_BY_BUCKET.up.yaw[0]
        && yaw <= POSE_TARGET_BY_BUCKET.up.yaw[1]
        && roll >= POSE_TARGET_BY_BUCKET.up.roll[0]
        && roll <= POSE_TARGET_BY_BUCKET.up.roll[1],
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(pitch, POSE_TARGET_BY_BUCKET.up.pitch), 0.65],
        [neutralAxisCloseness(yaw, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "down" as const,
      match: pitch >= POSE_TARGET_BY_BUCKET.down.pitch[0]
        && pitch <= POSE_TARGET_BY_BUCKET.down.pitch[1]
        && yaw >= POSE_TARGET_BY_BUCKET.down.yaw[0]
        && yaw <= POSE_TARGET_BY_BUCKET.down.yaw[1]
        && roll >= POSE_TARGET_BY_BUCKET.down.roll[0]
        && roll <= POSE_TARGET_BY_BUCKET.down.roll[1],
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(pitch, POSE_TARGET_BY_BUCKET.down.pitch), 0.65],
        [neutralAxisCloseness(yaw, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
  ].filter((item) => item.match).map(({ bucket, poseScore }) => ({ bucket, poseScore }));
}

function sweepFrameScore(match: SweepPoseMatch, result: FaceGuidanceResult): number {
  const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
  const scaleMid = (scaleRange[0] + scaleRange[1]) / 2;
  const scaleHalf = Math.max((scaleRange[1] - scaleRange[0]) / 2, 0.01);
  const scaleScore = Math.max(0, 100 - (Math.abs(result.scale - scaleMid) / scaleHalf) * 35);
  const lightScore = Math.max(0, 100 - Math.abs(result.brightnessMean - 140) * 0.8);
  const sharpnessScore = Math.min(100, Math.max(0, (result.blurScore - 28) * 2.4 + 55));
  const centerScore = Math.max(0, 100 - result.centerOffset * 260);
  // Quality is already a hard gate. Once a frame is usable, prefer the most
  // representative pose first and use framing/image quality only as tie-breakers.
  return match.poseScore * 1_000_000
    + centerScore * 1_000
    + scaleScore * 10
    + sharpnessScore
    + lightScore * 0.01;
}

function finiteMetric(value: number | undefined): number | undefined {
  return value !== undefined && Number.isFinite(value) ? Number(value.toFixed(3)) : undefined;
}

async function sha256Hex(blob: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
}

async function jpegBlobFromCanvas(canvas: HTMLCanvasElement, quality: number): Promise<Blob> {
  const blob = await new Promise<Blob | null>((resolve) => {
    canvas.toBlob(resolve, "image/jpeg", quality);
  });
  if (!blob) throw new Error("Unable to encode enrollment photo");
  return blob;
}

async function enrollmentProcessingDerivative(source: HTMLCanvasElement): Promise<Blob> {
  if (!source.width || !source.height) throw new Error("Enrollment photo has invalid dimensions");
  const scale = Math.min(1, ENROLLMENT_PROCESSING_MAX_SIDE / Math.max(source.width, source.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(source.width * scale));
  canvas.height = Math.max(1, Math.round(source.height * scale));
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("Unable to prepare enrollment photo");
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  return jpegBlobFromCanvas(canvas, ENROLLMENT_PROCESSING_JPEG_QUALITY);
}

function compactGuidanceMetadata(guidance?: FaceGuidanceResult): FrameGuidanceMetadata | undefined {
  if (!guidance) return undefined;
  const normalizedBucket = uploadPoseBucket(guidance.poseBucket);
  const qualityOk = sweepFrameQualityOk(guidance);
  const poseTrusted = sweepPoseMatches(guidance).some((match) => uploadPoseBucket(match.bucket) === normalizedBucket);
  const metadata: FrameGuidanceMetadata = {
    poseBucket: normalizedBucket,
    yaw: finiteMetric(guidance.yaw),
    pitch: finiteMetric(guidance.pitch),
    roll: finiteMetric(guidance.roll),
    centerOffset: finiteMetric(guidance.centerOffset),
    scale: finiteMetric(guidance.scale),
    brightnessMean: finiteMetric(guidance.brightnessMean),
    brightnessStd: finiteMetric(guidance.brightnessStd),
    blurScore: finiteMetric(guidance.blurScore),
    stability: finiteMetric(guidance.stability),
    faceCount: Number.isFinite(guidance.faceCount) ? guidance.faceCount : undefined,
    guideOk: guidance.guideOk,
    holdProgress: finiteMetric(guidance.holdProgress),
    captureEligible: qualityOk,
    poseTrusted: qualityOk && poseTrusted,
  };
  return Object.fromEntries(
    Object.entries(metadata).filter(([, value]) => value !== undefined)
  ) as FrameGuidanceMetadata;
}

export default function App() {
  if (convexClient) {
    return (
      <ConvexProvider client={convexClient}>
        <ConvexStudentCapture />
      </ConvexProvider>
    );
  }
  return <HostedConfigError />;
}

function HostedConfigError() {
  return (
    <main className="station-shell">
      <section className="empty-panel setup-error">
        <h1>Hosted enrollment is not configured</h1>
        <p>
          This Vercel build is missing Convex/R2 environment variables, so it cannot upload phone enrollment frames.
          Set <code>VITE_CONVEX_URL</code> in Vercel, then redeploy.
        </p>
      </section>
    </main>
  );
}

function ConvexStudentCapture() {
  const createSession = useMutation(api.enrollment.createSession);
  const createUploadUrls = useAction(api.r2.createFrameUploadUrls);
  const markFramesUploaded = useMutation(api.enrollment.markFramesUploaded);

  const [activeSessionId, setActiveSessionId] = useState<Id<"enrollmentSessions"> | null>(null);
  const [activeSessionToken, setActiveSessionToken] = useState<string | null>(null);
  const sessionTokenRef = useRef<string | null>(null);
  const resetHostedSession = useCallback(() => {
    setActiveSessionId(null);
    setActiveSessionToken(null);
    sessionTokenRef.current = null;
  }, []);
  const prepareHostedRetry = useCallback(() => {
    setActiveSessionId(null);
    setActiveSessionToken(null);
    // Reuse an unfinished server session after a transient upload failure.
    // Terminal sessions already clear this token through resetHostedSession.
  }, []);
  const liveSession = useQuery(
    api.enrollment.getSessionStatus,
    activeSessionId && activeSessionToken
      ? { sessionId: activeSessionId, sessionToken: activeSessionToken }
      : "skip",
  ) as HostedSessionStatus | null | undefined;

  async function uploadFrames(
    frames: CapturedFrame[],
    label: string,
    setSession: SessionStateSetter,
    setUploadProgress: (progress: UploadProgress) => void,
  ) {
    setUploadProgress({ phase: "creating", message: "Connecting to system...", current: 0, total: frames.length });
    const sessionToken = sessionTokenRef.current ?? browserCapability();
    sessionTokenRef.current = sessionToken;
    const session = await promiseWithTimeout(
      createSession({
        studentId: label,
        sessionToken,
        sourceName: "Student web app",
        deviceLabel: navigator.userAgent.slice(0, 120),
        targetCount: TARGET_FRAME_COUNT,
      }),
      20000,
      "Connecting to system..."
    ) as { sessionId: Id<"enrollmentSessions">; sessionToken: string; expiresAt: number };
    setActiveSessionId(session.sessionId);
    setActiveSessionToken(session.sessionToken);
    const baseSession: EnrollmentSession = {
      session_id: session.sessionId,
      status: "uploading",
      latest_rejection_reason: null,
    };
    setSession(baseSession);
    setUploadProgress({ phase: "preparing", message: "Preparing photos...", current: 0, total: frames.length });
    const uploadPlan = await promiseWithTimeout(
      createUploadUrls({
        sessionId: session.sessionId,
        sessionToken: session.sessionToken,
        frames: frames.map((frame) => ({
          contentType: frame.blob.type || "image/jpeg",
          processingContentType: frame.processingBlob.type || "image/jpeg",
          processingVariant: ENROLLMENT_PROCESSING_VARIANT,
          poseBucket: frame.step,
          timestampMs: frame.timestampMs,
          guidance: compactGuidanceMetadata(frame.guidance),
        })),
      }),
      20000,
      "Preparing photos..."
    ) as EnrollmentUploadPlan;
    let completedUploads = 0;
    setUploadProgress({
      phase: "uploading",
      message: "Uploading photos...",
      current: 0,
      total: uploadPlan.uploads.length,
      detail: `0/${uploadPlan.uploads.length}`,
    });
    const frameDigests = await mapWithConcurrency(
      uploadPlan.uploads,
      3,
      async (upload, index) => {
        const frame = frames[index];
        const processingBlob = frame.processingBlob;
        if (!upload.processing) throw new Error(`Processing upload is missing for photo ${index + 1}`);
        const [response, processingResponse, sha256, processingSha256] = await Promise.all([
          fetchWithTimeout(upload.url, {
            method: "PUT",
            headers: { "Content-Type": upload.contentType },
            body: frame.blob,
          }, 30000),
          fetchWithTimeout(upload.processing.url, {
            method: "PUT",
            headers: { "Content-Type": upload.processing.contentType },
            body: processingBlob,
          }, 30000),
          sha256Hex(frame.blob),
          sha256Hex(processingBlob),
        ]);
        if (!response.ok) throw new Error(`Upload failed for photo ${index + 1}`);
        if (!processingResponse.ok) throw new Error(`Processing upload failed for photo ${index + 1}`);
        completedUploads += 1;
        setUploadProgress({
          phase: "uploading",
          message: "Uploading photos...",
          current: completedUploads,
          total: uploadPlan.uploads.length,
          detail: `${completedUploads}/${uploadPlan.uploads.length}`,
        });
        return {
          sizeBytes: frame.blob.size,
          sha256,
          processingObjectKey: upload.processing.objectKey,
          processingSizeBytes: processingBlob.size,
          processingSha256,
        };
      },
    );
    setUploadProgress({ phase: "marking", message: "Saving photos...", current: frames.length, total: frames.length });
    await promiseWithTimeout(
      markFramesUploaded({
        sessionId: session.sessionId,
        sessionToken: session.sessionToken,
        frames: uploadPlan.uploads.map((upload, index) => ({
          objectKey: upload.objectKey,
          sizeBytes: frameDigests[index].sizeBytes,
          sha256: frameDigests[index].sha256,
          processingObjectKey: frameDigests[index].processingObjectKey,
          processingSizeBytes: frameDigests[index].processingSizeBytes,
          processingSha256: frameDigests[index].processingSha256,
        })),
      }),
      20000,
      "Saving photos..."
    );
    setSession({ ...baseSession, status: "uploaded" });
    setUploadProgress({
      phase: "uploaded",
      message: "Saving enrollment...",
      current: frames.length,
      total: frames.length,
    });
  }

  return (
    <StudentCapture
      uploadFrames={uploadFrames}
      hostedSessionId={activeSessionId}
      hostedSessionStatus={liveSession}
      onHostedSessionReset={resetHostedSession}
      onHostedSessionRetry={prepareHostedRetry}
    />
  );
}

function StudentCapture({
  uploadFrames,
  hostedSessionId,
  hostedSessionStatus,
  onHostedSessionReset,
  onHostedSessionRetry,
}: {
  uploadFrames: (
    frames: CapturedFrame[],
    label: string,
    setSession: SessionStateSetter,
    setUploadProgress: (progress: UploadProgress) => void,
  ) => Promise<void>;
  hostedSessionId?: Id<"enrollmentSessions"> | null;
  hostedSessionStatus?: HostedSessionStatus | null;
  onHostedSessionReset?: () => void;
  onHostedSessionRetry?: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cameraRef = useRef<HTMLElement | null>(null);
  const cameraRequestIdRef = useRef(0);
  const analysisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastAnalyzedMediaTimeRef = useRef(-1);
  const lastGuidanceUiUpdateRef = useRef(-Infinity);
  const guidanceFailureCountRef = useRef(0);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureFlashTimeoutRef = useRef<number | null>(null);
  const captureFlashRef = useRef<string | null>(null);
  const startedAtRef = useRef<number>(0);
  const previousLandmarksRef = useRef<any[] | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const landmarkerRef = useRef<Awaited<ReturnType<typeof loadFaceLandmarker>> | null>(null);
  const uploadingRef = useRef(false);
  const capturingRef = useRef(false);
  const sweepCanvasesRef = useRef<Record<string, HTMLCanvasElement>>({});
  const sweepBestScoresRef = useRef<Record<string, number>>({});
  const sweepMetadataRef = useRef<Record<string, FaceGuidanceResult>>({});
  const sweepTimestampMsRef = useRef<Record<string, number>>({});
  const sweepAllCapturedSinceRef = useRef<number | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const onboardingVideoRef = useRef<HTMLVideoElement | null>(null);
  const trackerWarmedRef = useRef(false);
  const [onboardingVideoEnded, setOnboardingVideoEnded] = useState(false);
  const [guideVideoReady, setGuideVideoReady] = useState(false);
  const [guideVideoFailed, setGuideVideoFailed] = useState(false);
  const [sweepCapturedBuckets, setSweepCapturedBuckets] = useState<PoseBucket[]>([]);
  const [sweepLiveBucket, setSweepLiveBucket] = useState<PoseBucket | null>(null);
  const [sweepOnboardingStarted, setSweepOnboardingStarted] = useState(false);
  const [studentId, setStudentId] = useState("");
  const [nameConfirmed, setNameConfirmed] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);

  function handleVideoEnded() {
    setOnboardingVideoEnded(true);
    window.setTimeout(() => {
      setOnboardingVideoEnded(false);
      if (onboardingVideoRef.current) {
        onboardingVideoRef.current.currentTime = 0;
        onboardingVideoRef.current.play().catch(() => {});
      }
    }, 1800);
  }

  function resetEnrollmentState() {
    sweepCanvasesRef.current = {};
    sweepBestScoresRef.current = {
      frontal: -999999,
      left_34: -999999,
      left: -999999,
      right_34: -999999,
      right: -999999,
      up: -999999,
      down: -999999,
    };
    sweepMetadataRef.current = {};
    sweepTimestampMsRef.current = {};
    sweepAllCapturedSinceRef.current = null;
    setSweepCapturedBuckets([]);
    setSweepLiveBucket(null);

    setNameConfirmed(false);
    setStudentId("");
    setSession(null);
    onHostedSessionReset?.();
    setSweepOnboardingStarted(false);
    setOnboardingVideoEnded(false);
    setGuideVideoReady(false);
    setGuideVideoFailed(false);
    setError(null);
    setAcceptedFrameCount(0);
    setUploadProgress({
      phase: "idle",
      message: "Waiting to capture",
      current: 0,
      total: TARGET_FRAME_COUNT,
    });
    void startCamera();
    if (!landmarkerRef.current) void startTrackerModel();
  }
  const [modelReady, setModelReady] = useState(false);
  const [trackerWarmed, setTrackerWarmed] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<EnrollmentSession | null>(null);
  const [guidance, setGuidance] = useState<FaceGuidanceResult | null>(null);
  const [acceptedFrameCount, setAcceptedFrameCount] = useState(0);
  const [captureFlash, setCaptureFlash] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress>({
    phase: "idle",
    message: "Waiting to capture",
    current: 0,
    total: TARGET_FRAME_COUNT,
  });

  useEffect(() => {
    if (!hostedSessionId || hostedSessionStatus === undefined) return;
    if (hostedSessionStatus === null) {
      setUploadProgress((current) => ({
        phase: "failed",
        message: "Couldn't confirm enrollment",
        current: current.current,
        total: current.total || TARGET_FRAME_COUNT,
      }));
      setError("We couldn't find the enrollment after upload. Please retry saving.");
      onHostedSessionReset?.();
      return;
    }
    setSession((current) => {
      if (!current || current.session_id !== hostedSessionId) return current;
      return {
        ...current,
        status: hostedSessionStatus.status,
        latest_rejection_reason: hostedSessionStatus.latestRejectionReason ?? null,
      };
    });

    if (isEnrollmentWaitingForWorker(hostedSessionStatus.status)) {
      if (hostedSessionStatus.status === "created" || hostedSessionStatus.status === "uploading") return;
      setUploadProgress({
        phase: "processing",
        message: "Saving enrollment...",
        current: hostedSessionStatus.acceptedCount || hostedSessionStatus.frameCount,
        total: hostedSessionStatus.targetCount,
      });
      return;
    }
    if (hostedSessionStatus.status === "completed") {
      setUploadProgress({
        phase: "completed",
        message: "Enrollment completed successfully!",
        current: hostedSessionStatus.savedEmbeddingCount,
        total: hostedSessionStatus.targetCount,
      });
      onHostedSessionReset?.();
    } else if (hostedSessionStatus.status === "failed" || hostedSessionStatus.status === "canceled") {
      const rejectionReason = hostedSessionStatus.latestRejectionReason?.trim();
      setUploadProgress({
        phase: "failed",
        message: hostedSessionStatus.status === "canceled" ? "Enrollment was canceled" : "Couldn't finish saving",
        current: hostedSessionStatus.acceptedCount,
        total: hostedSessionStatus.targetCount,
        detail: rejectionReason,
      });
      setError(
        hostedSessionStatus.status === "canceled"
          ? "This enrollment was canceled. Please retry saving."
          : rejectionReason
            ? userFacingEnrollmentRejection(rejectionReason)
            : "We couldn't finish saving this enrollment. Please retry saving.",
      );
      onHostedSessionReset?.();
    }
  }, [hostedSessionId, hostedSessionStatus, onHostedSessionReset]);

  useEffect(() => {
    if (
      !hostedSessionId
      || hostedSessionStatus === null
      || isEnrollmentTerminal(hostedSessionStatus?.status ?? "")
    ) {
      return;
    }
    const timeoutId = window.setTimeout(() => {
      setUploadProgress((current) => ({
        phase: "failed",
        message: "Saving is taking longer than expected",
        current: current.current,
        total: current.total || TARGET_FRAME_COUNT,
      }));
      setError("Saving is taking longer than expected. Please retry saving.");
      onHostedSessionReset?.();
    }, 180000);
    return () => window.clearTimeout(timeoutId);
  }, [hostedSessionId, hostedSessionStatus, onHostedSessionReset]);

  let guidanceLabel: { primary: string; secondary: string };
  if (!capturing) {
    guidanceLabel = {
      primary: modelReady ? "Ready to Start" : cameraReady ? "Loading tracker..." : "Camera needed",
      secondary: "Tap 'I'm Ready' to begin",
    };
  } else if (!guidance) {
    guidanceLabel = { primary: "Loading face tracker", secondary: "" };
  } else if (guidance.faceCount !== 1) {
    guidanceLabel = { primary: guidance.faceCount > 1 ? "One face only" : "Center your face", secondary: "" };
  } else if (guidance.brightnessMean < 65 || guidance.brightnessStd < 18) {
    guidanceLabel = { primary: "More light", secondary: "" };
  } else if (guidance.brightnessMean > 215) {
    guidanceLabel = { primary: "Less glare", secondary: "" };
  } else if (guidance.blurScore < SWEEP_MIN_BLUR_SCORE || !isSweepFrameStable(guidance.stability)) {
    guidanceLabel = { primary: "Move a little slower", secondary: "" };
  } else {
    guidanceLabel = { primary: "", secondary: "" };
  }

  const captureTone = uploading
    ? "busy"
    : capturing && guidance && sweepFrameQualityOk(guidance)
      ? "ready"
      : capturing ? "adjust" : "idle";
  const preparationReady = cameraReady && modelReady && trackerWarmed;
  const preparationLabel = !cameraReady
    ? "Preparing camera…"
    : !modelReady
      ? "Loading face tracker…"
      : !trackerWarmed
        ? "Starting face tracker…"
        : "Ready to continue";

  function confirmName() {
    if (!studentId.trim()) return;
    setNameConfirmed(true);
    setError(null);
    if (onboardingVideoRef.current) {
      onboardingVideoRef.current.currentTime = 0;
      void onboardingVideoRef.current.play().catch(() => {});
    }
  }

  useEffect(() => {
    if (!cameraReady || !modelReady || trackerWarmedRef.current) return;
    const video = videoRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !landmarker) return;
    const rafId = window.requestAnimationFrame(() => {
      try {
        landmarker.detectForVideo(video, performance.now());
        trackerWarmedRef.current = true;
        setTrackerWarmed(true);
      } catch (cause) {
        setError(cause instanceof Error ? `Tracker warm-up failed: ${cause.message}` : "Tracker warm-up failed.");
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [cameraReady, modelReady]);

  async function startTrackerModel() {
    setModelReady(false);
    try {
      const landmarker = await promiseWithTimeout(loadFaceLandmarker(), 20_000, "Face tracker download");
      landmarkerRef.current = landmarker;
      setModelReady(true);
    } catch (cause) {
      landmarkerRef.current = null;
      setError(cause instanceof Error ? `Face guidance model failed to load: ${cause.message}` : "Face guidance model failed to load.");
    }
  }

  useEffect(() => {
    void startCamera();
    void startTrackerModel();
    return () => {
      stopGuidanceLoop();
      clearCaptureFlash();
      void audioContextRef.current?.close();
      audioContextRef.current = null;
      stopCameraStream();
    };
  }, []);

  function stopCameraStream() {
    cameraRequestIdRef.current += 1;
    const video = videoRef.current;
    const stream = video?.srcObject as MediaStream | null;
    stream?.getTracks().forEach((track) => track.stop());
    if (video) video.srcObject = null;
  }

  async function startCamera() {
    stopCameraStream();
    const requestId = cameraRequestIdRef.current;
    let acquiredStream: MediaStream | null = null;
    setCameraReady(false);
    trackerWarmedRef.current = false;
    setTrackerWarmed(false);
    try {
      acquiredStream = await requestCameraStream();
      if (requestId !== cameraRequestIdRef.current) {
        acquiredStream.getTracks().forEach((track) => track.stop());
        return;
      }
      const stream = acquiredStream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        await waitForFirstCameraFrame(videoRef.current);
      }
      if (requestId !== cameraRequestIdRef.current) {
        acquiredStream.getTracks().forEach((track) => track.stop());
        return;
      }
      setCameraReady(true);
    } catch (exc) {
      if (requestId !== cameraRequestIdRef.current) {
        acquiredStream?.getTracks().forEach((track) => track.stop());
        return;
      }
      acquiredStream?.getTracks().forEach((track) => track.stop());
      if (videoRef.current?.srcObject === acquiredStream) videoRef.current.srcObject = null;
      setCameraReady(false);
      setError(exc instanceof Error ? exc.message : "Camera permission failed. Use HTTPS/tunnel on iPhone if LAN HTTP blocks camera.");
    }
  }

  function stopGuidanceLoop() {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (overlayCanvasRef.current) {
      const cvs = overlayCanvasRef.current;
      cvs.getContext("2d")?.clearRect(0, 0, cvs.width, cvs.height);
    }
  }

  function scheduleGuidanceLoop() {
    if (rafRef.current !== null) return;
    rafRef.current = window.requestAnimationFrame((displayNow) => {
      rafRef.current = null;
      if (!capturingRef.current) return;
      // Paint timing is reliable across browser pause/resume. Media time keeps
      // inference tied to real camera frames. Keep the live video native while
      // avoiding duplicate work above the tracker's smooth 30 FPS target.
      const mediaTime = videoRef.current?.currentTime ?? -1;
      if (!shouldAnalyzeMediaFrame(mediaTime, lastAnalyzedMediaTimeRef.current)) {
        scheduleGuidanceLoop();
        return;
      }
      lastAnalyzedMediaTimeRef.current = mediaTime;
      void guidanceLoop(displayNow)
        .then(() => {
          if (guidanceFailureCountRef.current >= 12) setError(null);
          guidanceFailureCountRef.current = 0;
        })
        .catch((cause) => {
          guidanceFailureCountRef.current += 1;
          if (guidanceFailureCountRef.current === 12) {
            const detail = cause instanceof Error ? `: ${cause.message}` : "";
            setError(`Face tracker is recovering${detail}`);
          }
          scheduleGuidanceLoop();
        });
    });
  }

  function clearCaptureFlash() {
    if (captureFlashTimeoutRef.current !== null) {
      window.clearTimeout(captureFlashTimeoutRef.current);
      captureFlashTimeoutRef.current = null;
    }
    captureFlashRef.current = null;
  }

  function armCaptureFeedback() {
    if (!audioContextRef.current) {
      const AudioContextCtor = window.AudioContext
        || (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (AudioContextCtor) {
        try {
          audioContextRef.current = new AudioContextCtor();
        } catch {
          audioContextRef.current = null;
        }
      }
    }
    if (audioContextRef.current?.state === "suspended") {
      void audioContextRef.current.resume().catch(() => {});
    }
  }

  function emitCaptureFeedback() {
    if (typeof navigator.vibrate === "function") navigator.vibrate(45);
    const audioContext = audioContextRef.current;
    if (!audioContext || audioContext.state !== "running") return;
    const now = audioContext.currentTime;
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(620, now);
    oscillator.frequency.exponentialRampToValueAtTime(880, now + 0.09);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.09, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.11);
    oscillator.connect(gain);
    gain.connect(audioContext.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.12);
  }

  function startCapture() {
    if (!cameraReady || !modelReady || capturing || uploading) return;
    setAcceptedFrameCount(0);
    previousLandmarksRef.current = null;
    stableSinceRef.current = null;
    lastAnalyzedMediaTimeRef.current = -1;
    lastGuidanceUiUpdateRef.current = -Infinity;
    guidanceFailureCountRef.current = 0;
    sweepAllCapturedSinceRef.current = null;
    startedAtRef.current = Date.now();
    clearCaptureFlash();
    captureFlashRef.current = null;
    setCaptureFlash(null);
    setGuidance(null);
    setSession(null);
    onHostedSessionReset?.();
    setError(null);
    setUploadProgress({ phase: "idle", message: "Capturing guided frames", current: 0, total: TARGET_FRAME_COUNT });
    setCapturing(true);
    capturingRef.current = true;
    uploadingRef.current = false;
    sweepCanvasesRef.current = {};
    sweepBestScoresRef.current = {
      frontal: -999999, left_34: -999999, left: -999999,
      right_34: -999999, right: -999999, up: -999999, down: -999999,
    };
    sweepMetadataRef.current = {};
    sweepTimestampMsRef.current = {};
    setSweepCapturedBuckets([]);
    setSweepLiveBucket(null);
    scheduleGuidanceLoop();
  }

  useEffect(() => {
    if (nameConfirmed && cameraReady && modelReady && sweepOnboardingStarted && !capturing && !uploading && !session) {
      startCapture();
    }
  }, [nameConfirmed, cameraReady, modelReady, sweepOnboardingStarted]);

  async function guidanceLoop(now: number) {
    const videoElement = videoRef.current;
    const cameraElement = cameraRef.current;
    const landmarker = landmarkerRef.current;
    const target = POSE_TARGET_BY_BUCKET.frontal;
    if (!videoElement || !landmarker || !target || videoElement.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !videoElement.videoWidth || !videoElement.videoHeight) {
      scheduleGuidanceLoop();
      return;
    }
    const analysisCanvas = analysisCanvasRef.current ?? document.createElement("canvas");
    analysisCanvasRef.current = analysisCanvas;
    if (analysisCanvas.width !== videoElement.videoWidth || analysisCanvas.height !== videoElement.videoHeight) {
      analysisCanvas.width = videoElement.videoWidth;
      analysisCanvas.height = videoElement.videoHeight;
    }
    const analysisContext = analysisCanvas.getContext("2d", { alpha: false });
    if (!analysisContext) {
      scheduleGuidanceLoop();
      return;
    }
    analysisContext.drawImage(videoElement, 0, 0, analysisCanvas.width, analysisCanvas.height);
    const analysis = analyzeFaceFrame(
      landmarker,
      analysisCanvas,
      target,
      previousLandmarksRef.current,
      stableSinceRef.current,
      now
    );

    if (overlayCanvasRef.current && capturingRef.current) {
      const cvs = overlayCanvasRef.current;
      const ctx = cvs.getContext("2d");
      if (ctx) {
        if (cvs.width !== cvs.clientWidth || cvs.height !== cvs.clientHeight) {
          cvs.width = cvs.clientWidth;
          cvs.height = cvs.clientHeight;
        }
        ctx.clearRect(0, 0, cvs.width, cvs.height);
        const w = cvs.width;
        const h = cvs.height;

        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        const captureActive = Boolean(captureFlashRef.current);
        const meshStroke = captureActive ? "rgba(128, 255, 166, 0.34)" : "rgba(120, 199, 255, 0.25)";
        const anchorStroke = captureActive ? "rgba(128, 255, 166, 0.92)" : "rgba(120, 199, 255, 0.8)";
        const anchorFill = captureActive ? "#d9ffe1" : "#fff";
        const pointFill = captureActive ? "rgba(128, 255, 166, 0.62)" : "rgba(120, 199, 255, 0.45)";

        ctx.strokeStyle = meshStroke;
        ctx.lineWidth = captureActive ? 0.55 : 0.4;
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        for (const path of analysis.result.meshPaths) {
          if (!path.points.length) continue;
          const pt0 = mapCoverPoint(path.points[0], videoElement, cameraElement);
          ctx.moveTo(pt0.x * w, pt0.y * h);
          for (let i = 1; i < path.points.length; i++) {
            const pti = mapCoverPoint(path.points[i], videoElement, cameraElement);
            ctx.lineTo(pti.x * w, pti.y * h);
          }
        }
        ctx.stroke();



        ctx.setLineDash([]);
        for (const point of analysis.result.livePoints) {
          const pt = mapCoverPoint(point, videoElement, cameraElement);
          const cx = pt.x * w;
          const cy = pt.y * h;
          ctx.beginPath();
          if (point.emphasis === "anchor") {
            ctx.arc(cx, cy, 1.5, 0, Math.PI * 2);
            ctx.fillStyle = anchorFill;
            ctx.fill();
            ctx.lineWidth = 0.8;
            ctx.strokeStyle = anchorStroke;
            ctx.stroke();
          } else {
            ctx.arc(cx, cy, 0.8, 0, Math.PI * 2);
            ctx.fillStyle = pointFill;
            ctx.fill();
          }
        }
      }
    } else if (overlayCanvasRef.current && !capturing) {
      const cvs = overlayCanvasRef.current;
      const ctx = cvs.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, cvs.width, cvs.height);
    }

    previousLandmarksRef.current = analysis.landmarks;
    stableSinceRef.current = analysis.stableSince;
    // Keep the canvas tracker at the full analysis rate without forcing React
    // to reconcile a large landmark payload for every camera frame on phones.
    if (now - lastGuidanceUiUpdateRef.current >= 1000 / 15) {
      lastGuidanceUiUpdateRef.current = now;
      setGuidance(analysis.result);
    }

    if (!uploadingRef.current) {
      const res = analysis.result;
      const matches = sweepFrameQualityOk(res) ? sweepPoseMatches(res) : [];
      const match = matches[0] ?? null;
      setSweepLiveBucket(match?.bucket ?? null);

      if (match) {
        const alreadyCaptured = Boolean(sweepMetadataRef.current[match.bucket]);
        const frameScore = sweepFrameScore(match, res);
        const currentBestScore = sweepBestScoresRef.current[match.bucket] ?? -999999;
        if (!alreadyCaptured || frameScore >= currentBestScore + SWEEP_REPLACEMENT_SCORE_DELTA) {
          let canvas = sweepCanvasesRef.current[match.bucket];
          if (!canvas) {
            canvas = document.createElement("canvas");
            sweepCanvasesRef.current[match.bucket] = canvas;
          }
          if (canvas.width !== analysisCanvas.width || canvas.height !== analysisCanvas.height) {
            canvas.width = analysisCanvas.width;
            canvas.height = analysisCanvas.height;
          }
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.drawImage(analysisCanvas, 0, 0);
            sweepBestScoresRef.current[match.bucket] = frameScore;
            sweepMetadataRef.current[match.bucket] = res;
            sweepTimestampMsRef.current[match.bucket] = Math.max(0, Date.now() - startedAtRef.current);
          }
        }

        if (!alreadyCaptured && sweepMetadataRef.current[match.bucket]) {
          const capturedList = SWEEP_BUCKET_ORDER.filter((bucket) => Boolean(sweepMetadataRef.current[bucket]));
          setSweepCapturedBuckets(capturedList);
          setAcceptedFrameCount(capturedList.length);

          emitCaptureFeedback();
          clearCaptureFlash();
          captureFlashRef.current = match.bucket;
          setCaptureFlash(match.bucket);
          captureFlashTimeoutRef.current = window.setTimeout(() => {
            captureFlashRef.current = null;
            setCaptureFlash(null);
            captureFlashTimeoutRef.current = null;
          }, 480);

        }
      }

      const hasFullCoverage = SWEEP_BUCKET_ORDER.every((bucket) => Boolean(sweepMetadataRef.current[bucket]));
      if (hasFullCoverage) {
        sweepAllCapturedSinceRef.current ??= now;
        if (now - sweepAllCapturedSinceRef.current >= SWEEP_FINAL_SELECTION_GRACE_MS) {
          void finishSweep();
          return;
        }
      } else {
        sweepAllCapturedSinceRef.current = null;
      }
    }
    scheduleGuidanceLoop();
    return;
  }

  async function finishSweep() {
    if (uploadingRef.current) return;

    const missing = SWEEP_BUCKET_ORDER.filter((bucket) => !sweepMetadataRef.current[bucket]);
    if (missing.length > 0) return;

    uploadingRef.current = true;
    stopGuidanceLoop();
    setCapturing(false);
    capturingRef.current = false;
    setUploading(true);
    setGuidance(null);
    setSweepLiveBucket(null);

    const frames = (await Promise.all(SWEEP_BUCKET_ORDER.map(async (bucket): Promise<CapturedFrame | null> => {
      const canvas = sweepCanvasesRef.current[bucket];
      const metadata = sweepMetadataRef.current[bucket];
      if (!canvas || !metadata) return null;

      let blob: Blob;
      let processingBlob: Blob;
      try {
        [blob, processingBlob] = await Promise.all([
          jpegBlobFromCanvas(canvas, ENROLLMENT_JPEG_QUALITY),
          enrollmentProcessingDerivative(canvas),
        ]);
      } catch {
        return null;
      }
      return {
        blob,
        processingBlob,
        step: uploadPoseBucket(bucket),
        timestampMs: sweepTimestampMsRef.current[bucket] ?? Math.max(0, Date.now() - startedAtRef.current),
        guidance: { ...metadata, poseBucket: bucket },
      };
    }))).filter((frame): frame is CapturedFrame => frame !== null);

    if (frames.length !== TARGET_FRAME_COUNT) {
      setUploadProgress({
        phase: "failed",
        message: "Couldn't prepare captured photos",
        current: sweepCapturedBuckets.length,
        total: TARGET_FRAME_COUNT,
      });
      setError("We couldn't prepare all captured photos for saving. Please retry saving.");
      setUploading(false);
      uploadingRef.current = false;
      return;
    }
    setAcceptedFrameCount(TARGET_FRAME_COUNT);

    const label = studentId.trim();
    if (!label) {
      setError("Enter your student ID before uploading.");
      setUploading(false);
      uploadingRef.current = false;
      return;
    }

    try {
      await uploadFrames(frames, label, setSession, setUploadProgress);
    } catch (exc) {
      setUploadProgress({
        phase: "failed",
        message: "Upload failed",
        current: uploadProgress.current,
        total: TARGET_FRAME_COUNT,
        detail: exc instanceof Error ? exc.message : "Convex/R2 upload failed",
      });
      setError(exc instanceof Error ? exc.message : "Convex/R2 upload failed");
    } finally {
      setUploading(false);
      uploadingRef.current = false;
    }
  }

  return (
    <main className="student-shell">
      <section className={`phone-camera ${captureTone} ${cameraReady ? "camera-ready" : "camera-loading"}`} ref={cameraRef}>
        <video ref={videoRef} className="student-video" muted playsInline />
        <div className="camera-scrim" />
        <div className="phone-topbar">
          <span>SmartCampus</span>
          <strong>{nameConfirmed ? studentId.trim() || "Student" : "SmartCampus ID"}</strong>
        </div>
        <div className={`capture-frame ${captureFlash ? "captured" : ""} ${sweepFrameGuideClass(guidance)}`.trim()} aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
        </div>
        {captureFlash ? <div className="capture-flash" key={captureFlash} /> : null}
        <canvas className="tracker-overlay" aria-hidden="true" ref={overlayCanvasRef} />
        <div className={capturing ? "student-guidance active sweep" : "student-guidance idle"}>
          {capturing && guidance ? (
            <SweepPoseMap capturedBuckets={sweepCapturedBuckets} liveBucket={sweepLiveBucket} />
          ) : null}
          {guidanceLabel.primary ? (
            <span className={guidance && sweepFrameQualityOk(guidance) ? "ready" : "adjust"}>
              {guidanceLabel.primary}
            </span>
          ) : null}
          {guidanceLabel.secondary ? (
            <small className="guidance-secondary">{guidanceLabel.secondary}</small>
          ) : null}
        </div>
        {!nameConfirmed ? (
          <div className="name-gate">
            <form className="name-card" onSubmit={(event) => {
              event.preventDefault();
              confirmName();
            }}>
              <p className="name-brand">SmartCampus ID</p>
              <div className="name-intro">
                <h1>What’s your name?</h1>
                <p>Your camera is preparing in the background so enrollment starts ready.</p>
              </div>
              <label>
                <span>Name</span>
                <input
                  value={studentId}
                  onChange={(event) => setStudentId(event.target.value)}
                  placeholder="Enter your name"
                  autoComplete="name"
                  autoFocus
                />
              </label>
              <p className={`camera-prep-status ${preparationReady ? "ready" : "loading"}`} role="status">
                <i aria-hidden="true" />
                {preparationLabel}
              </p>
              <button type="submit" disabled={!studentId.trim()}>
                Continue
              </button>
            </form>
          </div>
        ) : null}

        {!sweepOnboardingStarted ? (
          <div className="sweep-onboarding" hidden={!nameConfirmed}>
            <div className="sweep-video-wrapper">
              <video
                ref={onboardingVideoRef}
                className="sweep-video-preview"
                src="/sweep-instructional.mp4"
                preload="auto"
                muted
                playsInline
                onCanPlay={(event) => {
                  setGuideVideoReady(true);
                  if (nameConfirmed) void event.currentTarget.play().catch(() => {});
                }}
                onPlaying={() => setGuideVideoReady(true)}
                onError={() => setGuideVideoFailed(true)}
                onEnded={handleVideoEnded}
              />
              {!guideVideoReady ? (
                <div className="sweep-guide-loading" role="status">
                  {guideVideoFailed ? "Guide unavailable — follow the pose map" : "Loading guide…"}
                </div>
              ) : null}
              {onboardingVideoEnded && (
                <div className="sweep-video-done-overlay">
                  <div className="done-icon">✓</div>
                  <span>Ready</span>
                </div>
              )}
            </div>
            <button
              className="sweep-ready-btn"
              disabled={!cameraReady || !modelReady || !trackerWarmed}
              onClick={() => {
                armCaptureFeedback();
                setSweepOnboardingStarted(true);
              }}
            >
              {preparationReady ? "I'm Ready" : preparationLabel}
            </button>
          </div>
        ) : null}


        {/* Keep a saving state visible until authoritative processing completes. */}
        {((uploading && session?.status !== "completed") || (session && ["created", "uploading", "uploaded", "waiting_for_video", "processing"].includes(session.status))) && !error && (
          <div className="sweep-upload-overlay">
            <div className="upload-card">
              <UploadProgressPanel progress={uploadProgress} uploading={uploading} capturedCount={acceptedFrameCount} />
            </div>
          </div>
        )}

        {/* Upload failures preserve captures; deterministic pose rejections require a fresh scan. */}
        {error && (
          <div className="sweep-error-overlay">
            <div className="error-card">
              <div className="error-icon">✕</div>
              <h2>{session?.latest_rejection_reason ? "One pose needs another scan" : uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT ? "Couldn't finish saving" : "Enrollment needs attention"}</h2>
              <p>{session?.latest_rejection_reason ? error : uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT ? "Your captured poses are still here. Retry saving without repeating the sweep." : error}</p>
              <button
                onClick={() => {
                  if (session?.latest_rejection_reason) {
                    startCapture();
                    return;
                  }
                  if (uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT) {
                    setError(null);
                    setSession(null);
                    onHostedSessionRetry?.();
                    setUploadProgress({ phase: "idle", message: "", current: 0, total: TARGET_FRAME_COUNT });
                    void finishSweep();
                    return;
                  }
                  resetEnrollmentState();
                }}
                className="error-btn"
              >
                {session?.latest_rejection_reason ? "Retake Face Scan" : uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT ? "Retry Save" : "Try Again"}
              </button>
            </div>
          </div>
        )}

        {/* Success is authoritative only after worker processing completes. */}
        {session?.status === "completed" && (
          <div className="sweep-success-overlay">
            <div className="success-card">
              <div className="success-icon">✓</div>
              <h2>Enrollment Complete</h2>
              <p>You have successfully enrolled as <strong>{studentId}</strong>.</p>
              <button onClick={resetEnrollmentState} className="success-btn">
                Done
              </button>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}

function SweepPoseMap({
  capturedBuckets,
  liveBucket,
}: {
  capturedBuckets: PoseBucket[];
  liveBucket: PoseBucket | null;
}) {
  const captured = new Set(capturedBuckets);
  const missingBuckets = SWEEP_BUCKET_ORDER.filter((bucket) => !captured.has(bucket));
  const hintBucket = missingBuckets.length === 1 ? missingBuckets[0] : null;
  return (
    <div
      className="sweep-pose-map"
      role="progressbar"
      aria-label="Enrollment pose coverage"
      aria-valuemin={0}
      aria-valuemax={TARGET_FRAME_COUNT}
      aria-valuenow={capturedBuckets.length}
    >
      {SWEEP_BUCKET_ORDER.map((bucket) => (
        <i
          key={bucket}
          data-bucket={bucket}
          className={`${captured.has(bucket) ? "done" : ""} ${liveBucket === bucket ? "live" : ""} ${hintBucket === bucket ? "hint" : ""}`.trim()}
          aria-hidden="true"
        />
      ))}
    </div>
  );
}

function UploadProgressPanel({
  progress,
  uploading,
  capturedCount,
}: {
  progress: UploadProgress;
  uploading: boolean;
  capturedCount: number;
}) {
  const total = progress.total || TARGET_FRAME_COUNT;
  const value = progress.phase === "idle" ? capturedCount : progress.current;
  const label = uploading ? progress.message : progress.phase === "idle" ? "Progress" : progress.message;
  return (
    <div className={`upload-progress ${progress.phase}`}>
      <div className="progress-info">
        <strong>{label}</strong>
        <span>{progress.detail ?? `${value}/${total}`}</span>
      </div>
      <div className="progress-steps">
        {Array.from({ length: total }, (_, i) => {
          const isFilled = i < value;
          const isCurrent = i === value && progress.phase !== "completed" && progress.phase !== "failed";
          return (
            <div
              key={i}
              className={`progress-step-segment ${isFilled ? "filled" : ""} ${isCurrent ? "current" : ""}`}
            />
          );
        })}
      </div>
    </div>
  );
}
