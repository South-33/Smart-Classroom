import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  analyzeFaceFrame,
  scaleRangeForPose,
  getPoseTargets,
  loadFaceLandmarker,
  getFaceTessellation,
  type FaceGuidanceResult,
  type PoseBucket,
  type PoseTarget,
  type GuidePath,
} from "./faceGuidance";

type CoverageBucket = {
  bucket: string;
  accepted: number;
  target: number;
  completed: boolean;
};

type StudentEnrollmentSession = {
  session_id: string;
  label: string;
  status: string;
  created_at: string;
  updated_at: string;
  source_name: string | null;
  device_label: string | null;
  video_bytes: number;
  frame_count: number;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  error: string | null;
  coverage: CoverageBucket[];
  result?: EnrollmentResult | null;
};

type EnrollmentResult = {
  ok: boolean;
  status: string;
  registered_label: string;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  coverage: CoverageBucket[];
};

type HealthState = "checking" | "ready" | "offline";
type ClientConfig = { recommended_api_base?: string; api_bases?: string[] };
type CapturedFrame = { blob: Blob; step: string; timestampMs: number; guidance?: FaceGuidanceResult };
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
};
type CaptureStep = PoseTarget & {
  id: string;
  uploadBucket: "frontal" | "left_34" | "right_34" | "left" | "right" | "vertical" | "down";
};
type UploadProgress = {
  phase: "idle" | "creating" | "preparing" | "uploading" | "marking" | "uploaded" | "processing" | "completed" | "failed";
  message: string;
  current: number;
  total: number;
  detail?: string;
};
type AppRoute = "station" | "student";
type CaptureUx = "standard" | "nose-match" | "sweep";

function inferApiBase(): string {
  const configured = import.meta.env.VITE_API_BASE as string | undefined;
  if (configured) return configured.replace(/\/$/, "");
  const queryBase = new URLSearchParams(window.location.search).get("apiBase");
  if (queryBase) {
    window.localStorage.setItem("smartcampus.apiBase", queryBase);
    return queryBase.replace(/\/$/, "");
  }
  const savedBase = window.localStorage.getItem("smartcampus.apiBase");
  if (savedBase) return savedBase.replace(/\/$/, "");
  const host = window.location.hostname;
  if (host && host !== "localhost" && host !== "127.0.0.1") {
    return `${window.location.protocol}//${host}:8000`;
  }
  return "http://127.0.0.1:8000";
}

function isHostedEnrollmentPage(): boolean {
  const host = window.location.hostname;
  return host.endsWith(".vercel.app") || (window.location.protocol === "https:" && host !== "localhost" && host !== "127.0.0.1");
}

function cleanEnvValue(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.trim().replace(/^['"]|['"]$/g, "").trim();
}

const API_BASE = inferApiBase();
const CONVEX_URL = cleanEnvValue(import.meta.env.VITE_CONVEX_URL);
const ENROLLMENT_STORAGE = cleanEnvValue(import.meta.env.VITE_ENROLLMENT_STORAGE);
const ENROLLMENT_CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  video: {
    facingMode: "user",
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 30, max: 30 },
    resizeMode: "none",
  } as MediaTrackConstraints & { resizeMode?: "none" },
  audio: false,
};
const ENROLLMENT_JPEG_QUALITY = 0.96;
const NOSE_TIP_LANDMARK_INDEX = 1;
const BASE_POSE_TARGETS = getPoseTargets();
const POSE_TARGET_BY_BUCKET = Object.fromEntries(BASE_POSE_TARGETS.map((target) => [target.bucket, target])) as Record<string, PoseTarget>;
const CAPTURE_STEPS: CaptureStep[] = [
  { ...POSE_TARGET_BY_BUCKET.frontal, id: "frontal-1", uploadBucket: "frontal", title: "Look straight", instruction: "Face the guide and hold still" },
  { ...POSE_TARGET_BY_BUCKET.left_34, id: "left-34-1", uploadBucket: "left_34", title: "Turn partly left", instruction: "Match a three-quarter left turn" },
  { ...POSE_TARGET_BY_BUCKET.left, id: "left-1", uploadBucket: "left", title: "Turn left", instruction: "Use a deeper left turn" },
  { ...POSE_TARGET_BY_BUCKET.right_34, id: "right-34-1", uploadBucket: "right_34", title: "Turn partly right", instruction: "Match a three-quarter right turn" },
  { ...POSE_TARGET_BY_BUCKET.right, id: "right-1", uploadBucket: "right", title: "Turn right", instruction: "Use a deeper right turn" },
  { ...POSE_TARGET_BY_BUCKET.up, id: "vertical-1", uploadBucket: "vertical", title: "Lift chin", instruction: "Keep eyes visible while lifting slightly" },
  { ...POSE_TARGET_BY_BUCKET.down, id: "down-1", uploadBucket: "down", title: "Lower chin", instruction: "Keep eyes visible while lowering slightly" },
];
const TARGET_FRAME_COUNT = CAPTURE_STEPS.length;
function formatBucket(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left_34") return "34 Left";
  if (bucket === "right_34") return "34 Right";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Up";
  if (bucket === "down") return "Down";
  return bucket;
}

function formatBytes(bytes: number): string {
  if (!bytes) return "--";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatCameraMode(settings: MediaTrackSettings, video: HTMLVideoElement | null): string {
  const width = Math.round(Number(settings.width || video?.videoWidth || 0));
  const height = Math.round(Number(settings.height || video?.videoHeight || 0));
  const fps = Number(settings.frameRate || 0);
  const resolution = width > 0 && height > 0 ? `${width}x${height}` : "camera";
  return fps > 0 ? `${resolution} @ ${fps.toFixed(fps % 1 === 0 ? 0 : 1)} fps` : resolution;
}

function formatTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function statusLabel(status: string): string {
  return status.replaceAll("_", " ");
}

function getStatusCopy(session: StudentEnrollmentSession): string {
  if (session.status === "created") return "Starting session...";
  if (session.status === "uploading") return "Uploading your photos...";
  if (session.status === "uploaded") return "Photos uploaded! Processing...";
  if (session.status === "waiting_for_video") return "Connecting to camera...";
  if (session.status === "processing") return "Processing your enrollment...";
  if (session.status === "completed") return "Enrollment completed successfully!";
  if (session.status === "failed") return session.error ?? session.latest_rejection_reason ?? "Enrollment failed.";
  return session.source_name ?? "Enrollment active.";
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

function toSvgPoints(points: Array<{ x: number; y: number }>): string {
  return points.map((point) => `${(point.x * 100).toFixed(2)},${(point.y * 100).toFixed(2)}`).join(" ");
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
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

function signedRangeError(value: number, range: [number, number]): number {
  if (value < range[0]) return range[0] - value;
  if (value > range[1]) return range[1] - value;
  return 0;
}

function drawNoseMatchOverlay(
  ctx: CanvasRenderingContext2D,
  result: FaceGuidanceResult,
  step: CaptureStep,
  video: HTMLVideoElement,
  container: HTMLElement | null,
  width: number,
  height: number,
  captureActive: boolean
) {
  const nose = result.allLandmarks[NOSE_TIP_LANDMARK_INDEX];
  if (!nose) return;
  const live = mapCoverPoint(nose, video, container);
  const liveX = live.x * width;
  const liveY = live.y * height;
  if (!result.guideOk) {
    const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
    const scaleLow = result.scale > 0 && result.scale < scaleRange[0];
    const scaleHigh = result.scale > scaleRange[1];
    const ringColor = scaleLow || scaleHigh ? "#ffb22e" : "#78f8a0";
    ctx.save();
    ctx.beginPath();
    ctx.arc(liveX, liveY, captureActive ? 10 : 8, 0, Math.PI * 2);
    ctx.fillStyle = captureActive ? "rgba(217,255,225,.92)" : "rgba(255,178,46,.88)";
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = ringColor;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(liveX, liveY, scaleLow ? 19 : scaleHigh ? 12 : 15, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = scaleLow ? "rgba(255,178,46,.38)" : scaleHigh ? "rgba(255,90,78,.36)" : "rgba(120,248,160,.36)";
    ctx.stroke();
    ctx.restore();
    return;
  }
  const yawError = signedRangeError(result.yaw, step.yaw);
  const pitchError = signedRangeError(result.pitch, step.pitch);
  const rollError = signedRangeError(result.roll, step.roll);
  const maxXOffset = Math.min(76, width * 0.16);
  const maxYOffset = Math.min(46, height * 0.09);
  const targetX = clamp(liveX + clamp(yawError * 1.35, -maxXOffset, maxXOffset), 18, width - 18);
  const targetY = clamp(liveY - clamp(pitchError * 1.15, -maxYOffset, maxYOffset), 18, height - 18);
  const poseAligned = yawError === 0 && pitchError === 0 && Math.abs(rollError) <= 2;
  const matched = result.guideOk && poseAligned;
  const targetColor = matched || captureActive ? "#78f8a0" : "#ff5a4e";
  const liveColor = captureActive ? "#d9ffe1" : "#ff4a3f";
  const distance = Math.hypot(targetX - liveX, targetY - liveY);

  ctx.save();
  ctx.setLineDash([5, 8]);
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = matched || captureActive ? "rgba(120,248,160,.46)" : "rgba(255,90,78,.34)";
  ctx.beginPath();
  ctx.moveTo(liveX, liveY);
  ctx.lineTo(targetX, targetY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.arc(targetX, targetY, matched ? 15 : 13, 0, Math.PI * 2);
  ctx.fillStyle = matched || captureActive ? "rgba(120,248,160,.2)" : "rgba(255,90,78,.10)";
  ctx.fill();
  ctx.lineWidth = 3;
  ctx.strokeStyle = targetColor;
  ctx.stroke();

  if (distance > 18) {
    const angle = Math.atan2(targetY - liveY, targetX - liveX);
    const arrowX = liveX + Math.cos(angle) * Math.min(distance - 8, 34);
    const arrowY = liveY + Math.sin(angle) * Math.min(distance - 8, 34);
    ctx.beginPath();
    ctx.moveTo(arrowX, arrowY);
    ctx.lineTo(arrowX - Math.cos(angle - 0.55) * 9, arrowY - Math.sin(angle - 0.55) * 9);
    ctx.moveTo(arrowX, arrowY);
    ctx.lineTo(arrowX - Math.cos(angle + 0.55) * 9, arrowY - Math.sin(angle + 0.55) * 9);
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = matched || captureActive ? "rgba(120,248,160,.8)" : "rgba(255,90,78,.72)";
    ctx.stroke();
  }

  ctx.beginPath();
  ctx.arc(liveX, liveY, captureActive ? 8 : 6.5, 0, Math.PI * 2);
  ctx.fillStyle = liveColor;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = captureActive ? "rgba(120,248,160,.95)" : "rgba(255,255,255,.78)";
  ctx.stroke();

  ctx.restore();
}

function buildTimelineFromFrames(frames: CapturedFrame[]): Array<{ bucket: string; start_ms: number; end_ms: number }> {
  return frames.map((frame, index) => ({
    bucket: frame.step,
    start_ms: Math.max(0, frame.timestampMs - 700),
    end_ms: index < frames.length - 1 ? frames[index + 1].timestampMs : frame.timestampMs + 700,
  }));
}

function finiteMetric(value: number | undefined): number | undefined {
  return value !== undefined && Number.isFinite(value) ? Number(value.toFixed(3)) : undefined;
}

function compactGuidanceMetadata(guidance?: FaceGuidanceResult): FrameGuidanceMetadata | undefined {
  if (!guidance) return undefined;
  const metadata: FrameGuidanceMetadata = {
    poseBucket: guidance.poseBucket,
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
  };
  return Object.fromEntries(
    Object.entries(metadata).filter(([, value]) => value !== undefined)
  ) as FrameGuidanceMetadata;
}

export default function App() {
  if (CONVEX_URL && ENROLLMENT_STORAGE === "convex-r2") {
    return (
      <ConvexProvider client={new ConvexReactClient(CONVEX_URL)}>
        <RoutedApp storageMode="convex-r2" />
      </ConvexProvider>
    );
  }
  if (isHostedEnrollmentPage()) {
    return <HostedConfigError />;
  }
  return <RoutedApp storageMode="fastapi" />;
}

function HostedConfigError() {
  return (
    <main className="station-shell">
      <section className="empty-panel setup-error">
        <h1>Hosted enrollment is not configured</h1>
        <p>
          This Vercel build is missing Convex/R2 environment variables, so it cannot upload phone enrollment frames.
          Set <code>VITE_CONVEX_URL</code> and <code>VITE_ENROLLMENT_STORAGE=convex-r2</code> in Vercel, then redeploy.
        </p>
        <p>
          Local FastAPI enrollment still works from <code>localhost</code> or a LAN dev server with an explicit
          <code> VITE_API_BASE</code>.
        </p>
      </section>
    </main>
  );
}

function routeFromPathname(pathname: string): AppRoute {
  if (pathname.includes("student")) return "student";
  return "station";
}

function RoutedApp({ storageMode }: { storageMode: "fastapi" | "convex-r2" }) {
  const [route, setRoute] = useState<AppRoute>(() => routeFromPathname(window.location.pathname));

  function navigate(nextRoute: AppRoute) {
    window.history.pushState(null, "", `/${nextRoute}`);
    setRoute(nextRoute);
  }

  useEffect(() => {
    if (route === "student" && window.location.pathname !== "/student") {
      window.history.replaceState(null, "", "/student");
    }
    const onPopState = () => setRoute(routeFromPathname(window.location.pathname));
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  return route === "student"
    ? storageMode === "convex-r2"
      ? <ConvexStudentCapture onNavigate={navigate} ux="sweep" />
      : <StudentCapture onNavigate={navigate} storageMode="fastapi" ux="sweep" />
    : <Station onNavigate={navigate} storageMode={storageMode} />;
}

function ConvexStationBridge({ setSessions }: { setSessions: (sessions: StudentEnrollmentSession[]) => void }) {
  const convexSessions = useQuery(api.enrollment.listSessions, { limit: 30 });
  useEffect(() => {
    if (convexSessions) setSessions(convexSessions.map(mapConvexSession));
  }, [convexSessions, setSessions]);
  return null;
}

function mapConvexSession(session: any): StudentEnrollmentSession {
  return {
    session_id: session._id,
    label: session.studentId,
    status: session.status,
    created_at: new Date(session.createdAt).toISOString(),
    updated_at: new Date(session.updatedAt).toISOString(),
    source_name: session.sourceName ?? null,
    device_label: session.deviceLabel ?? null,
    video_bytes: 0,
    frame_count: session.frameCount ?? 0,
    accepted_count: session.acceptedCount ?? 0,
    target_count: session.targetCount ?? TARGET_FRAME_COUNT,
    saved_embedding_count: session.savedEmbeddingCount ?? 0,
    template_embedding_count: session.templateEmbeddingCount ?? 0,
    quality_score: session.qualityScore ?? null,
    latest_rejection_reason: session.latestRejectionReason ?? null,
    error: session.error ?? null,
    coverage: [],
  };
}

function ConvexStudentCapture({ onNavigate, ux = "standard" }: { onNavigate: (route: AppRoute) => void; ux?: CaptureUx }) {
  const createSession = useMutation(api.enrollment.createSession);
  const createUploadUrls = useAction(api.r2.createFrameUploadUrls);
  const markFramesUploaded = useMutation(api.enrollment.markFramesUploaded);

  async function uploadFrames(
    frames: CapturedFrame[],
    label: string,
    setSession: (session: StudentEnrollmentSession | null) => void,
    setUploadProgress: (progress: UploadProgress) => void,
  ) {
    setUploadProgress({ phase: "creating", message: "Connecting to system...", current: 0, total: frames.length });
    const sessionId = await promiseWithTimeout(
      createSession({
        studentId: label,
        sourceName: "Student web app",
        deviceLabel: navigator.userAgent.slice(0, 120),
        targetCount: TARGET_FRAME_COUNT,
      }),
      20000,
      "Connecting to system..."
    );
    const baseSession: StudentEnrollmentSession = {
      session_id: sessionId,
      label,
      status: "uploading",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      source_name: "Student web app",
      device_label: navigator.userAgent.slice(0, 120),
      video_bytes: 0,
      frame_count: 0,
      accepted_count: 0,
      target_count: TARGET_FRAME_COUNT,
      saved_embedding_count: 0,
      template_embedding_count: 0,
      quality_score: null,
      latest_rejection_reason: null,
      error: null,
      coverage: [],
    };
    setSession(baseSession);
    setUploadProgress({ phase: "preparing", message: "Preparing photos...", current: 0, total: frames.length });
    const uploadPlan = await promiseWithTimeout(
      createUploadUrls({
        sessionId: sessionId as Id<"enrollmentSessions">,
        frames: frames.map((frame) => ({
          contentType: frame.blob.type || "image/jpeg",
          poseBucket: frame.step,
          timestampMs: frame.timestampMs,
          guidance: compactGuidanceMetadata(frame.guidance),
        })),
      }),
      20000,
      "Preparing photos..."
    );
    for (const [index, upload] of uploadPlan.uploads.entries()) {
      setUploadProgress({
        phase: "uploading",
        message: "Uploading photos...",
        current: index,
        total: uploadPlan.uploads.length,
        detail: `${index + 1}/${uploadPlan.uploads.length}`,
      });
      const response = await fetchWithTimeout(upload.url, {
        method: "PUT",
        headers: { "Content-Type": upload.contentType },
        body: frames[index].blob,
      }, 30000);
      if (!response.ok) throw new Error(`Upload failed for photo ${index + 1}`);
      setUploadProgress({
        phase: "uploading",
        message: "Uploading photos...",
        current: index + 1,
        total: uploadPlan.uploads.length,
        detail: `${index + 1}/${uploadPlan.uploads.length}`,
      });
    }
    setUploadProgress({ phase: "marking", message: "Saving photos...", current: frames.length, total: frames.length });
    await promiseWithTimeout(
      markFramesUploaded({
        sessionId: sessionId as Id<"enrollmentSessions">,
        frames: uploadPlan.uploads.map((upload, index) => ({
          objectKey: upload.objectKey,
          sizeBytes: frames[index].blob.size,
        })),
      }),
      20000,
      "Saving photos..."
    );
    setSession({
      ...baseSession,
      status: "uploaded",
      video_bytes: frames.reduce((total, frame) => total + frame.blob.size, 0),
      frame_count: frames.length,
      updated_at: new Date().toISOString(),
    });
    setUploadProgress({
      phase: "uploaded",
      message: "Photos uploaded! Processing...",
      current: frames.length,
      total: frames.length,
    });
  }

  return <StudentCapture onNavigate={onNavigate} storageMode="convex-r2" uploadFramesOverride={uploadFrames} ux={ux} />;
}

function Station({ onNavigate, storageMode }: { onNavigate: (route: AppRoute) => void; storageMode: "fastapi" | "convex-r2" }) {
  const [health, setHealth] = useState<HealthState>("checking");
  const [sessions, setSessions] = useState<StudentEnrollmentSession[]>([]);
  const [lastRefresh, setLastRefresh] = useState<string | null>(null);
  const [phoneApiBase, setPhoneApiBase] = useState("Detecting laptop IP...");
  const studentUrl = `${window.location.origin}/student`;

  const activeSession = useMemo(
    () => sessions.find((session) => ["processing", "waiting_for_video"].includes(session.status)) ?? sessions[0] ?? null,
    [sessions]
  );

  async function refresh() {
    try {
      const [healthResponse, sessionsResponse, configResponse] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/student-enrollment/sessions`),
        fetch(`${API_BASE}/api/student-enrollment/client-config`)
      ]);
      setHealth(healthResponse.ok ? "ready" : "offline");
      if (configResponse.ok) {
        const config = (await configResponse.json()) as ClientConfig;
        setPhoneApiBase(config.recommended_api_base ?? "http://YOUR_LAPTOP_IP:8000");
      }
      if (sessionsResponse.ok) {
        const payload = (await sessionsResponse.json()) as { sessions?: StudentEnrollmentSession[] };
        setSessions(payload.sessions ?? []);
      }
      setLastRefresh(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
    } catch {
      setHealth("offline");
    }
  }

  useEffect(() => {
    void refresh();
    const interval = window.setInterval(() => void refresh(), 1200);
    return () => window.clearInterval(interval);
  }, []);

  return (
    <main className="station-shell">
      {storageMode === "convex-r2" ? <ConvexStationBridge setSessions={setSessions} /> : null}
      <header className="station-header">
        <div>
          <p>SmartCampus ID</p>
          <h1>Enrollment Station</h1>
        </div>
        <div className="header-actions">
          <button className="ghost-button" onClick={() => onNavigate("student")}>Open enrollment</button>
          <div className={`health-pill ${storageMode === "convex-r2" ? "ready" : health}`}>
            <span />{storageMode === "convex-r2" ? "Convex ready" : health === "ready" ? "Backend ready" : health}
          </div>
        </div>
      </header>

      <section className="hero-panel">
        <div>
          <span className="eyebrow">Student web link</span>
          <div style={{ display: "flex", flexDirection: "column", gap: "4px", margin: "8px 0" }}>
            <strong>Enrollment: {studentUrl}</strong>
          </div>
          <p>Open this on the phone browser for the web enrollment flow. Use the Vercel HTTPS URL once deployed; local LAN HTTP can block iPhone camera.</p>
        </div>
        <div className="hero-side">
          <span>{storageMode === "convex-r2" ? "Storage" : "API"}</span>
          <code>{storageMode === "convex-r2" ? "Convex + R2 direct upload" : phoneApiBase}</code>
          <button className="refresh-button" onClick={() => void refresh()}>Refresh</button>
        </div>
      </section>

      {activeSession ? <ActiveSession session={activeSession} /> : (
        <section className="empty-panel">
          <h2>Waiting for a student</h2>
          <p>Start enrollment from the student view. Sessions appear here as soon as frames are uploaded.</p>
        </section>
      )}

      <section className="session-list">
        <div className="section-head">
          <h2>Recent Sessions</h2>
          <span>{lastRefresh ? `Updated ${lastRefresh}` : "Not refreshed yet"}</span>
        </div>
        {sessions.length ? (
          <div className="session-grid">
            {sessions.map((session) => <SessionCard key={session.session_id} session={session} />)}
          </div>
        ) : <div className="empty-list">No enrollment sessions yet.</div>}
      </section>
    </main>
  );
}

function StudentCapture({
  onNavigate,
  storageMode,
  uploadFramesOverride,
  ux = "standard",
}: {
  onNavigate: (route: AppRoute) => void;
  storageMode: "fastapi" | "convex-r2";
  ux?: CaptureUx;
  uploadFramesOverride?: (
    frames: CapturedFrame[],
    label: string,
    setSession: (session: StudentEnrollmentSession | null) => void,
    setUploadProgress: (progress: UploadProgress) => void,
  ) => Promise<void>;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cameraRef = useRef<HTMLElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureFlashTimeoutRef = useRef<number | null>(null);
  const captureFlashRef = useRef<string | null>(null);
  const startedAtRef = useRef<number>(0);
  const previousLandmarksRef = useRef<any[] | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const activeStepIndexRef = useRef(0);
  const landmarkerRef = useRef<Awaited<ReturnType<typeof loadFaceLandmarker>> | null>(null);
  const framesRef = useRef<CapturedFrame[]>([]);
  const uploadingRef = useRef(false);
  const capturingRef = useRef(false);
  const sweepCanvasesRef = useRef<Record<string, HTMLCanvasElement>>({});
  const sweepBestScoresRef = useRef<Record<string, number>>({});
  const sweepMetadataRef = useRef<Record<string, FaceGuidanceResult>>({});
  const sweepTimerRef = useRef<number | null>(null);
  const onboardingVideoRef = useRef<HTMLVideoElement | null>(null);
  const [onboardingVideoEnded, setOnboardingVideoEnded] = useState(false);
  const [sweepCapturedBuckets, setSweepCapturedBuckets] = useState<string[]>([]);
  const [sweepOnboardingStarted, setSweepOnboardingStarted] = useState(false);
  const [sweepRetryPresents, setSweepRetryPresents] = useState(false);
  const [sweepMissingBuckets, setSweepMissingBuckets] = useState<string[]>([]);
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
    setSweepCapturedBuckets([]);

    setNameConfirmed(false);
    setStudentId("");
    setSession(null);
    setSweepOnboardingStarted(false);
    setError(null);
    setAcceptedFrameCount(0);
    setUploadProgress({
      phase: "idle",
      message: "Waiting to capture",
      current: 0,
      total: TARGET_FRAME_COUNT,
    });
    void startCamera();
  }
  const [cameraMode, setCameraMode] = useState<string>("Camera starting");
  const [modelReady, setModelReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [activeStepIndex, setActiveStepIndex] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<StudentEnrollmentSession | null>(null);
  const [guidance, setGuidance] = useState<FaceGuidanceResult | null>(null);
  const [acceptedFrameCount, setAcceptedFrameCount] = useState(0);
  const [captureFlash, setCaptureFlash] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress>({
    phase: "idle",
    message: "Waiting to capture",
    current: 0,
    total: TARGET_FRAME_COUNT,
  });

  const activeStep = CAPTURE_STEPS[Math.min(activeStepIndex, CAPTURE_STEPS.length - 1)];
  let guidanceLabel = captureGuidanceLabel(capturing, guidance, activeStep, modelReady, cameraReady);
  if (ux === "sweep") {
    if (!capturing) {
      guidanceLabel = {
        primary: modelReady ? "Ready to Start" : cameraReady ? "Loading tracker..." : "Camera needed",
        secondary: "Tap 'I'm Ready' to begin",
      };
    } else if (!guidance) {
      guidanceLabel = { primary: "Loading face tracker", secondary: "" };
    } else {
      let primary = "Slowly sweep your face";
      let secondary = "";
      if (!sweepCapturedBuckets.includes("frontal")) {
        primary = "Look straight at the camera";
        secondary = "Frontal pose";
      } else if (!sweepCapturedBuckets.includes("left") || !sweepCapturedBuckets.includes("left_34")) {
        primary = "Slowly turn your head all the way left";
        secondary = "Left profile";
      } else if (!sweepCapturedBuckets.includes("right") || !sweepCapturedBuckets.includes("right_34")) {
        primary = "Slowly turn your head all the way right";
        secondary = "Right profile";
      } else if (!sweepCapturedBuckets.includes("up")) {
        primary = "Slowly tilt your chin up";
        secondary = "Lift chin";
      } else if (!sweepCapturedBuckets.includes("down")) {
        primary = "Slowly lower your chin";
        secondary = "Lower chin";
      } else {
        primary = "All angles captured!";
        secondary = "Uploading...";
      }
      guidanceLabel = { primary, secondary };
    }
  }

  const captureTone = uploading
    ? "busy"
    : ux === "sweep"
      ? (capturing && guidance && guidance.faceCount === 1 ? "ready" : "idle")
      : guidance?.guideOk
        ? "ready"
        : capturing && guidance
          ? "adjust"
          : modelReady
            ? "ready"
            : "idle";

  useEffect(() => {
    void startCamera();
    void loadFaceLandmarker()
      .then((landmarker) => {
        landmarkerRef.current = landmarker;
        setModelReady(true);
      })
      .catch((exc) => {
        setModelReady(false);
        setError(exc instanceof Error ? `Face guidance model failed to load: ${exc.message}` : "Face guidance model failed to load.");
      });
    return () => {
      stopGuidanceLoop();
      clearCaptureFlash();
      if (sweepTimerRef.current) {
        window.clearTimeout(sweepTimerRef.current);
      }
      const stream = videoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia(ENROLLMENT_CAMERA_CONSTRAINTS);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      const [videoTrack] = stream.getVideoTracks();
      setCameraMode(videoTrack ? formatCameraMode(videoTrack.getSettings(), videoRef.current) : "Camera ready");
      setCameraReady(true);
      setError(null);
    } catch (exc) {
      setCameraReady(false);
      setCameraMode("Camera unavailable");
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

  function clearCaptureFlash() {
    if (captureFlashTimeoutRef.current !== null) {
      window.clearTimeout(captureFlashTimeoutRef.current);
      captureFlashTimeoutRef.current = null;
    }
    captureFlashRef.current = null;
  }

  function startCapture(keepExisting = false) {
    if (!cameraReady || !modelReady || capturing || uploading) return;
    if (!keepExisting) {
      framesRef.current = [];
      setAcceptedFrameCount(0);
    }
    activeStepIndexRef.current = 0;
    previousLandmarksRef.current = null;
    stableSinceRef.current = null;
    startedAtRef.current = Date.now();
    setActiveStepIndex(0);
    clearCaptureFlash();
    captureFlashRef.current = null;
    setCaptureFlash(null);
    setGuidance(null);
    setSession(null);
    setError(null);
    setUploadProgress({ phase: "idle", message: "Capturing guided frames", current: 0, total: TARGET_FRAME_COUNT });
    setCapturing(true);
    capturingRef.current = true;
    uploadingRef.current = false;

    if (ux === "sweep") {
      if (!keepExisting) {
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
        setSweepCapturedBuckets([]);
      } else {
        setAcceptedFrameCount(sweepCapturedBuckets.length);
      }
    }

    rafRef.current = window.requestAnimationFrame(guidanceLoop);
  }

  useEffect(() => {
    if (nameConfirmed && cameraReady && modelReady && !capturing && !uploading && !session) {
      if (ux === "sweep") {
        if (sweepOnboardingStarted) {
          startCapture();
        }
      } else {
        startCapture();
      }
    }
  }, [nameConfirmed, cameraReady, modelReady, sweepOnboardingStarted]);

  async function guidanceLoop(now: number) {
    const videoElement = videoRef.current;
    const cameraElement = cameraRef.current;
    const landmarker = landmarkerRef.current;
    const target = CAPTURE_STEPS[activeStepIndexRef.current] || CAPTURE_STEPS[0];
    if (!videoElement || !landmarker || !target || videoElement.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !videoElement.videoWidth || !videoElement.videoHeight) {
      rafRef.current = window.requestAnimationFrame(guidanceLoop);
      return;
    }
    const analysis = analyzeFaceFrame(
      landmarker,
      videoElement,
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
        const noseMatch = ux === "nose-match";
        const meshStroke = captureActive ? "rgba(128, 255, 166, 0.34)" : "rgba(120, 199, 255, 0.25)";
        const anchorStroke = captureActive ? "rgba(128, 255, 166, 0.92)" : "rgba(120, 199, 255, 0.8)";
        const anchorFill = captureActive ? "#d9ffe1" : "#fff";
        const pointFill = captureActive ? "rgba(128, 255, 166, 0.62)" : "rgba(120, 199, 255, 0.45)";

        ctx.strokeStyle = meshStroke;
        ctx.lineWidth = noseMatch ? 0.25 : captureActive ? 0.55 : 0.4;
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
        if (noseMatch) {
          drawNoseMatchOverlay(ctx, analysis.result, target, videoElement, cameraElement, w, h, captureActive);
        } else {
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
      }
    } else if (overlayCanvasRef.current && !capturing) {
      const cvs = overlayCanvasRef.current;
      const ctx = cvs.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, cvs.width, cvs.height);
    }

    previousLandmarksRef.current = analysis.landmarks;
    stableSinceRef.current = analysis.stableSince;
    setGuidance(analysis.result);

    if (ux === "sweep") {
      if (!uploadingRef.current) {
        const res = analysis.result;
        const faceOk = res.faceCount === 1;
        const lightOk = res.brightnessMean >= 65 && res.brightnessMean <= 215;
        const blurOk = res.blurScore >= 24;
        const scaleOk = res.scale >= 0.20 && res.scale <= 0.68;
        const centerOk = res.centerOffset < 0.25;

        const qualityOk = faceOk && lightOk && blurOk && scaleOk && centerOk;

        if (qualityOk) {
          const yaw = res.yaw;
          const pitch = res.pitch;
          const roll = res.roll;

          const buckets: Array<{ bucket: PoseBucket; match: boolean; score: number }> = [
            {
              bucket: "frontal",
              match: yaw >= -12 && yaw <= 12 && pitch >= -14 && pitch <= 14 && roll >= -10 && roll <= 10,
              score: Math.max(0, Math.round(100 - (Math.abs(yaw) + Math.abs(pitch)))),
            },
            {
              bucket: "left_34",
              match: yaw >= -30 && yaw <= -14 && pitch >= -16 && pitch <= 16,
              score: Math.max(0, Math.round(100 - Math.abs(yaw - (-22)))),
            },
            {
              bucket: "left",
              match: yaw >= -65 && yaw <= -38 && pitch >= -16 && pitch <= 16,
              score: Math.min(100, Math.round((-yaw / 60) * 100)),
            },
            {
              bucket: "right_34",
              match: yaw >= 14 && yaw <= 30 && pitch >= -16 && pitch <= 16,
              score: Math.max(0, Math.round(100 - Math.abs(yaw - 22))),
            },
            {
              bucket: "right",
              match: yaw >= 38 && yaw <= 65 && pitch >= -16 && pitch <= 16,
              score: Math.min(100, Math.round((yaw / 60) * 100)),
            },
            {
              bucket: "up",
              match: pitch >= 20 && pitch <= 38 && yaw >= -16 && yaw <= 16,
              score: Math.min(100, Math.round((pitch / 30) * 100)),
            },
            {
              bucket: "down",
              match: pitch >= -38 && pitch <= -20 && yaw >= -16 && yaw <= 16,
              score: Math.min(100, Math.round((-pitch / 30) * 100)),
            },
          ];

          let updatedAny = false;
          for (const item of buckets) {
            if (item.match) {
              const currentBestScore = sweepBestScoresRef.current[item.bucket] ?? -999999;
              if (item.score > currentBestScore) {
                let canvas = sweepCanvasesRef.current[item.bucket];
                if (!canvas) {
                  canvas = document.createElement("canvas");
                  sweepCanvasesRef.current[item.bucket] = canvas;
                }
                canvas.width = videoElement.videoWidth;
                canvas.height = videoElement.videoHeight;
                const ctx = canvas.getContext("2d");
                if (ctx) {
                  ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
                  sweepBestScoresRef.current[item.bucket] = item.score;
                  sweepMetadataRef.current[item.bucket] = res;
                  updatedAny = true;
                }
              }
            }
          }

          if (updatedAny) {
            const capturedList = Object.keys(sweepMetadataRef.current);
            setSweepCapturedBuckets(capturedList);
            setAcceptedFrameCount(capturedList.length);

            setCaptureFlash("sweep-update");
            if (captureFlashTimeoutRef.current) window.clearTimeout(captureFlashTimeoutRef.current);
            captureFlashTimeoutRef.current = window.setTimeout(() => {
              setCaptureFlash(null);
              captureFlashTimeoutRef.current = null;
            }, 300);

            if (capturedList.length === TARGET_FRAME_COUNT) {
              void finishSweep();
              return;
            }
          }
        }
      }
      rafRef.current = window.requestAnimationFrame(guidanceLoop);
      return;
    }

    if (analysis.result.ok && !uploadingRef.current) {
      const captured = await captureAcceptedFrame(target, analysis.result);
      if (!captured) {
        rafRef.current = window.requestAnimationFrame(guidanceLoop);
        return;
      }
      const nextIndex = activeStepIndexRef.current + 1;
      activeStepIndexRef.current = nextIndex;
      previousLandmarksRef.current = null;
      stableSinceRef.current = null;
      setActiveStepIndex(Math.min(nextIndex, CAPTURE_STEPS.length - 1));
      if (nextIndex >= CAPTURE_STEPS.length) {
        void finishCapture();
        return;
      }
    }
    rafRef.current = window.requestAnimationFrame(guidanceLoop);
  }

  async function captureAcceptedFrame(step: CaptureStep, result: FaceGuidanceResult): Promise<boolean> {
    const video = videoRef.current;
    const canvas = canvasRef.current ?? document.createElement("canvas");
    canvasRef.current = canvas;
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth || !video.videoHeight) return false;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return false;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", ENROLLMENT_JPEG_QUALITY));
    if (!blob) return false;
    framesRef.current.push({ blob, step: step.uploadBucket, timestampMs: Date.now() - startedAtRef.current, guidance: result });
    setAcceptedFrameCount(framesRef.current.length);
    clearCaptureFlash();
    captureFlashRef.current = step.title;
    setCaptureFlash(step.title);
    captureFlashTimeoutRef.current = window.setTimeout(() => {
      captureFlashRef.current = null;
      setCaptureFlash(null);
      captureFlashTimeoutRef.current = null;
    }, 720);
    return true;
  }

  async function finishSweep() {
    if (uploadingRef.current) return;

    // Check if we are missing any slots before finalizing
    const required = ["frontal", "left_34", "left", "right_34", "right", "up", "down"];
    const missing = required.filter(b => !sweepBestScoresRef.current[b] || sweepBestScoresRef.current[b] === -999999);
    
    if (missing.length > 0) {
      setSweepMissingBuckets(missing);
      setSweepRetryPresents(true);
      stopGuidanceLoop();
      if (sweepTimerRef.current) {
        window.clearTimeout(sweepTimerRef.current);
        sweepTimerRef.current = null;
      }
      setCapturing(false);
      capturingRef.current = false;
      setGuidance(null);
      return;
    }

    uploadingRef.current = true;
    stopGuidanceLoop();
    if (sweepTimerRef.current) {
      window.clearTimeout(sweepTimerRef.current);
      sweepTimerRef.current = null;
    }
    setCapturing(false);
    capturingRef.current = false;
    setUploading(true);
    setGuidance(null);

    const buckets = ["frontal", "left_34", "left", "right_34", "right", "up", "down"];
    const uploadBuckets: CapturedFrame["step"][] = ["frontal", "left_34", "left", "right_34", "right", "vertical", "down"];
    const frames: CapturedFrame[] = [];

    const promises = buckets.map(async (bucket, index) => {
      const canvas = sweepCanvasesRef.current[bucket];
      const metadata = sweepMetadataRef.current[bucket];
      if (!canvas || !metadata) return;

      const blob = await new Promise<Blob | null>((resolve) => {
        canvas.toBlob(resolve, "image/jpeg", ENROLLMENT_JPEG_QUALITY);
      });
      if (blob) {
        frames.push({
          blob,
          step: uploadBuckets[index],
          timestampMs: Date.now() - startedAtRef.current,
          guidance: metadata,
        });
      }
    });

    await Promise.all(promises);

    framesRef.current = frames;
    setAcceptedFrameCount(frames.length);

    if (frames.length < 1) {
      setError("No face frames were captured. Please try again and ensure your face is clearly visible.");
      setUploading(false);
      uploadingRef.current = false;
      return;
    }

    const label = studentId.trim();
    if (!label) {
      setError("Enter your student ID before uploading.");
      setUploading(false);
      uploadingRef.current = false;
      return;
    }

    if (storageMode === "convex-r2") {
      if (!uploadFramesOverride) {
        setError("Convex/R2 upload mode is not ready.");
        setUploading(false);
        uploadingRef.current = false;
        return;
      }
      try {
        await uploadFramesOverride(frames, label, setSession, setUploadProgress);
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
      return;
    }
    await uploadFrames(frames);
  }

  async function finishCapture() {
    if (!capturing && !framesRef.current.length) return;
    const label = studentId.trim();
    if (!label) {
      setError("Enter your student ID before uploading.");
      return;
    }
    stopGuidanceLoop();
    setCapturing(false);
    capturingRef.current = false;
    uploadingRef.current = true;
    setGuidance(null);
    if (framesRef.current.length < TARGET_FRAME_COUNT) {
      setError(`Captured ${framesRef.current.length}/${TARGET_FRAME_COUNT} required poses. Try again and hold each pose until the ring fills.`);
      return;
    }
    if (storageMode === "convex-r2") {
      if (!uploadFramesOverride) {
        setError("Convex/R2 upload mode is not ready.");
        return;
      }
      setUploading(true);
      try {
        await uploadFramesOverride(framesRef.current, label, setSession, setUploadProgress);
      } catch (exc) {
        setUploadProgress({
          phase: "failed",
          message: "Upload failed",
          current: uploadProgress.current,
          total: uploadProgress.total || TARGET_FRAME_COUNT,
          detail: exc instanceof Error ? exc.message : "Convex/R2 upload failed",
        });
        setError(exc instanceof Error ? exc.message : "Convex/R2 upload failed");
      } finally {
        setUploading(false);
      }
      return;
    }
    await uploadFrames(framesRef.current);
  }

  async function uploadFrames(frames: CapturedFrame[]) {
    setUploading(true);
    setError(null);
    setUploadProgress({ phase: "creating", message: "Connecting to system...", current: 0, total: frames.length });
    const label = studentId.trim();
    if (!label) {
      setUploading(false);
      setError("Enter your student ID before uploading.");
      return;
    }
    try {
      const sessionForm = new FormData();
      sessionForm.append("label", label);
      sessionForm.append("source_name", "Student web app");
      sessionForm.append("device_label", navigator.userAgent.slice(0, 120));
      const createResponse = await fetch(`${API_BASE}/api/student-enrollment/sessions`, { method: "POST", body: sessionForm });
      const createPayload = await createResponse.json();
      if (!createResponse.ok) throw new Error("Could not prepare enrollment");
      const created = createPayload.session as StudentEnrollmentSession;
      setSession(created);
      setUploadProgress({ phase: "uploading", message: "Uploading photos...", current: 0, total: frames.length });

      const frameForm = new FormData();
      frameForm.append("challenge_timeline_json", JSON.stringify(buildTimelineFromFrames(frames)));
      frames.forEach((frame, index) => frameForm.append("frames", frame.blob, `${label}-${String(index).padStart(2, "0")}.jpg`));
      const uploadResponse = await fetch(`${API_BASE}/api/student-enrollment/sessions/${created.session_id}/frames`, {
        method: "POST",
        body: frameForm
      });
      const uploadPayload = await uploadResponse.json();
      if (!uploadResponse.ok) throw new Error("Upload failed");
      setSession(uploadPayload.session as StudentEnrollmentSession);
      setUploadProgress({ phase: "processing", message: "Photos uploaded! Processing...", current: frames.length, total: frames.length });
      void pollSession(created.session_id);
    } catch (exc) {
      setUploadProgress({
        phase: "failed",
        message: "Upload failed",
        current: uploadProgress.current,
        total: uploadProgress.total || frames.length,
        detail: exc instanceof Error ? exc.message : "Upload failed",
      });
      setError(exc instanceof Error ? exc.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function pollSession(sessionId: string) {
    for (let attempt = 0; attempt < 90; attempt += 1) {
      const response = await fetch(`${API_BASE}/api/student-enrollment/sessions/${sessionId}`);
      if (response.ok) {
        const payload = await response.json() as { session: StudentEnrollmentSession };
        setSession(payload.session);
        if (payload.session.status === "processing") {
          setUploadProgress({ phase: "processing", message: "Processing your enrollment...", current: payload.session.accepted_count, total: payload.session.target_count });
        }
        if (payload.session.status === "completed") {
          setUploadProgress({ phase: "completed", message: "Enrollment completed successfully!", current: payload.session.saved_embedding_count, total: payload.session.target_count });
        }
        if (payload.session.status === "failed") {
          setUploadProgress({ phase: "failed", message: "Processing failed", current: payload.session.accepted_count, total: payload.session.target_count, detail: payload.session.error ?? payload.session.latest_rejection_reason ?? undefined });
        }
        if (!["waiting_for_video", "processing"].includes(payload.session.status)) return;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
    }
  }

  return (
    <main className="student-shell">
      <section className={`phone-camera ${captureTone}`} ref={cameraRef}>
        <video ref={videoRef} className="student-video" muted playsInline />
        <div className="camera-scrim" />
        <div className="phone-topbar">
          <button onClick={() => onNavigate("station")}>Station</button>
          <strong>{nameConfirmed ? studentId.trim() || "Student" : "SmartCampus ID"}</strong>
        </div>
        <div className={`capture-frame ${captureFlash ? "captured" : ""}`} aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
        </div>
        {captureFlash ? <div className="capture-flash" key={captureFlash} /> : null}
        <canvas className="tracker-overlay" aria-hidden="true" ref={overlayCanvasRef} />
        <div className={capturing ? `student-guidance active ${ux === "nose-match" ? "nose-match" : ux === "sweep" ? "sweep" : ""}` : "student-guidance idle"}>
          {capturing && guidance ? (
            <>
              <ProgressDots total={TARGET_FRAME_COUNT} completed={acceptedFrameCount} current={ux === "sweep" ? -1 : activeStepIndex} />
              {ux === "standard" ? <PoseMeter guidance={guidance} step={activeStep} /> : null}
            </>
          ) : null}
          <span className={(ux === "sweep" ? (guidance && guidance.faceCount === 1) : guidance?.ok) ? "ready" : "adjust"}>
            {guidanceLabel.primary}
          </span>
          {guidanceLabel.secondary ? (
            <small className="guidance-secondary">{guidanceLabel.secondary}</small>
          ) : null}
        </div>
        {!nameConfirmed ? (
          <div className="name-gate">
            <div>
              <span>Student ID</span>
              <input
                value={studentId}
                onChange={(event) => setStudentId(event.target.value)}
                placeholder="Type your ID"
                autoComplete="name"
                autoFocus
              />
              <button
                disabled={!studentId.trim()}
                onClick={() => {
                  setNameConfirmed(true);
                  setError(null);
                }}
              >
                Continue
              </button>
            </div>
          </div>
        ) : null}

        {nameConfirmed && !sweepOnboardingStarted && ux === "sweep" ? (
          <div className="sweep-onboarding">
            <div className="sweep-video-wrapper">
              <video
                ref={onboardingVideoRef}
                className="sweep-video-preview"
                src="/sweep-instructional.mp4"
                autoPlay
                muted
                playsInline
                onEnded={handleVideoEnded}
              />
              {onboardingVideoEnded && (
                <div className="sweep-video-done-overlay">
                  <div className="done-icon">✓</div>
                  <span>Enrollment Done</span>
                </div>
              )}
            </div>
            <button
              className="sweep-ready-btn"
              disabled={!cameraReady || !modelReady}
              onClick={() => {
                setSweepOnboardingStarted(true);
              }}
            >
              {!cameraReady || !modelReady ? "Loading..." : "I'm Ready"}
            </button>
          </div>
        ) : null}

        {sweepRetryPresents && ux === "sweep" ? (
          <div className="sweep-retry-overlay">
            <div className="sweep-retry-card">
              <h3>We missed a few angles</h3>
              <p>To ensure high accuracy, we need you to retry the following poses:</p>
              <div className="sweep-missed-list">
                {sweepMissingBuckets.map(b => (
                  <span key={b} className="sweep-missed-badge">
                    {b === "up" ? "Chin Lift" : b === "down" ? "Chin Down" : b === "left_34" ? "Partial Left" : b === "right_34" ? "Partial Right" : b === "left" ? "Full Left" : b === "right" ? "Full Right" : "Frontal"}
                  </span>
                ))}
              </div>
              <div className="sweep-retry-actions">
                <button className="btn-retry-missing" onClick={() => {
                  setSweepRetryPresents(false);
                  startCapture(true); // Keep existing captured frames
                }}>
                  Retry Missing Poses
                </button>
                <button className="btn-restart-full" onClick={() => {
                  setSweepRetryPresents(false);
                  startCapture(false); // Restart from scratch
                }}>
                  Restart Full Sweep
                </button>
              </div>
            </div>
          </div>
        ) : null}

        {/* Full screen upload progress */}
        {(uploading || (session && ["created", "uploading"].includes(session.status))) && !error && (
          <div className="sweep-upload-overlay">
            <div className="upload-card">
              <UploadProgressPanel progress={uploadProgress} uploading={uploading} capturedCount={acceptedFrameCount} />
            </div>
          </div>
        )}

        {/* Full screen error screen if something goes wrong */}
        {error && (
          <div className="sweep-error-overlay">
            <div className="error-card">
              <div className="error-icon">✕</div>
              <h2>Enrollment Failed</h2>
              <p>{error}</p>
              <button onClick={resetEnrollmentState} className="error-btn">
                Try Again
              </button>
            </div>
          </div>
        )}

        {/* Full screen success screen when enrollment succeeds (uploaded, processing, or completed) */}
        {session && ["uploaded", "processing", "completed"].includes(session.status) && (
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

function captureGuidanceLabel(
  capturing: boolean,
  guidance: FaceGuidanceResult | null,
  step: CaptureStep,
  modelReady: boolean,
  cameraReady: boolean,
): { primary: string; secondary: string } {
  if (!capturing) {
    const status = modelReady ? "Tracker ready" : cameraReady ? "Loading tracker" : "Camera needed";
    return { primary: status, secondary: "" };
  }
  if (!guidance) return { primary: "Loading face tracker", secondary: "" };

  if (!guidance.guideOk) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    if (guidance.scale > 0 && guidance.scale < scaleRange[0]) return { primary: "Move closer", secondary: step.title };
    if (guidance.scale > scaleRange[1]) return { primary: "Step back", secondary: step.title };
  }
  return { primary: guidance.prompt, secondary: step.title };
}

function poseVisualCue(guidance: FaceGuidanceResult | null, step: CaptureStep): { symbol: string; tone: string } {
  if (guidance) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    if (guidance.scale > 0 && guidance.scale < scaleRange[0]) return { symbol: "+", tone: "closer" };
    if (guidance.scale > scaleRange[1]) return { symbol: "-", tone: "back" };
  }
  if (guidance && guidance.centerOffset > 0.22) return { symbol: "◎", tone: "center" };
  if (step.bucket === "left" || step.bucket === "left_34") return { symbol: "←", tone: "turn" };
  if (step.bucket === "right" || step.bucket === "right_34") return { symbol: "→", tone: "turn" };
  if (step.bucket === "up") return { symbol: "↑", tone: "turn" };
  return { symbol: "◎", tone: "center" };
}

function PoseMeter({ guidance, step }: { guidance: FaceGuidanceResult; step: CaptureStep }) {
  const smoothedPctRef = useRef<number | null>(null);
  const smoothedStepRef = useRef<string | null>(null);
  if (!guidance.guideOk) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    const scaleTooSmall = guidance.scale > 0 && guidance.scale < scaleRange[0];
    const scaleTooLarge = guidance.scale > scaleRange[1];
    const distanceMarkerPct = guidance.scale > 0
      ? percentInRange(guidance.scale, [0.20, 0.76])
      : 50;
    const frameMode = !scaleTooSmall && !scaleTooLarge;
    const markerSymbol = scaleTooSmall ? "+" : scaleTooLarge ? "−" : "◎";
    const markerScore = frameMode ? 0.45 : scoreRangeFit(guidance.scale, scaleRange, 0.18);
    const markerHue = Math.round(30 + markerScore * 100);
    const markerStyle = {
      left: `${frameMode ? 50 : distanceMarkerPct}%`,
      "--marker-color": `hsl(${markerHue} 88% 58%)`,
      "--marker-glow": `hsla(${markerHue} 88% 58% / .34)`,
    } as CSSProperties;
    return (
      <div className="pose-meter horizontal framing" aria-hidden="true">
        <span className="pose-meter-track">
          {!frameMode ? (
            <i
              className="pose-meter-zone"
              style={{ left: `${percentInRange(scaleRange[0], [0.20, 0.76])}%`, width: `${percentInRange(scaleRange[1], [0.20, 0.76]) - percentInRange(scaleRange[0], [0.20, 0.76])}%` }}
            />
          ) : null}
          <b className="pose-meter-center" />
          <em className="pose-meter-marker" style={markerStyle}>{markerSymbol}</em>
        </span>
        <small className="pose-meter-label">{frameMode ? "Frame" : "Distance"}</small>
      </div>
    );
  }
  const vertical = step.bucket === "up";
  const value = vertical ? guidance.pitch : guidance.yaw;
  const target = vertical ? step.pitch : step.yaw;
  const domain: [number, number] = vertical ? [-48, 48] : [-58, 58];
  const rawMarkerPct = vertical ? 100 - percentInRange(value, domain) : percentInRange(value, domain);
  if (smoothedStepRef.current !== step.id) {
    smoothedStepRef.current = step.id;
    smoothedPctRef.current = rawMarkerPct;
  } else {
    const previous = smoothedPctRef.current ?? rawMarkerPct;
    smoothedPctRef.current = Math.abs(rawMarkerPct - previous) > 40
      ? rawMarkerPct
      : previous + (rawMarkerPct - previous) * 0.18;
  }
  const markerPct = smoothedPctRef.current ?? rawMarkerPct;
  const targetStart = vertical ? 100 - percentInRange(target[0], domain) : percentInRange(target[0], domain);
  const targetEnd = vertical ? 100 - percentInRange(target[1], domain) : percentInRange(target[1], domain);
  const inTarget = value >= target[0] && value <= target[1];
  const angleScore = scoreRangeFit(value, target, vertical ? 18 : 24);
  const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
  const distanceScore = scoreRangeFit(guidance.scale, scaleRange, 0.18);
  const markerScore = Math.min(angleScore, distanceScore);
  const markerHue = Math.round(5 + markerScore * 130);
  const scaleOk = guidance.scale >= scaleRange[0] && guidance.scale <= scaleRange[1];
  const markerSymbol = !scaleOk
    ? (guidance.scale < 0.32 ? "+" : "−")
    : guidance.holdProgress > 0 ? "✓"
    : vertical
      ? (value < (target[0] + target[1]) / 2 ? "↑" : "↓")
      : (value < (target[0] + target[1]) / 2 ? "→" : "←");
  const holdProgress = guidance.holdProgress ?? 0;
  const holdCircumference = 2 * Math.PI * 15;
  const markerStyle: CSSProperties & Record<`--${string}`, string> = {
    ...(vertical ? { top: `${markerPct}%` } : { left: `${markerPct}%` }),
    "--marker-color": `hsl(${markerHue} 88% 58%)`,
    "--marker-glow": `hsla(${markerHue} 88% 58% / .38)`,
  };

  return (
    <div className={`pose-meter ${vertical ? "vertical" : "horizontal"} ${guidance.guideOk ? "guide-ok" : ""} ${guidance.guideOk && inTarget ? "matched" : ""}`} aria-hidden="true">
      <span className="pose-meter-track">
        <i
          className="pose-meter-zone"
          style={vertical
            ? { top: `${Math.min(targetStart, targetEnd)}%`, height: `${Math.abs(targetEnd - targetStart)}%` }
            : { left: `${Math.min(targetStart, targetEnd)}%`, width: `${Math.abs(targetEnd - targetStart)}%` }}
        />
        <b className="pose-meter-center" />
        <em className="pose-meter-marker" style={markerStyle}>
          {markerSymbol}
          {holdProgress > 0 && holdProgress < 1 ? (
            <svg className="hold-arc" viewBox="0 0 36 36">
              <circle
                cx="18" cy="18" r="15"
                strokeDasharray={`${holdProgress * holdCircumference} ${holdCircumference}`}
              />
            </svg>
          ) : null}
        </em>
      </span>
      <small className="pose-meter-label">{vertical ? "Tilt" : "Turn"}</small>
    </div>
  );
}

function ProgressDots({ total, completed, current }: { total: number; completed: number; current: number }) {
  return (
    <div className="progress-dots" aria-hidden="true">
      {Array.from({ length: total }, (_, i) => (
        <i key={i} className={i < completed ? "done" : i === current ? "active" : ""} />
      ))}
    </div>
  );
}

function percentInRange(value: number, range: [number, number]): number {
  const pct = ((value - range[0]) / (range[1] - range[0])) * 100;
  return Math.max(0, Math.min(100, pct));
}

function scoreRangeFit(value: number, range: [number, number], falloff: number): number {
  if (value >= range[0] && value <= range[1]) return 1;
  const distance = value < range[0] ? range[0] - value : value - range[1];
  return Math.max(0, Math.min(1, 1 - distance / falloff));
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

function ActiveSession({ session }: { session: StudentEnrollmentSession }) {
  return (
    <section className={`active-session ${session.status}`}>
      <div className="session-main">
        <div className="session-title-row">
          <div><span>Current session</span><h2>{session.label}</h2></div>
          <em>{statusLabel(session.status)}</em>
        </div>
        <p>{getStatusCopy(session)}</p>
        <CoverageRow coverage={session.coverage} />
      </div>
      <div className="metric-stack">
        <Metric label="Accepted" value={`${session.accepted_count}/${session.target_count}`} />
        <Metric label="Saved" value={String(session.saved_embedding_count)} />
        <Metric label="Quality" value={session.quality_score === null ? "--" : String(session.quality_score)} />
        <Metric label="Payload" value={formatBytes(session.video_bytes)} />
      </div>
    </section>
  );
}

function CoverageRow({ coverage }: { coverage: CoverageBucket[] }) {
  return (
    <div className="coverage-row">
      {coverage.length ? coverage.map((bucket) => (
        <div key={bucket.bucket} className={bucket.completed ? "coverage complete" : "coverage"}>
          <span>{formatBucket(bucket.bucket)}</span>
          <strong>{bucket.accepted}/{bucket.target}</strong>
        </div>
      )) : <div className="coverage pending"><span>Coverage</span><strong>Waiting</strong></div>}
    </div>
  );
}

function SessionCard({ session }: { session: StudentEnrollmentSession }) {
  return (
    <article className={`session-card ${session.status}`}>
      <div className="card-head">
        <div><span>{session.session_id}</span><strong>{session.label}</strong></div>
        <em>{statusLabel(session.status)}</em>
      </div>
      <div className="card-metrics">
        <Metric label="Accepted" value={`${session.accepted_count}/${session.target_count}`} />
        <Metric label="Saved" value={String(session.saved_embedding_count)} />
        <Metric label="Payload" value={formatBytes(session.video_bytes)} />
      </div>
      <p>{session.error ?? session.latest_rejection_reason ?? `${session.source_name ?? "phone"} ${session.device_label ?? ""}`}</p>
      <footer><span>Created {formatTime(session.created_at)}</span><span>Updated {formatTime(session.updated_at)}</span></footer>
    </article>
  );
}

function SessionMini({ session }: { session: StudentEnrollmentSession }) {
  const uploadedCount = session.frame_count || session.target_count;
  const detail =
    session.status === "uploaded"
      ? `${uploadedCount}/${session.target_count} frames uploaded · waiting for desktop`
      : session.status === "uploading"
        ? `${uploadedCount}/${session.target_count} frames reserved`
        : `${session.accepted_count}/${session.target_count} accepted · ${session.saved_embedding_count} saved`;
  return (
    <div className={`session-mini ${session.status}`}>
      <strong>{statusLabel(session.status)}</strong>
      <span>{detail}</span>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>;
}
