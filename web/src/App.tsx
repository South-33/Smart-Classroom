import { useEffect, useMemo, useRef, useState } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";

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
type CapturedFrame = { blob: Blob; step: string; timestampMs: number };
type CaptureStep = { bucket: string; title: string; instruction: string; durationMs: number };
type GuidanceSnapshot = {
  ok: boolean;
  status: "ready" | "adjust" | "missing_model";
  prompt: string;
  brightness: number;
  sharpness: number;
  stability: number;
  model: "basic-camera-quality" | "face-landmarker";
};

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://127.0.0.1:8000";
const CONVEX_URL = import.meta.env.VITE_CONVEX_URL as string | undefined;
const CAPTURE_STEPS: CaptureStep[] = [
  { bucket: "frontal", title: "Center", instruction: "Look straight ahead and hold still", durationMs: 2400 },
  { bucket: "left", title: "Left", instruction: "Turn your head slightly left", durationMs: 2400 },
  { bucket: "right", title: "Right", instruction: "Turn your head slightly right", durationMs: 2400 },
  { bucket: "vertical", title: "Tilt", instruction: "Tilt up or down", durationMs: 1800 },
  { bucket: "depth", title: "Distance", instruction: "Move closer or farther", durationMs: 1800 }
];

function formatBucket(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Tilt";
  if (bucket === "depth") return "Depth";
  return bucket;
}

function formatBytes(bytes: number): string {
  if (!bytes) return "--";
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function statusLabel(status: string): string {
  return status.replaceAll("_", " ");
}

function buildTimeline(): Array<{ bucket: string; start_ms: number; end_ms: number }> {
  let cursor = 0;
  return CAPTURE_STEPS.map((step) => {
    const startMs = cursor;
    cursor += step.durationMs;
    return { bucket: step.bucket, start_ms: startMs, end_ms: cursor };
  });
}

function totalCaptureMs() {
  return CAPTURE_STEPS.reduce((total, step) => total + step.durationMs, 0);
}

function getStatusCopy(session: StudentEnrollmentSession): string {
  if (session.status === "waiting_for_video") return "Phone connected. Waiting for accepted frames.";
  if (session.status === "processing") return "Laptop is running face detection, PAD, pose checks, and AdaFace embedding.";
  if (session.status === "completed") return `${session.saved_embedding_count} embeddings saved for this student.`;
  if (session.status === "failed") return session.error ?? session.latest_rejection_reason ?? "Enrollment failed.";
  return session.source_name ?? "Session active.";
}

function evaluateGuidanceFrame(canvas: HTMLCanvasElement): GuidanceSnapshot {
  const sampleCanvas = document.createElement("canvas");
  sampleCanvas.width = 120;
  sampleCanvas.height = 90;
  const sampleContext = sampleCanvas.getContext("2d", { willReadFrequently: true });
  if (!sampleContext) {
    return {
      ok: false,
      status: "adjust",
      prompt: "Camera analysis is unavailable.",
      brightness: 0,
      sharpness: 0,
      stability: 0,
      model: "basic-camera-quality"
    };
  }
  sampleContext.drawImage(canvas, 0, 0, sampleCanvas.width, sampleCanvas.height);
  const { data } = sampleContext.getImageData(0, 0, sampleCanvas.width, sampleCanvas.height);
  let luminanceTotal = 0;
  let sharpnessTotal = 0;
  let samples = 0;
  for (let y = 1; y < sampleCanvas.height; y += 1) {
    for (let x = 1; x < sampleCanvas.width; x += 1) {
      const index = (y * sampleCanvas.width + x) * 4;
      const left = index - 4;
      const up = index - sampleCanvas.width * 4;
      const lum = data[index] * 0.299 + data[index + 1] * 0.587 + data[index + 2] * 0.114;
      const leftLum = data[left] * 0.299 + data[left + 1] * 0.587 + data[left + 2] * 0.114;
      const upLum = data[up] * 0.299 + data[up + 1] * 0.587 + data[up + 2] * 0.114;
      luminanceTotal += lum;
      sharpnessTotal += Math.abs(lum - leftLum) + Math.abs(lum - upLum);
      samples += 1;
    }
  }
  const brightness = luminanceTotal / Math.max(samples, 1);
  const sharpness = sharpnessTotal / Math.max(samples, 1);
  const brightnessOk = brightness >= 55 && brightness <= 215;
  const sharpnessOk = sharpness >= 7;
  const ok = brightnessOk && sharpnessOk;
  const prompt = !brightnessOk
    ? brightness < 55 ? "Move toward brighter light." : "Move away from harsh light."
    : !sharpnessOk
      ? "Hold still. The image is soft."
      : "Good frame quality. Hold steady.";
  return {
    ok,
    status: ok ? "ready" : "adjust",
    prompt,
    brightness: Math.round(brightness),
    sharpness: Math.round(sharpness * 10) / 10,
    stability: ok ? 1 : 0,
    model: "basic-camera-quality"
  };
}

export default function App() {
  if (CONVEX_URL) {
    return (
      <ConvexProvider client={new ConvexReactClient(CONVEX_URL)}>
        <RoutedApp storageMode="convex-r2" />
      </ConvexProvider>
    );
  }
  return <RoutedApp storageMode="fastapi" />;
}

function RoutedApp({ storageMode }: { storageMode: "fastapi" | "convex-r2" }) {
  const [route, setRoute] = useState(() => window.location.pathname.includes("student") ? "student" : "station");

  function navigate(nextRoute: "station" | "student") {
    window.history.pushState(null, "", `/${nextRoute}`);
    setRoute(nextRoute);
  }

  useEffect(() => {
    const onPopState = () => setRoute(window.location.pathname.includes("student") ? "student" : "station");
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  return route === "student"
    ? storageMode === "convex-r2"
      ? <ConvexStudentCapture onNavigate={navigate} />
      : <StudentCapture onNavigate={navigate} storageMode="fastapi" />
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
    accepted_count: session.acceptedCount ?? 0,
    target_count: session.targetCount ?? 8,
    saved_embedding_count: session.savedEmbeddingCount ?? 0,
    template_embedding_count: session.templateEmbeddingCount ?? 0,
    quality_score: session.qualityScore ?? null,
    latest_rejection_reason: session.latestRejectionReason ?? null,
    error: session.error ?? null,
    coverage: [],
  };
}

function ConvexStudentCapture({ onNavigate }: { onNavigate: (route: "station" | "student") => void }) {
  const createSession = useMutation(api.enrollment.createSession);
  const createUploadUrls = useAction(api.r2.createFrameUploadUrls);
  const markFramesUploaded = useMutation(api.enrollment.markFramesUploaded);

  async function uploadFrames(frames: CapturedFrame[], label: string, setSession: (session: StudentEnrollmentSession | null) => void) {
    const sessionId = await createSession({
      studentId: label,
      sourceName: "Student web app",
      deviceLabel: navigator.userAgent.slice(0, 120),
      targetCount: 8,
    });
    const baseSession: StudentEnrollmentSession = {
      session_id: sessionId,
      label,
      status: "uploading",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      source_name: "Student web app",
      device_label: navigator.userAgent.slice(0, 120),
      video_bytes: 0,
      accepted_count: 0,
      target_count: 8,
      saved_embedding_count: 0,
      template_embedding_count: 0,
      quality_score: null,
      latest_rejection_reason: null,
      error: null,
      coverage: [],
    };
    setSession(baseSession);
    const uploadPlan = await createUploadUrls({
      sessionId: sessionId as Id<"enrollmentSessions">,
      frames: frames.map((frame) => ({
        contentType: frame.blob.type || "image/jpeg",
        poseBucket: frame.step,
        timestampMs: frame.timestampMs,
      })),
    });
    await Promise.all(uploadPlan.uploads.map(async (upload, index) => {
      const response = await fetch(upload.url, {
        method: "PUT",
        headers: { "Content-Type": upload.contentType },
        body: frames[index].blob,
      });
      if (!response.ok) throw new Error(`R2 upload failed for frame ${index + 1}`);
    }));
    await markFramesUploaded({
      sessionId: sessionId as Id<"enrollmentSessions">,
      frames: uploadPlan.uploads.map((upload, index) => ({
        objectKey: upload.objectKey,
        sizeBytes: frames[index].blob.size,
      })),
    });
    setSession({
      ...baseSession,
      status: "uploaded",
      video_bytes: frames.reduce((total, frame) => total + frame.blob.size, 0),
      updated_at: new Date().toISOString(),
    });
  }

  return <StudentCapture onNavigate={onNavigate} storageMode="convex-r2" uploadFramesOverride={uploadFrames} />;
}

function Station({ onNavigate, storageMode }: { onNavigate: (route: "station" | "student") => void; storageMode: "fastapi" | "convex-r2" }) {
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
          <button className="ghost-button" onClick={() => onNavigate("student")}>Open student view</button>
          <div className={`health-pill ${storageMode === "convex-r2" ? "ready" : health}`}>
            <span />{storageMode === "convex-r2" ? "Convex ready" : health === "ready" ? "Backend ready" : health}
          </div>
        </div>
      </header>

      <section className="hero-panel">
        <div>
          <span className="eyebrow">Student web link</span>
          <strong>{studentUrl}</strong>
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
}: {
  onNavigate: (route: "station" | "student") => void;
  storageMode: "fastapi" | "convex-r2";
  uploadFramesOverride?: (frames: CapturedFrame[], label: string, setSession: (session: StudentEnrollmentSession | null) => void) => Promise<void>;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureTimerRef = useRef<number | null>(null);
  const startedAtRef = useRef<number>(0);
  const framesRef = useRef<CapturedFrame[]>([]);
  const [studentId, setStudentId] = useState("demo-student");
  const [cameraReady, setCameraReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<StudentEnrollmentSession | null>(null);
  const [guidance, setGuidance] = useState<GuidanceSnapshot | null>(null);
  const [acceptedFrameCount, setAcceptedFrameCount] = useState(0);

  const totalMs = totalCaptureMs();
  const activeStep = useMemo(() => {
    let cursor = 0;
    for (const step of CAPTURE_STEPS) {
      const endMs = cursor + step.durationMs;
      if (elapsedMs <= endMs) return { step, startMs: cursor, endMs };
      cursor = endMs;
    }
    const last = CAPTURE_STEPS[CAPTURE_STEPS.length - 1];
    return { step: last, startMs: totalMs - last.durationMs, endMs: totalMs };
  }, [elapsedMs, totalMs]);
  const progress = Math.min(1, elapsedMs / totalMs);
  const stepProgress = Math.min(1, Math.max(0, (elapsedMs - activeStep.startMs) / activeStep.step.durationMs));

  useEffect(() => {
    void startCamera();
    return () => {
      stopCaptureTimer();
      const stream = videoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  async function startCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraReady(true);
      setError(null);
    } catch (exc) {
      setCameraReady(false);
      setError(exc instanceof Error ? exc.message : "Camera permission failed. Use HTTPS/tunnel on iPhone if LAN HTTP blocks camera.");
    }
  }

  function stopCaptureTimer() {
    if (captureTimerRef.current !== null) {
      window.clearInterval(captureTimerRef.current);
      captureTimerRef.current = null;
    }
  }

  function startCapture() {
    if (!cameraReady || capturing || uploading) return;
    framesRef.current = [];
    startedAtRef.current = Date.now();
    setElapsedMs(0);
    setAcceptedFrameCount(0);
    setSession(null);
    setError(null);
    setCapturing(true);
    void captureFrame();
    captureTimerRef.current = window.setInterval(() => {
      const elapsed = Date.now() - startedAtRef.current;
      setElapsedMs(elapsed);
      void captureFrame();
      if (elapsed >= totalMs + 300) void finishCapture();
    }, 650);
  }

  async function captureFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current ?? document.createElement("canvas");
    canvasRef.current = canvas;
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth || !video.videoHeight) return;
    canvas.width = Math.min(video.videoWidth, 1280);
    canvas.height = Math.round(video.videoHeight * (canvas.width / video.videoWidth));
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const nextGuidance = evaluateGuidanceFrame(canvas);
    setGuidance(nextGuidance);
    if (!nextGuidance.ok && framesRef.current.length > 0) return;
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
    if (!blob) return;
    framesRef.current.push({ blob, step: activeStep.step.bucket, timestampMs: Date.now() - startedAtRef.current });
    setAcceptedFrameCount(framesRef.current.length);
  }

  async function finishCapture() {
    if (!capturing && !framesRef.current.length) return;
    stopCaptureTimer();
    setCapturing(false);
    if (framesRef.current.length < 6) {
      setError("Not enough frames captured. Hold still and try again.");
      return;
    }
    if (storageMode === "convex-r2") {
      if (!uploadFramesOverride) {
        setError("Convex/R2 upload mode is not ready.");
        return;
      }
      setUploading(true);
      try {
        await uploadFramesOverride(framesRef.current, studentId.trim() || "demo-student", setSession);
      } catch (exc) {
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
    const label = studentId.trim() || "demo-student";
    try {
      const sessionForm = new FormData();
      sessionForm.append("label", label);
      sessionForm.append("source_name", "Student web app");
      sessionForm.append("device_label", navigator.userAgent.slice(0, 120));
      const createResponse = await fetch(`${API_BASE}/api/student-enrollment/sessions`, { method: "POST", body: sessionForm });
      const createPayload = await createResponse.json();
      if (!createResponse.ok) throw new Error(createPayload.detail ?? "Could not create session");
      const created = createPayload.session as StudentEnrollmentSession;
      setSession(created);

      const frameForm = new FormData();
      frameForm.append("challenge_timeline_json", JSON.stringify(buildTimeline()));
      frames.forEach((frame, index) => frameForm.append("frames", frame.blob, `${label}-${String(index).padStart(2, "0")}.jpg`));
      const uploadResponse = await fetch(`${API_BASE}/api/student-enrollment/sessions/${created.session_id}/frames`, {
        method: "POST",
        body: frameForm
      });
      const uploadPayload = await uploadResponse.json();
      if (!uploadResponse.ok) throw new Error(uploadPayload.detail ?? "Could not upload frames");
      setSession(uploadPayload.session as StudentEnrollmentSession);
      void pollSession(created.session_id);
    } catch (exc) {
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
        if (!["waiting_for_video", "processing"].includes(payload.session.status)) return;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
    }
  }

  return (
    <main className="student-shell">
      <section className="phone-camera">
        <video ref={videoRef} className="student-video" muted playsInline />
        <div className="camera-scrim" />
        <div className="phone-topbar">
          <button onClick={() => onNavigate("station")}>Station</button>
          <strong>SmartCampus ID</strong>
        </div>
        <div className="face-target">
          {Array.from({ length: 64 }).map((_, index) => (
            <i
              key={index}
              className={index / 64 <= progress ? "active" : ""}
              style={{ transform: `rotate(${index * 5.625}deg) translateY(-186px)` }}
            />
          ))}
        </div>
        <div className="student-guidance">
          <span className={guidance?.ok ? "ready" : "adjust"}>
            {capturing ? guidance?.prompt ?? "Checking frame quality" : cameraReady ? "Camera ready" : "Camera needed"}
          </span>
          <h1>{capturing ? activeStep.step.title : session?.status === "completed" ? "Enrollment complete" : "Ready to enroll"}</h1>
          <p>{capturing ? activeStep.step.instruction : session ? getStatusCopy(session) : storageMode === "convex-r2" ? "Convex/R2 mode is selected. Set R2 env vars before direct uploads." : "Align your face in the oval. Today this uses basic lighting/sharpness gates; the face tracker drops into the same guidance adapter."}</p>
          {capturing ? <b style={{ width: `${stepProgress * 100}%` }} /> : null}
        </div>
      </section>
      <section className="student-sheet">
        <label>
          <span>Student ID</span>
          <input value={studentId} onChange={(event) => setStudentId(event.target.value)} disabled={capturing || uploading} />
        </label>
        <div className="pose-row">
          {CAPTURE_STEPS.map((step) => <em key={step.bucket} className={capturing && activeStep.step.bucket === step.bucket ? "active" : ""}>{formatBucket(step.bucket)}</em>)}
        </div>
        <div className="guidance-panel">
          <Metric label="Frames" value={String(acceptedFrameCount)} />
          <Metric label="Light" value={guidance ? String(guidance.brightness) : "--"} />
          <Metric label="Sharp" value={guidance ? String(guidance.sharpness) : "--"} />
          <Metric label="Guide" value={guidance?.status ?? "standby"} />
        </div>
        {error ? <div className="student-error">{error}</div> : null}
        {session ? <SessionMini session={session} /> : null}
        <button className="student-primary" disabled={!cameraReady || uploading} onClick={capturing ? () => void finishCapture() : startCapture}>
          {capturing ? "Finish capture" : uploading ? "Uploading" : "Start enrollment"}
        </button>
      </section>
    </main>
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
  return (
    <div className={`session-mini ${session.status}`}>
      <strong>{statusLabel(session.status)}</strong>
      <span>{session.accepted_count}/{session.target_count} accepted · {session.saved_embedding_count} saved</span>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>;
}
