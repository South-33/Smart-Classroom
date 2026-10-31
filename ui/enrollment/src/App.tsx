import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "@smartcampus/backend/api";
import type { Id } from "@smartcampus/backend/dataModel";
import type { FaceTracker } from "./faceTracker";
import type { FaceGuidanceResult, FaceLandmark } from "./faceGuidance";
import { STUDENT_CAPTURE_POSES, type CapturePose, type NeutralPose } from "./enrollment/capturePolicy";
import { requestCameraStream } from "./enrollment/camera";
import { startScan, type ScanTrackerState } from "./enrollment/scan";
import { deadline, putJpeg } from "./enrollment/upload";

type Stage = "name" | "permission" | "scan" | "finishing" | "done" | "error";
type Session = { sessionId: Id<"enrollmentSessions">; sessionToken: string };
type Plan = { uploads: Array<{ url: string; objectKey: string; processing?: { url: string; objectKey: string } }> };
type Frame = { pose: CapturePose; source: Blob; processing: Blob };
type Uploaded = { objectKey: string; sizeBytes: number; sha256: string; processingObjectKey: string;
  processingSizeBytes: number; processingSha256: string };
type Run = { token: string; student: string; abort: AbortController; setup?: Promise<{ session: Session; plan: Plan }>;
  frames: Partial<Record<CapturePose, Frame>>; uploads: Partial<Record<CapturePose, Promise<Uploaded>>>;
  captured: Set<CapturePose>; baseline: NeutralPose | null;
  evidence: Partial<Record<CapturePose, { face: FaceGuidanceResult; time: number }>>; session?: Session };
const convexUrl = (import.meta.env.VITE_CONVEX_URL ?? "").trim().replace(/^['"]|['"]$/g, "");
const client = convexUrl ? new ConvexReactClient(convexUrl) : null;
const POSES = STUDENT_CAPTURE_POSES;
const DEBUG = new URLSearchParams(location.search).has("debug");

// Render the name screen first, then download MediaPipe immediately without
// blocking the page's first paint or asking for camera permission.
const loadTracker = () => import("./faceTracker").then((module) => module.loadFaceTracker());
const restartTracker = () => import("./faceTracker").then((module) => module.retryFaceTracker());

function canvas(width: number, height: number, max: number) {
  const ratio = Math.min(1, max / Math.max(width, height));
  const element = document.createElement("canvas");
  element.width = Math.max(1, Math.round(width * ratio));
  element.height = Math.max(1, Math.round(height * ratio));
  return element;
}
function draw(dst: HTMLCanvasElement, src: CanvasImageSource) {
  dst.getContext("2d", { alpha: false })!.drawImage(src, 0, 0, dst.width, dst.height);
}
function jpeg(src: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => src.toBlob(
    (blob) => blob ? resolve(blob) : reject(new Error("ENCODE")), "image/jpeg", .92));
}
async function checksum(blob: Blob) {
  const bytes = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, "0")).join("");
}
function metadata(pose: CapturePose, f: FaceGuidanceResult, neutral: NeutralPose | null) {
  const relativeYaw = neutral ? f.yaw - neutral.yaw : 0;
  const relativePitch = neutral ? f.pitch - neutral.pitch : 0;
  const relativeRoll = neutral ? f.roll - neutral.roll : 0;
  return { poseBucket: pose, yaw: f.yaw, pitch: f.pitch, roll: f.roll, scale: f.scale,
    centerOffset: f.centerOffset, blurScore: f.blurScore, faceCount: f.faceCount, guideOk: true,
    holdProgress: 1, relativeYaw, relativePitch, relativeRoll,
    neutralCalibrated: Boolean(neutral), captureEligible: true, poseTrusted: Boolean(neutral) };
}

export default function App() {
  if (!client) return <main className="enrollment"><h1>Unavailable</h1></main>;
  return <ConvexProvider client={client}><Enrollment /></ConvexProvider>;
}

function Enrollment() {
  const createSession = useMutation(api.enrollment.createSession);
  const createUrls = useAction(api.r2.createFrameUploadUrls);
  const completeUpload = useMutation(api.enrollment.markFramesUploaded);
  const [currentSession, setCurrentSession] = useState<Session | null>(null);
  const sessionStatus = useQuery(api.enrollment.getSessionStatus, currentSession
    ? { sessionId: currentSession.sessionId, sessionToken: currentSession.sessionToken } : "skip") as
    { status: string; error?: string; latestRejectionReason?: string } | null | undefined;
  const [stage, setStage] = useState<Stage>("name");
  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("Look straight ahead");
  const [cameraReady, setCameraReady] = useState(false);
  const [trackerState, setTrackerState] = useState<"loading" | "ready" | ScanTrackerState>("loading");
  const [trackerEpoch, setTrackerEpoch] = useState(0);
  const [ovalHeat, setOvalHeat] = useState(0);
  const [failureReason, setFailureReason] = useState("");
  const [heat, setHeat] = useState<Partial<Record<CapturePose, number>>>({});
  const [done, setDone] = useState<CapturePose[]>([]);
  const [errorMode, setErrorMode] = useState<"upload" | "scan" | "camera">("upload");
  const [stats, setStats] = useState("");
  const [debugError, setDebugError] = useState("");
  const [copyStatus, setCopyStatus] = useState("Copy diagnostics");
  const diagnostics = useRef<Record<string, unknown>>({});
  const video = useRef<HTMLVideoElement | null>(null);
  const oval = useRef<HTMLDivElement | null>(null);
  const marks = useRef<HTMLCanvasElement | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const tracker = useRef<FaceTracker | null>(null);
  const run = useRef<Run | null>(null);
  const audio = useRef<AudioContext | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    let canceled = false;
    const began = performance.now();
    void loadTracker().then((model) => {
      if (canceled) return;
      diagnostics.current.trackerInitializationMs = Math.round(performance.now() - began);
      tracker.current = model;
      if (alive.current) {
        setTrackerState("ready");
        setTrackerEpoch((value) => value + 1);
      }
    }).catch((cause) => {
      if (canceled || !alive.current) return;
      setDebugError(cause instanceof Error ? cause.message : "Tracker initialization failed");
      setTrackerState("failed");
    });
    return () => {
      canceled = true;
      alive.current = false;
      run.current?.abort.abort();
      stream.current?.getTracks().forEach((track) => track.stop());
      // The tracker belongs to the page, not the React effect. StrictMode
      // replays effects in development, but the cached tracker stays usable.
      void audio.current?.close();
    };
  }, []);
  useEffect(() => {
    if (stage !== "finishing" || !currentSession || !sessionStatus) return;
    if (run.current?.session?.sessionId !== currentSession.sessionId) return;
    if (sessionStatus.status === "completed") {
      if (run.current) run.current.frames = {};
      setStage("done");
    } else if (sessionStatus.status === "failed" || sessionStatus.status === "canceled") {
      setFailureReason(sessionStatus.latestRejectionReason || "The scan could not be processed. Please try again.");
      setErrorMode("scan");
      setStage("error");
    }
  }, [stage, currentSession, sessionStatus]);
  useEffect(() => {
    if (stage !== "finishing") return;
    const timeout = setTimeout(() => {
      setFailureReason("Processing took too long. Please try again.");
      setErrorMode("scan"); setStage("error");
    }, 180000);
    return () => clearTimeout(timeout);
  }, [stage]);

  function stopCamera() {
    const current = stream.current;
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    current?.getTracks().forEach((track) => track.stop());
    setCameraReady(false);
  }
  function reset() {
    run.current?.abort.abort();
    run.current = null;
    setDone([]);
    setHeat({});
    setOvalHeat(0);
    setFailureReason("");
    setCurrentSession(null);
    setTrackerState(tracker.current ? "ready" : "loading");
    setStats("");
    setDebugError("");
    setCopyStatus("Copy diagnostics");
    diagnostics.current = { trackerInitializationMs: diagnostics.current.trackerInitializationMs };
  }
  function setup(r: Run): Promise<{ session: Session; plan: Plan }> {
    return (async () => {
      const session = await deadline(createSession({ studentId: r.student, sessionToken: r.token,
        sourceName: "Student web app", targetCount: POSES.length }));
      const plan = await deadline(createUrls({ sessionId: session.sessionId, sessionToken: session.sessionToken,
        frames: POSES.map(() => ({ contentType: "image/jpeg",
          processingContentType: "image/jpeg", processingVariant: "jpeg-max720-v1" })) }));
      if (plan.uploads.length !== POSES.length) throw new Error("UPLOAD_PLAN");
      r.session = session;
      return { session, plan };
    })();
  }
  function freshRun() {
    reset();
    const r: Run = { student: name.trim(), token: crypto.randomUUID() + crypto.randomUUID(),
      abort: new AbortController(), frames: {}, uploads: {}, captured: new Set(), baseline: null,
      evidence: {} };
    run.current = r;
    r.setup = setup(r);
    void r.setup.catch(() => undefined);
    return r;
  }
  function valid(r: Run) { return alive.current && run.current === r && !r.abort.signal.aborted; }

  async function start(event?: FormEvent) {
    event?.preventDefault();
    if (!name.trim()) return;
    const r = freshRun();
    setStage("permission");
    setPrompt("Opening camera");
    try {
      if (!audio.current) audio.current = new AudioContext();
      void audio.current.resume().catch(() => undefined);
    } catch { /* Audio is optional. */ }
    try {
      const camera = await requestCameraStream();
      if (!valid(r)) { camera.getTracks().forEach((track) => track.stop()); return; }
      stream.current = camera;
      camera.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (!valid(r) || stream.current !== camera) return;
        stopCamera();
        setErrorMode("camera");
        setStage("error");
      }, { once: true });
      if (!video.current) throw new Error("NO_PREVIEW");
      video.current.srcObject = camera;
      setStage("scan");
      setCameraReady(true);
      await video.current.play();
      if (DEBUG) {
        const s = camera.getVideoTracks()[0]?.getSettings();
        setStats("camera " + s?.width + "x" + s?.height + " " + s?.frameRate + "fps");
      }
    } catch (cause) {
      stopCamera();
      setDebugError(cause instanceof Error ? cause.message : "Camera unavailable");
      setPrompt("Camera unavailable");
      setStage("permission");
    }
  }

  function ding() {
    const a = audio.current;
    if (a?.state === "running") {
      const tone = a.createOscillator(), gain = a.createGain(), t = a.currentTime;
      tone.frequency.setValueAtTime(820, t);
      tone.frequency.exponentialRampToValueAtTime(1100, t + .08);
      gain.gain.setValueAtTime(.06, t);
      gain.gain.exponentialRampToValueAtTime(.001, t + .2);
      tone.connect(gain).connect(a.destination);
      tone.start(t); tone.stop(t + .21);
    }
    navigator.vibrate?.(18);
  }
  function drawPoints(points: FaceLandmark[] | null) {
    const cvs = marks.current, holder = oval.current, player = video.current;
    if (!cvs || !holder || !player) return;
    const w = Math.round(holder.clientWidth), h = Math.round(holder.clientHeight);
    if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
    const ctx = cvs.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    if (!points || !player.videoWidth || !player.videoHeight) return;
    const scale = Math.max(w / player.videoWidth, h / player.videoHeight);
    const dx = (player.videoWidth * scale - w) / 2, dy = (player.videoHeight * scale - h) / 2;
    ctx.fillStyle = "rgba(255,255,255,.7)";
    for (const index of [33, 263, 1, 61, 291]) {
      const p = points[index];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(w - (p.x * player.videoWidth * scale - dx),
        p.y * player.videoHeight * scale - dy, 2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  async function uploadOne(r: Run, frame: Frame): Promise<Uploaded> {
    if (!r.setup) throw new Error("SETUP");
    const { plan } = await r.setup;
    if (!valid(r)) throw new Error("CANCELED");
    const item = plan.uploads[POSES.indexOf(frame.pose)];
    if (!item?.processing) throw new Error("UPLOAD_PLAN");
    const [sha256, processHash] = await Promise.all([
      checksum(frame.source), checksum(frame.processing),
      putJpeg(item.url, frame.source, r.abort.signal),
      putJpeg(item.processing.url, frame.processing, r.abort.signal),
    ]).then((results) => [results[0], results[1]]);
    return {
      objectKey: item.objectKey, sizeBytes: frame.source.size, sha256,
      processingObjectKey: item.processing.objectKey,
      processingSizeBytes: frame.processing.size, processingSha256: processHash,
    };
  }
  function queueUpload(r: Run, pose: CapturePose, snapshot: HTMLCanvasElement) {
    const task = (async () => {
      const small = canvas(snapshot.width, snapshot.height, 720);
      draw(small, snapshot);
      const [source, processing] = await Promise.all([jpeg(snapshot), jpeg(small)]);
      // The retry needs compressed blobs only. Release native canvas storage
      // now rather than retaining full-size pixels through a slow upload.
      snapshot.width = snapshot.height = small.width = small.height = 1;
      const frame: Frame = { pose, source, processing };
      r.frames[pose] = frame;
      return uploadOne(r, frame);
    })();
    r.uploads[pose] = task;
    void task.catch(() => undefined);
  }
  async function finish(r: Run) {
    if (!valid(r)) return;
    stopCamera();
    setStage("finishing");
    try {
      if (!r.setup) throw new Error("SETUP");
      const pendingUploads = POSES.map((pose) => {
        const task = r.uploads[pose];
        if (!task) throw new Error("MISSING_CAPTURE");
        return task;
      });
      let uploaded: Uploaded[];
      try {
        uploaded = await Promise.all(pendingUploads);
      } catch (cause) {
        // A failed upload can race the final JPEG encoding. Finish all tasks
        // before exposing Retry, so it can always reuse every captured blob.
        await Promise.allSettled(pendingUploads);
        throw cause;
      }
      if (!valid(r)) return;
      const { session } = await r.setup;
      await completeUpload({
        sessionId: session.sessionId,
        sessionToken: session.sessionToken,
        frames: uploaded.map((frame, index) => {
          const pose = POSES[index];
          const evidence = r.evidence[pose];
          if (!evidence) throw new Error("MISSING_CAPTURE");
          return {
            ...frame,
            poseBucket: pose,
            timestampMs: evidence.time,
            guidance: metadata(pose, evidence.face, r.baseline),
          };
        }),
      });
      if (!valid(r)) return;
      setCurrentSession(session);
    } catch (cause) {
      if (!valid(r)) return;
      const message = cause instanceof Error ? cause.message : "UNKNOWN";
      const category = message.includes("NETWORK_OR_CORS") ? "R2 PUT / CORS" :
        message.includes("UPLOAD_") ? "R2 HTTP" : "Convex / network";
      console.warn("Enrollment upload failed at", category);
      setDebugError(category + ": " + message.replace(/https?:\/\/\S+/g, "[URL]").slice(0, 100));
      setErrorMode("upload");
      setStage("error");
    }
  }
  async function retry() {
    const r = run.current;
    if (errorMode === "upload" && r && POSES.every((p) => r.frames[p])) {
      r.setup = setup(r); // Fresh signatures when the previous URLs expired.
      void r.setup.catch(() => undefined);
      for (const pose of POSES) {
        const task = uploadOne(r, r.frames[pose]!);
        r.uploads[pose] = task;
        void task.catch(() => undefined);
      }
      await finish(r);
      return;
    }
    stopCamera();
    reset();
    await start();
  }

  useEffect(() => {
    if (stage !== "scan" || !cameraReady || !tracker.current || !video.current || !oval.current) return;
    const r = run.current;
    if (!r) return;
    setTrackerState("ready");
    return startScan({
      video: video.current,
      oval: oval.current,
      tracker: tracker.current,
      signal: r.abort.signal,
      initialCaptured: [...r.captured],
      initialNeutral: r.baseline,
      restartTracker,
      onTrackerRecovered(next) { tracker.current = next; },
      onTrackerState(state) {
        if (!valid(r)) return;
        diagnostics.current = { ...diagnostics.current, trackerState: state };
        setTrackerState(state);
      },
      onUpdate(update) {
        if (!valid(r)) return;
        setPrompt(update.prompt);
        setOvalHeat(update.ovalHeat);
        setHeat(update.heat);
        drawPoints(update.landmarks);
      },
      onCapture(capture, captured) {
        if (!valid(r)) return;
        r.captured.add(capture.pose);
        r.baseline = capture.neutral;
        r.evidence[capture.pose] = { face: capture.face, time: capture.capturedAt };
        queueUpload(r, capture.pose, capture.photo);
        setDone(captured);
        ding();
      },
      onComplete() { if (valid(r)) void finish(r); },
      onError(cause) {
        if (!valid(r)) return;
        const error = cause instanceof Error ? cause.message : "Face tracker failed";
        diagnostics.current = { ...diagnostics.current, lastTrackerError: error };
        setDebugError(error);
        setTrackerState("failed");
      },
      onDiagnostics: DEBUG ? (value, label) => {
        const settings = stream.current?.getVideoTracks()[0]?.getSettings();
        diagnostics.current = {
          ...diagnostics.current,
          build: document.querySelector('script[type="module"][src*="main"]')?.getAttribute("src"),
          browser: navigator.userAgent,
          camera: { width: settings?.width, height: settings?.height, frameRate: settings?.frameRate },
          ...value,
        };
        setStats(label);
      } : undefined,
    });
  }, [stage, cameraReady, trackerEpoch]);

  const scanning = stage === "scan" && trackerState === "tracking";
  const preparing = stage === "scan" && trackerState !== "tracking";
  const trackerRetry = trackerState === "failed" && <button onClick={() => {
    setTrackerState("recovering");
    setOvalHeat(0);
    setHeat({});
    drawPoints(null);
    void restartTracker().then((ready) => {
      tracker.current = ready;
      setTrackerState("ready");
      setTrackerEpoch((value) => value + 1);
    }).catch((cause) => {
      setDebugError(cause instanceof Error ? cause.message : "Tracker restart failed");
      setTrackerState("failed");
    });
  }}>Retry</button>;
  function startOver() {
    stopCamera();
    reset();
    setName("");
    setStage("name");
  }
  return <main className="enrollment">
    <div className="camera-assembly" aria-hidden={!(scanning || preparing || (stage === "permission" && cameraReady))}>
      <div className={"face-oval" + (preparing ? " preparing" : "") + (done.includes("frontal") ? " locked" : "")} ref={oval}
        style={{ "--heat": Math.round(ovalHeat * 125) } as CSSProperties}>
        <video className="preview" ref={video} autoPlay muted playsInline />
        <canvas className="face-markers" ref={marks} aria-hidden="true" />
        <div className="oval-border" />
        <span className={"pose-dot top" + (done.includes("vertical") ? " locked" : "")}
          style={{ "--heat": Math.round((heat.vertical ?? 0) * 125) } as CSSProperties} />
        <span className={"pose-dot left" + (done.includes("left_34") ? " locked" : "")}
          style={{ "--heat": Math.round((heat.left_34 ?? 0) * 125) } as CSSProperties} />
        <span className={"pose-dot right" + (done.includes("right_34") ? " locked" : "")}
          style={{ "--heat": Math.round((heat.right_34 ?? 0) * 125) } as CSSProperties} />
      </div>
    </div>
    {stage === "name" ? <form className="name-form" onSubmit={(e) => { void start(e); }}>
      <h1>Name</h1><input aria-label="Name" placeholder="Name" autoComplete="name" required autoFocus
        maxLength={128} value={name} onChange={(e) => setName(e.target.value)} />
      <button type="submit" disabled={!name.trim()}>Continue</button>
    </form> : stage === "permission" ? <section className="center-state" role="status">
      <h1>{prompt}</h1>{prompt !== "Opening camera" && <button onClick={() => { void start(); }}>Retry</button>}
    </section> : preparing ? <section className="center-state preparing-state" role="status" aria-busy={trackerState !== "failed"}>
      {trackerState !== "failed" && <span className="spinner" aria-hidden="true" />}
      <h1>{trackerState === "failed" ? "Tracker unavailable" : trackerState === "recovering" ? "Restarting tracker" : "Preparing your scan"}</h1>
      {trackerState !== "failed" && <p>This may take a few seconds the first time.</p>}
      {trackerRetry}
    </section> : scanning ? <section className="scan-controls" aria-live="polite">
      <h1>{prompt}</h1>
      {trackerRetry}
    </section> : stage === "finishing" ? <section className="center-state" role="status">
      <div className="done-mark"><span className="spinner" /></div><h1>Finishing</h1>
    </section> : stage === "done" ? <section className="center-state">
      <div className="done-mark success-mark" aria-hidden="true">
        <svg className="done-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
          <path d="m5 12 4.5 4.5L19 7" />
        </svg>
      </div>
      <h1 className="success-title">Enrolled as <span>"{name.trim()}"</span></h1>
      <button onClick={startOver}>Done</button>
    </section> : <section className="center-state" role="alert">
      <h1>{errorMode === "upload" ? "Couldn't upload" : errorMode === "camera" ? "Camera unavailable" : "Scan not accepted"}</h1>
      {failureReason && <p>{failureReason}</p>}
      <button onClick={() => { void retry(); }}>{errorMode === "upload" ? "Retry upload" : "Try again"}</button>
      <button className="quiet" onClick={startOver}>Start over</button>
    </section>}
    {DEBUG && stage !== "name" && <div className="diagnostics" role="status">
      {stats || (tracker.current ? "Measuring camera..." : "Loading tracker...")}
      <button onClick={() => {
        void navigator.clipboard.writeText(JSON.stringify(diagnostics.current, null, 2))
          .then(() => setCopyStatus("Copied"), () => setCopyStatus("Copy failed"));
      }}>{copyStatus}</button>
      {(stage === "error" || trackerState === "failed") && debugError && <p>{debugError}</p>}
    </div>}
  </main>;
}
