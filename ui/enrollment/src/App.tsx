import { useEffect, useRef, useState, type FormEvent } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation } from "convex/react";
import { api } from "@smartcampus/backend/api";
import type { Id } from "@smartcampus/backend/dataModel";
import type { FaceTracker } from "./faceTracker";
import type { FaceGuidanceResult } from "./faceGuidance";
import { STUDENT_CAPTURE_POSES, type CapturePose, type NeutralPose } from "./enrollment/capturePolicy";
import { requestCameraStream } from "./enrollment/camera";
import { guidanceHue, smoothGuidanceHeat } from "./enrollment/guidanceHeat";
import { coverSize } from "./enrollment/preview";
import { startScan } from "./enrollment/scan";
import { deadline, putJpeg } from "./enrollment/upload";

type Stage = "name" | "permission" | "scan" | "finishing" | "done" | "error";
type Session = { sessionId: Id<"enrollmentSessions">; sessionToken: string };
type Plan = { uploads: Array<{ url: string; objectKey: string; processing?: { url: string; objectKey: string } }> };
type Frame = { pose: CapturePose; source: Blob; processing: Blob };
type Uploaded = { objectKey: string; sizeBytes: number; sha256: string; processingObjectKey: string;
  processingSizeBytes: number; processingSha256: string };
type Run = { student: string; token: string; abort: AbortController; setup: Promise<{ session: Session; plan: Plan }>;
  frames: Partial<Record<CapturePose, Frame>>; uploads: Partial<Record<CapturePose, Promise<Uploaded>>>;
  captured: Set<CapturePose>; baseline: NeutralPose | null;
  evidence: Partial<Record<CapturePose, { face: FaceGuidanceResult; time: number }>> };
const convexUrl = (import.meta.env.VITE_CONVEX_URL ?? "").trim().replace(/^['"]|['"]$/g, "");
const client = convexUrl ? new ConvexReactClient(convexUrl) : null;
const POSES = STUDENT_CAPTURE_POSES;
const DEBUG = new URLSearchParams(location.search).has("debug");
const SOURCE_JPEG_QUALITY = .92;
const PROCESSING_JPEG_QUALITY = .88;

const loadTracker = () => import("./faceTracker").then((module) => module.loadFaceTracker());
const restartTracker = () => import("./faceTracker").then((module) => module.retryFaceTracker());

function closeStream(media: MediaStream | null | undefined) {
  media?.getTracks().forEach((track) => track.stop());
}

function jpeg(src: HTMLCanvasElement, quality = SOURCE_JPEG_QUALITY): Promise<Blob> {
  return new Promise((resolve, reject) => src.toBlob(
    (blob) => blob ? resolve(blob) : reject(new Error("ENCODE")), "image/jpeg", quality));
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
    relativeYaw, relativePitch, relativeRoll,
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
  const [stage, setStage] = useState<Stage>("name");
  const [name, setName] = useState("");
  const [prompt, setPrompt] = useState("Look straight ahead");
  const [failureReason, setFailureReason] = useState("");
  const [done, setDone] = useState<CapturePose[]>([]);
  const [errorMode, setErrorMode] = useState<"upload" | "scan" | "camera">("upload");
  const [stats, setStats] = useState("");
  const [debugError, setDebugError] = useState("");
  const [copyStatus, setCopyStatus] = useState("Copy diagnostics");
  const diagnostics = useRef<Record<string, unknown>>({});
  const cameraAssembly = useRef<HTMLDivElement | null>(null);
  const video = useRef<HTMLVideoElement | null>(null);
  const oval = useRef<HTMLDivElement | null>(null);
  const scanPrompt = useRef<HTMLHeadingElement | null>(null);
  const topDot = useRef<HTMLSpanElement | null>(null);
  const leftDot = useRef<HTMLSpanElement | null>(null);
  const rightDot = useRef<HTMLSpanElement | null>(null);
  const heat = useRef({ oval: 0, top: 0, left: 0, right: 0, at: 0 });
  const stream = useRef<MediaStream | null>(null);
  const cameraAttempt = useRef(0);
  const tracker = useRef<FaceTracker | null>(null);
  const run = useRef<Run | null>(null);
  const audio = useRef<AudioContext | null>(null);
  const alive = useRef(true);
  const retrying = useRef(false);

  useEffect(() => {
    alive.current = true;
    const began = performance.now();
    void loadTracker().then((model) => {
      if (!alive.current) return;
      tracker.current = model;
      diagnostics.current.trackerInitializationMs = Math.round(performance.now() - began);
    }).catch((cause) => {
      if (!alive.current) return;
      setDebugError(cause instanceof Error ? cause.message : "Tracker initialization failed");
    });
    return () => {
      alive.current = false;
      run.current?.abort.abort();
      closeStream(stream.current);
      void audio.current?.close();
    };
  }, []);
  useEffect(() => {
    const resize = () => fitPreview();
    window.addEventListener("resize", resize);
    window.visualViewport?.addEventListener("resize", resize);
    return () => {
      window.removeEventListener("resize", resize);
      window.visualViewport?.removeEventListener("resize", resize);
    };
  }, []);
  function fitPreview(): boolean {
    const element = video.current, viewport = cameraAssembly.current;
    if (!element || !viewport) return false;
    const size = coverSize(element.videoWidth, element.videoHeight, viewport.clientWidth, viewport.clientHeight);
    if (!size) return false;
    element.style.width = `${size.width}px`;
    element.style.height = `${size.height}px`;
    return true;
  }
  async function ensurePreviewSized() {
    if (fitPreview()) return;
    const element = video.current;
    if (!element) throw new Error("NO_PREVIEW");
    await new Promise<void>((resolve, reject) => {
      const timeout = globalThis.setTimeout(() => { cleanup(); reject(new Error("PREVIEW_SIZE")); }, 2_000);
      const check = () => { if (fitPreview()) { cleanup(); resolve(); } };
      const cleanup = () => {
        globalThis.clearTimeout(timeout);
        element.removeEventListener("loadedmetadata", check);
        element.removeEventListener("resize", check);
      };
      element.addEventListener("loadedmetadata", check);
      element.addEventListener("resize", check);
      check();
    });
  }
  function stopCamera() {
    const current = stream.current;
    stream.current = null;
    if (video.current) {
      video.current.srcObject = null;
      video.current.style.removeProperty("width");
      video.current.style.removeProperty("height");
    }
    closeStream(current);
  }
  function resetGuidance() {
    for (const element of [oval.current, topDot.current, leftDot.current, rightDot.current]) {
      element?.style.setProperty("--heat", "0");
    }
    if (cameraAssembly.current) delete cameraAssembly.current.dataset.readyPose;
    heat.current = { oval: 0, top: 0, left: 0, right: 0, at: 0 };
  }
  function reset() {
    run.current?.abort.abort();
    run.current = null;
    setDone([]);
    resetGuidance();
    setFailureReason("");
    setStats("");
    setDebugError("");
    setCopyStatus("Copy diagnostics");
    diagnostics.current = { trackerInitializationMs: diagnostics.current.trackerInitializationMs };
  }
  async function setup(student: string, token: string): Promise<{ session: Session; plan: Plan }> {
    const session = await deadline(createSession({ studentId: student, sessionToken: token,
      sourceName: "Student web app", targetCount: POSES.length }));
    const plan = await deadline(createUrls({ sessionId: session.sessionId, sessionToken: session.sessionToken,
      frames: POSES.map(() => ({ contentType: "image/jpeg",
        processingContentType: "image/jpeg", processingVariant: "jpeg-max720-v1" })) }));
    if (plan.uploads.length !== POSES.length) throw new Error("UPLOAD_PLAN");
    return { session, plan };
  }
  function freshRun() {
    reset();
    const student = name.trim(), token = crypto.randomUUID() + crypto.randomUUID();
    const r: Run = { student, token, setup: setup(student, token), abort: new AbortController(),
      frames: {}, uploads: {}, captured: new Set(), baseline: null,
      evidence: {} };
    run.current = r;
    void r.setup.catch(() => undefined);
    return r;
  }
  function valid(r: Run) { return alive.current && run.current === r && !r.abort.signal.aborted; }

  async function openCamera(r: Run) {
    const attempt = ++cameraAttempt.current;
    setFailureReason("");
    setDebugError("");
    setStage("permission");
    setPrompt("Opening camera");
    try {
      if (!audio.current) audio.current = new AudioContext();
      void audio.current.resume().catch(() => undefined);
    } catch { /* Audio is optional. */ }
    const failedPart: { value: "camera" | "scan" } = { value: "camera" };
    const cameraPromise = requestCameraStream().catch((cause) => {
      failedPart.value = "camera";
      throw cause;
    });
    try {
      const began = performance.now();
      const modelPromise = (tracker.current ? Promise.resolve(tracker.current) : loadTracker()).catch((cause) => {
        failedPart.value = "scan";
        throw cause;
      });
      const [camera, model] = await Promise.all([cameraPromise, modelPromise]);
      if (!valid(r) || attempt !== cameraAttempt.current) {
        closeStream(camera);
        return;
      }
      tracker.current = model;
      diagnostics.current.trackerInitializationMs ??= Math.round(performance.now() - began);
      stream.current = camera;
      camera.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (!valid(r) || stream.current !== camera) return;
        stopCamera();
        setFailureReason("Camera stopped. Try again to continue from your saved progress.");
        setErrorMode("camera");
        setStage("error");
      }, { once: true });
      if (!video.current) throw new Error("NO_PREVIEW");
      video.current.srcObject = camera;
      await video.current.play();
      await ensurePreviewSized();
      requestAnimationFrame(fitPreview);
      setErrorMode("upload");
      setStage("scan");
      if (DEBUG) {
        const s = camera.getVideoTracks()[0]?.getSettings();
        setStats("camera " + s?.width + "x" + s?.height + " " + s?.frameRate + "fps");
      }
    } catch (cause) {
      // If model startup failed before getUserMedia settled, close any camera
      // that arrives later instead of leaving an abandoned capture stream.
      void cameraPromise.then(closeStream, () => undefined);
      if (!valid(r) || attempt !== cameraAttempt.current) return;
      stopCamera();
      console.warn("Enrollment scan startup failed", cause);
      setDebugError(cause instanceof Error ? cause.message : "Scan startup failed");
      setFailureReason(failedPart.value === "scan"
        ? "Face tracking could not start. Try again to continue this enrollment."
        : "Camera access stopped. Try again to continue this enrollment.");
      setErrorMode(failedPart.value);
      setStage("error");
    }
  }
  async function start(event?: FormEvent) {
    event?.preventDefault();
    if (!name.trim()) return;
    await openCamera(freshRun());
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
  function paintGuidance(ovalValue: number, values: Partial<Record<CapturePose, number>>) {
    const current = heat.current;
    const now = performance.now();
    const elapsed = current.at ? Math.min(100, now - current.at) : 0;
    const nextOval = smoothGuidanceHeat(current.oval, ovalValue, elapsed);
    const nextTop = smoothGuidanceHeat(current.top, values.vertical ?? 0, elapsed);
    const nextLeft = smoothGuidanceHeat(current.left, values.left_34 ?? 0, elapsed);
    const nextRight = smoothGuidanceHeat(current.right, values.right_34 ?? 0, elapsed);
    const nextOvalHue = guidanceHue(nextOval), nextTopHue = guidanceHue(nextTop);
    const nextLeftHue = guidanceHue(nextLeft), nextRightHue = guidanceHue(nextRight);
    if (guidanceHue(current.oval) !== nextOvalHue) oval.current?.style.setProperty("--heat", String(nextOvalHue));
    if (guidanceHue(current.top) !== nextTopHue) topDot.current?.style.setProperty("--heat", String(nextTopHue));
    if (guidanceHue(current.left) !== nextLeftHue) leftDot.current?.style.setProperty("--heat", String(nextLeftHue));
    if (guidanceHue(current.right) !== nextRightHue) rightDot.current?.style.setProperty("--heat", String(nextRightHue));
    current.oval = nextOval;
    current.top = nextTop;
    current.left = nextLeft;
    current.right = nextRight;
    current.at = now;
  }
  function paintReadyPose(pose?: CapturePose) {
    const assembly = cameraAssembly.current;
    if (!assembly) return;
    const next = pose ?? "";
    if (assembly.dataset.readyPose !== next) assembly.dataset.readyPose = next;
  }

  async function uploadOne(r: Run, frame: Frame): Promise<Uploaded> {
    const { plan } = await r.setup;
    if (!valid(r)) throw new Error("CANCELED");
    const item = plan.uploads[POSES.indexOf(frame.pose)];
    if (!item?.processing) throw new Error("UPLOAD_PLAN");
    const [sha256, processingSha256] = await Promise.all([
      checksum(frame.source), checksum(frame.processing),
      putJpeg(item.url, frame.source, r.abort.signal),
      putJpeg(item.processing.url, frame.processing, r.abort.signal),
    ]);
    return {
      objectKey: item.objectKey, sizeBytes: frame.source.size, sha256,
      processingObjectKey: item.processing.objectKey,
      processingSizeBytes: frame.processing.size, processingSha256,
    };
  }
  function queueUpload(r: Run, pose: CapturePose, snapshot: HTMLCanvasElement, processingSnapshot: HTMLCanvasElement) {
    const task = (async () => {
      let source: Blob, processing: Blob;
      try {
        [source, processing] = await Promise.all([
          jpeg(snapshot), jpeg(processingSnapshot, PROCESSING_JPEG_QUALITY),
        ]);
      } finally {
        // Retry needs compressed blobs only. Never retain native canvas pixels
        // after encoding, including the rare encode-failure path.
        snapshot.width = snapshot.height = processingSnapshot.width = processingSnapshot.height = 1;
      }
      const frame: Frame = { pose, source, processing };
      r.frames[pose] = frame;
      return uploadOne(r, frame);
    })();
    r.uploads[pose] = task;
    void task.catch(() => undefined);
  }
  function refreshUploads(r: Run) {
    r.setup = setup(r.student, r.token); // Same immutable session, fresh signed URLs.
    void r.setup.catch(() => undefined);
    for (const pose of POSES) {
      const frame = r.frames[pose];
      if (!frame) continue;
      const task = uploadOne(r, frame);
      r.uploads[pose] = task;
      void task.catch(() => undefined);
    }
  }
  async function finish(r: Run) {
    if (!valid(r)) return;
    stopCamera();
    setStage("finishing");
    try {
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
      r.frames = {};
      setStage("done");
    } catch (cause) {
      if (!valid(r)) return;
      const message = cause instanceof Error ? cause.message : "UNKNOWN";
      const category = message.includes("NETWORK_OR_CORS") ? "R2 PUT / CORS" :
        message.includes("UPLOAD_") ? "R2 HTTP" : "Convex / network";
      console.warn("Enrollment upload failed at", category);
      setDebugError(category + ": " + message.replace(/https?:\/\/\S+/g, "[URL]").slice(0, 100));
      setFailureReason("Your completed captures are kept for retry while this page stays open.");
      setErrorMode("upload");
      setStage("error");
    }
  }
  async function retry() {
    if (retrying.current) return;
    retrying.current = true;
    try {
      const r = run.current;
      if (errorMode === "upload" && r && valid(r)) {
        const missing = POSES.filter((pose) => !r.frames[pose]);
        if (missing.includes("frontal")) {
          r.frames = {};
          r.uploads = {};
          r.captured.clear();
          r.evidence = {};
          r.baseline = null;
        } else {
          for (const pose of missing) {
            r.captured.delete(pose);
            delete r.evidence[pose];
            delete r.uploads[pose];
          }
        }
        setDone([...r.captured]);
        refreshUploads(r);
        if (missing.length === 0) await finish(r);
        else await openCamera(r);
        return;
      }
      stopCamera();
      if (!r || !valid(r)) {
        await start();
        return;
      }
      if (errorMode === "scan") {
        tracker.current = null;
        try { tracker.current = await restartTracker(); }
        catch (cause) {
          setDebugError(cause instanceof Error ? cause.message : "Tracker restart failed");
          setFailureReason("Face tracker could not restart.");
          setStage("error");
          return;
        }
      }
      await openCamera(r);
    } finally {
      retrying.current = false;
    }
  }

  useEffect(() => {
    if (stage !== "scan" || !tracker.current || !video.current || !oval.current) return;
    const r = run.current;
    if (!r) return;
    return startScan({
      video: video.current,
      oval: oval.current,
      viewport: cameraAssembly.current ?? oval.current,
      tracker: tracker.current,
      signal: r.abort.signal,
      initialCaptured: [...r.captured],
      initialNeutral: r.baseline,
      initialFrontalFocus: r.evidence.frontal?.face.blurScore ?? null,
      onUpdate(update) {
        if (!valid(r)) return;
        if (scanPrompt.current && scanPrompt.current.textContent !== update.prompt) {
          scanPrompt.current.textContent = update.prompt;
        }
        paintGuidance(update.ovalHeat, update.heat);
        paintReadyPose(update.readyPose);
      },
      onCapture(capture, captured) {
        if (!valid(r)) return;
        r.captured.add(capture.pose);
        r.baseline = capture.neutral;
        r.evidence[capture.pose] = { face: capture.face, time: capture.capturedAt };
        queueUpload(r, capture.pose, capture.photo, capture.processing);
        setDone(captured);
        ding();
      },
      onComplete() { if (valid(r)) void finish(r); },
      onError(cause) {
        if (!valid(r)) return;
        stopCamera();
        const error = cause instanceof Error ? cause.message : "Face tracker failed";
        diagnostics.current = { ...diagnostics.current, lastTrackerError: error };
        setDebugError(error);
        setFailureReason("Face tracking stopped. Please retry the scan.");
        setErrorMode("scan");
        setStage("error");
      },
      onDiagnostics: DEBUG ? (value, label) => {
        const track = stream.current?.getVideoTracks()[0];
        const settings = track?.getSettings();
        const maxFrameRate = track?.getCapabilities?.().frameRate?.max;
        const trackerInfo = value.tracker as { delegate?: string } | undefined;
        const face = value.face as { yaw?: number; pitch?: number; roll?: number; count?: number } | undefined;
        const buildSource = document.querySelector('script[type="module"][src*="main"]')?.getAttribute("src") ?? "";
        const build = /main-([^.]+)\.js/.exec(buildSource)?.[1]?.slice(0, 7) ?? "dev";
        const trackedFps = Number(value.trackedFps ?? 0);
        const meanTaskMs = Number(value.meanTaskMs ?? 0);
        const line1 = `BUILD ${build}  CAM ${settings?.width ?? "?"}x${settings?.height ?? "?"}@${Math.round(settings?.frameRate ?? 0)} MAX${maxFrameRate ? Math.round(maxFrameRate) : "?"}`;
        const line2 = `TRACK ${trackerInfo?.delegate ?? "?"} ${trackedFps}fps ${meanTaskMs}ms  FACE ${face?.count ?? 0}  Y ${Math.round(face?.yaw ?? 0)} P ${Math.round(face?.pitch ?? 0)} R ${Math.round(face?.roll ?? 0)}`;
        diagnostics.current = {
          ...diagnostics.current,
          build: buildSource || undefined,
          browser: navigator.userAgent,
          camera: { width: settings?.width, height: settings?.height, frameRate: settings?.frameRate,
            maxFrameRate },
          ...value,
        };
        setStats(`${label}\n${line1}\n${line2}`);
      } : undefined,
    });
  }, [stage]);

  const scanning = stage === "scan";
  function startOver() {
    stopCamera();
    if (errorMode === "scan") {
      tracker.current = null;
      void restartTracker().then((model) => {
        if (alive.current) tracker.current = model;
      }).catch(() => undefined);
    }
    reset();
    setName("");
    setStage("name");
  }
  return <main className="enrollment">
    <div className="camera-assembly" aria-hidden={!scanning} ref={cameraAssembly}>
      <video className="preview" ref={video} autoPlay muted playsInline onResize={fitPreview} />
      <div className={"face-oval" + (done.includes("frontal") ? " locked" : "")} ref={oval}>
        <div className="oval-border" />
        <span ref={topDot} className={"pose-dot top" + (done.includes("vertical") ? " locked" : "")} />
        <span ref={leftDot} className={"pose-dot left" + (done.includes("left_34") ? " locked" : "")} />
        <span ref={rightDot} className={"pose-dot right" + (done.includes("right_34") ? " locked" : "")} />
      </div>
    </div>
    {stage === "name" ? <form className="name-form" onSubmit={(e) => { void start(e); }}>
      <h1>Name</h1><input aria-label="Name" placeholder="Name" autoComplete="name" required autoFocus
        maxLength={128} value={name} onChange={(e) => setName(e.target.value)} />
      <button type="submit" disabled={!name.trim()}>Continue</button>
    </form> : stage === "permission" ? <section className="center-state" role="status">
      <h1>{prompt}</h1>{prompt !== "Opening camera" && <button onClick={() => { void start(); }}>Retry</button>}
    </section> : scanning ? <section className="scan-controls" aria-live="polite">
      <h1 ref={scanPrompt}>Fit your face in the oval</h1>
      <p className="scan-progress">{done.length} of {POSES.length} captured</p>
    </section> : stage === "finishing" ? <section className="center-state" role="status">
      <div className="done-mark success-mark capture-complete" aria-hidden="true">
        <svg className="done-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round"><path d="m5 12 4.5 4.5L19 7" /></svg>
      </div><h1>All four captured</h1><p>Saving enrollment…</p><span className="spinner saving-spinner" />
    </section> : stage === "done" ? <section className="center-state">
      <div className="done-mark success-mark" aria-hidden="true">
        <svg className="done-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
          <path d="m5 12 4.5 4.5L19 7" />
        </svg>
      </div>
      <h1 className="success-title">Submitted as <span>"{name.trim()}"</span></h1>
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
      {debugError && <p>{debugError}</p>}
    </div>}
  </main>;
}
