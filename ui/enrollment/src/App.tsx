import { useEffect, useRef, useState, type CSSProperties, type FormEvent } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "@smartcampus/backend/api";
import type { Id } from "@smartcampus/backend/dataModel";
import type { FaceTracker } from "./faceTracker";
import type { FaceGuidanceResult, FaceLandmark } from "./faceGuidance";
import { captureMotionSteady, faceFitsOval, framingHeat, headSpeedDegreesPerSecond, isSweepFrameStable,
  MAX_CAPTURE_HEAD_SPEED, poseHeat, poseReady,
  STUDENT_CAPTURE_POSES, type CapturePose, type NeutralPose } from "./enrollment/capturePolicy";
import { faceSharpness, MIN_FACE_SHARPNESS } from "./enrollment/sharpness";
import { requestCameraStream } from "./enrollment/camera";
import { onCameraFrame, freezeCameraFrame } from "./enrollment/cameraFrame";
import { deadline, putJpeg } from "./enrollment/upload";

type Stage = "name" | "permission" | "scan" | "finishing" | "done" | "error";
type Session = { sessionId: Id<"enrollmentSessions">; sessionToken: string };
type Plan = { uploads: Array<{ url: string; objectKey: string; processing?: { url: string; objectKey: string } }> };
type Frame = { pose: CapturePose; source: Blob; processing: Blob };
type Uploaded = { objectKey: string; sizeBytes: number; sha256: string; processingObjectKey: string;
  processingSizeBytes: number; processingSha256: string };
type Run = { token: string; student: string; abort: AbortController; setup: Promise<{ session: Session; plan: Plan }>;
  frames: Partial<Record<CapturePose, Frame>>; uploads: Partial<Record<CapturePose, Promise<Uploaded>>>;
  captured: Set<CapturePose>; baseline: NeutralPose | null;
  evidence: Partial<Record<CapturePose, { face: FaceGuidanceResult; time: number }>>; session?: Session };
const convexUrl = (import.meta.env.VITE_CONVEX_URL ?? "").trim().replace(/^['"]|['"]$/g, "");
const client = convexUrl ? new ConvexReactClient(convexUrl) : null;
const POSES = STUDENT_CAPTURE_POSES;
const DOTS: CapturePose[] = ["vertical", "left_34", "right_34"];
const DEBUG = new URLSearchParams(location.search).has("debug");
const TRACKING_SIDE = 512;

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
function playerFrameCount(player: HTMLVideoElement) {
  return player.getVideoPlaybackQuality?.().totalVideoFrames ?? 0;
}
function jpeg(src: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => src.toBlob(
    (blob) => blob ? resolve(blob) : reject(new Error("ENCODE")), "image/jpeg", .92));
}
async function checksum(blob: Blob) {
  const bytes = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, "0")).join("");
}
function metadata(pose: CapturePose, f: FaceGuidanceResult) {
  return { poseBucket: pose, yaw: f.yaw, pitch: f.pitch, roll: f.roll, scale: f.scale,
    centerOffset: f.centerOffset, brightnessMean: f.brightnessMean, brightnessStd: f.brightnessStd,
    blurScore: f.blurScore, stability: f.stability, faceCount: f.faceCount,
    guideOk: true, captureEligible: true, poseTrusted: isSweepFrameStable(f.stability) };
}
function promptFor(f: FaceGuidanceResult, fits: boolean, next: CapturePose) {
  if (f.faceCount > 1) return "Only one person in view";
  if (f.faceCount !== 1) return "Fit your face in the oval";
  if (f.scale < .23) return "Move closer";
  if (f.scale > .68) return "Move farther away";
  if (!fits || f.centerOffset >= .22) return "Center your face in the oval";
  if (f.brightnessMean > 215) return "Less glare";
  if (f.brightnessMean < 65 || f.brightnessStd < 18) return "More light";
  if (Math.abs(f.roll) > 12) return "Keep your head upright";
  if (next === "frontal") return "Look straight ahead";
  if (next === "vertical") return "Lift your chin";
  return next === "left_34" ? "Turn left" : "Turn right";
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
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState(false);
  const [trackerStarted, setTrackerStarted] = useState(false);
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
  const previous = useRef<FaceLandmark[] | null>(null);
  const audio = useRef<AudioContext | null>(null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    const began = performance.now();
    void loadTracker().then((model) => {
      diagnostics.current.trackerInitializationMs = Math.round(performance.now() - began);
      tracker.current = model;
      if (alive.current) setModelReady(true);
    }).catch(() => { if (alive.current) setModelError(true); });
    return () => {
      alive.current = false;
      run.current?.abort.abort();
      stream.current?.getTracks().forEach((track) => track.stop());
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
    previous.current = null;
    setDone([]);
    setHeat({});
    setOvalHeat(0);
    setFailureReason("");
    setCurrentSession(null);
    setModelError(false);
    setTrackerStarted(false);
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
      evidence: {},
      setup: null as unknown as Run["setup"] };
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
    } catch {
      stopCamera();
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
      // Re-reserve the same R2 keys with captured pose metadata while the
      // final JPEGs upload. The existing production Convex API supports this,
      // so no new backend deployment or second image upload is required.
      const finalizeMetadata = (async () => {
        const { session } = await r.setup;
        await deadline(createUrls({ sessionId: session.sessionId, sessionToken: session.sessionToken,
          frames: POSES.map((pose) => {
            const evidence = r.evidence[pose];
            if (!evidence) throw new Error("MISSING_CAPTURE");
            return { contentType: "image/jpeg", processingContentType: "image/jpeg",
              processingVariant: "jpeg-max720-v1", poseBucket: pose,
              timestampMs: evidence.time, guidance: metadata(pose, evidence.face) };
          }),
        }));
        return session;
      })();
      const pendingUploads = POSES.map((pose) => {
        const task = r.uploads[pose];
        if (!task) throw new Error("MISSING_CAPTURE");
        return task;
      });
      let uploaded: Uploaded[];
      let session: Session;
      try {
        [uploaded, session] = await Promise.all([Promise.all(pendingUploads), finalizeMetadata]);
      } catch (cause) {
        // Promise.all rejects on the first failure. Wait for all JPEGs to
        // finish encoding before showing Retry, otherwise a quick tap can
        // mistake an unfinished image for a missing capture.
        await Promise.allSettled([...pendingUploads, finalizeMetadata]);
        throw cause;
      }
      if (!valid(r)) return;
      await completeUpload({ sessionId: session.sessionId, sessionToken: session.sessionToken, frames: uploaded });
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
    if (stage !== "scan" || !cameraReady || !modelReady || !tracker.current || !video.current) return;
    const r = run.current;
    if (!r) return;
    let active = true, lastTry = -Infinity, lastMediaTime = -1;
    let cancelFrame = () => {};
    let lastReport = performance.now(), samples = 0, totalMs = 0, maxMs = 0;
    let lastPresented = playerFrameCount(video.current!);
    let taskMs = 0, transferMs = 0, snapshotMs = 0, resizeMs = 0, tuningMs = 0;
    let priorPose: NeutralPose | null = null, priorAt = 0;
    let hintUntil = 0, lastSharpness: number | null = null;
    let best: { photo: HTMLCanvasElement; face: FaceGuidanceResult; time: number } | null = null;
    let heldPose: CapturePose | undefined, heldAt = 0, goodSamples = 0;
    let inferenceFailures = 0;
    const player = video.current;
    // Each run owns its pixels, including while a stopped run finishes an RPC.
    let low = canvas(player.videoWidth || 640, player.videoHeight || 480, TRACKING_SIDE);
    const schedule = () => {
      if (active && valid(r)) cancelFrame = onCameraFrame(player, (_time, mediaTime) => { void scan(mediaTime); });
    };
    const scan = async (mediaTime: number) => {
      if (!active || !valid(r)) return;
      if (!player.videoWidth || !player.videoHeight || mediaTime === lastMediaTime) { schedule(); return; }
      lastMediaTime = mediaTime;
      let frozen: Awaited<ReturnType<typeof freezeCameraFrame>> | undefined;
      try {
        frozen = await freezeCameraFrame(player);
        if (!active || !valid(r)) return;
        const time = frozen.startedAt;
        const afterSnapshot = performance.now();
        const sourceWidth = frozen.image.width, sourceHeight = frozen.image.height;
        const ratio = Math.min(1, TRACKING_SIDE / Math.max(sourceWidth, sourceHeight));
        const expectedWidth = Math.round(sourceWidth * ratio);
        const expectedHeight = Math.round(sourceHeight * ratio);
        if (low.width !== expectedWidth || low.height !== expectedHeight) {
          low = canvas(sourceWidth, sourceHeight, TRACKING_SIDE);
          previous.current = null;
        }
        draw(low, frozen.image);
        const afterResize = performance.now();
        const observed = await tracker.current!.analyze(low, previous.current, time);
        if (!active || !valid(r)) return;
        setTrackerStarted(true);
        inferenceFailures = 0;
        samples++;
        const elapsed = performance.now() - frozen.startedAt;
        totalMs += elapsed;
        maxMs = Math.max(maxMs, elapsed);
        snapshotMs += afterSnapshot - frozen.startedAt;
        resizeMs += afterResize - afterSnapshot;
        taskMs += observed.timing.taskMs;
        transferMs += observed.timing.bitmapMs + observed.timing.transferMs + observed.timing.guidanceMs;
        tuningMs += observed.timing.tuningMs;
        previous.current = observed.landmarks;
        drawPoints(observed.landmarks);
        if (DEBUG) {
          const readyAt = performance.now();
          requestAnimationFrame(() => { diagnostics.current.nextPaintWaitMs = performance.now() - readyAt; });
        }
        const f = observed.result;
        const elapsedMs = frozen.startedAt - priorAt;
        const speed = headSpeedDegreesPerSecond(priorPose, f, elapsedMs);
        const steady = captureMotionSteady(speed, f.stability, elapsedMs);
        priorPose = f.faceCount === 1 ? { yaw: f.yaw, pitch: f.pitch } : null;
        priorAt = frozen.startedAt;
        const inside = faceFitsOval(f, sourceWidth, sourceHeight,
          oval.current?.clientWidth ?? 0, oval.current?.clientHeight ?? 0);
        const warmth = framingHeat(f, inside);
        const framed = warmth === .8;
        setOvalHeat(warmth);
        setHeat(Object.fromEntries(DOTS.map((pose) => [
          pose, poseHeat(f, pose, framed),
        ])));
        const pending = r.captured.has("frontal") ? DOTS.filter((p) => !r.captured.has(p)) : ["frontal" as CapturePose];
        const near = pending.find((p) => poseReady(f, p, inside, false, r.baseline ?? undefined));
        if (!near || !steady || heldPose !== near) {
          if (best) best.photo.width = best.photo.height = 1;
          best = null;
          goodSamples = 0;
          heldPose = steady ? near : undefined;
          heldAt = frozen.startedAt;
        }
        if (!near || time >= hintUntil) setPrompt(near
          ? speed > MAX_CAPTURE_HEAD_SPEED && Number.isFinite(speed) ? "Move slower" : "Hold still"
          : promptFor(f, inside, pending[0] ?? "frontal"));
        const reportedAt = performance.now();
        if (DEBUG && reportedAt - lastReport > 1000) {
          const settings = stream.current?.getVideoTracks()[0]?.getSettings();
          const nominalCameraFps = settings?.frameRate;
          const presented = playerFrameCount(player);
          const previewFps = presented > lastPresented ? Math.round((presented - lastPresented) * 1000 / (reportedAt - lastReport)) : null;
          diagnostics.current = { ...diagnostics.current,
            build: document.querySelector('script[type="module"][src*="main"]')?.getAttribute("src"),
            browser: navigator.userAgent,
            camera: { width: settings?.width, height: settings?.height, frameRate: settings?.frameRate, measuredPreviewFps: previewFps },
            tracker: { kind: tracker.current?.kind, delegate: tracker.current?.delegate, renderer: tracker.current?.renderer },
            samples, trackedFps: Math.round(samples * 1000 / (reportedAt - lastReport)),
            meanMs: { snapshot: snapshotMs / samples, resize: resizeMs / samples, task: taskMs / samples,
              transferAndGuidance: transferMs / samples, tuning: tuningMs / samples, total: totalMs / samples },
            maximumResultMs: maxMs,
            motion: { degreesPerSecond: speed, normalizedPerSecond: f.stability * 1000 / elapsedMs },
            face: { yaw: f.yaw, pitch: f.pitch, roll: f.roll, count: f.faceCount,
              scale: f.scale, centerOffset: f.centerOffset, insideOval: inside,
              brightnessMean: f.brightnessMean, brightnessStd: f.brightnessStd },
            capture: { pending, near, steady, goodSamples, heldMs: frozen.startedAt - heldAt,
              lastSharpness, neutral: r.baseline },
          };
          setStats((nominalCameraFps ? Math.round(nominalCameraFps) + "fps camera setting | " : "") +
            tracker.current?.kind + "/" + tracker.current?.delegate + " " + Math.round(samples * 1000 / (reportedAt - lastReport)) +
            "fps tracked, " + Math.round(totalMs / samples) + "ms avg / " + Math.round(maxMs) + "ms max | " +
            Math.round(taskMs / samples) + "ms task, " + Math.round(transferMs / samples) + "ms transfer | " +
            r.captured.size + "/" + POSES.length);
          lastReport = reportedAt;
          lastPresented = presented;
          samples = 0;
          totalMs = 0;
          maxMs = 0;
          taskMs = transferMs = snapshotMs = resizeMs = tuningMs = 0;
        }
        if (near && steady && time - lastTry > 60) {
          lastTry = time;
          // Score the real full-resolution face, excluding hair/background.
          // This rejects defocus and motion smear, not just fast movement.
          f.blurScore = faceSharpness(frozen.image, f.bounds);
          lastSharpness = f.blurScore;
          if (f.blurScore < MIN_FACE_SHARPNESS) {
            hintUntil = time + 750;
            setPrompt("Hold still. Check that the lens is clean");
          }
          if (poseReady(f, near, inside, true, r.baseline ?? undefined)) {
            goodSamples++;
            if (!best || f.blurScore > best.face.blurScore) {
              const photo = best?.photo ?? canvas(sourceWidth, sourceHeight, 1920);
              draw(photo, frozen.image);
              best = { photo, face: f, time: frozen.capturedAt };
            }
            // Let the turn stop before choosing the clearest of distinct
            // camera frames. Every pose gets the same brief capture window.
            if (goodSamples < 3 || frozen.startedAt - heldAt < 200) return;
            const { photo, face, time: capturedAt } = best;
            best = null;
            r.captured.add(near);
            r.evidence[near] = { face, time: capturedAt };
            if (near === "frontal") r.baseline = { yaw: face.yaw, pitch: face.pitch };
            queueUpload(r, near, photo);
            setDone([...r.captured]);
            ding();
            if (r.captured.size === POSES.length) { active = false; void finish(r); return; }
          }
        }
      } catch (cause) {
        if (!active || !valid(r)) return;
        // A timed-out worker is terminated by the tracker. Waiting for it to
        // time out a second time adds 2.5 seconds without a chance to recover.
        const workerTimedOut = tracker.current?.kind === "worker"
          && cause instanceof Error && cause.message.includes("timed out");
        if (++inferenceFailures < 2 && !workerTimedOut) return;
        if (tracker.current?.kind === "worker") {
          setPrompt("Starting face tracker");
          try {
            // A worker can initialize successfully yet fail to process a
            // camera bitmap on Safari. Recover without a manual Retry.
            const fallback = await restartTracker();
            if (alive.current) tracker.current = fallback;
            if (!active || !valid(r)) return;
            previous.current = null;
            priorPose = null;
            priorAt = 0;
            inferenceFailures = 0;
          } catch {
            if (active && valid(r)) setModelError(true);
            active = false;
            return;
          }
        } else {
          active = false;
          setModelError(true);
          return; // A permanent failure should not spin at 20 errors/sec.
        }
      } finally {
        frozen?.close();
        schedule();
      }
    };
    schedule();
    return () => {
      active = false; cancelFrame();
      if (best) best.photo.width = best.photo.height = 1;
    };
  }, [stage, cameraReady, modelReady]);

  const scanning = stage === "scan" && trackerStarted;
  const preparing = stage === "scan" && !trackerStarted;
  const trackerRetry = modelError && <button onClick={() => {
    setModelError(false);
    setTrackerStarted(false);
    void restartTracker().then((ready) => {
      tracker.current = ready; previous.current = null; setModelReady(false);
      requestAnimationFrame(() => setModelReady(true));
    }).catch(() => setModelError(true));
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
    </section> : preparing ? <section className="center-state preparing-state" role="status" aria-busy={!modelError}>
      {!modelError && <span className="spinner" aria-hidden="true" />}
      <h1>{modelError ? "Tracker unavailable" : "Preparing your scan"}</h1>
      {!modelError && <p>This may take a few seconds the first time.</p>}
      {trackerRetry}
    </section> : scanning ? <section className="scan-controls" aria-live="polite">
      <h1>{modelError ? "Tracker unavailable" : modelReady ? prompt : "Starting scan"}</h1>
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
      {stats || (modelReady ? "Measuring camera..." : "Loading tracker...")}
      <button onClick={() => {
        void navigator.clipboard.writeText(JSON.stringify(diagnostics.current, null, 2))
          .then(() => setCopyStatus("Copied"), () => setCopyStatus("Copy failed"));
      }}>{copyStatus}</button>
      {stage === "error" && debugError && <p>{debugError}</p>}
    </div>}
  </main>;
}
