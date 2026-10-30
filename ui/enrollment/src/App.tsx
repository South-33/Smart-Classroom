import { useEffect, useRef, useState, type FormEvent } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "@smartcampus/backend/api";
import type { Id } from "@smartcampus/backend/dataModel";
import { analyzeFaceFrame, loadFaceLandmarker, type FaceGuidanceResult, type FaceLandmark } from "./faceGuidance";
import { captureFeedback, faceFitsOval, poseDistance, poseReady, STUDENT_CAPTURE_POSES, type CapturePose } from "./enrollment/capturePolicy";
import { requestCameraStream, waitForFirstCameraFrame } from "./enrollment/camera";
import { shouldAnalyzeMediaFrame } from "./enrollment/framePacing";

type Stage = "name" | "permission" | "scan" | "saving" | "done" | "error";
type Capture = { image: HTMLCanvasElement; guidance: FaceGuidanceResult; score: number; time: number };
type Frame = { source: Blob; processing: Blob; pose: CapturePose; guidance: FaceGuidanceResult; time: number };
type Status = { status: string; latestRejectionReason?: string };
const url = (import.meta.env.VITE_CONVEX_URL ?? "").trim().replace(/^['"]|['"]$/g, "");
const convex = url ? new ConvexReactClient(url) : null;
// Retain a sharp original for future model re-embedding; tracking stays at 512.
// Bound the per-frame copy to keep memory use reasonable on Android phones.
const MAX_SOURCE_SIDE = 2560;
const MAX_INFERENCE_SIDE = 512;
const MAX_PROCESSING_SIDE = 720;
const MIN_ANALYSIS_GAP_MS = 65;
const MIN_GOOD_FRAMES = 2;

function canvasFor(width: number, height: number, maximum: number): HTMLCanvasElement {
  const scale = Math.min(1, maximum / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  return canvas;
}

function copyCanvas(source: HTMLCanvasElement, maxSide: number): HTMLCanvasElement {
  const output = canvasFor(source.width, source.height, maxSide);
  output.getContext("2d", { alpha: false })?.drawImage(source, 0, 0, output.width, output.height);
  return output;
}

function jpeg(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("Photo encoding failed")), "image/jpeg", 0.96),
  );
}

async function checksum(blob: Blob): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function cameraError(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "Allow camera access in your browser settings.";
  if (name === "NotFoundError") return "No camera was found.";
  if (name === "NotReadableError") return "Your camera is in use. Close other camera apps.";
  return error instanceof Error ? error.message : "Could not start the camera.";
}

function metadata(pose: CapturePose, face: FaceGuidanceResult) {
  return {
    poseBucket: pose, yaw: face.yaw, pitch: face.pitch, roll: face.roll,
    centerOffset: face.centerOffset, scale: face.scale,
    brightnessMean: face.brightnessMean, brightnessStd: face.brightnessStd,
    blurScore: face.blurScore, stability: face.stability, faceCount: face.faceCount,
    guideOk: true, captureEligible: true, poseTrusted: true,
  };
}

export default function App() {
  if (!convex) {
    return <main className="page"><h1>Enrollment unavailable</h1><p>Camera enrollment is not configured.</p></main>;
  }
  return <ConvexProvider client={convex}><Enrollment /></ConvexProvider>;
}

function Enrollment() {
  const createSession = useMutation(api.enrollment.createSession);
  const uploadUrls = useAction(api.r2.createFrameUploadUrls);
  const markUploaded = useMutation(api.enrollment.markFramesUploaded);
  const [sessionId, setSessionId] = useState<Id<"enrollmentSessions"> | null>(null);
  const [sessionToken, setSessionToken] = useState<string | null>(null);
  const serverStatus = useQuery(api.enrollment.getSessionStatus,
    sessionId && sessionToken ? { sessionId, sessionToken } : "skip") as Status | null | undefined;

  const [stage, setStage] = useState<Stage>("name");
  const [name, setName] = useState("");
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState("");
  const [cameraReady, setCameraReady] = useState(false);
  const [message, setMessage] = useState("Look straight ahead");
  const [heat, setHeat] = useState(0);
  const [captured, setCaptured] = useState<CapturePose[]>([]);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState<"scan" | "upload">("scan");

  const video = useRef<HTMLVideoElement | null>(null);
  const oval = useRef<HTMLDivElement | null>(null);
  const media = useRef<MediaStream | null>(null);
  const landmarker = useRef<Awaited<ReturnType<typeof loadFaceLandmarker>> | null>(null);
  const previous = useRef<FaceLandmark[] | null>(null);
  const sound = useRef<AudioContext | null>(null);
  const images = useRef<Partial<Record<CapturePose, Capture>>>({});
  const current = useRef(0);
  const goodCount = useRef(0);
  const lastFrameTime = useRef(-1);
  const lastAnalysisAt = useRef(-Infinity);
  const analysisCanvas = useRef<HTMLCanvasElement | null>(null);
  const frameCanvas = useRef<HTMLCanvasElement | null>(null);
  const token = useRef("");
  const committing = useRef(false);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    // Start downloading and initializing immediately; camera permission waits for a name.
    void loadFaceLandmarker().then((ready) => {
      landmarker.current = ready;
      if (mounted.current) setModelReady(true);
    }).catch((reason: unknown) => {
      if (mounted.current) setModelError(reason instanceof Error ? reason.message : "Face tracker unavailable");
    });
    return () => {
      mounted.current = false;
      media.current?.getTracks().forEach((track) => track.stop());
      void sound.current?.close();
    };
  }, []);

  useEffect(() => {
    if (stage !== "saving" || !sessionId || !serverStatus) return;
    if (serverStatus.status === "completed") {
      images.current = {};
      setStage("done");
      stopCamera();
    } else if (serverStatus.status === "failed" || serverStatus.status === "canceled") {
      setError(serverStatus.latestRejectionReason || "The final face check did not pass.");
      setRetry("scan");
      setStage("error");
    }
  }, [stage, sessionId, serverStatus]);

  useEffect(() => {
    if (stage !== "saving") return;
    const id = window.setTimeout(() => {
      setError("Saving is taking longer than expected. Check your connection.");
      setRetry("scan");
      setStage("error");
    }, 180_000);
    return () => clearTimeout(id);
  }, [stage]);

  function stopCamera() {
    media.current?.getTracks().forEach((track) => track.stop());
    media.current = null;
    setCameraReady(false);
  }

  async function startCamera(event?: FormEvent) {
    event?.preventDefault();
    if (!name.trim()) return;
    if (!sound.current) {
      try { sound.current = new AudioContext(); } catch { /* Sound is optional. */ }
    }
    void sound.current?.resume().catch(() => {});
    setStage("permission");
    setError("");
    try {
      stopCamera();
      const stream = await requestCameraStream();
      if (!mounted.current) { stream.getTracks().forEach((track) => track.stop()); return; }
      media.current = stream;
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (media.current !== stream || !mounted.current) return;
        setError("The camera disconnected. Allow access and try again.");
        setRetry("scan");
        setStage("error");
      }, { once: true });
      const settings = stream.getVideoTracks()[0]?.getSettings();
      if (settings) console.info("Enrollment camera mode", settings.width, settings.height, settings.frameRate);
      if (!video.current) throw new Error("Camera preview unavailable");
      video.current.srcObject = stream;
      await video.current.play();
      await waitForFirstCameraFrame(video.current);
      setCameraReady(true);
      startScan();
    } catch (cause) {
      stopCamera();
      setError(cameraError(cause));
    }
  }

  function startScan() {
    images.current = {};
    current.current = 0;
    goodCount.current = 0;
    lastFrameTime.current = -1;
    lastAnalysisAt.current = -Infinity;
    previous.current = null;
    setCaptured([]);
    setHeat(0);
    setMessage("Look straight ahead");
    setSessionId(null);
    setSessionToken(null);
    token.current = "";
    setStage("scan");
    committing.current = false;
  }

  function ding() {
    const audio = sound.current;
    if (audio?.state === "running") {
      const oscillator = audio.createOscillator();
      const volume = audio.createGain();
      const at = audio.currentTime;
      oscillator.type = "sine";
      oscillator.frequency.setValueAtTime(820, at);
      oscillator.frequency.exponentialRampToValueAtTime(1050, at + 0.09);
      volume.gain.setValueAtTime(0.07, at);
      volume.gain.exponentialRampToValueAtTime(0.001, at + 0.22);
      oscillator.connect(volume).connect(audio.destination);
      oscillator.start(at);
      oscillator.stop(at + 0.23);
    }
    navigator.vibrate?.(18);
  }

  function startOver() {
    stopCamera();
    images.current = {};
    setName("");
    setStage("name");
    setError("");
    setSessionId(null);
    setSessionToken(null);
    token.current = "";
    setCaptured([]);
  }

  async function save() {
    if (committing.current) return;
    committing.current = true;
    setStage("saving");
    setMessage("Saving");
    try {
      const frames = await Promise.all(STUDENT_CAPTURE_POSES.map(async (pose): Promise<Frame> => {
        const selection = images.current[pose];
        if (!selection) throw new Error("One face angle is missing.");
        const [source, processing] = await Promise.all([
          jpeg(selection.image),
          jpeg(copyCanvas(selection.image, MAX_PROCESSING_SIDE)),
        ]);
        return { source, processing, pose, guidance: selection.guidance, time: selection.time };
      }));
      await upload(frames);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Upload failed.");
      setRetry("upload");
      setStage("error");
    } finally {
      committing.current = false;
    }
  }

  async function upload(frames: Frame[]) {
    if (!token.current) token.current = crypto.randomUUID() + crypto.randomUUID();
    const session = await createSession({
      studentId: name.trim(), sessionToken: token.current, sourceName: "Student web app",
      deviceLabel: navigator.userAgent.slice(0, 120), targetCount: 3,
    });
    setSessionId(session.sessionId);
    setSessionToken(session.sessionToken);
    const plan = await uploadUrls({
      sessionId: session.sessionId, sessionToken: session.sessionToken,
      frames: frames.map((frame) => ({
        contentType: "image/jpeg", processingContentType: "image/jpeg",
        processingVariant: "jpeg-max720-v1", poseBucket: frame.pose,
        timestampMs: frame.time, guidance: metadata(frame.pose, frame.guidance),
      })),
    });
    if (plan.uploads.length !== frames.length) throw new Error("Upload plan was incomplete.");
    const uploaded = await Promise.all(plan.uploads.map(async (entry, i) => {
      const frame = frames[i];
      if (!entry.processing) throw new Error("Processing photo upload missing.");
      const [sourceResponse, processingResponse, sourceHash, processingHash] = await Promise.all([
        fetch(entry.url, { method: "PUT", body: frame.source, headers: { "Content-Type": "image/jpeg" } }),
        fetch(entry.processing.url, { method: "PUT", body: frame.processing, headers: { "Content-Type": "image/jpeg" } }),
        checksum(frame.source), checksum(frame.processing),
      ]);
      if (!sourceResponse.ok || !processingResponse.ok) throw new Error("Photo upload failed. Check your connection.");
      return {
        objectKey: entry.objectKey, sizeBytes: frame.source.size, sha256: sourceHash,
        processingObjectKey: entry.processing.objectKey,
        processingSizeBytes: frame.processing.size, processingSha256: processingHash,
      };
    }));
    await markUploaded({ sessionId: session.sessionId, sessionToken: session.sessionToken, frames: uploaded });
  }

  useEffect(() => {
    if (stage !== "scan" || !cameraReady || !modelReady || !landmarker.current || !video.current) return;
    let active = true;
    let frameId = 0;
    let videoFrameId = 0;
    let finishId = 0;
    let heatValue = 0;
    let lastUiAt = -Infinity;
    const player = video.current;
    const schedule = () => {
      if (!active) return;
      if (player.requestVideoFrameCallback) {
        videoFrameId = player.requestVideoFrameCallback((time, frame) => analyze(time, frame.mediaTime));
      } else {
        frameId = requestAnimationFrame((time) => analyze(time, player.currentTime));
      }
    };
    const analyze = (time: number, mediaTime: number) => {
      if (!active) return;
      if (!shouldAnalyzeMediaFrame(mediaTime, lastFrameTime.current)
          || time - lastAnalysisAt.current < MIN_ANALYSIS_GAP_MS) { schedule(); return; }
      lastFrameTime.current = mediaTime;
      lastAnalysisAt.current = time;
      if (!player.videoWidth || !player.videoHeight || !landmarker.current) { schedule(); return; }
      try {
        if (!frameCanvas.current
            || frameCanvas.current.width !== Math.min(player.videoWidth, Math.round(player.videoWidth * Math.min(1, MAX_SOURCE_SIDE / Math.max(player.videoWidth, player.videoHeight))))
            || frameCanvas.current.height !== Math.min(player.videoHeight, Math.round(player.videoHeight * Math.min(1, MAX_SOURCE_SIDE / Math.max(player.videoWidth, player.videoHeight))))) {
          frameCanvas.current = canvasFor(player.videoWidth, player.videoHeight, MAX_SOURCE_SIDE);
          analysisCanvas.current = canvasFor(player.videoWidth, player.videoHeight, MAX_INFERENCE_SIDE);
        }
        const original = frameCanvas.current;
        const small = analysisCanvas.current!;
        original.getContext("2d", { alpha: false })!.drawImage(player, 0, 0, original.width, original.height);
        small.getContext("2d", { alpha: false })!.drawImage(original, 0, 0, small.width, small.height);
        // The original is copied BEFORE synchronous inference. Captures therefore
        // correspond to the analyzed pixels even if the camera advances meanwhile.
        const observation = analyzeFaceFrame(landmarker.current, small, previous.current, time);
        previous.current = observation.landmarks;
        const pose = STUDENT_CAPTURE_POSES[current.current];
        if (!pose) { schedule(); return; }
        const inside = faceFitsOval(
          observation.result, player.videoWidth, player.videoHeight,
          oval.current?.clientWidth ?? 0, oval.current?.clientHeight ?? 0,
        );
        const feedback = captureFeedback(observation.result, pose, inside);
        heatValue = heatValue * 0.55 + feedback.heat * 0.45;
        if (time - lastUiAt > 80) {
          setHeat(heatValue);
          setMessage(feedback.hint);
          lastUiAt = time;
        }
        if (poseReady(observation.result, pose, inside)) {
          goodCount.current += 1;
          const existing = images.current[pose];
          const score = 100 - poseDistance(observation.result.yaw, observation.result.pitch, observation.result.roll, pose)
            + Math.min(observation.result.blurScore / 100, 30);
          if (!existing || score > existing.score) {
            images.current[pose] = {
              image: copyCanvas(original, MAX_SOURCE_SIDE),
              guidance: observation.result,
              score, time: Math.max(0, Date.now()),
            };
          }
          if (goodCount.current >= MIN_GOOD_FRAMES) {
            current.current += 1;
            goodCount.current = 0;
            heatValue = 0;
            setCaptured([...STUDENT_CAPTURE_POSES.slice(0, current.current)]);
            ding();
            if (current.current === STUDENT_CAPTURE_POSES.length) {
              finishId = window.setTimeout(() => { if (active) void save(); }, 360);
              return;
            }
          }
        } else {
          goodCount.current = 0;
          // Do not complete a pose using a single isolated good camera frame.
          delete images.current[pose];
        }
      } catch {
        previous.current = null;
      }
      schedule();
    };
    schedule();
    return () => {
      active = false;
      cancelAnimationFrame(frameId);
      if (videoFrameId && player.cancelVideoFrameCallback) player.cancelVideoFrameCallback(videoFrameId);
      clearTimeout(finishId);
    };
  }, [stage, cameraReady, modelReady]);

  const pose = STUDENT_CAPTURE_POSES[captured.length] ?? STUDENT_CAPTURE_POSES[2];
  const hue = stage === "saving" ? 125 : Math.round(Math.min(1, heat) * 125);
  const title = stage === "scan" ? message : stage === "saving" ? "Saving" : stage === "done" ? "Enrolled" : "";
  const captureVisible = stage === "scan" || stage === "saving";

  return (
    <main className="enrollment">
      <div className="camera-assembly" aria-hidden={!captureVisible}>
        <div ref={oval} className={"face-oval" + (captureVisible ? " visible" : "")} style={{ "--heat": hue } as React.CSSProperties}>
          <video ref={video} className="preview" autoPlay muted playsInline />
          <div className="oval-border" />
          <span className={"pose-dot top" + (captured.includes("frontal") ? " locked" : pose === "frontal" && stage === "scan" ? " seeking" : "")} />
          <span className={"pose-dot left" + (captured.includes("left_34") ? " locked" : pose === "left_34" && stage === "scan" ? " seeking" : "")} />
          <span className={"pose-dot right" + (captured.includes("right_34") ? " locked" : pose === "right_34" && stage === "scan" ? " seeking" : "")} />
        </div>
      </div>
      {stage === "name" ? (
        <form className="name-form" onSubmit={(event) => { void startCamera(event); }}>
          <h1>Your name</h1>
          <input value={name} onChange={(event) => setName(event.target.value)} placeholder="Name" aria-label="Name" autoComplete="name" maxLength={128} required autoFocus />
          <button type="submit" disabled={!name.trim()}>Continue</button>
        </form>
      ) : stage === "permission" ? (
        <section className="center-state" role="status">
          <h1>{error || "Starting camera"}</h1>
          {error ? <button onClick={() => { void startCamera(); }}>Try again</button> : null}
        </section>
      ) : stage === "scan" ? (
        <section className="scan-controls" aria-live="polite">
          <h1>{modelError ? "Face tracker unavailable" : modelReady ? title : "Preparing face tracker"}</h1>
          {modelError ? <button onClick={() => {
            setModelError("");
            void loadFaceLandmarker().then((model) => {
              landmarker.current = model;
              setModelReady(true);
            }).catch((cause: unknown) => {
              setModelError(cause instanceof Error ? cause.message : "Face tracker unavailable");
            });
          }}>Retry</button> : null}
        </section>
      ) : stage === "saving" ? (
        <section className="scan-controls" role="status"><h1>Saving</h1><div className="spinner" /></section>
      ) : stage === "done" ? (
        <section className="center-state"><h1>Enrolled</h1><button onClick={startOver}>Done</button></section>
      ) : (
        <section className="center-state" role="alert">
          <h1>Try again</h1><p>{error}</p>
          <button onClick={() => {
            if (retry === "upload" && media.current && Object.keys(images.current).length === 3) void save();
            else if (media.current) startScan();
            else void startCamera();
          }}>Retry</button>
          <button className="quiet" onClick={startOver}>Start over</button>
        </section>
      )}
    </main>
  );
}
