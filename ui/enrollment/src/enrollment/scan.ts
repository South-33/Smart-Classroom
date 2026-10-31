import type { FaceTracker } from "../faceTracker";
import type { FaceGuidanceResult, FaceLandmark } from "../faceGuidance";
import {
  faceFitsOval,
  framingHeat,
  ovalQualityOk,
  poseHeat,
  poseReady,
  STUDENT_CAPTURE_POSES,
  type CapturePose,
  type NeutralPose,
} from "./capturePolicy";
import { freezeCameraFrame, onCameraFrame } from "./cameraFrame";
import { faceSharpness, MIN_FACE_SHARPNESS } from "./sharpness";
import { createPoseSmoother } from "./smoothPose";

const TRACKING_SIDE = 512;
const HOLD_MS = 220;
const HOLD_FRAMES = 3;

export type ScanTrackerState = "tracking" | "recovering" | "failed";

type ScanUpdate = {
  prompt: string;
  landmarks: FaceLandmark[] | null;
  ovalHeat: number;
  heat: Partial<Record<CapturePose, number>>;
};

type AcceptedCapture = {
  pose: CapturePose;
  photo: HTMLCanvasElement;
  face: FaceGuidanceResult;
  capturedAt: number;
  neutral: NeutralPose;
};

type ScanOptions = {
  video: HTMLVideoElement;
  oval: HTMLElement;
  tracker: FaceTracker;
  signal: AbortSignal;
  initialCaptured?: readonly CapturePose[];
  initialNeutral?: NeutralPose | null;
  restartTracker: () => Promise<FaceTracker>;
  onTrackerRecovered: (tracker: FaceTracker) => void;
  onTrackerState: (state: ScanTrackerState) => void;
  onUpdate: (update: ScanUpdate) => void;
  onCapture: (capture: AcceptedCapture, captured: CapturePose[]) => void;
  onComplete: () => void;
  onError: (cause: unknown) => void;
  onDiagnostics?: (value: Record<string, unknown>, label: string) => void;
};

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

function promptFor(face: FaceGuidanceResult, fits: boolean, next: CapturePose) {
  if (face.faceCount > 1) return "Only one person in view";
  if (face.faceCount !== 1) return "Fit your face in the oval";
  if (face.scale < .23) return "Move closer";
  if (face.scale > .68) return "Move farther away";
  if (!fits || face.centerOffset >= .22) return "Center your face in the oval";
  if (face.brightRatio > .20) return "Less glare";
  if (face.darkRatio > .30) return "More light";
  if (Math.abs(face.roll) > 15) return "Keep your head upright";
  if (next === "frontal") return "Look straight ahead";
  if (next === "vertical") return "Lift your chin";
  return next === "left_34" ? "Turn left" : "Turn right";
}

export function startScan(options: ScanOptions): () => void {
  let active = true;
  let currentTracker = options.tracker;
  let low = canvas(options.video.videoWidth || 640, options.video.videoHeight || 480, TRACKING_SIDE);
  let cancelFrame = () => {};
  let forceAnimationFrame = false;
  let lastMediaTime = -1;
  let lastCallbackAt = performance.now();
  let lastFreshFrameAt = lastCallbackAt;
  let inferenceFailures = 0;
  let recovering = false;
  let scanBusy = false;
  let heldPose: CapturePose | undefined;
  let heldAt = 0;
  let heldFrames = 0;
  let candidateBusy = false;
  let neutral: NeutralPose | null = options.initialNeutral ?? null;
  const captured = new Set<CapturePose>(options.initialCaptured ?? []);
  const smoother = createPoseSmoother();

  let reportAt = performance.now();
  let reportSamples = 0;
  let reportTaskMs = 0;
  let reportTotalMs = 0;

  const clearLive = (prompt: string) => {
    smoother.reset();
    options.onUpdate({ prompt, landmarks: null, ovalHeat: 0, heat: {} });
  };
  const valid = () => active && !options.signal.aborted;
  const resetHold = () => { heldPose = undefined; heldAt = 0; heldFrames = 0; };
  const fail = (cause: unknown) => {
    if (!valid()) return;
    active = false;
    cancelFrame();
    resetHold();
    clearLive("Tracker unavailable");
    options.onTrackerState("failed");
    options.onError(cause);
  };

  const schedule = () => {
    if (!valid() || recovering) return;
    cancelFrame = onCameraFrame(options.video, (time, mediaTime) => {
      lastCallbackAt = performance.now();
      void scan(time, mediaTime);
    }, forceAnimationFrame);
  };

  async function recoverTracker() {
    if (!valid() || recovering || currentTracker.kind !== "worker") return false;
    recovering = true;
    cancelFrame();
    resetHold();
    clearLive("Starting face tracker");
    options.onTrackerState("recovering");
    try {
      const recovered = await options.restartTracker();
      if (!valid()) return false;
      currentTracker = recovered;
      options.onTrackerRecovered(recovered);
      inferenceFailures = 0;
      return true;
    } catch (cause) {
      fail(cause);
      return false;
    } finally {
      recovering = false;
    }
  }

  async function captureCandidate(pose: CapturePose) {
    if (!valid() || candidateBusy) return;
    candidateBusy = true;
    let frozen: Awaited<ReturnType<typeof freezeCameraFrame>> | undefined;
    try {
      frozen = await freezeCameraFrame(options.video);
      if (!valid()) return;
      const sourceWidth = frozen.image.width;
      const sourceHeight = frozen.image.height;
      const ratio = Math.min(1, TRACKING_SIDE / Math.max(sourceWidth, sourceHeight));
      const width = Math.max(1, Math.round(sourceWidth * ratio));
      const height = Math.max(1, Math.round(sourceHeight * ratio));
      if (low.width !== width || low.height !== height) low = canvas(sourceWidth, sourceHeight, TRACKING_SIDE);
      draw(low, frozen.image);
      const checked = await currentTracker.analyze(low, performance.now());
      if (!valid()) return;
      const face = checked.result;
      const inside = faceFitsOval(
        face, sourceWidth, sourceHeight,
        options.oval.clientWidth, options.oval.clientHeight,
      );
      face.blurScore = faceSharpness(frozen.image, face.bounds);
      if (face.blurScore < MIN_FACE_SHARPNESS) {
        clearLive("Hold still. Check that the lens is clean");
        return;
      }
      if (!poseReady(face, pose, inside, true, neutral ?? undefined)) return;

      const photo = canvas(sourceWidth, sourceHeight, 1920);
      draw(photo, frozen.image);
      captured.add(pose);
      if (pose === "frontal") neutral = { yaw: face.yaw, pitch: face.pitch, roll: face.roll };
      if (!neutral) return;
      options.onCapture({ pose, photo, face, capturedAt: frozen.capturedAt, neutral }, [...captured]);
      resetHold();
      if (captured.size === STUDENT_CAPTURE_POSES.length) {
        active = false;
        cancelFrame();
        options.onComplete();
      }
    } finally {
      frozen?.close();
      candidateBusy = false;
    }
  }

  async function scan(time: number, mediaTime: number) {
    if (!valid() || candidateBusy || scanBusy) return;
    if (!options.video.videoWidth || !options.video.videoHeight || mediaTime === lastMediaTime) {
      schedule();
      return;
    }
    scanBusy = true;
    lastMediaTime = mediaTime;
    lastFreshFrameAt = performance.now();
    const started = performance.now();
    try {
      const sourceWidth = options.video.videoWidth;
      const sourceHeight = options.video.videoHeight;
      const ratio = Math.min(1, TRACKING_SIDE / Math.max(sourceWidth, sourceHeight));
      const width = Math.max(1, Math.round(sourceWidth * ratio));
      const height = Math.max(1, Math.round(sourceHeight * ratio));
      if (low.width !== width || low.height !== height) low = canvas(sourceWidth, sourceHeight, TRACKING_SIDE);
      draw(low, options.video);
      const observed = await currentTracker.analyze(low, time);
      if (!valid()) return;
      inferenceFailures = 0;
      options.onTrackerState("tracking");

      const { face, points } = smoother.next(observed.result, observed.landmarks, time);
      const inside = faceFitsOval(
        face, sourceWidth, sourceHeight,
        options.oval.clientWidth, options.oval.clientHeight,
      );
      const framed = ovalQualityOk(face, inside);
      const pending = captured.has("frontal")
        ? (["vertical", "left_34", "right_34"] as CapturePose[]).filter((pose) => !captured.has(pose))
        : (["frontal"] as CapturePose[]);
      const near = pending.find((pose) => poseReady(face, pose, inside, false, neutral ?? undefined));

      if (!near) {
        resetHold();
      } else if (heldPose !== near) {
        heldPose = near;
        heldAt = time;
        heldFrames = 1;
      } else {
        heldFrames++;
      }

      options.onUpdate({
        prompt: near ? "Hold still" : promptFor(face, inside, pending[0] ?? "frontal"),
        landmarks: points,
        ovalHeat: framingHeat(face, inside),
        heat: Object.fromEntries(((["vertical", "left_34", "right_34"] as CapturePose[])).map((pose) => [
          pose, poseHeat(face, pose, framed, neutral ?? undefined),
        ])),
      });

      reportSamples++;
      reportTaskMs += observed.timing.taskMs;
      reportTotalMs += performance.now() - started;
      const now = performance.now();
      if (options.onDiagnostics && now - reportAt >= 1000) {
        const fps = Math.round(reportSamples * 1000 / (now - reportAt));
        const meanTask = Math.round(reportTaskMs / reportSamples);
        const meanTotal = Math.round(reportTotalMs / reportSamples);
        options.onDiagnostics({
          tracker: { kind: currentTracker.kind, delegate: currentTracker.delegate },
          trackedFps: fps,
          meanTaskMs: meanTask,
          meanTotalMs: meanTotal,
          face: {
            yaw: face.yaw, pitch: face.pitch, roll: face.roll, count: face.faceCount,
            scale: face.scale, centerOffset: face.centerOffset,
            darkRatio: face.darkRatio, brightRatio: face.brightRatio,
          },
          capture: { pending, near, heldFrames, heldMs: heldAt ? time - heldAt : 0, neutral },
        }, `${currentTracker.kind}/${currentTracker.delegate} ${fps}fps tracked, ${meanTask}ms task | ${captured.size}/${STUDENT_CAPTURE_POSES.length}`);
        reportAt = now;
        reportSamples = 0;
        reportTaskMs = 0;
        reportTotalMs = 0;
      }

      if (near && heldFrames >= HOLD_FRAMES && time - heldAt >= HOLD_MS) {
        resetHold();
        await captureCandidate(near);
      }
    } catch (cause) {
      if (!valid()) return;
      resetHold();
      clearLive("Reconnecting face tracker");
      options.onTrackerState("recovering");
      if (++inferenceFailures >= 2 || (cause instanceof Error && cause.message.includes("timed out"))) {
        const recovered = await recoverTracker();
        if (!recovered && currentTracker.kind !== "worker" && valid()) {
          fail(cause);
        }
      }
    } finally {
      scanBusy = false;
      schedule();
    }
  }

  const watchdog = window.setInterval(() => {
    if (!valid() || document.visibilityState !== "visible" || scanBusy || candidateBusy || recovering) return;
    if (forceAnimationFrame && performance.now() - lastFreshFrameAt >= 2500) {
      fail(new Error("Camera stopped producing frames. Try again."));
      return;
    }
    if (forceAnimationFrame) return;
    if (performance.now() - lastCallbackAt < 2500) return;
    forceAnimationFrame = true;
    cancelFrame();
    resetHold();
    clearLive("Resuming camera");
    schedule();
  }, 750);

  options.signal.addEventListener("abort", () => {
    active = false;
    cancelFrame();
    clearInterval(watchdog);
  }, { once: true });

  schedule();
  return () => {
    active = false;
    cancelFrame();
    clearInterval(watchdog);
  };
}
