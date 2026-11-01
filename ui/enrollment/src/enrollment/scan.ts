import type { FaceTracker } from "../faceTracker";
import type { FaceGuidanceResult } from "../faceGuidance";
import {
  faceFitsOval,
  geometryReady,
  framingHeat,
  movingFast,
  poseDirection,
  poseHeat,
  poseMatches,
  STUDENT_CAPTURE_POSES,
  type CapturePose,
  type NeutralPose,
} from "./capturePolicy";
import { faceQuality, MIN_FACE_FOCUS, qualityIssue, requiredFaceFocus } from "./quality";

const MAX_SOURCE_SIDE = 1280;
const TRACKING_SIDE = 720;

type ScanUpdate = {
  prompt: string;
  ovalHeat: number;
  heat: Partial<Record<CapturePose, number>>;
};

type AcceptedCapture = {
  pose: CapturePose;
  photo: HTMLCanvasElement;
  processing: HTMLCanvasElement;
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
  initialFrontalFocus?: number | null;
  onUpdate: (update: ScanUpdate) => void;
  onCapture: (capture: AcceptedCapture, captured: CapturePose[]) => void;
  onComplete: () => void;
  onError: (cause: unknown) => void;
  onDiagnostics?: (value: Record<string, unknown>, label: string) => void;
};

function canvas(width: number, height: number, max = Infinity) {
  const scale = Math.min(1, max / Math.max(width, height));
  const out = document.createElement("canvas");
  out.width = Math.max(1, Math.round(width * scale));
  out.height = Math.max(1, Math.round(height * scale));
  return out;
}

function size(width: number, height: number, max: number) {
  const scale = Math.min(1, max / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

function draw(dst: HTMLCanvasElement, src: CanvasImageSource) {
  dst.getContext("2d", { alpha: false })!.drawImage(src, 0, 0, dst.width, dst.height);
}

function promptFor(face: FaceGuidanceResult, fits: boolean, next: CapturePose, neutral?: NeutralPose) {
  if (face.faceCount > 1) return "Keep only one face in frame";
  if (face.faceCount !== 1) return "Fit your face in the oval";
  if (face.scale < .23) return "Move closer";
  if (face.scale > .68) return "Move farther away";
  if (!fits || face.centerOffset >= .22) return "Center your face in the oval";
  if (Math.abs(face.roll) > 15) return "Keep your head upright";
  if (next === "frontal") return "Look straight ahead";
  if (neutral) {
    const relativeYaw = face.yaw - neutral.yaw;
    const relativePitch = face.pitch - neutral.pitch;
    if (next === "vertical" && Math.abs(relativeYaw) > 14) return "Face forward";
    if (next !== "vertical" && Math.abs(relativePitch) > 14) return "Keep your chin level";
  }
  const direction = poseDirection(face, next, neutral);
  if (direction === "overshoot") return next === "vertical" ? "Lower your chin slightly" : "Turn slightly back";
  if (next === "vertical") return "Lift your chin";
  return next === "left_34" ? "Turn left" : "Turn right";
}

export function startScan(options: ScanOptions): () => void {
  let active = true;
  let cancelScheduledFrame = () => {};
  let lastMediaTime = -1;
  let source = canvas(options.video.videoWidth || 640, options.video.videoHeight || 480, MAX_SOURCE_SIDE);
  let tracking = canvas(options.video.videoWidth || 640, options.video.videoHeight || 480, TRACKING_SIDE);
  let neutral = options.initialNeutral ?? null;
  let frontalFocus = options.initialFrontalFocus ?? null;
  let previousFace: FaceGuidanceResult | null = null;
  let previousAt = 0;
  const captured = new Set<CapturePose>(options.initialCaptured ?? []);
  let reportAt = performance.now();
  let samples = 0;
  let taskMs = 0;

  const valid = () => active && !options.signal.aborted;

  function pending() {
    return captured.has("frontal")
      ? (["vertical", "left_34", "right_34"] as CapturePose[]).filter((pose) => !captured.has(pose))
      : (["frontal"] as CapturePose[]);
  }

  function schedule() {
    if (!valid()) return;
    const video = options.video;
    if (typeof video.requestVideoFrameCallback === "function") {
      const id = video.requestVideoFrameCallback((now) => run(now));
      cancelScheduledFrame = () => video.cancelVideoFrameCallback(id);
      return;
    }
    const id = requestAnimationFrame((now) => {
      if (!valid()) return;
      if (video.currentTime === lastMediaTime) {
        schedule();
        return;
      }
      lastMediaTime = video.currentTime;
      run(now);
    });
    cancelScheduledFrame = () => cancelAnimationFrame(id);
  }

  function run(now: number) {
    if (!valid()) return;
    const video = options.video;
    if (!video.videoWidth || !video.videoHeight) {
      schedule();
      return;
    }

    const expected = size(video.videoWidth, video.videoHeight, MAX_SOURCE_SIDE);
    if (source.width !== expected.width || source.height !== expected.height) {
      source = canvas(video.videoWidth, video.videoHeight, MAX_SOURCE_SIDE);
    }
    draw(source, video);
    const trackingSize = size(source.width, source.height, TRACKING_SIDE);
    if (tracking.width !== trackingSize.width || tracking.height !== trackingSize.height) {
      tracking = canvas(source.width, source.height, TRACKING_SIDE);
    }
    draw(tracking, source);

    try {
      const analysis = options.tracker.analyze(tracking, now);
      const face = analysis.result;
      const fits = faceFitsOval(face, video.videoWidth, video.videoHeight,
        options.oval.clientWidth, options.oval.clientHeight);
      const poses = pending();
      const framed = geometryReady(face, fits);
      const targetPose = framed
        ? poses.find((pose) => poseMatches(face, pose, neutral ?? undefined))
        : undefined;
      const heat: Partial<Record<CapturePose, number>> = {
        vertical: poseHeat(face, "vertical", framed, neutral ?? undefined),
        left_34: poseHeat(face, "left_34", framed, neutral ?? undefined),
        right_34: poseHeat(face, "right_34", framed, neutral ?? undefined),
      };
      const guidancePose = targetPose ?? poses.reduce((best, pose) =>
        (heat[pose] ?? 0) > (heat[best] ?? 0) ? pose : best, poses[0] ?? "frontal");
      let lightIssue: "dark" | "bright" | null = null;
      if (targetPose && analysis.landmarks) {
        const quality = faceQuality(source, analysis.landmarks);
        lightIssue = qualityIssue(quality);
        face.blurScore = quality?.focus ?? 0;
      }
      const focusFloor = targetPose === "frontal" ? MIN_FACE_FOCUS : requiredFaceFocus(frontalFocus);
      const focused = !lightIssue && face.blurScore >= focusFloor;
      const moving = Boolean(targetPose && !lightIssue && !focused && previousFace && previousFace.faceCount === 1
        && movingFast(face, previousFace, now - previousAt));

      const qualityPrompt = targetPose && lightIssue === "bright" ? "Less glare"
        : targetPose && lightIssue === "dark" ? "More light"
        : targetPose && !focused ? (moving ? "Move slower" : "Wait for focus")
        : null;

      options.onUpdate({
        prompt: qualityPrompt ?? (targetPose && focused ? "Good" : promptFor(face, fits, guidancePose, neutral ?? undefined)),
        ovalHeat: framingHeat(face, fits),
        heat,
      });

      if (targetPose && focused) {
        const photo = source;
        const processing = tracking;
        captured.add(targetPose);
        if (targetPose === "frontal") {
          neutral = { yaw: face.yaw, pitch: face.pitch, roll: face.roll };
          frontalFocus = face.blurScore;
        }
        if (!neutral) throw new Error("Missing neutral pose");
        options.onCapture({ pose: targetPose, photo, processing, face, capturedAt: Date.now(), neutral }, [...captured]);
        if (captured.size === STUDENT_CAPTURE_POSES.length) {
          active = false;
          options.onComplete();
          return;
        }
        source = canvas(video.videoWidth, video.videoHeight, MAX_SOURCE_SIDE);
        tracking = canvas(source.width, source.height, TRACKING_SIDE);
      }

      previousFace = face;
      previousAt = now;

      if (options.onDiagnostics) {
        samples++;
        taskMs += analysis.taskMs;
        const elapsed = performance.now() - reportAt;
        if (elapsed >= 1000) {
          const fps = Math.round(samples * 1000 / elapsed);
          const meanTaskMs = Math.round(taskMs / samples);
          options.onDiagnostics({
            tracker: { delegate: options.tracker.delegate },
            trackedFps: fps,
            meanTaskMs,
            face: { yaw: face.yaw, pitch: face.pitch, roll: face.roll, count: face.faceCount },
          }, `${options.tracker.delegate} ${fps}fps tracked, ${meanTaskMs}ms task | ${captured.size}/${STUDENT_CAPTURE_POSES.length}`);
          reportAt = performance.now();
          samples = 0;
          taskMs = 0;
        }
      }
    } catch (cause) {
      active = false;
      options.onError(cause);
      return;
    }
    schedule();
  }

  options.signal.addEventListener("abort", () => {
    active = false;
    cancelScheduledFrame();
  }, { once: true });
  schedule();
  return () => {
    active = false;
    cancelScheduledFrame();
  };
}
