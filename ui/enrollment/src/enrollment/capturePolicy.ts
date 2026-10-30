import type { FaceGuidanceResult } from "../faceGuidance";

const MAX_TRUSTED_SWEEP_STABILITY = 0.05;

// New student enrollment requires gentle turns, not deep side profiles or
// vertical head movement. The browser auto-selects the best frame per pose.
// Neutral frontal frame is acquired automatically while the user fits the oval.
// The visible three dots represent up, left and right.
export const STUDENT_CAPTURE_POSES = ["frontal", "vertical", "left_34", "right_34"] as const;
export type CapturePose = typeof STUDENT_CAPTURE_POSES[number];

export function faceFitsOval(
  face: FaceGuidanceResult,
  videoWidth: number, videoHeight: number,
  ovalWidth: number, ovalHeight: number,
): boolean {
  if (!videoWidth || !videoHeight || !ovalWidth || !ovalHeight || face.faceCount !== 1) return false;
  // CSS object-fit:cover crops the camera's long axis inside the oval.
  const videoAspect = videoWidth / videoHeight;
  const ovalAspect = ovalWidth / ovalHeight;
  const visibleWidth = Math.min(1, ovalAspect / videoAspect);
  const visibleHeight = Math.min(1, videoAspect / ovalAspect);
  const { minX, maxX, minY, maxY } = face.bounds;
  if (Math.abs((minX + maxX) / 2 - 0.5) > 0.23
      || Math.abs((minY + maxY) / 2 - 0.5) > 0.23) return false;
  const x = (Math.abs((minX + maxX) / 2 - 0.5) + (maxX - minX) / 2) * 2 / visibleWidth;
  const y = (Math.abs((minY + maxY) / 2 - 0.5) + (maxY - minY) / 2) * 2 / visibleHeight;
  // A rectangular face bounding box is not an ellipse: requiring its corner
  // inside the oval rejected real, well-framed faces. Compare cardinal extents
  // with a small tolerance. Light/blur and center/scale gates still apply.
  return x <= 1.08 && y <= 1.08;
}

export function isSweepFrameStable(stability: number): boolean {
  return Number.isFinite(stability) && stability <= MAX_TRUSTED_SWEEP_STABILITY;
}

export function captureQualityOk(face: FaceGuidanceResult): boolean {
  // Movement alone is not a failed capture: check the *actual* image sharpness.
  // The Jetson independently verifies pose when browser stability is high.
  return face.faceCount === 1
    && face.scale >= 0.23 && face.scale <= 0.68
    && face.centerOffset < 0.22
    && face.brightnessMean >= 65 && face.brightnessMean <= 215
    && face.brightnessStd >= 18 && face.blurScore >= 55;
}

function trackingQualityOk(face: FaceGuidanceResult): boolean {
  return face.faceCount === 1
    && face.scale >= 0.23 && face.scale <= 0.68
    && face.centerOffset < 0.22
    && face.brightnessMean >= 65 && face.brightnessMean <= 215
    && face.brightnessStd >= 18;
}

export function ovalQualityOk(face: FaceGuidanceResult, insideOval: boolean): boolean {
  // Color shows whether the user is framed, not whether a specific pose was
  // captured. Head movement is allowed; sharpness and size still matter.
  return insideOval && trackingQualityOk(face);
}

function poseDistance(yaw: number, pitch: number, roll: number, pose: CapturePose): number {
  const target = pose === "left_34" ? -22 : pose === "right_34" ? 22 : 0;
  const targetPitch = pose === "vertical" ? 21 : 0;
  return Math.abs(yaw - target) + Math.abs(pitch - targetPitch) * (pose === "vertical" ? 1 : 0.5) + Math.abs(roll) * 0.4;
}

// Uncaptured points may approach yellow/green, but only a validated JPEG
// receives the fully green .locked state. Poor framing leaves them red.
export function poseHeat(face: FaceGuidanceResult, pose: CapturePose, framed: boolean): number {
  return framed ? Math.min(0.8, Math.max(0, 1 - poseDistance(face.yaw, face.pitch, face.roll, pose) / 24)) : 0;
}

export function poseReady(face: FaceGuidanceResult, pose: CapturePose, insideOval = true, checkBlur = true): boolean {
  if (!insideOval || !trackingQualityOk(face) || (checkBlur && face.blurScore < 55) || Math.abs(face.roll) > 12) return false;
  if (pose === "vertical") return Math.abs(face.yaw) <= 16 && face.pitch >= 16 && face.pitch <= 28;
  if (Math.abs(face.pitch) > 16) return false;
  if (pose === "frontal") return Math.abs(face.yaw) <= 12;
  if (pose === "left_34") return face.yaw >= -30 && face.yaw <= -14;
  return face.yaw >= 14 && face.yaw <= 30;
}

export function captureFeedback(face: FaceGuidanceResult, pose: CapturePose, insideOval = true): { heat: number; hint: string } {
  if (face.faceCount !== 1) return { heat: 0, hint: face.faceCount > 1 ? "One face only" : "Place your face in the oval" };
  if (face.scale < 0.23) return { heat: 0.12, hint: "Move a little closer" };
  if (face.scale > 0.68) return { heat: 0.12, hint: "Move a little farther away" };
  if (!insideOval) return { heat: 0.15, hint: "Fit your face in the oval" };
  if (face.centerOffset >= 0.22) return { heat: 0.2, hint: "Center your face" };
  if (face.brightnessMean < 65 || face.brightnessStd < 18) return { heat: 0.18, hint: "Find more light" };
  if (face.brightnessMean > 215) return { heat: 0.18, hint: "Avoid bright glare" };
  const heat = Math.max(0, 1 - poseDistance(face.yaw, face.pitch, face.roll, pose) / 24);
  if (face.blurScore < 55) return { heat: Math.min(heat, 0.5), hint: "Move more slowly" };
  const hint = pose === "vertical" ? "Lift your chin a little" : pose === "frontal" ? "Look straight ahead"
    : pose === "left_34" ? "Turn gently left" : "Turn gently right";
  return { heat, hint };
}
