import type { FaceGuidanceResult } from "../faceGuidance";
import { MIN_FACE_SHARPNESS } from "./sharpness";

const MAX_TRUSTED_SWEEP_STABILITY = 0.05;

// Neutral front plus modest but distinct left/right/up views. The browser
// selects one validated JPEG for each pose.
// Neutral frontal frame is acquired automatically while the user fits the oval.
// The visible three dots represent up, left and right.
export const STUDENT_CAPTURE_POSES = ["frontal", "vertical", "left_34", "right_34"] as const;
export type CapturePose = typeof STUDENT_CAPTURE_POSES[number];
export type NeutralPose = Pick<FaceGuidanceResult, "yaw" | "pitch">;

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
  // Image quality and the steady capture window have separate checks. The
  // Jetson independently verifies pose when browser stability is untrusted.
  return face.faceCount === 1
    && face.scale >= 0.23 && face.scale <= 0.68
    && face.centerOffset < 0.22
    && face.brightnessMean >= 65 && face.brightnessMean <= 215
    && face.brightnessStd >= 18 && face.blurScore >= MIN_FACE_SHARPNESS;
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

export function framingHeat(face: FaceGuidanceResult, insideOval: boolean): number {
  if (face.faceCount !== 1) return 0;
  if (ovalQualityOk(face, insideOval)) return .8;
  const distance = Math.min(1, face.scale / .23, .68 / Math.max(.01, face.scale));
  const center = Math.max(0, 1 - face.centerOffset / .35);
  const light = Math.min(1, face.brightnessMean / 65, 215 / Math.max(1, face.brightnessMean), face.brightnessStd / 18);
  return Math.max(0, Math.min(.7, distance * center * light * (insideOval ? 1 : .7)));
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

/** Guard against blur caused by a fast turn, even on a well-lit camera. */
export function headSpeedDegreesPerSecond(
  previous: NeutralPose | null,
  face: NeutralPose,
  elapsedMs: number,
): number {
  if (!previous || elapsedMs <= 0) return Infinity;
  return Math.max(Math.abs(face.yaw - previous.yaw), Math.abs(face.pitch - previous.pitch)) * 1000 / elapsedMs;
}

export const MAX_CAPTURE_HEAD_SPEED = 18;

export function captureMotionSteady(headSpeed: number, movement: number, elapsedMs: number): boolean {
  return Number.isFinite(headSpeed) && headSpeed <= MAX_CAPTURE_HEAD_SPEED
    && elapsedMs > 0 && Number.isFinite(movement) && movement * 1000 / elapsedMs <= .08;
}

export function poseReady(
  face: FaceGuidanceResult, pose: CapturePose,
  insideOval = true, checkBlur = true, neutral?: NeutralPose,
): boolean {
  if (!insideOval || !(checkBlur ? captureQualityOk(face) : trackingQualityOk(face))
      || Math.abs(face.roll) > 12) return false;
  if (pose === "vertical") {
    return Math.abs(face.yaw) <= 13 && face.pitch >= 19 && face.pitch <= 30
      && (!neutral || face.pitch - neutral.pitch >= 18);
  }
  if (Math.abs(face.pitch) > 13) return false;
  if (pose === "frontal") return Math.abs(face.yaw) <= 9;
  if (pose === "left_34") {
    return face.yaw >= -29 && face.yaw <= -18
      && (!neutral || neutral.yaw - face.yaw >= 18);
  }
  return face.yaw >= 18 && face.yaw <= 29
    && (!neutral || face.yaw - neutral.yaw >= 18);
}
