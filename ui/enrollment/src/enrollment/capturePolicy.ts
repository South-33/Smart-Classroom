import type { FaceGuidanceResult } from "../faceGuidance";
import { MIN_FACE_SHARPNESS } from "./sharpness";

export const STUDENT_CAPTURE_POSES = ["frontal", "vertical", "left_34", "right_34"] as const;
export type CapturePose = typeof STUDENT_CAPTURE_POSES[number];
export type NeutralPose = Pick<FaceGuidanceResult, "yaw" | "pitch" | "roll">;

const MAX_LIVE_HEAT = 0.48; // Yellow. Green is reserved for a completed capture.

export function faceFitsOval(
  face: FaceGuidanceResult,
  videoWidth: number, videoHeight: number,
  ovalWidth: number, ovalHeight: number,
): boolean {
  if (!videoWidth || !videoHeight || !ovalWidth || !ovalHeight || face.faceCount !== 1) return false;
  const videoAspect = videoWidth / videoHeight;
  const ovalAspect = ovalWidth / ovalHeight;
  const visibleWidth = Math.min(1, ovalAspect / videoAspect);
  const visibleHeight = Math.min(1, videoAspect / ovalAspect);
  const { minX, maxX, minY, maxY } = face.bounds;
  if (Math.abs((minX + maxX) / 2 - 0.5) > 0.23
      || Math.abs((minY + maxY) / 2 - 0.5) > 0.23) return false;
  const x = (Math.abs((minX + maxX) / 2 - 0.5) + (maxX - minX) / 2) * 2 / visibleWidth;
  const y = (Math.abs((minY + maxY) / 2 - 0.5) + (maxY - minY) / 2) * 2 / visibleHeight;
  return x <= 1.08 && y <= 1.08;
}

function exposureOk(face: FaceGuidanceResult): boolean {
  // Reject only severe clipping. The Jetson owns final biometric quality.
  return face.darkRatio <= 0.45 && face.brightRatio <= 0.30;
}

function trackingQualityOk(face: FaceGuidanceResult): boolean {
  return face.faceCount === 1
    && face.scale >= 0.23 && face.scale <= 0.68
    && face.centerOffset < 0.22
    && exposureOk(face);
}

export function captureQualityOk(face: FaceGuidanceResult): boolean {
  return trackingQualityOk(face) && face.blurScore >= MIN_FACE_SHARPNESS;
}

export function ovalQualityOk(face: FaceGuidanceResult, insideOval: boolean): boolean {
  return insideOval && trackingQualityOk(face);
}

export function framingHeat(face: FaceGuidanceResult, insideOval: boolean): number {
  if (face.faceCount !== 1) return 0;
  if (ovalQualityOk(face, insideOval)) return MAX_LIVE_HEAT;
  const distance = Math.min(1, face.scale / .23, .68 / Math.max(.01, face.scale));
  const center = Math.max(0, 1 - face.centerOffset / .35);
  const exposure = Math.max(0, 1 - Math.max(face.darkRatio / .45, face.brightRatio / .30));
  return Math.max(0, Math.min(MAX_LIVE_HEAT * .9, distance * center * exposure * MAX_LIVE_HEAT));
}

function relative(face: FaceGuidanceResult, neutral: NeutralPose) {
  return {
    yaw: face.yaw - neutral.yaw,
    pitch: face.pitch - neutral.pitch,
    roll: face.roll - neutral.roll,
  };
}

export function poseReady(
  face: FaceGuidanceResult,
  pose: CapturePose,
  insideOval = true,
  checkBlur = true,
  neutral?: NeutralPose,
): boolean {
  if (!insideOval || !(checkBlur ? captureQualityOk(face) : trackingQualityOk(face))) {
    return false;
  }
  if (Math.abs(face.roll) > 15) return false;
  if (pose === "frontal") return Math.abs(face.yaw) <= 10 && Math.abs(face.pitch) <= 14;
  if (!neutral) return false;
  const delta = relative(face, neutral);
  if (Math.abs(delta.roll) > 15) return false;
  if (pose === "vertical") {
    return Math.abs(delta.yaw) <= 14 && delta.pitch >= 12 && delta.pitch <= 28;
  }
  if (Math.abs(delta.pitch) > 14) return false;
  if (pose === "left_34") return delta.yaw >= -30 && delta.yaw <= -15;
  return delta.yaw >= 15 && delta.yaw <= 30;
}

export function poseHeat(
  face: FaceGuidanceResult,
  pose: CapturePose,
  framed: boolean,
  neutral?: NeutralPose,
): number {
  if (!framed) return 0;
  let yaw = face.yaw, pitch = face.pitch, roll = face.roll;
  if (pose !== "frontal") {
    if (!neutral) return 0;
    ({ yaw, pitch, roll } = relative(face, neutral));
  }
  const targetYaw = pose === "left_34" ? -22.5 : pose === "right_34" ? 22.5 : 0;
  const targetPitch = pose === "vertical" ? 22 : 0;
  const distance = Math.abs(yaw - targetYaw)
    + Math.abs(pitch - targetPitch) * (pose === "vertical" ? 1 : .5)
    + Math.abs(roll) * .3;
  return MAX_LIVE_HEAT * Math.max(0, 1 - distance / 24);
}
