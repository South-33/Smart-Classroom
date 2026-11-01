import type { FaceGuidanceResult } from "../faceGuidance";
export const STUDENT_CAPTURE_POSES = ["frontal", "vertical", "left_34", "right_34"] as const;
export type CapturePose = typeof STUDENT_CAPTURE_POSES[number];
export type NeutralPose = Pick<FaceGuidanceResult, "yaw" | "pitch" | "roll">;
export type PoseDirection = "approach" | "target" | "overshoot";

const SIDE_MIN = 20;
const SIDE_MAX = 30;
const VERTICAL_MIN = 20;
const VERTICAL_MAX = 30;

const MAX_LIVE_HEAT = 0.48; // Yellow. Green is reserved for a completed capture.
const POSE_HEAT_FALLOFF_DEG = 20;
const CROSS_AXIS_COMFORT_DEG = 8;
const CROSS_AXIS_FALLOFF_DEG = 12;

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

export function geometryReady(face: FaceGuidanceResult, insideOval: boolean): boolean {
  if (!insideOval) return false;
  return face.faceCount === 1
    && face.scale >= 0.23 && face.scale <= 0.68
    && face.centerOffset < 0.22;
}

export function framingHeat(face: FaceGuidanceResult, insideOval: boolean): number {
  if (face.faceCount !== 1) return 0;
  if (geometryReady(face, insideOval)) return MAX_LIVE_HEAT;
  const distance = Math.min(1, face.scale / .23, .68 / Math.max(.01, face.scale));
  const center = Math.max(0, 1 - face.centerOffset / .35);
  return Math.max(0, Math.min(MAX_LIVE_HEAT * .9, distance * center * MAX_LIVE_HEAT));
}

function bandProgress(value: number, min: number, max: number, falloff: number): number {
  if (value >= min && value <= max) return 1;
  const distance = value < min ? min - value : value - max;
  return Math.max(0, 1 - distance / falloff);
}

function crossAxisProgress(value: number): number {
  return bandProgress(value, -CROSS_AXIS_COMFORT_DEG, CROSS_AXIS_COMFORT_DEG, CROSS_AXIS_FALLOFF_DEG);
}

export function poseMatches(
  face: FaceGuidanceResult,
  pose: CapturePose,
  neutral?: NeutralPose,
): boolean {
  if (Math.abs(face.roll) > 15) return false;
  if (pose === "frontal") return Math.abs(face.yaw) <= 10 && Math.abs(face.pitch) <= 14;
  if (!neutral) return false;
  const yaw = face.yaw - neutral.yaw;
  const pitch = face.pitch - neutral.pitch;
  const roll = face.roll - neutral.roll;
  if (Math.abs(roll) > 15) return false;
  if (pose === "vertical") {
    return Math.abs(yaw) <= 14 && pitch >= VERTICAL_MIN && pitch <= VERTICAL_MAX;
  }
  if (Math.abs(pitch) > 14) return false;
  if (pose === "left_34") return yaw >= -SIDE_MAX && yaw <= -SIDE_MIN;
  return yaw >= SIDE_MIN && yaw <= SIDE_MAX;
}

export function poseDirection(
  face: FaceGuidanceResult,
  pose: CapturePose,
  neutral?: NeutralPose,
): PoseDirection {
  if (pose === "frontal" || !neutral) return "target";
  const yaw = face.yaw - neutral.yaw;
  const pitch = face.pitch - neutral.pitch;
  if (pose === "vertical") {
    if (pitch < VERTICAL_MIN) return "approach";
    if (pitch > VERTICAL_MAX) return "overshoot";
    return "target";
  }
  if (pose === "left_34") {
    if (yaw > -SIDE_MIN) return "approach";
    if (yaw < -SIDE_MAX) return "overshoot";
    return "target";
  }
  if (yaw < SIDE_MIN) return "approach";
  if (yaw > SIDE_MAX) return "overshoot";
  return "target";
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
    yaw -= neutral.yaw;
    pitch -= neutral.pitch;
    roll -= neutral.roll;
  }
  let primary = 0;
  let cross = 1;
  if (pose === "left_34") {
    primary = bandProgress(yaw, -SIDE_MAX, -SIDE_MIN, POSE_HEAT_FALLOFF_DEG);
    cross = Math.min(crossAxisProgress(pitch), crossAxisProgress(roll));
  } else if (pose === "right_34") {
    primary = bandProgress(yaw, SIDE_MIN, SIDE_MAX, POSE_HEAT_FALLOFF_DEG);
    cross = Math.min(crossAxisProgress(pitch), crossAxisProgress(roll));
  } else if (pose === "vertical") {
    primary = bandProgress(pitch, VERTICAL_MIN, VERTICAL_MAX, POSE_HEAT_FALLOFF_DEG);
    cross = Math.min(crossAxisProgress(yaw), crossAxisProgress(roll));
  } else {
    primary = Math.min(
      bandProgress(yaw, -10, 10, POSE_HEAT_FALLOFF_DEG),
      bandProgress(pitch, -14, 14, POSE_HEAT_FALLOFF_DEG),
    );
  }
  // The target angle owns most of the signal. Cross-axis noise only trims the
  // heat once it leaves a generous dead zone, so a steady head does not flicker.
  return MAX_LIVE_HEAT * primary * (.6 + .4 * cross);
}
