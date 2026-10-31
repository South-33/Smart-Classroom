import type { FaceGuidanceResult } from "../faceGuidance";
export const STUDENT_CAPTURE_POSES = ["frontal", "vertical", "left_34", "right_34"] as const;
export type CapturePose = typeof STUDENT_CAPTURE_POSES[number];
export type NeutralPose = Pick<FaceGuidanceResult, "yaw" | "pitch" | "roll">;

const SIDE_MIN = 20;
const SIDE_MAX = 30;
const VERTICAL_MIN = 20;
const VERTICAL_MAX = 30;
const MIN_FACE_LUMA = 55;
const MAX_FACE_LUMA = 200;
const MAX_DARK_RATIO = .30;
const MAX_BRIGHT_RATIO = .20;
const MAX_ANGLE_SPEED = 100;
const MAX_ROLL_SPEED = 60;
const MAX_POSITION_SPEED = .35;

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

export function lightingIssue(face: FaceGuidanceResult): "dark" | "bright" | null {
  if (face.meanLuma < MIN_FACE_LUMA || face.darkRatio > MAX_DARK_RATIO) return "dark";
  if (face.meanLuma > MAX_FACE_LUMA || face.brightRatio > MAX_BRIGHT_RATIO) return "bright";
  return null;
}

export function motionReady(current: FaceGuidanceResult, previous: FaceGuidanceResult, dtMs: number): boolean {
  if (current.faceCount !== 1 || previous.faceCount !== 1 || dtMs <= 0) return false;
  const seconds = dtMs / 1000;
  const cx = (current.bounds.minX + current.bounds.maxX) / 2;
  const cy = (current.bounds.minY + current.bounds.maxY) / 2;
  const px = (previous.bounds.minX + previous.bounds.maxX) / 2;
  const py = (previous.bounds.minY + previous.bounds.maxY) / 2;
  return Math.abs(current.yaw - previous.yaw) / seconds <= MAX_ANGLE_SPEED
    && Math.abs(current.pitch - previous.pitch) / seconds <= MAX_ANGLE_SPEED
    && Math.abs(current.roll - previous.roll) / seconds <= MAX_ROLL_SPEED
    && Math.hypot(cx - px, cy - py) / seconds <= MAX_POSITION_SPEED
    && Math.abs(current.scale - previous.scale) / seconds <= MAX_POSITION_SPEED;
}

export function frameReady(face: FaceGuidanceResult, insideOval: boolean): boolean {
  if (!insideOval) return false;
  return face.faceCount === 1
    && face.scale >= 0.23 && face.scale <= 0.68
    && face.centerOffset < 0.22
    && lightingIssue(face) === null;
}

export function framingHeat(face: FaceGuidanceResult, insideOval: boolean): number {
  if (face.faceCount !== 1) return 0;
  if (frameReady(face, insideOval)) return MAX_LIVE_HEAT;
  const distance = Math.min(1, face.scale / .23, .68 / Math.max(.01, face.scale));
  const center = Math.max(0, 1 - face.centerOffset / .35);
  const exposure = lightingIssue(face) === null ? 1 : 0;
  return Math.max(0, Math.min(MAX_LIVE_HEAT * .9, distance * center * exposure * MAX_LIVE_HEAT));
}

function relative(face: FaceGuidanceResult, neutral: NeutralPose) {
  return {
    yaw: face.yaw - neutral.yaw,
    pitch: face.pitch - neutral.pitch,
    roll: face.roll - neutral.roll,
  };
}

export function poseMatches(
  face: FaceGuidanceResult,
  pose: CapturePose,
  neutral?: NeutralPose,
): boolean {
  if (Math.abs(face.roll) > 15) return false;
  if (pose === "frontal") return Math.abs(face.yaw) <= 10 && Math.abs(face.pitch) <= 14;
  if (!neutral) return false;
  const delta = relative(face, neutral);
  if (Math.abs(delta.roll) > 15) return false;
  if (pose === "vertical") {
    return Math.abs(delta.yaw) <= 14 && delta.pitch >= VERTICAL_MIN && delta.pitch <= VERTICAL_MAX;
  }
  if (Math.abs(delta.pitch) > 14) return false;
  if (pose === "left_34") return delta.yaw >= -SIDE_MAX && delta.yaw <= -SIDE_MIN;
  return delta.yaw >= SIDE_MIN && delta.yaw <= SIDE_MAX;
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
  const targetYaw = pose === "left_34" ? -25 : pose === "right_34" ? 25 : 0;
  const targetPitch = pose === "vertical" ? 25 : 0;
  const distance = Math.abs(yaw - targetYaw)
    + Math.abs(pitch - targetPitch) * (pose === "vertical" ? 1 : .5)
    + Math.abs(roll) * .3;
  return MAX_LIVE_HEAT * Math.max(0, 1 - distance / 24);
}
