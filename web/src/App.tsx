import { useCallback, useEffect, useRef, useState, type CSSProperties, type Dispatch, type FormEvent, type SetStateAction } from "react";
import { ConvexProvider, ConvexReactClient, useAction, useMutation, useQuery } from "convex/react";
import { api } from "../convex/_generated/api";
import type { Id } from "../convex/_generated/dataModel";
import {
  analyzeFaceFrame,
  scaleRangeForPose,
  getPoseTargets,
  loadFaceLandmarker,
  getFaceTessellation,
  type FaceGuidanceResult,
  type PoseBucket,
  type PoseTarget,
  type GuidePath,
} from "./faceGuidance";
import {
  isCapabilityUsable,
  isEnrollmentTerminal,
  isEnrollmentWaitingForWorker,
  userFacingEnrollmentError,
} from "./enrollment/domain";

type CoverageBucket = {
  bucket: string;
  accepted: number;
  target: number;
  completed: boolean;
};

type StudentEnrollmentSession = {
  session_id: string;
  label: string;
  status: string;
  created_at: string;
  updated_at: string;
  source_name: string | null;
  device_label: string | null;
  video_bytes: number;
  frame_count: number;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  error: string | null;
  coverage: CoverageBucket[];
  result?: EnrollmentResult | null;
};

type HostedSessionStatus = {
  status: "created" | "uploading" | "uploaded" | "processing" | "completed" | "failed" | "canceled";
  frameCount: number;
  acceptedCount: number;
  targetCount: number;
  savedEmbeddingCount: number;
  templateEmbeddingCount: number;
  qualityScore?: number;
  latestRejectionReason?: string;
  error?: string;
  updatedAt: number;
};

type SessionStateSetter = Dispatch<SetStateAction<StudentEnrollmentSession | null>>;

type EnrollmentResult = {
  ok: boolean;
  status: string;
  registered_label: string;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  coverage: CoverageBucket[];
};

type CapturedFrame = {
  blob: Blob;
  processingBlob: Blob;
  step: string;
  timestampMs: number;
  guidance?: FaceGuidanceResult;
};
type FrameGuidanceMetadata = {
  poseBucket?: string;
  yaw?: number;
  pitch?: number;
  roll?: number;
  centerOffset?: number;
  scale?: number;
  brightnessMean?: number;
  brightnessStd?: number;
  blurScore?: number;
  stability?: number;
  faceCount?: number;
  guideOk?: boolean;
  holdProgress?: number;
  captureEligible?: boolean;
  poseTrusted?: boolean;
};
type CaptureStep = PoseTarget & {
  id: string;
  uploadBucket: "frontal" | "left_34" | "right_34" | "left" | "right" | "vertical" | "down";
};
type UploadProgress = {
  phase: "idle" | "creating" | "preparing" | "uploading" | "marking" | "uploaded" | "processing" | "completed" | "failed";
  message: string;
  current: number;
  total: number;
  detail?: string;
};
type EnrollmentUploadPlan = {
  uploads: Array<{
    objectKey: string;
    url: string;
    contentType: string;
    expiresIn: number;
    processing?: {
      objectKey: string;
      url: string;
      contentType: string;
      expiresIn: number;
      variant: string;
    };
  }>;
};
type CaptureUx = "standard" | "nose-match" | "sweep";
type PilotAccess = {
  token: string;
  expiresAt: number;
  noticeVersion: string;
  noticeAcknowledgedAt: number;
};

const PILOT_NOTICE_VERSION = "school-pilot-v1";
const PILOT_ACCESS_STORAGE_KEY = "smartcampus.pilot-access.v1";
const PILOT_ACCESS_MIN_LIFETIME_MS = 60_000;
const PILOT_NOTICE_MAX_AGE_MS = 15 * 60_000;

function browserCapability(): string {
  return `${crypto.randomUUID()}${crypto.randomUUID()}`;
}

function readPilotAccess(): PilotAccess | null {
  try {
    const raw = window.sessionStorage.getItem(PILOT_ACCESS_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<PilotAccess>;
    const now = Date.now();
    if (
      typeof parsed.token !== "string"
      || parsed.token.length < 32
      || typeof parsed.expiresAt !== "number"
      || !isCapabilityUsable(parsed.expiresAt, now, PILOT_ACCESS_MIN_LIFETIME_MS)
      || parsed.noticeVersion !== PILOT_NOTICE_VERSION
      || typeof parsed.noticeAcknowledgedAt !== "number"
      || !Number.isFinite(parsed.noticeAcknowledgedAt)
      || parsed.noticeAcknowledgedAt > now + 60_000
      || parsed.noticeAcknowledgedAt < now - PILOT_NOTICE_MAX_AGE_MS
    ) {
      window.sessionStorage.removeItem(PILOT_ACCESS_STORAGE_KEY);
      return null;
    }
    return parsed as PilotAccess;
  } catch {
    return null;
  }
}

function writePilotAccess(access: PilotAccess | null): void {
  try {
    if (access) window.sessionStorage.setItem(PILOT_ACCESS_STORAGE_KEY, JSON.stringify(access));
    else window.sessionStorage.removeItem(PILOT_ACCESS_STORAGE_KEY);
  } catch {
    // Session storage can be unavailable in privacy-restricted browsers; the
    // in-memory gate still protects the current page session.
  }
}

function inferApiBase(): string {
  const configured = import.meta.env.VITE_API_BASE as string | undefined;
  if (configured) return configured.replace(/\/$/, "");
  const queryBase = new URLSearchParams(window.location.search).get("apiBase");
  if (queryBase) {
    window.localStorage.setItem("smartcampus.apiBase", queryBase);
    return queryBase.replace(/\/$/, "");
  }
  const savedBase = window.localStorage.getItem("smartcampus.apiBase");
  if (savedBase) return savedBase.replace(/\/$/, "");
  const host = window.location.hostname;
  if (host && host !== "localhost" && host !== "127.0.0.1") {
    return `${window.location.protocol}//${host}:8000`;
  }
  return "http://127.0.0.1:8000";
}

function isHostedEnrollmentPage(): boolean {
  const host = window.location.hostname;
  return host.endsWith(".vercel.app") || (window.location.protocol === "https:" && host !== "localhost" && host !== "127.0.0.1");
}

function cleanEnvValue(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.trim().replace(/^['"]|['"]$/g, "").trim();
}

const API_BASE = inferApiBase();
const CONVEX_URL = cleanEnvValue(import.meta.env.VITE_CONVEX_URL);
const ENROLLMENT_STORAGE = cleanEnvValue(import.meta.env.VITE_ENROLLMENT_STORAGE);
const convexClient = CONVEX_URL ? new ConvexReactClient(CONVEX_URL) : null;
const ENROLLMENT_CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  video: {
    facingMode: "user",
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 30, max: 30 },
    resizeMode: "none",
  } as MediaTrackConstraints & { resizeMode?: "none" },
  audio: false,
};
const ENROLLMENT_JPEG_QUALITY = 0.96;
const ENROLLMENT_PROCESSING_MAX_SIDE = 720;
const ENROLLMENT_PROCESSING_JPEG_QUALITY = 0.96;
const ENROLLMENT_PROCESSING_VARIANT = "jpeg-max720-v1";
const NOSE_TIP_LANDMARK_INDEX = 1;
const BASE_POSE_TARGETS = getPoseTargets();
const POSE_TARGET_BY_BUCKET = Object.fromEntries(BASE_POSE_TARGETS.map((target) => [target.bucket, target])) as Record<string, PoseTarget>;
const CAPTURE_STEPS: CaptureStep[] = [
  { ...POSE_TARGET_BY_BUCKET.frontal, id: "frontal-1", uploadBucket: "frontal", title: "Look straight", instruction: "Face the guide and hold still" },
  { ...POSE_TARGET_BY_BUCKET.left_34, id: "left-34-1", uploadBucket: "left_34", title: "Turn partly left", instruction: "Match a three-quarter left turn" },
  { ...POSE_TARGET_BY_BUCKET.left, id: "left-1", uploadBucket: "left", title: "Turn left", instruction: "Use a deeper left turn" },
  { ...POSE_TARGET_BY_BUCKET.right_34, id: "right-34-1", uploadBucket: "right_34", title: "Turn partly right", instruction: "Match a three-quarter right turn" },
  { ...POSE_TARGET_BY_BUCKET.right, id: "right-1", uploadBucket: "right", title: "Turn right", instruction: "Use a deeper right turn" },
  { ...POSE_TARGET_BY_BUCKET.up, id: "vertical-1", uploadBucket: "vertical", title: "Lift chin", instruction: "Keep eyes visible while lifting slightly" },
  { ...POSE_TARGET_BY_BUCKET.down, id: "down-1", uploadBucket: "down", title: "Lower chin", instruction: "Keep eyes visible while lowering slightly" },
];
const TARGET_FRAME_COUNT = CAPTURE_STEPS.length;
const SWEEP_BUCKET_ORDER: PoseBucket[] = ["left", "left_34", "frontal", "right_34", "right", "up", "down"];
const SWEEP_MIN_BLUR_SCORE = 55;
const SWEEP_FINAL_SELECTION_GRACE_MS = 500;
type SweepPoseMatch = { bucket: PoseBucket; poseScore: number };
type VideoFrameMetadataLike = { mediaTime?: number };
type VideoFrameElement = HTMLVideoElement & {
  requestVideoFrameCallback?: (callback: (now: number, metadata: VideoFrameMetadataLike) => void) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

function uploadPoseBucket(bucket: PoseBucket): string {
  return bucket === "up" ? "vertical" : bucket;
}

function formatBucket(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left_34") return "34 Left";
  if (bucket === "right_34") return "34 Right";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Up";
  if (bucket === "down") return "Down";
  return bucket;
}

function formatCameraMode(settings: MediaTrackSettings, video: HTMLVideoElement | null): string {
  const width = Math.round(Number(settings.width || video?.videoWidth || 0));
  const height = Math.round(Number(settings.height || video?.videoHeight || 0));
  const fps = Number(settings.frameRate || 0);
  const resolution = width > 0 && height > 0 ? `${width}x${height}` : "camera";
  return fps > 0 ? `${resolution} @ ${fps.toFixed(fps % 1 === 0 ? 0 : 1)} fps` : resolution;
}

function statusLabel(status: string): string {
  return status.replaceAll("_", " ");
}

async function fetchWithTimeout(url: string, init: RequestInit, timeoutMs = 30000): Promise<Response> {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    window.clearTimeout(timeout);
  }
}

async function mapWithConcurrency<T, R>(
  items: T[],
  limit: number,
  task: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let nextIndex = 0;
  async function worker() {
    while (true) {
      const index = nextIndex;
      nextIndex += 1;
      if (index >= items.length) return;
      results[index] = await task(items[index], index);
    }
  }
  const workerCount = Math.min(Math.max(1, limit), items.length);
  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  return results;
}

async function promiseWithTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  let timeout: number | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_resolve, reject) => {
        timeout = window.setTimeout(() => reject(new Error(`${label} timed out`)), timeoutMs);
      }),
    ]);
  } finally {
    if (timeout !== undefined) window.clearTimeout(timeout);
  }
}

function toSvgPoints(points: Array<{ x: number; y: number }>): string {
  return points.map((point) => `${(point.x * 100).toFixed(2)},${(point.y * 100).toFixed(2)}`).join(" ");
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function mapCoverPoint(
  point: { x: number; y: number },
  video: HTMLVideoElement | null,
  container: HTMLElement | null
): { x: number; y: number } {
  if (!video || !container || !video.videoWidth || !video.videoHeight || !container.clientWidth || !container.clientHeight) {
    return point;
  }
  const videoAspect = video.videoWidth / video.videoHeight;
  const containerAspect = container.clientWidth / container.clientHeight;
  if (videoAspect > containerAspect) {
    const renderedWidth = container.clientHeight * videoAspect;
    const cropX = (renderedWidth - container.clientWidth) / 2;
    return {
      x: (point.x * renderedWidth - cropX) / container.clientWidth,
      y: point.y,
    };
  }
  const renderedHeight = container.clientWidth / videoAspect;
  const cropY = (renderedHeight - container.clientHeight) / 2;
  return {
    x: point.x,
    y: (point.y * renderedHeight - cropY) / container.clientHeight,
  };
}

function signedRangeError(value: number, range: [number, number]): number {
  if (value < range[0]) return range[0] - value;
  if (value > range[1]) return range[1] - value;
  return 0;
}

function centeredRangeCloseness(value: number, range: [number, number]): number {
  const midpoint = (range[0] + range[1]) / 2;
  const halfWidth = Math.max((range[1] - range[0]) / 2, 1);
  return Math.max(0, 1 - Math.abs(value - midpoint) / halfWidth);
}

function neutralAxisCloseness(value: number, maxAbs: number): number {
  return Math.max(0, 1 - Math.abs(value) / Math.max(maxAbs, 1));
}

function weightedPoseScore(...parts: Array<[number, number]>): number {
  return Math.max(0, Math.min(100, Math.round(parts.reduce((total, [closeness, weight]) => total + closeness * weight, 0) * 100)));
}

function sweepFrameQualityOk(result: FaceGuidanceResult): boolean {
  const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
  return result.faceCount === 1
    && result.brightnessMean >= 65
    && result.brightnessMean <= 215
    && result.brightnessStd >= 18
    && result.blurScore >= SWEEP_MIN_BLUR_SCORE
    && result.scale >= scaleRange[0]
    && result.scale <= scaleRange[1]
    && result.centerOffset < 0.22;
}

function sweepFrameGuideClass(result: FaceGuidanceResult | null): string {
  if (!result || result.faceCount !== 1) return "";
  const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
  if (result.scale < scaleRange[0]) return "face-too-far";
  if (result.scale > scaleRange[1]) return "face-too-close";
  if (result.centerOffset >= 0.22) return "face-off-center";
  return "face-framed";
}

function sweepPoseMatches(result: FaceGuidanceResult): SweepPoseMatch[] {
  const { yaw, pitch, roll } = result;
  return [
    {
      bucket: "frontal" as const,
      match: yaw >= -12 && yaw <= 12 && pitch >= -14 && pitch <= 14 && roll >= -10 && roll <= 10,
      poseScore: weightedPoseScore(
        [neutralAxisCloseness(yaw, 12), 0.45],
        [neutralAxisCloseness(pitch, 14), 0.35],
        [neutralAxisCloseness(roll, 10), 0.2],
      ),
    },
    {
      bucket: "left_34" as const,
      match: yaw >= -30 && yaw <= -14 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [-30, -14]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "left" as const,
      match: yaw >= -65 && yaw <= -38 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [-65, -38]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "right_34" as const,
      match: yaw >= 14 && yaw <= 30 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [14, 30]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "right" as const,
      match: yaw >= 38 && yaw <= 65 && pitch >= -16 && pitch <= 16 && roll >= -12 && roll <= 12,
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(yaw, [38, 65]), 0.65],
        [neutralAxisCloseness(pitch, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "up" as const,
      match: pitch >= POSE_TARGET_BY_BUCKET.up.pitch[0]
        && pitch <= POSE_TARGET_BY_BUCKET.up.pitch[1]
        && yaw >= POSE_TARGET_BY_BUCKET.up.yaw[0]
        && yaw <= POSE_TARGET_BY_BUCKET.up.yaw[1]
        && roll >= POSE_TARGET_BY_BUCKET.up.roll[0]
        && roll <= POSE_TARGET_BY_BUCKET.up.roll[1],
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(pitch, POSE_TARGET_BY_BUCKET.up.pitch), 0.65],
        [neutralAxisCloseness(yaw, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
    {
      bucket: "down" as const,
      match: pitch >= POSE_TARGET_BY_BUCKET.down.pitch[0]
        && pitch <= POSE_TARGET_BY_BUCKET.down.pitch[1]
        && yaw >= POSE_TARGET_BY_BUCKET.down.yaw[0]
        && yaw <= POSE_TARGET_BY_BUCKET.down.yaw[1]
        && roll >= POSE_TARGET_BY_BUCKET.down.roll[0]
        && roll <= POSE_TARGET_BY_BUCKET.down.roll[1],
      poseScore: weightedPoseScore(
        [centeredRangeCloseness(pitch, POSE_TARGET_BY_BUCKET.down.pitch), 0.65],
        [neutralAxisCloseness(yaw, 16), 0.25],
        [neutralAxisCloseness(roll, 12), 0.1],
      ),
    },
  ].filter((item) => item.match).map(({ bucket, poseScore }) => ({ bucket, poseScore }));
}

function sweepFrameScore(match: SweepPoseMatch, result: FaceGuidanceResult): number {
  const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
  const scaleMid = (scaleRange[0] + scaleRange[1]) / 2;
  const scaleHalf = Math.max((scaleRange[1] - scaleRange[0]) / 2, 0.01);
  const scaleScore = Math.max(0, 100 - (Math.abs(result.scale - scaleMid) / scaleHalf) * 35);
  const lightScore = Math.max(0, 100 - Math.abs(result.brightnessMean - 140) * 0.8);
  const sharpnessScore = Math.min(100, Math.max(0, (result.blurScore - 28) * 2.4 + 55));
  const centerScore = Math.max(0, 100 - result.centerOffset * 260);
  // Quality is already a hard gate. Once a frame is usable, prefer the most
  // representative pose first and use framing/image quality only as tie-breakers.
  return match.poseScore * 1_000_000
    + centerScore * 1_000
    + scaleScore * 10
    + sharpnessScore
    + lightScore * 0.01;
}

function drawNoseMatchOverlay(
  ctx: CanvasRenderingContext2D,
  result: FaceGuidanceResult,
  step: CaptureStep,
  video: HTMLVideoElement,
  container: HTMLElement | null,
  width: number,
  height: number,
  captureActive: boolean
) {
  const nose = result.allLandmarks[NOSE_TIP_LANDMARK_INDEX];
  if (!nose) return;
  const live = mapCoverPoint(nose, video, container);
  const liveX = live.x * width;
  const liveY = live.y * height;
  if (!result.guideOk) {
    const scaleRange = scaleRangeForPose(result.yaw, result.pitch);
    const scaleLow = result.scale > 0 && result.scale < scaleRange[0];
    const scaleHigh = result.scale > scaleRange[1];
    const ringColor = scaleLow || scaleHigh ? "#ffb22e" : "#78f8a0";
    ctx.save();
    ctx.beginPath();
    ctx.arc(liveX, liveY, captureActive ? 10 : 8, 0, Math.PI * 2);
    ctx.fillStyle = captureActive ? "rgba(217,255,225,.92)" : "rgba(255,178,46,.88)";
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = ringColor;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(liveX, liveY, scaleLow ? 19 : scaleHigh ? 12 : 15, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = scaleLow ? "rgba(255,178,46,.38)" : scaleHigh ? "rgba(255,90,78,.36)" : "rgba(120,248,160,.36)";
    ctx.stroke();
    ctx.restore();
    return;
  }
  const yawError = signedRangeError(result.yaw, step.yaw);
  const pitchError = signedRangeError(result.pitch, step.pitch);
  const rollError = signedRangeError(result.roll, step.roll);
  const maxXOffset = Math.min(76, width * 0.16);
  const maxYOffset = Math.min(46, height * 0.09);
  const targetX = clamp(liveX + clamp(yawError * 1.35, -maxXOffset, maxXOffset), 18, width - 18);
  const targetY = clamp(liveY - clamp(pitchError * 1.15, -maxYOffset, maxYOffset), 18, height - 18);
  const poseAligned = yawError === 0 && pitchError === 0 && Math.abs(rollError) <= 2;
  const matched = result.guideOk && poseAligned;
  const targetColor = matched || captureActive ? "#78f8a0" : "#ff5a4e";
  const liveColor = captureActive ? "#d9ffe1" : "#ff4a3f";
  const distance = Math.hypot(targetX - liveX, targetY - liveY);

  ctx.save();
  ctx.setLineDash([5, 8]);
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = matched || captureActive ? "rgba(120,248,160,.46)" : "rgba(255,90,78,.34)";
  ctx.beginPath();
  ctx.moveTo(liveX, liveY);
  ctx.lineTo(targetX, targetY);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.arc(targetX, targetY, matched ? 15 : 13, 0, Math.PI * 2);
  ctx.fillStyle = matched || captureActive ? "rgba(120,248,160,.2)" : "rgba(255,90,78,.10)";
  ctx.fill();
  ctx.lineWidth = 3;
  ctx.strokeStyle = targetColor;
  ctx.stroke();

  if (distance > 18) {
    const angle = Math.atan2(targetY - liveY, targetX - liveX);
    const arrowX = liveX + Math.cos(angle) * Math.min(distance - 8, 34);
    const arrowY = liveY + Math.sin(angle) * Math.min(distance - 8, 34);
    ctx.beginPath();
    ctx.moveTo(arrowX, arrowY);
    ctx.lineTo(arrowX - Math.cos(angle - 0.55) * 9, arrowY - Math.sin(angle - 0.55) * 9);
    ctx.moveTo(arrowX, arrowY);
    ctx.lineTo(arrowX - Math.cos(angle + 0.55) * 9, arrowY - Math.sin(angle + 0.55) * 9);
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = matched || captureActive ? "rgba(120,248,160,.8)" : "rgba(255,90,78,.72)";
    ctx.stroke();
  }

  ctx.beginPath();
  ctx.arc(liveX, liveY, captureActive ? 8 : 6.5, 0, Math.PI * 2);
  ctx.fillStyle = liveColor;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = captureActive ? "rgba(120,248,160,.95)" : "rgba(255,255,255,.78)";
  ctx.stroke();

  ctx.restore();
}

function buildTimelineFromFrames(frames: CapturedFrame[]): Array<{ bucket: string; start_ms: number; end_ms: number }> {
  return frames.map((frame, index) => ({
    bucket: frame.step,
    start_ms: Math.max(0, frame.timestampMs - 700),
    end_ms: index < frames.length - 1 ? frames[index + 1].timestampMs : frame.timestampMs + 700,
  }));
}

function finiteMetric(value: number | undefined): number | undefined {
  return value !== undefined && Number.isFinite(value) ? Number(value.toFixed(3)) : undefined;
}

async function sha256Hex(blob: Blob): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
}

async function jpegBlobFromCanvas(canvas: HTMLCanvasElement, quality: number): Promise<Blob> {
  const blob = await new Promise<Blob | null>((resolve) => {
    canvas.toBlob(resolve, "image/jpeg", quality);
  });
  if (!blob) throw new Error("Unable to encode enrollment photo");
  return blob;
}

async function enrollmentProcessingDerivative(source: HTMLCanvasElement): Promise<Blob> {
  if (!source.width || !source.height) throw new Error("Enrollment photo has invalid dimensions");
  const scale = Math.min(1, ENROLLMENT_PROCESSING_MAX_SIDE / Math.max(source.width, source.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(source.width * scale));
  canvas.height = Math.max(1, Math.round(source.height * scale));
  const context = canvas.getContext("2d", { alpha: false });
  if (!context) throw new Error("Unable to prepare enrollment photo");
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(source, 0, 0, canvas.width, canvas.height);
  return jpegBlobFromCanvas(canvas, ENROLLMENT_PROCESSING_JPEG_QUALITY);
}

function compactGuidanceMetadata(guidance?: FaceGuidanceResult): FrameGuidanceMetadata | undefined {
  if (!guidance) return undefined;
  const normalizedBucket = uploadPoseBucket(guidance.poseBucket);
  const qualityOk = sweepFrameQualityOk(guidance);
  const poseTrusted = sweepPoseMatches(guidance).some((match) => uploadPoseBucket(match.bucket) === normalizedBucket);
  const metadata: FrameGuidanceMetadata = {
    poseBucket: normalizedBucket,
    yaw: finiteMetric(guidance.yaw),
    pitch: finiteMetric(guidance.pitch),
    roll: finiteMetric(guidance.roll),
    centerOffset: finiteMetric(guidance.centerOffset),
    scale: finiteMetric(guidance.scale),
    brightnessMean: finiteMetric(guidance.brightnessMean),
    brightnessStd: finiteMetric(guidance.brightnessStd),
    blurScore: finiteMetric(guidance.blurScore),
    stability: finiteMetric(guidance.stability),
    faceCount: Number.isFinite(guidance.faceCount) ? guidance.faceCount : undefined,
    guideOk: guidance.guideOk,
    holdProgress: finiteMetric(guidance.holdProgress),
    captureEligible: qualityOk,
    poseTrusted: qualityOk && poseTrusted,
  };
  return Object.fromEntries(
    Object.entries(metadata).filter(([, value]) => value !== undefined)
  ) as FrameGuidanceMetadata;
}

export default function App() {
  if (convexClient && ENROLLMENT_STORAGE === "convex-r2") {
    return (
      <ConvexProvider client={convexClient}>
        <ConvexStudentCapture ux="sweep" />
      </ConvexProvider>
    );
  }
  return <HostedConfigError />;
}

function HostedConfigError() {
  return (
    <main className="station-shell">
      <section className="empty-panel setup-error">
        <h1>Hosted enrollment is not configured</h1>
        <p>
          This Vercel build is missing Convex/R2 environment variables, so it cannot upload phone enrollment frames.
          Set <code>VITE_CONVEX_URL</code> and <code>VITE_ENROLLMENT_STORAGE=convex-r2</code> in Vercel, then redeploy.
        </p>
        <p>
          Local FastAPI enrollment still works from <code>localhost</code> or a LAN dev server with an explicit
          <code> VITE_API_BASE</code>.
        </p>
      </section>
    </main>
  );
}

function PilotAccessGate({ onAuthorize }: { onAuthorize: (accessCode: string, noticeAcknowledgedAt: number) => Promise<void> }) {
  const [accessCode, setAccessCode] = useState("");
  const [acknowledged, setAcknowledged] = useState(false);
  const [noticeAcknowledgedAt, setNoticeAcknowledgedAt] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [declined, setDeclined] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!acknowledged || !noticeAcknowledgedAt || !accessCode.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      await onAuthorize(accessCode.trim(), noticeAcknowledgedAt);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "";
      setError(
        userFacingEnrollmentError(
          message,
          "We could not verify pilot access. Check your connection and try again.",
        ),
      );
    } finally {
      setBusy(false);
    }
  }

  if (declined) {
    return (
      <main className="pilot-gate-shell">
        <section className="pilot-gate" aria-labelledby="pilot-declined-title">
          <p className="eyebrow">School pilot</p>
          <h1 id="pilot-declined-title">No enrollment started</h1>
          <p>You can close this page. No camera access or enrollment media was requested.</p>
        </section>
      </main>
    );
  }

  return (
    <main className="pilot-gate-shell">
      <section className="pilot-gate" aria-labelledby="pilot-gate-title">
        <p className="eyebrow">School pilot</p>
        <h1 id="pilot-gate-title">Before you enroll</h1>
        <p className="pilot-lede">
          This pilot uses a short face-enrollment capture to create a biometric template for the school system.
          Enrollment is optional and should only be completed when the school has authorized it for you.
        </p>
        <ul className="pilot-notice-list">
          <li>Your camera is used only after you continue and grant permission.</li>
          <li>The captured frames are uploaded for enrollment processing. The school pilot controls whether source media is retained or purged after processing.</li>
          <li>Do not continue if you are unsure whether you are authorized to enroll.</li>
        </ul>
        <form onSubmit={submit} className="pilot-gate-form">
          <label className="pilot-check">
            <input
              type="checkbox"
              checked={acknowledged}
              onChange={(event) => {
                const checked = event.target.checked;
                setAcknowledged(checked);
                setNoticeAcknowledgedAt(checked ? Date.now() : null);
              }}
            />
            <span>I have read this notice and am authorized to take part in this pilot.</span>
          </label>
          <label>
            <span>Pilot access code</span>
            <input
              type="password"
              value={accessCode}
              onChange={(event) => setAccessCode(event.target.value)}
              autoComplete="one-time-code"
              inputMode="text"
              spellCheck={false}
              aria-describedby={error ? "pilot-gate-error" : undefined}
              placeholder="Enter the code from your school"
            />
          </label>
          {error ? <p id="pilot-gate-error" className="student-error" role="alert">{error}</p> : null}
          <button className="student-primary" type="submit" disabled={!acknowledged || !noticeAcknowledgedAt || !accessCode.trim() || busy}>
            {busy ? "Verifying access…" : "Continue to camera setup"}
          </button>
          <button className="pilot-decline" type="button" onClick={() => setDeclined(true)}>
            Do not enroll
          </button>
        </form>
      </section>
    </main>
  );
}

function ConvexStudentCapture({ ux = "standard" }: { ux?: CaptureUx }) {
  const redeemPilotAccessCode = useMutation(api.enrollment.redeemPilotAccessCode);
  const createSession = useMutation(api.enrollment.createSession);
  const createUploadUrls = useAction(api.r2.createFrameUploadUrls);
  const markFramesUploaded = useMutation(api.enrollment.markFramesUploaded);

  const [pilotAccess, setPilotAccess] = useState<PilotAccess | null>(() => readPilotAccess());
  const [activeSessionId, setActiveSessionId] = useState<Id<"enrollmentSessions"> | null>(null);
  const [activeSessionToken, setActiveSessionToken] = useState<string | null>(null);
  const sessionTokenRef = useRef<string | null>(null);
  const resetHostedSession = useCallback(() => {
    setActiveSessionId(null);
    setActiveSessionToken(null);
    sessionTokenRef.current = null;
  }, []);
  const prepareHostedRetry = useCallback(() => {
    setActiveSessionId(null);
    setActiveSessionToken(null);
    // Keep the capability so a transient upload failure can resume the same session.
  }, []);
  const liveSession = useQuery(
    api.enrollment.getSessionStatus,
    activeSessionId && activeSessionToken
      ? { sessionId: activeSessionId, sessionToken: activeSessionToken }
      : "skip",
  ) as HostedSessionStatus | null | undefined;

  useEffect(() => {
    if (pilotAccess && pilotAccess.expiresAt <= Date.now()) {
      writePilotAccess(null);
      setPilotAccess(null);
    }
  }, [pilotAccess]);

  const authorizePilot = useCallback(async (accessCode: string, noticeAcknowledgedAt: number): Promise<void> => {
    const result = await promiseWithTimeout(
      redeemPilotAccessCode({ accessCode }),
      20_000,
      "Checking pilot access...",
    ) as { accessToken: string; expiresAt: number };
    const access: PilotAccess = {
      token: result.accessToken,
      expiresAt: result.expiresAt,
      noticeVersion: PILOT_NOTICE_VERSION,
      noticeAcknowledgedAt,
    };
    writePilotAccess(access);
    setPilotAccess(access);
  }, [redeemPilotAccessCode]);

  async function uploadFrames(
    frames: CapturedFrame[],
    label: string,
    setSession: SessionStateSetter,
    setUploadProgress: (progress: UploadProgress) => void,
  ) {
    setUploadProgress({ phase: "creating", message: "Connecting to system...", current: 0, total: frames.length });
    const sessionToken = sessionTokenRef.current ?? browserCapability();
    sessionTokenRef.current = sessionToken;
    const session = await promiseWithTimeout(
      createSession({
        studentId: label,
        pilotAccessToken: pilotAccess?.token ?? "",
        sessionToken,
        noticeVersion: pilotAccess?.noticeVersion ?? PILOT_NOTICE_VERSION,
        noticeAcknowledgedAt: pilotAccess?.noticeAcknowledgedAt ?? Date.now(),
        sourceName: "Student web app",
        deviceLabel: navigator.userAgent.slice(0, 120),
        targetCount: TARGET_FRAME_COUNT,
      }),
      20000,
      "Connecting to system..."
    ) as { sessionId: Id<"enrollmentSessions">; sessionToken: string; expiresAt: number };
    setActiveSessionId(session.sessionId);
    setActiveSessionToken(session.sessionToken);
    const baseSession: StudentEnrollmentSession = {
      session_id: session.sessionId,
      label,
      status: "uploading",
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      source_name: "Student web app",
      device_label: navigator.userAgent.slice(0, 120),
      video_bytes: 0,
      frame_count: 0,
      accepted_count: 0,
      target_count: TARGET_FRAME_COUNT,
      saved_embedding_count: 0,
      template_embedding_count: 0,
      quality_score: null,
      latest_rejection_reason: null,
      error: null,
      coverage: [],
    };
    setSession(baseSession);
    setUploadProgress({ phase: "preparing", message: "Preparing photos...", current: 0, total: frames.length });
    const uploadPlan = await promiseWithTimeout(
      createUploadUrls({
        sessionId: session.sessionId,
        sessionToken: session.sessionToken,
        frames: frames.map((frame, index) => ({
          contentType: frame.blob.type || "image/jpeg",
          processingContentType: frame.processingBlob.type || "image/jpeg",
          processingVariant: ENROLLMENT_PROCESSING_VARIANT,
          poseBucket: frame.step,
          timestampMs: frame.timestampMs,
          guidance: compactGuidanceMetadata(frame.guidance),
        })),
      }),
      20000,
      "Preparing photos..."
    ) as EnrollmentUploadPlan;
    let completedUploads = 0;
    setUploadProgress({
      phase: "uploading",
      message: "Uploading photos...",
      current: 0,
      total: uploadPlan.uploads.length,
      detail: `0/${uploadPlan.uploads.length}`,
    });
    const frameDigests = await mapWithConcurrency(
      uploadPlan.uploads,
      3,
      async (upload, index) => {
        const frame = frames[index];
        const processingBlob = frame.processingBlob;
        if (!upload.processing) throw new Error(`Processing upload is missing for photo ${index + 1}`);
        const [response, processingResponse, sha256, processingSha256] = await Promise.all([
          fetchWithTimeout(upload.url, {
            method: "PUT",
            headers: { "Content-Type": upload.contentType },
            body: frame.blob,
          }, 30000),
          fetchWithTimeout(upload.processing.url, {
            method: "PUT",
            headers: { "Content-Type": upload.processing.contentType },
            body: processingBlob,
          }, 30000),
          sha256Hex(frame.blob),
          sha256Hex(processingBlob),
        ]);
        if (!response.ok) throw new Error(`Upload failed for photo ${index + 1}`);
        if (!processingResponse.ok) throw new Error(`Processing upload failed for photo ${index + 1}`);
        completedUploads += 1;
        setUploadProgress({
          phase: "uploading",
          message: "Uploading photos...",
          current: completedUploads,
          total: uploadPlan.uploads.length,
          detail: `${completedUploads}/${uploadPlan.uploads.length}`,
        });
        return {
          sizeBytes: frame.blob.size,
          sha256,
          processingObjectKey: upload.processing.objectKey,
          processingSizeBytes: processingBlob.size,
          processingSha256,
        };
      },
    );
    setUploadProgress({ phase: "marking", message: "Saving photos...", current: frames.length, total: frames.length });
    await promiseWithTimeout(
      markFramesUploaded({
        sessionId: session.sessionId,
        sessionToken: session.sessionToken,
        frames: uploadPlan.uploads.map((upload, index) => ({
          objectKey: upload.objectKey,
          sizeBytes: frameDigests[index].sizeBytes,
          sha256: frameDigests[index].sha256,
          processingObjectKey: frameDigests[index].processingObjectKey,
          processingSizeBytes: frameDigests[index].processingSizeBytes,
          processingSha256: frameDigests[index].processingSha256,
        })),
      }),
      20000,
      "Saving photos..."
    );
    setSession({
      ...baseSession,
      status: "uploaded",
      video_bytes: frames.reduce((total, frame) => total + frame.blob.size, 0),
      frame_count: frames.length,
      updated_at: new Date().toISOString(),
    });
    setUploadProgress({
      phase: "uploaded",
      message: "Saving enrollment...",
      current: frames.length,
      total: frames.length,
    });
  }

  if (!pilotAccess) {
    return <PilotAccessGate onAuthorize={authorizePilot} />;
  }

  return (
    <StudentCapture
      storageMode="convex-r2"
      uploadFramesOverride={uploadFrames}
      hostedSessionId={activeSessionId}
      hostedSessionStatus={liveSession}
      onHostedSessionReset={resetHostedSession}
      onHostedSessionRetry={prepareHostedRetry}
      ux={ux}
    />
  );
}

function StudentCapture({
  storageMode,
  uploadFramesOverride,
  hostedSessionId,
  hostedSessionStatus,
  onHostedSessionReset,
  onHostedSessionRetry,
  ux = "standard",
}: {
  storageMode: "fastapi" | "convex-r2";
  ux?: CaptureUx;
  uploadFramesOverride?: (
    frames: CapturedFrame[],
    label: string,
    setSession: SessionStateSetter,
    setUploadProgress: (progress: UploadProgress) => void,
  ) => Promise<void>;
  hostedSessionId?: Id<"enrollmentSessions"> | null;
  hostedSessionStatus?: HostedSessionStatus | null;
  onHostedSessionReset?: () => void;
  onHostedSessionRetry?: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cameraRef = useRef<HTMLElement | null>(null);
  const cameraRequestIdRef = useRef(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const videoFrameCallbackRef = useRef<number | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureFlashTimeoutRef = useRef<number | null>(null);
  const captureFlashRef = useRef<string | null>(null);
  const startedAtRef = useRef<number>(0);
  const previousLandmarksRef = useRef<any[] | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const activeStepIndexRef = useRef(0);
  const landmarkerRef = useRef<Awaited<ReturnType<typeof loadFaceLandmarker>> | null>(null);
  const framesRef = useRef<CapturedFrame[]>([]);
  const uploadingRef = useRef(false);
  const capturingRef = useRef(false);
  const sweepCanvasesRef = useRef<Record<string, HTMLCanvasElement>>({});
  const sweepBestScoresRef = useRef<Record<string, number>>({});
  const sweepMetadataRef = useRef<Record<string, FaceGuidanceResult>>({});
  const sweepTimestampMsRef = useRef<Record<string, number>>({});
  const sweepAllCapturedSinceRef = useRef<number | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const onboardingVideoRef = useRef<HTMLVideoElement | null>(null);
  const [onboardingVideoEnded, setOnboardingVideoEnded] = useState(false);
  const [sweepCapturedBuckets, setSweepCapturedBuckets] = useState<PoseBucket[]>([]);
  const [sweepLiveBucket, setSweepLiveBucket] = useState<PoseBucket | null>(null);
  const [sweepOnboardingStarted, setSweepOnboardingStarted] = useState(false);
  const [studentId, setStudentId] = useState("");
  const [nameConfirmed, setNameConfirmed] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);

  function handleVideoEnded() {
    setOnboardingVideoEnded(true);
    window.setTimeout(() => {
      setOnboardingVideoEnded(false);
      if (onboardingVideoRef.current) {
        onboardingVideoRef.current.currentTime = 0;
        onboardingVideoRef.current.play().catch(() => {});
      }
    }, 1800);
  }

  function resetEnrollmentState() {
    sweepCanvasesRef.current = {};
    sweepBestScoresRef.current = {
      frontal: -999999,
      left_34: -999999,
      left: -999999,
      right_34: -999999,
      right: -999999,
      up: -999999,
      down: -999999,
    };
    sweepMetadataRef.current = {};
    sweepTimestampMsRef.current = {};
    sweepAllCapturedSinceRef.current = null;
    setSweepCapturedBuckets([]);
    setSweepLiveBucket(null);

    setNameConfirmed(false);
    setStudentId("");
    setSession(null);
    onHostedSessionReset?.();
    setSweepOnboardingStarted(false);
    setError(null);
    setAcceptedFrameCount(0);
    setUploadProgress({
      phase: "idle",
      message: "Waiting to capture",
      current: 0,
      total: TARGET_FRAME_COUNT,
    });
    void startCamera();
  }
  const [cameraMode, setCameraMode] = useState<string>("Camera starting");
  const [modelReady, setModelReady] = useState(false);
  const [capturing, setCapturing] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [activeStepIndex, setActiveStepIndex] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<StudentEnrollmentSession | null>(null);
  const [guidance, setGuidance] = useState<FaceGuidanceResult | null>(null);
  const [acceptedFrameCount, setAcceptedFrameCount] = useState(0);
  const [captureFlash, setCaptureFlash] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress>({
    phase: "idle",
    message: "Waiting to capture",
    current: 0,
    total: TARGET_FRAME_COUNT,
  });

  useEffect(() => {
    if (!hostedSessionId || hostedSessionStatus === undefined) return;
    if (hostedSessionStatus === null) {
      setUploadProgress((current) => ({
        phase: "failed",
        message: "Couldn't confirm enrollment",
        current: current.current,
        total: current.total || TARGET_FRAME_COUNT,
      }));
      setError("We couldn't find the enrollment after upload. Please retry saving.");
      onHostedSessionReset?.();
      return;
    }
    setSession((current) => {
      if (!current || current.session_id !== hostedSessionId) return current;
      return {
        ...current,
        status: hostedSessionStatus.status,
        updated_at: new Date(hostedSessionStatus.updatedAt).toISOString(),
        frame_count: hostedSessionStatus.frameCount,
        accepted_count: hostedSessionStatus.acceptedCount,
        target_count: hostedSessionStatus.targetCount,
        saved_embedding_count: hostedSessionStatus.savedEmbeddingCount,
        template_embedding_count: hostedSessionStatus.templateEmbeddingCount,
        quality_score: hostedSessionStatus.qualityScore ?? null,
        latest_rejection_reason: hostedSessionStatus.latestRejectionReason ?? null,
        error: hostedSessionStatus.error ?? null,
      };
    });

    if (isEnrollmentWaitingForWorker(hostedSessionStatus.status)) {
      if (hostedSessionStatus.status === "created" || hostedSessionStatus.status === "uploading") return;
      setUploadProgress({
        phase: "processing",
        message: "Saving enrollment...",
        current: hostedSessionStatus.acceptedCount || hostedSessionStatus.frameCount,
        total: hostedSessionStatus.targetCount,
      });
      return;
    }
    if (hostedSessionStatus.status === "completed") {
      setUploadProgress({
        phase: "completed",
        message: "Enrollment completed successfully!",
        current: hostedSessionStatus.savedEmbeddingCount,
        total: hostedSessionStatus.targetCount,
      });
      onHostedSessionReset?.();
    } else if (hostedSessionStatus.status === "failed" || hostedSessionStatus.status === "canceled") {
      setUploadProgress({
        phase: "failed",
        message: hostedSessionStatus.status === "canceled" ? "Enrollment was canceled" : "Couldn't finish saving",
        current: hostedSessionStatus.acceptedCount,
        total: hostedSessionStatus.targetCount,
      });
      setError(
        hostedSessionStatus.status === "canceled"
          ? "This enrollment was canceled. Please retry saving."
          : "We couldn't finish saving this enrollment. Please retry saving.",
      );
      onHostedSessionReset?.();
    }
  }, [hostedSessionId, hostedSessionStatus, onHostedSessionReset]);

  useEffect(() => {
    if (
      !hostedSessionId
      || hostedSessionStatus === null
      || isEnrollmentTerminal(hostedSessionStatus?.status ?? "")
    ) {
      return;
    }
    const timeoutId = window.setTimeout(() => {
      setUploadProgress((current) => ({
        phase: "failed",
        message: "Saving is taking longer than expected",
        current: current.current,
        total: current.total || TARGET_FRAME_COUNT,
      }));
      setError("Saving is taking longer than expected. Please retry saving.");
      onHostedSessionReset?.();
    }, 180000);
    return () => window.clearTimeout(timeoutId);
  }, [hostedSessionId, hostedSessionStatus, onHostedSessionReset]);

  const activeStep = CAPTURE_STEPS[Math.min(activeStepIndex, CAPTURE_STEPS.length - 1)];
  let guidanceLabel = captureGuidanceLabel(capturing, guidance, activeStep, modelReady, cameraReady);
  if (ux === "sweep") {
    if (!capturing) {
      guidanceLabel = {
        primary: modelReady ? "Ready to Start" : cameraReady ? "Loading tracker..." : "Camera needed",
        secondary: "Tap 'I'm Ready' to begin",
      };
    } else if (!guidance) {
      guidanceLabel = { primary: "Loading face tracker", secondary: "" };
    } else if (guidance.faceCount !== 1) {
      guidanceLabel = { primary: guidance.faceCount > 1 ? "One face only" : "Center your face", secondary: "" };
    } else {
      if (guidance.brightnessMean < 65 || guidance.brightnessStd < 18) {
        guidanceLabel = { primary: "More light", secondary: "" };
      } else if (guidance.brightnessMean > 215) {
        guidanceLabel = { primary: "Less glare", secondary: "" };
      } else if (guidance.blurScore < SWEEP_MIN_BLUR_SCORE) {
        guidanceLabel = { primary: "Move a little slower", secondary: "" };
      } else {
        guidanceLabel = { primary: "", secondary: "" };
      }
    }
  }

  const captureTone = uploading
    ? "busy"
    : ux === "sweep"
      ? (capturing && guidance && sweepFrameQualityOk(guidance) ? "ready" : capturing ? "adjust" : "idle")
      : guidance?.guideOk
        ? "ready"
        : capturing && guidance
          ? "adjust"
          : modelReady
            ? "ready"
            : "idle";

  useEffect(() => {
    void startCamera();
    void loadFaceLandmarker()
      .then((landmarker) => {
        landmarkerRef.current = landmarker;
        setModelReady(true);
      })
      .catch((exc) => {
        setModelReady(false);
        setError(exc instanceof Error ? `Face guidance model failed to load: ${exc.message}` : "Face guidance model failed to load.");
      });
    return () => {
      stopGuidanceLoop();
      clearCaptureFlash();
      void audioContextRef.current?.close();
      audioContextRef.current = null;
      stopCameraStream();
    };
  }, []);

  function stopCameraStream() {
    cameraRequestIdRef.current += 1;
    const video = videoRef.current;
    const stream = video?.srcObject as MediaStream | null;
    stream?.getTracks().forEach((track) => track.stop());
    if (video) video.srcObject = null;
  }

  async function startCamera() {
    stopCameraStream();
    const requestId = cameraRequestIdRef.current;
    let acquiredStream: MediaStream | null = null;
    setCameraReady(false);
    setCameraMode("Camera starting");
    try {
      acquiredStream = await navigator.mediaDevices.getUserMedia(ENROLLMENT_CAMERA_CONSTRAINTS);
      if (requestId !== cameraRequestIdRef.current) {
        acquiredStream.getTracks().forEach((track) => track.stop());
        return;
      }
      const stream = acquiredStream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      const [videoTrack] = stream.getVideoTracks();
      setCameraMode(videoTrack ? formatCameraMode(videoTrack.getSettings(), videoRef.current) : "Camera ready");
      setCameraReady(true);
      setError(null);
    } catch (exc) {
      if (requestId !== cameraRequestIdRef.current) {
        acquiredStream?.getTracks().forEach((track) => track.stop());
        return;
      }
      acquiredStream?.getTracks().forEach((track) => track.stop());
      if (videoRef.current?.srcObject === acquiredStream) videoRef.current.srcObject = null;
      setCameraReady(false);
      setCameraMode("Camera unavailable");
      setError(exc instanceof Error ? exc.message : "Camera permission failed. Use HTTPS/tunnel on iPhone if LAN HTTP blocks camera.");
    }
  }

  function stopGuidanceLoop() {
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    const video = videoRef.current as VideoFrameElement | null;
    if (videoFrameCallbackRef.current !== null && video?.cancelVideoFrameCallback) {
      video.cancelVideoFrameCallback(videoFrameCallbackRef.current);
      videoFrameCallbackRef.current = null;
    }
    if (overlayCanvasRef.current) {
      const cvs = overlayCanvasRef.current;
      cvs.getContext("2d")?.clearRect(0, 0, cvs.width, cvs.height);
    }
  }

  function scheduleGuidanceLoop() {
    const video = videoRef.current as VideoFrameElement | null;
    if (video?.requestVideoFrameCallback) {
      videoFrameCallbackRef.current = video.requestVideoFrameCallback((displayNow, metadata) => {
        videoFrameCallbackRef.current = null;
        const mediaNow = Number(metadata.mediaTime);
        void guidanceLoop(Number.isFinite(mediaNow) ? mediaNow * 1000 : displayNow);
      });
      return;
    }
    rafRef.current = window.requestAnimationFrame((displayNow) => {
      rafRef.current = null;
      void guidanceLoop(displayNow);
    });
  }

  function clearCaptureFlash() {
    if (captureFlashTimeoutRef.current !== null) {
      window.clearTimeout(captureFlashTimeoutRef.current);
      captureFlashTimeoutRef.current = null;
    }
    captureFlashRef.current = null;
  }

  function armCaptureFeedback() {
    if (!audioContextRef.current) {
      const AudioContextCtor = window.AudioContext
        || (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (AudioContextCtor) {
        try {
          audioContextRef.current = new AudioContextCtor();
        } catch {
          audioContextRef.current = null;
        }
      }
    }
    if (audioContextRef.current?.state === "suspended") {
      void audioContextRef.current.resume().catch(() => {});
    }
  }

  function emitCaptureFeedback() {
    if (typeof navigator.vibrate === "function") navigator.vibrate(45);
    const audioContext = audioContextRef.current;
    if (!audioContext || audioContext.state !== "running") return;
    const now = audioContext.currentTime;
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(620, now);
    oscillator.frequency.exponentialRampToValueAtTime(880, now + 0.09);
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.09, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.11);
    oscillator.connect(gain);
    gain.connect(audioContext.destination);
    oscillator.start(now);
    oscillator.stop(now + 0.12);
  }

  function startCapture(keepExisting = false) {
    if (!cameraReady || !modelReady || capturing || uploading) return;
    if (!keepExisting) {
      framesRef.current = [];
      setAcceptedFrameCount(0);
    }
    activeStepIndexRef.current = 0;
    previousLandmarksRef.current = null;
    stableSinceRef.current = null;
    setSweepLiveBucket(null);
    sweepAllCapturedSinceRef.current = null;
    startedAtRef.current = Date.now();
    setActiveStepIndex(0);
    clearCaptureFlash();
    captureFlashRef.current = null;
    setCaptureFlash(null);
    setGuidance(null);
    setSession(null);
    onHostedSessionReset?.();
    setError(null);
    setUploadProgress({ phase: "idle", message: "Capturing guided frames", current: 0, total: TARGET_FRAME_COUNT });
    setCapturing(true);
    capturingRef.current = true;
    uploadingRef.current = false;

    if (ux === "sweep") {
      if (!keepExisting) {
        sweepCanvasesRef.current = {};
        sweepBestScoresRef.current = {
          frontal: -999999,
          left_34: -999999,
          left: -999999,
          right_34: -999999,
          right: -999999,
          up: -999999,
          down: -999999,
        };
        sweepMetadataRef.current = {};
        sweepTimestampMsRef.current = {};
        setSweepCapturedBuckets([]);
        setSweepLiveBucket(null);
      } else {
        setAcceptedFrameCount(sweepCapturedBuckets.length);
      }
    }

    scheduleGuidanceLoop();
  }

  useEffect(() => {
    if (nameConfirmed && cameraReady && modelReady && !capturing && !uploading && !session) {
      if (ux === "sweep") {
        if (sweepOnboardingStarted) {
          startCapture();
        }
      } else {
        startCapture();
      }
    }
  }, [nameConfirmed, cameraReady, modelReady, sweepOnboardingStarted]);

  async function guidanceLoop(now: number) {
    const videoElement = videoRef.current;
    const cameraElement = cameraRef.current;
    const landmarker = landmarkerRef.current;
    const target = CAPTURE_STEPS[activeStepIndexRef.current] || CAPTURE_STEPS[0];
    if (!videoElement || !landmarker || !target || videoElement.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !videoElement.videoWidth || !videoElement.videoHeight) {
      scheduleGuidanceLoop();
      return;
    }
    const analysis = analyzeFaceFrame(
      landmarker,
      videoElement,
      target,
      previousLandmarksRef.current,
      stableSinceRef.current,
      now
    );

    if (overlayCanvasRef.current && capturingRef.current) {
      const cvs = overlayCanvasRef.current;
      const ctx = cvs.getContext("2d");
      if (ctx) {
        if (cvs.width !== cvs.clientWidth || cvs.height !== cvs.clientHeight) {
          cvs.width = cvs.clientWidth;
          cvs.height = cvs.clientHeight;
        }
        ctx.clearRect(0, 0, cvs.width, cvs.height);
        const w = cvs.width;
        const h = cvs.height;

        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        const captureActive = Boolean(captureFlashRef.current);
        const noseMatch = ux === "nose-match";
        const meshStroke = captureActive ? "rgba(128, 255, 166, 0.34)" : "rgba(120, 199, 255, 0.25)";
        const anchorStroke = captureActive ? "rgba(128, 255, 166, 0.92)" : "rgba(120, 199, 255, 0.8)";
        const anchorFill = captureActive ? "#d9ffe1" : "#fff";
        const pointFill = captureActive ? "rgba(128, 255, 166, 0.62)" : "rgba(120, 199, 255, 0.45)";

        ctx.strokeStyle = meshStroke;
        ctx.lineWidth = noseMatch ? 0.25 : captureActive ? 0.55 : 0.4;
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        for (const path of analysis.result.meshPaths) {
          if (!path.points.length) continue;
          const pt0 = mapCoverPoint(path.points[0], videoElement, cameraElement);
          ctx.moveTo(pt0.x * w, pt0.y * h);
          for (let i = 1; i < path.points.length; i++) {
            const pti = mapCoverPoint(path.points[i], videoElement, cameraElement);
            ctx.lineTo(pti.x * w, pti.y * h);
          }
        }
        ctx.stroke();



        ctx.setLineDash([]);
        if (noseMatch) {
          drawNoseMatchOverlay(ctx, analysis.result, target, videoElement, cameraElement, w, h, captureActive);
        } else {
          for (const point of analysis.result.livePoints) {
            const pt = mapCoverPoint(point, videoElement, cameraElement);
            const cx = pt.x * w;
            const cy = pt.y * h;
            ctx.beginPath();
            if (point.emphasis === "anchor") {
              ctx.arc(cx, cy, 1.5, 0, Math.PI * 2);
              ctx.fillStyle = anchorFill;
              ctx.fill();
              ctx.lineWidth = 0.8;
              ctx.strokeStyle = anchorStroke;
              ctx.stroke();
            } else {
              ctx.arc(cx, cy, 0.8, 0, Math.PI * 2);
              ctx.fillStyle = pointFill;
              ctx.fill();
            }
          }
        }
      }
    } else if (overlayCanvasRef.current && !capturing) {
      const cvs = overlayCanvasRef.current;
      const ctx = cvs.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, cvs.width, cvs.height);
    }

    previousLandmarksRef.current = analysis.landmarks;
    stableSinceRef.current = analysis.stableSince;
    setGuidance(analysis.result);

    if (ux === "sweep") {
      if (!uploadingRef.current) {
        const res = analysis.result;
        const matches = sweepFrameQualityOk(res) ? sweepPoseMatches(res) : [];
        const match = matches[0] ?? null;
        setSweepLiveBucket(match?.bucket ?? null);

        if (match) {
          const alreadyCaptured = Boolean(sweepMetadataRef.current[match.bucket]);
          const frameScore = sweepFrameScore(match, res);
          const currentBestScore = sweepBestScoresRef.current[match.bucket] ?? -999999;
          if (frameScore > currentBestScore) {
            let canvas = sweepCanvasesRef.current[match.bucket];
            if (!canvas) {
              canvas = document.createElement("canvas");
              sweepCanvasesRef.current[match.bucket] = canvas;
            }
            canvas.width = videoElement.videoWidth;
            canvas.height = videoElement.videoHeight;
            const ctx = canvas.getContext("2d");
            if (ctx) {
              ctx.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
              sweepBestScoresRef.current[match.bucket] = frameScore;
              sweepMetadataRef.current[match.bucket] = res;
              sweepTimestampMsRef.current[match.bucket] = Math.max(0, Date.now() - startedAtRef.current);
            }
          }

          if (!alreadyCaptured && sweepMetadataRef.current[match.bucket]) {
            const capturedList = SWEEP_BUCKET_ORDER.filter((bucket) => Boolean(sweepMetadataRef.current[bucket]));
            setSweepCapturedBuckets(capturedList);
            setAcceptedFrameCount(capturedList.length);

            emitCaptureFeedback();
            clearCaptureFlash();
            captureFlashRef.current = match.bucket;
            setCaptureFlash(match.bucket);
            captureFlashTimeoutRef.current = window.setTimeout(() => {
              captureFlashRef.current = null;
              setCaptureFlash(null);
              captureFlashTimeoutRef.current = null;
            }, 480);

          }
        }

        const hasFullCoverage = SWEEP_BUCKET_ORDER.every((bucket) => Boolean(sweepMetadataRef.current[bucket]));
        if (hasFullCoverage) {
          sweepAllCapturedSinceRef.current ??= now;
          if (now - sweepAllCapturedSinceRef.current >= SWEEP_FINAL_SELECTION_GRACE_MS) {
            void finishSweep();
            return;
          }
        } else {
          sweepAllCapturedSinceRef.current = null;
        }
      }
      scheduleGuidanceLoop();
      return;
    }

    if (analysis.result.ok && !uploadingRef.current) {
      const captured = await captureAcceptedFrame(target, analysis.result);
      if (!captured) {
        scheduleGuidanceLoop();
        return;
      }
      const nextIndex = activeStepIndexRef.current + 1;
      activeStepIndexRef.current = nextIndex;
      previousLandmarksRef.current = null;
      stableSinceRef.current = null;
      setActiveStepIndex(Math.min(nextIndex, CAPTURE_STEPS.length - 1));
      if (nextIndex >= CAPTURE_STEPS.length) {
        void finishCapture();
        return;
      }
    }
    scheduleGuidanceLoop();
  }

  async function captureAcceptedFrame(step: CaptureStep, result: FaceGuidanceResult): Promise<boolean> {
    const video = videoRef.current;
    const canvas = canvasRef.current ?? document.createElement("canvas");
    canvasRef.current = canvas;
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth || !video.videoHeight) return false;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return false;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    let blob: Blob;
    let processingBlob: Blob;
    try {
      [blob, processingBlob] = await Promise.all([
        jpegBlobFromCanvas(canvas, ENROLLMENT_JPEG_QUALITY),
        enrollmentProcessingDerivative(canvas),
      ]);
    } catch {
      return false;
    }
    framesRef.current.push({
      blob,
      processingBlob,
      step: step.uploadBucket,
      timestampMs: Date.now() - startedAtRef.current,
      guidance: result,
    });
    setAcceptedFrameCount(framesRef.current.length);
    clearCaptureFlash();
    captureFlashRef.current = step.title;
    setCaptureFlash(step.title);
    captureFlashTimeoutRef.current = window.setTimeout(() => {
      captureFlashRef.current = null;
      setCaptureFlash(null);
      captureFlashTimeoutRef.current = null;
    }, 720);
    return true;
  }

  async function finishSweep() {
    if (uploadingRef.current) return;

    const missing = SWEEP_BUCKET_ORDER.filter((bucket) => !sweepMetadataRef.current[bucket]);
    if (missing.length > 0) return;

    uploadingRef.current = true;
    stopGuidanceLoop();
    setCapturing(false);
    capturingRef.current = false;
    setUploading(true);
    setGuidance(null);
    setSweepLiveBucket(null);

    const uploadBucketByPose: Record<PoseBucket, CapturedFrame["step"]> = {
      frontal: "frontal",
      left_34: "left_34",
      left: "left",
      right_34: "right_34",
      right: "right",
      up: "vertical",
      down: "down",
    };

    const frames = (await Promise.all(SWEEP_BUCKET_ORDER.map(async (bucket): Promise<CapturedFrame | null> => {
      const canvas = sweepCanvasesRef.current[bucket];
      const metadata = sweepMetadataRef.current[bucket];
      if (!canvas || !metadata) return null;

      let blob: Blob;
      let processingBlob: Blob;
      try {
        [blob, processingBlob] = await Promise.all([
          jpegBlobFromCanvas(canvas, ENROLLMENT_JPEG_QUALITY),
          enrollmentProcessingDerivative(canvas),
        ]);
      } catch {
        return null;
      }
      return {
        blob,
        processingBlob,
        step: uploadBucketByPose[bucket],
        timestampMs: sweepTimestampMsRef.current[bucket] ?? Math.max(0, Date.now() - startedAtRef.current),
        guidance: { ...metadata, poseBucket: bucket },
      };
    }))).filter((frame): frame is CapturedFrame => frame !== null);

    framesRef.current = frames;

    if (frames.length !== TARGET_FRAME_COUNT) {
      setUploadProgress({
        phase: "failed",
        message: "Couldn't prepare captured photos",
        current: sweepCapturedBuckets.length,
        total: TARGET_FRAME_COUNT,
      });
      setError("We couldn't prepare all captured photos for saving. Please retry saving.");
      setUploading(false);
      uploadingRef.current = false;
      return;
    }
    setAcceptedFrameCount(TARGET_FRAME_COUNT);

    const label = studentId.trim();
    if (!label) {
      setError("Enter your student ID before uploading.");
      setUploading(false);
      uploadingRef.current = false;
      return;
    }

    if (storageMode === "convex-r2") {
      if (!uploadFramesOverride) {
        setError("Convex/R2 upload mode is not ready.");
        setUploading(false);
        uploadingRef.current = false;
        return;
      }
      try {
        await uploadFramesOverride(frames, label, setSession, setUploadProgress);
      } catch (exc) {
        setUploadProgress({
          phase: "failed",
          message: "Upload failed",
          current: uploadProgress.current,
          total: TARGET_FRAME_COUNT,
          detail: exc instanceof Error ? exc.message : "Convex/R2 upload failed",
        });
        setError(exc instanceof Error ? exc.message : "Convex/R2 upload failed");
      } finally {
        setUploading(false);
        uploadingRef.current = false;
      }
      return;
    }
    await uploadFrames(frames);
  }

  async function finishCapture() {
    if (!capturing && !framesRef.current.length) return;
    const label = studentId.trim();
    if (!label) {
      setError("Enter your student ID before uploading.");
      return;
    }
    stopGuidanceLoop();
    setCapturing(false);
    capturingRef.current = false;
    uploadingRef.current = true;
    setGuidance(null);
    if (framesRef.current.length < TARGET_FRAME_COUNT) {
      uploadingRef.current = false;
      setError(`Captured ${framesRef.current.length}/${TARGET_FRAME_COUNT} required poses. Try again and hold each pose until the ring fills.`);
      return;
    }
    if (storageMode === "convex-r2") {
      if (!uploadFramesOverride) {
        uploadingRef.current = false;
        setError("Convex/R2 upload mode is not ready.");
        return;
      }
      setUploading(true);
      try {
        await uploadFramesOverride(framesRef.current, label, setSession, setUploadProgress);
      } catch (exc) {
        setUploadProgress({
          phase: "failed",
          message: "Upload failed",
          current: uploadProgress.current,
          total: uploadProgress.total || TARGET_FRAME_COUNT,
          detail: exc instanceof Error ? exc.message : "Convex/R2 upload failed",
        });
        setError(exc instanceof Error ? exc.message : "Convex/R2 upload failed");
      } finally {
        setUploading(false);
        uploadingRef.current = false;
      }
      return;
    }
    await uploadFrames(framesRef.current);
  }

  async function uploadFrames(frames: CapturedFrame[]) {
    setUploading(true);
    setError(null);
    setUploadProgress({ phase: "creating", message: "Connecting to system...", current: 0, total: frames.length });
    const label = studentId.trim();
    if (!label) {
      setUploading(false);
      uploadingRef.current = false;
      setError("Enter your student ID before uploading.");
      return;
    }
    try {
      const sessionForm = new FormData();
      sessionForm.append("label", label);
      sessionForm.append("source_name", "Student web app");
      sessionForm.append("device_label", navigator.userAgent.slice(0, 120));
      const createResponse = await fetch(`${API_BASE}/api/student-enrollment/sessions`, { method: "POST", body: sessionForm });
      const createPayload = await createResponse.json();
      if (!createResponse.ok) throw new Error("Could not prepare enrollment");
      const created = createPayload.session as StudentEnrollmentSession;
      setSession(created);
      setUploadProgress({ phase: "uploading", message: "Uploading photos...", current: 0, total: frames.length });

      const frameForm = new FormData();
      frameForm.append("challenge_timeline_json", JSON.stringify(buildTimelineFromFrames(frames)));
      frames.forEach((frame, index) => frameForm.append("frames", frame.blob, `${label}-${String(index).padStart(2, "0")}.jpg`));
      const uploadResponse = await fetch(`${API_BASE}/api/student-enrollment/sessions/${created.session_id}/frames`, {
        method: "POST",
        body: frameForm
      });
      const uploadPayload = await uploadResponse.json();
      if (!uploadResponse.ok) throw new Error("Upload failed");
      setSession(uploadPayload.session as StudentEnrollmentSession);
      setUploadProgress({ phase: "processing", message: "Photos uploaded! Processing...", current: frames.length, total: frames.length });
      void pollSession(created.session_id);
    } catch (exc) {
      setUploadProgress({
        phase: "failed",
        message: "Upload failed",
        current: uploadProgress.current,
        total: uploadProgress.total || frames.length,
        detail: exc instanceof Error ? exc.message : "Upload failed",
      });
      setError(exc instanceof Error ? exc.message : "Upload failed");
    } finally {
      setUploading(false);
      uploadingRef.current = false;
    }
  }

  async function pollSession(sessionId: string) {
    for (let attempt = 0; attempt < 90; attempt += 1) {
      const response = await fetch(`${API_BASE}/api/student-enrollment/sessions/${sessionId}`);
      if (response.ok) {
        const payload = await response.json() as { session: StudentEnrollmentSession };
        setSession(payload.session);
        if (payload.session.status === "processing") {
          setUploadProgress({ phase: "processing", message: "Processing your enrollment...", current: payload.session.accepted_count, total: payload.session.target_count });
        }
        if (payload.session.status === "completed") {
          setUploadProgress({ phase: "completed", message: "Enrollment completed successfully!", current: payload.session.saved_embedding_count, total: payload.session.target_count });
        }
        if (payload.session.status === "failed") {
          setUploadProgress({ phase: "failed", message: "Couldn't finish saving", current: payload.session.accepted_count, total: payload.session.target_count });
          setError("We couldn't finish saving this enrollment. Please retry saving.");
        }
        if (!["waiting_for_video", "processing"].includes(payload.session.status)) return;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 1000));
    }
    setUploadProgress({ phase: "failed", message: "Still waiting for processing", current: acceptedFrameCount, total: TARGET_FRAME_COUNT });
    setError("Saving is taking longer than expected. Please retry saving.");
  }

  return (
    <main className="student-shell">
      <section className={`phone-camera ${captureTone}`} ref={cameraRef}>
        <video ref={videoRef} className="student-video" muted playsInline />
        <div className="camera-scrim" />
        <div className="phone-topbar">
          <span>SmartCampus</span>
          <strong>{nameConfirmed ? studentId.trim() || "Student" : "SmartCampus ID"}</strong>
        </div>
        <div className={`capture-frame ${captureFlash ? "captured" : ""} ${ux === "sweep" ? sweepFrameGuideClass(guidance) : ""}`.trim()} aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
        </div>
        {captureFlash ? <div className="capture-flash" key={captureFlash} /> : null}
        <canvas className="tracker-overlay" aria-hidden="true" ref={overlayCanvasRef} />
        <div className={capturing ? `student-guidance active ${ux === "nose-match" ? "nose-match" : ux === "sweep" ? "sweep" : ""}` : "student-guidance idle"}>
          {capturing && guidance ? (
            <>
              {ux === "sweep" ? (
                <SweepPoseMap capturedBuckets={sweepCapturedBuckets} liveBucket={sweepLiveBucket} />
              ) : (
                <ProgressDots total={TARGET_FRAME_COUNT} completed={acceptedFrameCount} current={activeStepIndex} />
              )}
              {ux === "standard" ? <PoseMeter guidance={guidance} step={activeStep} /> : null}
            </>
          ) : null}
          {guidanceLabel.primary ? (
            <span className={(ux === "sweep" ? Boolean(guidance && sweepFrameQualityOk(guidance)) : guidance?.ok) ? "ready" : "adjust"}>
              {guidanceLabel.primary}
            </span>
          ) : null}
          {guidanceLabel.secondary ? (
            <small className="guidance-secondary">{guidanceLabel.secondary}</small>
          ) : null}
        </div>
        {!nameConfirmed ? (
          <div className="name-gate">
            <div>
              <span>Student ID</span>
              <input
                value={studentId}
                onChange={(event) => setStudentId(event.target.value)}
                placeholder="Type your ID"
                autoComplete="name"
                autoFocus
              />
              <button
                disabled={!studentId.trim()}
                onClick={() => {
                  setNameConfirmed(true);
                  setError(null);
                }}
              >
                Continue
              </button>
            </div>
          </div>
        ) : null}

        {nameConfirmed && !sweepOnboardingStarted && ux === "sweep" ? (
          <div className="sweep-onboarding">
            <div className="sweep-video-wrapper">
              <video
                ref={onboardingVideoRef}
                className="sweep-video-preview"
                src="/sweep-instructional.mp4"
                autoPlay
                muted
                playsInline
                onEnded={handleVideoEnded}
              />
              {onboardingVideoEnded && (
                <div className="sweep-video-done-overlay">
                  <div className="done-icon">✓</div>
                  <span>Ready</span>
                </div>
              )}
            </div>
            <button
              className="sweep-ready-btn"
              disabled={!cameraReady || !modelReady}
              onClick={() => {
                armCaptureFeedback();
                setSweepOnboardingStarted(true);
              }}
            >
              {!cameraReady || !modelReady ? "Loading..." : "I'm Ready"}
            </button>
          </div>
        ) : null}


        {/* Keep a saving state visible until authoritative processing completes. */}
        {((uploading && session?.status !== "completed") || (session && ["created", "uploading", "uploaded", "waiting_for_video", "processing"].includes(session.status))) && !error && (
          <div className="sweep-upload-overlay">
            <div className="upload-card">
              <UploadProgressPanel progress={uploadProgress} uploading={uploading} capturedCount={acceptedFrameCount} />
            </div>
          </div>
        )}

        {/* Infrastructure/save failures preserve completed capture state so the user can retry without repeating poses. */}
        {error && (
          <div className="sweep-error-overlay">
            <div className="error-card">
              <div className="error-icon">✕</div>
              <h2>{uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT ? "Couldn't finish saving" : "Enrollment needs attention"}</h2>
              <p>{uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT ? "Your captured poses are still here. Retry saving without repeating the sweep." : error}</p>
              <button
                onClick={() => {
                  if (uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT) {
                    setError(null);
                    setSession(null);
                    onHostedSessionRetry?.();
                    setUploadProgress({ phase: "idle", message: "", current: 0, total: TARGET_FRAME_COUNT });
                    if (ux === "sweep") void finishSweep();
                    else void finishCapture();
                    return;
                  }
                  resetEnrollmentState();
                }}
                className="error-btn"
              >
                {uploadProgress.phase === "failed" && acceptedFrameCount >= TARGET_FRAME_COUNT ? "Retry Save" : "Try Again"}
              </button>
            </div>
          </div>
        )}

        {/* Success is authoritative only after worker processing completes. */}
        {session?.status === "completed" && (
          <div className="sweep-success-overlay">
            <div className="success-card">
              <div className="success-icon">✓</div>
              <h2>Enrollment Complete</h2>
              <p>You have successfully enrolled as <strong>{studentId}</strong>.</p>
              <button onClick={resetEnrollmentState} className="success-btn">
                Done
              </button>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}

function captureGuidanceLabel(
  capturing: boolean,
  guidance: FaceGuidanceResult | null,
  step: CaptureStep,
  modelReady: boolean,
  cameraReady: boolean,
): { primary: string; secondary: string } {
  if (!capturing) {
    const status = modelReady ? "Tracker ready" : cameraReady ? "Loading tracker" : "Camera needed";
    return { primary: status, secondary: "" };
  }
  if (!guidance) return { primary: "Loading face tracker", secondary: "" };

  if (!guidance.guideOk) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    if (guidance.scale > 0 && guidance.scale < scaleRange[0]) return { primary: "Move closer", secondary: step.title };
    if (guidance.scale > scaleRange[1]) return { primary: "Step back", secondary: step.title };
  }
  return { primary: guidance.prompt, secondary: step.title };
}

function poseVisualCue(guidance: FaceGuidanceResult | null, step: CaptureStep): { symbol: string; tone: string } {
  if (guidance) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    if (guidance.scale > 0 && guidance.scale < scaleRange[0]) return { symbol: "+", tone: "closer" };
    if (guidance.scale > scaleRange[1]) return { symbol: "-", tone: "back" };
  }
  if (guidance && guidance.centerOffset > 0.22) return { symbol: "◎", tone: "center" };
  if (step.bucket === "left" || step.bucket === "left_34") return { symbol: "←", tone: "turn" };
  if (step.bucket === "right" || step.bucket === "right_34") return { symbol: "→", tone: "turn" };
  if (step.bucket === "up") return { symbol: "↑", tone: "turn" };
  return { symbol: "◎", tone: "center" };
}

function PoseMeter({ guidance, step }: { guidance: FaceGuidanceResult; step: CaptureStep }) {
  const smoothedPctRef = useRef<number | null>(null);
  const smoothedStepRef = useRef<string | null>(null);
  if (!guidance.guideOk) {
    const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
    const scaleTooSmall = guidance.scale > 0 && guidance.scale < scaleRange[0];
    const scaleTooLarge = guidance.scale > scaleRange[1];
    const distanceMarkerPct = guidance.scale > 0
      ? percentInRange(guidance.scale, [0.20, 0.76])
      : 50;
    const frameMode = !scaleTooSmall && !scaleTooLarge;
    const markerSymbol = scaleTooSmall ? "+" : scaleTooLarge ? "−" : "◎";
    const markerScore = frameMode ? 0.45 : scoreRangeFit(guidance.scale, scaleRange, 0.18);
    const markerHue = Math.round(30 + markerScore * 100);
    const markerStyle = {
      left: `${frameMode ? 50 : distanceMarkerPct}%`,
      "--marker-color": `hsl(${markerHue} 88% 58%)`,
      "--marker-glow": `hsla(${markerHue} 88% 58% / .34)`,
    } as CSSProperties;
    return (
      <div className="pose-meter horizontal framing" aria-hidden="true">
        <span className="pose-meter-track">
          {!frameMode ? (
            <i
              className="pose-meter-zone"
              style={{ left: `${percentInRange(scaleRange[0], [0.20, 0.76])}%`, width: `${percentInRange(scaleRange[1], [0.20, 0.76]) - percentInRange(scaleRange[0], [0.20, 0.76])}%` }}
            />
          ) : null}
          <b className="pose-meter-center" />
          <em className="pose-meter-marker" style={markerStyle}>{markerSymbol}</em>
        </span>
        <small className="pose-meter-label">{frameMode ? "Frame" : "Distance"}</small>
      </div>
    );
  }
  const vertical = step.bucket === "up";
  const value = vertical ? guidance.pitch : guidance.yaw;
  const target = vertical ? step.pitch : step.yaw;
  const domain: [number, number] = vertical ? [-48, 48] : [-58, 58];
  const rawMarkerPct = vertical ? 100 - percentInRange(value, domain) : percentInRange(value, domain);
  if (smoothedStepRef.current !== step.id) {
    smoothedStepRef.current = step.id;
    smoothedPctRef.current = rawMarkerPct;
  } else {
    const previous = smoothedPctRef.current ?? rawMarkerPct;
    smoothedPctRef.current = Math.abs(rawMarkerPct - previous) > 40
      ? rawMarkerPct
      : previous + (rawMarkerPct - previous) * 0.18;
  }
  const markerPct = smoothedPctRef.current ?? rawMarkerPct;
  const targetStart = vertical ? 100 - percentInRange(target[0], domain) : percentInRange(target[0], domain);
  const targetEnd = vertical ? 100 - percentInRange(target[1], domain) : percentInRange(target[1], domain);
  const inTarget = value >= target[0] && value <= target[1];
  const angleScore = scoreRangeFit(value, target, vertical ? 18 : 24);
  const scaleRange = scaleRangeForPose(guidance.yaw, guidance.pitch);
  const distanceScore = scoreRangeFit(guidance.scale, scaleRange, 0.18);
  const markerScore = Math.min(angleScore, distanceScore);
  const markerHue = Math.round(5 + markerScore * 130);
  const scaleOk = guidance.scale >= scaleRange[0] && guidance.scale <= scaleRange[1];
  const markerSymbol = !scaleOk
    ? (guidance.scale < 0.32 ? "+" : "−")
    : guidance.holdProgress > 0 ? "✓"
    : vertical
      ? (value < (target[0] + target[1]) / 2 ? "↑" : "↓")
      : (value < (target[0] + target[1]) / 2 ? "→" : "←");
  const holdProgress = guidance.holdProgress ?? 0;
  const holdCircumference = 2 * Math.PI * 15;
  const markerStyle: CSSProperties & Record<`--${string}`, string> = {
    ...(vertical ? { top: `${markerPct}%` } : { left: `${markerPct}%` }),
    "--marker-color": `hsl(${markerHue} 88% 58%)`,
    "--marker-glow": `hsla(${markerHue} 88% 58% / .38)`,
  };

  return (
    <div className={`pose-meter ${vertical ? "vertical" : "horizontal"} ${guidance.guideOk ? "guide-ok" : ""} ${guidance.guideOk && inTarget ? "matched" : ""}`} aria-hidden="true">
      <span className="pose-meter-track">
        <i
          className="pose-meter-zone"
          style={vertical
            ? { top: `${Math.min(targetStart, targetEnd)}%`, height: `${Math.abs(targetEnd - targetStart)}%` }
            : { left: `${Math.min(targetStart, targetEnd)}%`, width: `${Math.abs(targetEnd - targetStart)}%` }}
        />
        <b className="pose-meter-center" />
        <em className="pose-meter-marker" style={markerStyle}>
          {markerSymbol}
          {holdProgress > 0 && holdProgress < 1 ? (
            <svg className="hold-arc" viewBox="0 0 36 36">
              <circle
                cx="18" cy="18" r="15"
                strokeDasharray={`${holdProgress * holdCircumference} ${holdCircumference}`}
              />
            </svg>
          ) : null}
        </em>
      </span>
      <small className="pose-meter-label">{vertical ? "Tilt" : "Turn"}</small>
    </div>
  );
}

function SweepPoseMap({
  capturedBuckets,
  liveBucket,
}: {
  capturedBuckets: PoseBucket[];
  liveBucket: PoseBucket | null;
}) {
  const captured = new Set(capturedBuckets);
  const missingBuckets = SWEEP_BUCKET_ORDER.filter((bucket) => !captured.has(bucket));
  const hintBucket = missingBuckets.length === 1 ? missingBuckets[0] : null;
  return (
    <div
      className="sweep-pose-map"
      role="progressbar"
      aria-label="Enrollment pose coverage"
      aria-valuemin={0}
      aria-valuemax={TARGET_FRAME_COUNT}
      aria-valuenow={capturedBuckets.length}
    >
      {SWEEP_BUCKET_ORDER.map((bucket) => (
        <i
          key={bucket}
          data-bucket={bucket}
          className={`${captured.has(bucket) ? "done" : ""} ${liveBucket === bucket ? "live" : ""} ${hintBucket === bucket ? "hint" : ""}`.trim()}
          aria-hidden="true"
        />
      ))}
    </div>
  );
}

function ProgressDots({ total, completed, current }: { total: number; completed: number; current: number }) {
  return (
    <div className="progress-dots" aria-hidden="true">
      {Array.from({ length: total }, (_, i) => (
        <i key={i} className={i < completed ? "done" : i === current ? "active" : ""} />
      ))}
    </div>
  );
}

function percentInRange(value: number, range: [number, number]): number {
  const pct = ((value - range[0]) / (range[1] - range[0])) * 100;
  return Math.max(0, Math.min(100, pct));
}

function scoreRangeFit(value: number, range: [number, number], falloff: number): number {
  if (value >= range[0] && value <= range[1]) return 1;
  const distance = value < range[0] ? range[0] - value : value - range[1];
  return Math.max(0, Math.min(1, 1 - distance / falloff));
}

function UploadProgressPanel({
  progress,
  uploading,
  capturedCount,
}: {
  progress: UploadProgress;
  uploading: boolean;
  capturedCount: number;
}) {
  const total = progress.total || TARGET_FRAME_COUNT;
  const value = progress.phase === "idle" ? capturedCount : progress.current;
  const label = uploading ? progress.message : progress.phase === "idle" ? "Progress" : progress.message;
  return (
    <div className={`upload-progress ${progress.phase}`}>
      <div className="progress-info">
        <strong>{label}</strong>
        <span>{progress.detail ?? `${value}/${total}`}</span>
      </div>
      <div className="progress-steps">
        {Array.from({ length: total }, (_, i) => {
          const isFilled = i < value;
          const isCurrent = i === value && progress.phase !== "completed" && progress.phase !== "failed";
          return (
            <div
              key={i}
              className={`progress-step-segment ${isFilled ? "filled" : ""} ${isCurrent ? "current" : ""}`}
            />
          );
        })}
      </div>
    </div>
  );
}

function SessionMini({ session }: { session: StudentEnrollmentSession }) {
  const uploadedCount = session.frame_count || session.target_count;
  const detail =
    session.status === "uploaded"
      ? `${uploadedCount}/${session.target_count} frames uploaded · waiting for Jetson`
      : session.status === "uploading"
        ? `${uploadedCount}/${session.target_count} frames reserved`
        : `${session.accepted_count}/${session.target_count} accepted · ${session.saved_embedding_count} saved`;
  return (
    <div className={`session-mini ${session.status}`}>
      <strong>{statusLabel(session.status)}</strong>
      <span>{detail}</span>
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>;
}
