import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const MEDIAPIPE_TASKS_VERSION = "1.0.1";
const MEDIAPIPE_WASM_URL =
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_TASKS_VERSION}/wasm`;

export type PoseBucket = "frontal" | "left_34" | "right_34" | "left" | "right" | "up" | "down";

export type PoseTarget = {
  bucket: PoseBucket;
  yaw: [number, number];
  pitch: [number, number];
  roll: [number, number];
};

type GuidePoint = {
  x: number;
  y: number;
  emphasis?: "dust" | "anchor";
};


export type FaceGuidanceResult = {
  guideOk: boolean;
  poseBucket: PoseBucket;
  yaw: number;
  pitch: number;
  roll: number;
  centerOffset: number;
  scale: number;
  brightnessMean: number;
  brightnessStd: number;
  blurScore: number;
  stability: number;
  faceCount: number;
  livePoints: GuidePoint[];
};

type FaceFrameSource = HTMLVideoElement | HTMLCanvasElement;

type Landmark = { x: number; y: number; z?: number };
type FaceQuality = {
  brightnessMean: number;
  brightnessStd: number;
  blurScore: number;
};
type LandmarkBounds = { minX: number; maxX: number; minY: number; maxY: number };

const STABILITY_LANDMARKS = [
  10, 152, 234, 454, 1, 4, 33, 133, 362, 263, 61, 291, 13, 14, 199, 164
];

const TRACKER_DUST_LANDMARKS = [
  168, 6, 197, 195, 5, 4, 2, 0, 17
];

const TRACKER_LEFT_LANDMARKS = [
  70, 63, 105, 66, 107, 160, 158, 153, 144,
  61, 185, 40, 39, 37, 84, 181, 91, 146
];

const TRACKER_RIGHT_LANDMARKS = [
  336, 296, 334, 293, 300, 385, 387, 373, 380,
  267, 269, 270, 409, 291, 375, 321, 405, 314
];

const TRACKER_LEFT_OUTER_LANDMARKS = [
  93, 132, 58, 172, 136, 150, 149, 176, 148
];

const TRACKER_RIGHT_OUTER_LANDMARKS = [
  377, 400, 378, 379, 365, 397, 288, 361, 323
];

const TRACKER_ANCHOR_CENTER = [10, 1, 152];
const TRACKER_ANCHOR_LEFT = [33, 133];
const TRACKER_ANCHOR_RIGHT = [362, 263];
const TRACKER_ANCHOR_LEFT_OUTER = [234];
const TRACKER_ANCHOR_RIGHT_OUTER = [454];

const POSE_TARGETS: PoseTarget[] = [
  { bucket: "frontal", yaw: [-12, 12], pitch: [-14, 14], roll: [-10, 10] },
  { bucket: "left_34", yaw: [-30, -14], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "right_34", yaw: [14, 30], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "left", yaw: [-58, -38], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "right", yaw: [38, 58], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "up", yaw: [-16, 16], pitch: [16, 28], roll: [-12, 12] },
  { bucket: "down", yaw: [-16, 16], pitch: [-20, -14], roll: [-12, 12] },
];

const TARGET_CENTER = { x: 0.5, y: 0.5 };
const TARGET_CENTER_TOLERANCE = 0.22;
const TARGET_FACE_SCALE: [number, number] = [0.32, 0.58];

let landmarkerPromise: Promise<FaceLandmarker> | null = null;

export function getPoseTargets(): PoseTarget[] {
  return POSE_TARGETS;
}

export async function loadFaceLandmarker(): Promise<FaceLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(
        MEDIAPIPE_WASM_URL
      );
      return await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 2,
        outputFaceBlendshapes: false,
        outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    })();
  }
  try {
    return await landmarkerPromise;
  } catch (cause) {
    // A transient CDN/WASM failure must not poison every later retry.
    landmarkerPromise = null;
    throw cause;
  }
}

export function analyzeFaceFrame(
  landmarker: FaceLandmarker,
  frame: FaceFrameSource,
  previousLandmarks: Landmark[] | null,
  now: number,
): { result: FaceGuidanceResult; landmarks: Landmark[] | null } {
  const detection = landmarker.detectForVideo(frame, now);
  const faceCount = detection.faceLandmarks.length;
  if (faceCount !== 1) {
    return { landmarks: null, result: emptyGuidance(faceCount) };
  }

  const landmarks = detection.faceLandmarks[0] as Landmark[];
  const matrix = detection.facialTransformationMatrixes?.[0];
  const { yaw, pitch, roll } = extractEulerAngles(matrix);
  const bounds = landmarkBounds(landmarks);
  const quality = computeFaceQuality(frame, bounds);
  const scale = bounds.maxY - bounds.minY;
  const centerOffset = Math.hypot(
    1 - (bounds.minX + bounds.maxX) / 2 - TARGET_CENTER.x,
    (bounds.minY + bounds.maxY) / 2 - TARGET_CENTER.y,
  );
  const scaleRange = scaleRangeForPose(yaw, pitch);
  const guideOk = centerOffset < TARGET_CENTER_TOLERANCE
    && scale >= scaleRange[0]
    && scale <= scaleRange[1];
  const stability = previousLandmarks ? landmarkRmse(landmarks, previousLandmarks) : 999;

  return {
    landmarks,
    result: {
      guideOk,
      // Captured frames replace this with the selected sweep bucket before upload.
      poseBucket: "frontal",
      yaw,
      pitch,
      roll,
      centerOffset,
      scale,
      brightnessMean: quality.brightnessMean,
      brightnessStd: quality.brightnessStd,
      blurScore: quality.blurScore,
      stability,
      faceCount,
      livePoints: trackerPoints(landmarks, yaw),
    },
  };
}

function emptyGuidance(faceCount: number): FaceGuidanceResult {
  return {
    guideOk: false,
    poseBucket: "frontal",
    yaw: 0,
    pitch: 0,
    roll: 0,
    centerOffset: 1,
    scale: 0,
    brightnessMean: 0,
    brightnessStd: 0,
    blurScore: 0,
    stability: 999,
    faceCount,
    livePoints: [],
  };
}

function trackerPoints(landmarks: Landmark[], yaw: number): GuidePoint[] {
  const points: GuidePoint[] = [];
  const add = (indices: number[], emphasis: "dust" | "anchor") => {
    for (const index of indices) {
      const point = landmarks[index];
      if (point) points.push({ x: 1 - point.x, y: point.y, emphasis });
    }
  };
  add(TRACKER_DUST_LANDMARKS, "dust");
  add(TRACKER_LEFT_LANDMARKS, "dust");
  add(TRACKER_RIGHT_LANDMARKS, "dust");
  if (yaw < 34) add(TRACKER_LEFT_OUTER_LANDMARKS, "dust");
  if (yaw > -34) add(TRACKER_RIGHT_OUTER_LANDMARKS, "dust");
  add(TRACKER_ANCHOR_CENTER, "anchor");
  add(TRACKER_ANCHOR_LEFT, "anchor");
  add(TRACKER_ANCHOR_RIGHT, "anchor");
  if (yaw < 34) add(TRACKER_ANCHOR_LEFT_OUTER, "anchor");
  if (yaw > -34) add(TRACKER_ANCHOR_RIGHT_OUTER, "anchor");
  return points;
}

function landmarkBounds(landmarks: Landmark[]): LandmarkBounds {
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (const point of landmarks) {
    if (point.x < minX) minX = point.x;
    if (point.x > maxX) maxX = point.x;
    if (point.y < minY) minY = point.y;
    if (point.y > maxY) maxY = point.y;
  }
  return { minX, maxX, minY, maxY };
}

function extractEulerAngles(matrix: unknown): { yaw: number; pitch: number; roll: number } {
  const data = Array.isArray(matrix)
    ? matrix
    : matrix && typeof matrix === "object" && "data" in matrix
      ? Array.from((matrix as { data: Iterable<number> }).data)
      : null;
  if (!data || data.length < 11) return { yaw: 0, pitch: 0, roll: 0 };
  const r00 = data[0], r20 = data[2];
  const r01 = data[4], r11 = data[5], r21 = data[6];
  const r02 = data[8], r22 = data[10];
  const pitch = Math.asin(clamp(-r21, -1, 1));
  let yaw: number;
  let roll: number;
  if (Math.abs(r21) < 0.999) {
    yaw = Math.atan2(r20, r22);
    roll = Math.atan2(r01, r11);
  } else {
    yaw = Math.atan2(-r02, r00);
    roll = 0;
  }
  return {
    yaw: yaw * 180 / Math.PI,
    pitch: pitch * 180 / Math.PI,
    roll: roll * 180 / Math.PI,
  };
}

const QUALITY_SIZE = 180;
const qualityCanvas = document.createElement("canvas");
qualityCanvas.width = QUALITY_SIZE;
qualityCanvas.height = QUALITY_SIZE;
const qualityCtx = qualityCanvas.getContext("2d", { willReadFrequently: true });
const qualityLuminance = new Float32Array(QUALITY_SIZE * QUALITY_SIZE);

function frameSize(frame: FaceFrameSource): { width: number; height: number } {
  return frame instanceof HTMLVideoElement
    ? { width: frame.videoWidth, height: frame.videoHeight }
    : { width: frame.width, height: frame.height };
}

function computeFaceQuality(frame: FaceFrameSource, bounds: LandmarkBounds): FaceQuality {
  if (!qualityCtx) return { brightnessMean: 0, brightnessStd: 0, blurScore: 0 };
  const width = QUALITY_SIZE;
  const height = QUALITY_SIZE;
  const minX = clamp(bounds.minX - 0.12, 0, 1);
  const maxX = clamp(bounds.maxX + 0.12, 0, 1);
  const minY = clamp(bounds.minY - 0.12, 0, 1);
  const maxY = clamp(bounds.maxY + 0.12, 0, 1);
  const source = frameSize(frame);
  const sx = minX * source.width;
  const sy = minY * source.height;
  const sw = Math.max(1, (maxX - minX) * source.width);
  const sh = Math.max(1, (maxY - minY) * source.height);
  qualityCtx.drawImage(frame, sx, sy, sw, sh, 0, 0, width, height);

  const { data } = qualityCtx.getImageData(0, 0, width, height);
  const luminance = qualityLuminance;
  let total = 0;
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    const y = data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
    luminance[p] = y;
    total += y;
  }
  const mean = total / luminance.length;
  let variance = 0;
  for (const value of luminance) variance += (value - mean) ** 2;
  const std = Math.sqrt(variance / luminance.length);
  let lapTotal = 0;
  let lapSqTotal = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const i = y * width + x;
      const lap = -4 * luminance[i] + luminance[i - 1] + luminance[i + 1] + luminance[i - width] + luminance[i + width];
      lapTotal += lap;
      lapSqTotal += lap * lap;
      count += 1;
    }
  }
  const lapMean = lapTotal / count;
  const blurScore = lapSqTotal / count - lapMean * lapMean;
  return {
    brightnessMean: Math.round(mean),
    brightnessStd: Math.round(std),
    blurScore: Math.round(blurScore),
  };
}

function landmarkRmse(current: Landmark[], previous: Landmark[]): number {
  let total = 0;
  let count = 0;
  for (const index of STABILITY_LANDMARKS) {
    const a = current[index];
    const b = previous[index];
    if (!a || !b) continue;
    total += (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
    count += 1;
  }
  return count ? Math.sqrt(total / count) : 999;
}

export function scaleRangeForPose(yaw: number, pitch: number): [number, number] {
  const yawAllowance = Math.min(Math.abs(yaw) / 58, 1);
  const pitchAllowance = Math.min(Math.abs(pitch) / 36, 1);
  return [
    TARGET_FACE_SCALE[0] - yawAllowance * 0.08 - pitchAllowance * 0.09,
    TARGET_FACE_SCALE[1] + yawAllowance * 0.10 + pitchAllowance * 0.035,
  ];
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
