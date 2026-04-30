import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

export type PoseBucket = "frontal" | "left" | "right" | "leftStrong" | "rightStrong";

export type PoseTarget = {
  bucket: PoseBucket;
  title: string;
  instruction: string;
  yaw: [number, number];
  pitch: [number, number];
  roll: [number, number];
};

export type GuidePoint = {
  x: number;
  y: number;
  kind: "target" | "live";
};

export type GuidePath = {
  id: string;
  points: GuidePoint[];
};

export type FaceGuidanceResult = {
  ok: boolean;
  prompt: string;
  holdProgress: number;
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
  targetPoints: GuidePoint[];
  livePaths: GuidePath[];
  targetPaths: GuidePath[];
};

type Landmark = { x: number; y: number; z?: number };
type FaceQuality = {
  brightnessMean: number;
  brightnessStd: number;
  blurScore: number;
};

const STABILITY_LANDMARKS = [
  10, 152, 234, 454, 1, 4, 33, 133, 362, 263, 61, 291, 13, 14, 199, 164
];

const FACE_WIREFRAME = [
  { id: "left-brow", indices: [70, 63, 105, 66, 107] },
  { id: "right-brow", indices: [336, 296, 334, 293, 300] },
  { id: "left-eye", indices: [33, 160, 158, 133, 153, 144, 33] },
  { id: "right-eye", indices: [362, 385, 387, 263, 373, 380, 362] },
  { id: "nose", indices: [168, 6, 197, 195, 5, 4, 1, 2, 98, 97, 2, 327, 326] },
  { id: "mouth", indices: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61] },
  { id: "jaw", indices: [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454] },
];

const POSE_TARGETS: PoseTarget[] = [
  { bucket: "frontal", title: "Look straight", instruction: "Align the face outline and hold still", yaw: [-12, 12], pitch: [-14, 14], roll: [-10, 10] },
  { bucket: "left", title: "Turn left", instruction: "Use a gentle three-quarter turn", yaw: [-34, -16], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "right", title: "Turn right", instruction: "Use a gentle three-quarter turn", yaw: [16, 34], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "leftStrong", title: "Turn left more", instruction: "Keep both eyes mostly visible", yaw: [-48, -30], pitch: [-18, 18], roll: [-13, 13] },
  { bucket: "rightStrong", title: "Turn right more", instruction: "Keep both eyes mostly visible", yaw: [30, 48], pitch: [-18, 18], roll: [-13, 13] },
];

const HOLD_MS = 700;
const TARGET_CENTER = { x: 0.5, y: 0.42 };
const TARGET_SCALE = 0.34;

let landmarkerPromise: Promise<FaceLandmarker> | null = null;

export function getPoseTargets(): PoseTarget[] {
  return POSE_TARGETS;
}

export function getHoldMs(): number {
  return HOLD_MS;
}

export async function loadFaceLandmarker(): Promise<FaceLandmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm"
      );
      return await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 2,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    })();
  }
  return landmarkerPromise;
}

export function makeTargetPoints(target: PoseTarget): GuidePoint[] {
  return makeTargetPaths(target).flatMap((path) => path.points);
}

export function makeTargetPaths(target: PoseTarget): GuidePath[] {
  const yawShift = target.bucket === "left" ? -0.035 : target.bucket === "right" ? 0.035 : target.bucket === "leftStrong" ? -0.055 : target.bucket === "rightStrong" ? 0.055 : 0;
  const squash = target.bucket === "leftStrong" || target.bucket === "rightStrong" ? 0.68 : target.bucket === "left" || target.bucket === "right" ? 0.82 : 1;
  const side = target.bucket === "left" || target.bucket === "leftStrong" ? -1 : target.bucket === "right" || target.bucket === "rightStrong" ? 1 : 0;
  const pathSpecs = [
    { id: "left-brow", points: [[-0.3, -0.16], [-0.19, -0.19], [-0.07, -0.15]] },
    { id: "right-brow", points: [[0.07, -0.15], [0.19, -0.19], [0.3, -0.16]] },
    { id: "left-eye", points: [[-0.29, -0.05], [-0.19, -0.09], [-0.08, -0.05], [-0.19, -0.015], [-0.29, -0.05]] },
    { id: "right-eye", points: [[0.08, -0.05], [0.19, -0.09], [0.29, -0.05], [0.19, -0.015], [0.08, -0.05]] },
    { id: "nose", points: [[0, -0.14], [-0.055 + side * 0.03, 0.02], [-0.035 + side * 0.05, 0.16], [0.07 + side * 0.04, 0.13]] },
    { id: "mouth", points: [[-0.18, 0.24], [-0.07, 0.285], [0.07, 0.285], [0.18, 0.24]] },
    { id: "jaw", points: [[-0.35, -0.02], [-0.3, 0.17], [-0.19, 0.33], [-0.06, 0.43], [0.06, 0.43], [0.19, 0.33], [0.3, 0.17], [0.35, -0.02]] },
  ];
  const mapPoint = ([x, y]: number[]): GuidePoint => ({
    x: TARGET_CENTER.x + yawShift + x * TARGET_SCALE * squash,
    y: TARGET_CENTER.y + y * TARGET_SCALE * 1.08,
    kind: "target",
  });
  return pathSpecs.map((path) => ({ id: path.id, points: path.points.map(mapPoint) }));
}

export function analyzeFaceFrame(
  landmarker: FaceLandmarker,
  video: HTMLVideoElement,
  target: PoseTarget,
  previousLandmarks: Landmark[] | null,
  stableSince: number | null,
  now: number
): { result: FaceGuidanceResult; landmarks: Landmark[] | null; stableSince: number | null } {
  const detection = landmarker.detectForVideo(video, now);
  const faceCount = detection.faceLandmarks.length;
  const targetPoints = makeTargetPoints(target);
  const targetPaths = makeTargetPaths(target);

  if (faceCount !== 1) {
    return {
      landmarks: null,
      stableSince: null,
      result: emptyGuidance(target, targetPoints, targetPaths, faceCount, faceCount > 1 ? "Only one face should be visible." : "Move your face into the guide."),
    };
  }

  const landmarks = detection.faceLandmarks[0] as Landmark[];
  const matrix = detection.facialTransformationMatrixes?.[0];
  const { yaw, pitch, roll } = extractEulerAngles(matrix);
  const quality = computeFaceQuality(video, landmarks);
  const livePaths = landmarkPaths(landmarks);
  const livePoints = livePaths.flatMap((path) => path.points);
  const scale = interEyeDistance(landmarks);
  const faceCenter = faceBoundingCenter(landmarks);
  const centerOffset = Math.hypot(faceCenter.x - TARGET_CENTER.x, faceCenter.y - TARGET_CENTER.y);
  const stability = previousLandmarks ? landmarkRmse(landmarks, previousLandmarks) : 999;
  const stable = stability < 0.007;
  const nextStableSince = stable ? stableSince ?? now : null;
  const holdProgress = nextStableSince ? Math.min(1, (now - nextStableSince) / HOLD_MS) : 0;

  const poseOk = inRange(yaw, target.yaw) && inRange(pitch, target.pitch) && inRange(roll, target.roll);
  const centerOk = centerOffset < (target.bucket === "frontal" ? 0.12 : 0.16);
  const scaleOk = scale >= 0.13 && scale <= 0.33;
  const lightOk = quality.brightnessMean >= 65 && quality.brightnessMean <= 215 && quality.brightnessStd >= 18;
  const blurOk = quality.blurScore >= 28;
  const ok = poseOk && centerOk && scaleOk && lightOk && blurOk && holdProgress >= 1;
  const prompt = guidancePrompt({ poseOk, centerOk, scaleOk, lightOk, blurOk, stable, quality, scale, yaw, pitch, target });

  return {
    landmarks,
    stableSince: nextStableSince,
    result: {
      ok,
      prompt,
      holdProgress,
      poseBucket: target.bucket,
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
      livePoints,
      targetPoints,
      livePaths,
      targetPaths,
    },
  };
}

function emptyGuidance(target: PoseTarget, targetPoints: GuidePoint[], targetPaths: GuidePath[], faceCount: number, prompt: string): FaceGuidanceResult {
  return {
    ok: false,
    prompt,
    holdProgress: 0,
    poseBucket: target.bucket,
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
    targetPoints,
    livePaths: [],
    targetPaths,
  };
}

function landmarkPaths(landmarks: Landmark[]): GuidePath[] {
  return FACE_WIREFRAME.map((path) => ({
    id: path.id,
    points: path.indices
      .map((index) => landmarks[index])
      .filter(Boolean)
      .map((point) => ({ x: 1 - point.x, y: point.y, kind: "live" })),
  })).filter((path) => path.points.length > 1);
}

function faceBoundingCenter(landmarks: Landmark[]): { x: number; y: number } {
  const xs = landmarks.map((point) => 1 - point.x);
  const ys = landmarks.map((point) => point.y);
  return {
    x: (Math.min(...xs) + Math.max(...xs)) / 2,
    y: (Math.min(...ys) + Math.max(...ys)) / 2,
  };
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

function computeFaceQuality(video: HTMLVideoElement, landmarks: Landmark[]): FaceQuality {
  const canvas = document.createElement("canvas");
  const width = 180;
  const height = 180;
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return { brightnessMean: 0, brightnessStd: 0, blurScore: 0 };

  const xs = landmarks.map((point) => point.x);
  const ys = landmarks.map((point) => point.y);
  const minX = clamp(Math.min(...xs) - 0.12, 0, 1);
  const maxX = clamp(Math.max(...xs) + 0.12, 0, 1);
  const minY = clamp(Math.min(...ys) - 0.12, 0, 1);
  const maxY = clamp(Math.max(...ys) + 0.12, 0, 1);
  const sx = minX * video.videoWidth;
  const sy = minY * video.videoHeight;
  const sw = Math.max(1, (maxX - minX) * video.videoWidth);
  const sh = Math.max(1, (maxY - minY) * video.videoHeight);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, width, height);

  const { data } = ctx.getImageData(0, 0, width, height);
  const luminance = new Float32Array(width * height);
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

function interEyeDistance(landmarks: Landmark[]): number {
  const left = landmarks[33];
  const right = landmarks[263];
  if (!left || !right) return 0;
  return Math.hypot(left.x - right.x, left.y - right.y);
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

function guidancePrompt(input: {
  poseOk: boolean;
  centerOk: boolean;
  scaleOk: boolean;
  lightOk: boolean;
  blurOk: boolean;
  stable: boolean;
  quality: FaceQuality;
  scale: number;
  yaw: number;
  pitch: number;
  target: PoseTarget;
}): string {
  if (!input.lightOk) {
    if (input.quality.brightnessMean < 65) return "Move to brighter light.";
    if (input.quality.brightnessMean > 215) return "Reduce harsh light.";
    return "Face the light source.";
  }
  if (!input.blurOk) return "Hold still. The frame is soft.";
  if (!input.scaleOk) return input.scale < 0.13 ? "Move closer." : "Move back.";
  if (!input.centerOk) return "Move your face into the guide.";
  if (!input.poseOk) {
    if (input.target.bucket === "left") return input.yaw > input.target.yaw[1] ? "Turn farther left." : "Turn slightly back.";
    if (input.target.bucket === "right") return input.yaw < input.target.yaw[0] ? "Turn farther right." : "Turn slightly back.";
    if (input.target.bucket === "leftStrong") return input.yaw > input.target.yaw[1] ? "Turn left a bit more." : "Turn slightly back.";
    if (input.target.bucket === "rightStrong") return input.yaw < input.target.yaw[0] ? "Turn right a bit more." : "Turn slightly back.";
    return "Look straight ahead.";
  }
  if (!input.stable) return "Hold still.";
  return "Locked. Keep holding.";
}

function inRange(value: number, range: [number, number]): boolean {
  return value >= range[0] && value <= range[1];
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
