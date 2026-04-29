import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

export type PoseBucket = "frontal" | "left" | "right" | "up" | "down";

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
};

type Landmark = { x: number; y: number; z?: number };
type FaceQuality = {
  brightnessMean: number;
  brightnessStd: number;
  blurScore: number;
};

const SELECTED_LANDMARKS = [
  10, 152, 234, 454, 1, 4, 33, 133, 362, 263, 61, 291, 13, 14, 199, 164,
  70, 63, 105, 336, 296, 300, 145, 159, 386, 374
];

const POSE_TARGETS: PoseTarget[] = [
  { bucket: "frontal", title: "Look straight", instruction: "Match the dots and hold still", yaw: [-15, 15], pitch: [-15, 15], roll: [-10, 10] },
  { bucket: "left", title: "Turn left", instruction: "Move your tracker into the left guide", yaw: [-45, -20], pitch: [-18, 18], roll: [-12, 12] },
  { bucket: "right", title: "Turn right", instruction: "Move your tracker into the right guide", yaw: [20, 45], pitch: [-18, 18], roll: [-12, 12] },
  { bucket: "up", title: "Lift chin", instruction: "Raise your chin into the guide", yaw: [-18, 18], pitch: [12, 30], roll: [-12, 12] },
  { bucket: "down", title: "Lower chin", instruction: "Lower your chin into the guide", yaw: [-18, 18], pitch: [-30, -12], roll: [-12, 12] },
];

const HOLD_MS = 700;
const TARGET_CENTER = { x: 0.5, y: 0.42 };
const TARGET_SCALE = 0.22;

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
  const yawShift = target.bucket === "left" ? -0.055 : target.bucket === "right" ? 0.055 : 0;
  const pitchShift = target.bucket === "up" ? -0.048 : target.bucket === "down" ? 0.052 : 0;
  const squash = target.bucket === "left" || target.bucket === "right" ? 0.86 : 1;
  const points = [
    [0, -0.36], [-0.18, -0.22], [0.18, -0.22], [-0.31, -0.04], [0.31, -0.04],
    [-0.22, 0.08], [0.22, 0.08], [0, -0.08], [0, 0.04], [-0.12, 0.18],
    [0.12, 0.18], [0, 0.28], [-0.17, -0.08], [-0.09, -0.09], [0.09, -0.09],
    [0.17, -0.08], [-0.11, 0.12], [0.11, 0.12], [-0.24, -0.2], [0.24, -0.2],
  ];
  return points.map(([x, y]) => ({
    x: TARGET_CENTER.x + yawShift + x * TARGET_SCALE * squash,
    y: TARGET_CENTER.y + pitchShift + y * TARGET_SCALE * 1.18,
    kind: "target",
  }));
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

  if (faceCount !== 1) {
    return {
      landmarks: null,
      stableSince: null,
      result: emptyGuidance(target, targetPoints, faceCount, faceCount > 1 ? "Only one face should be visible." : "Move your face into the guide."),
    };
  }

  const landmarks = detection.faceLandmarks[0] as Landmark[];
  const matrix = detection.facialTransformationMatrixes?.[0];
  const { yaw, pitch, roll } = extractEulerAngles(matrix);
  const quality = computeFaceQuality(video, landmarks);
  const livePoints = selectedLivePoints(landmarks);
  const scale = interEyeDistance(landmarks);
  const nose = landmarks[1] ?? { x: 0.5, y: 0.5 };
  const centerOffset = Math.hypot((1 - nose.x) - TARGET_CENTER.x, nose.y - TARGET_CENTER.y);
  const stability = previousLandmarks ? landmarkRmse(landmarks, previousLandmarks) : 999;
  const stable = stability < 0.007;
  const nextStableSince = stable ? stableSince ?? now : null;
  const holdProgress = nextStableSince ? Math.min(1, (now - nextStableSince) / HOLD_MS) : 0;

  const poseOk = inRange(yaw, target.yaw) && inRange(pitch, target.pitch) && inRange(roll, target.roll);
  const centerOk = centerOffset < 0.13;
  const scaleOk = scale >= 0.16 && scale <= 0.31;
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
    },
  };
}

function emptyGuidance(target: PoseTarget, targetPoints: GuidePoint[], faceCount: number, prompt: string): FaceGuidanceResult {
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
  };
}

function selectedLivePoints(landmarks: Landmark[]): GuidePoint[] {
  return SELECTED_LANDMARKS
    .map((index) => landmarks[index])
    .filter(Boolean)
    .map((point) => ({ x: 1 - point.x, y: point.y, kind: "live" }));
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
  for (const index of SELECTED_LANDMARKS) {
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
  if (!input.scaleOk) return input.scale < 0.16 ? "Move closer." : "Move back.";
  if (!input.centerOk) return "Move your face into the guide.";
  if (!input.poseOk) {
    if (input.target.bucket === "left") return input.yaw > input.target.yaw[1] ? "Turn farther left." : "Turn slightly back.";
    if (input.target.bucket === "right") return input.yaw < input.target.yaw[0] ? "Turn farther right." : "Turn slightly back.";
    if (input.target.bucket === "up") return input.pitch < input.target.pitch[0] ? "Lift your chin." : "Lower slightly.";
    if (input.target.bucket === "down") return input.pitch > input.target.pitch[1] ? "Lower your chin." : "Lift slightly.";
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
