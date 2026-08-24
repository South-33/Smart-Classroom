import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

const MEDIAPIPE_TASKS_VERSION = "1.0.1";
const MEDIAPIPE_WASM_URL =
  `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_TASKS_VERSION}/wasm`;

export type PoseBucket = "frontal" | "left_34" | "right_34" | "left" | "right" | "up" | "down";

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
  emphasis?: "dust" | "anchor";
};

export type GuidePath = {
  id: string;
  points: GuidePoint[];
};

export type FaceGuidanceResult = {
  ok: boolean;
  guideOk: boolean;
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
  meshPaths: GuidePath[];
  allLandmarks: Array<{ x: number; y: number }>;
};

type FaceFrameSource = HTMLVideoElement | HTMLCanvasElement;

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

const TRACKER_DUST_LANDMARKS = [
  168, 6, 197, 195, 5, 4, 1, 2, 0, 17, 152
];

const TRACKER_LEFT_LANDMARKS = [
  70, 63, 105, 66, 107, 33, 160, 158, 133, 153, 144,
  61, 185, 40, 39, 37, 84, 181, 91, 146
];

const TRACKER_RIGHT_LANDMARKS = [
  336, 296, 334, 293, 300, 362, 385, 387, 263, 373, 380,
  267, 269, 270, 409, 291, 375, 321, 405, 314
];

const TRACKER_LEFT_OUTER_LANDMARKS = [
  234, 93, 132, 58, 172, 136, 150, 149, 176, 148
];

const TRACKER_RIGHT_OUTER_LANDMARKS = [
  377, 400, 378, 379, 365, 397, 288, 361, 323, 454
];

const TRACKER_ANCHOR_CENTER = [10, 1, 152];
const TRACKER_ANCHOR_LEFT = [33, 133];
const TRACKER_ANCHOR_RIGHT = [362, 263];
const TRACKER_ANCHOR_LEFT_OUTER = [234];
const TRACKER_ANCHOR_RIGHT_OUTER = [454];

// Subset of MediaPipe's canonical face model vertices for the visible guide paths.
// Source: google-ai-edge/mediapipe canonical_face_model.obj.
const CANONICAL_FACE_VERTICES: Record<number, [number, number, number]> = {
  0: [0, -3.4064, 5.9795], 1: [0, -1.1269, 7.4756], 2: [0, -2.089, 6.0583],
  4: [0, -0.4632, 7.5866], 5: [0, 0.3657, 7.2429], 6: [0, 2.4733, 5.7886],
  17: [0, -5.3651, 5.5354], 33: [-4.4459, 2.664, 3.1734], 37: [-0.7115, -3.3294, 5.877],
  39: [-1.4316, -3.501, 5.4962], 40: [-1.9149, -3.8031, 5.0289], 58: [-6.7197, -4.7886, -1.7454],
  61: [-2.4562, -4.3426, 4.2839], 63: [-4.9859, 4.8025, 3.752], 66: [-2.7603, 5.101, 5.016],
  70: [-5.721, 4.2546, 2.8309], 84: [-0.6996, -5.2919, 5.4483], 91: [-1.8386, -4.8287, 4.8237],
  93: [-7.5422, -1.0493, -2.4313], 97: [-0.5974, -2.0137, 5.8665], 98: [-1.4056, -1.7142, 5.2411],
  105: [-3.9866, 5.1095, 4.4663], 107: [-1.3956, 5.012, 5.316], 132: [-7.2709, -2.8909, -2.2525],
  133: [-1.8564, 2.5852, 3.7579], 136: [-5.0853, -7.1786, 0.7147], 144: [-3.6701, 2.3602, 3.6352],
  146: [-2.1961, -4.5983, 4.4798], 148: [-1.2929, -9.2959, 4.0941], 149: [-3.2107, -8.5333, 2.802],
  150: [-4.0689, -7.9931, 1.9251], 152: [0, -9.4034, 4.2645], 153: [-2.724, 2.3158, 3.7772],
  158: [-2.724, 2.9618, 3.8718], 160: [-3.6701, 2.9277, 3.7243], 168: [0, 3.271, 5.236],
  172: [-5.9405, -6.2236, -0.6315], 176: [-2.309, -8.9742, 3.6091], 181: [-1.3251, -5.1065, 5.205],
  185: [-2.2853, -4.0512, 4.5824], 195: [0, 1.0594, 6.7746], 197: [0, 1.7284, 6.3167],
  234: [-7.6642, 0.6731, -2.4359], 263: [4.4459, 2.664, 3.1734], 267: [0.7115, -3.3294, 5.877],
  269: [1.4316, -3.501, 5.4962], 270: [1.9149, -3.8031, 5.0289], 288: [6.7197, -4.7886, -1.7454],
  291: [2.4562, -4.3426, 4.2839], 293: [4.9859, 4.8025, 3.752], 296: [2.7603, 5.101, 5.016],
  300: [5.721, 4.2546, 2.8309], 314: [0.6996, -5.2919, 5.4483], 321: [1.8386, -4.8287, 4.8237],
  323: [7.5422, -1.0493, -2.4313], 326: [0.5974, -2.0137, 5.8665], 327: [1.4056, -1.7142, 5.2411],
  334: [3.9866, 5.1095, 4.4663], 336: [1.3956, 5.012, 5.316], 361: [7.2709, -2.8909, -2.2525],
  362: [1.8564, 2.5852, 3.7579], 365: [5.0853, -7.1786, 0.7147], 373: [3.6701, 2.3602, 3.6352],
  375: [2.1961, -4.5983, 4.4798], 377: [1.2929, -9.2959, 4.0941], 378: [3.2107, -8.5333, 2.802],
  379: [4.0689, -7.9931, 1.9251], 380: [2.724, 2.3158, 3.7772], 385: [2.724, 2.9618, 3.8718],
  387: [3.6701, 2.9277, 3.7243], 397: [5.9405, -6.2236, -0.6315], 400: [2.309, -8.9742, 3.6091],
  405: [1.3251, -5.1065, 5.205], 409: [2.2853, -4.0512, 4.5824], 454: [7.6642, 0.6731, -2.4359],
};

type StaticGuidePath = { id: string; points: Array<[number, number]> };

function mirrorGuide(paths: StaticGuidePath[]): StaticGuidePath[] {
  return paths.map((path) => ({
    id: path.id,
    points: path.points.map(([x, y]) => [1 - x, y]),
  }));
}

const FRONTAL_GUIDE: StaticGuidePath[] = [
  { id: "outline", points: [[0.25, 0.25], [0.2, 0.38], [0.21, 0.54], [0.27, 0.7], [0.38, 0.82], [0.5, 0.86], [0.62, 0.82], [0.73, 0.7], [0.79, 0.54], [0.8, 0.38], [0.75, 0.25]] },
  { id: "left-brow", points: [[0.27, 0.28], [0.36, 0.25], [0.45, 0.27]] },
  { id: "right-brow", points: [[0.55, 0.27], [0.64, 0.25], [0.73, 0.28]] },
  { id: "left-eye", points: [[0.3, 0.38], [0.37, 0.35], [0.44, 0.38], [0.37, 0.41], [0.3, 0.38]] },
  { id: "right-eye", points: [[0.56, 0.38], [0.63, 0.35], [0.7, 0.38], [0.63, 0.41], [0.56, 0.38]] },
  { id: "nose", points: [[0.5, 0.37], [0.48, 0.5], [0.46, 0.59], [0.5, 0.62], [0.54, 0.59]] },
  { id: "mouth", points: [[0.37, 0.7], [0.45, 0.67], [0.55, 0.67], [0.63, 0.7], [0.55, 0.74], [0.45, 0.74], [0.37, 0.7]] },
];

const LEFT_GUIDE: StaticGuidePath[] = [
  { id: "profile", points: [[0.59, 0.22], [0.49, 0.25], [0.4, 0.35], [0.36, 0.5], [0.39, 0.64], [0.47, 0.78], [0.58, 0.85], [0.7, 0.8], [0.78, 0.68], [0.83, 0.53], [0.82, 0.37], [0.75, 0.27], [0.66, 0.23], [0.59, 0.22]] },
  { id: "brow", points: [[0.39, 0.31], [0.49, 0.27], [0.6, 0.3]] },
  { id: "eye-near", points: [[0.42, 0.39], [0.5, 0.36], [0.59, 0.39], [0.5, 0.42], [0.42, 0.39]] },
  { id: "eye-far", points: [[0.66, 0.39], [0.71, 0.37], [0.76, 0.39], [0.71, 0.41], [0.66, 0.39]] },
  { id: "nose", points: [[0.56, 0.38], [0.5, 0.51], [0.41, 0.55], [0.49, 0.58], [0.57, 0.56]] },
  { id: "mouth", points: [[0.44, 0.68], [0.53, 0.65], [0.64, 0.67], [0.56, 0.72], [0.47, 0.71], [0.44, 0.68]] },
];

const UP_GUIDE: StaticGuidePath[] = [
  { id: "outline", points: [[0.24, 0.29], [0.2, 0.44], [0.24, 0.62], [0.34, 0.77], [0.5, 0.85], [0.66, 0.77], [0.76, 0.62], [0.8, 0.44], [0.76, 0.29]] },
  { id: "brows", points: [[0.28, 0.29], [0.39, 0.26], [0.5, 0.28], [0.61, 0.26], [0.72, 0.29]] },
  { id: "eyes", points: [[0.31, 0.39], [0.39, 0.37], [0.47, 0.39], [0.53, 0.39], [0.61, 0.37], [0.69, 0.39]] },
  { id: "nose", points: [[0.5, 0.38], [0.43, 0.55], [0.5, 0.61], [0.57, 0.55], [0.5, 0.38]] },
  { id: "mouth", points: [[0.36, 0.7], [0.45, 0.67], [0.55, 0.67], [0.64, 0.7], [0.55, 0.75], [0.45, 0.75], [0.36, 0.7]] },
];

const POSE_GUIDE_PATHS: Record<PoseBucket, StaticGuidePath[]> = {
  frontal: FRONTAL_GUIDE,
  left_34: LEFT_GUIDE,
  right_34: mirrorGuide(LEFT_GUIDE),
  left: LEFT_GUIDE,
  right: mirrorGuide(LEFT_GUIDE),
  up: UP_GUIDE,
  down: UP_GUIDE,
};

const POSE_TARGETS: PoseTarget[] = [
  { bucket: "frontal", title: "Look straight", instruction: "Face the guide and hold still", yaw: [-12, 12], pitch: [-14, 14], roll: [-10, 10] },
  { bucket: "left_34", title: "Turn partly left", instruction: "Match a three-quarter left turn", yaw: [-30, -20], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "right_34", title: "Turn partly right", instruction: "Match a three-quarter right turn", yaw: [20, 30], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "left", title: "Turn left", instruction: "Use a deeper left turn", yaw: [-58, -38], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "right", title: "Turn right", instruction: "Use a deeper right turn", yaw: [38, 58], pitch: [-16, 16], roll: [-12, 12] },
  { bucket: "up", title: "Lift chin", instruction: "Keep eyes visible while lifting slightly", yaw: [-16, 16], pitch: [16, 28], roll: [-12, 12] },
  { bucket: "down", title: "Lower chin slightly", instruction: "Use a small, comfortable chin drop", yaw: [-16, 16], pitch: [-20, -14], roll: [-12, 12] },
];

const HOLD_MS = 700;
const STABILITY_THRESHOLD = 0.007;
const HARD_SIDE_STABILITY_THRESHOLD = 0.014;
const TARGET_CENTER = { x: 0.5, y: 0.5 };
const TARGET_CENTER_TOLERANCE = 0.22;
const TARGET_FACE_SCALE: [number, number] = [0.32, 0.58];

let landmarkerPromise: Promise<FaceLandmarker> | null = null;

export function getPoseTargets(): PoseTarget[] {
  return POSE_TARGETS;
}

export function getHoldMs(): number {
  return HOLD_MS;
}

export function getFaceTessellation(): Array<{ start: number; end: number }> {
  return FaceLandmarker.FACE_LANDMARKS_TESSELATION;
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

export function makeTargetPoints(target: PoseTarget): GuidePoint[] {
  return makeTargetPaths(target).flatMap((path) => path.points);
}

export function makeTargetPaths(target: PoseTarget): GuidePath[] {
  const paths = POSE_GUIDE_PATHS[target.bucket] ?? POSE_GUIDE_PATHS.frontal;
  return paths.map((path) => ({
    id: path.id,
    points: path.points.map(([x, y]) => ({ x, y, kind: "target" })),
  }));
}

export function analyzeFaceFrame(
  landmarker: FaceLandmarker,
  frame: FaceFrameSource,
  target: PoseTarget,
  previousLandmarks: Landmark[] | null,
  stableSince: number | null,
  now: number
): { result: FaceGuidanceResult; landmarks: Landmark[] | null; stableSince: number | null } {
  const detection = landmarker.detectForVideo(frame, now);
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
  const quality = computeFaceQuality(frame, landmarks);
  const livePaths = landmarkPaths(landmarks);
  const meshPaths = livePaths;
  const livePoints = trackerPoints(landmarks, yaw);
  const allLandmarks = landmarks.map((pt) => ({ x: 1 - pt.x, y: pt.y }));
  const faceBounds = faceBoundingBox(landmarks);
  const scale = faceBounds.height;
  const faceCenter = faceBounds.center;
  const centerOffset = Math.hypot(faceCenter.x - TARGET_CENTER.x, faceCenter.y - TARGET_CENTER.y);
  const poseOk = inRange(yaw, target.yaw) && inRange(pitch, target.pitch) && inRange(roll, target.roll);
  const centerOk = centerOffset < TARGET_CENTER_TOLERANCE;
  const scaleRange = scaleRangeForPose(yaw, pitch);
  const scaleOk = scale >= scaleRange[0] && scale <= scaleRange[1];
  const guideOk = centerOk && scaleOk;
  const lightOk = quality.brightnessMean >= 65 && quality.brightnessMean <= 215 && quality.brightnessStd >= 18;
  const blurOk = quality.blurScore >= 28;

  const stability = previousLandmarks ? landmarkRmse(landmarks, previousLandmarks) : 999;
  const stable = stability < stabilityThresholdForTarget(target);
  const readyToHold = poseOk && guideOk && lightOk && blurOk;
  const nextStableSince = (stable && readyToHold) ? stableSince ?? now : null;
  const holdProgress = nextStableSince ? Math.min(1, (now - nextStableSince) / HOLD_MS) : 0;

  const ok = readyToHold && holdProgress >= 1;
  const prompt = guidancePrompt({ poseOk, centerOk, scaleOk, lightOk, blurOk, stable, quality, scale, yaw, pitch, target });

  return {
    landmarks,
    stableSince: nextStableSince,
    result: {
      ok,
      guideOk,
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
      livePaths: [],
      targetPaths,
      meshPaths,
      allLandmarks,
    },
  };
}

function emptyGuidance(target: PoseTarget, targetPoints: GuidePoint[], targetPaths: GuidePath[], faceCount: number, prompt: string): FaceGuidanceResult {
  return {
    ok: false,
    guideOk: false,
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
    meshPaths: [],
    allLandmarks: [],
  };
}

function landmarkPaths(landmarks: Landmark[]): GuidePath[] {
  return FACE_WIREFRAME.map((path) => ({
    id: path.id,
    points: path.indices
      .map((index) => landmarks[index])
      .filter(Boolean)
      .map((point) => ({ x: 1 - point.x, y: point.y, kind: "live" as const })),
  })).filter((path) => path.points.length > 1);
}

function trackerPoints(landmarks: Landmark[], yaw: number): GuidePoint[] {
  const showLeftOuter = yaw < 34;
  const showRightOuter = yaw > -34;
  const dustIndices = [
    ...TRACKER_DUST_LANDMARKS,
    ...TRACKER_LEFT_LANDMARKS,
    ...TRACKER_RIGHT_LANDMARKS,
    ...(showLeftOuter ? TRACKER_LEFT_OUTER_LANDMARKS : []),
    ...(showRightOuter ? TRACKER_RIGHT_OUTER_LANDMARKS : []),
  ];
  const anchorIndices = [
    ...TRACKER_ANCHOR_CENTER,
    ...TRACKER_ANCHOR_LEFT,
    ...TRACKER_ANCHOR_RIGHT,
    ...(showLeftOuter ? TRACKER_ANCHOR_LEFT_OUTER : []),
    ...(showRightOuter ? TRACKER_ANCHOR_RIGHT_OUTER : []),
  ];
  const dust = dustIndices
    .map((index) => landmarks[index])
    .filter(Boolean)
    .map((point) => ({ x: 1 - point.x, y: point.y, kind: "live" as const, emphasis: "dust" as const }));
  const anchors = anchorIndices
    .map((index) => landmarks[index])
    .filter(Boolean)
    .map((point) => ({ x: 1 - point.x, y: point.y, kind: "live" as const, emphasis: "anchor" as const }));
  return [...dust, ...anchors];
}

function faceBoundingBox(landmarks: Landmark[]): { center: { x: number; y: number }; width: number; height: number } {
  const xs = landmarks.map((point) => 1 - point.x);
  const ys = landmarks.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  return {
    center: {
      x: (minX + maxX) / 2,
      y: (minY + maxY) / 2,
    },
    width: maxX - minX,
    height: maxY - minY,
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

const qualityCanvas = document.createElement("canvas");
qualityCanvas.width = 180;
qualityCanvas.height = 180;
const qualityCtx = qualityCanvas.getContext("2d", { willReadFrequently: true });

function frameSize(frame: FaceFrameSource): { width: number; height: number } {
  return frame instanceof HTMLVideoElement
    ? { width: frame.videoWidth, height: frame.videoHeight }
    : { width: frame.width, height: frame.height };
}

function computeFaceQuality(frame: FaceFrameSource, landmarks: Landmark[]): FaceQuality {
  if (!qualityCtx) return { brightnessMean: 0, brightnessStd: 0, blurScore: 0 };
  const width = 180;
  const height = 180;

  const xs = landmarks.map((point) => point.x);
  const ys = landmarks.map((point) => point.y);
  const minX = clamp(Math.min(...xs) - 0.12, 0, 1);
  const maxX = clamp(Math.max(...xs) + 0.12, 0, 1);
  const minY = clamp(Math.min(...ys) - 0.12, 0, 1);
  const maxY = clamp(Math.max(...ys) + 0.12, 0, 1);
  const source = frameSize(frame);
  const sx = minX * source.width;
  const sy = minY * source.height;
  const sw = Math.max(1, (maxX - minX) * source.width);
  const sh = Math.max(1, (maxY - minY) * source.height);
  qualityCtx.drawImage(frame, sx, sy, sw, sh, 0, 0, width, height);

  const { data } = qualityCtx.getImageData(0, 0, width, height);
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
  if (!input.scaleOk) {
    const scaleRange = scaleRangeForPose(input.yaw, input.pitch);
    return input.scale < scaleRange[0] ? "Move closer." : "Move back.";
  }
  if (!input.centerOk) return "Move your face into the guide.";
  if (!input.poseOk) {
    if (input.target.bucket === "left" || input.target.bucket === "left_34") {
      if (input.yaw > input.target.yaw[1]) return "Turn farther left.";
      if (input.yaw < input.target.yaw[0]) return "Turn slightly back.";
    }
    if (input.target.bucket === "right" || input.target.bucket === "right_34") {
      if (input.yaw < input.target.yaw[0]) return "Turn farther right.";
      if (input.yaw > input.target.yaw[1]) return "Turn slightly back.";
    }
    if (input.target.bucket === "up") {
      if (input.pitch < input.target.pitch[0]) return "Lift your chin slightly.";
      if (input.pitch > input.target.pitch[1]) return "Lower slightly.";
    }
    if (input.target.bucket === "down") {
      if (input.pitch > input.target.pitch[1]) return "Lower your chin slightly.";
      if (input.pitch < input.target.pitch[0]) return "Lift slightly.";
    }
    return "Look straight ahead.";
  }
  if (!input.stable) return "Hold still.";
  return "Locked. Keep holding.";
}

function inRange(value: number, range: [number, number]): boolean {
  return value >= range[0] && value <= range[1];
}

export function scaleRangeForPose(yaw: number, pitch: number): [number, number] {
  const yawAllowance = Math.min(Math.abs(yaw) / 58, 1);
  const pitchAllowance = Math.min(Math.abs(pitch) / 36, 1);
  return [
    TARGET_FACE_SCALE[0] - yawAllowance * 0.08 - pitchAllowance * 0.09,
    TARGET_FACE_SCALE[1] + yawAllowance * 0.10 + pitchAllowance * 0.035,
  ];
}

function isHardSideTarget(target: PoseTarget): boolean {
  return target.bucket === "left" || target.bucket === "right";
}

function stabilityThresholdForTarget(target: PoseTarget): number {
  return isHardSideTarget(target) ? HARD_SIDE_STABILITY_THRESHOLD : STABILITY_THRESHOLD;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
