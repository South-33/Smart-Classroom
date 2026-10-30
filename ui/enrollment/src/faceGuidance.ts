import { FaceLandmarker, FilesetResolver, type FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { dependencies } from "../package.json";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@" + dependencies["@mediapipe/tasks-vision"] + "/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";
export type FaceLandmark = { x: number; y: number; z?: number };
export type FaceGuidanceResult = {
  yaw: number; pitch: number; roll: number;
  faceCount: number; scale: number; centerOffset: number;
  brightnessMean: number; brightnessStd: number; blurScore: number; stability: number;
  bounds: { minX: number; maxX: number; minY: number; maxY: number };
};
const STABILITY_POINTS = [10, 152, 234, 454, 1, 4, 33, 133, 362, 263, 61, 291, 13, 14, 199, 164];
const QUALITY_SIZE = 112;
const qualityCanvas = document.createElement("canvas");
qualityCanvas.width = QUALITY_SIZE;
qualityCanvas.height = QUALITY_SIZE;
const qualityCtx = qualityCanvas.getContext("2d", { willReadFrequently: true });
const luminance = new Float32Array(QUALITY_SIZE * QUALITY_SIZE);
const lightCanvas = document.createElement("canvas");
lightCanvas.width = 32;
lightCanvas.height = 24;
const lightCtx = lightCanvas.getContext("2d", { willReadFrequently: true });
let modelPromise: Promise<FaceLandmarker> | null = null;

async function createLandmarker(delegate: "GPU" | "CPU"): Promise<FaceLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);
  return FaceLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO",
    numFaces: 2,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

export async function loadFaceLandmarker(): Promise<FaceLandmarker> {
  modelPromise ??= createLandmarker("GPU").catch(() => createLandmarker("CPU"));
  try {
    return await modelPromise;
  } catch (cause) {
    modelPromise = null;
    throw cause;
  }
}

function angles(matrix: unknown) {
  const data = matrix && typeof matrix === "object" && "data" in matrix
    ? Array.from((matrix as { data: Iterable<number> }).data) : null;
  if (!data || data.length < 11) return { yaw: 0, pitch: 0, roll: 0 };
  const r00 = data[0], r20 = data[2], r01 = data[4], r11 = data[5], r21 = data[6], r02 = data[8], r22 = data[10];
  const pitch = Math.asin(Math.max(-1, Math.min(1, -r21)));
  const yaw = Math.abs(r21) < 0.999 ? Math.atan2(r20, r22) : Math.atan2(-r02, r00);
  const roll = Math.abs(r21) < 0.999 ? Math.atan2(r01, r11) : 0;
  return { yaw: yaw * 180 / Math.PI, pitch: pitch * 180 / Math.PI, roll: roll * 180 / Math.PI };
}

function lighting(frame: HTMLCanvasElement) {
  if (!lightCtx) return { brightnessMean: 0, brightnessStd: 0 };
  lightCtx.drawImage(frame, 0, 0, 32, 24);
  const data = lightCtx.getImageData(0, 0, 32, 24).data;
  let sum = 0, squares = 0;
  for (let i = 0; i < data.length; i += 4) {
    const y = data[i] * .299 + data[i + 1] * .587 + data[i + 2] * .114;
    sum += y;
    squares += y * y;
  }
  const mean = sum / 768;
  return { brightnessMean: Math.round(mean), brightnessStd: Math.round(Math.sqrt(Math.max(0, squares / 768 - mean * mean))) };
}

function blur(frame: HTMLCanvasElement, minX: number, minY: number, maxX: number, maxY: number) {
  if (!qualityCtx) return 0;
  const left = Math.max(0, minX - 0.12);
  const top = Math.max(0, minY - 0.12);
  const right = Math.min(1, maxX + 0.12);
  const bottom = Math.min(1, maxY + 0.12);
  qualityCtx.drawImage(frame, left * frame.width, top * frame.height,
    Math.max(1, (right - left) * frame.width), Math.max(1, (bottom - top) * frame.height),
    0, 0, QUALITY_SIZE, QUALITY_SIZE);
  const data = qualityCtx.getImageData(0, 0, QUALITY_SIZE, QUALITY_SIZE).data;
  for (let p = 0, i = 0; p < luminance.length; p++, i += 4) {
    const y = data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
    luminance[p] = y;
  }
  let lapSum = 0, lapSquares = 0, count = 0;
  for (let row = 1; row < QUALITY_SIZE - 1; row++) {
    for (let col = 1; col < QUALITY_SIZE - 1; col++) {
      const i = row * QUALITY_SIZE + col;
      const lap = -4 * luminance[i] + luminance[i - 1] + luminance[i + 1]
        + luminance[i - QUALITY_SIZE] + luminance[i + QUALITY_SIZE];
      lapSum += lap; lapSquares += lap * lap; count++;
    }
  }
  const lapMean = lapSum / count;
  return Math.round(lapSquares / count - lapMean ** 2);
}

export function analyzeFaceFrame(
  landmarker: FaceLandmarker,
  frame: HTMLCanvasElement,
  previous: FaceLandmark[] | null,
  time: number,
  checkBlur = false,
): { result: FaceGuidanceResult; landmarks: FaceLandmark[] | null } {
  return analyzeFaceDetection(landmarker.detectForVideo(frame, time), frame, previous, checkBlur);
}

export function analyzeFaceDetection(
  detected: FaceLandmarkerResult,
  frame: HTMLCanvasElement,
  previous: FaceLandmark[] | null,
  checkBlur = false,
): { result: FaceGuidanceResult; landmarks: FaceLandmark[] | null } {
  if (detected.faceLandmarks.length !== 1) {
    return {
      landmarks: null,
      result: {
        yaw: 0, pitch: 0, roll: 0, faceCount: detected.faceLandmarks.length,
        scale: 0, centerOffset: 1, brightnessMean: 0,
        brightnessStd: 0, blurScore: 0, stability: 999,
        bounds: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
      },
    };
  }
  const landmarks = detected.faceLandmarks[0] as FaceLandmark[];
  let minX = 1, maxX = 0, minY = 1, maxY = 0;
  for (const point of landmarks) {
    minX = Math.min(minX, point.x);
    maxX = Math.max(maxX, point.x);
    minY = Math.min(minY, point.y);
    maxY = Math.max(maxY, point.y);
  }
  let movement = 0, count = 0;
  if (previous) {
    for (const i of STABILITY_POINTS) {
      if (!previous[i] || !landmarks[i]) continue;
      movement += (landmarks[i].x - previous[i].x) ** 2
        + (landmarks[i].y - previous[i].y) ** 2;
      count++;
    }
  }
  return {
    landmarks,
    result: {
      ...angles(detected.facialTransformationMatrixes?.[0]),
      faceCount: 1,
      bounds: { minX, maxX, minY, maxY },
      scale: maxY - minY,
      centerOffset: Math.hypot(0.5 - (minX + maxX) / 2, 0.5 - (minY + maxY) / 2),
      stability: count ? Math.sqrt(movement / count) : 999,
      ...lighting(frame),
      blurScore: checkBlur ? blur(frame, minX, minY, maxX, maxY) : 0,
    },
  };
}
