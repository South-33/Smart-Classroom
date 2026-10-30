import type { FaceLandmarker, FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import type { Delegate } from "./enrollment/trackerPolicy";
import { FACE_ASSETS } from "./faceAssets";

export type FaceLandmark = { x: number; y: number; z?: number };
export type FaceGuidanceResult = {
  yaw: number; pitch: number; roll: number;
  faceCount: number; scale: number; centerOffset: number;
  brightnessMean: number; brightnessStd: number; blurScore: number; stability: number;
  bounds: { minX: number; maxX: number; minY: number; maxY: number };
};
const STABILITY_POINTS = [10, 152, 234, 454, 1, 4, 33, 133, 362, 263, 61, 291, 13, 14, 199, 164];
const lightCanvas = document.createElement("canvas");
lightCanvas.width = 32;
lightCanvas.height = 24;
const lightCtx = lightCanvas.getContext("2d", { willReadFrequently: true });

async function createLandmarker(delegate: Delegate): Promise<{ landmarker: FaceLandmarker; renderer: string }> {
  // Worker tracking does not need another copy of the SDK on the UI thread.
  const { FaceLandmarker, FilesetResolver } = await import("@mediapipe/tasks-vision");
  const vision = await FilesetResolver.forVisionTasks(FACE_ASSETS.wasm);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 256;
  const gl = canvas.getContext("webgl2", { powerPreference: delegate === "GPU" ? "high-performance" : "default" });
  const landmarker = await FaceLandmarker.createFromOptions(vision, {
    canvas,
    baseOptions: { modelAssetPath: FACE_ASSETS.model, delegate },
    runningMode: "VIDEO",
    numFaces: 2,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  const debug = gl?.getExtension("WEBGL_debug_renderer_info");
  return { landmarker, renderer: gl ? gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : "Unknown" };
}

export async function loadFaceLandmarker(): Promise<{ landmarker: FaceLandmarker; delegate: Delegate; renderer: string }> {
  // faceTracker owns the one cached tracker. A retry needs a fresh model,
  // especially after a lost graphics context or a failed video inference.
  try {
    return { ...await createLandmarker("GPU"), delegate: "GPU" };
  } catch {
    return { ...await createLandmarker("CPU"), delegate: "CPU" };
  }
}

function angles(matrix: unknown) {
  const data = matrix && typeof matrix === "object" && "data" in matrix
    ? Array.from((matrix as { data: Iterable<number> }).data) : null;
  if (!data || data.length < 11) return { yaw: NaN, pitch: NaN, roll: NaN };
  const r00 = data[0], r20 = data[2], r01 = data[4], r11 = data[5], r21 = data[6], r02 = data[8], r22 = data[10];
  const pitch = Math.asin(Math.max(-1, Math.min(1, -r21)));
  const yaw = Math.abs(r21) < 0.999 ? Math.atan2(r20, r22) : Math.atan2(-r02, r00);
  const roll = Math.abs(r21) < 0.999 ? Math.atan2(r01, r11) : 0;
  return { yaw: yaw * 180 / Math.PI, pitch: pitch * 180 / Math.PI, roll: roll * 180 / Math.PI };
}

function lighting(frame: HTMLCanvasElement, bounds: FaceGuidanceResult["bounds"]) {
  if (!lightCtx) return { brightnessMean: 0, brightnessStd: 0 };
  // Meter the face. A bright wall must not hide an underexposed student.
  lightCtx.drawImage(frame, bounds.minX * frame.width, bounds.minY * frame.height,
    (bounds.maxX - bounds.minX) * frame.width, (bounds.maxY - bounds.minY) * frame.height, 0, 0, 32, 24);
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

export function analyzeFaceDetection(
  detected: FaceLandmarkerResult,
  frame: HTMLCanvasElement,
  previous: FaceLandmark[] | null,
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
      ...lighting(frame, { minX, maxX, minY, maxY }),
      blurScore: 0, // Full-resolution candidate-only gate owns sharpness.
    },
  };
}
