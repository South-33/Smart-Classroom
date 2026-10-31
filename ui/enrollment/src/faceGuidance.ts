import type { FaceLandmarker, FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { FACE_ASSETS } from "./faceAssets";

type Delegate = "GPU" | "CPU";

export type FaceLandmark = { x: number; y: number; z?: number };
export type FaceGuidanceResult = {
  yaw: number; pitch: number; roll: number;
  faceCount: number; scale: number; centerOffset: number;
  darkRatio: number; brightRatio: number; blurScore: number;
  bounds: { minX: number; maxX: number; minY: number; maxY: number };
};
const lightCanvas = document.createElement("canvas");
lightCanvas.width = 32;
lightCanvas.height = 24;
const lightCtx = lightCanvas.getContext("2d", { willReadFrequently: true });

async function createLandmarker(
  Landmarker: typeof import("@mediapipe/tasks-vision")["FaceLandmarker"],
  vision: Awaited<ReturnType<typeof import("@mediapipe/tasks-vision")["FilesetResolver"]["forVisionTasks"]>>,
  delegate: Delegate,
): Promise<FaceLandmarker> {
  return Landmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: FACE_ASSETS.model, delegate },
    runningMode: "VIDEO",
    numFaces: 2,
    outputFaceBlendshapes: false,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minFacePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

export async function loadFaceLandmarker(): Promise<{ landmarker: FaceLandmarker; delegate: Delegate }> {
  const { FaceLandmarker: Landmarker, FilesetResolver } = await import("@mediapipe/tasks-vision");
  const vision = await FilesetResolver.forVisionTasks(FACE_ASSETS.wasm);
  const initialized = async (delegate: Delegate) => {
    const landmarker = await createLandmarker(Landmarker, vision, delegate);
    const warm = document.createElement("canvas");
    warm.width = warm.height = 256;
    try { landmarker.detectForVideo(warm, 1); }
    catch (cause) { landmarker.close(); throw cause; }
    return { landmarker, delegate };
  };
  // WebKit on iPhone pays a large WebGL startup cost, while its CPU path still
  // sustains camera-rate face tracking. Keep the mobile path fast and simple.
  if (/(iPhone|iPad|iPod)/.test(navigator.userAgent)) return initialized("CPU");
  try {
    return await initialized("GPU");
  } catch {
    return initialized("CPU");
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
  if (!lightCtx) return { darkRatio: 1, brightRatio: 1 };
  // Meter the face. A bright wall must not hide an underexposed student.
  lightCtx.drawImage(frame, bounds.minX * frame.width, bounds.minY * frame.height,
    (bounds.maxX - bounds.minX) * frame.width, (bounds.maxY - bounds.minY) * frame.height, 0, 0, 32, 24);
  const data = lightCtx.getImageData(0, 0, 32, 24).data;
  let dark = 0, bright = 0;
  for (let i = 0; i < data.length; i += 4) {
    const y = data[i] * .299 + data[i + 1] * .587 + data[i + 2] * .114;
    if (y <= 25) dark++;
    if (y >= 235) bright++;
  }
  return {
    darkRatio: dark / 768,
    brightRatio: bright / 768,
  };
}

export function analyzeFaceDetection(
  detected: FaceLandmarkerResult,
  frame: HTMLCanvasElement,
): { result: FaceGuidanceResult; landmarks: FaceLandmark[] | null } {
  if (detected.faceLandmarks.length !== 1) {
    return {
      landmarks: null,
      result: {
        yaw: 0, pitch: 0, roll: 0, faceCount: detected.faceLandmarks.length,
        scale: 0, centerOffset: 1, darkRatio: 1, brightRatio: 1, blurScore: 0,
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
  return {
    landmarks,
    result: {
      ...angles(detected.facialTransformationMatrixes?.[0]),
      faceCount: 1,
      bounds: { minX, maxX, minY, maxY },
      scale: maxY - minY,
      centerOffset: Math.hypot(0.5 - (minX + maxX) / 2, 0.5 - (minY + maxY) / 2),
      ...lighting(frame, { minX, maxX, minY, maxY }),
      blurScore: 0, // Full-resolution candidate-only gate owns sharpness.
    },
  };
}
