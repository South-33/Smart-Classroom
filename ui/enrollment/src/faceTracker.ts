import { analyzeFaceDetection, loadFaceLandmarker, type FaceGuidanceResult, type FaceLandmark } from "./faceGuidance";

export type FaceAnalysis = {
  result: FaceGuidanceResult;
  landmarks: FaceLandmark[] | null;
  taskMs: number;
};

export type FaceTracker = {
  readonly delegate: "GPU" | "CPU";
  analyze(frame: HTMLCanvasElement, timestamp: number): FaceAnalysis;
  close(): void;
};

let trackerPromise: Promise<FaceTracker> | null = null;
let current: FaceTracker | null = null;

async function createTracker(): Promise<FaceTracker> {
  const loaded = await loadFaceLandmarker();
  const landmarker = loaded.landmarker;
  return {
    delegate: loaded.delegate,
    close: () => landmarker.close(),
    analyze(frame, timestamp) {
      const started = performance.now();
      const detected = landmarker.detectForVideo(frame, timestamp);
      const taskMs = performance.now() - started;
      return { ...analyzeFaceDetection(detected, frame), taskMs };
    },
  };
}

export function loadFaceTracker(): Promise<FaceTracker> {
  trackerPromise ??= createTracker().then((tracker) => {
    current = tracker;
    return tracker;
  }).catch((cause) => {
    trackerPromise = null;
    throw cause;
  });
  return trackerPromise;
}

export function retryFaceTracker(): Promise<FaceTracker> {
  current?.close();
  current = null;
  trackerPromise = null;
  return loadFaceTracker();
}
