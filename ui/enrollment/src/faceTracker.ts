import type { FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { dependencies } from "../package.json";
import {
  analyzeFaceDetection, analyzeFaceFrame, loadFaceLandmarker,
  type FaceGuidanceResult, type FaceLandmark,
} from "./faceGuidance";

type Analysis = { result: FaceGuidanceResult; landmarks: FaceLandmark[] | null };

export type FaceTracker = {
  kind: "worker" | "main";
  analyze(frame: HTMLCanvasElement, previous: FaceLandmark[] | null, timestamp: number, checkBlur?: boolean): Promise<Analysis>;
  close?(): void;
};

let trackerPromise: Promise<FaceTracker> | null = null;
let currentTracker: FaceTracker | null = null;
let requireFallback = false;

async function createWorkerTracker(): Promise<FaceTracker> {
  if (typeof Worker === "undefined" || typeof createImageBitmap === "undefined") {
    throw new Error("Background face tracking unsupported");
  }
  const worker = new Worker(new URL("./faceWorkerClassic.js", import.meta.url));
  try {
    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("Background tracker startup timed out")), 12_000);
      worker.onmessage = (event: MessageEvent<{ type: string; error?: string }>) => {
        if (event.data.type === "ready") {
          clearTimeout(timeout);
          resolve();
        } else if (event.data.type === "error") {
          clearTimeout(timeout);
          reject(new Error(event.data.error || "Background tracker failed"));
        }
      };
      worker.onerror = (event) => {
        clearTimeout(timeout);
        reject(new Error(event.message || "Background tracker unavailable"));
      };
      worker.postMessage({ type: "init", version: dependencies["@mediapipe/tasks-vision"] });
    });
  } catch (cause) {
    worker.terminate();
    throw cause;
  }
  // One frame in flight, with an explicit timeout if a worker stalls.
  return {
    kind: "worker",
    close() { worker.terminate(); },
    async analyze(frame, previous, timestamp, checkBlur = false) {
      const bitmap = await createImageBitmap(frame);
      return new Promise<Analysis>((resolve, reject) => {
        const timeout = setTimeout(() => {
          worker.terminate();
          reject(new Error("Face tracker timed out. Try again."));
        }, 2500);
        worker.onmessage = (event: MessageEvent<{
          type: string; result?: FaceLandmarkerResult; error?: string;
        }>) => {
          clearTimeout(timeout);
          if (event.data.type === "error") {
            reject(new Error(event.data.error || "Face tracking failed"));
          } else if (event.data.type === "result" && event.data.result) {
            try {
              resolve(analyzeFaceDetection(event.data.result, frame, previous, checkBlur));
            } catch (cause) {
              reject(cause);
            }
          }
        };
        worker.onerror = (event) => {
          clearTimeout(timeout);
          reject(new Error(event.message || "Face tracking failed"));
        };
        worker.postMessage({ type: "frame", frame: bitmap, timestamp }, [bitmap]);
      });
    },
  };
}

async function mainThreadTracker(): Promise<FaceTracker> {
  const tracker = await loadFaceLandmarker();
  const warmup = document.createElement("canvas");
  warmup.width = warmup.height = 256;
  tracker.detectForVideo(warmup, 1);
  return {
    kind: "main",
    async analyze(frame, previous, timestamp, checkBlur = false) {
      return analyzeFaceFrame(tracker, frame, previous, timestamp, checkBlur);
    },
  };
}

export function loadFaceTracker(): Promise<FaceTracker> {
  trackerPromise ??= (requireFallback ? mainThreadTracker() : createWorkerTracker().catch(async (cause) => {
    console.warn("Background face tracker unavailable; using foreground fallback:", cause);
    // MediaPipe worker initialization is not supported on some WebKit builds.
    return mainThreadTracker();
  })).then((tracker) => {
    currentTracker = tracker;
    return tracker;
  }).catch((cause) => {
    trackerPromise = null;
    throw cause;
  });
  return trackerPromise;
}

export function retryFaceTracker(): Promise<FaceTracker> {
  // Only an actual worker failure forces the synchronous compatibility path.
  requireFallback = currentTracker?.kind === "worker";
  currentTracker?.close?.();
  currentTracker = null;
  trackerPromise = null;
  return loadFaceTracker();
}
