import type { FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { FACE_ASSETS } from "./faceAssets";
import { analyzeFaceDetection, loadFaceLandmarker, type FaceGuidanceResult, type FaceLandmark } from "./faceGuidance";

export type Delegate = "GPU" | "CPU";

export type FaceAnalysis = {
  result: FaceGuidanceResult;
  landmarks: FaceLandmark[] | null;
  timing: { taskMs: number; transferMs: number; bitmapMs: number; guidanceMs: number };
};

export type FaceTracker = {
  kind: "worker" | "main";
  readonly delegate: Delegate;
  analyze(frame: HTMLCanvasElement, timestamp: number): Promise<FaceAnalysis>;
  close(): void;
};

let trackerPromise: Promise<FaceTracker> | null = null;
let currentTracker: FaceTracker | null = null;
let forceMainThread = false;

async function createWorkerTracker(): Promise<FaceTracker> {
  if (typeof Worker === "undefined" || typeof createImageBitmap === "undefined") {
    throw new Error("Background face tracking unsupported");
  }
  const worker = new Worker(new URL("./faceWorkerClassic.js", import.meta.url));
  let delegate: Delegate = "GPU";

  await new Promise<void>((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error("Background tracker startup timed out")), 12_000);
    worker.onmessage = (event: MessageEvent<{ type: string; error?: string; delegate?: Delegate }>) => {
      if (event.data.type === "ready") {
        clearTimeout(timeout);
        delegate = event.data.delegate ?? "GPU";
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
    worker.postMessage({ type: "init", assets: FACE_ASSETS });
  }).catch((cause) => {
    worker.terminate();
    throw cause;
  });

  return {
    kind: "worker",
    get delegate() { return delegate; },
    close() { worker.terminate(); },
    async analyze(frame, timestamp) {
      const started = performance.now();
      const bitmap = await createImageBitmap(frame);
      const sent = performance.now();
      return new Promise<FaceAnalysis>((resolve, reject) => {
        const timeout = setTimeout(() => {
          worker.terminate();
          reject(new Error("Face tracker timed out"));
        }, 2500);
        worker.onmessage = (event: MessageEvent<{
          type: string; result?: FaceLandmarkerResult; error?: string; taskMs?: number;
        }>) => {
          clearTimeout(timeout);
          if (event.data.type === "error") {
            reject(new Error(event.data.error || "Face tracking failed"));
            return;
          }
          if (event.data.type !== "result" || !event.data.result) return;
          const received = performance.now();
          try {
            const analysis = analyzeFaceDetection(event.data.result, frame);
            resolve({
              ...analysis,
              timing: {
                taskMs: event.data.taskMs ?? 0,
                transferMs: Math.max(0, received - sent - (event.data.taskMs ?? 0)),
                bitmapMs: sent - started,
                guidanceMs: performance.now() - received,
              },
            });
          } catch (cause) {
            reject(cause);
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

async function createMainThreadTracker(): Promise<FaceTracker> {
  const loaded = await loadFaceLandmarker();
  const landmarker = loaded.landmarker;
  return {
    kind: "main",
    delegate: loaded.delegate,
    close() { landmarker.close(); },
    async analyze(frame, timestamp) {
      const started = performance.now();
      const detected = landmarker.detectForVideo(frame, timestamp);
      const afterTask = performance.now();
      const analysis = analyzeFaceDetection(detected, frame);
      return {
        ...analysis,
        timing: {
          taskMs: afterTask - started,
          transferMs: 0,
          bitmapMs: 0,
          guidanceMs: performance.now() - afterTask,
        },
      };
    },
  };
}

export function loadFaceTracker(): Promise<FaceTracker> {
  trackerPromise ??= (forceMainThread
    ? createMainThreadTracker()
    : createWorkerTracker().catch(async (cause) => {
      console.warn("Background face tracker unavailable; using foreground fallback:", cause);
      return createMainThreadTracker();
    }))
    .then((tracker) => {
      currentTracker = tracker;
      return tracker;
    })
    .catch((cause) => {
      trackerPromise = null;
      throw cause;
    });
  return trackerPromise;
}

export function retryFaceTracker(): Promise<FaceTracker> {
  forceMainThread = currentTracker?.kind === "worker";
  currentTracker?.close();
  currentTracker = null;
  trackerPromise = null;
  return loadFaceTracker();
}
