import type { FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { FACE_ASSETS } from "./faceAssets";
import { DelegateTrial, type Delegate } from "./enrollment/trackerPolicy";
import {
  analyzeFaceDetection, loadFaceLandmarker,
  type FaceGuidanceResult, type FaceLandmark,
} from "./faceGuidance";

type Analysis = { result: FaceGuidanceResult; landmarks: FaceLandmark[] | null;
  timing: { taskMs: number; transferMs: number; bitmapMs: number; guidanceMs: number; tuningMs: number } };

export type FaceTracker = {
  kind: "worker" | "main";
  readonly delegate: Delegate;
  readonly renderer: string;
  analyze(frame: HTMLCanvasElement, previous: FaceLandmark[] | null, timestamp: number): Promise<Analysis>;
  close?(): void;
};
type TrackerEngine = FaceTracker & { setDelegate(delegate: Delegate): Promise<void> };

let trackerPromise: Promise<FaceTracker> | null = null;
let currentTracker: FaceTracker | null = null;
let requireFallback = false;

async function createWorkerTracker(): Promise<TrackerEngine> {
  if (typeof Worker === "undefined" || typeof createImageBitmap === "undefined") {
    throw new Error("Background face tracking unsupported");
  }
  const worker = new Worker(new URL("./faceWorkerClassic.js", import.meta.url));
  let delegate: Delegate = "GPU";
  let renderer = "Unknown";
  try {
    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("Background tracker startup timed out")), 12_000);
      worker.onmessage = (event: MessageEvent<{ type: string; error?: string; delegate?: Delegate; renderer?: string }>) => {
        if (event.data.type === "ready") {
          delegate = event.data.delegate ?? "GPU";
          renderer = event.data.renderer ?? "Unknown";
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
      worker.postMessage({ type: "init", assets: FACE_ASSETS });
    });
  } catch (cause) {
    worker.terminate();
    throw cause;
  }
  // One frame in flight, with an explicit timeout if a worker stalls.
  return {
    kind: "worker",
    get delegate() { return delegate; },
    get renderer() { return renderer; },
    close() { worker.terminate(); },
    async setDelegate(next) {
      await new Promise<void>((resolve, reject) => {
        const timeout = setTimeout(() => {
          worker.terminate();
          reject(new Error("Face tracker timed out. Try again."));
        }, 2500);
        worker.onmessage = (event: MessageEvent<{ type: string; error?: string }>) => {
          clearTimeout(timeout);
          if (event.data.type === "ready") { delegate = next; resolve(); }
          else reject(new Error(event.data.error || "Face tracker configuration failed"));
        };
        worker.onerror = (event) => {
          clearTimeout(timeout);
          reject(new Error(event.message || "Face tracker configuration failed"));
        };
        worker.postMessage({ type: "delegate", delegate: next });
      });
    },
    async analyze(frame, previous, timestamp) {
      const started = performance.now();
      const bitmap = await createImageBitmap(frame);
      const sent = performance.now();
      return new Promise<Analysis>((resolve, reject) => {
        const timeout = setTimeout(() => {
          worker.terminate();
          reject(new Error("Face tracker timed out. Try again."));
        }, 2500);
        worker.onmessage = (event: MessageEvent<{
          type: string; result?: FaceLandmarkerResult; error?: string; taskMs: number;
        }>) => {
          clearTimeout(timeout);
          if (event.data.type === "error") {
            reject(new Error(event.data.error || "Face tracking failed"));
          } else if (event.data.type === "result" && event.data.result) {
            try {
              const received = performance.now();
              const analysis = analyzeFaceDetection(event.data.result, frame, previous);
              resolve({ ...analysis, timing: { taskMs: event.data.taskMs,
                transferMs: Math.max(0, received - sent - event.data.taskMs), bitmapMs: sent - started,
                guidanceMs: performance.now() - received, tuningMs: 0 } });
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

async function mainThreadTracker(): Promise<TrackerEngine> {
  const loaded = await loadFaceLandmarker();
  const tracker = loaded.landmarker;
  let delegate = loaded.delegate;
  const warmup = document.createElement("canvas");
  warmup.width = warmup.height = 256;
  tracker.detectForVideo(warmup, 1);
  return {
    kind: "main",
    get delegate() { return delegate; },
    get renderer() { return loaded.renderer; },
    async setDelegate(next) {
      await tracker.setOptions({ baseOptions: { delegate: next } });
      delegate = next;
    },
    close() { tracker.close(); },
    async analyze(frame, previous, timestamp) {
      const start = performance.now();
      const detected = tracker.detectForVideo(frame, timestamp);
      const afterTask = performance.now();
      const analysis = analyzeFaceDetection(detected, frame, previous);
      return { ...analysis, timing: { taskMs: afterTask - start, transferMs: 0, bitmapMs: 0,
        guidanceMs: performance.now() - afterTask, tuningMs: 0 } };
    },
  };
}

function tuneTracker(engine: TrackerEngine): FaceTracker {
  const trial = new DelegateTrial(engine.delegate);
  let pending: Promise<unknown> = Promise.resolve();
  return {
    kind: engine.kind,
    get delegate() { return engine.delegate; },
    get renderer() { return engine.renderer; },
    close() { engine.close?.(); },
    analyze(frame, previous, timestamp) {
      // Camera retry can overlap the prior run's last RPC. Serialize at the
      // tracker boundary so its worker result cannot resolve another frame.
      const task = pending.then(async () => {
        const start = performance.now();
        const analysis = await engine.analyze(frame, previous, timestamp);
        const next = trial.observe(performance.now() - start, analysis.result.faceCount);
        if (next) {
          const tuningStarted = performance.now();
          try { await engine.setDelegate(next); }
          catch (cause) {
            trial.stop();
            if (next !== "CPU" || (cause instanceof Error && cause.message.includes("timed out"))) throw cause;
            await engine.setDelegate("GPU");
          }
          analysis.timing.tuningMs = performance.now() - tuningStarted;
        }
        return analysis;
      });
      pending = task.catch(() => undefined);
      return task;
    },
  };
}

export function loadFaceTracker(): Promise<FaceTracker> {
  trackerPromise ??= (requireFallback ? mainThreadTracker() : createWorkerTracker().catch(async (cause) => {
    console.warn("Background face tracker unavailable; using foreground fallback:", cause);
    // MediaPipe worker initialization is not supported on some WebKit builds.
    return mainThreadTracker();
  })).then(tuneTracker).then((tracker) => {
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
