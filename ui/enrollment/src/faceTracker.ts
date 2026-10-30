import type { FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { dependencies } from "../package.json";
import { DelegateTrial, type Delegate } from "./enrollment/trackerPolicy";
import {
  analyzeFaceDetection, analyzeFaceFrame, loadFaceLandmarker,
  type FaceGuidanceResult, type FaceLandmark,
} from "./faceGuidance";

type Analysis = { result: FaceGuidanceResult; landmarks: FaceLandmark[] | null };

export type FaceTracker = {
  kind: "worker" | "main";
  readonly delegate: Delegate;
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
  try {
    await new Promise<void>((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("Background tracker startup timed out")), 12_000);
      worker.onmessage = (event: MessageEvent<{ type: string; error?: string; delegate?: Delegate }>) => {
        if (event.data.type === "ready") {
          delegate = event.data.delegate ?? "GPU";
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
    get delegate() { return delegate; },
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
              resolve(analyzeFaceDetection(event.data.result, frame, previous));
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
    async setDelegate(next) {
      await tracker.setOptions({ baseOptions: { delegate: next } });
      delegate = next;
    },
    close() { tracker.close(); },
    async analyze(frame, previous, timestamp) {
      return analyzeFaceFrame(tracker, frame, previous, timestamp);
    },
  };
}

function tuneTracker(engine: TrackerEngine): FaceTracker {
  const trial = new DelegateTrial(engine.delegate);
  let pending: Promise<unknown> = Promise.resolve();
  return {
    kind: engine.kind,
    get delegate() { return engine.delegate; },
    close() { engine.close?.(); },
    analyze(frame, previous, timestamp) {
      // Camera retry can overlap the prior run's last RPC. Serialize at the
      // tracker boundary so its worker result cannot resolve another frame.
      const task = pending.then(async () => {
        const start = performance.now();
        const analysis = await engine.analyze(frame, previous, timestamp);
        const next = trial.observe(performance.now() - start, analysis.result.faceCount);
        if (next) {
          try { await engine.setDelegate(next); }
          catch (cause) {
            trial.stop();
            if (next !== "CPU" || (cause instanceof Error && cause.message.includes("timed out"))) throw cause;
            await engine.setDelegate("GPU");
          }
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
