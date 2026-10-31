import { afterEach, expect, it, vi } from "vitest";
import { startScan } from "./scan";
import type { FaceTracker } from "../faceTracker";

vi.mock("./sharpness", async (importOriginal) => ({
  ...await importOriginal<typeof import("./sharpness")>(),
  faceSharpness: () => 200,
}));

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("clears stale guidance and fails when camera frames stop advancing", async () => {
  vi.useFakeTimers();
  vi.setSystemTime(0);
  vi.stubGlobal("performance", { now: () => Date.now() });

  const canvas = { width: 0, height: 0, getContext: () => ({ drawImage: vi.fn() }) };
  vi.stubGlobal("document", {
    visibilityState: "visible",
    createElement: () => ({ ...canvas }),
  });
  vi.stubGlobal("window", { setInterval });
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) =>
    setTimeout(() => callback(Date.now()), 16));
  vi.stubGlobal("cancelAnimationFrame", (id: ReturnType<typeof setTimeout>) => clearTimeout(id));

  const face = {
    yaw: 0, pitch: 0, roll: 0, faceCount: 1,
    scale: .4, centerOffset: .04,
    darkRatio: .01, brightRatio: .01, blurScore: 0,
    bounds: { minX: .35, minY: .25, maxX: .65, maxY: .75 },
  };
  let videoCallback: VideoFrameRequestCallback | undefined;
  const video = {
    videoWidth: 720, videoHeight: 1280, currentTime: 1,
    requestVideoFrameCallback: vi.fn((callback: VideoFrameRequestCallback) => {
      videoCallback = callback;
      return 1;
    }),
    cancelVideoFrameCallback: vi.fn(),
  } as unknown as HTMLVideoElement;
  const tracker = {
    kind: "worker", delegate: "GPU",
    analyze: vi.fn(async () => ({ result: face, landmarks: [{ x: .5, y: .5 }],
      timing: { taskMs: 10, transferMs: 0, bitmapMs: 0, guidanceMs: 0 } })),
    close: vi.fn(),
  } as FaceTracker;
  const onUpdate = vi.fn();
  const onTrackerState = vi.fn();
  const onError = vi.fn();
  const stop = startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    restartTracker: async () => tracker,
    onTrackerRecovered: vi.fn(), onTrackerState,
    onUpdate, onCapture: vi.fn(), onComplete: vi.fn(), onError,
  });

  videoCallback?.(0, { mediaTime: 1 } as VideoFrameCallbackMetadata);
  await Promise.resolve();
  await vi.advanceTimersByTimeAsync(6500);

  expect(onTrackerState).toHaveBeenCalledWith("failed");
  expect(onError).toHaveBeenCalledOnce();
  expect(onUpdate).toHaveBeenLastCalledWith({
    prompt: "Tracker unavailable", landmarks: null, ovalHeat: 0, heat: {},
  });
  stop();
});

it("continues a scan from the retained neutral capture after tracker restart", async () => {
  vi.stubGlobal("document", {
    createElement: () => ({ width: 0, height: 0, getContext: () => ({ drawImage: vi.fn() }) }),
  });
  vi.stubGlobal("window", { setInterval });
  vi.stubGlobal("createImageBitmap", async () => ({ width: 720, height: 1280, close: vi.fn() }));

  const callbacks: VideoFrameRequestCallback[] = [];
  const video = {
    videoWidth: 720, videoHeight: 1280,
    requestVideoFrameCallback: (callback: VideoFrameRequestCallback) => {
      callbacks.push(callback);
      return callbacks.length;
    },
    cancelVideoFrameCallback: vi.fn(),
  } as unknown as HTMLVideoElement;
  const face = {
    yaw: 0, pitch: 22, roll: 0, faceCount: 1, scale: .4, centerOffset: .04,
    darkRatio: .01, brightRatio: .01, blurScore: 0,
    bounds: { minX: .35, minY: .25, maxX: .65, maxY: .75 },
  };
  const tracker = {
    kind: "worker", delegate: "GPU", close: vi.fn(),
    analyze: vi.fn(async () => ({ result: { ...face }, landmarks: null,
      timing: { taskMs: 4, transferMs: 0, bitmapMs: 0, guidanceMs: 0 } })),
  } as FaceTracker;
  const onCapture = vi.fn();
  const stop = startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    restartTracker: async () => tracker, onTrackerRecovered: vi.fn(),
    onTrackerState: vi.fn(), onUpdate: vi.fn(), onCapture,
    onComplete: vi.fn(), onError: vi.fn(),
  });

  for (const [time, mediaTime] of [[0, 1], [120, 2], [260, 3]]) {
    const next = callbacks.shift();
    expect(next).toBeDefined();
    next!(time, { mediaTime } as VideoFrameCallbackMetadata);
    for (let i = 0; i < 12; i++) await Promise.resolve();
  }

  expect(onCapture).toHaveBeenCalledOnce();
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "vertical" });
  expect(onCapture.mock.calls[0][1]).toEqual(["frontal", "vertical"]);
  stop();
});
