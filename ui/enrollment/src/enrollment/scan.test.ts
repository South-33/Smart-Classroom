import { expect, it, vi } from "vitest";
import type { FaceTracker } from "../faceTracker";
import { startScan } from "./scan";

vi.mock("./sharpness", async (importOriginal) => ({
  ...await importOriginal<typeof import("./sharpness")>(),
  faceFocus: () => 200,
}));

function canvas() {
  return { width: 0, height: 0, getContext: () => ({ drawImage: vi.fn() }) };
}

const face = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1, scale: .4, centerOffset: .04,
  meanLuma: 100, darkRatio: .01, brightRatio: .01, blurScore: 0,
  bounds: { minX: .35, minY: .25, maxX: .65, maxY: .75 },
};
const landmarks = [{ x: .5, y: .5 }];

function harness(result = face) {
  vi.stubGlobal("document", { createElement: () => canvas() });
  const callbacks: FrameRequestCallback[] = [];
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    callbacks.push(callback);
    return callbacks.length;
  });
  vi.stubGlobal("cancelAnimationFrame", vi.fn());
  const video = { videoWidth: 1920, videoHeight: 1080, currentTime: 1 } as HTMLVideoElement;
  const tracker = {
    delegate: "GPU",
    close: vi.fn(),
    analyze: vi.fn(() => ({ result: { ...result }, landmarks, taskMs: 8 })),
  } as FaceTracker;
  return { callbacks, video, tracker };
}

it("captures the first exact frame that passes without a hold", () => {
  const { callbacks, video, tracker } = harness();
  const onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    onUpdate: vi.fn(), onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(tracker.analyze).toHaveBeenCalledOnce();
  expect(onCapture).toHaveBeenCalledOnce();
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "frontal" });
});

it("rejects a bad frame and captures the next good frame automatically", () => {
  const { callbacks, video, tracker } = harness({ ...face, pitch: 22 });
  let calls = 0;
  tracker.analyze = vi.fn(() => ({
    result: { ...face, pitch: 22, darkRatio: calls++ === 0 ? .9 : .01 },
    landmarks,
    taskMs: 8,
  }));
  const onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    onUpdate: vi.fn(), onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture).not.toHaveBeenCalled();
  video.currentTime = 2;
  callbacks.shift()!(16);
  expect(onCapture).toHaveBeenCalledOnce();
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "vertical" });
});

it("rejects a moving target frame and captures the next stable target frame", () => {
  const { callbacks, video, tracker } = harness();
  const sequence = [
    { ...face, yaw: 15 },
    { ...face, yaw: 25 },
    { ...face, yaw: 25.5 },
  ];
  let index = 0;
  tracker.analyze = vi.fn(() => ({
    result: sequence[Math.min(index++, sequence.length - 1)],
    landmarks,
    taskMs: 8,
  }));
  const onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    onUpdate: vi.fn(), onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture).not.toHaveBeenCalled();
  video.currentTime = 2;
  callbacks.shift()!(33.3);
  expect(onCapture).not.toHaveBeenCalled();
  video.currentTime = 3;
  callbacks.shift()!(66.6);
  expect(onCapture).toHaveBeenCalledOnce();
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "right_34" });
});
