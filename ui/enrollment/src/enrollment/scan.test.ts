import { expect, it, vi } from "vitest";
import type { FaceTracker } from "../faceTracker";
import { faceQuality } from "./quality";
import { startScan } from "./scan";

vi.mock("./quality", async (importOriginal) => ({
  ...await importOriginal<typeof import("./quality")>(),
  faceQuality: vi.fn(() => ({ focus: 200, darkRatio: .01, brightRatio: .01 })),
}));

function canvas() {
  return { width: 0, height: 0, getContext: () => ({ drawImage: vi.fn() }) };
}

const face = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1, scale: .4, centerOffset: .04,
  blurScore: 0,
  bounds: { minX: .35, minY: .25, maxX: .65, maxY: .75 },
};
const landmarks = [{ x: .5, y: .5 }];

function harness(result = face) {
  const canvases: ReturnType<typeof canvas>[] = [];
  vi.stubGlobal("document", { createElement: () => {
    const created = canvas();
    canvases.push(created);
    return created;
  } });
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
  return { callbacks, video, tracker, canvases };
}

it("captures the first exact frame that passes without a hold", () => {
  const { callbacks, video, tracker, canvases } = harness();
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
  expect(onCapture.mock.calls[0][0].photo).toBe(canvases[0]);
  expect(onCapture.mock.calls[0][0].processing).toBe(canvases[1]);
  expect([canvases[0].width, canvases[0].height]).toEqual([1280, 720]);
  expect([canvases[1].width, canvases[1].height]).toEqual([720, 405]);
  expect(canvases).toHaveLength(4); // Fresh source + tracker canvases for the next frame.
});

it("gives one clear instruction when multiple faces are visible", () => {
  const { callbacks, video, tracker } = harness({ ...face, faceCount: 2 });
  const onUpdate = vi.fn(), onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    onUpdate, onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture).not.toHaveBeenCalled();
  expect(onUpdate).toHaveBeenCalledOnce();
  expect(onUpdate.mock.calls[0][0].prompt).toBe("Keep only one face in frame");
});

it("rejects bad candidate lighting and captures the next good frame automatically", () => {
  const { callbacks, video, tracker } = harness({ ...face, pitch: 22 });
  tracker.analyze = vi.fn(() => ({ result: { ...face, pitch: 22 }, landmarks, taskMs: 8 }));
  vi.mocked(faceQuality)
    .mockImplementationOnce(() => ({ focus: 200, darkRatio: .9, brightRatio: 0 }))
    .mockImplementation(() => ({ focus: 200, darkRatio: .01, brightRatio: .01 }));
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

it("accepts a sharp target frame even while the head is moving", () => {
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
  expect(onCapture).toHaveBeenCalledOnce();
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "right_34" });
});

it("accepts a detailed later pose against the session-relative focus floor", () => {
  const { callbacks, video, tracker } = harness({ ...face, pitch: 22 });
  vi.mocked(faceQuality).mockReturnValue({ focus: 149, darkRatio: .01, brightRatio: .01 });
  const onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    initialFrontalFocus: 244,
    onUpdate: vi.fn(), onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture).toHaveBeenCalledOnce();
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "vertical" });
});

it("follows the pending pose the user is actually approaching", () => {
  const { callbacks, video, tracker } = harness({ ...face, yaw: 12 });
  const onUpdate = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    onUpdate, onCapture: vi.fn(), onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onUpdate.mock.calls[0][0].prompt).toBe("Turn right");
});

it("tells the user to come back after overshooting a turn", () => {
  const { callbacks, video, tracker } = harness({ ...face, yaw: 34 });
  const onUpdate = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    onUpdate, onCapture: vi.fn(), onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onUpdate.mock.calls[0][0].prompt).toBe("Turn slightly back");
});

it("still rejects motion-soft later poses at the absolute focus floor", () => {
  const { callbacks, video, tracker } = harness({ ...face, yaw: 25 });
  vi.mocked(faceQuality).mockReturnValue({ focus: 59, darkRatio: .01, brightRatio: .01 });
  const onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    initialFrontalFocus: 135,
    onUpdate: vi.fn(), onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture).not.toHaveBeenCalled();
});

it("uses one stable instruction for a blurry target frame", () => {
  const { callbacks, video, tracker } = harness({ ...face, yaw: 25 });
  vi.mocked(faceQuality).mockReturnValue({ focus: 50, darkRatio: .01, brightRatio: .01 });
  const onUpdate = vi.fn(), onCapture = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal"], initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    onUpdate, onCapture, onComplete: vi.fn(), onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture).not.toHaveBeenCalled();
  expect(onUpdate.mock.calls[0][0]).toMatchObject({
    prompt: "Good angle — hold still",
    readyPose: "right_34",
  });
  vi.mocked(faceQuality).mockReturnValue({ focus: 200, darkRatio: .01, brightRatio: .01 });
});

it("resumes after interruption without recapturing completed poses", () => {
  const { callbacks, video, tracker } = harness();
  const sequence = [
    { ...face, yaw: -25 },
    { ...face, pitch: 25 },
  ];
  let index = 0;
  tracker.analyze = vi.fn(() => ({
    result: sequence[Math.min(index++, sequence.length - 1)],
    landmarks,
    taskMs: 8,
  }));
  const onCapture = vi.fn(), onComplete = vi.fn();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: new AbortController().signal,
    initialCaptured: ["frontal", "right_34"],
    initialNeutral: { yaw: 0, pitch: 0, roll: 0 },
    initialFrontalFocus: 205,
    onUpdate: vi.fn(), onCapture, onComplete, onError: vi.fn(),
  });

  callbacks.shift()!(0);
  expect(onCapture.mock.calls[0][0]).toMatchObject({ pose: "left_34" });
  expect(onCapture.mock.calls[0][1]).toEqual(["frontal", "right_34", "left_34"]);

  video.currentTime = 2;
  callbacks.shift()!(33.3);
  expect(onCapture.mock.calls[1][0]).toMatchObject({ pose: "vertical" });
  expect(onComplete).toHaveBeenCalledOnce();
});

it("does no more tracker work after the run is aborted", () => {
  const { callbacks, video, tracker } = harness();
  const controller = new AbortController();
  startScan({
    video, oval: { clientWidth: 300, clientHeight: 400 } as HTMLElement,
    tracker, signal: controller.signal,
    onUpdate: vi.fn(), onCapture: vi.fn(), onComplete: vi.fn(), onError: vi.fn(),
  });

  controller.abort();
  callbacks.shift()!(0);
  expect(tracker.analyze).not.toHaveBeenCalled();
});
