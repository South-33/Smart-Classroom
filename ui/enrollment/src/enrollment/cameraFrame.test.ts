import { afterEach, expect, it, vi } from "vitest";
import { freezeCameraFrame, onCameraFrame } from "./cameraFrame";

afterEach(() => vi.unstubAllGlobals());

it("keeps the measured pixels when the live camera advances during inference", async () => {
  const video = { currentTime: 1 } as HTMLVideoElement;
  const close = vi.fn();
  vi.stubGlobal("createImageBitmap", vi.fn((source) => Promise.resolve({ sourceTime: source.currentTime, close })));
  const frozen = await freezeCameraFrame(video);
  video.currentTime = 1.5;
  // The caller uses this same image for tracking, sharpness and JPEG encoding.
  expect(frozen.image).toMatchObject({ sourceTime: 1 });
  frozen.close();
  expect(close).toHaveBeenCalledOnce();
});

it("uses camera delivery callbacks and cancels them on cleanup", () => {
  const requestVideoFrameCallback = vi.fn(() => 42);
  const cancelVideoFrameCallback = vi.fn();
  const video = { requestVideoFrameCallback, cancelVideoFrameCallback } as unknown as HTMLVideoElement;
  const next = vi.fn();
  const cancel = onCameraFrame(video, next);
  expect(requestVideoFrameCallback).toHaveBeenCalledWith(next);
  expect(next).not.toHaveBeenCalled();
  cancel();
  expect(cancelVideoFrameCallback).toHaveBeenCalledWith(42);
});

it("freezes synchronously on browsers without bitmap support", async () => {
  vi.stubGlobal("createImageBitmap", undefined);
  const drawImage = vi.fn();
  const image = { getContext: () => ({ drawImage }), width: 0, height: 0 };
  vi.stubGlobal("document", { createElement: () => image });
  const video = { videoWidth: 720, videoHeight: 1280 } as HTMLVideoElement;
  const frozen = await freezeCameraFrame(video);
  expect(frozen.image).toBe(image);
  expect(drawImage).toHaveBeenCalledWith(video, 0, 0);
  expect(image).toMatchObject({ width: 720, height: 1280 });
});

it("uses the canvas fallback when a browser exposes bitmap but rejects video", async () => {
  vi.stubGlobal("createImageBitmap", () => Promise.reject(new TypeError("Video input unsupported")));
  const drawImage = vi.fn();
  const image = { getContext: () => ({ drawImage }), width: 0, height: 0 };
  vi.stubGlobal("document", { createElement: () => image });
  const video = { videoWidth: 720, videoHeight: 1280 } as HTMLVideoElement;
  expect((await freezeCameraFrame(video)).image).toBe(image);
  expect(drawImage).toHaveBeenCalledOnce();
});
