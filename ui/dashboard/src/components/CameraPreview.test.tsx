// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("../api", () => ({ streamPreview: vi.fn() }));
vi.mock("../lib/liveVideo", () => ({ playLiveCameraVideo: vi.fn() }));

import { streamPreview, type PreviewPacket } from "../api";
import { playLiveCameraVideo } from "../lib/liveVideo";
import { CameraPreview } from "./CameraPreview";

let host: HTMLDivElement;
let root: Root;
let pushFrame: ((packet: PreviewPacket) => void) | undefined;
let markVideoReady: (() => void) | undefined;
let videoSignal: AbortSignal | undefined;

function frame(sequence: number): PreviewPacket {
  return {
    jpeg: new Uint8Array(new ArrayBuffer(3)),
    generation: "abc",
    sequence,
    frameIndex: sequence,
    capturedAtNs: "1",
    publishedAtNs: "2",
    sourceAgeMs: 3,
  };
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  root = createRoot(host);
  pushFrame = undefined;
  markVideoReady = undefined;
  videoSignal = undefined;
  let nextUrl = 0;
  vi.spyOn(URL, "createObjectURL").mockImplementation(() => `blob:preview-${++nextUrl}`);
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  vi.mocked(streamPreview).mockReset().mockImplementation(async (_slot, signal, onFrame) => {
    pushFrame = onFrame;
    await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
  });
  vi.mocked(playLiveCameraVideo).mockReset().mockImplementation(async (_slot, _video, signal, onReady) => {
    markVideoReady = onReady;
    videoSignal = signal;
    await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
  });
});

afterEach(async () => {
  await act(async () => root.unmount());
  vi.restoreAllMocks();
});

it("uses the canonical video player for live camera slots", async () => {
  await act(async () => root.render(<CameraPreview slot="A" active />));
  const video = host.querySelector<HTMLVideoElement>("video");
  expect(video).not.toBeNull();
  expect(video!.hidden).toBe(true);
  expect(playLiveCameraVideo).toHaveBeenCalledTimes(1);
  expect(vi.mocked(playLiveCameraVideo).mock.calls[0]?.[0]).toBe("A");
  await act(async () => markVideoReady!());
  expect(video!.hidden).toBe(false);
  expect(host.querySelectorAll("img")).toHaveLength(0);
});

it("aborts live camera video when the preview stops", async () => {
  await act(async () => root.render(<CameraPreview slot="B" active />));
  expect(videoSignal?.aborted).toBe(false);
  await act(async () => markVideoReady!());
  await act(async () => root.render(<CameraPreview slot="B" active={false} />));
  expect(videoSignal?.aborted).toBe(true);
  expect(host.querySelector<HTMLVideoElement>("video")?.hidden).toBe(true);
});

it("does not claim a stale camera frame survives video decoder cleanup", async () => {
  vi.mocked(playLiveCameraVideo).mockImplementationOnce(async (_slot, _video, _signal, onReady) => {
    onReady();
    throw new Error("Camera stream ended");
  });
  await act(async () => root.render(<CameraPreview slot="B" active />));
  const video = host.querySelector<HTMLVideoElement>("video");
  expect(video?.hidden).toBe(true);
  expect(host.textContent).toContain("Preview unavailable");
  expect(host.textContent).toContain("Camera stream ended");
  expect(host.textContent).not.toContain("showing last frame");
});

it("keeps the displayed LCD frame visible until the replacement JPEG has loaded", async () => {
  await act(async () => root.render(<CameraPreview slot="TERMINAL" active />));
  const images = [...host.querySelectorAll<HTMLImageElement>("img")];

  await act(async () => pushFrame!(frame(1)));
  await act(async () => images[1].dispatchEvent(new Event("load")));
  expect(images[1].hidden).toBe(false);

  await act(async () => pushFrame!(frame(2)));
  expect(images[1].hidden).toBe(false);
  expect(images[0].hidden).toBe(true);
  expect(URL.revokeObjectURL).not.toHaveBeenCalledWith("blob:preview-1");

  await act(async () => images[0].dispatchEvent(new Event("load")));
  expect(images[0].hidden).toBe(false);
  expect(images[1].hidden).toBe(true);
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview-1");
});

it("drops newer stream frames while one replacement JPEG is still decoding", async () => {
  await act(async () => root.render(<CameraPreview slot="TERMINAL" active />));
  const images = [...host.querySelectorAll<HTMLImageElement>("img")];

  await act(async () => pushFrame!(frame(1)));
  expect(images[1].src).toContain("blob:preview-1");
  await act(async () => pushFrame!(frame(2)));
  expect(URL.createObjectURL).toHaveBeenCalledTimes(1);

  await act(async () => images[1].dispatchEvent(new Event("load")));
  await act(async () => pushFrame!(frame(3)));
  expect(URL.createObjectURL).toHaveBeenCalledTimes(2);
  expect(images[0].src).toContain("blob:preview-2");
});
