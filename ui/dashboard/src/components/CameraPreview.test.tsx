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
let drawImage: ReturnType<typeof vi.fn>;
let clearRect: ReturnType<typeof vi.fn>;

function bitmap(): ImageBitmap {
  return {
    width: 540,
    height: 960,
    close: vi.fn(),
  } as unknown as ImageBitmap;
}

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
  drawImage = vi.fn();
  clearRect = vi.fn();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(() => ({
    drawImage,
    clearRect,
  }) as unknown as CanvasRenderingContext2D);
  vi.stubGlobal("createImageBitmap", vi.fn(async () => bitmap()));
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
  vi.unstubAllGlobals();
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

it("keeps one persistent LCD canvas and draws decoded JPEGs into it", async () => {
  await act(async () => root.render(<CameraPreview slot="TERMINAL" active />));
  const canvas = host.querySelector<HTMLCanvasElement>("canvas");
  expect(canvas).not.toBeNull();
  expect(canvas!.hidden).toBe(true);

  await act(async () => pushFrame!(frame(1)));
  expect(canvas!.hidden).toBe(false);
  expect(canvas!.width).toBe(540);
  expect(canvas!.height).toBe(960);
  expect(drawImage).toHaveBeenCalledTimes(1);
  expect(host.querySelectorAll("img")).toHaveLength(0);
});

it("keeps the previous LCD pixels while decoding and drops newer pending frames", async () => {
  let finishDecode!: (value: ImageBitmap) => void;
  const decode = vi.fn()
    .mockResolvedValueOnce(bitmap())
    .mockImplementationOnce(() => new Promise<ImageBitmap>((resolve) => {
      finishDecode = resolve;
    }));
  vi.stubGlobal("createImageBitmap", decode);
  await act(async () => root.render(<CameraPreview slot="TERMINAL" active />));
  const canvas = host.querySelector<HTMLCanvasElement>("canvas")!;

  await act(async () => pushFrame!(frame(1)));
  expect(canvas.hidden).toBe(false);
  expect(drawImage).toHaveBeenCalledTimes(1);

  await act(async () => pushFrame!(frame(2)));
  await act(async () => pushFrame!(frame(3)));
  expect(canvas.hidden).toBe(false);
  expect(drawImage).toHaveBeenCalledTimes(1);
  expect(decode).toHaveBeenCalledTimes(2);

  await act(async () => finishDecode(bitmap()));
  expect(canvas.hidden).toBe(false);
  expect(drawImage).toHaveBeenCalledTimes(2);
});
