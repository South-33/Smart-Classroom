// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("../api", () => ({ streamCameraVideo: vi.fn() }));

import { streamCameraVideo } from "../api";
import { playLiveCameraVideo } from "./liveVideo";

const codec = 'video/mp4; codecs="avc1.42C01E"';

class TestSource extends EventTarget {
  static isTypeSupported = vi.fn(() => true);
  readyState = "open";
  addSourceBuffer = vi.fn(() => ({
    updating: false,
    buffered: { length: 0 },
    appendBuffer: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }));
  endOfStream = vi.fn();
}

beforeEach(() => {
  TestSource.isTypeSupported.mockClear();
  Reflect.deleteProperty(window, "MediaSource");
  Reflect.deleteProperty(window, "ManagedMediaSource");
  vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:live-camera");
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  vi.mocked(streamCameraVideo).mockReset();
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  Reflect.deleteProperty(window, "MediaSource");
  Reflect.deleteProperty(window, "ManagedMediaSource");
});

it("uses ManagedMediaSource for live cameras when standard MediaSource is unavailable", async () => {
  let source: TestSource | null = null;
  class ManagedSource extends TestSource {
    constructor() {
      super();
      source = this;
    }
  }
  vi.stubGlobal("ManagedMediaSource", ManagedSource);
  const video = document.createElement("video");
  vi.spyOn(video, "play").mockResolvedValue(undefined);
  vi.spyOn(video, "pause").mockImplementation(() => undefined);
  vi.spyOn(video, "load").mockImplementation(() => undefined);
  const ready = vi.fn();
  vi.mocked(streamCameraVideo).mockImplementation(async (slot, _, onPacket) => {
    expect(slot).toBe("A");
    onPacket({ kind: "init", codec, data: new Uint8Array([1]) } as Parameters<typeof onPacket>[0]);
    expect(video.disableRemotePlayback).toBe(true);
    expect(source).not.toBeNull();
    source!.dispatchEvent(new Event("sourceopen"));
    video.dispatchEvent(new Event("playing"));
    onPacket({ kind: "fragment", codec, data: new Uint8Array([2]) } as Parameters<typeof onPacket>[0]);
  });
  await playLiveCameraVideo("A", video, new AbortController().signal, ready);
  expect(ready).toHaveBeenCalledOnce();
  expect(ManagedSource.isTypeSupported).toHaveBeenCalledWith(codec);
  expect(source).not.toBeNull();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:live-camera");
});

it("keeps the existing MediaSource path when it is available", async () => {
  const StandardSource = class extends TestSource {};
  const ManagedSource = class extends TestSource {};
  vi.stubGlobal("MediaSource", StandardSource);
  vi.stubGlobal("ManagedMediaSource", ManagedSource);
  vi.mocked(streamCameraVideo).mockImplementation(async (_, __, onPacket) => {
    onPacket({ kind: "init", codec, data: new Uint8Array([1]) } as Parameters<typeof onPacket>[0]);
  });
  const video = document.createElement("video");
  vi.spyOn(video, "pause").mockImplementation(() => undefined);
  vi.spyOn(video, "load").mockImplementation(() => undefined);
  await playLiveCameraVideo("B", video, new AbortController().signal, vi.fn());
  expect(StandardSource.isTypeSupported).toHaveBeenCalledWith(codec);
  expect(video.disableRemotePlayback).not.toBe(true);
});

it("reports an unavailable live player when neither media source API exists", async () => {
  await expect(playLiveCameraVideo("A", document.createElement("video"), new AbortController().signal, vi.fn()))
    .rejects.toThrow("Live video is unavailable in this browser");
  expect(streamCameraVideo).not.toHaveBeenCalled();
});
