import { streamCameraVideo } from "../api";

type CameraSlot = "A" | "B";

export async function playLiveCameraVideo(
  slot: CameraSlot,
  video: HTMLVideoElement,
  signal: AbortSignal,
  onReady: () => void,
): Promise<void> {
  // iPhone Safari exposes ManagedMediaSource instead of standard MediaSource.
  // Both accept the same fMP4 fragments; no second stream is necessary.
  const ManagedMediaSource = (window as Window & { ManagedMediaSource?: typeof MediaSource }).ManagedMediaSource;
  const Source = typeof window.MediaSource === "function" ? window.MediaSource : ManagedMediaSource;
  if (typeof Source !== "function") {
    throw new Error("Live video is unavailable in this browser");
  }
  const managed = Source === ManagedMediaSource;
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) controller.abort();

  let mediaSource: MediaSource | null = null;
  let sourceBuffer: SourceBuffer | null = null;
  let objectUrl = "";
  let pendingInit: Uint8Array<ArrayBuffer> | null = null;
  let pendingFragment: Uint8Array<ArrayBuffer> | null = null;
  let failure: Error | null = null;
  let ready = false;

  const fail = (reason: unknown) => {
    if (failure || controller.signal.aborted) return;
    failure = reason instanceof Error ? reason : new Error(String(reason));
    controller.abort();
  };

  const markReady = () => {
    if (ready) return;
    ready = true;
    onReady();
  };
  const videoError = () => fail(new Error("Live video could not be decoded"));
  video.addEventListener("loadeddata", markReady);
  video.addEventListener("playing", markReady);
  video.addEventListener("error", videoError);
  video.muted = true;
  video.autoplay = true;
  video.playsInline = true;

  const appendNext = () => {
    const buffer = sourceBuffer;
    if (!buffer || buffer.updating || controller.signal.aborted) return;
    try {
      if (buffer.buffered.length) {
        const last = buffer.buffered.length - 1;
        const rangeStart = buffer.buffered.start(last);
        const rangeEnd = buffer.buffered.end(last);
        if (video.currentTime < rangeStart - 0.05 || rangeEnd - video.currentTime > 1.5) {
          video.currentTime = Math.max(rangeStart, rangeEnd - 0.5);
        }
        if (rangeEnd - rangeStart > 4.0) {
          buffer.remove(rangeStart, rangeEnd - 2.0);
          return;
        }
      }
      const next = pendingInit ?? pendingFragment;
      if (!next) return;
      if (pendingInit) pendingInit = null;
      else pendingFragment = null;
      buffer.appendBuffer(next.slice().buffer);
    } catch (reason) {
      fail(reason);
    }
  };

  const initialize = (codec: string, init: Uint8Array<ArrayBuffer>) => {
    if (mediaSource) return;
    if (!Source.isTypeSupported(codec)) {
      fail(new Error(`Live video codec is unavailable in this browser: ${codec}`));
      return;
    }
    pendingInit = init;
    mediaSource = new Source();
    // WebKit does not open ManagedMediaSource without an HLS/AirPlay fallback
    // or an explicit opt-out from remote playback.
    if (managed) video.disableRemotePlayback = true;
    objectUrl = URL.createObjectURL(mediaSource);
    video.src = objectUrl;
    mediaSource.addEventListener("sourceopen", () => {
      if (!mediaSource || mediaSource.readyState !== "open" || controller.signal.aborted) return;
      try {
        sourceBuffer = mediaSource.addSourceBuffer(codec);
        sourceBuffer.mode = "segments";
        sourceBuffer.addEventListener("updateend", appendNext);
        sourceBuffer.addEventListener("error", () => fail(new Error("Live video buffer failed")));
        appendNext();
        void video.play().catch(() => undefined);
      } catch (reason) {
        fail(reason);
      }
    }, { once: true });
  };

  try {
    await streamCameraVideo(slot, controller.signal, (packet) => {
      if (packet.kind === "init") {
        initialize(packet.codec, packet.data);
        return;
      }
      // Every fragment begins with a keyframe.  Keeping only the newest
      // pending fragment bounds browser-side backlog without breaking decode.
      pendingFragment = packet.data;
      appendNext();
    });
    if (failure) throw failure;
  } finally {
    signal.removeEventListener("abort", abort);
    controller.abort();
    video.removeEventListener("loadeddata", markReady);
    video.removeEventListener("playing", markReady);
    video.removeEventListener("error", videoError);
    const finalBuffer = sourceBuffer as SourceBuffer | null;
    if (finalBuffer) {
      finalBuffer.removeEventListener("updateend", appendNext);
      try {
        if (finalBuffer.updating) finalBuffer.abort();
      } catch {
        // The media source may already be closed during navigation/reconnect.
      }
    }
    const finalMediaSource = mediaSource as MediaSource | null;
    try {
      if (finalMediaSource?.readyState === "open") finalMediaSource.endOfStream();
    } catch {
      // Ignore shutdown races; the object URL is revoked below.
    }
    video.pause();
    video.removeAttribute("src");
    video.load();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }
}
