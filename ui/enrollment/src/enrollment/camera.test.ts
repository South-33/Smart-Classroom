import { afterEach, describe, expect, it, vi } from "vitest";
import { requestCameraStream } from "./camera";

function fakeStream(stop = vi.fn(), track?: Partial<MediaStreamTrack>): MediaStream {
  const videoTrack = { stop, ...track } as MediaStreamTrack;
  return {
    getTracks: () => [videoTrack],
    getVideoTracks: () => [videoTrack],
  } as unknown as MediaStream;
}

describe("camera startup", () => {
  afterEach(() => vi.useRealTimers());

  it("fails clearly when camera APIs are unavailable", async () => {
    await expect(requestCameraStream()).rejects.toThrow("supported browser over HTTPS");
  });

  it("returns a camera stream without waiting for the timeout", async () => {
    const stream = fakeStream();
    await expect(requestCameraStream(100, async () => stream)).resolves.toBe(stream);
  });


  it("requests a 60 FPS front camera while allowing available modes", async () => {
    const stream = fakeStream();
    const request = vi.fn(async (_constraints: MediaStreamConstraints) => stream);
    await expect(requestCameraStream(100, request)).resolves.toBe(stream);
    const constraints = request.mock.calls[0]?.[0] as MediaStreamConstraints;
    const video = constraints.video as MediaTrackConstraints;
    expect(video.facingMode).toBe("user");
    expect(video.width).toEqual({ ideal: 1920 });
    expect(video.height).toEqual({ ideal: 1080 });
    expect(video.frameRate).toEqual({ ideal: 60 });
  });

  it("fails clearly and closes a stream that arrives after timeout", async () => {
    vi.useFakeTimers();
    const stop = vi.fn();
    const stream = fakeStream(stop);
    let resolveRequest!: (value: MediaStream) => void;
    const cameraRequest = new Promise<MediaStream>((resolve) => {
      resolveRequest = resolve;
    });
    const result = requestCameraStream(100, () => cameraRequest);

    const rejection = expect(result).rejects.toThrow("Camera permission timed out");
    await vi.advanceTimersByTimeAsync(100);
    await rejection;
    resolveRequest(stream);
    // The camera-mode fallback adds an async resolution boundary.
    for (let i = 0; i < 5; i++) await Promise.resolve();

    expect(stop).toHaveBeenCalledOnce();
  });

  it("falls back to basic camera mode when preferred constraints are unsupported", async () => {
    const stream = fakeStream();
    const request = vi.fn(async (constraints: MediaStreamConstraints) => {
      const video = constraints.video as MediaTrackConstraints;
      if (video.width) throw new DOMException("Unsupported", "OverconstrainedError");
      return stream;
    });
    await expect(requestCameraStream(1000, request)).resolves.toBe(stream);
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls[1]?.[0]).toEqual({ video: { facingMode: "user" }, audio: false });
  });

  it("keeps the front camera if high-resolution FPS mode is unavailable", async () => {
    const stream = fakeStream();
    const request = vi.fn(async (constraints: MediaStreamConstraints) => {
      if (((constraints.video as MediaTrackConstraints)?.width as ConstrainULongRange)?.ideal === 1920) {
        throw new DOMException("Unsupported frame rate", "OverconstrainedError");
      }
      return stream;
    });
    await expect(requestCameraStream(1000, request)).resolves.toBe(stream);
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls[1]?.[0]).toEqual({ video: { facingMode: "user" }, audio: false });
  });

  it("does not fall back to the rear camera when front facing mode is unavailable", async () => {
    const request = vi.fn(async (constraints: MediaStreamConstraints) => {
      throw new DOMException(`No matching facing mode: ${String(constraints.video)}`, "NotFoundError");
    });
    await expect(requestCameraStream(1000, request)).rejects.toMatchObject({ name: "NotFoundError" });
    expect(request).toHaveBeenCalledTimes(2);
  });

  it("does not repeat a refused permission request", async () => {
    const request = vi.fn(async () => { throw new DOMException("Denied", "NotAllowedError"); });
    await expect(requestCameraStream(1000, request)).rejects.toMatchObject({ name: "NotAllowedError" });
    expect(request).toHaveBeenCalledOnce();
  });
});
