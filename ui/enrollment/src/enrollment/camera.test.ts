import { afterEach, describe, expect, it, vi } from "vitest";
import { requestCameraStream } from "./camera";

function fakeStream(stop = vi.fn()): MediaStream {
  return { getTracks: () => [{ stop }] } as unknown as MediaStream;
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

  it("prefers high-resolution front camera with 24-30 FPS without forcing one resolution", async () => {
    const stream = fakeStream();
    const request = vi.fn(async (_constraints: MediaStreamConstraints) => stream);
    await expect(requestCameraStream(100, request)).resolves.toBe(stream);
    const constraints = request.mock.calls[0]?.[0] as MediaStreamConstraints;
    const video = constraints.video as MediaTrackConstraints;
    expect(video.facingMode).toBe("user");
    expect(video.width).toEqual({ ideal: 4096 });
    expect(video.height).toEqual({ ideal: 3072 });
    expect(video.frameRate).toEqual({ ideal: 30, min: 24, max: 30 });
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
      if (constraints.video !== true) throw new DOMException("Unsupported", "OverconstrainedError");
      return stream;
    });
    await expect(requestCameraStream(1000, request)).resolves.toBe(stream);
    expect(request).toHaveBeenCalledTimes(4);
    expect(request.mock.calls[1]?.[0]).toMatchObject({
      video: { facingMode: "user", width: { ideal: 1920 } },
    });
    expect(request.mock.calls[2]?.[0]).toEqual({ video: { facingMode: "user" }, audio: false });
    expect(request.mock.calls[3]?.[0]).toEqual({ video: true, audio: false });
  });

  it("keeps the front camera if high-resolution FPS mode is unavailable", async () => {
    const stream = fakeStream();
    const request = vi.fn(async (constraints: MediaStreamConstraints) => {
      if ((constraints.video as MediaTrackConstraints)?.frameRate
          && typeof (constraints.video as MediaTrackConstraints).frameRate === "object"
          && "min" in ((constraints.video as MediaTrackConstraints).frameRate as object)) {
        throw new DOMException("Unsupported frame rate", "OverconstrainedError");
      }
      return stream;
    });
    await expect(requestCameraStream(1000, request)).resolves.toBe(stream);
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls[1]?.[0]).toMatchObject({ video: { facingMode: "user" } });
  });

  it("does not repeat a refused permission request", async () => {
    const request = vi.fn(async () => { throw new DOMException("Denied", "NotAllowedError"); });
    await expect(requestCameraStream(1000, request)).rejects.toMatchObject({ name: "NotAllowedError" });
    expect(request).toHaveBeenCalledOnce();
  });
});
