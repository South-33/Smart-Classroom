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
    await Promise.resolve();

    expect(stop).toHaveBeenCalledOnce();
  });
});
