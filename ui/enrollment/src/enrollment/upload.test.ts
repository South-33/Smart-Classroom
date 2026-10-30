import { afterEach, describe, expect, it, vi } from "vitest";
import { deadline, putJpeg } from "./upload";

describe("browser JPEG upload", () => {
  afterEach(() => vi.useRealTimers());

  it("sends 20 independent JPEG uploads with exactly the signed PUT contract", async () => {
    const blob = new Blob(["image"], { type: "image/jpeg" });
    const request = vi.fn(async () => ({ ok: true, status: 200 } as Response)) as unknown as typeof fetch;
    const signal = new AbortController().signal;
    await Promise.all(Array.from({ length: 20 }, (_, index) =>
      putJpeg("https://r2.example.invalid/" + index, blob, signal, request)));
    expect(request).toHaveBeenCalledTimes(20);
    for (const [url, options] of vi.mocked(request).mock.calls) {
      expect(url).toMatch(/^https:\/\/r2\.example\.invalid\/\d+$/);
      expect(options).toMatchObject({
        method: "PUT", headers: { "Content-Type": "image/jpeg" }, body: blob,
      });
    }
  });

  it("separates HTTP rejection from a browser CORS/network error", async () => {
    const blob = new Blob(["image"]), signal = new AbortController().signal;
    const denied = vi.fn(async () => ({ ok: false, status: 403 } as Response)) as unknown as typeof fetch;
    await expect(putJpeg("https://r2.example.invalid/1", blob, signal, denied))
      .rejects.toThrow("UPLOAD_403");
    const blocked = vi.fn(async () => { throw new TypeError("Load failed"); }) as unknown as typeof fetch;
    await expect(putJpeg("https://r2.example.invalid/1", blob, signal, blocked))
      .rejects.toThrow("NETWORK_OR_CORS");
  });

  it("times out unreachable Convex setup instead of hanging on Finishing", async () => {
    vi.useFakeTimers();
    const task = deadline(new Promise<never>(() => undefined), 100);
    const rejected = expect(task).rejects.toThrow("NETWORK_TIMEOUT");
    await vi.advanceTimersByTimeAsync(100);
    await rejected;
  });
});
