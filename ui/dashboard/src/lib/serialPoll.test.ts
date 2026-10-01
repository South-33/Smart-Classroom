import { afterEach, describe, expect, it, vi } from "vitest";
import { startSerialPoll } from "./serialPoll";

afterEach(() => {
  vi.useRealTimers();
});

describe("startSerialPoll", () => {
  it("never overlaps a slow poll with the next interval", async () => {
    vi.useFakeTimers();
    let running = 0;
    let maxRunning = 0;
    let calls = 0;
    let finish!: () => void;
    const gate = new Promise<void>((resolve) => { finish = resolve; });

    const stop = startSerialPoll(async () => {
      calls += 1;
      running += 1;
      maxRunning = Math.max(maxRunning, running);
      await gate;
      running -= 1;
    }, 100);

    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(1000);
    expect(calls).toBe(1);
    expect(maxRunning).toBe(1);

    finish();
    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(99);
    expect(calls).toBe(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(calls).toBe(2);
    expect(maxRunning).toBe(1);
    stop();
  });

  it("marks an in-flight result stale after stop and schedules nothing else", async () => {
    vi.useFakeTimers();
    let finish!: () => void;
    const gate = new Promise<void>((resolve) => { finish = resolve; });
    let currentAfterAwait = true;
    let calls = 0;

    const stop = startSerialPoll(async (isCurrent) => {
      calls += 1;
      await gate;
      currentAfterAwait = isCurrent();
    }, 50);

    await Promise.resolve();
    stop();
    finish();
    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(500);

    expect(currentAfterAwait).toBe(false);
    expect(calls).toBe(1);
  });

  it("continues polling after a rejected request", async () => {
    vi.useFakeTimers();
    let calls = 0;
    const stop = startSerialPoll(async () => {
      calls += 1;
      if (calls === 1) throw new Error("offline");
    }, 25);

    await Promise.resolve();
    await vi.advanceTimersByTimeAsync(25);
    expect(calls).toBe(2);
    stop();
  });
});
