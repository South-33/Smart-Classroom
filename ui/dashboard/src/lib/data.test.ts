import { describe, expect, it, vi } from "vitest";
import { clock, elapsedBetween } from "./data";

describe("elapsedBetween", () => {
  it("keeps attendance durations minute-level instead of showing seconds", () => {
    expect(elapsedBetween(100, 159)).toBe("<1m");
    expect(elapsedBetween(100, 161)).toBe("1m");
    expect(elapsedBetween(100, 3761)).toBe("1h 1m");
  });
});

describe("clock", () => {
  it("shows the campus time of recorded attendance events", () => {
    const event = Date.parse("2026-10-19T13:04:00+07:00") / 1000;
    const expected = new Intl.DateTimeFormat(undefined, {
      timeZone: "Asia/Phnom_Penh", hour: "numeric", minute: "2-digit",
    }).format(new Date(event * 1000));
    vi.stubEnv("TZ", "America/Los_Angeles");
    try {
      expect(clock(event)).toBe(expected);
    } finally {
      vi.unstubAllEnvs();
    }
  });
});
