import { describe, expect, it } from "vitest";
import { campusDate, formatBytes, formatDuration } from "./lib";

describe("portal display helpers", () => {
  it("uses the campus day instead of the browser timezone", () => {
    expect(campusDate(new Date("2026-10-07T17:01:00.000Z"))).toBe("2026-10-08");
  });

  it("keeps duration labels compact", () => {
    expect(formatDuration(12)).toBe("12s");
    expect(formatDuration(125)).toBe("2m");
    expect(formatDuration(3720)).toBe("1h 2m");
  });

  it("formats storage without pretending missing values are zero", () => {
    expect(formatBytes(undefined)).toBe("—");
    expect(formatBytes(0)).toBe("0 MB");
    expect(formatBytes(2 * 1024 ** 3)).toBe("2.0 GB");
  });
});
