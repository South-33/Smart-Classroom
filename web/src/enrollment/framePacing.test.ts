import { describe, expect, it } from "vitest";
import { shouldAnalyzeMediaFrame } from "./framePacing";

describe("face tracker frame pacing", () => {
  it("uses every frame from 24 and 30 FPS cameras", () => {
    expect(shouldAnalyzeMediaFrame(1 / 24, 0)).toBe(true);
    expect(shouldAnalyzeMediaFrame(1 / 30, 0)).toBe(true);
  });

  it("uses alternating frames from a 60 FPS camera", () => {
    expect(shouldAnalyzeMediaFrame(1 / 60, 0)).toBe(false);
    expect(shouldAnalyzeMediaFrame(2 / 60, 0)).toBe(true);
  });

  it("rejects duplicate and backward media timestamps", () => {
    expect(shouldAnalyzeMediaFrame(1, 1)).toBe(false);
    expect(shouldAnalyzeMediaFrame(0.9, 1)).toBe(false);
  });
});
