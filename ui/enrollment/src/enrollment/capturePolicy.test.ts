import { describe, expect, it } from "vitest";
import { isSweepFrameStable } from "./capturePolicy";

describe("sweep capture policy", () => {
  it("matches the Jetson browser-pose trust boundary", () => {
    expect(isSweepFrameStable(0.049)).toBe(true);
    expect(isSweepFrameStable(0.05)).toBe(true);
    expect(isSweepFrameStable(0.051)).toBe(false);
  });
});
