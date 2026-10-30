import { describe, expect, it } from "vitest";
import { isSweepFrameStable, STUDENT_CAPTURE_POSES } from "./capturePolicy";

describe("sweep capture policy", () => {
  it("requires only front and gentle left/right angles", () => {
    expect(STUDENT_CAPTURE_POSES).toEqual(["frontal", "left_34", "right_34"]);
  });
  it("matches the Jetson browser-pose trust boundary", () => {
    expect(isSweepFrameStable(0.049)).toBe(true);
    expect(isSweepFrameStable(0.05)).toBe(true);
    expect(isSweepFrameStable(0.051)).toBe(false);
  });
});
