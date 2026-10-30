import { describe, expect, it } from "vitest";
import { captureFeedback, captureQualityOk, faceFitsOval, isSweepFrameStable, poseReady, STUDENT_CAPTURE_POSES } from "./capturePolicy";
import type { FaceGuidanceResult } from "../faceGuidance";

const face: FaceGuidanceResult = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1,
  scale: 0.4, centerOffset: 0.05, brightnessMean: 130, brightnessStd: 35,
  blurScore: 100, stability: 0.008,
  bounds: { minX: 0.35, maxX: 0.65, minY: 0.25, maxY: 0.75 },
};

describe("sweep capture policy", () => {
  it("requires only front and gentle left/right angles", () => {
    expect(STUDENT_CAPTURE_POSES).toEqual(["frontal", "left_34", "right_34"]);
  });
  it("matches the Jetson browser-pose trust boundary", () => {
    expect(isSweepFrameStable(0.049)).toBe(true);
    expect(isSweepFrameStable(0.05)).toBe(true);
    expect(isSweepFrameStable(0.051)).toBe(false);
  });
  it("allows normal distance variation but rejects blurry or off-screen faces", () => {
    expect(captureQualityOk({ ...face, scale: 0.24 })).toBe(true);
    expect(captureQualityOk({ ...face, scale: 0.65 })).toBe(true);
    expect(captureQualityOk({ ...face, scale: 0.18 })).toBe(false);
    expect(captureQualityOk({ ...face, blurScore: 12 })).toBe(false);
    expect(captureQualityOk({ ...face, centerOffset: 0.3 })).toBe(false);
  });
  it("only turns a dot green when its own angle and quality pass", () => {
    expect(poseReady(face, "frontal")).toBe(true);
    expect(poseReady(face, "left_34")).toBe(false);
    expect(poseReady({ ...face, yaw: -22 }, "left_34")).toBe(true);
    expect(poseReady({ ...face, yaw: -22, blurScore: 12 }, "left_34")).toBe(false);
    expect(captureFeedback({ ...face, yaw: -22 }, "left_34").heat).toBeGreaterThan(
      captureFeedback(face, "left_34").heat,
    );
  });
  it("checks the visible portrait oval, not merely the raw camera frame", () => {
    expect(faceFitsOval(face, 1280, 720, 300, 400)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: 0.51, maxX: 0.81, minY: 0.25, maxY: 0.75 },
    }, 1280, 720, 300, 400)).toBe(false);
    expect(poseReady(face, "frontal", false)).toBe(false);
  });
});
