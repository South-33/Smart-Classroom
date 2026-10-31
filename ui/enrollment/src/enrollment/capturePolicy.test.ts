import { describe, expect, it } from "vitest";
import { captureQualityOk, faceFitsOval, framingHeat, ovalQualityOk, poseHeat, poseReady, STUDENT_CAPTURE_POSES } from "./capturePolicy";
import type { FaceGuidanceResult } from "../faceGuidance";

const face: FaceGuidanceResult = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1,
  scale: 0.4, centerOffset: 0.05,
  darkRatio: 0.01, brightRatio: 0.01, blurScore: 100,
  bounds: { minX: 0.35, maxX: 0.65, minY: 0.25, maxY: 0.75 },
};

describe("student capture policy", () => {
  it("captures neutral front plus the visible up/left/right views", () => {
    expect(STUDENT_CAPTURE_POSES).toEqual(["frontal", "vertical", "left_34", "right_34"]);
  });

  it("keeps the browser gate to capture usability", () => {
    expect(captureQualityOk({ ...face, scale: .24 })).toBe(true);
    expect(captureQualityOk({ ...face, scale: .18 })).toBe(false);
    expect(captureQualityOk({ ...face, blurScore: 12 })).toBe(false);
    expect(captureQualityOk({ ...face, darkRatio: .6 })).toBe(false);
    expect(captureQualityOk({ ...face, brightRatio: .4 })).toBe(false);
  });

  it("requires the visible portrait oval", () => {
    expect(faceFitsOval(face, 1280, 720, 300, 400)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: 0.51, maxX: 0.81, minY: 0.25, maxY: 0.75 },
    }, 1280, 720, 300, 400)).toBe(false);
    expect(poseReady(face, "frontal", false)).toBe(false);
  });

  it("does not reject a centered face because bounding-box corners exceed the oval", () => {
    const centeredTurn = {
      ...face,
      centerOffset: 0.12,
      bounds: { minX: 0.27, maxX: 0.67, minY: 0.31, maxY: 0.71 },
    };
    expect(faceFitsOval(centeredTurn, 720, 1280, 300, 380)).toBe(true);
  });

  it("uses neutral-relative side and chin-up targets", () => {
    const neutral = { yaw: 5, pitch: 4, roll: 1 };
    expect(poseReady({ ...face, yaw: 18 }, "right_34", true, true, neutral)).toBe(false);
    expect(poseReady({ ...face, yaw: 24 }, "right_34", true, true, neutral)).toBe(true);
    expect(poseReady({ ...face, yaw: -12 }, "left_34", true, true, neutral)).toBe(true);
    expect(poseReady({ ...face, pitch: 18 }, "vertical", true, true, neutral)).toBe(false);
    expect(poseReady({ ...face, pitch: 23 }, "vertical", true, true, neutral)).toBe(true);
  });

  it("keeps live heat below green completion", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    expect(framingHeat(face, true)).toBeLessThan(.5);
    expect(poseHeat({ ...face, pitch: 22 }, "vertical", true, neutral)).toBeLessThan(.5);
    expect(poseHeat({ ...face, pitch: 22 }, "vertical", false, neutral)).toBe(0);
  });

  it("keeps framing feedback independent from pose", () => {
    expect(ovalQualityOk({ ...face, yaw: -25 }, true)).toBe(true);
    expect(ovalQualityOk(face, false)).toBe(false);
  });
});
