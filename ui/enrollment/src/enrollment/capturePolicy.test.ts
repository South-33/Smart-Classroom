import { describe, expect, it } from "vitest";
import { faceFitsOval, framingHeat, geometryReady, movingFast, poseHeat, poseMatches, STUDENT_CAPTURE_POSES } from "./capturePolicy";
import type { FaceGuidanceResult } from "../faceGuidance";

const face: FaceGuidanceResult = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1,
  scale: 0.4, centerOffset: 0.05,
  blurScore: 150,
  bounds: { minX: 0.35, maxX: 0.65, minY: 0.25, maxY: 0.75 },
};

describe("student capture policy", () => {
  it("captures neutral front plus the visible up/left/right views", () => {
    expect(STUDENT_CAPTURE_POSES).toEqual(["frontal", "vertical", "left_34", "right_34"]);
  });

  it("checks only geometry before pose and image quality", () => {
    expect(geometryReady({ ...face, scale: .24 }, true)).toBe(true);
    expect(geometryReady({ ...face, scale: .18 }, true)).toBe(false);
    expect(geometryReady(face, false)).toBe(false);
  });

  it("classifies fast tracker motion for blur feedback", () => {
    const previous = { ...face, yaw: 0 };
    expect(movingFast({ ...face, yaw: 3 }, previous, 33.3)).toBe(false);
    expect(movingFast({ ...face, yaw: 4 }, previous, 33.3)).toBe(true);
    expect(movingFast({ ...face, bounds: { ...face.bounds, minX: .38, maxX: .68 } }, previous, 33.3)).toBe(true);
  });

  it("requires the visible portrait oval", () => {
    expect(faceFitsOval(face, 1280, 720, 300, 400)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: 0.51, maxX: 0.81, minY: 0.25, maxY: 0.75 },
    }, 1280, 720, 300, 400)).toBe(false);
    expect(geometryReady(face, false)).toBe(false);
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
    expect(poseMatches({ ...face, yaw: 18 }, "right_34", neutral)).toBe(false);
    expect(poseMatches({ ...face, yaw: 25 }, "right_34", neutral)).toBe(true);
    expect(poseMatches({ ...face, yaw: -15 }, "left_34", neutral)).toBe(true);
    expect(poseMatches({ ...face, pitch: 15 }, "vertical", neutral)).toBe(false);
    expect(poseMatches({ ...face, pitch: 24 }, "vertical", neutral)).toBe(true);
  });

  it("keeps live heat below green completion", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    expect(framingHeat(face, true)).toBeLessThan(.5);
    expect(poseHeat({ ...face, pitch: 22 }, "vertical", true, neutral)).toBeLessThan(.5);
    expect(poseHeat({ ...face, pitch: 22 }, "vertical", false, neutral)).toBe(0);
  });

  it("keeps framing feedback independent from pose", () => {
    expect(geometryReady({ ...face, yaw: -25 }, true)).toBe(true);
    expect(geometryReady(face, false)).toBe(false);
  });
});
