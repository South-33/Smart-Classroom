import { describe, expect, it } from "vitest";
import { faceFitsOval, framingHeat, geometryReady, poseDirection, poseHeat, poseMatches, STUDENT_CAPTURE_POSES } from "./capturePolicy";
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

  it("requires the visible portrait oval", () => {
    expect(faceFitsOval(face, 1280, 720, 300, 400)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: 0.51, maxX: 0.81, minY: 0.25, maxY: 0.75 },
    }, 1280, 720, 300, 400)).toBe(false);
    expect(geometryReady(face, false)).toBe(false);
  });

  it("maps a full-screen cover preview into the centered oval", () => {
    expect(faceFitsOval(face, 720, 1280, 300, 400, 390, 844)).toBe(true);
    expect(faceFitsOval({
      ...face,
      bounds: { minX: .199, maxX: .758, minY: .417, maxY: .818 },
    }, 720, 1280, 308, 395, 390, 844)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: .65, maxX: .95, minY: .25, maxY: .75 },
    }, 720, 1280, 300, 400, 390, 844)).toBe(false);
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

  it("allows a small chin drift during a valid side turn", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    expect(poseMatches({ ...face, yaw: 25, pitch: 15 }, "right_34", neutral)).toBe(true);
    expect(poseMatches({ ...face, yaw: 25, pitch: 15.1 }, "right_34", neutral)).toBe(false);
  });

  it("distinguishes approaching a pose from overshooting it", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    expect(poseDirection({ ...face, yaw: 12 }, "right_34", neutral)).toBe("approach");
    expect(poseDirection({ ...face, yaw: 25 }, "right_34", neutral)).toBe("target");
    expect(poseDirection({ ...face, yaw: 34 }, "right_34", neutral)).toBe("overshoot");
    expect(poseDirection({ ...face, yaw: -12 }, "left_34", neutral)).toBe("approach");
    expect(poseDirection({ ...face, yaw: -34 }, "left_34", neutral)).toBe("overshoot");
    expect(poseDirection({ ...face, pitch: 34 }, "vertical", neutral)).toBe("overshoot");
  });

  it("keeps live heat below green completion", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    expect(framingHeat(face, true)).toBeLessThan(.5);
    expect(poseHeat({ ...face, pitch: 22 }, "vertical", true, neutral)).toBeLessThan(.5);
    expect(poseHeat({ ...face, pitch: 22 }, "vertical", false, neutral)).toBe(0);
  });

  it("holds heat steady across the valid pose band and cools on either side", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    const right20 = poseHeat({ ...face, yaw: 20 }, "right_34", true, neutral);
    const right25 = poseHeat({ ...face, yaw: 25 }, "right_34", true, neutral);
    const right30 = poseHeat({ ...face, yaw: 30 }, "right_34", true, neutral);
    expect(right20).toBeCloseTo(right25);
    expect(right30).toBeCloseTo(right25);
    expect(poseHeat({ ...face, yaw: 15 }, "right_34", true, neutral)).toBeLessThan(right20);
    expect(poseHeat({ ...face, yaw: 35 }, "right_34", true, neutral)).toBeLessThan(right30);
    expect(poseHeat({ ...face, yaw: 10 }, "right_34", true, neutral))
      .toBeLessThan(poseHeat({ ...face, yaw: 15 }, "right_34", true, neutral));
    expect(poseHeat({ ...face, yaw: 40 }, "right_34", true, neutral))
      .toBeLessThan(poseHeat({ ...face, yaw: 35 }, "right_34", true, neutral));
  });

  it("ignores small cross-axis tracker noise in heat", () => {
    const neutral = { yaw: 0, pitch: 0, roll: 0 };
    const centered = poseHeat({ ...face, yaw: 25 }, "right_34", true, neutral);
    expect(poseHeat({ ...face, yaw: 25, pitch: 6, roll: -5 }, "right_34", true, neutral))
      .toBeCloseTo(centered);
    expect(poseHeat({ ...face, yaw: 25, pitch: 18 }, "right_34", true, neutral)).toBeLessThan(centered);
  });

  it("keeps framing feedback independent from pose", () => {
    expect(geometryReady({ ...face, yaw: -25 }, true)).toBe(true);
    expect(geometryReady(face, false)).toBe(false);
  });
});
