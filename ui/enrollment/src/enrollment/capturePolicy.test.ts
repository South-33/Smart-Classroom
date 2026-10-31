import { describe, expect, it } from "vitest";
import { faceFitsOval, frameReady, framingHeat, lightingIssue, motionReady, poseHeat, poseMatches, STUDENT_CAPTURE_POSES } from "./capturePolicy";
import type { FaceGuidanceResult } from "../faceGuidance";

const face: FaceGuidanceResult = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1,
  scale: 0.4, centerOffset: 0.05,
  meanLuma: 100, darkRatio: 0.01, brightRatio: 0.01, blurScore: 150,
  bounds: { minX: 0.35, maxX: 0.65, minY: 0.25, maxY: 0.75 },
};

describe("student capture policy", () => {
  it("captures neutral front plus the visible up/left/right views", () => {
    expect(STUDENT_CAPTURE_POSES).toEqual(["frontal", "vertical", "left_34", "right_34"]);
  });

  it("checks framing, face size and light before sharpness", () => {
    expect(frameReady({ ...face, scale: .24 }, true)).toBe(true);
    expect(frameReady({ ...face, scale: .18 }, true)).toBe(false);
    expect(frameReady({ ...face, darkRatio: .6 }, true)).toBe(false);
    expect(frameReady({ ...face, brightRatio: .4 }, true)).toBe(false);
    expect(frameReady({ ...face, meanLuma: 40 }, true)).toBe(false);
    expect(frameReady({ ...face, meanLuma: 220 }, true)).toBe(false);
    expect(frameReady(face, false)).toBe(false);
  });

  it("uses one consistent lighting window", () => {
    expect(lightingIssue(face)).toBeNull();
    expect(lightingIssue({ ...face, meanLuma: 40 })).toBe("dark");
    expect(lightingIssue({ ...face, meanLuma: 220 })).toBe("bright");
  });

  it("rejects a face that is still moving without a hold timer", () => {
    const previous = { ...face, yaw: 0 };
    expect(motionReady({ ...face, yaw: 1 }, previous, 33.3)).toBe(true);
    expect(motionReady({ ...face, yaw: 2 }, previous, 33.3)).toBe(false);
    expect(motionReady({ ...face, bounds: { ...face.bounds, minX: .38, maxX: .68 } }, previous, 33.3)).toBe(false);
  });

  it("requires the visible portrait oval", () => {
    expect(faceFitsOval(face, 1280, 720, 300, 400)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: 0.51, maxX: 0.81, minY: 0.25, maxY: 0.75 },
    }, 1280, 720, 300, 400)).toBe(false);
    expect(frameReady(face, false)).toBe(false);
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
    expect(frameReady({ ...face, yaw: -25 }, true)).toBe(true);
    expect(frameReady(face, false)).toBe(false);
  });
});
