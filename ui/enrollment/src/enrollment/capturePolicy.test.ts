import { describe, expect, it } from "vitest";
import { captureMotionSteady, captureQualityOk, faceFitsOval, framingHeat, headSpeedDegreesPerSecond, isSweepFrameStable, MAX_CAPTURE_HEAD_SPEED, ovalQualityOk, poseHeat, poseReady, STUDENT_CAPTURE_POSES } from "./capturePolicy";
import type { FaceGuidanceResult } from "../faceGuidance";

const face: FaceGuidanceResult = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1,
  scale: 0.4, centerOffset: 0.05, brightnessMean: 130, brightnessStd: 35,
  blurScore: 100, stability: 0.008,
  bounds: { minX: 0.35, maxX: 0.65, minY: 0.25, maxY: 0.75 },
};

describe("sweep capture policy", () => {
  it("captures a hidden neutral front and the three visible up/left/right angles", () => {
    expect(STUDENT_CAPTURE_POSES).toEqual(["frontal", "vertical", "left_34", "right_34"]);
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
    expect(poseReady({ ...face, pitch: 22 }, "vertical")).toBe(true);
    expect(poseReady(face, "vertical")).toBe(false);
  });
  it("checks the visible portrait oval, not merely the raw camera frame", () => {
    expect(faceFitsOval(face, 1280, 720, 300, 400)).toBe(true);
    expect(faceFitsOval({
      ...face, bounds: { minX: 0.51, maxX: 0.81, minY: 0.25, maxY: 0.75 },
    }, 1280, 720, 300, 400)).toBe(false);
    expect(poseReady(face, "frontal", false)).toBe(false);
  });
  it("does not reject a centered face merely because rectangle corners lie outside an oval", () => {
    const centeredTurn = {
      ...face,
      centerOffset: 0.12,
      bounds: { minX: 0.27, maxX: 0.67, minY: 0.31, maxY: 0.71 },
    };
    expect(faceFitsOval(centeredTurn, 720, 1280, 300, 380)).toBe(true);
    expect(faceFitsOval({
      ...centeredTurn, bounds: { minX: 0.01, maxX: 0.30, minY: 0.31, maxY: 0.71 },
    }, 720, 1280, 300, 380)).toBe(false);
  });
  it("keeps framing feedback independent from pose and capture motion checks", () => {
    const moving = { ...face, yaw: -22, stability: 0.12 };
    expect(ovalQualityOk(moving, true)).toBe(true);
    expect(ovalQualityOk(moving, false)).toBe(false);
    expect(ovalQualityOk({ ...moving, scale: 0.1 }, true)).toBe(false);
    expect(poseReady(moving, "left_34")).toBe(true);
    expect(isSweepFrameStable(moving.stability)).toBe(false);
    expect(poseReady({ ...moving, blurScore: 12 }, "left_34")).toBe(false);
  });
  it("only makes a dot fully green after its photo passes validation", () => {
    const upward = { ...face, pitch: 21 };
    expect(poseHeat(upward, "vertical", false)).toBe(0);
    expect(poseHeat(upward, "vertical", true)).toBe(0.8);
    expect(poseHeat(face, "vertical", true)).toBeLessThan(0.8);
    expect(poseReady({ ...upward, blurScore: 12 }, "vertical")).toBe(false);
  });
  it("requires distinct views relative to a neutral frontal capture", () => {
    const neutral = { yaw: 5, pitch: 4 };
    expect(poseReady({ ...face, yaw: 18 }, "right_34", true, true, neutral)).toBe(false);
    expect(poseReady({ ...face, yaw: 24 }, "right_34", true, true, neutral)).toBe(true);
    expect(poseReady({ ...face, yaw: -18 }, "left_34", true, true, neutral)).toBe(true);
    expect(poseReady({ ...face, pitch: 19 }, "vertical", true, true, neutral)).toBe(false);
    expect(poseReady({ ...face, pitch: 23 }, "vertical", true, true, neutral)).toBe(true);
  });
  it("holds fast turns until their angular velocity is safe for capture", () => {
    const prior = { yaw: 0, pitch: 0 };
    expect(headSpeedDegreesPerSecond(prior, { yaw: 18, pitch: 0 }, 100)).toBeGreaterThan(MAX_CAPTURE_HEAD_SPEED);
    expect(headSpeedDegreesPerSecond(prior, { yaw: 18, pitch: 0 }, 1500)).toBeLessThan(MAX_CAPTURE_HEAD_SPEED);
    expect(headSpeedDegreesPerSecond(null, prior, 100)).toBe(Infinity);
  });
  it("uses motion per second so 30 and 60 FPS have the same capture boundary", () => {
    expect(captureMotionSteady(5, .001, 1000 / 30)).toBe(true);
    expect(captureMotionSteady(5, .0005, 1000 / 60)).toBe(true);
    expect(captureMotionSteady(5, .006, 1000 / 30)).toBe(false);
    expect(captureMotionSteady(5, .003, 1000 / 60)).toBe(false);
    expect(captureMotionSteady(60, .0001, 33)).toBe(false);
    expect(captureMotionSteady(Infinity, 0, 33)).toBe(false);
  });
  it("warms the oval as distance improves without showing capture success", () => {
    expect(framingHeat({ ...face, scale: .1 }, true)).toBeLessThan(framingHeat({ ...face, scale: .2 }, true));
    expect(framingHeat(face, true)).toBe(.8);
    expect(framingHeat({ ...face, faceCount: 2 }, true)).toBe(0);
    expect(framingHeat({ ...face, brightnessMean: 20 }, true)).toBeLessThan(.8);
  });
});
