import { expect, it } from "vitest";
import type { FaceGuidanceResult } from "../faceGuidance";
import { createPoseSmoother } from "./smoothPose";

const face: FaceGuidanceResult = {
  yaw: 0, pitch: 0, roll: 0, faceCount: 1, scale: .4, centerOffset: .04,
  darkRatio: 0, brightRatio: 0, blurScore: 0,
  bounds: { minX: .3, maxX: .7, minY: .25, maxY: .75 },
};

it("damps stationary pose noise but follows a deliberate turn", () => {
  const smooth = createPoseSmoother();
  const results: number[] = [];
  for (let i = 0; i < 40; i++) {
    results.push(smooth.next({ ...face, yaw: i % 2 ? 3 : -3 }, null, i * 33).face.yaw);
  }
  // Last 20 output frames should be much quieter than the ±3° raw signal.
  expect(Math.max(...results.slice(20)) - Math.min(...results.slice(20))).toBeLessThan(2);
  let last = 0;
  for (let i = 40; i < 46; i++) {
    last = smooth.next({ ...face, yaw: 24 }, null, i * 33).face.yaw;
  }
  expect(last).toBeGreaterThan(16);
  expect(last).toBeLessThanOrEqual(24);
});

it("resets immediately after a missing face or a long gap", () => {
  const smooth = createPoseSmoother();
  smooth.next({ ...face, yaw: -25 }, null, 100);
  smooth.next({ ...face, yaw: -25 }, null, 133);
  expect(smooth.next({ ...face, faceCount: 0 }, null, 166).points).toBeNull();
  expect(smooth.next({ ...face, yaw: 22 }, null, 200).face.yaw).toBe(22);
  expect(smooth.next({ ...face, yaw: -10 }, null, 800).face.yaw).toBe(-10);
});

it("steadies visible framing without modifying the source measurements", () => {
  const smooth = createPoseSmoother();
  smooth.next(face, null, 100);
  const source = { ...face, scale: .6, centerOffset: .2, bounds: {
    minX: .1, maxX: .9, minY: .2, maxY: .8,
  } };
  const shown = smooth.next(source, null, 133).face;
  expect(shown.scale).toBeGreaterThan(.4);
  expect(shown.scale).toBeLessThan(.6);
  expect(shown.bounds.minX).toBeGreaterThan(.1);
  expect(source.scale).toBe(.6);
  expect(source.bounds.minX).toBe(.1);
});
