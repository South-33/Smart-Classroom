import { expect, it } from "vitest";
import { DelegateTrial } from "./trackerPolicy";

it("leaves a GPU that meets the camera frame budget alone", () => {
  const trial = new DelegateTrial("GPU");
  for (const ms of [150, 12, 14, 13, 90, 90]) expect(trial.observe(ms, 1)).toBeNull();
});

it("keeps a clearly faster CPU after a bounded real-face comparison", () => {
  const trial = new DelegateTrial("GPU");
  for (const ms of [150, 95, 100]) expect(trial.observe(ms, 1)).toBeNull();
  expect(trial.observe(90, 1)).toBe("CPU");
  for (const ms of [286, 15, 16, 14, 200]) expect(trial.observe(ms, 1)).toBeNull();
});

it("abandons an expensive warm CPU trial and never oscillates", () => {
  const trial = new DelegateTrial("GPU");
  for (let i = 0; i < 3; i++) trial.observe(100, 1);
  expect(trial.observe(100, 1)).toBe("CPU");
  expect(trial.observe(400, 1)).toBeNull();
  expect(trial.observe(240, 1)).toBe("GPU");
  for (let i = 0; i < 10; i++) expect(trial.observe(100, 1)).toBeNull();
});

it("requires a meaningful gain and ignores frames without one face", () => {
  const trial = new DelegateTrial("GPU");
  for (let i = 0; i < 10; i++) expect(trial.observe(100, i % 2 ? 0 : 2)).toBeNull();
  for (let i = 0; i < 3; i++) trial.observe(100, 1);
  expect(trial.observe(100, 1)).toBe("CPU");
  for (let i = 0; i < 3; i++) expect(trial.observe(96, 1)).toBeNull();
  expect(trial.observe(96, 1)).toBe("GPU");
});
