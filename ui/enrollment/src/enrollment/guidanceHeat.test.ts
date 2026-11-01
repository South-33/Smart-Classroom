import { describe, expect, it } from "vitest";
import { guidanceHue, smoothGuidanceHeat } from "./guidanceHeat";

describe("guidance heat presentation", () => {
  it("smooths tracker jitter without changing the target", () => {
    const first = smoothGuidanceHeat(.30, .36, 33.3);
    const second = smoothGuidanceHeat(first, .30, 33.3);
    expect(first).toBeGreaterThan(.30);
    expect(first).toBeLessThan(.36);
    expect(second).toBeGreaterThan(.30);
    expect(second).toBeLessThan(first);
  });

  it("responds quickly enough to a real direction change", () => {
    let value = .08;
    for (let i = 0; i < 3; i++) value = smoothGuidanceHeat(value, .48, 33.3);
    expect(value).toBeGreaterThan(.39);
  });

  it("cools more slowly than it warms so stationary tracker noise does not flicker", () => {
    const warmed = smoothGuidanceHeat(.2, .4, 33.3) - .2;
    const cooled = .4 - smoothGuidanceHeat(.4, .2, 33.3);
    expect(warmed).toBeGreaterThan(cooled);
  });

  it("keeps completion green reserved above live guidance", () => {
    expect(guidanceHue(.48)).toBe(60);
    expect(guidanceHue(0)).toBe(0);
  });
});
