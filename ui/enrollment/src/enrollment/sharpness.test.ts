import { describe, expect, it } from "vitest";
import { laplacianVariance, MIN_FACE_FOCUS, requiredFaceFocus } from "./sharpness";

function pattern(side: number): Float32Array {
  return Float32Array.from({ length: side * side }, (_, i) =>
    (Math.floor((i % side) / 5) + Math.floor(Math.floor(i / side) / 7)) % 2 ? 190 : 60);
}

function smear(source: Float32Array, side: number, radius: number, horizontal = false) {
  const out = new Float32Array(source.length);
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) {
    let sum = 0, count = 0;
    for (let i = -radius; i <= radius; i++) {
      const xx = horizontal ? x + i : x;
      const yy = horizontal ? y : y + i;
      if (xx >= 0 && xx < side && yy >= 0 && yy < side) {
        sum += source[yy * side + xx];
        count++;
      }
    }
    out[y * side + x] = sum / count;
  }
  return out;
}

describe("real-photo sharpness gate", () => {
  it("keeps later poses reasonably close to the accepted frontal detail", () => {
    expect(requiredFaceFocus(null)).toBe(MIN_FACE_FOCUS);
    expect(requiredFaceFocus(120)).toBe(MIN_FACE_FOCUS);
    expect(requiredFaceFocus(295)).toBeCloseTo(191.75);
    expect(requiredFaceFocus(500)).toBe(200);
  });
  it("rejects a featureless or out-of-focus face crop", () => {
    const side = 160;
    const sharp = pattern(side);
    const defocused = smear(smear(sharp, side, 8), side, 8, true);
    expect(laplacianVariance(sharp, side)).toBeGreaterThan(MIN_FACE_FOCUS);
    expect(laplacianVariance(defocused, side)).toBeLessThan(MIN_FACE_FOCUS);
    expect(laplacianVariance(new Float32Array(side * side).fill(100), side)).toBe(0);
  });
  it("rejects horizontal motion smear without changing illumination", () => {
    const side = 160;
    const sharp = pattern(side);
    const moving = smear(sharp, side, 14, true);
    expect(laplacianVariance(moving, side)).toBeLessThan(MIN_FACE_FOCUS);
    const mean = (image: Float32Array) => image.reduce((s, v) => s + v, 0) / image.length;
    expect(Math.abs(mean(moving) - mean(sharp))).toBeLessThan(2);
  });
});
