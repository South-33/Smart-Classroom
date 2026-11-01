import { describe, expect, it } from "vitest";
import {
  laplacianVariance,
  MIN_FACE_FOCUS,
  MIN_LATER_FACE_FOCUS,
  qualityIssue,
  requiredFaceFocus,
} from "./quality";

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

describe("inner-face quality gate", () => {
  it("rejects clipping instead of absolute skin brightness", () => {
    expect(qualityIssue({ focus: 200, darkRatio: .11, brightRatio: 0 })).toBeNull();
    expect(qualityIssue({ focus: 200, darkRatio: .31, brightRatio: 0 })).toBe("dark");
    expect(qualityIssue({ focus: 200, darkRatio: 0, brightRatio: .19 })).toBeNull();
    expect(qualityIssue({ focus: 200, darkRatio: 0, brightRatio: .21 })).toBe("bright");
  });

  it("keeps later poses reasonably close to the accepted frontal detail", () => {
    expect(requiredFaceFocus(null)).toBe(MIN_LATER_FACE_FOCUS);
    expect(requiredFaceFocus(107)).toBe(MIN_LATER_FACE_FOCUS);
    expect(requiredFaceFocus(120)).toBe(78);
    expect(requiredFaceFocus(135)).toBeCloseTo(87.75);
    expect(requiredFaceFocus(295)).toBeCloseTo(191.75);
    expect(requiredFaceFocus(500)).toBe(200);
  });

  it("rejects featureless, defocused and motion-smeared crops", () => {
    const side = 160;
    const sharp = pattern(side);
    const defocused = smear(smear(sharp, side, 8), side, 8, true);
    const moving = smear(sharp, side, 14, true);
    expect(laplacianVariance(sharp, side)).toBeGreaterThan(MIN_FACE_FOCUS);
    expect(laplacianVariance(defocused, side)).toBeLessThan(MIN_FACE_FOCUS);
    expect(laplacianVariance(moving, side)).toBeLessThan(MIN_FACE_FOCUS);
    expect(laplacianVariance(new Float32Array(side * side).fill(100), side)).toBe(0);
  });
});
