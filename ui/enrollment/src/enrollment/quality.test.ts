import { describe, expect, it } from "vitest";
import {
  laplacianVariance,
  MIN_FACE_FOCUS,
  qualityIssue,
  requiredFaceFocus,
  tileFocusScore,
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
    expect(requiredFaceFocus(null)).toBe(MIN_FACE_FOCUS);
    expect(requiredFaceFocus(90)).toBe(MIN_FACE_FOCUS);
    expect(requiredFaceFocus(135)).toBeCloseTo(70.2);
    expect(requiredFaceFocus(205)).toBeCloseTo(106.6);
    expect(requiredFaceFocus(244)).toBeCloseTo(126.88);
    expect(requiredFaceFocus(295)).toBeCloseTo(153.4);
    expect(requiredFaceFocus(500)).toBe(200);
  });

  it("requires detail in a majority of face tiles without punishing low-texture minorities", () => {
    expect(tileFocusScore([248, 372, 264, 282, 58, 275, 10, 36, 22])).toBe(248);
    expect(tileFocusScore([106, 205, 229, 96, 95, 34, 4, 29, 44])).toBe(95);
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
