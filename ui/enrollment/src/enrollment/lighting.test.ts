import { describe, expect, it } from "vitest";
import { lightingIssue } from "./lighting";

describe("inner-face lighting gate", () => {
  it("rejects clipping instead of absolute skin brightness", () => {
    expect(lightingIssue({ darkRatio: .11, brightRatio: 0 })).toBeNull();
    expect(lightingIssue({ darkRatio: .31, brightRatio: 0 })).toBe("dark");
    expect(lightingIssue({ darkRatio: 0, brightRatio: .19 })).toBeNull();
    expect(lightingIssue({ darkRatio: 0, brightRatio: .21 })).toBe("bright");
  });
});
