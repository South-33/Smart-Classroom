import { describe, expect, it } from "vitest";
import { elapsedBetween } from "./data";

describe("elapsedBetween", () => {
  it("keeps attendance durations minute-level instead of showing seconds", () => {
    expect(elapsedBetween(100, 159)).toBe("<1m");
    expect(elapsedBetween(100, 161)).toBe("1m");
    expect(elapsedBetween(100, 3761)).toBe("1h 1m");
  });
});
