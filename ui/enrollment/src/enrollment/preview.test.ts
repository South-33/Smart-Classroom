import { describe, expect, it } from "vitest";
import { coverSize } from "./preview";

describe("camera preview cover sizing", () => {
  it("fills a portrait phone viewport without relying on object-fit", () => {
    expect(coverSize(720, 1280, 390, 844)).toEqual({ width: 475, height: 844 });
  });

  it("fills a portrait viewport from a landscape camera without letterboxing", () => {
    expect(coverSize(1920, 1080, 390, 844)).toEqual({ width: 1501, height: 844 });
  });

  it("keeps a matching laptop camera at native viewport size", () => {
    expect(coverSize(1280, 720, 1280, 720)).toEqual({ width: 1280, height: 720 });
  });
});
