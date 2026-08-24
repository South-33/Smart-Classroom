import { describe, expect, it } from "vitest";
import { coverSize } from "./cameraPreview";

describe("camera preview cover sizing", () => {
  it("fills a portrait phone with a landscape camera stream", () => {
    expect(coverSize(390, 844, 1920, 1080)).toEqual({ width: 1501, height: 844 });
  });

  it("fills the width when a portrait stream is narrower than its stage", () => {
    expect(coverSize(430, 800, 1080, 1920)).toEqual({ width: 450, height: 800 });
  });

  it("waits for real element and media dimensions", () => {
    expect(coverSize(390, 844, 0, 0)).toBeNull();
  });
});
