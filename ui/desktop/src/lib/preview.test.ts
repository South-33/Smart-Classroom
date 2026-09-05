import { describe, expect, it } from "vitest";
import type { PreviewPacket } from "../api";
import { acceptsPreviewPacket, previewCursor, type PreviewCursor } from "./preview";

function packet(overrides: Partial<PreviewPacket> = {}): PreviewPacket {
  return {
    dataUrl: "data:image/jpeg;base64,AA==",
    generation: "a".repeat(48),
    sequence: 12,
    frameIndex: 6,
    capturedAtNs: "9007199254740993123",
    publishedAtNs: "9007199254740993999",
    sourceAgeMs: 42.5,
    requestMs: 18.25,
    ...overrides,
  };
}

describe("preview packet ordering", () => {
  it("accepts the first valid frame and preserves opaque nanosecond timestamps", () => {
    const first = packet();
    expect(acceptsPreviewPacket({}, first)).toBe(true);
    expect(first.capturedAtNs).toBe("9007199254740993123");
    expect(first.publishedAtNs).toBe("9007199254740993999");
  });

  it("rejects equal or regressing sequences within one server generation", () => {
    const cursor: PreviewCursor = { generation: "a".repeat(48), sequence: 12 };
    expect(acceptsPreviewPacket(cursor, packet({ sequence: 12 }))).toBe(false);
    expect(acceptsPreviewPacket(cursor, packet({ sequence: 10 }))).toBe(false);
    expect(acceptsPreviewPacket(cursor, packet({ sequence: 14 }))).toBe(true);
  });

  it("accepts a sequence reset only when the server generation changes", () => {
    const cursor: PreviewCursor = { generation: "a".repeat(48), sequence: 100 };
    const restarted = packet({ generation: "b".repeat(48), sequence: 2 });
    expect(acceptsPreviewPacket(cursor, restarted)).toBe(true);
    expect(previewCursor(restarted)).toEqual({ generation: "b".repeat(48), sequence: 2 });
  });

  it("rejects malformed freshness metadata instead of treating it as live", () => {
    expect(acceptsPreviewPacket({}, packet({ generation: "" }))).toBe(false);
    expect(acceptsPreviewPacket({}, packet({ sourceAgeMs: Number.NaN }))).toBe(false);
    expect(acceptsPreviewPacket({}, packet({ capturedAtNs: "9.5" }))).toBe(false);
  });
});
