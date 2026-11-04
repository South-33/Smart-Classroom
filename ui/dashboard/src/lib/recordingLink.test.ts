import { describe, expect, it } from "vitest";
import { recordingDeepLink } from "./recordingLink";

describe("recordingDeepLink", () => {
  it("parses an exact saved-recording target", () => {
    expect(recordingDeepLink(
      "?page=recordings&session=20261104_141500_deadbeef&at=12.34&wall=1793776500123.5",
    )).toEqual({
      sessionId: "20261104_141500_deadbeef",
      atSeconds: 12.34,
      atMs: 1793776500123.5,
    });
  });

  it("rejects incomplete or invalid recording coordinates", () => {
    expect(recordingDeepLink("?page=recordings&session=x&at=3")).toBeNull();
    expect(recordingDeepLink("?page=recordings&session=x&at=-1&wall=10")).toBeNull();
    expect(recordingDeepLink("?page=health&session=x&at=3&wall=10")).toBeNull();
  });
});
