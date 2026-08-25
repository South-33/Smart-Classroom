import { describe, expect, it } from "vitest";
import type { RecordingItem } from "../types";
import {
  buildTimelineEvents,
  buildTimelineSegments,
  mergedCoverageSeconds,
  resolveTimelineTime,
} from "./recordingTimeline";

function recording(overrides: Partial<RecordingItem>): RecordingItem {
  return {
    session_id: String(overrides.session_id ?? "session"),
    started_at: "2026-08-25T08:00:00.000Z",
    duration_seconds: 300,
    playable: true,
    retention_class: "background",
    videos: { A: true, B: true },
    ...overrides,
  };
}

describe("recording timeline", () => {
  it("keeps physical files as continuous timeline segments", () => {
    const segments = buildTimelineSegments([
      recording({ session_id: "a", duration_seconds: 300 }),
      recording({ session_id: "b", started_at: "2026-08-25T08:05:00.000Z", duration_seconds: 60, retention_class: "event" }),
      recording({ session_id: "c", started_at: "2026-08-25T08:06:00.000Z", duration_seconds: 300 }),
    ]);

    expect(segments.map((segment) => segment.item.session_id)).toEqual(["a", "b", "c"]);
    expect(mergedCoverageSeconds(segments)).toBe(660);
  });

  it("groups rotated event files into one logical event", () => {
    const events = buildTimelineEvents([
      recording({
        session_id: "event-a",
        retention_class: "event",
        event_group_id: "doorway-1",
        duration_seconds: 60,
        peak_people: 1,
        known_labels: ["Ada"],
        cameras: { A: { peak_people: 1 } },
      }),
      recording({
        session_id: "event-b",
        started_at: "2026-08-25T08:01:00.000Z",
        retention_class: "event",
        event_group_id: "doorway-1",
        duration_seconds: 15,
        passage_events: [{ event_id: "p1", status: "confirmed", direction: "entry" }],
        cameras: { B: { peak_people: 1 } },
      }),
    ]);

    expect(events).toHaveLength(1);
    expect(events[0].recordings).toHaveLength(2);
    expect(events[0].entries).toBe(1);
    expect(events[0].knownLabels).toContain("Ada");
    expect(events[0].cameraA).toBe(true);
    expect(events[0].cameraB).toBe(true);
  });

  it("snaps review across gaps without inventing footage", () => {
    const segments = buildTimelineSegments([
      recording({ session_id: "a", duration_seconds: 10 }),
      recording({ session_id: "b", started_at: "2026-08-25T08:00:20.000Z", duration_seconds: 10 }),
    ]);
    const gapTime = new Date("2026-08-25T08:00:15.000Z").getTime();

    expect(resolveTimelineTime(segments, gapTime, "forward")?.segment.item.session_id).toBe("b");
    expect(resolveTimelineTime(segments, gapTime, "nearest")?.segment.item.session_id).toBe("a");
  });
});
