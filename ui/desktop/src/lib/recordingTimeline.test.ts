import { describe, expect, it } from "vitest";
import type { RecordingItem } from "../types";
import {
  buildCoveragePeriods,
  buildKnownTimelineEvents,
  buildPassageTimelineEvents,
  buildTimelineEvents,
  buildTimelineSegments,
  eventReviewStartMs,
  focusedPassageEvent,
  mergedCoverageSeconds,
  playbackTargetMs,
  resolveTimelineTime,
  timelineGapAt,
  timelineGaps,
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

describe("recording playback clock", () => {
  it("advances media time from wall time instead of completed decode count", () => {
    expect(playbackTargetMs(10_000, 1_000, 1_350, 1)).toBe(10_350);
    expect(playbackTargetMs(10_000, 1_000, 1_350, 4)).toBe(11_400);
  });

  it("never rewinds when the wall clock sample is older than its anchor", () => {
    expect(playbackTargetMs(10_000, 1_000, 900, 2)).toBe(10_000);
  });
});

describe("recording timeline", () => {
  it("keeps physical files as continuous timeline segments", () => {
    const segments = buildTimelineSegments([
      recording({ session_id: "a", duration_seconds: 300 }),
      recording({ session_id: "b", started_at: "2026-08-25T08:05:00.000Z", duration_seconds: 60, retention_class: "event" }),
      recording({ session_id: "c", started_at: "2026-08-25T08:06:00.000Z", duration_seconds: 300 }),
    ]);

    expect(segments.map((segment) => segment.item.session_id)).toEqual(["a", "b", "c"]);
    expect(mergedCoverageSeconds(segments)).toBe(660);
    expect(buildCoveragePeriods(segments)).toHaveLength(1);
  });

  it("keeps missing source samples as a real gap inside one physical file", () => {
    const segments = buildTimelineSegments([
      recording({
        session_id: "source-indexed",
        duration_seconds: 3.5,
        timing_quality: "source_indexed",
        coverage_intervals: [
          { start_seconds: 0, end_seconds: 0.5 },
          { start_seconds: 3, end_seconds: 3.5 },
        ],
      }),
    ]);

    expect(segments).toHaveLength(2);
    expect(segments.map((segment) => segment.mediaStartSeconds)).toEqual([0, 3]);
    expect(mergedCoverageSeconds(segments)).toBe(1);
    expect(timelineGaps(segments)).toEqual([{
      startMs: new Date("2026-08-25T08:00:00.500Z").getTime(),
      endMs: new Date("2026-08-25T08:00:03.000Z").getTime(),
      durationMs: 2500,
    }]);
  });

  it("presents physical chunks as merged saved-footage periods", () => {
    const periods = buildCoveragePeriods(buildTimelineSegments([
      recording({ session_id: "a", duration_seconds: 300 }),
      recording({ session_id: "b", started_at: "2026-08-25T08:05:00.000Z", duration_seconds: 60, retention_class: "event" }),
      recording({ session_id: "c", started_at: "2026-08-25T08:10:00.000Z", duration_seconds: 120 }),
    ]));

    expect(periods).toHaveLength(2);
    expect(periods[0].segments.map((segment) => segment.item.session_id)).toEqual(["a", "b"]);
    expect(periods[1].segments.map((segment) => segment.item.session_id)).toEqual(["c"]);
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

  it("uses passage timing and its recording as the event jump target", () => {
    const events = buildTimelineEvents([
      recording({
        session_id: "event-a",
        retention_class: "event",
        event_group_id: "doorway-1",
        duration_seconds: 60,
        first_person_at_seconds: 20,
      }),
      recording({
        session_id: "event-b",
        started_at: "2026-08-25T08:01:00.000Z",
        retention_class: "event",
        event_group_id: "doorway-1",
        duration_seconds: 15,
        passage_events: [{
          event_id: "p1",
          status: "confirmed",
          direction: "entry",
          at_seconds: -0.5,
        }],
      }),
    ]);

    expect(events).toHaveLength(1);
    expect(events[0].focusItem.session_id).toBe("event-b");
    expect(events[0].focusEventId).toBe("p1");
    expect(events[0].markerMs).toBe(new Date("2026-08-25T08:00:59.500Z").getTime());
  });

  it("keeps a manual identity correction when duplicate automatic passage copies exist", () => {
    const event = buildTimelineEvents([
      recording({
        session_id: "manual-copy",
        retention_class: "event",
        event_group_id: "doorway-manual",
        passage_events: [{
          event_id: "p1",
          status: "confirmed",
          direction: "entry",
          identity_label: "Bob",
          identity_source: "manual",
          at_seconds: 1,
        }],
      }),
      recording({
        session_id: "automatic-copy",
        started_at: "2026-08-25T08:00:02.000Z",
        retention_class: "event",
        event_group_id: "doorway-manual",
        passage_events: [{
          event_id: "p1",
          status: "confirmed",
          direction: "entry",
          identity_label: null,
          at_seconds: 0,
        }],
      }),
    ])[0];

    expect(focusedPassageEvent(event)?.identity_label).toBe("Bob");
    expect(focusedPassageEvent(event)?.identity_source).toBe("manual");
  });

  it("ignores copied passage metadata without timing when a later clip has the exact occurrence", () => {
    const copiedPassage = {
      event_id: "p1",
      status: "confirmed",
      direction: "entry",
      at_seconds: null,
    };
    const events = buildTimelineEvents([
      recording({
        session_id: "group-start",
        started_at: "2026-08-25T08:00:00.000Z",
        retention_class: "event",
        event_group_id: "doorway-1",
        passage_events: [copiedPassage],
      }),
      recording({
        session_id: "crossing-observed",
        started_at: "2026-08-25T08:05:08.000Z",
        retention_class: "event",
        event_group_id: "doorway-1",
        passage_events: [{ ...copiedPassage, at_seconds: -35.5 }],
      }),
    ]);

    expect(events).toHaveLength(1);
    expect(events[0].focusItem.session_id).toBe("crossing-observed");
    expect(events[0].focusEventId).toBe("p1");
    expect(events[0].markerMs).toBe(new Date("2026-08-25T08:04:32.500Z").getTime());
  });

  it("indexes known people from ordinary saved footage without duplicating event groups", () => {
    const known = buildKnownTimelineEvents([
      recording({
        session_id: "background-known",
        known_labels: ["Ada"],
        first_person_at_seconds: 12,
        cameras: { A: { peak_people: 1 } },
      }),
      recording({
        session_id: "event-known",
        started_at: "2026-08-25T08:05:00.000Z",
        retention_class: "event",
        event_group_id: "doorway-1",
        known_labels: ["Ada"],
        cameras: { B: { peak_people: 1 } },
      }),
    ]);

    expect(known.map((event) => event.id)).toEqual(["doorway-1", "known:background-known"]);
    expect(known[1].markerMs).toBe(new Date("2026-08-25T08:00:12.000Z").getTime());
  });

  it("uses exact known-presence time and suppresses context footage already represented by its event group", () => {
    const known = buildKnownTimelineEvents([
      recording({
        session_id: "context-pre-roll",
        retention_class: "context",
        event_group_id: "doorway-1",
        known_labels: ["Ada"],
        known_presence: [{ identity_label: "Ada", camera: "B", first_at_seconds: 243.5 }],
      }),
      recording({
        session_id: "event-crossing",
        started_at: "2026-08-25T08:04:03.500Z",
        retention_class: "event",
        event_group_id: "doorway-1",
        known_labels: ["Ada"],
        duration_seconds: 10,
        passage_events: [{ event_id: "p1", status: "confirmed", direction: "entry", at_seconds: 0.5 }],
      }),
      recording({
        session_id: "ordinary-known",
        started_at: "2026-08-25T09:00:00.000Z",
        known_labels: ["Grace"],
        known_presence: [{ identity_label: "Grace", camera: "A", first_at_seconds: 17.25 }],
      }),
    ]);

    expect(known.map((event) => event.id)).toEqual(["known:ordinary-known:Grace", "doorway-1"]);
    expect(known[0].markerMs).toBe(new Date("2026-08-25T09:00:17.250Z").getTime());
    expect(known[0].cameraA).toBe(true);
    expect(known[0].cameraB).toBe(false);
  });

  it("keeps row semantics tied to the focused passage", () => {
    const event = buildTimelineEvents([recording({
      session_id: "mixed-passages",
      retention_class: "event",
      event_group_id: "doorway-2",
      passage_events: [
        { event_id: "old", status: "expired", direction: "exit", reason: "expired" },
        { event_id: "confirmed", status: "confirmed", direction: "entry", at_seconds: 2 },
      ],
    })])[0];

    expect(event.focusEventId).toBe("confirmed");
    expect(focusedPassageEvent(event)?.event_id).toBe("confirmed");
    expect(focusedPassageEvent(event)?.direction).toBe("entry");
    expect(focusedPassageEvent(event)?.status).toBe("confirmed");
  });

  it("turns passage facts into individual movement moments", () => {
    const movements = buildPassageTimelineEvents([recording({
      session_id: "two-movements",
      retention_class: "event",
      event_group_id: "doorway-3",
      passage_events: [
        { event_id: "in", status: "confirmed", direction: "entry", at_seconds: 2 },
        { event_id: "out", status: "confirmed", direction: "exit", at_seconds: 8 },
      ],
    })]);

    expect(movements).toHaveLength(2);
    expect(movements.map((event) => event.focusEventId)).toEqual(["out", "in"]);
    expect(movements[0].entries).toBe(0);
    expect(movements[0].exits).toBe(1);
    expect(movements[1].entries).toBe(1);
    expect(movements[1].exits).toBe(0);
  });

  it("snaps review across gaps without inventing footage", () => {
    const segments = buildTimelineSegments([
      recording({ session_id: "a", duration_seconds: 10 }),
      recording({ session_id: "b", started_at: "2026-08-25T08:00:20.000Z", duration_seconds: 10 }),
    ]);
    const gapTime = new Date("2026-08-25T08:00:15.000Z").getTime();

    expect(resolveTimelineTime(segments, gapTime, "forward")?.segment.item.session_id).toBe("b");
    expect(resolveTimelineTime(segments, gapTime, "nearest")?.segment.item.session_id).toBe("a");
    expect(timelineGaps(segments)).toEqual([{
      startMs: new Date("2026-08-25T08:00:10.000Z").getTime(),
      endMs: new Date("2026-08-25T08:00:20.000Z").getTime(),
      durationMs: 10_000,
    }]);
    expect(timelineGapAt(segments, gapTime)?.durationMs).toBe(10_000);
    expect(eventReviewStartMs(segments, gapTime)).toBe(gapTime);
    expect(eventReviewStartMs(segments, new Date("2026-08-25T08:00:05.000Z").getTime()))
      .toBe(new Date("2026-08-25T08:00:04.500Z").getTime());
  });
});
