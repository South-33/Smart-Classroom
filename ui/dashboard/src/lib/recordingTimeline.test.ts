import { describe, expect, it } from "vitest";
import type { RecordingItem } from "../types";
import {
  buildCoveragePeriods,
  buildPassageTimelineEvents,
  buildTimelineSegments,
  mergeRecordingPages,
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
  it("keeps new catalog rows ahead of older pages without reviving stale duplicates", () => {
    const fresh = recording({ session_id: "a", duration_seconds: 12 });
    const older = recording({ session_id: "b" });
    expect(mergeRecordingPages([fresh], [recording({ session_id: "a" }), older])).toEqual([fresh, older]);
  });

  it("does not invent full coverage for empty, invalid or out-of-bounds source indexes", () => {
    const indexed = { timing_quality: "source_indexed", duration_seconds: 2 };
    const segments = buildTimelineSegments([
      recording({ ...indexed, coverage_intervals: [] }),
      recording({ ...indexed, coverage_intervals: [{ end_seconds: 1 }, { start_seconds: 3, end_seconds: 4 }] }),
      recording({ ...indexed, session_id: "compact" }),
    ]);
    expect(segments.map((s) => s.item.session_id)).toEqual(["compact"]);
  });

  it("snaps to the last covered frame even if a nested event file starts later", () => {
    const background = recording({ duration_seconds: 60 });
    const nested = recording({ started_at: "2026-08-25T08:00:10Z", duration_seconds: 5 });
    const next = recording({ started_at: "2026-08-25T08:01:15Z", duration_seconds: 5 });
    const segments = buildTimelineSegments([background, nested, next]);
    const request = segments[0].endMs + 1000;
    expect(resolveTimelineTime(segments, request)?.timeMs).toBe(segments[0].endMs - 1);
    expect(resolveTimelineTime(segments, request, "forward")?.segment.item).toBe(next);
    expect(resolveTimelineTime(segments.slice(0, 2), request)?.segment.item).toBe(background);
    expect(resolveTimelineTime(segments.slice(0, 2), request, "forward")).toBeNull();
    expect(resolveTimelineTime(segments, NaN)).toBeNull();
  });

  it("keeps event and group IDs containing separators distinct", () => {
    const events = buildPassageTimelineEvents([
      recording({ event_group_id: "a:b", passage_events: [{ event_id: "c", at_seconds: 0 }] }),
      recording({ event_group_id: "a", passage_events: [{ event_id: "b:c", at_seconds: 0 }] }),
    ]);
    expect(new Set(events.map((event) => event.id)).size).toBe(2);
  });


  it("clips a midnight-spanning session to the selected campus day without changing source offsets", () => {
    const dayStart = Date.parse("2026-10-29T00:00:00+07:00");
    const nextStart = dayStart + 24 * 60 * 60 * 1000;
    const startedAt = Date.parse("2026-10-29T23:59:50+07:00");
    const item = recording({
      started_at: new Date(startedAt).toISOString(),
      duration_seconds: 40,
    });
    const firstDay = buildTimelineSegments([item], dayStart);
    const secondDay = buildTimelineSegments([item], nextStart);
    expect(firstDay).toHaveLength(1);
    expect(firstDay[0]).toMatchObject({
      startMs: startedAt, endMs: nextStart, mediaStartSeconds: 0, mediaEndSeconds: 10,
    });
    expect(secondDay).toHaveLength(1);
    expect(secondDay[0]).toMatchObject({
      startMs: nextStart, endMs: startedAt + 40_000, mediaStartSeconds: 10, mediaEndSeconds: 40,
    });
  });

  it("keeps continuous footage together across hours and file rotation jitter", () => {
    const start = new Date("2026-08-25T08:58:00.000Z").getTime();
    const segments = buildTimelineSegments([
      recording({ session_id: "a", started_at: "2026-08-25T08:58:00.000Z", duration_seconds: 300 }),
      recording({ session_id: "b", started_at: "2026-08-25T09:03:00.500Z", duration_seconds: 300 }),
    ]);
    const periods = buildCoveragePeriods(segments);
    expect(periods).toHaveLength(1);
    expect(periods[0].startMs).toBe(start);
    expect(periods[0].endMs).toBe(start + 600_500);
    expect(mergedCoverageSeconds(periods[0].segments)).toBe(600);
    expect(timelineGapAt(segments, start + 300_250)?.durationMs).toBe(500);
  });

  it("preserves explicit interruptions and short indexed gaps", () => {
    const periods = buildCoveragePeriods(buildTimelineSegments([
      recording({ session_id: "a", duration_seconds: 30, ended_reason: "engine_run_changed" }),
      recording({
        session_id: "b", started_at: "2026-08-25T08:00:30.200Z", duration_seconds: 3,
        coverage_intervals: [{ start_seconds: 0, end_seconds: 1 }, { start_seconds: 1.5, end_seconds: 3 }],
      }),
    ]));
    expect(periods).toHaveLength(3);
    expect(periods.map((period) => mergedCoverageSeconds(period.segments))).toEqual([30, 1, 1.5]);
  });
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
    const events = buildPassageTimelineEvents([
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
        passage_events: [{ event_id: "p1", status: "confirmed", direction: "entry", identity_label: "Ada", at_seconds: 1 }],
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

  it("shows passage events only on their actual campus day when a recording spans midnight", () => {
    const start = Date.parse("2026-10-29T23:59:50+07:00");
    const recordingItem = recording({
      session_id: "cross-midnight",
      started_at: new Date(start).toISOString(),
      duration_seconds: 30,
      passage_events: [
        { event_id: "before-midnight", status: "confirmed", direction: "entry", at_seconds: 5 },
        { event_id: "at-midnight", status: "confirmed", direction: "exit", at_seconds: 10 },
        { event_id: "after-midnight", status: "confirmed", direction: "entry", at_seconds: 15 },
      ],
    });
    const firstDay = Date.parse("2026-10-29T00:00:00+07:00");
    const secondDay = Date.parse("2026-10-30T00:00:00+07:00");
    expect(buildPassageTimelineEvents([recordingItem], firstDay).map((event) => event.focusEventId))
      .toEqual(["before-midnight"]);
    expect(buildPassageTimelineEvents([recordingItem], secondDay).map((event) => event.focusEventId))
      .toEqual(["after-midnight", "at-midnight"]);
  });

  it("uses passage timing and its recording as the event jump target", () => {
    const events = buildPassageTimelineEvents([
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
    const event = buildPassageTimelineEvents([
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

    expect(event.passage.identity_label).toBe("Bob");
    expect(event.passage.identity_source).toBe("manual");
  });

  it("ignores copied passage metadata without timing when a later clip has the exact occurrence", () => {
    const copiedPassage = {
      event_id: "p1",
      status: "confirmed",
      direction: "entry",
      at_seconds: null,
    };
    const events = buildPassageTimelineEvents([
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



  it("keeps row semantics tied to the focused passage", () => {
    const event = buildPassageTimelineEvents([recording({
      session_id: "mixed-passages",
      retention_class: "event",
      event_group_id: "doorway-2",
      passage_events: [
        { event_id: "old", status: "expired", direction: "exit", reason: "expired" },
        { event_id: "confirmed", status: "confirmed", direction: "entry", at_seconds: 2 },
      ],
    })])[0];

    expect(event.focusEventId).toBe("confirmed");
    expect(event.passage.event_id).toBe("confirmed");
    expect(event.passage.direction).toBe("entry");
    expect(event.passage.status).toBe("confirmed");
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

  it("plays source-indexed event footage before lower-rate overlapping background", () => {
    const segments = buildTimelineSegments([
      recording({ session_id: "background", timing_quality: "source_indexed", target_fps: 2 }),
      recording({ session_id: "legacy", timing_quality: "approximate_legacy", retention_class: "event", target_fps: 30 }),
      recording({ session_id: "event", timing_quality: "source_indexed", retention_class: "event", target_fps: 15 }),
    ]);
    expect(resolveTimelineTime(segments, segments[0].startMs + 1000)?.segment.item.session_id).toBe("event");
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
  });

  it("derives segment duration from finished_at when duration_seconds is zero", () => {
    const segments = buildTimelineSegments([
      recording({
        session_id: "finished-only",
        started_at: "2026-08-25T08:00:00.000Z",
        finished_at: "2026-08-25T08:00:12.000Z",
        duration_seconds: 0,
      }),
    ]);
    expect(segments).toHaveLength(1);
    expect(segments[0].endMs - segments[0].startMs).toBe(12_000);
    expect(segments[0].mediaEndSeconds).toBe(12);
  });
});
