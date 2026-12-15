import type { RecordingItem } from "../types";

const DAY_MS = 24 * 60 * 60 * 1000;

type PassageEvent = NonNullable<RecordingItem["passage_events"]>[number];

export interface TimelineSegment {
  item: RecordingItem;
  startMs: number;
  endMs: number;
  mediaStartSeconds?: number;
  mediaEndSeconds?: number;
}

export interface TimelineGap {
  startMs: number;
  endMs: number;
  durationMs: number;
}

export interface TimelineCoveragePeriod {
  startMs: number;
  endMs: number;
  durationMs: number;
  segments: TimelineSegment[];
}

export interface TimelineEvent {
  id: string;
  recordings: RecordingItem[];
  focusItem: RecordingItem;
  focusEventId: string;
  passage: PassageEvent;
  markerMs: number;
  knownLabels: string[];
  entries: number;
  exits: number;
  unconfirmedPassages: number;
  cameraA: boolean;
  cameraB: boolean;
}

export function mergeRecordingPages(first: RecordingItem[], rest: RecordingItem[]): RecordingItem[] {
  const sessions = new Set(first.map((item) => item.session_id));
  return [...first, ...rest.filter((item) => !sessions.has(item.session_id))];
}

export function playbackTargetMs(
  anchorMediaMs: number,
  anchorWallMs: number,
  nowWallMs: number,
  speed: number,
): number {
  const elapsedMs = Math.max(0, nowWallMs - anchorWallMs);
  return anchorMediaMs + elapsedMs * Math.max(0, speed);
}

export function recordingStartMs(item: RecordingItem): number | null {
  if (!item.started_at) return null;
  const value = new Date(item.started_at).getTime();
  return Number.isFinite(value) ? value : null;
}

export function buildTimelineSegments(recordings: RecordingItem[], dayStartMs?: number): TimelineSegment[] {
  const segments: TimelineSegment[] = [];
  const dayEnd = dayStartMs == null ? Infinity : dayStartMs + DAY_MS;
  for (const item of recordings) {
    if (!item.playable) continue;
    const start = recordingStartMs(item);
    if (start === null) continue;
    const duration = Number(item.duration_seconds);
    const end = Number.isFinite(duration) && duration > 0
      ? start + duration * 1000
      : Date.parse(item.finished_at ?? "");
    if (!Number.isFinite(end) || end <= start) continue;

    // Compact catalogs omit a continuous interval; an explicit empty index means no coverage.
    const intervals = item.coverage_intervals ?? [{ start_seconds: 0, end_seconds: (end - start) / 1000 }];
    for (const { start_seconds: from, end_seconds: to } of intervals) {
      if (from == null || to == null || !Number.isFinite(from) || !Number.isFinite(to)) continue;
      const startMs = Math.max(start, start + from * 1000, dayStartMs ?? -Infinity);
      const endMs = Math.min(end, start + to * 1000, dayEnd);
      if (startMs < endMs) segments.push({
        item, startMs, endMs,
        mediaStartSeconds: (startMs - start) / 1000,
        mediaEndSeconds: (endMs - start) / 1000,
      });
    }
  }
  return segments.sort((a, b) => a.startMs - b.startMs);
}

export function mergedCoverageSeconds(segments: TimelineSegment[]): number {
  let total = 0;
  let coveredUntil = -Infinity;
  for (const { startMs, endMs } of segments) {
    total += Math.max(0, endMs - Math.max(startMs, coveredUntil));
    coveredUntil = Math.max(coveredUntil, endMs);
  }
  return total / 1000;
}

export function buildCoveragePeriods(segments: TimelineSegment[], joinWithinMs = 1000): TimelineCoveragePeriod[] {
  const periods: TimelineCoveragePeriod[] = [];
  for (const segment of segments) {
    const current = periods.at(-1);
    if (current) {
      const previous = current.segments[current.segments.length - 1];
      const sameFile = previous.item.session_id === segment.item.session_id;
      const gap = segment.startMs - current.endMs;
      if (sameFile ? gap <= 0 : !previous.item.ended_reason && gap <= joinWithinMs) {
        current.endMs = Math.max(current.endMs, segment.endMs);
        current.durationMs = current.endMs - current.startMs;
        current.segments.push(segment);
        continue;
      }
    }
    const { startMs, endMs } = segment;
    periods.push({ startMs, endMs, durationMs: endMs - startMs, segments: [segment] });
  }
  return periods;
}

export function timelineGaps(segments: TimelineSegment[], minimumMs = 1000): TimelineGap[] {
  const gaps: TimelineGap[] = [];
  if (segments.length < 2) return gaps;
  let coveredUntil = segments[0].endMs;
  for (const segment of segments.slice(1)) {
    if (segment.startMs > coveredUntil) {
      const durationMs = segment.startMs - coveredUntil;
      if (durationMs >= minimumMs) gaps.push({ startMs: coveredUntil, endMs: segment.startMs, durationMs });
    }
    coveredUntil = Math.max(coveredUntil, segment.endMs);
  }
  return gaps;
}

export function timelineGapAt(segments: TimelineSegment[], timeMs: number): TimelineGap | null {
  return timelineGaps(segments, 1).find((gap) => timeMs > gap.startMs && timeMs < gap.endMs) ?? null;
}

export function buildPassageTimelineEvents(recordings: RecordingItem[], dayStartMs?: number): TimelineEvent[] {
  type EventGroup = {
    passage: PassageEvent;
    moment?: { item: RecordingItem; markerMs: number };
  };
  const groups = new Map<string, RecordingItem[]>();
  for (const item of recordings) {
    const id = item.event_group_id || item.session_id;
    const items = groups.get(id);
    if (items) items.push(item);
    else groups.set(id, [item]);
  }

  const results: TimelineEvent[] = [];
  for (const [groupId, items] of groups) {
    const events = new Map<string, EventGroup>();
    for (const item of items) {
      if (!item.passage_events?.length) continue;
      const start = recordingStartMs(item);
      for (const passage of item.passage_events) {
        const eventId = String(passage.event_id || "").trim();
        if (!eventId) continue;
        const group: EventGroup = events.get(eventId) ?? { passage };
        if (passage.identity_source?.toLowerCase() === "manual"
          || group.passage.identity_source?.toLowerCase() !== "manual") group.passage = passage;
        if (start !== null && passage.at_seconds != null) {
          const markerMs = start + Number(passage.at_seconds) * 1000;
          if (Number.isFinite(markerMs) && (!group.moment || markerMs < group.moment.markerMs)) {
            group.moment = { item, markerMs };
          }
        }
        events.set(eventId, group);
      }
    }
    if (!events.size) continue;
    items.sort((a, b) => (recordingStartMs(a) ?? 0) - (recordingStartMs(b) ?? 0));
    for (const [eventId, { passage, moment }] of events) {
      if (!moment) continue;
      const { item: focusItem, markerMs } = moment;
      if (dayStartMs != null && (markerMs < dayStartMs || markerMs >= dayStartMs + DAY_MS)) continue;
      const confirmed = String(passage.status || "").toLowerCase() === "confirmed";
      const direction = String(passage.direction || "").toLowerCase();
      const label = String(passage.identity_label || "").trim();
      const knownLabels = label && !label.toLowerCase().startsWith("unknown") ? [label] : [];
      const sourceCamera = String(passage.source_camera || "").toUpperCase();
      const arrivalCamera = String(passage.arrival_camera || "").toUpperCase();

      results.push({
        id: JSON.stringify([groupId, eventId]),
        recordings: items,
        focusItem,
        focusEventId: eventId,
        passage,
        markerMs,
        knownLabels,
        entries: confirmed && direction === "entry" ? 1 : 0,
        exits: confirmed && direction === "exit" ? 1 : 0,
        unconfirmedPassages: confirmed ? 0 : 1,
        cameraA: sourceCamera === "A" || arrivalCamera === "A" || focusItem.videos?.A === true,
        cameraB: sourceCamera === "B" || arrivalCamera === "B" || focusItem.videos?.B === true,
      });
    }
  }
  return results.sort((a, b) => b.markerMs - a.markerMs);
}

export function containingTimelineSegment(
  segments: TimelineSegment[],
  timeMs: number,
): TimelineSegment | null {
  if (!Number.isFinite(timeMs)) return null;
  // Same precedence as RecordingLibrary.footage_links. An older
  // background file can cover the start of a more useful event recording.
  const priority = ({ item }: TimelineSegment) =>
    (item.timing_quality === "source_indexed" ? 3 : 0)
      + (item.retention_class === "event" ? 2 : item.retention_class === "context" ? 1 : 0);
  let best: TimelineSegment | null = null;
  for (const segment of segments) {
    if (timeMs < segment.startMs || timeMs > segment.endMs) continue;
    if (!best || priority(segment) > priority(best)
      || (priority(segment) === priority(best) && (segment.item.target_fps ?? 0) > (best.item.target_fps ?? 0))) {
      best = segment;
    }
  }
  return best;
}

export function resolveTimelineTime(
  segments: TimelineSegment[],
  requestedMs: number,
  direction: "nearest" | "forward" = "nearest",
): { segment: TimelineSegment; timeMs: number } | null {
  if (!Number.isFinite(requestedMs)) return null;
  const inside = containingTimelineSegment(segments, requestedMs);
  if (inside) return { segment: inside, timeMs: requestedMs };

  let previous: TimelineSegment | null = null;
  for (const segment of segments) {
    if (segment.startMs > requestedMs) {
      if (!previous || direction === "forward" || segment.startMs - requestedMs < requestedMs - previous.endMs) {
        return { segment, timeMs: segment.startMs };
      }
      break;
    }
    if (!previous || segment.endMs > previous.endMs) previous = segment;
  }
  if (!previous || direction === "forward") return null;
  return { segment: previous, timeMs: Math.max(previous.startMs, previous.endMs - 1) };
}
