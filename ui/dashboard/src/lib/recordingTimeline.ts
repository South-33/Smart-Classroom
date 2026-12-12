import type { RecordingItem } from "../types";

const DAY_MS = 24 * 60 * 60 * 1000;

export type PassageEvent = NonNullable<RecordingItem["passage_events"]>[number];

interface TimelinePassageMoment {
  event: PassageEvent;
  item: RecordingItem;
  markerMs: number;
}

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
  focusEventId?: string;
  startMs: number;
  endMs: number;
  markerMs: number;
  knownLabels: string[];
  unknownTrackCount: number;
  peakPeople: number;
  entries: number;
  exits: number;
  unconfirmedPassages: number;
  passageEvents: PassageEvent[];
  passageMoments: TimelinePassageMoment[];
  cameraA: boolean;
  cameraB: boolean;
}

export function focusedPassageEvent(event: TimelineEvent): PassageEvent | undefined {
  if (event.focusEventId) {
    const focused = event.passageEvents.find((item) => String(item.event_id || "") === event.focusEventId);
    if (focused) return focused;
  }
  return event.passageEvents.find((item) => String(item.status || "").toLowerCase() === "confirmed")
    ?? event.passageEvents[0];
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

function recordingEndMs(item: RecordingItem): number | null {
  const start = recordingStartMs(item);
  if (start === null) return null;
  const duration = Math.max(0, Number(item.duration_seconds ?? 0));
  if (duration > 0) return start + duration * 1000;
  if (item.finished_at) {
    const finished = new Date(item.finished_at).getTime();
    if (Number.isFinite(finished) && finished >= start) return finished;
  }
  return start;
}

export function buildTimelineSegments(recordings: RecordingItem[], dayStartMs?: number): TimelineSegment[] {
  return recordings
    .flatMap((item) => {
      const recordingStart = recordingStartMs(item);
      const recordingEnd = recordingEndMs(item);
      if (recordingStart === null || recordingEnd === null || recordingEnd <= recordingStart || !item.playable) return [];
      const duration = Math.max(0, Number(item.duration_seconds ?? 0));
      const indexed = (item.coverage_intervals ?? [])
        .map((interval) => ({
          start: Math.max(0, Number(interval.start_seconds ?? 0)),
          end: Math.max(0, Number(interval.end_seconds ?? 0)),
        }))
        .filter((interval) => Number.isFinite(interval.start) && Number.isFinite(interval.end) && interval.end > interval.start)
        .map((interval) => ({
          start: Math.min(interval.start, duration),
          end: Math.min(interval.end, duration),
        }))
        .filter((interval) => interval.end > interval.start);
      const intervals = indexed.length > 0 ? indexed : [{ start: 0, end: duration }];
      return intervals.flatMap((interval) => {
        const startMs = recordingStart + interval.start * 1000;
        const endMs = recordingStart + interval.end * 1000;
        const clippedStart = dayStartMs == null ? startMs : Math.max(startMs, dayStartMs);
        const clippedEnd = dayStartMs == null ? endMs : Math.min(endMs, dayStartMs + DAY_MS);
        if (clippedStart >= clippedEnd) return [];
        return [{
          item,
          startMs: clippedStart,
          endMs: clippedEnd,
          mediaStartSeconds: interval.start + (clippedStart - startMs) / 1000,
          mediaEndSeconds: interval.end - (endMs - clippedEnd) / 1000,
        } satisfies TimelineSegment];
      });
    })
    .sort((a, b) => a.startMs - b.startMs);
}

export function mergedCoverageSeconds(segments: TimelineSegment[]): number {
  if (!segments.length) return 0;
  let total = 0;
  let rangeStart = segments[0].startMs;
  let rangeEnd = segments[0].endMs;
  for (const segment of segments.slice(1)) {
    if (segment.startMs <= rangeEnd) {
      rangeEnd = Math.max(rangeEnd, segment.endMs);
      continue;
    }
    total += rangeEnd - rangeStart;
    rangeStart = segment.startMs;
    rangeEnd = segment.endMs;
  }
  total += rangeEnd - rangeStart;
  return total / 1000;
}

export function buildCoveragePeriods(segments: TimelineSegment[], joinWithinMs = 1000): TimelineCoveragePeriod[] {
  if (!segments.length) return [];
  const periods: TimelineCoveragePeriod[] = [];
  let current: TimelineCoveragePeriod = {
    startMs: segments[0].startMs,
    endMs: segments[0].endMs,
    durationMs: segments[0].endMs - segments[0].startMs,
    segments: [segments[0]],
  };
  for (const segment of segments.slice(1)) {
    const previous = current.segments[current.segments.length - 1];
    const sameFile = previous.item.session_id === segment.item.session_id;
    // Tolerate rotation jitter, but preserve indexed gaps and interruptions.
    const interrupted = !sameFile && Boolean(previous.item.ended_reason);
    const indexedGap = sameFile && segment.startMs > current.endMs;
    if (!interrupted && !indexedGap && segment.startMs <= current.endMs + joinWithinMs) {
      current.endMs = Math.max(current.endMs, segment.endMs);
      current.durationMs = current.endMs - current.startMs;
      current.segments.push(segment);
      continue;
    }
    periods.push(current);
    current = {
      startMs: segment.startMs,
      endMs: segment.endMs,
      durationMs: segment.endMs - segment.startMs,
      segments: [segment],
    };
  }
  periods.push(current);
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
    recordings: RecordingItem[];
    passage: PassageEvent;
    moment: TimelinePassageMoment | null;
  };

  const groupRecordings = new Map<string, RecordingItem[]>();
  for (const item of recordings) {
    const groupId = String(item.event_group_id || item.session_id);
    const items = groupRecordings.get(groupId) ?? [];
    items.push(item);
    groupRecordings.set(groupId, items);
  }

  const grouped = new Map<string, EventGroup>();
  for (const item of recordings) {
    const groupId = String(item.event_group_id || item.session_id);
    const itemStart = recordingStartMs(item);
    for (const passage of item.passage_events ?? []) {
      const eventId = String(passage.event_id || "").trim();
      if (!eventId) continue;
      const key = `${groupId}:${eventId}`;
      const current = grouped.get(key);
      const currentManual = String(current?.passage.identity_source || "").toLowerCase() === "manual";
      const incomingManual = String(passage.identity_source || "").toLowerCase() === "manual";
      const selectedPassage = !current || incomingManual || !currentManual ? passage : current.passage;

      let moment = current?.moment ?? null;
      const rawAtSeconds = passage.at_seconds;
      const atSeconds = Number(rawAtSeconds);
      if (
        itemStart !== null
        && rawAtSeconds !== null
        && rawAtSeconds !== undefined
        && Number.isFinite(atSeconds)
      ) {
        const markerMs = itemStart + atSeconds * 1000;
        if (!moment || markerMs < moment.markerMs) moment = { event: passage, item, markerMs };
      }
      grouped.set(key, {
        recordings: groupRecordings.get(groupId) ?? [item],
        passage: selectedPassage,
        moment,
      });
    }
  }

  const results: TimelineEvent[] = [];
  for (const [key, group] of grouped) {
    // Never substitute a recording's start for an unknown event time.
    if (!group.moment) continue;
    if (dayStartMs != null && (group.moment.markerMs < dayStartMs || group.moment.markerMs >= dayStartMs + DAY_MS)) continue;
    const passage = group.passage;
    const eventId = String(passage.event_id || "").trim();
    const confirmed = String(passage.status || "").toLowerCase() === "confirmed";
    const direction = String(passage.direction || "").toLowerCase();
    const validStarts = group.recordings.map(recordingStartMs).filter((value): value is number => value !== null);
    const validEnds = group.recordings.map(recordingEndMs).filter((value): value is number => value !== null);
    if (!validStarts.length || !validEnds.length) continue;
    const label = String(passage.identity_label || "").trim();
    const knownLabels = label && !label.toLowerCase().startsWith("unknown") ? [label] : [];
    const sourceCamera = String(passage.source_camera || "").toUpperCase();
    const arrivalCamera = String(passage.arrival_camera || "").toUpperCase();
    const focusItem = group.moment.item;

    results.push({
      id: `passage:${key}`,
      recordings: [...group.recordings].sort((a, b) => (recordingStartMs(a) ?? 0) - (recordingStartMs(b) ?? 0)),
      focusItem,
      focusEventId: eventId,
      startMs: Math.min(...validStarts),
      endMs: Math.max(...validEnds),
      markerMs: group.moment.markerMs,
      knownLabels,
      unknownTrackCount: 0,
      peakPeople: 0,
      entries: confirmed && direction === "entry" ? 1 : 0,
      exits: confirmed && direction === "exit" ? 1 : 0,
      unconfirmedPassages: confirmed ? 0 : 1,
      passageEvents: [passage],
      passageMoments: [{ ...group.moment, event: passage }],
      cameraA: sourceCamera === "A" || arrivalCamera === "A" || focusItem.videos?.A === true,
      cameraB: sourceCamera === "B" || arrivalCamera === "B" || focusItem.videos?.B === true,
    });
  }
  return results.sort((a, b) => b.markerMs - a.markerMs);
}

export function containingTimelineSegment(
  segments: TimelineSegment[],
  timeMs: number,
): TimelineSegment | null {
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
  if (!segments.length) return null;
  const inside = containingTimelineSegment(segments, requestedMs);
  if (inside) return { segment: inside, timeMs: requestedMs };

  if (requestedMs <= segments[0].startMs) {
    return { segment: segments[0], timeMs: segments[0].startMs };
  }
  const last = segments[segments.length - 1];
  if (requestedMs >= last.endMs) {
    if (direction === "forward" && requestedMs > last.endMs) return null;
    return { segment: last, timeMs: Math.max(last.startMs, last.endMs - 1) };
  }

  for (let index = 0; index < segments.length - 1; index += 1) {
    const previous = segments[index];
    const next = segments[index + 1];
    if (requestedMs <= previous.endMs || requestedMs >= next.startMs) continue;
    if (direction === "forward") return { segment: next, timeMs: next.startMs };
    const previousDistance = requestedMs - previous.endMs;
    const nextDistance = next.startMs - requestedMs;
    return previousDistance <= nextDistance
      ? { segment: previous, timeMs: Math.max(previous.startMs, previous.endMs - 1) }
      : { segment: next, timeMs: next.startMs };
  }
  return null;
}
