import type { RecordingItem } from "../types";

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

export function eventReviewStartMs(segments: TimelineSegment[], eventMs: number): number {
  if (timelineGapAt(segments, eventMs)) return eventMs;
  return Math.max(segments[0]?.startMs ?? eventMs, eventMs - 500);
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

export function allKnownLabels(item: RecordingItem): string[] {
  return Array.from(new Set([...(item.known_labels ?? []), ...(item.related_known_labels ?? [])])).sort();
}

function cameraHasActivity(item: RecordingItem, slot: "A" | "B"): boolean {
  const camera = item.cameras?.[slot];
  return Boolean((camera?.unique_tracks ?? 0) > 0 || (camera?.peak_people ?? 0) > 0);
}

export function buildTimelineSegments(recordings: RecordingItem[]): TimelineSegment[] {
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
      return intervals.map((interval) => ({
        item,
        startMs: recordingStart + interval.start * 1000,
        endMs: recordingStart + interval.end * 1000,
        mediaStartSeconds: interval.start,
        mediaEndSeconds: interval.end,
      } satisfies TimelineSegment));
    })
    .sort((a, b) => a.startMs - b.startMs);
}

export function mergedCoverageSeconds(segments: TimelineSegment[]): number {
  if (!segments.length) return 0;
  let total = 0;
  let rangeStart = segments[0].startMs;
  let rangeEnd = segments[0].endMs;
  for (const segment of segments.slice(1)) {
    if (segment.startMs <= rangeEnd + 1000) {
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
    if (segment.startMs <= current.endMs + joinWithinMs) {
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

function chooseFocusItem(items: RecordingItem[]): RecordingItem {
  return [...items].sort((a, b) => {
    const aPassage = (a.passage_events?.length ?? 0) > 0 ? 1 : 0;
    const bPassage = (b.passage_events?.length ?? 0) > 0 ? 1 : 0;
    if (aPassage !== bPassage) return bPassage - aPassage;
    const aPeople = a.peak_people ?? 0;
    const bPeople = b.peak_people ?? 0;
    if (aPeople !== bPeople) return bPeople - aPeople;
    return (recordingStartMs(a) ?? 0) - (recordingStartMs(b) ?? 0);
  })[0];
}

export function buildTimelineEvents(recordings: RecordingItem[]): TimelineEvent[] {
  const groups = new Map<string, RecordingItem[]>();
  for (const item of recordings) {
    if (item.retention_class !== "event") continue;
    const key = String(item.event_group_id || item.session_id);
    const current = groups.get(key) ?? [];
    current.push(item);
    groups.set(key, current);
  }

  const events: TimelineEvent[] = [];
  for (const [id, items] of groups) {
    const validStarts = items.map(recordingStartMs).filter((value): value is number => value !== null);
    const validEnds = items.map(recordingEndMs).filter((value): value is number => value !== null);
    if (!validStarts.length || !validEnds.length) continue;

    const passageMap = new Map<string, PassageEvent>();
    const passageMomentMap = new Map<string, TimelinePassageMoment>();
    const passageFocusCandidates: Array<{
      item: RecordingItem;
      eventId: string;
      markerMs: number;
      confirmed: boolean;
    }> = [];
    for (const item of items) {
      const itemStart = recordingStartMs(item);
      for (const event of item.passage_events ?? []) {
        const eventId = String(event.event_id || "").trim();
        if (!eventId) continue;
        const existingPassage = passageMap.get(eventId);
        const existingManual = String(existingPassage?.identity_source || "").toLowerCase() === "manual";
        const incomingManual = String(event.identity_source || "").toLowerCase() === "manual";
        if (!existingPassage || incomingManual || !existingManual) passageMap.set(eventId, event);
        const rawAtSeconds = event.at_seconds;
        const atSeconds = Number(rawAtSeconds);
        if (
          itemStart !== null
          && rawAtSeconds !== null
          && rawAtSeconds !== undefined
          && Number.isFinite(atSeconds)
        ) {
          const markerMs = itemStart + atSeconds * 1000;
          const existingMoment = passageMomentMap.get(eventId);
          if (!existingMoment || markerMs < existingMoment.markerMs) {
            passageMomentMap.set(eventId, { event, item, markerMs });
          }
          passageFocusCandidates.push({
            item,
            eventId,
            markerMs,
            confirmed: String(event.status || "").toLowerCase() === "confirmed",
          });
        }
      }
    }
    passageFocusCandidates.sort((a, b) => {
      if (a.confirmed !== b.confirmed) return a.confirmed ? -1 : 1;
      return a.markerMs - b.markerMs;
    });
    const passageFocus = passageFocusCandidates[0];
    const fallbackFocusItem = chooseFocusItem(items);
    const focusItem = passageFocus?.item ?? fallbackFocusItem;
    const focusStart = recordingStartMs(focusItem) ?? Math.min(...validStarts);
    const firstPerson = Number(focusItem.first_person_at_seconds ?? 0);
    const markerMs = passageFocus?.markerMs
      ?? focusStart + (Number.isFinite(firstPerson) && firstPerson > 0 ? firstPerson * 1000 : 0);

    const passageEvents = [...passageMap.values()];
    const passageMoments = [...passageMomentMap.values()]
      .map((moment) => ({
        ...moment,
        event: passageMap.get(String(moment.event.event_id || "")) ?? moment.event,
      }))
      .sort((a, b) => a.markerMs - b.markerMs);
    const confirmed = passageEvents.filter((event) => String(event.status || "").toLowerCase() === "confirmed");
    const knownLabels = Array.from(new Set(items.flatMap(allKnownLabels))).sort();

    events.push({
      id,
      recordings: [...items].sort((a, b) => (recordingStartMs(a) ?? 0) - (recordingStartMs(b) ?? 0)),
      focusItem,
      focusEventId: passageFocus?.eventId,
      startMs: Math.min(...validStarts),
      endMs: Math.max(...validEnds),
      markerMs,
      knownLabels,
      unknownTrackCount: Math.max(...items.map((item) => item.unknown_track_count ?? 0), 0),
      peakPeople: Math.max(...items.map((item) => item.peak_people ?? 0), 0),
      entries: confirmed.filter((event) => String(event.direction || "").toLowerCase() === "entry").length,
      exits: confirmed.filter((event) => String(event.direction || "").toLowerCase() === "exit").length,
      unconfirmedPassages: passageEvents.filter((event) => String(event.status || "").toLowerCase() !== "confirmed").length,
      passageEvents,
      passageMoments,
      cameraA: items.some((item) => cameraHasActivity(item, "A")),
      cameraB: items.some((item) => cameraHasActivity(item, "B")),
    });
  }
  return events.sort((a, b) => b.startMs - a.startMs);
}

export function buildPassageTimelineEvents(recordings: RecordingItem[]): TimelineEvent[] {
  const results: TimelineEvent[] = [];
  for (const group of buildTimelineEvents(recordings)) {
    const momentsById = new Map(
      group.passageMoments.map((moment) => [String(moment.event.event_id || ""), moment]),
    );
    for (const passage of group.passageEvents) {
      const eventId = String(passage.event_id || "").trim();
      if (!eventId) continue;
      const moment = momentsById.get(eventId);
      const confirmed = String(passage.status || "").toLowerCase() === "confirmed";
      const direction = String(passage.direction || "").toLowerCase();
      results.push({
        ...group,
        id: `${group.id}:passage:${eventId}`,
        focusItem: moment?.item ?? group.focusItem,
        focusEventId: eventId,
        markerMs: moment?.markerMs ?? group.markerMs,
        entries: confirmed && direction === "entry" ? 1 : 0,
        exits: confirmed && direction === "exit" ? 1 : 0,
        unconfirmedPassages: confirmed ? 0 : 1,
        passageEvents: [passage],
        passageMoments: moment ? [moment] : [],
      });
    }
  }
  return results.sort((a, b) => b.markerMs - a.markerMs);
}

export function buildKnownTimelineEvents(recordings: RecordingItem[]): TimelineEvent[] {
  const eventGroups = buildTimelineEvents(recordings).filter((event) => event.knownLabels.length > 0);
  const representedSessions = new Set(eventGroups.flatMap((event) => event.recordings.map((item) => item.session_id)));
  const representedGroups = new Set(eventGroups.map((event) => event.id));
  const standalone: TimelineEvent[] = [];

  for (const item of recordings) {
    if (representedSessions.has(item.session_id)) continue;
    if (item.event_group_id && representedGroups.has(String(item.event_group_id))) continue;

    const startMs = recordingStartMs(item);
    const endMs = recordingEndMs(item);
    if (startMs === null || endMs === null || endMs <= startMs || !item.playable) continue;

    const presenceByLabel = new Map<string, NonNullable<RecordingItem["known_presence"]>>();
    for (const presence of item.known_presence ?? []) {
      const label = String(presence.identity_label || "").trim();
      const camera = String(presence.camera || "").toUpperCase();
      const firstAt = Number(presence.first_at_seconds);
      if (!label || label.toLowerCase().startsWith("unknown") || !["A", "B"].includes(camera) || !Number.isFinite(firstAt)) continue;
      const values = presenceByLabel.get(label) ?? [];
      values.push(presence);
      presenceByLabel.set(label, values);
    }

    if (presenceByLabel.size) {
      for (const [label, presence] of presenceByLabel) {
        const firstAt = Math.min(...presence.map((value) => Math.max(0, Number(value.first_at_seconds ?? 0))));
        const markerMs = Math.min(endMs, startMs + firstAt * 1000);
        standalone.push({
          id: `known:${item.session_id}:${label}`,
          recordings: [item],
          focusItem: item,
          startMs,
          endMs,
          markerMs,
          knownLabels: [label],
          unknownTrackCount: Math.max(0, item.unknown_track_count ?? 0),
          peakPeople: Math.max(0, item.peak_people ?? 0),
          entries: 0,
          exits: 0,
          unconfirmedPassages: 0,
          passageEvents: [],
          passageMoments: [],
          cameraA: presence.some((value) => String(value.camera || "").toUpperCase() === "A"),
          cameraB: presence.some((value) => String(value.camera || "").toUpperCase() === "B"),
        });
      }
      continue;
    }

    const knownLabels = allKnownLabels(item);
    if (!knownLabels.length) continue;
    const firstPerson = Number(item.first_person_at_seconds ?? 0);
    const markerMs = startMs + (Number.isFinite(firstPerson) && firstPerson > 0 ? firstPerson * 1000 : 0);
    standalone.push({
      id: `known:${item.session_id}`,
      recordings: [item],
      focusItem: item,
      startMs,
      endMs,
      markerMs,
      knownLabels,
      unknownTrackCount: Math.max(0, item.unknown_track_count ?? 0),
      peakPeople: Math.max(0, item.peak_people ?? 0),
      entries: 0,
      exits: 0,
      unconfirmedPassages: 0,
      passageEvents: [],
      passageMoments: [],
      cameraA: cameraHasActivity(item, "A"),
      cameraB: cameraHasActivity(item, "B"),
    });
  }
  return [...eventGroups, ...standalone].sort((a, b) => b.markerMs - a.markerMs);
}

export function containingTimelineSegment(
  segments: TimelineSegment[],
  timeMs: number,
): TimelineSegment | null {
  for (const segment of segments) {
    if (timeMs >= segment.startMs && timeMs <= segment.endMs) return segment;
  }
  return null;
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
