import type { AttendanceEvent, SmartCampusStatus } from "../types";
import { elapsedBetween, number, record, text } from "./data";

type AttendanceState =
  | "inside"
  | "inside-hidden"
  | "review"
  | "outside"
  | "stale-open";

export interface AttendanceSubject {
  id: string;
  known: boolean;
  label: string;
  state: AttendanceState;
  stateLabel: string;
  events: AttendanceEvent[];
  latestAt: number;
  active: boolean;
  review: boolean;
}

export interface AttendanceVisit {
  start: number;
  lastInside: number;
  end: number | null;
  startKind: "entered" | "seen_inside";
  endKind: "exited" | "seen_outside" | null;
  trackedSeconds: number;
  observationSpanSeconds: number;
  lowerBound: boolean;
}

export interface AttendancePeriodSummary {
  visits: number;
  trackedSeconds: number;
  lowerBound: boolean;
  exactVisits: number;
  partialVisits: number;
  outsideSightings: number;
  attendedDays: number;
  firstSeenAt: number;
  lastSeenAt: number;
}

export interface AttendancePresenceEstimate {
  firstSeenAt: number;
  lastSeenAt: number;
  minimumSeconds: number;
  likelySeconds: number;
  evidencePoints: number;
}

export interface AttendanceDayState {
  seen: boolean;
  review: boolean;
  insideNow: boolean;
  status: "inside" | "last-known" | "seen" | "not-seen" | "review" | "unavailable";
  statusLabel: string;
}

export function attendanceEvidenceNotice(
  journalAvailable: boolean | null,
  recordingAvailable: boolean | null,
): string | null {
  if (journalAvailable === false && recordingAvailable === false) {
    return "Attendance and recording evidence are unavailable for this day. No-observation counts are hidden.";
  }
  if (journalAvailable === false) {
    return "The attendance journal is unavailable on this Jetson. Showing recording evidence only, so no-observation counts are incomplete.";
  }
  if (recordingAvailable === false) {
    return "Recording evidence is unavailable for this day. Attendance journal results are still shown, so no-observation counts may be incomplete.";
  }
  return null;
}

const MINIMUM_MAX_SUPPORTED_GAP_SECONDS = 10 * 60;
const ESTIMATE_MAX_UNSUPPORTED_GAP_SECONDS = 30 * 60;

function recordingEvidenceSource(event: AttendanceEvent): string {
  return text(event.historical_source).trim().toLowerCase();
}

function isRecordingEvidence(event: AttendanceEvent): boolean {
  return recordingEvidenceSource(event).startsWith("recording");
}

function mergedIntervalSeconds(intervals: Array<[number, number]>): number {
  const sorted = intervals
    .filter(([start, end]) => end > start)
    .sort((a, b) => a[0] - b[0]);
  if (!sorted.length) return 0;

  let total = 0;
  let [start, end] = sorted[0];
  for (let index = 1; index < sorted.length; index += 1) {
    const [nextStart, nextEnd] = sorted[index];
    if (nextStart <= end) {
      end = Math.max(end, nextEnd);
      continue;
    }
    total += end - start;
    start = nextStart;
    end = nextEnd;
  }
  return total + (end - start);
}

export function localDayKey(epochSeconds: number): string {
  const date = new Date(epochSeconds * 1000);
  if (!Number.isFinite(date.getTime())) return "";
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
}

export function attendanceVisits(events: AttendanceEvent[]): AttendanceVisit[] {
  const sorted = [...events].sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
  const visits: AttendanceVisit[] = [];
  let open: { start: number; lastInside: number; startKind: "entered" | "seen_inside" } | null = null;

  const close = (end: number | null, endKind: "exited" | "seen_outside" | null) => {
    if (!open) return;
    const exact = open.startKind === "entered" && endKind === "exited" && end !== null;
    const observationEnd = Math.max(open.start, open.lastInside);
    visits.push({
      start: open.start,
      lastInside: open.lastInside,
      end,
      startKind: open.startKind,
      endKind,
      // A pair of sightings does not prove continuous presence between them.
      // Only a confirmed entry followed by a confirmed exit gets a duration.
      trackedSeconds: exact ? Math.max(0, (end as number) - open.start) : 0,
      observationSpanSeconds: Math.max(0, observationEnd - open.start),
      lowerBound: !exact,
    });
    open = null;
  };

  for (const event of sorted) {
    const kind = text(event.kind);
    const at = number(event.occurred_at);
    if (!at) continue;
    if (kind === "entered") {
      // A second confirmed entry cannot belong to the same uninterrupted
      // visit. It proves the earlier visit ended before this crossing, but it
      // does not tell us when that unobserved exit happened.
      if (open) close(at, null);
      open = { start: at, lastInside: at, startKind: "entered" };
    } else if (kind === "seen_inside") {
      if (!open) open = { start: at, lastInside: at, startKind: "seen_inside" };
      else open.lastInside = Math.max(open.lastInside, at);
    } else if (kind === "exited" || kind === "seen_outside") {
      close(at, kind);
    }
  }
  close(null, null);
  return visits;
}

export function attendancePeriodSummary(
  events: AttendanceEvent[],
  predicate: (epochSeconds: number) => boolean,
): AttendancePeriodSummary {
  const scopedEvents = events.filter((event) => predicate(number(event.occurred_at)));
  const scopedVisits = attendanceVisits(events).filter((visit) => predicate(visit.start));
  const exactVisits = scopedVisits.filter((visit) => !visit.lowerBound);
  const seenTimes = scopedEvents
    .map((event) => number(event.occurred_at))
    .filter((at) => at > 0);
  return {
    visits: scopedVisits.length,
    trackedSeconds: exactVisits.reduce((sum, visit) => sum + visit.trackedSeconds, 0),
    lowerBound: scopedVisits.some((visit) => visit.lowerBound),
    exactVisits: exactVisits.length,
    partialVisits: scopedVisits.length - exactVisits.length,
    outsideSightings: scopedEvents.filter((event) => event.kind === "seen_outside").length,
    attendedDays: new Set(
      scopedEvents
        .filter((event) => event.kind === "entered" || event.kind === "seen_inside")
        .map((event) => localDayKey(number(event.occurred_at)))
        .filter(Boolean),
    ).size,
    firstSeenAt: seenTimes.length ? Math.min(...seenTimes) : 0,
    lastSeenAt: seenTimes.length ? Math.max(...seenTimes) : 0,
  };
}

export function attendancePresenceEstimate(
  events: AttendanceEvent[],
  predicate: (epochSeconds: number) => boolean,
): AttendancePresenceEstimate {
  const evidence = events
    .filter((event) => predicate(number(event.occurred_at)))
    .map((event) => {
      const kind = text(event.kind);
      const at = number(event.occurred_at);
      const state = kind === "entered" || kind === "seen_inside"
        ? "inside"
        : kind === "exited" || kind === "seen_outside"
          ? "outside"
          : null;
      return { at, state, kind };
    })
    .filter((item): item is { at: number; state: "inside" | "outside"; kind: string } => item.at > 0 && item.state !== null)
    .sort((a, b) => a.at - b.at);

  if (!evidence.length) {
    return { firstSeenAt: 0, lastSeenAt: 0, minimumSeconds: 0, likelySeconds: 0, evidencePoints: 0 };
  }

  const ambiguousCrossings = events
    .filter((event) => event.kind === "entry_unconfirmed" || event.kind === "exit_unconfirmed")
    .map((event) => number(event.occurred_at))
    .filter((at) => at > 0)
    .sort((a, b) => a - b);
  const hasAmbiguousCrossing = (start: number, end: number) => (
    ambiguousCrossings.some((at) => at > start && at < end)
  );
  const minimumIntervals: Array<[number, number]> = attendanceVisits(events)
    .filter((visit) => (
      !visit.lowerBound
      && visit.end !== null
      && !hasAmbiguousCrossing(visit.start, visit.end)
    ))
    .map((visit) => [visit.start, visit.end as number]);
  let ambiguousCrossingIndex = 0;
  let likelySeconds = 0;
  let previous = evidence[0];
  for (let index = 1; index < evidence.length; index += 1) {
    const current = evidence[index];
    const gap = Math.max(0, current.at - previous.at);
    const boundedGap = Math.min(gap, ESTIMATE_MAX_UNSUPPORTED_GAP_SECONDS);
    if (previous.state === "inside" && current.state === "inside") {
      likelySeconds += boundedGap;
    } else if (previous.state === "inside" && current.state === "outside") {
      likelySeconds += current.kind === "exited" ? boundedGap : boundedGap / 2;
    } else if (previous.state === "outside" && current.state === "inside" && current.kind !== "entered") {
      likelySeconds += boundedGap / 2;
    }
    if (previous.state === "inside") {
      while (
        ambiguousCrossingIndex < ambiguousCrossings.length
        && ambiguousCrossings[ambiguousCrossingIndex] <= previous.at
      ) {
        ambiguousCrossingIndex += 1;
      }
      const ambiguousCrossingInGap = ambiguousCrossingIndex < ambiguousCrossings.length
        && ambiguousCrossings[ambiguousCrossingIndex] < current.at;
      const supportsMinimum = (
        gap <= MINIMUM_MAX_SUPPORTED_GAP_SECONDS
        && !ambiguousCrossingInGap
        && (current.kind === "seen_inside" || current.kind === "exited")
      );
      if (supportsMinimum) minimumIntervals.push([previous.at, current.at]);
    }
    previous = current;
  }

  return {
    firstSeenAt: evidence[0].at,
    lastSeenAt: evidence[evidence.length - 1].at,
    minimumSeconds: mergedIntervalSeconds(minimumIntervals),
    likelySeconds,
    evidencePoints: evidence.length,
  };
}

export function eventsForDay(events: AttendanceEvent[], day: string): AttendanceEvent[] {
  return events.filter((event) => localDayKey(number(event.occurred_at)) === day);
}

export function mergeAttendanceEvents(
  journal: AttendanceEvent[],
  historical: AttendanceEvent[],
): AttendanceEvent[] {
  const recordedPassages = new Set(
    historical
      .map((event) => {
        const passageId = text(event.passage_event_id).trim();
        if (!passageId) return "";
        return `${text(event.identity_label)}:${text(event.kind)}:${passageId}`;
      })
      .filter(Boolean),
  );
  const recordedPresence = new Map<string, Set<string>>();
  for (const event of historical) {
    const kind = text(event.kind);
    if (kind !== "seen_inside" && kind !== "seen_outside") continue;
    const subject = text(event.subject_id);
    const kinds = recordedPresence.get(subject) ?? new Set<string>();
    kinds.add(kind);
    recordedPresence.set(subject, kinds);
  }
  const merged = journal.filter((event) => {
    const kind = text(event.kind);
    const subject = text(event.subject_id);
    const passageId = text(event.passage_event_id).trim();
    if (passageId && recordedPassages.has(`${text(event.identity_label)}:${kind}:${passageId}`)) return false;
    const recordedKinds = recordedPresence.get(subject);
    if (recordedKinds?.has(kind)) return false;
    if (recordedKinds?.size && (kind === "entry_unconfirmed" || kind === "exit_unconfirmed")) return false;
    return true;
  });
  merged.push(...historical);
  return merged.sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
}

function attendanceGroups(
  events: AttendanceEvent[],
  status: SmartCampusStatus | null,
  knownLabels: Iterable<string> = [],
): Map<string, AttendanceEvent[]> {
  const groups = new Map<string, AttendanceEvent[]>();
  for (const event of events) {
    const subject = text(event.subject_id).trim();
    if (!subject.startsWith("known:")) continue;
    const group = groups.get(subject) ?? [];
    group.push(event);
    groups.set(subject, group);
  }
  const enrollment = record(status?.enrollment);
  const rawStates = Array.isArray(enrollment.identity_states) ? enrollment.identity_states : [];
  const labels = rawStates.length
    ? rawStates.map((item) => text(record(item).label).trim()).filter(Boolean)
    : (Array.isArray(enrollment.identities) ? enrollment.identities.map((item) => text(item).trim()).filter(Boolean) : []);
  labels.forEach((label) => {
    const id = `known:${label}`;
    if (!groups.has(id)) groups.set(id, []);
  });
  for (const rawLabel of knownLabels) {
    const label = text(rawLabel).trim();
    if (!label) continue;
    const id = `known:${label}`;
    if (!groups.has(id)) groups.set(id, []);
  }
  groups.forEach((group) => group.sort((a, b) => number(a.occurred_at) - number(b.occurred_at)));
  return groups;
}

export function attendanceRecordOpen(events: AttendanceEvent[]): boolean {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (isRecordingEvidence(events[index])) continue;
    const kind = text(events[index].kind);
    if (kind === "entered" || kind === "seen_inside") return true;
    if (kind === "exited" || kind === "seen_outside") return false;
  }
  return false;
}

function liveRoles(status: SmartCampusStatus | null): { inside: Set<string>; outside: Set<string> } {
  const inside = new Set<string>();
  const outside = new Set<string>();
  const streams = record(status?.streams);
  Object.values(streams).forEach((rawStream) => {
    const stream = record(rawStream);
    const camera = record(stream.camera);
    const roleText = text(camera.role).toLowerCase();
    const side = roleText.includes("inside") ? inside : roleText.includes("outside") ? outside : null;
    if (!side || !Array.isArray(stream.tracks)) return;
    stream.tracks.forEach((rawTrack) => {
      const track = record(rawTrack);
      const label = text(track.decision_label || track.label).trim();
      const statusText = text(track.decision_status);
      const accepted = statusText ? statusText === "accepted" : Boolean(track.is_known);
      if (label && Boolean(track.is_known) && accepted) side.add(label);
    });
  });
  return { inside, outside };
}

export function deriveAttendanceSubjects(
  events: AttendanceEvent[],
  status: SmartCampusStatus | null,
  knownLabels: Iterable<string> = [],
): AttendanceSubject[] {
  const groups = attendanceGroups(events, status, knownLabels);
  const occupancy = record(record(status?.passage).occupancy);
  const named = new Set((Array.isArray(occupancy.named) ? occupancy.named : []).map(String));
  const uncertain = new Set((Array.isArray(occupancy.uncertain) ? occupancy.uncertain : []).map(String));
  const roles = liveRoles(status);
  const result: AttendanceSubject[] = [];

  groups.forEach((group, id) => {
    const known = true;
    const label = id.slice("known:".length);
    const latestAt = group.reduce((latest, event) => Math.max(latest, number(event.occurred_at)), 0);
    let state: AttendanceState;
    let stateLabel: string;
    let active = false;
    let review = false;

    // An accepted live camera identity is the strongest current-side fact.
    // The occupancy ledger can briefly lag behind it after an ambiguous
    // crossing, so do not let a stale `uncertain` bit make Attendance disagree
    // with the live inside/outside view.
    if (roles.inside.has(label)) {
      state = "inside";
      stateLabel = "Currently seen inside";
      active = true;
    } else if (roles.outside.has(label)) {
      state = "outside";
      stateLabel = "Seen outside";
    } else if (uncertain.has(label)) {
      state = "review";
      stateLabel = "Presence uncertain";
      active = true;
      review = true;
    } else if (named.has(label)) {
      state = "inside-hidden";
      stateLabel = "Last known inside";
      active = true;
    } else if (attendanceRecordOpen(group)) {
      state = "stale-open";
      stateLabel = "Exit not observed";
      review = true;
    } else {
      state = "outside";
      stateLabel = "Not in room";
    }

    result.push({ id, known, label, state, stateLabel, events: group, latestAt, active, review });
  });

  return result.sort((a, b) => {
    if (a.active !== b.active) return a.active ? -1 : 1;
    return a.label.localeCompare(b.label);
  });
}

export function attendanceDayState(
  subject: AttendanceSubject,
  dayEvents: AttendanceEvent[],
  isToday: boolean,
  evidenceAvailable = true,
): AttendanceDayState {
  const hasInsideEvidence = dayEvents.some(
    (event) => event.kind === "entered" || event.kind === "seen_inside",
  );
  const insideNow = isToday && subject.state === "inside";
  const lastKnownInside = isToday && subject.state === "inside-hidden";
  const seen = hasInsideEvidence || insideNow;
  const review = !seen && (
    dayEvents.some((event) => event.kind === "entry_unconfirmed" || event.kind === "exit_unconfirmed")
    || (isToday && subject.review)
  );
  if (insideNow) {
    return { seen, review, insideNow, status: "inside", statusLabel: "Currently seen inside" };
  }
  if (seen) {
    return { seen, review, insideNow, status: "seen", statusLabel: "Seen today" };
  }
  if (lastKnownInside) {
    return { seen, review, insideNow, status: "last-known", statusLabel: "Last known inside" };
  }
  if (review) {
    return { seen, review, insideNow, status: "review", statusLabel: "Needs review" };
  }
  if (!evidenceAvailable) {
    return { seen, review, insideNow, status: "unavailable", statusLabel: "Evidence unavailable" };
  }
  return { seen, review, insideNow, status: "not-seen", statusLabel: "No observation" };
}
export function currentVisit(subject: AttendanceSubject): { value: string; lowerBound: boolean } {
  if (subject.state === "stale-open") return { value: "Open record", lowerBound: false };
  if (!subject.active) return { value: "--", lowerBound: false };
  let start: number | null = null;
  let confirmed = false;
  for (let index = subject.events.length - 1; index >= 0; index -= 1) {
    const event = subject.events[index];
    const kind = text(event.kind);
    if (kind === "exited" || kind === "seen_outside") break;
    if (kind === "entered" || kind === "seen_inside") {
      start = number(event.occurred_at);
      confirmed = kind === "entered";
    }
  }
  if (!start) return { value: "Open", lowerBound: false };
  const value = elapsedBetween(start);
  return { value: confirmed ? value : `>= ${value}`, lowerBound: !confirmed };
}

export function subjectStatus(subject: AttendanceSubject): { title: string; detail: string; tone: "good" | "warn" | "neutral" } {
  switch (subject.state) {
    case "review":
      return { title: "Presence uncertain", detail: "An unidentified exit conflicted with the named room roster. SmartCampus did not guess who left.", tone: "warn" };
    case "inside":
      return { title: "Currently seen inside", detail: "Currently recognized on the inside camera.", tone: "good" };
    case "inside-hidden":
      return { title: "Last known inside", detail: "No confirmed exit or accepted outside sighting has been seen, but there is no fresh inside-camera observation.", tone: "warn" };
    case "stale-open":
      return { title: "Exit not observed", detail: "The saved timeline ends inside, but the current runtime no longer has trusted inside state. The exact exit time is unknown, so no checkout time is invented.", tone: "warn" };
    case "outside":
      return subject.stateLabel === "Seen outside"
        ? { title: "Seen outside", detail: "Currently recognized on the outside camera; no active room presence is recorded.", tone: "neutral" }
        : { title: "Not in room", detail: "No active room presence is recorded.", tone: "neutral" };
    default:
      return { title: "Not in room", detail: "No active room presence is recorded.", tone: "neutral" };
  }
}

export interface TimelineEvent {
  event: AttendanceEvent;
  title: string;
  detail: string;
  duration?: string;
}

export interface AttendanceTimelineMoment {
  id: string;
  event: AttendanceEvent;
  title: string;
  side: "inside" | "outside" | null;
  startAt: number;
  endAt: number;
  events: AttendanceEvent[];
}

const TIMELINE_CONTINUITY_GAP_SECONDS = 10 * 60;
const TIMELINE_UNCONFIRMED_ATTACH_SECONDS = 60;
const TIMELINE_UNCONFIRMED_BURST_SECONDS = 30;

function attendanceEventTitle(kind: string): string {
  switch (kind) {
    case "entered": return "Entered room";
    case "exited": return "Exited room";
    case "seen_inside": return "Seen inside";
    case "seen_outside": return "Seen outside";
    case "entry_unconfirmed": return "Possible entry";
    case "exit_unconfirmed": return "Possible exit";
    default: return kind.replaceAll("_", " ");
  }
}

function attendanceSide(kind: string): "inside" | "outside" | null {
  if (kind === "entered" || kind === "seen_inside") return "inside";
  if (kind === "exited" || kind === "seen_outside") return "outside";
  return null;
}

export function attendanceTimelineMoments(events: AttendanceEvent[]): AttendanceTimelineMoment[] {
  const sorted = [...events]
    .filter((event) => number(event.occurred_at) > 0)
    .sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
  const moments: AttendanceTimelineMoment[] = [];
  let current: (AttendanceTimelineMoment & { lastPresenceAt: number }) | null = null;

  const createMoment = (
    event: AttendanceEvent,
    side: "inside" | "outside" | null,
  ): AttendanceTimelineMoment & { lastPresenceAt: number } => {
    const at = number(event.occurred_at);
    const kind = text(event.kind);
    const moment = {
      id: text(event.event_id, `${kind}:${at}`),
      event,
      title: side === null ? "Doorway activity" : attendanceEventTitle(kind),
      side,
      startAt: at,
      endAt: at,
      lastPresenceAt: at,
      events: [event],
    };
    moments.push(moment);
    return moment;
  };

  for (const event of sorted) {
    const kind = text(event.kind);
    const at = number(event.occurred_at);
    const side = attendanceSide(kind);
    const confirmedCrossing = kind === "entered" || kind === "exited";

    if (side !== null) {
      const canContinue = (
        !confirmedCrossing
        && current !== null
        && current.side === side
        && at - current.lastPresenceAt <= TIMELINE_CONTINUITY_GAP_SECONDS
      );
      if (!canContinue || current === null) {
        current = createMoment(event, side);
      } else {
        current.events.push(event);
        current.endAt = Math.max(current.endAt, at);
        current.lastPresenceAt = at;
      }
      continue;
    }

    if (kind !== "entry_unconfirmed" && kind !== "exit_unconfirmed") continue;
    if (
      current !== null
      && current.side !== null
      && at - current.lastPresenceAt <= TIMELINE_UNCONFIRMED_ATTACH_SECONDS
    ) {
      current.events.push(event);
      current.endAt = Math.max(current.endAt, at);
      continue;
    }
    if (
      current !== null
      && current.side === null
      && at - current.endAt <= TIMELINE_UNCONFIRMED_BURST_SECONDS
    ) {
      current.events.push(event);
      current.endAt = at;
      continue;
    }
    current = createMoment(event, null);
  }

  return moments.sort((a, b) => b.startAt - a.startAt);
}

export function attendanceTimelineChildTitle(
  event: AttendanceEvent,
  previous?: AttendanceEvent,
): string {
  const kind = text(event.kind);
  if (
    (kind === "seen_inside" || kind === "seen_outside")
    && previous
    && attendanceSide(text(previous.kind)) === attendanceSide(kind)
    && typeof event.track_id === "number"
    && typeof previous.track_id === "number"
    && event.track_id !== previous.track_id
  ) {
    return "Seen again";
  }
  return attendanceEventTitle(kind);
}

export function timeline(subject: AttendanceSubject): TimelineEvent[] {
  const durations = new Map<string, string>();
  let start: number | null = null;
  let confirmedStart = false;
  let lastInside: number | null = null;
  for (const event of subject.events) {
    const kind = text(event.kind);
    if (kind === "entered") {
      start = number(event.occurred_at);
      confirmedStart = true;
      lastInside = start;
    } else if (kind === "seen_inside") {
      const observedAt = number(event.occurred_at);
      if (start == null) {
        start = observedAt;
        confirmedStart = false;
      }
      lastInside = observedAt;
    } else if ((kind === "exited" || kind === "seen_outside") && start != null) {
      const end = number(event.occurred_at);
      const id = text(event.event_id, `${kind}:${end}`);
      if (kind === "exited") {
        durations.set(
          id,
          confirmedStart
            ? `confirmed visit ${elapsedBetween(start, end)}`
            : `first inside sighting to confirmed exit spans ${elapsedBetween(start, end)}; entry time unknown`,
        );
      } else if (lastInside != null && lastInside > start) {
        durations.set(id, `inside sightings span ${elapsedBetween(start, lastInside)}; continuous presence not proven`);
      } else {
        durations.set(id, `exit not observed; visit was no longer than ${elapsedBetween(start, end)}`);
      }
      start = null;
      confirmedStart = false;
      lastInside = null;
    }
  }

  const titles: Record<string, string> = {
    entered: "Entered room",
    exited: "Exited room",
    seen_inside: "Seen inside",
    seen_outside: "Seen outside - exit not observed",
    entry_unconfirmed: "Possible entry - not confirmed",
    exit_unconfirmed: "Possible exit - not confirmed",
  };
  return [...subject.events].reverse().map((event) => {
    const kind = text(event.kind);
    const confidence = typeof event.confidence === "number" ? ` / ${(event.confidence * 100).toFixed(0)}% match` : "";
    const evidenceSource = recordingEvidenceSource(event);
    const detail =
      kind === "entered" || kind === "exited"
        ? `${evidenceSource === "recording_manual"
          ? "Manually identified doorway crossing from saved recording"
          : evidenceSource === "recording"
            ? "Confirmed doorway crossing from saved recording"
            : "Confirmed doorway crossing"}${confidence}`
        : kind === "seen_inside"
          ? `Accepted face recognition${confidence}`
          : kind === "seen_outside"
            ? `Accepted face recognition${confidence}. Exact exit time is unknown.`
          : `${text(event.detail, "Did not change attendance")}${event.certainty ? ` / ${event.certainty}` : ""}`;
    const id = text(event.event_id, `${kind}:${number(event.occurred_at)}`);
    return { event, title: titles[kind] ?? kind.replaceAll("_", " "), detail, duration: durations.get(id) };
  });
}
