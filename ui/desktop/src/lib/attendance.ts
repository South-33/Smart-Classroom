import type { AttendanceEvent, SmartCampusStatus } from "../types";
import { elapsedBetween, number, record, text } from "./data";

export type AttendanceState =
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
  likelySeconds: number;
  evidencePoints: number;
}

const ESTIMATE_MAX_UNSUPPORTED_GAP_SECONDS = 30 * 60;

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
      return { at, state };
    })
    .filter((item): item is { at: number; state: "inside" | "outside" } => item.at > 0 && item.state !== null)
    .sort((a, b) => a.at - b.at);

  if (!evidence.length) {
    return { firstSeenAt: 0, lastSeenAt: 0, likelySeconds: 0, evidencePoints: 0 };
  }

  let likelySeconds = 0;
  let previous = evidence[0];
  for (let index = 1; index < evidence.length; index += 1) {
    const current = evidence[index];
    const gap = Math.max(0, current.at - previous.at);
    if (previous.state === "inside") {
      likelySeconds += Math.min(gap, ESTIMATE_MAX_UNSUPPORTED_GAP_SECONDS);
    }
    previous = current;
  }

  return {
    firstSeenAt: evidence[0].at,
    lastSeenAt: evidence[evidence.length - 1].at,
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
  const journalPassages = new Set(
    journal
      .map((event) => {
        const passageId = text(event.passage_event_id).trim();
        if (!passageId) return "";
        return `${text(event.identity_label)}:${text(event.kind)}:${passageId}:${localDayKey(number(event.occurred_at))}`;
      })
      .filter(Boolean),
  );
  const merged = [...journal];
  for (const event of historical) {
    const passageId = text(event.passage_event_id).trim();
    const key = passageId
      ? `${text(event.identity_label)}:${text(event.kind)}:${passageId}:${localDayKey(number(event.occurred_at))}`
      : "";
    if (key && journalPassages.has(key)) continue;
    merged.push(event);
  }
  return merged.sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
}

export function attendanceGroups(events: AttendanceEvent[], status: SmartCampusStatus | null): Map<string, AttendanceEvent[]> {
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
  groups.forEach((group) => group.sort((a, b) => number(a.occurred_at) - number(b.occurred_at)));
  return groups;
}

export function attendanceRecordOpen(events: AttendanceEvent[]): boolean {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (text(events[index].historical_source) === "recording") continue;
    const kind = text(events[index].kind);
    if (kind === "entered" || kind === "seen_inside") return true;
    if (kind === "exited" || kind === "seen_outside") return false;
  }
  return false;
}

export function liveRoles(status: SmartCampusStatus | null): { inside: Set<string>; outside: Set<string> } {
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

export function deriveAttendanceSubjects(events: AttendanceEvent[], status: SmartCampusStatus | null): AttendanceSubject[] {
  const groups = attendanceGroups(events, status);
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

    if (uncertain.has(label)) {
      state = "review";
      stateLabel = "Presence uncertain";
      active = true;
      review = true;
    } else if (named.has(label) && roles.inside.has(label)) {
      state = "inside";
      stateLabel = "Inside now";
      active = true;
    } else if (named.has(label)) {
      state = "inside-hidden";
      stateLabel = "Inside - not visible";
      active = true;
    } else if (roles.outside.has(label)) {
      state = "outside";
      stateLabel = "Seen outside";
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
      return { title: "Inside now", detail: "Currently recognized on the inside camera.", tone: "good" };
    case "inside-hidden":
      return { title: "Inside - not currently visible", detail: "No confirmed exit or accepted outside sighting has been seen, so this visit remains open.", tone: "warn" };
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
    const detail =
      kind === "entered" || kind === "exited"
        ? `${text(event.historical_source) === "recording" ? "Confirmed doorway crossing from saved recording" : "Confirmed doorway crossing"}${confidence}`
        : kind === "seen_inside"
          ? `Accepted face recognition${confidence}`
          : kind === "seen_outside"
            ? `Accepted face recognition${confidence}. Exact exit time is unknown.`
          : `${text(event.detail, "Did not change attendance")}${event.certainty ? ` / ${event.certainty}` : ""}`;
    const id = text(event.event_id, `${kind}:${number(event.occurred_at)}`);
    return { event, title: titles[kind] ?? kind.replaceAll("_", " "), detail, duration: durations.get(id) };
  });
}

export function confirmedVisitCount(events: AttendanceEvent[]): number {
  const entered = events.filter((event) => event.kind === "entered").length;
  return entered || (events.some((event) => event.kind === "seen_inside") ? 1 : 0);
}
