import type { AttendanceEvent, SmartCampusStatus } from "../types";
import { elapsedBetween, number, record, text } from "./data";

export type AttendanceState =
  | "inside"
  | "inside-hidden"
  | "review"
  | "outside"
  | "stale-open"
  | "unknown-open"
  | "completed"
  | "unmatched-exit"
  | "signal";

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

export function attendanceGroups(events: AttendanceEvent[], status: SmartCampusStatus | null): Map<string, AttendanceEvent[]> {
  const groups = new Map<string, AttendanceEvent[]>();
  for (const event of events) {
    const subject = text(event.subject_id).trim();
    if (!subject) continue;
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
    const known = id.startsWith("known:");
    const label = known ? id.slice("known:".length) : unknownLabel(group);
    const latestAt = group.reduce((latest, event) => Math.max(latest, number(event.occurred_at)), 0);
    let state: AttendanceState;
    let stateLabel: string;
    let active = false;
    let review = false;

    if (known) {
      if (uncertain.has(label)) {
        state = "review";
        stateLabel = "Needs review";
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
        stateLabel = "No confirmed exit";
        review = true;
      } else {
        state = "outside";
        stateLabel = "Not in room";
      }
    } else {
      const hasEntry = group.some((event) => event.kind === "entered");
      const hasExit = group.some((event) => event.kind === "exited");
      if (hasEntry && !hasExit) {
        state = "unknown-open";
        stateLabel = "Open visit";
        active = true;
      } else if (hasEntry && hasExit) {
        state = "completed";
        stateLabel = "Completed visit";
      } else if (hasExit) {
        state = "unmatched-exit";
        stateLabel = "Unmatched exit";
        review = true;
      } else {
        state = "signal";
        stateLabel = "Unconfirmed movement";
        review = true;
      }
    }

    result.push({ id, known, label, state, stateLabel, events: group, latestAt, active, review });
  });

  return result.sort((a, b) => {
    if (a.active !== b.active) return a.active ? -1 : 1;
    if (a.known !== b.known) return a.known ? -1 : 1;
    if (a.known && b.known) return a.label.localeCompare(b.label);
    return b.latestAt - a.latestAt;
  });
}

function unknownLabel(events: AttendanceEvent[]): string {
  const first = events.reduce((value, event) => Math.min(value, number(event.occurred_at, Number.POSITIVE_INFINITY)), Number.POSITIVE_INFINITY);
  if (!Number.isFinite(first)) return "Unidentified visit";
  return `Unidentified - ${new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(new Date(first * 1000))}`;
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
      return { title: "Presence needs review", detail: "An unidentified exit conflicted with the named room roster. SmartCampus did not guess who left.", tone: "warn" };
    case "inside":
      return { title: "Inside now", detail: "Currently recognized on the inside camera.", tone: "good" };
    case "inside-hidden":
      return { title: "Inside - not currently visible", detail: "No confirmed exit or accepted outside sighting has been seen, so this visit remains open.", tone: "warn" };
    case "stale-open":
      return { title: "No confirmed exit - current state uncertain", detail: "The saved timeline ends inside, but the current runtime has no matching active presence. A restart or missed exit may explain it, so no checkout time is invented.", tone: "warn" };
    case "outside":
      return subject.stateLabel === "Seen outside"
        ? { title: "Seen outside", detail: "Currently recognized on the outside camera; no active room presence is recorded.", tone: "neutral" }
        : { title: "Not in room", detail: "No active room presence is recorded.", tone: "neutral" };
    case "unknown-open":
      return { title: "Unidentified person may still be inside", detail: "The entry remains open because no confirmed matching exit has been recorded.", tone: "warn" };
    case "completed":
      return { title: "Visit completed", detail: "This unidentified crossing has a confirmed exit.", tone: "neutral" };
    case "unmatched-exit":
      return { title: "Unmatched exit", detail: "A confirmed unidentified exit was seen, but there is no saved entry to pair it with.", tone: "warn" };
    default:
      return { title: "Unconfirmed movement", detail: "This signal did not change room attendance.", tone: "warn" };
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
  for (const event of subject.events) {
    const kind = text(event.kind);
    if (kind === "entered") {
      start = number(event.occurred_at);
      confirmedStart = true;
    } else if (kind === "seen_inside" && start == null) {
      start = number(event.occurred_at);
      confirmedStart = false;
    } else if ((kind === "exited" || kind === "seen_outside") && start != null) {
      const end = number(event.occurred_at);
      const id = text(event.event_id, `${kind}:${end}`);
      durations.set(id, `${confirmedStart && kind === "exited" ? "visit" : "at least"} ${elapsedBetween(start, end)}`);
      start = null;
      confirmedStart = false;
    }
  }

  const titles: Record<string, string> = {
    entered: "Entered room",
    exited: "Exited room",
    seen_inside: "Seen inside",
    seen_outside: "Seen outside",
    entry_unconfirmed: "Possible entry - not confirmed",
    exit_unconfirmed: "Possible exit - not confirmed",
  };
  return [...subject.events].reverse().map((event) => {
    const kind = text(event.kind);
    const confidence = typeof event.confidence === "number" ? ` / ${(event.confidence * 100).toFixed(0)}% match` : "";
    const detail =
      kind === "entered" || kind === "exited"
        ? `Confirmed doorway crossing${confidence}`
        : kind === "seen_inside" || kind === "seen_outside"
          ? `Accepted face recognition${confidence}`
          : `${text(event.detail, "Did not change attendance")}${event.certainty ? ` / ${event.certainty}` : ""}`;
    const id = text(event.event_id, `${kind}:${number(event.occurred_at)}`);
    return { event, title: titles[kind] ?? kind.replaceAll("_", " "), detail, duration: durations.get(id) };
  });
}

export function confirmedVisitCount(events: AttendanceEvent[]): number {
  const entered = events.filter((event) => event.kind === "entered").length;
  return entered || (events.some((event) => event.kind === "seen_inside") ? 1 : 0);
}
