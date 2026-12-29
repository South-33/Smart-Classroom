import type { AttendanceEvent, AttendanceUnnamedPayload, SmartCampusStatus } from "../types";
import { elapsedBetween, number, record, text } from "./data";
import { liveRoomPresence } from "./presence";
import { siteDayKey } from "./siteTime";

type AttendanceState =
  | "inside"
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







export interface AttendanceDayState {
  seen: boolean;
  review: boolean;
  insideNow: boolean;
  status: "inside" | "seen" | "sighting" | "not-seen" | "review" | "unavailable";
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


function recordingEvidenceSource(event: AttendanceEvent): string {
  return text(event.historical_source).trim().toLowerCase();
}

function isRecordingEvidence(event: AttendanceEvent): boolean {
  return recordingEvidenceSource(event).startsWith("recording");
}



export function eventsForDay(events: AttendanceEvent[], day: string): AttendanceEvent[] {
  return events.filter((event) => siteDayKey(number(event.occurred_at)) === day);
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
  const inside = new Set(liveRoomPresence(status).labels);
  const outside = new Set<string>();
  const streams = record(status?.streams);
  Object.values(streams).forEach((rawStream) => {
    const stream = record(rawStream);
    const camera = record(stream.camera);
    const roleText = text(camera.role).toLowerCase();
    if (!roleText.includes("outside") || !Array.isArray(stream.tracks)) return;
    stream.tracks.forEach((rawTrack) => {
      const track = record(rawTrack);
      const label = text(track.decision_label || track.label).trim();
      const statusText = text(track.decision_status);
      const accepted = statusText ? statusText === "accepted" : Boolean(track.is_known);
      if (label && Boolean(track.is_known) && accepted) outside.add(label);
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

    if (roles.inside.has(label)) {
      state = "inside";
      stateLabel = "Currently seen inside";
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

export function attendanceDayState(
  subject: AttendanceSubject,
  dayEvents: AttendanceEvent[],
  isToday: boolean,
  evidenceAvailable = true,
): AttendanceDayState {
  const hasPassageEvidence = dayEvents.some(confirmed);
  const insideNow = isToday && subject.state === "inside";
  const seen = hasPassageEvidence;
  const review = !seen && (
    dayEvents.some((event) => event.kind === "entry_unconfirmed" || event.kind === "exit_unconfirmed")
    || (isToday && subject.review)
  );
  if (insideNow) {
    return { seen, review, insideNow, status: "inside", statusLabel: "Currently seen inside" };
  }
  if (seen) {
    return { seen, review, insideNow, status: "seen", statusLabel: "Passage recorded" };
  }
  const inside = dayEvents.some((event) => event.kind === "seen_inside");
  const outside = dayEvents.some((event) => event.kind === "seen_outside");
  if (review || inside || outside) {
    const statusLabel = inside && outside ? "Seen on both cameras" : inside ? "Seen inside"
      : outside ? "Seen outside" : "Unconfirmed";
    return { seen, review, insideNow, status: review ? "review" : "sighting", statusLabel };
  }
  if (!evidenceAvailable) {
    return { seen, review, insideNow, status: "unavailable", statusLabel: "Evidence unavailable" };
  }
  return { seen, review, insideNow, status: "not-seen", statusLabel: "No observation" };
}


export function subjectStatus(subject: AttendanceSubject): { title: string; detail: string; tone: "good" | "warn" | "neutral" } {
  switch (subject.state) {
    case "inside":
      return { title: "Currently seen inside", detail: "Currently recognized on the inside camera.", tone: "good" };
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
  transitionAt?: number;
  startAt: number;
  endAt: number;
  events: AttendanceEvent[];
}

const TIMELINE_CONTINUITY_GAP_SECONDS = 10 * 60;
// Match the recorder's contact window for presentation only. A camera change
// does not create a Passage event, name a crossing, or change the roster.
const HANDOFF_SECONDS = 5;

export function attendanceEventTitle(kind = ""): string {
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

function confirmed(event: AttendanceEvent): boolean {
  return event.kind === "entered" || event.kind === "exited";
}

export function attendanceTimelineMoments(events: AttendanceEvent[]): AttendanceTimelineMoment[] {
  const sorted = events
    .filter((event) => number(event.occurred_at) > 0)
    .sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
  const moments: AttendanceTimelineMoment[] = [];
  let lastPresenceAt = 0;

  for (const event of sorted) {
    const kind = text(event.kind);
    const at = number(event.occurred_at);
    const side = attendanceSide(kind);
    if (!side && kind !== "entry_unconfirmed" && kind !== "exit_unconfirmed") continue;

    const id = text(event.event_id, `${kind}:${at}`);
    const current = moments.at(-1);
    if (current && current.event.subject_id === event.subject_id && siteDayKey(current.startAt) === siteDayKey(at)) {
      const recent = !confirmed(current.event) && at - lastPresenceAt <= HANDOFF_SECONDS
        && (!current.transitionAt || (at - current.transitionAt <= HANDOFF_SECONDS
          && (!confirmed(event) || side === current.side)));
      const continues = side && !confirmed(event) && side === current.side
        && at - lastPresenceAt <= TIMELINE_CONTINUITY_GAP_SECONDS;
      const supporting = !side && (current.side ? at - lastPresenceAt <= 60 : at - current.endAt <= 30);
      if (recent || continues || supporting) {
        if (confirmed(event)) {
          // The crossing, not a nearby sighting, owns the headline and seek time.
          current.id = id;
          current.event = event;
          current.title = attendanceEventTitle(kind);
          current.transitionAt = undefined;
        } else if (side && current.side && current.side !== side) {
          current.title = current.transitionAt ? "Doorway activity" :
            side === "inside" ? "Outside → inside" : "Inside → outside";
          current.transitionAt ??= lastPresenceAt;
        }
        if (side) {
          lastPresenceAt = at;
          current.side = side;
        }
        current.events.push(event);
        current.endAt = at;
        continue;
      }
    }
    lastPresenceAt = at;
    moments.push({
      id, event, title: side ? attendanceEventTitle(kind) : "Doorway activity",
      side, startAt: at, endAt: at, events: [event],
    });
  }

  return moments.reverse();
}

// Collapse short same-side bursts for display. Keep every raw timestamp and
// recording coordinate accessible; never seek a substitute when footage is missing.
export function attendanceEvidenceGroups(events: AttendanceEvent[]): AttendanceEvent[][] {
  const groups: AttendanceEvent[][] = [];
  for (const event of events) {
    const group = groups.at(-1);
    if (group && (event.kind === "seen_inside" || event.kind === "seen_outside")
        && event.kind === group[0].kind && number(event.occurred_at) - number(group[0].occurred_at) <= 10) {
      group.push(event);
    } else groups.push([event]);
  }
  return groups;
}

type Unnamed = NonNullable<AttendanceUnnamedPayload["events"]>[number];

// crossing_index returns unique IDs in time order, already scoped to the day.
// One queue per direction avoids treating an entry and exit as one person's trip.
export function unnamedActivity(events: Unnamed[]): Unnamed[][] {
  const groups: Unnamed[][] = [];
  const latest = new Map<string, Unnamed[]>();
  for (const event of events) {
    let group = latest.get(event.direction);
    if (!group || group.length >= 12 || event.occurred_at - group[0].occurred_at > 120) {
      group = [];
      latest.set(event.direction, group);
      groups.push(group);
    }
    group.push(event);
  }
  return groups;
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
