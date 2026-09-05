import { describe, expect, it } from "vitest";
import {
  type AttendanceSubject,
  attendanceEvidenceNotice,
  attendancePeriodSummary,
  attendanceDayState,
  attendancePresenceEstimate,
  attendanceRecordOpen,
  attendanceTimelineMoments,
  attendanceVisits,
  currentVisit,
  deriveAttendanceSubjects,
  eventsForDay,
  localDayKey,
  mergeAttendanceEvents,
  subjectStatus,
  timeline,
} from "./attendance";
import type { AttendanceEvent, SmartCampusStatus } from "../types";

const event = (kind: string, at: number, subject = "known:Alice"): AttendanceEvent => ({
  event_id: `${kind}-${at}`,
  subject_id: subject,
  kind,
  occurred_at: at,
});

describe("attendance state", () => {
  it("states which attendance evidence source is unavailable", () => {
    expect(attendanceEvidenceNotice(true, false)).toBe(
      "Recording evidence is unavailable for this day. Attendance journal results are still shown, so no-observation counts may be incomplete.",
    );
    expect(attendanceEvidenceNotice(false, true)).toBe(
      "The attendance journal is unavailable on this Jetson. Showing recording evidence only, so no-observation counts are incomplete.",
    );
    expect(attendanceEvidenceNotice(false, false)).toBe(
      "Attendance and recording evidence are unavailable for this day. No-observation counts are hidden.",
    );
    expect(attendanceEvidenceNotice(true, true)).toBeNull();
  });

  it("does not call missing evidence a no-observation result", () => {
    const subject: AttendanceSubject = {
      id: "known:Alice", known: true, label: "Alice", state: "outside", stateLabel: "Outside",
      events: [] as AttendanceEvent[], latestAt: 0, active: false, review: false,
    };
    expect(attendanceDayState(subject, [], false, false)).toMatchObject({
      seen: false, status: "unavailable", statusLabel: "Evidence unavailable",
    });
    expect(attendanceDayState(subject, [], false, true)).toMatchObject({
      seen: false, status: "not-seen", statusLabel: "No observation",
    });
  });

  it("keeps a saved inside record open when the runtime has no exit", () => {
    const events = [event("entered", 100), event("seen_inside", 120)];
    expect(attendanceRecordOpen(events)).toBe(true);
    const subjects = deriveAttendanceSubjects(events, { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: [] } } } as SmartCampusStatus);
    expect(subjects[0].state).toBe("stale-open");
    expect(subjectStatus(subjects[0]).detail).toContain("no checkout time is invented");
    expect(currentVisit(subjects[0]).value).toBe("Open record");
  });

  it("does not use a manual historical recording label as live occupancy", () => {
    const manuallyRecovered = {
      ...event("entered", 100),
      historical_source: "recording_manual",
      certainty: "manual",
    };
    expect(attendanceRecordOpen([manuallyRecovered])).toBe(false);
  });

  it("marks ambiguous named occupancy for review instead of choosing who left", () => {
    const status = { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: ["Alice"] } } } as SmartCampusStatus;
    const subject = deriveAttendanceSubjects([], status)[0];
    expect(subject.state).toBe("review");
    expect(subject.active).toBe(true);
  });

  it("lets an accepted live inside identity override stale occupancy uncertainty", () => {
    const status = {
      enrollment: { identities: ["Alice"] },
      passage: { occupancy: { named: [], uncertain: ["Alice"] } },
      streams: {
        A: {
          camera: { role: "inside_cam" },
          tracks: [{
            is_known: true,
            decision_status: "accepted",
            decision_label: "Alice",
          }],
        },
      },
    } as SmartCampusStatus;

    const subject = deriveAttendanceSubjects([], status)[0];
    expect(subject.state).toBe("inside");
    expect(subject.stateLabel).toBe("Currently seen inside");
    expect(subject.active).toBe(true);
    expect(subject.review).toBe(false);
  });

  it("does not present durable named occupancy as a fresh inside observation", () => {
    const status = {
      enrollment: { identities: ["Alice"] },
      passage: { occupancy: { named: ["Alice"], uncertain: [] } },
      streams: {},
    } as SmartCampusStatus;

    const subject = deriveAttendanceSubjects([], status)[0];
    expect(subject.state).toBe("inside-hidden");
    expect(subject.stateLabel).toBe("Last known inside");
    expect(subjectStatus(subject).title).toBe("Last known inside");
    expect(attendanceDayState(subject, [], true)).toMatchObject({
      seen: false,
      insideNow: false,
      status: "last-known",
      statusLabel: "Last known inside",
    });
  });

  it("uses observation labels instead of claiming absence without evidence", () => {
    const [subject] = deriveAttendanceSubjects(
      [],
      { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: [] } } } as SmartCampusStatus,
    );
    expect(attendanceDayState(subject, [], false)).toMatchObject({
      seen: false,
      status: "not-seen",
      statusLabel: "No observation",
    });
    expect(attendanceDayState(subject, [event("seen_inside", 100)], false)).toMatchObject({
      seen: true,
      status: "seen",
      statusLabel: "Seen today",
    });
  });

  it("lets an accepted live outside identity override stale occupancy state", () => {
    const status = {
      enrollment: { identities: ["Alice"] },
      passage: { occupancy: { named: ["Alice"], uncertain: ["Alice"] } },
      streams: {
        B: {
          camera: { role: "outside_cam" },
          tracks: [{
            is_known: true,
            decision_status: "accepted",
            decision_label: "Alice",
          }],
        },
      },
    } as SmartCampusStatus;

    const subject = deriveAttendanceSubjects([], status)[0];
    expect(subject.state).toBe("outside");
    expect(subject.stateLabel).toBe("Seen outside");
    expect(subject.active).toBe(false);
    expect(subject.review).toBe(false);
  });

  it("ignores anonymous events completely", () => {
    expect(deriveAttendanceSubjects([event("entered", 100, "unknown:1"), event("exited", 120, "unknown:1")], null)).toEqual([]);
  });

  it("keeps a known roster label during live-status loss without inventing current presence", () => {
    const [subject] = deriveAttendanceSubjects([], null, ["Alice"]);
    expect(subject).toMatchObject({
      id: "known:Alice",
      label: "Alice",
      state: "outside",
      active: false,
      review: false,
    });
    expect(attendanceDayState(subject, [], true)).toMatchObject({
      insideNow: false,
      status: "not-seen",
      statusLabel: "No observation",
    });
  });

  it("labels an outside sighting without an observed exit as an uncertain end", () => {
    const events = [
      event("entered", 3_600),
      event("seen_inside", 9_900),
      event("seen_outside", 10_800),
    ];
    const [subject] = deriveAttendanceSubjects(events, { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: [] } } } as SmartCampusStatus);
    const outside = timeline(subject)[0];

    expect(outside.title).toBe("Seen outside - exit not observed");
    expect(outside.detail).toContain("Exact exit time is unknown");
    expect(outside.duration).toContain("inside sightings span");
    expect(outside.duration).toContain("continuous presence not proven");
  });

  it("summarizes exact and lower-bound visits without inventing missing exit time", () => {
    const base = new Date(2026, 7, 24, 13, 0, 0).getTime() / 1000;
    const events = [
      event("entered", base),
      event("exited", base + 3600),
      event("entered", base + 7200),
      event("seen_inside", base + 8100),
      event("seen_outside", base + 9000),
    ];
    const visits = attendanceVisits(events);
    const day = localDayKey(base);
    const summary = attendancePeriodSummary(events, (at) => localDayKey(at) === day);

    expect(visits).toHaveLength(2);
    expect(visits[0]).toMatchObject({ trackedSeconds: 3600, lowerBound: false, endKind: "exited" });
    expect(visits[1]).toMatchObject({ trackedSeconds: 0, observationSpanSeconds: 900, lowerBound: true, endKind: "seen_outside" });
    expect(summary).toMatchObject({
      visits: 2,
      trackedSeconds: 3600,
      lowerBound: true,
      exactVisits: 1,
      partialVisits: 1,
      outsideSightings: 1,
      attendedDays: 1,
      firstSeenAt: base,
      lastSeenAt: base + 9000,
    });
    expect(eventsForDay(events, day)).toHaveLength(5);
  });

  it("uses confirmed recording passages as history without making them current presence", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const historical: AttendanceEvent[] = [
      { ...event("entered", base), identity_label: "Alice", passage_event_id: "p1", historical_source: "recording" },
      { ...event("exited", base + 600), identity_label: "Alice", passage_event_id: "p2", historical_source: "recording" },
    ];
    const merged = mergeAttendanceEvents([], historical);
    const [subject] = deriveAttendanceSubjects(
      merged,
      { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: [] } } } as SmartCampusStatus,
    );

    expect(attendanceVisits(subject.events)).toHaveLength(1);
    expect(attendanceVisits(subject.events)[0].trackedSeconds).toBe(600);
    expect(subject.state).toBe("outside");
    expect(subject.review).toBe(false);
  });

  it("prefers recorded passage timing over a duplicate journal passage", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const journal: AttendanceEvent[] = [{
      ...event("entered", base),
      identity_label: "Alice",
      passage_event_id: "p1",
    }];
    const historical: AttendanceEvent[] = [{
      ...event("entered", base + 1),
      event_id: "recording:p1",
      identity_label: "Alice",
      passage_event_id: "p1",
      historical_source: "recording",
    }];

    expect(mergeAttendanceEvents(journal, historical)).toEqual(historical);
  });

  it("uses recorded sightings instead of duplicate journal sightings and unconfirmed noise", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const journal = [event("seen_inside", base), event("exit_unconfirmed", base + 2)];
    const historical: AttendanceEvent[] = [{
      ...event("seen_inside", base + 30 * 60),
      event_id: "recording-presence:alice",
      historical_source: "recording_presence",
    }];

    expect(mergeAttendanceEvents(journal, historical)).toEqual(historical);
  });

  it("does not turn repeated entries with a missed exit into one exact long visit", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const visits = attendanceVisits([
      event("entered", base),
      event("seen_inside", base + 60),
      event("entered", base + 600),
      event("exited", base + 900),
    ]);

    expect(visits).toHaveLength(2);
    expect(visits[0]).toMatchObject({
      start: base,
      end: base + 600,
      endKind: null,
      trackedSeconds: 0,
      observationSpanSeconds: 60,
      lowerBound: true,
    });
    expect(visits[1]).toMatchObject({
      start: base + 600,
      end: base + 900,
      endKind: "exited",
      trackedSeconds: 300,
      lowerBound: false,
    });
  });

  it("does not turn two inside sightings into continuous confirmed attendance", () => {
    const base = new Date(2026, 7, 24, 13, 0, 0).getTime() / 1000;
    const events = [
      event("seen_inside", base),
      event("seen_inside", base + 7200),
    ];
    const visits = attendanceVisits(events);
    const day = localDayKey(base);
    const summary = attendancePeriodSummary(events, (at) => localDayKey(at) === day);

    expect(visits).toHaveLength(1);
    expect(visits[0]).toMatchObject({
      trackedSeconds: 0,
      observationSpanSeconds: 7200,
      lowerBound: true,
    });
    expect(summary).toMatchObject({
      trackedSeconds: 0,
      exactVisits: 0,
      partialVisits: 1,
      firstSeenAt: base,
      lastSeenAt: base + 7200,
    });
  });

  it("keeps strict time separate from a bounded likely-presence estimate", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const events = [
      event("entered", base),
      event("entered", base + 600),
      event("seen_inside", base + 1200),
      event("seen_inside", base + 1800),
      event("exited", base + 2400),
    ];

    const strict = attendancePeriodSummary(events, () => true);
    const estimate = attendancePresenceEstimate(events, () => true);

    // The repeated entry prevents us from claiming one exact 40-minute visit.
    expect(strict.trackedSeconds).toBe(1800);
    // The medium-confidence estimate can still use the reinforcing sightings.
    expect(estimate.minimumSeconds).toBe(1800);
    expect(estimate.likelySeconds).toBe(2400);
    expect(estimate.firstSeenAt).toBe(base);
    expect(estimate.lastSeenAt).toBe(base + 2400);
  });

  it("does not bridge more than thirty minutes without fresh evidence", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const estimate = attendancePresenceEstimate([
      event("seen_inside", base),
      event("seen_inside", base + 7200),
    ], () => true);

    expect(estimate.minimumSeconds).toBe(0);
    expect(estimate.likelySeconds).toBe(1800);
  });

  it("uses the midpoint when only camera sightings bound a side change", () => {
    const base = new Date(2026, 7, 29, 10, 0, 0).getTime() / 1000;
    const estimate = attendancePresenceEstimate([
      event("seen_inside", base),
      event("seen_outside", base + 10 * 60),
      event("seen_inside", base + 20 * 60),
      event("exited", base + 25 * 60),
    ], () => true);

    expect(estimate.likelySeconds).toBe(15 * 60);
  });

  it("uses repeated inside evidence as a conservative lower bound", () => {
    const base = new Date(2026, 7, 29, 10, 0, 0).getTime() / 1000;
    const estimate = attendancePresenceEstimate([
      event("seen_inside", base),
      event("seen_inside", base + 5 * 60),
      event("seen_inside", base + 10 * 60),
      event("seen_inside", base + 32 * 60),
    ], () => true);

    // The first two gaps are supported by another accepted inside sighting
    // within 10 minutes. The final long blind gap stays estimate-only.
    expect(estimate.minimumSeconds).toBe(10 * 60);
    expect(estimate.likelySeconds).toBe(32 * 60);
  });

  it("does not bridge a repeated entry or an outside sighting into the minimum", () => {
    const base = new Date(2026, 7, 29, 10, 0, 0).getTime() / 1000;
    const estimate = attendancePresenceEstimate([
      event("seen_inside", base),
      event("entered", base + 5 * 60),
      event("seen_inside", base + 6 * 60),
      event("seen_outside", base + 10 * 60),
      event("seen_inside", base + 11 * 60),
    ], () => true);

    expect(estimate.minimumSeconds).toBe(60);
  });

  it("does not bridge doorway ambiguity into the conservative minimum", () => {
    const base = new Date(2026, 7, 29, 10, 0, 0).getTime() / 1000;
    const estimate = attendancePresenceEstimate([
      event("seen_inside", base),
      event("exit_unconfirmed", base + 2 * 60),
      event("seen_inside", base + 5 * 60),
      event("seen_inside", base + 10 * 60),
    ], () => true);

    expect(estimate.minimumSeconds).toBe(5 * 60);
    expect(estimate.likelySeconds).toBe(10 * 60);
  });

  it("rejects an otherwise matched entry and exit when doorway evidence contradicts it", () => {
    const base = new Date(2026, 7, 29, 10, 0, 0).getTime() / 1000;
    const estimate = attendancePresenceEstimate([
      event("entered", base),
      event("seen_inside", base + 60),
      event("exit_unconfirmed", base + 2 * 60),
      event("seen_inside", base + 3 * 60),
      event("exited", base + 5 * 60),
    ], () => true);

    expect(estimate.minimumSeconds).toBe(3 * 60);
  });

  it("groups supporting attendance evidence into semantic timeline moments", () => {
    const base = new Date(2026, 7, 29, 10, 0, 0).getTime() / 1000;
    const events = [
      event("entered", base),
      event("seen_inside", base + 60),
      event("exit_unconfirmed", base + 65),
      event("seen_inside", base + 5 * 60),
      event("seen_inside", base + 20 * 60),
      event("exited", base + 21 * 60),
      event("seen_outside", base + 22 * 60),
    ];

    const moments = attendanceTimelineMoments(events);
    expect(moments.map((moment) => moment.title)).toEqual([
      "Exited room",
      "Seen inside",
      "Entered room",
    ]);
    const entered = moments.find((moment) => moment.title === "Entered room");
    expect(entered?.events.map((item) => item.kind)).toEqual([
      "entered",
      "seen_inside",
      "exit_unconfirmed",
      "seen_inside",
    ]);
    const exited = moments.find((moment) => moment.title === "Exited room");
    expect(exited?.events.map((item) => item.kind)).toEqual(["exited", "seen_outside"]);
  });
});
