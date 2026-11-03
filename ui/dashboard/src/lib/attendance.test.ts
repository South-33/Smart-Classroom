import { describe, expect, it } from "vitest";
import {
  type AttendanceSubject,
  attendanceEvidenceNotice,
  attendanceDayState,
  attendanceRecordOpen,
  attendanceTimelineMoments,
  deriveAttendanceSubjects,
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
    const subjects = deriveAttendanceSubjects(events, { enrollment: { identities: ["Alice"] } } as SmartCampusStatus);
    expect(subjects[0].state).toBe("stale-open");
    expect(subjectStatus(subjects[0]).detail).toContain("no checkout time is invented");
  });

  it("does not use a manual historical recording label as live occupancy", () => {
    const manuallyRecovered = {
      ...event("entered", 100),
      historical_source: "recording_manual",
      certainty: "manual",
    };
    expect(attendanceRecordOpen([manuallyRecovered])).toBe(false);
  });

  it("uses an accepted live inside identity as current presence", () => {
    const status = {
      enrollment: { identities: ["Alice"] },
      presence: { available: true, total: 1, named: ["Alice"], anonymous: 0 },
    } as SmartCampusStatus;

    const subject = deriveAttendanceSubjects([], status)[0];
    expect(subject.state).toBe("inside");
    expect(subject.stateLabel).toBe("Currently seen inside");
    expect(subject.active).toBe(true);
    expect(subject.review).toBe(false);
  });

  it("keeps sightings visible without counting them as attendance", () => {
    const [subject] = deriveAttendanceSubjects(
      [],
      { enrollment: { identities: ["Alice"] } } as SmartCampusStatus,
    );
    expect(attendanceDayState(subject, [], false)).toMatchObject({
      seen: false,
      status: "not-seen",
      statusLabel: "No observation",
    });
    expect(attendanceDayState(subject, [event("seen_inside", 100)], false)).toMatchObject({
      seen: false,
      status: "sighting",
      statusLabel: "Sighting only",
    });
    expect(attendanceDayState(subject, [event("entered", 100)], false)).toMatchObject({
      seen: true,
      status: "seen",
      statusLabel: "Passage recorded",
    });
  });

  it("uses an accepted live outside identity as current outside state", () => {
    const status = {
      enrollment: { identities: ["Alice"] },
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

  it("shows a saved outside sighting without counting classroom attendance", () => {
    const events = [event("seen_outside", 100)];
    const [subject] = deriveAttendanceSubjects(events, null, ["Alice"]);
    expect(attendanceDayState(subject, events, false)).toMatchObject({
      seen: false,
      insideNow: false,
      status: "sighting",
      statusLabel: "Sighting only",
    });
    expect(attendanceDayState(subject, events, false, false).status).toBe("sighting");
    expect(attendanceTimelineMoments(events)).toHaveLength(1);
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



  it("uses confirmed recording passages as history without making them current presence", () => {
    const base = new Date(2026, 7, 24, 9, 0, 0).getTime() / 1000;
    const historical: AttendanceEvent[] = [
      { ...event("entered", base), identity_label: "Alice", passage_event_id: "p1", historical_source: "recording" },
      { ...event("exited", base + 600), identity_label: "Alice", passage_event_id: "p2", historical_source: "recording" },
    ];
    const [subject] = deriveAttendanceSubjects(
      historical,
      { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: [] } } } as SmartCampusStatus,
    );

    expect(subject.state).toBe("outside");
    expect(subject.review).toBe(false);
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
