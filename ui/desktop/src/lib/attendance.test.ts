import { describe, expect, it } from "vitest";
import { attendanceRecordOpen, currentVisit, deriveAttendanceSubjects, subjectStatus } from "./attendance";
import type { AttendanceEvent, SmartCampusStatus } from "../types";

const event = (kind: string, at: number, subject = "known:Alice"): AttendanceEvent => ({
  event_id: `${kind}-${at}`,
  subject_id: subject,
  kind,
  occurred_at: at,
});

describe("attendance state", () => {
  it("keeps a saved inside record open when the runtime has no exit", () => {
    const events = [event("entered", 100), event("seen_inside", 120)];
    expect(attendanceRecordOpen(events)).toBe(true);
    const subjects = deriveAttendanceSubjects(events, { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: [] } } } as SmartCampusStatus);
    expect(subjects[0].state).toBe("stale-open");
    expect(subjectStatus(subjects[0]).detail).toContain("no checkout time is invented");
    expect(currentVisit(subjects[0]).value).toBe("Open record");
  });

  it("marks ambiguous named occupancy for review instead of choosing who left", () => {
    const status = { enrollment: { identities: ["Alice"] }, passage: { occupancy: { named: [], uncertain: ["Alice"] } } } as SmartCampusStatus;
    const subject = deriveAttendanceSubjects([], status)[0];
    expect(subject.state).toBe("review");
    expect(subject.active).toBe(true);
  });

  it("does not call an exit-only anonymous signal a completed visit", () => {
    const subject = deriveAttendanceSubjects([event("exited", 100, "unknown:1")], null)[0];
    expect(subject.state).toBe("unmatched-exit");
  });
});
