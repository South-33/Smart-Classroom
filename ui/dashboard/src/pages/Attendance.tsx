import { useEffect, useMemo, useState } from "react";
import { apiGet } from "../api";
import { MonthNavigator, formatDayValue, monthValue } from "../components/MonthNavigator";
import {
  type AttendanceSubject,
  attendanceDayState,
  attendanceTimelineChildTitle,
  attendanceTimelineMoments,
  deriveAttendanceSubjects,
  eventsForDay,
  localDayKey,
  mergeAttendanceEvents,
} from "../lib/attendance";
import { clock, number, record } from "../lib/data";
import type { IdentityRole } from "../lib/identityRoles";
import { useRemoteQuery } from "../lib/useRemoteQuery";
import type {
  AttendanceEvent,
  AttendanceDayPayload,
  AttendancePayload,
  AttendanceCalendarPayload,
  SmartCampusStatus,
} from "../types";

interface AttendanceRosterRow {
  subject: AttendanceSubject;
  events: AttendanceEvent[];
  seen: boolean;
  review: boolean;
  insideNow: boolean;
  firstSeenAt: number;
  lastSeenAt: number;
  entries: number;
  exits: number;
  status: "inside" | "seen" | "not-seen" | "review" | "unavailable";
  statusLabel: string;
}

interface RecordingLink {
  sessionId: string;
  atSeconds: number;
}

function recordingLink(event: AttendanceEvent): RecordingLink | null {
  const sessionId = String(event.recording_session_id ?? "").trim();
  const atSeconds = Number(event.recording_at_seconds);
  if (!sessionId || !Number.isFinite(atSeconds) || atSeconds < 0) return null;
  return { sessionId, atSeconds };
}

function monthCells(month: string): Array<{ day: string | null; date: number | null }> {
  const [year, monthNumber] = month.split("-").map(Number);
  if (!year || !monthNumber) return [];
  const count = new Date(year, monthNumber, 0).getDate();
  const mondayOffset = (new Date(year, monthNumber - 1, 1).getDay() + 6) % 7;
  const cells: Array<{ day: string | null; date: number | null }> = Array.from(
    { length: mondayOffset },
    () => ({ day: null, date: null }),
  );
  for (let index = 0; index < count; index += 1) {
    cells.push({
      day: `${month}-${String(index + 1).padStart(2, "0")}`,
      date: index + 1,
    });
  }
  while (cells.length % 7) cells.push({ day: null, date: null });
  return cells;
}

function studentLabelsFrom(status: SmartCampusStatus | null): Set<string> {
  const enrollment = record(status?.enrollment);
  const states = Array.isArray(enrollment.identity_states) ? enrollment.identity_states : [];
  const students = new Set<string>();
  for (const rawState of states) {
    const state = record(rawState);
    if (state.enabled === false) continue;
    const label = String(state.label ?? "").trim();
    if (!label) continue;
    const rawRoles = Array.isArray(state.roles) ? state.roles : state.role ? [state.role] : [];
    const roles = rawRoles.map((role) => String(role).trim().toLowerCase() as IdentityRole);
    if (roles.includes("student")) students.add(label);
  }
  return students;
}

function studentRosterAvailable(status: SmartCampusStatus | null): boolean {
  return Array.isArray(record(status?.enrollment).identity_states);
}

function sameLabels(left: Set<string>, right: Set<string>): boolean {
  if (left.size !== right.size) return false;
  for (const label of left) if (!right.has(label)) return false;
  return true;
}

function savedEvidence(payload: AttendancePayload): AttendanceEvent[] {
  return [
    ...(Array.isArray(payload.events) ? payload.events : []),
    ...(Array.isArray(payload.presence_events) ? payload.presence_events : []),
  ].sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
}

function attendanceError(error: unknown): { hidden: boolean; message: string } {
  const raw = error instanceof Error ? error.message : String(error);
  const lower = raw.toLowerCase();
  if (lower.includes("api route unavailable") || lower.includes("404") || lower === "not found") {
    return { hidden: true, message: "" };
  }
  if (lower.includes("401") || lower.includes("unauthorized") || lower.includes("forbidden")) {
    return { hidden: false, message: "Attendance history is blocked by the Jetson connection. Check the access token." };
  }
  if (lower.includes("timed out") || lower.includes("connection") || lower.includes("request")) {
    return { hidden: false, message: "Attendance history is temporarily unavailable." };
  }
  return { hidden: false, message: `Attendance history could not be loaded: ${raw}` };
}

async function fetchDay(path: string): Promise<AttendanceDayPayload> {
  try {
    const payload = await apiGet<AttendanceDayPayload>(path);
    if (payload.available === false) throw new Error(payload.error || "Attendance data is unavailable");
    return payload;
  } catch (error) {
    const state = attendanceError(error);
    if (state.hidden) {
      return {
        available: false,
        date: "",
        journal: { available: false, events: [] },
        recording: { available: false, events: [], presence_events: [] },
      };
    }
    throw new Error(state.message);
  }
}

async function fetchCalendar(path: string): Promise<AttendanceCalendarPayload> {
  const payload = await apiGet<AttendanceCalendarPayload>(path);
  if (payload.available === false) throw new Error(payload.error || "Calendar is unavailable");
  return payload;
}

export function AttendancePage({
  status,
  active = true,
  onOpenRecording,
}: {
  status: SmartCampusStatus | null;
  active?: boolean;
  onOpenRecording?: (
    person: string,
    occurredAt: number,
    recording?: { sessionId?: string | null; atSeconds?: number | null },
  ) => void;
}) {
  const initialMonth = monthValue(localDayKey(Date.now() / 1000));
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedDay, setSelectedDay] = useState(() => localDayKey(Date.now() / 1000));
  const [selectedMonth, setSelectedMonth] = useState(initialMonth);
  const [expandedTimelineMoment, setExpandedTimelineMoment] = useState<string | null>(null);
  const day = useRemoteQuery(
    `/api/v1/attendance?date=${encodeURIComponent(selectedDay)}`, fetchDay,
    { active, intervalMs: selectedDay === localDayKey(Date.now() / 1000) ? 5000 : 30000, cacheSize: 6 },
  );
  const calendar = useRemoteQuery(
    `/api/v1/attendance/calendar?month=${selectedMonth}`, fetchCalendar,
    { active, intervalMs: 30000, cacheSize: 6 },
  );
  const journal = day.data?.journal;
  const recording = day.data?.recording;
  const journalEvents = useMemo(() => journal?.events ?? [], [journal]);
  const recordingEvidence = useMemo(() => recording ? savedEvidence(recording) : [], [recording]);
  const historySupported = journal ? journal.available !== false && journal.complete !== false : day.error ? false : null;
  const recordingEvidenceAvailable = recording ? recording.available !== false : day.error ? false : null;
  const overviewDays = useMemo(() => (calendar.data?.days ?? []).filter((day) => day.date.startsWith(selectedMonth)), [calendar.data, selectedMonth]);

  const events = useMemo(
    () => mergeAttendanceEvents(journalEvents, recordingEvidence),
    [journalEvents, recordingEvidence],
  );
  const liveStudentLabels = useMemo(() => studentLabelsFrom(status), [status]);
  const [studentLabels, setStudentLabels] = useState<Set<string>>(() => new Set());

  useEffect(() => {
    if (!studentRosterAvailable(status)) return;
    setStudentLabels((current) => sameLabels(current, liveStudentLabels) ? current : liveStudentLabels);
  }, [liveStudentLabels, status]);

  const subjects = useMemo(
    () => deriveAttendanceSubjects(events, status, studentLabels).filter((subject) => studentLabels.has(subject.label)),
    [events, status, studentLabels],
  );

  useEffect(() => {
    if (!selectedId || subjects.some((subject) => subject.id === selectedId)) return;
    setSelectedId(null);
  }, [selectedId, subjects]);

  useEffect(() => {
    setExpandedTimelineMoment(null);
  }, [selectedDay, selectedId]);

  const today = localDayKey(Date.now() / 1000);
  const dayLoading = day.loading;
  const calendarLoading = calendar.loading;
  const dayEvidenceAvailable = !(historySupported === false && recordingEvidenceAvailable === false);
  const rosterRows = useMemo<AttendanceRosterRow[]>(() => subjects.map((subject) => {
    const dayEvents = eventsForDay(subject.events, selectedDay);
    const insideEvents = dayEvents.filter((event) => event.kind === "entered" || event.kind === "seen_inside");
    const dayState = attendanceDayState(subject, dayEvents, selectedDay === today, dayEvidenceAvailable);
    const firstSeenAt = insideEvents.length ? number(insideEvents[0].occurred_at) : 0;
    const lastSeenAt = insideEvents.length ? number(insideEvents[insideEvents.length - 1].occurred_at) : 0;
    const entries = dayEvents.filter((event) => event.kind === "entered").length;
    const exits = dayEvents.filter((event) => event.kind === "exited").length;
    return {
      subject,
      events: dayEvents,
      seen: dayState.seen,
      review: dayState.review,
      insideNow: dayState.insideNow,
      firstSeenAt,
      lastSeenAt,
      entries,
      exits,
      status: dayState.status,
      statusLabel: dayState.statusLabel,
    };
  }), [dayEvidenceAvailable, selectedDay, subjects, today]);

  const visibleRows = rosterRows;

  const selected = subjects.find((subject) => subject.id === selectedId) ?? null;
  const selectedRow = rosterRows.find((row) => row.subject.id === selectedId) ?? null;
  const selectedTimeline = useMemo(
    () => attendanceTimelineMoments(selectedRow?.events ?? []),
    [selectedRow?.events],
  );
  const presentCount = rosterRows.filter((row) => row.seen).length;
  const movement = recording?.movement_summary;
  const entries = movement ? number(movement.entries) : rosterRows.reduce((sum, row) => sum + row.entries, 0);
  const exits = movement ? number(movement.exits) : rosterRows.reduce((sum, row) => sum + row.exits, 0);
  const reviewEvents = recording?.review_events ?? [];
  const reviewCount = movement ? number(movement.needs_review) : reviewEvents.length;
  const monthStudentCounts = useMemo(() => {
    const labelsByDay = new Map<string, Set<string>>();
    const add = (day: string, label: string) => {
      if (!day.startsWith(selectedMonth) || !studentLabels.has(label)) return;
      const labels = labelsByDay.get(day) ?? new Set<string>();
      labels.add(label);
      labelsByDay.set(day, labels);
    };
    for (const day of overviewDays) {
      for (const label of day.labels) add(day.date, label);
    }
    for (const event of journalEvents) {
      if (event.kind !== "entered" && event.kind !== "seen_inside") continue;
      const label = String(event.identity_label ?? "").trim();
      if (!label) continue;
      add(localDayKey(number(event.occurred_at)), label);
    }
    return new Map([...labelsByDay].map(([day, labels]) => [day, labels.size]));
  }, [journalEvents, overviewDays, selectedMonth, studentLabels]);

  const changeSelectedDay = (nextDay: string) => {
    if (!nextDay || nextDay > today) return;
    setSelectedDay(nextDay);
    const nextMonth = monthValue(nextDay);
    if (nextMonth !== selectedMonth) setSelectedMonth(nextMonth);
  };

  const changeMonth = (nextMonth: string) => {
    setSelectedMonth(nextMonth);
    if (selectedDay.startsWith(nextMonth)) return;
    const candidates = overviewDays
      .filter((day) => day.date.startsWith(nextMonth) && day.date <= today)
      .sort((a, b) => b.date.localeCompare(a.date));
    const target = nextMonth === monthValue(today)
      ? today
      : candidates[0]?.date ?? `${nextMonth}-01`;
    changeSelectedDay(target);
  };

  const dataError = day.error || calendar.error;

  return (
    <div className="page attendance-page attendance-dashboard">
      <section className="attendance-calendar-card" aria-label="Student attendance calendar">
        <div className="attendance-calendar-head">
          <MonthNavigator value={selectedMonth} onChange={changeMonth} ariaLabel="Attendance month" />
          <span className="attendance-calendar-meta" title={dataError ?? undefined}>{subjects.length ? `${subjects.length} students` : "No students assigned"}</span>
        </div>
        <div className="attendance-calendar-weekdays" aria-hidden="true">
          {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'].map((day) => <span key={day}>{day}</span>)}
        </div>
        <div className="attendance-calendar-grid">
          {monthCells(selectedMonth).map((cell, index) => {
            if (!cell.day || cell.date === null) return <span className="attendance-calendar-blank" key={`blank-${index}`} />;
            const count = cell.day === selectedDay && !dayLoading
              ? presentCount
              : monthStudentCounts.get(cell.day) ?? 0;
            const ratio = subjects.length ? count / subjects.length : 0;
            const level = count > 0 ? Math.max(1, Math.min(4, Math.ceil(ratio * 4))) : 0;
            const future = cell.day > today;
            return (
              <button
                key={cell.day}
                type="button"
                disabled={future}
                className={`attendance-calendar-day level-${level} ${selectedDay === cell.day ? "selected" : ""} ${cell.day === today ? "today" : ""}`}
                onClick={() => changeSelectedDay(cell.day as string)}
                title={calendarLoading ? `${formatDayValue(cell.day)} · Loading attendance` : `${formatDayValue(cell.day)} · ${count} of ${subjects.length} students seen`}
              >
                <span>{cell.date}</span>
                {!future && subjects.length ? <strong>{calendarLoading ? "…" : calendar.error && !calendar.data ? "?" : count}<small>/{subjects.length}</small></strong> : null}
              </button>
            );
          })}
        </div>
        <div className="attendance-calendar-legend" aria-hidden="true">
          <span>Attendance</span><i className="level-0" /><i className="level-1" /><i className="level-2" /><i className="level-3" /><i className="level-4" /><span>Higher</span>
        </div>
      </section>

      <section className="attendance-summary-strip" aria-label="Student attendance summary">
        <div><span>Students seen</span><strong>{dayLoading ? "?" : dayEvidenceAvailable ? presentCount : "-"}<em> / {subjects.length}</em></strong><small>{formatDayValue(selectedDay)}</small></div>
        <div><span>Entries / exits</span><strong>{dayLoading ? "?" : dayEvidenceAvailable ? entries : "-"}<em> / </em>{dayLoading ? "?" : dayEvidenceAvailable ? exits : "-"}</strong><small>Confirmed crossings</small></div>
        <div className={reviewCount ? "needs-review" : ""}><span>Needs review</span><strong>{dayLoading ? "?" : dayEvidenceAvailable ? reviewCount : "-"}</strong><small>{reviewCount ? "Crossings to check" : "No crossing review"}</small></div>
      </section>

      {reviewEvents.length ? (
        <section className="attendance-review-queue" aria-label="Crossings needing review">
          <strong>Review</strong>
          <div>
            {reviewEvents.map((event) => {
              const occurredAt = number(event.occurred_at);
              const direction = String(event.direction || "crossing");
              const sessionId = String(event.session_id || "").trim();
              const atSeconds = Number(event.at_seconds);
              const link = sessionId && Number.isFinite(atSeconds) && atSeconds >= 0
                ? { sessionId, atSeconds }
                : null;
              return (
                <button
                  type="button"
                  key={event.event_id || occurredAt}
                  disabled={!link || occurredAt <= 0}
                  title={link ? "Open exact recording" : "Footage for this event is no longer retained"}
                  onClick={() => link && occurredAt > 0 && onOpenRecording?.("", occurredAt, link)}
                >
                  <span>{direction === "entry" ? "Entry" : direction === "exit" ? "Exit" : "Crossing"}</span>
                  <time>{occurredAt > 0 ? clock(occurredAt) : "--"}</time>
                </button>
              );
            })}
          </div>
        </section>
      ) : null}

      <div className="attendance-dashboard-grid">
        <main className="attendance-roster-panel">
          <div className="attendance-roster-toolbar">
            <strong>Students</strong>
            <span>{presentCount} seen ? {subjects.length} enrolled</span>
          </div><div className={`attendance-roster-table ${dayLoading ? "loading" : ""}`} aria-busy={dayLoading}>
            <div className="attendance-roster-table-head">
              <span>Person</span><span>Status</span><span>First</span><span>Last</span><span>In / out</span>
            </div>
            <div className="attendance-roster-rows">
              {visibleRows.map((row) => (
                <button
                  type="button"
                  key={row.subject.id}
                  className={`attendance-roster-row ${row.subject.id === selectedId ? "selected" : ""}`}
                  onClick={() => setSelectedId((current) => current === row.subject.id ? null : row.subject.id)}
                >
                  <span className="attendance-roster-name"><strong>{row.subject.label}</strong></span>
                  <span><em className={`attendance-status status-${row.status}`}>{dayLoading ? "Checking…" : row.statusLabel}</em></span>
                  <span>{row.firstSeenAt ? clock(row.firstSeenAt) : "—"}</span>
                  <span>{row.lastSeenAt ? clock(row.lastSeenAt) : "—"}</span>
                  <span>{dayLoading ? "…" : dayEvidenceAvailable ? `${row.entries} / ${row.exits}` : "-"}</span>
                </button>
              ))}
              {!subjects.length ? <div className="attendance-roster-empty"><strong>No students assigned</strong><span>Mark enrolled people as Student in Enrollment. A person can also keep Admin or another role.</span></div> : null}
              {subjects.length && !visibleRows.length ? <div className="attendance-roster-empty">No students match this view.</div> : null}
            </div>
            {dayLoading ? <div className="attendance-roster-loading">Checking saved evidence…</div> : null}
          </div>
        </main>

        {selected && selectedRow ? (
          <aside className="attendance-person-panel">
            <>
              <div className="attendance-person-head">
                <div className="attendance-person-identity"><div><strong>{selected.label}</strong><span>{selectedRow.statusLabel}</span></div></div>
              </div>
<section className="attendance-person-timeline" aria-label={`Timeline for ${selected.label}`}>
                <div className="attendance-card-head">
                  <h3>Timeline</h3>
                  <span>{dayLoading ? "…" : `${selectedTimeline.length} moments`}</span>
                </div>
                <div className="attendance-detail-body">
                  {dayLoading ? (
                    <div className="attendance-day-loading" role="status"><i /><strong>Loading {formatDayValue(selectedDay)}</strong><span>Checking attendance and recording evidence.</span></div>
                  ) : (
                    <div className="timeline">
                      {selectedTimeline.map((moment, index) => {
                        const { event, title } = moment;
                        const isEntry = moment.side === "inside";
                        const link = recordingLink(event);
                        const children = moment.events.slice(1);
                        const expanded = expandedTimelineMoment === moment.id;
                        return (
                          <div className={`timeline-moment ${expanded ? "expanded" : ""}`} key={moment.id || `${event.kind}-${event.occurred_at}-${index}`}>
                            <div className="timeline-row">
                              <time>{clock(moment.startAt)}</time>
                              <div className={`timeline-marker ${isEntry ? "is-entry" : "is-exit"}`} />
                              <div className="timeline-copy">
                                {number(event.occurred_at) > 0 && link ? (
                                  <button type="button" className="timeline-title-link" onClick={() => onOpenRecording?.(selected.label, number(event.occurred_at), link)} title="Open exact recording">
                                    <strong className={isEntry ? "entry-text" : "exit-text"}>{title}</strong>
                                  </button>
                                ) : <strong className={isEntry ? "entry-text" : "exit-text"} title={number(event.occurred_at) > 0 ? "Footage for this moment is no longer retained" : undefined}>{title}</strong>}
                                {children.length ? (
                                  <button type="button" className={`timeline-branch-toggle ${expanded ? "active" : ""}`} aria-expanded={expanded} onClick={() => setExpandedTimelineMoment(expanded ? null : moment.id)}>
                                    <span>+{children.length}</span>
                                    <svg viewBox="0 0 10 6" width="8" height="5" aria-hidden="true" className="toggle-chevron"><path d="M1 1L5 5L9 1" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" /></svg>
                                  </button>
                                ) : null}
                              </div>
                            </div>
                            {expanded ? (
                              <div className="timeline-sub-list">
                                {children.map((child, childIndex) => {
                                  const childIsEntry = child.kind === "seen_inside" || child.kind === "entered";
                                  const childLink = recordingLink(child);
                                  const childTitle = attendanceTimelineChildTitle(child, moment.events[childIndex]);
                                  return (
                                    <div className="timeline-sub-row" key={child.event_id ?? `${child.kind}-${child.occurred_at}-${childIndex}`}>
                                      <time>{clock(child.occurred_at)}</time><div className="timeline-sub-marker"><span className="timeline-sub-dot" /></div>
                                      <div className="timeline-sub-copy">
                                        {childLink ? (
                                          <button type="button" className="timeline-sub-link" onClick={() => onOpenRecording?.(selected.label, number(child.occurred_at), childLink)} title="Open exact recording"><strong className={childIsEntry ? "entry-text" : "exit-text"}>{childTitle}</strong></button>
                                        ) : (
                                          <strong className={childIsEntry ? "entry-text" : "exit-text"} title="Footage for this moment is no longer retained">{childTitle}</strong>
                                        )}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            ) : null}
                          </div>
                        );
                      })}
                      {!selectedTimeline.length ? <div className="empty-state attendance-detail-empty-state">{dayEvidenceAvailable ? "No accepted room evidence on this day." : "Saved evidence is unavailable for this day."}</div> : null}
                    </div>
                  )}
                </div>
              </section>
            </>
          </aside>
        ) : null}
      </div>
    </div>
  );
}
