import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet } from "../api";
import { MonthNavigator, formatDayValue, monthValue } from "../components/MonthNavigator";
import {
  type AttendanceSubject,
  attendanceDayState,
  attendanceEvidenceNotice,
  attendancePeriodSummary,
  attendancePresenceEstimate,
  attendanceTimelineChildTitle,
  attendanceTimelineMoments,
  deriveAttendanceSubjects,
  eventsForDay,
  localDayKey,
  mergeAttendanceEvents,
} from "../lib/attendance";
import { clock, number, record } from "../lib/data";
import { startSerialPoll } from "../lib/serialPoll";
import type {
  AttendanceEvent,
  AttendancePayload,
  RecordingOverviewDay,
  RecordingOverviewPayload,
  SmartCampusStatus,
} from "../types";

type AttendanceFilter = "all" | "present" | "absent" | "review";
type IdentityRole = "student" | "teacher" | "admin" | "cleaner";

interface AttendanceRosterRow {
  subject: AttendanceSubject;
  events: AttendanceEvent[];
  seen: boolean;
  review: boolean;
  insideNow: boolean;
  firstSeenAt: number;
  lastSeenAt: number;
  likelySeconds: number;
  entries: number;
  exits: number;
  status: "inside" | "last-known" | "seen" | "not-seen" | "review" | "unavailable";
  statusLabel: string;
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

function overviewPerson(day: RecordingOverviewDay | undefined, label: string) {
  return (day?.people ?? []).find((person) => person.identity_label === label) ?? null;
}

function savedEvidence(payload: AttendancePayload): AttendanceEvent[] {
  return [
    ...(Array.isArray(payload.events) ? payload.events : []),
    ...(Array.isArray(payload.presence_events) ? payload.presence_events : []),
  ].sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
}

function trackedTime(seconds: number): string {
  if (seconds <= 0) return "--";
  const totalMinutes = Math.floor(seconds / 60);
  if (totalMinutes <= 0) return "<1m";
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  return hours ? `${hours}h ${minutes}m` : `${minutes}m`;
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

const EVIDENCE_CACHE_SIZE = 14;

function localMonthBounds(monthValue: string): { start: number; end: number } | null {
  const [year, month] = monthValue.split("-").map(Number);
  if (!year || !month) return null;
  const start = new Date(year, month - 1, 1);
  const end = new Date(year, month, 1);
  const startMs = start.getTime();
  const endMs = end.getTime();
  if (!Number.isFinite(startMs) || !Number.isFinite(endMs) || endMs <= startMs) return null;
  return { start: startMs / 1000, end: endMs / 1000 };
}

export function AttendancePage({
  status,
  active = true,
  onOpenRecording,
}: {
  status: SmartCampusStatus | null;
  active?: boolean;
  onOpenRecording?: (person: string, occurredAt: number) => void;
}) {
  const [journalEvents, setJournalEvents] = useState<AttendanceEvent[]>([]);
  const [recordingEvidence, setRecordingEvidence] = useState<AttendanceEvent[]>([]);
  const initialMonth = monthValue(localDayKey(Date.now() / 1000));
  const [overview, setOverview] = useState<RecordingOverviewPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [historySupported, setHistorySupported] = useState<boolean | null>(null);
  const [recordingEvidenceAvailable, setRecordingEvidenceAvailable] = useState<boolean | null>(null);
  const [journalLoadedMonth, setJournalLoadedMonth] = useState("");
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidenceLoadedDay, setEvidenceLoadedDay] = useState("");
  const [overviewLoading, setOverviewLoading] = useState(false);
  const journalRequest = useRef(0);
  const evidenceRequest = useRef(0);
  const overviewRequest = useRef(0);
  const evidenceCache = useRef(new Map<string, AttendancePayload>());
  const overviewCache = useRef(new Map<string, RecordingOverviewPayload>());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<AttendanceFilter>("all");
  const [selectedDay, setSelectedDay] = useState(() => localDayKey(Date.now() / 1000));
  const [selectedMonth, setSelectedMonth] = useState(initialMonth);
  const [expandedTimelineMoment, setExpandedTimelineMoment] = useState<string | null>(null);
  const overviewYear = selectedMonth.slice(0, 4);
  const overviewMatchesMonth = overview?.month
    ? overview.month === selectedMonth
    : overview?.year === overviewYear;
  const overviewDays = useMemo(
    () => overviewMatchesMonth
      ? (overview?.days ?? []).filter((day) => day.date.startsWith(selectedMonth))
      : [],
    [overview?.days, overviewMatchesMonth, selectedMonth],
  );

  useEffect(() => {
    if (!active) return;
    const bounds = localMonthBounds(selectedMonth);
    if (!bounds) return;
    const currentMonth = monthValue(localDayKey(Date.now() / 1000));
    const cadence = historySupported === false || selectedMonth !== currentMonth ? 30000 : 5000;
    const stop = startSerialPoll(async (isCurrent) => {
      const requestId = ++journalRequest.current;
      try {
        const payload = await apiGet<AttendancePayload>(
          `/api/v1/attendance?start=${encodeURIComponent(String(bounds.start))}&end=${encodeURIComponent(String(bounds.end))}`,
        );
        if (!isCurrent() || journalRequest.current !== requestId) return;
        if (payload.available === false) throw new Error(payload.error || "Attendance history is unavailable");
        if (payload.complete === false) throw new Error("Attendance history returned an incomplete range snapshot");
        setJournalEvents(Array.isArray(payload.events) ? payload.events : []);
        setJournalLoadedMonth(selectedMonth);
        setHistorySupported(true);
        setError(null);
      } catch (reason) {
        if (!isCurrent() || journalRequest.current !== requestId) return;
        const state = attendanceError(reason);
        if (state.hidden) {
          setJournalEvents([]);
          setJournalLoadedMonth(selectedMonth);
          setHistorySupported(false);
          setError(null);
        } else {
          setError(state.message);
        }
      }
    }, cadence);
    return () => {
      stop();
      journalRequest.current += 1;
    };
  }, [active, historySupported, selectedMonth]);

  useEffect(() => {
    if (!active) return;
    const today = localDayKey(Date.now() / 1000);
    const cached = selectedDay !== today ? evidenceCache.current.get(selectedDay) : null;
    if (cached) {
      setRecordingEvidence(savedEvidence(cached));
      setRecordingEvidenceAvailable(cached.available !== false);
      setEvidenceLoadedDay(selectedDay);
      setEvidenceLoading(false);
      return;
    }
    const load = async (silent = false) => {
      const requestId = ++evidenceRequest.current;
      if (!silent) setEvidenceLoading(true);
      try {
        const payload = await apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(selectedDay)}`);
        if (evidenceRequest.current !== requestId) return;
        if (payload.available !== false) {
          evidenceCache.current.set(selectedDay, payload);
          while (evidenceCache.current.size > EVIDENCE_CACHE_SIZE) {
            const oldest = evidenceCache.current.keys().next().value as string | undefined;
            if (!oldest) break;
            evidenceCache.current.delete(oldest);
          }
        }
        setRecordingEvidence(payload.available === false ? [] : savedEvidence(payload));
        setRecordingEvidenceAvailable(payload.available !== false);
        setEvidenceLoadedDay(selectedDay);
        setEvidenceLoading(false);
      } catch {
        if (evidenceRequest.current === requestId) {
          setRecordingEvidence([]);
          setRecordingEvidenceAvailable(false);
          setEvidenceLoadedDay(selectedDay);
          setEvidenceLoading(false);
        }
      }
    };
    if (selectedDay !== today) {
      void load();
      return () => { evidenceRequest.current += 1; };
    }
    const stop = startSerialPoll(async () => { await load(true); }, 5000);
    return () => {
      stop();
      evidenceRequest.current += 1;
    };
  }, [active, selectedDay]);

  useEffect(() => {
    if (!active) return;
    const cached = overviewCache.current.get(selectedMonth);
    if (cached) {
      setOverview(cached);
      setOverviewLoading(false);
    }
    const requestId = ++overviewRequest.current;
    if (!cached) setOverviewLoading(true);
    void apiGet<RecordingOverviewPayload>(
      `/api/v1/recordings/overview?year=${encodeURIComponent(overviewYear)}&month=${encodeURIComponent(selectedMonth)}`,
    )
      .then((payload) => {
        if (overviewRequest.current !== requestId) return;
        overviewCache.current.set(selectedMonth, payload);
        setOverview(payload);
        setOverviewLoading(false);
      })
      .catch(() => {
        if (overviewRequest.current === requestId) {
          if (!cached) setOverview(null);
          setOverviewLoading(false);
        }
      });
    return () => {
      if (overviewRequest.current === requestId) overviewRequest.current += 1;
    };
  }, [active, overviewYear, selectedMonth]);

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

  const passage = record(status?.passage);
  const today = localDayKey(Date.now() / 1000);
  const livePresenceAvailable = String(status?.state ?? "").toLowerCase() === "running";
  const journalLoading = historySupported !== false && journalLoadedMonth !== selectedMonth;
  const dayLoading = evidenceLoading || evidenceLoadedDay !== selectedDay || journalLoading;
  const calendarLoading = overviewLoading || !overviewMatchesMonth || journalLoading;
  const dayEvidenceAvailable = !(historySupported === false && recordingEvidenceAvailable === false);
  const rosterRows = useMemo<AttendanceRosterRow[]>(() => subjects.map((subject) => {
    const dayEvents = eventsForDay(subject.events, selectedDay);
    const estimate = attendancePresenceEstimate(dayEvents, () => true);
    const summary = attendancePeriodSummary(dayEvents, () => true);
    const insideEvents = dayEvents.filter((event) => event.kind === "entered" || event.kind === "seen_inside");
    const dayState = attendanceDayState(subject, dayEvents, selectedDay === today, dayEvidenceAvailable);
    const firstSeenAt = insideEvents.length ? number(insideEvents[0].occurred_at) : 0;
    const lastSeenAt = insideEvents.length ? number(insideEvents[insideEvents.length - 1].occurred_at) : 0;
    const likelySeconds = Math.max(summary.trackedSeconds, estimate.likelySeconds);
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
      likelySeconds,
      entries,
      exits,
      status: dayState.status,
      statusLabel: dayState.statusLabel,
    };
  }), [dayEvidenceAvailable, selectedDay, subjects, today]);

  const visibleRows = rosterRows.filter((row) => {
    if (search && !row.subject.label.toLowerCase().includes(search.toLowerCase())) return false;
    if (filter === "present") return row.seen;
    if (filter === "absent") return row.status === "not-seen";
    if (filter === "review") return row.review;
    return true;
  });

  const selected = subjects.find((subject) => subject.id === selectedId) ?? null;
  const selectedRow = rosterRows.find((row) => row.subject.id === selectedId) ?? null;
  const selectedTimeline = useMemo(
    () => attendanceTimelineMoments(selectedRow?.events ?? []),
    [selectedRow?.events],
  );
  const journalDays = selected
    ? new Set(selected.events
        .filter((event) => event.kind === "entered" || event.kind === "seen_inside")
        .map((event) => localDayKey(number(event.occurred_at)))
        .filter((day) => Boolean(day) && day.startsWith(selectedMonth)))
    : new Set<string>();
  const monthDays = new Set(
    (selected
      ? overviewDays.filter((day) => overviewPerson(day, selected.label))
      : [])
      .filter((day) => Boolean(selected && overviewPerson(day, selected.label)?.inside_evidence))
      .map((day) => day.date),
  );
  journalDays.forEach((day) => monthDays.add(day));

  const inRoomNow = subjects.filter((subject) => subject.state === "inside").length;
  const presentCount = rosterRows.filter((row) => row.seen).length;
  const absentCount = rosterRows.filter((row) => row.status === "not-seen").length;
  const reviewCount = rosterRows.filter((row) => row.review).length;
  const entries = rosterRows.reduce((sum, row) => sum + row.entries, 0);
  const exits = rosterRows.reduce((sum, row) => sum + row.exits, 0);
  const monthStudentCounts = useMemo(() => {
    const labelsByDay = new Map<string, Set<string>>();
    const add = (day: string, label: string) => {
      if (!day.startsWith(selectedMonth) || !studentLabels.has(label)) return;
      const labels = labelsByDay.get(day) ?? new Set<string>();
      labels.add(label);
      labelsByDay.set(day, labels);
    };
    for (const day of overviewDays) {
      for (const person of day.people ?? []) {
        if (person.inside_evidence) add(day.date, person.identity_label);
      }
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
    const cached = evidenceCache.current.get(nextDay);
    if (cached) {
      setRecordingEvidence(savedEvidence(cached));
      setRecordingEvidenceAvailable(cached.available !== false);
      setEvidenceLoadedDay(nextDay);
      setEvidenceLoading(false);
    } else {
      setRecordingEvidence([]);
      setRecordingEvidenceAvailable(null);
      setEvidenceLoadedDay("");
      setEvidenceLoading(true);
    }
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

  const quality = !status
    ? "Engine is offline. Saved attendance history is still available."
    : !passage.enabled
      ? "Passage tracking is disabled. Saved history remains available, but new visits are not being closed."
      : passage.shadow_only
        ? "Passage tracking is in shadow mode. Crossings are logged, but occupancy is not authoritative."
        : null;
  const historyNotice = attendanceEvidenceNotice(historySupported, recordingEvidenceAvailable);
  const noObservationAvailable = dayEvidenceAvailable;

  return (
    <div className="page attendance-page attendance-dashboard">
      {error && <div className="inline-error attendance-banner" role="alert">{error} Retrying automatically.</div>}
      {historyNotice && <div className="inline-warning attendance-banner">{historyNotice}</div>}
      {quality && <div className="inline-warning attendance-banner">{quality}</div>}

      <section className="attendance-calendar-card" aria-label="Student attendance calendar">
        <div className="attendance-calendar-head">
          <MonthNavigator value={selectedMonth} onChange={changeMonth} ariaLabel="Attendance month" />
          <span className="attendance-calendar-meta">{subjects.length ? `${subjects.length} students` : "No students assigned"}</span>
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
                title={`${formatDayValue(cell.day)} · ${count} of ${subjects.length} students seen`}
              >
                <span>{cell.date}</span>
                {!future && subjects.length ? <strong>{count}<small>/{subjects.length}</small></strong> : null}
              </button>
            );
          })}
          {calendarLoading ? <div className="attendance-calendar-loading">Loading month…</div> : null}
        </div>
        <div className="attendance-calendar-legend" aria-hidden="true">
          <span>Attendance</span><i className="level-0" /><i className="level-1" /><i className="level-2" /><i className="level-3" /><i className="level-4" /><span>Higher</span>
        </div>
      </section>

      <section className="attendance-summary-strip" aria-label="Student attendance summary">
        <div><span>Students seen</span><strong>{dayLoading ? "…" : presentCount}<em> / {subjects.length}</em></strong><small>{formatDayValue(selectedDay)}</small></div>
        <div><span>No observation</span><strong>{dayLoading ? "?" : noObservationAvailable ? absentCount : "-"}</strong><small>{noObservationAvailable ? "Students without accepted room evidence" : "Evidence unavailable for this day"}</small></div>
        <div><span>Entries / exits</span><strong>{dayLoading ? "…" : entries}<em> / </em>{dayLoading ? "…" : exits}</strong><small>Confirmed student crossings</small></div>
        <div className={reviewCount ? "needs-review" : ""}><span>Needs review</span><strong>{dayLoading ? "…" : reviewCount}</strong><small>{selectedDay === today ? (livePresenceAvailable ? `${inRoomNow} students currently seen inside` : "Current room presence unavailable") : "Uncertain student records"}</small></div>
      </section>

      <div className="attendance-dashboard-grid">
        <main className="attendance-roster-panel">
          <div className="attendance-roster-toolbar">
            <div>
              <strong>Students</strong>
              <span>{visibleRows.length === subjects.length ? `${subjects.length} active` : `${visibleRows.length} of ${subjects.length}`}</span>
            </div>
            <div className="attendance-roster-actions">
              <input type="search" placeholder="Search students" value={search} onChange={(event) => setSearch(event.target.value)} />
              <select value={filter} onChange={(event) => setFilter(event.target.value as AttendanceFilter)} aria-label="Attendance filter">
                <option value="all">All students</option>
                <option value="present">Seen today</option>
                <option value="absent">No observation</option>
                <option value="review">Needs review</option>
              </select>
            </div>
          </div>

          <div className={`attendance-roster-table ${dayLoading ? "loading" : ""}`}>
            <div className="attendance-roster-table-head">
              <span>Person</span><span>Status</span><span>First</span><span>Last</span><span>Time</span><span>In / out</span>
            </div>
            <div className="attendance-roster-rows">
              {visibleRows.map((row) => (
                <button
                  type="button"
                  key={row.subject.id}
                  className={`attendance-roster-row ${row.subject.id === selectedId ? "selected" : ""}`}
                  onClick={() => setSelectedId((current) => current === row.subject.id ? null : row.subject.id)}
                >
                  <span className="attendance-roster-name"><i>{row.subject.label.slice(0, 1).toUpperCase()}</i><strong>{row.subject.label}</strong></span>
                  <span><em className={`attendance-status status-${row.status}`}>{row.statusLabel}</em></span>
                  <span>{row.firstSeenAt ? clock(row.firstSeenAt) : "—"}</span>
                  <span>{row.lastSeenAt ? clock(row.lastSeenAt) : "—"}</span>
                  <span>{trackedTime(row.likelySeconds)}</span>
                  <span>{row.entries} / {row.exits}</span>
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
                <div className="attendance-person-identity">
                  <span className="attendance-person-avatar">{selected.label.slice(0, 1).toUpperCase()}</span>
                  <div><strong>{selected.label}</strong><span>{selectedRow.statusLabel}</span></div>
                </div>
                <div className="attendance-person-history"><span><strong>{monthDays.size}</strong> days seen this month</span></div>
              </div>

              <div className="attendance-person-metrics">
                <div><span>First seen</span><strong>{selectedRow.firstSeenAt ? clock(selectedRow.firstSeenAt) : "—"}</strong></div>
                <div><span>Last seen</span><strong>{selectedRow.lastSeenAt ? clock(selectedRow.lastSeenAt) : "—"}</strong></div>
                <div><span>Likely in room</span><strong>{trackedTime(selectedRow.likelySeconds)}</strong></div>
                <div><span>Crossings</span><strong>{selectedRow.entries} in · {selectedRow.exits} out</strong></div>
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
                        const children = moment.events.slice(1);
                        const expanded = expandedTimelineMoment === moment.id;
                        return (
                          <div className={`timeline-moment ${expanded ? "expanded" : ""}`} key={moment.id || `${event.kind}-${event.occurred_at}-${index}`}>
                            <div className="timeline-row">
                              <time>{clock(moment.startAt)}</time>
                              <div className={`timeline-marker ${isEntry ? "is-entry" : "is-exit"}`} />
                              <div className="timeline-copy">
                                {number(event.occurred_at) > 0 ? (
                                  <button type="button" className="timeline-title-link" onClick={() => onOpenRecording?.(selected.label, number(event.occurred_at))} title="Open recording">
                                    <strong className={isEntry ? "entry-text" : "exit-text"}>{title}</strong>
                                  </button>
                                ) : <strong className={isEntry ? "entry-text" : "exit-text"}>{title}</strong>}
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
                                  return (
                                    <div className="timeline-sub-row" key={child.event_id ?? `${child.kind}-${child.occurred_at}-${childIndex}`}>
                                      <time>{clock(child.occurred_at)}</time><div className="timeline-sub-marker"><span className="timeline-sub-dot" /></div>
                                      <div className="timeline-sub-copy"><button type="button" className="timeline-sub-link" onClick={() => onOpenRecording?.(selected.label, number(child.occurred_at))} title="Open recording"><strong className={childIsEntry ? "entry-text" : "exit-text"}>{attendanceTimelineChildTitle(child, moment.events[childIndex])}</strong></button></div>
                                    </div>
                                  );
                                })}
                              </div>
                            ) : null}
                          </div>
                        );
                      })}
                      {!selectedTimeline.length ? <div className="empty-state attendance-detail-empty-state">No accepted room evidence on this day.</div> : null}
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
