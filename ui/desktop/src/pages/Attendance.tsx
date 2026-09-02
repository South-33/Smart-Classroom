import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet } from "../api";
import { MonthNavigator, formatDayValue, monthValue } from "../components/MonthNavigator";
import {
  type AttendanceSubject,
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
  timelineEvents: AttendanceEvent[];
  seen: boolean;
  review: boolean;
  insideNow: boolean;
  firstSeenAt: number;
  lastSeenAt: number;
  likelySeconds: number;
  entries: number;
  exits: number;
  status: "inside" | "seen" | "not-seen" | "review";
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

function overviewPerson(day: RecordingOverviewDay | undefined, label: string) {
  return (day?.people ?? []).find((person) => person.identity_label === label) ?? null;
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
    return { hidden: false, message: "Attendance history is temporarily unavailable. Live room state is still updating." };
  }
  return { hidden: false, message: `Attendance history could not be loaded: ${raw}` };
}

const globalAttendanceOverviewCache = new Map<string, RecordingOverviewPayload>();
const EVIDENCE_CACHE_SIZE = 14;
const ATTENDANCE_UPDATE_OVERLAP_SECONDS = 120;

function mergeJournalUpdates(
  current: AttendanceEvent[],
  updates: AttendanceEvent[],
): AttendanceEvent[] {
  if (!updates.length) return current;
  const byId = new Map<string, AttendanceEvent>();
  const withoutId: AttendanceEvent[] = [];
  for (const event of current) {
    const id = String(event.event_id || "").trim();
    if (id) byId.set(id, event);
    else withoutId.push(event);
  }
  for (const event of updates) {
    const id = String(event.event_id || "").trim();
    if (id) byId.set(id, event);
    else withoutId.push(event);
  }
  return [...byId.values(), ...withoutId]
    .sort((a, b) => number(a.occurred_at) - number(b.occurred_at));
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
  const [historicalEvents, setHistoricalEvents] = useState<AttendanceEvent[]>([]);
  const [historicalPresence, setHistoricalPresence] = useState<AttendanceEvent[]>([]);
  const initialMonth = monthValue(localDayKey(Date.now() / 1000));
  const [overview, setOverview] = useState<RecordingOverviewPayload | null>(() => (
    globalAttendanceOverviewCache.get(initialMonth) ?? null
  ));
  const [error, setError] = useState<string | null>(null);
  const [historySupported, setHistorySupported] = useState<boolean | null>(null);
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidenceLoadedDay, setEvidenceLoadedDay] = useState("");
  const [overviewLoading, setOverviewLoading] = useState(false);
  const loadingRef = useRef(false);
  const journalLatestAt = useRef(0);
  const evidenceRequest = useRef(0);
  const overviewRequest = useRef(0);
  const evidenceCache = useRef(new Map<string, AttendancePayload>());
  const evidencePrefetch = useRef(new Set<string>());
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

  async function refresh(full = false) {
    if (loadingRef.current) return;
    loadingRef.current = true;
    try {
      const incremental = !full && journalLatestAt.current > 0;
      const since = incremental
        ? Math.max(0, journalLatestAt.current - ATTENDANCE_UPDATE_OVERLAP_SECONDS)
        : 0;
      const path = incremental
        ? `/api/v1/attendance?since=${encodeURIComponent(String(since))}`
        : "/api/v1/attendance";
      const payload = await apiGet<AttendancePayload>(path);
      if (payload.available === false) throw new Error(payload.error || "Attendance history is unavailable");
      const nextEvents = Array.isArray(payload.events) ? payload.events : [];
      if (incremental) {
        setJournalEvents((current) => mergeJournalUpdates(current, nextEvents));
      } else {
        setJournalEvents(nextEvents);
      }
      const latestAt = nextEvents.reduce(
        (latest, event) => Math.max(latest, number(event.occurred_at)),
        0,
      );
      journalLatestAt.current = incremental
        ? Math.max(journalLatestAt.current, latestAt)
        : latestAt;
      setHistorySupported(true);
      setError(null);
    } catch (reason) {
      const state = attendanceError(reason);
      if (state.hidden) {
        setHistorySupported(false);
        setError(null);
      } else {
        setError(state.message);
      }
    } finally {
      loadingRef.current = false;
    }
  }

  useEffect(() => {
    if (!active) return;
    // A full refresh on page entry catches rare edits such as identity renames.
    // The five-second loop then asks only for a short overlap of recent rows.
    void refresh(true);
    const cadence = historySupported === false ? 30000 : 5000;
    const timer = window.setInterval(() => void refresh(), cadence);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, historySupported]);

  useEffect(() => {
    if (!active) return;
    const today = localDayKey(Date.now() / 1000);
    const cached = selectedDay !== today ? evidenceCache.current.get(selectedDay) : null;
    if (cached) {
      setHistoricalEvents(Array.isArray(cached.events) ? cached.events : []);
      setHistoricalPresence(Array.isArray(cached.presence_events) ? cached.presence_events : []);
      setEvidenceLoadedDay(selectedDay);
      setEvidenceLoading(false);
      return;
    }
    const requestId = ++evidenceRequest.current;
    setEvidenceLoading(true);
    void apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(selectedDay)}`)
      .then((payload) => {
        if (evidenceRequest.current !== requestId) return;
        evidenceCache.current.set(selectedDay, payload);
        while (evidenceCache.current.size > EVIDENCE_CACHE_SIZE) {
          const oldest = evidenceCache.current.keys().next().value as string | undefined;
          if (!oldest) break;
          evidenceCache.current.delete(oldest);
        }
        setHistoricalEvents(Array.isArray(payload.events) ? payload.events : []);
        setHistoricalPresence(Array.isArray(payload.presence_events) ? payload.presence_events : []);
        setEvidenceLoadedDay(selectedDay);
        setEvidenceLoading(false);
      })
      .catch(() => {
        if (evidenceRequest.current === requestId) {
          setHistoricalEvents([]);
          setHistoricalPresence([]);
          setEvidenceLoadedDay(selectedDay);
          setEvidenceLoading(false);
        }
      });
  }, [active, selectedDay]);

  useEffect(() => {
    if (!active) return;
    const cached = globalAttendanceOverviewCache.get(selectedMonth);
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
        globalAttendanceOverviewCache.set(selectedMonth, payload);
        setOverview(payload);
        setOverviewLoading(false);
      })
      .catch(() => {
        if (overviewRequest.current === requestId) {
          if (!cached) setOverview(null);
          setOverviewLoading(false);
        }
      });
  }, [active, overviewYear, selectedMonth]);

  const events = useMemo(
    () => mergeAttendanceEvents(journalEvents, historicalEvents),
    [historicalEvents, journalEvents],
  );
  const studentLabels = useMemo(() => studentLabelsFrom(status), [status]);

  const subjects = useMemo(() => {
    const base = deriveAttendanceSubjects(events, status).filter((subject) => studentLabels.has(subject.label));
    const byId = new Map(base.map((subject) => [subject.id, subject]));
    for (const day of overviewDays) {
      for (const person of day.people ?? []) {
        const label = person.identity_label;
        if (!label || !studentLabels.has(label)) continue;
        const id = `known:${label}`;
        const at = Math.max(0, number(person.last_seen_at));
        const existing = byId.get(id);
        if (existing) {
          if (at > existing.latestAt) byId.set(id, { ...existing, latestAt: at });
          continue;
        }
        byId.set(id, {
          id,
          known: true,
          label,
          state: "outside",
          stateLabel: "Not in room",
          events: [],
          latestAt: at,
          active: false,
          review: false,
        } satisfies AttendanceSubject);
      }
    }
    return [...byId.values()].sort((a, b) => {
      if (a.active !== b.active) return a.active ? -1 : 1;
      return a.label.localeCompare(b.label);
    });
  }, [events, overviewDays, status, studentLabels]);

  useEffect(() => {
    if (!selectedId || subjects.some((subject) => subject.id === selectedId)) return;
    setSelectedId(null);
  }, [selectedId, subjects]);

  useEffect(() => {
    setExpandedTimelineMoment(null);
  }, [selectedDay, selectedId]);

  const passage = record(status?.passage);
  const today = localDayKey(Date.now() / 1000);
  const dayLoading = evidenceLoading || evidenceLoadedDay !== selectedDay;
  const calendarLoading = overviewLoading || !overviewMatchesMonth;
  const selectedOverviewDay = overviewDays.find((day) => day.date === selectedDay);

  const rosterRows = useMemo<AttendanceRosterRow[]>(() => subjects.map((subject) => {
    const dayEvents = eventsForDay(subject.events, selectedDay);
    const presence = historicalPresence.filter((event) => (
      event.subject_id === subject.id
      && localDayKey(number(event.occurred_at)) === selectedDay
    ));
    const timelineEvents = [...dayEvents, ...presence];
    const estimate = attendancePresenceEstimate(timelineEvents, () => true);
    const summary = attendancePeriodSummary(dayEvents, () => true);
    const person = overviewPerson(selectedOverviewDay, subject.label);
    const insideEvidence = Boolean(person?.inside_evidence)
      || dayEvents.some((event) => event.kind === "entered" || event.kind === "seen_inside");
    const review = dayEvents.some((event) => event.kind === "entry_unconfirmed" || event.kind === "exit_unconfirmed")
      || (selectedDay === today && subject.review);
    const insideNow = selectedDay === today && subject.active && !subject.review;
    const seen = insideEvidence || estimate.evidencePoints > 0;
    const firstSeenAt = Math.max(0, number(person?.inside_first_seen_at || person?.first_seen_at || estimate.firstSeenAt));
    const lastSeenAt = Math.max(0, number(person?.inside_last_seen_at || person?.last_seen_at || estimate.lastSeenAt));
    const likelySeconds = Math.max(summary.trackedSeconds, estimate.likelySeconds);
    const entries = dayEvents.filter((event) => event.kind === "entered").length;
    const exits = dayEvents.filter((event) => event.kind === "exited").length;
    const statusKey = insideNow ? "inside" : review ? "review" : seen ? "seen" : "not-seen";
    return {
      subject,
      events: dayEvents,
      timelineEvents,
      seen,
      review,
      insideNow,
      firstSeenAt,
      lastSeenAt,
      likelySeconds,
      entries,
      exits,
      status: statusKey,
      statusLabel: insideNow ? "Inside now" : review ? "Needs review" : seen ? "Present" : "Absent",
    };
  }), [historicalPresence, selectedDay, selectedOverviewDay, subjects, today]);

  const visibleRows = rosterRows.filter((row) => {
    if (search && !row.subject.label.toLowerCase().includes(search.toLowerCase())) return false;
    if (filter === "present") return row.seen;
    if (filter === "absent") return !row.seen;
    if (filter === "review") return row.review;
    return true;
  });

  const selected = subjects.find((subject) => subject.id === selectedId) ?? null;
  const selectedRow = rosterRows.find((row) => row.subject.id === selectedId) ?? null;
  const selectedTimeline = useMemo(
    () => attendanceTimelineMoments(selectedRow?.events ?? []),
    [selectedRow?.events],
  );
  const selectedOverviewDays = selected
    ? overviewDays.filter((day) => overviewPerson(day, selected.label))
    : [];
  const journalDays = selected
    ? new Set(selected.events
        .filter((event) => event.kind === "entered" || event.kind === "seen_inside")
        .map((event) => localDayKey(number(event.occurred_at)))
        .filter((day) => Boolean(day) && day.startsWith(`${overviewYear}-`)))
    : new Set<string>();
  const yearDays = new Set(
    selectedOverviewDays
      .filter((day) => Boolean(selected && overviewPerson(day, selected.label)?.inside_evidence))
      .map((day) => day.date),
  );
  journalDays.forEach((day) => yearDays.add(day));
  const monthDays = [...yearDays].filter((day) => day.startsWith(selectedMonth));

  const inRoomNow = subjects.filter((subject) => subject.active && !subject.review).length;
  const presentCount = rosterRows.filter((row) => row.seen).length;
  const absentCount = Math.max(0, subjects.length - presentCount);
  const reviewCount = rosterRows.filter((row) => row.review).length;
  const entries = rosterRows.reduce((sum, row) => sum + row.entries, 0);
  const exits = rosterRows.reduce((sum, row) => sum + row.exits, 0);
  const monthStudentCounts = useMemo(() => new Map(
    overviewDays
      .filter((day) => day.date.startsWith(selectedMonth))
      .map((day) => [
        day.date,
        new Set((day.people ?? [])
          .filter((person) => studentLabels.has(person.identity_label) && person.inside_evidence)
          .map((person) => person.identity_label)).size,
      ]),
  ), [overviewDays, selectedMonth, studentLabels]);

  useEffect(() => {
    if (!active || !selected?.latestAt) return;
    const day = localDayKey(selected.latestAt);
    if (!day || day === today || evidenceCache.current.has(day) || evidencePrefetch.current.has(day)) return;
    evidencePrefetch.current.add(day);
    void apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(day)}`)
      .then((payload) => {
        evidenceCache.current.set(day, payload);
        while (evidenceCache.current.size > EVIDENCE_CACHE_SIZE) {
          const oldest = evidenceCache.current.keys().next().value as string | undefined;
          if (!oldest) break;
          evidenceCache.current.delete(oldest);
        }
      })
      .catch(() => undefined)
      .finally(() => evidencePrefetch.current.delete(day));
  }, [active, selected?.latestAt, today]);

  const changeSelectedDay = (nextDay: string) => {
    if (!nextDay || nextDay > today) return;
    const cached = evidenceCache.current.get(nextDay);
    if (cached) {
      setHistoricalEvents(Array.isArray(cached.events) ? cached.events : []);
      setHistoricalPresence(Array.isArray(cached.presence_events) ? cached.presence_events : []);
      setEvidenceLoadedDay(nextDay);
      setEvidenceLoading(false);
    } else {
      setHistoricalEvents([]);
      setHistoricalPresence([]);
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

  return (
    <div className="page attendance-page attendance-dashboard">
      {error && <div className="inline-error attendance-banner" role="alert">{error} Retrying automatically.</div>}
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
                title={`${formatDayValue(cell.day)} · ${count} of ${subjects.length} students present`}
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
        <div><span>Students present</span><strong>{dayLoading ? "…" : presentCount}<em> / {subjects.length}</em></strong><small>{formatDayValue(selectedDay)}</small></div>
        <div><span>Absent</span><strong>{dayLoading ? "…" : absentCount}</strong><small>Students without room evidence</small></div>
        <div><span>Entries / exits</span><strong>{dayLoading ? "…" : entries}<em> / </em>{dayLoading ? "…" : exits}</strong><small>Confirmed student crossings</small></div>
        <div className={reviewCount ? "needs-review" : ""}><span>Needs review</span><strong>{dayLoading ? "…" : reviewCount}</strong><small>{selectedDay === today ? `${inRoomNow} students inside now` : "Uncertain student records"}</small></div>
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
                <option value="present">Present</option>
                <option value="absent">Absent</option>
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
                <div className="attendance-person-history"><span><strong>{monthDays.length}</strong> this month</span><span><strong>{yearDays.size}</strong> this year</span></div>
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
