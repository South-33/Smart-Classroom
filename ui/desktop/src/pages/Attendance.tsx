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

type AttendanceFilter = "all" | "inside" | "seen" | "not-seen" | "review";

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

function monthCells(month: string): Array<{ day: string; date: number }> {
  const [year, monthNumber] = month.split("-").map(Number);
  if (!year || !monthNumber) return [];
  const count = new Date(year, monthNumber, 0).getDate();
  return Array.from({ length: count }, (_, index) => ({
    day: `${month}-${String(index + 1).padStart(2, "0")}`,
    date: index + 1,
  }));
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
  const [overview, setOverview] = useState<RecordingOverviewPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [historySupported, setHistorySupported] = useState<boolean | null>(null);
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidenceLoadedDay, setEvidenceLoadedDay] = useState("");
  const [overviewLoading, setOverviewLoading] = useState(false);
  const loadingRef = useRef(false);
  const evidenceRequest = useRef(0);
  const overviewRequest = useRef(0);
  const evidenceCache = useRef(new Map<string, AttendancePayload>());
  const evidencePrefetch = useRef(new Set<string>());
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<AttendanceFilter>("all");
  const [selectedDay, setSelectedDay] = useState(() => localDayKey(Date.now() / 1000));
  const [selectedMonth, setSelectedMonth] = useState(() => monthValue(localDayKey(Date.now() / 1000)));
  const [expandedTimelineMoment, setExpandedTimelineMoment] = useState<string | null>(null);
  const overviewYear = selectedMonth.slice(0, 4);
  const overviewDays = useMemo(
    () => overview?.year === overviewYear ? overview.days ?? [] : [],
    [overview, overviewYear],
  );

  async function refresh() {
    if (loadingRef.current) return;
    loadingRef.current = true;
    try {
      const payload = await apiGet<AttendancePayload>("/api/v1/attendance");
      if (payload.available === false) throw new Error(payload.error || "Attendance history is unavailable");
      setJournalEvents(Array.isArray(payload.events) ? payload.events : []);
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
    void refresh();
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
    const requestId = ++overviewRequest.current;
    setOverviewLoading(true);
    void apiGet<RecordingOverviewPayload>(`/api/v1/recordings/overview?year=${encodeURIComponent(overviewYear)}`)
      .then((payload) => {
        if (overviewRequest.current !== requestId) return;
        setOverview(payload);
        setOverviewLoading(false);
      })
      .catch(() => {
        if (overviewRequest.current === requestId) {
          setOverview(null);
          setOverviewLoading(false);
        }
      });
  }, [active, overviewYear]);

  const events = useMemo(
    () => mergeAttendanceEvents(journalEvents, historicalEvents),
    [historicalEvents, journalEvents],
  );

  const subjects = useMemo(() => {
    const base = deriveAttendanceSubjects(events, status);
    const byId = new Map(base.map((subject) => [subject.id, subject]));
    for (const day of overviewDays) {
      for (const person of day.people ?? []) {
        const label = person.identity_label;
        if (!label) continue;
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
  }, [events, overviewDays, status]);

  useEffect(() => {
    if (selectedId && subjects.some((subject) => subject.id === selectedId)) return;
    setSelectedId(subjects[0]?.id ?? null);
  }, [selectedId, subjects]);

  useEffect(() => {
    setExpandedTimelineMoment(null);
  }, [selectedDay, selectedId]);

  const passage = record(status?.passage);
  const today = localDayKey(Date.now() / 1000);
  const dayLoading = evidenceLoading || evidenceLoadedDay !== selectedDay;
  const calendarLoading = overviewLoading || overview?.year !== overviewYear;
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
      statusLabel: insideNow ? "Inside now" : review ? "Needs review" : seen ? "Seen" : "Not seen",
    };
  }), [historicalPresence, selectedDay, selectedOverviewDay, subjects, today]);

  const visibleRows = rosterRows.filter((row) => {
    if (search && !row.subject.label.toLowerCase().includes(search.toLowerCase())) return false;
    if (filter === "inside") return row.insideNow;
    if (filter === "seen") return row.seen;
    if (filter === "not-seen") return !row.seen;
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
  const seenCount = rosterRows.filter((row) => row.seen).length;
  const reviewCount = rosterRows.filter((row) => row.review).length;
  const entries = rosterRows.reduce((sum, row) => sum + row.entries, 0);
  const exits = rosterRows.reduce((sum, row) => sum + row.exits, 0);
  const maxMonthCount = Math.max(1, ...overviewDays
    .filter((day) => day.date.startsWith(selectedMonth))
    .map((day) => Number(day.known_people_count ?? day.people?.filter((person) => person.inside_evidence).length ?? 0)));

  useEffect(() => {
    if (!active || !selected?.latestAt) return;
    const day = localDayKey(selected.latestAt);
    if (!day || day === today || evidenceCache.current.has(day) || evidencePrefetch.current.has(day)) return;
    evidencePrefetch.current.add(day);
    void apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(day)}`)
      .then((payload) => evidenceCache.current.set(day, payload))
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
      <header className="attendance-dashboard-head">
        <div>
          <span className="workspace-kicker">Room attendance</span>
          <h1>{formatDayValue(selectedDay)}</h1>
        </div>
        <div className="attendance-date-control">
          <input
            type="date"
            max={today}
            value={selectedDay}
            aria-label="Attendance date"
            onChange={(event) => changeSelectedDay(event.target.value)}
          />
        </div>
      </header>

      {error && <div className="inline-error attendance-banner" role="alert">{error} Retrying automatically.</div>}
      {quality && <div className="inline-warning attendance-banner">{quality}</div>}

      <section className="attendance-summary-strip" aria-label="Room attendance summary">
        <div><span>Inside now</span><strong>{inRoomNow}</strong><small>Trusted open presence</small></div>
        <div><span>Seen this day</span><strong>{dayLoading ? "…" : seenCount}<em> / {subjects.length}</em></strong><small>Accepted room evidence</small></div>
        <div><span>Door crossings</span><strong>{dayLoading ? "…" : entries}<em> in</em> · {dayLoading ? "…" : exits}<em> out</em></strong><small>Confirmed movements</small></div>
        <div className={reviewCount ? "needs-review" : ""}><span>Needs review</span><strong>{dayLoading ? "…" : reviewCount}</strong><small>Uncertain room state or crossing</small></div>
      </section>

      <section className="attendance-month-strip" aria-label="Attendance by day">
        <div className="attendance-month-head">
          <MonthNavigator value={selectedMonth} onChange={changeMonth} ariaLabel="Attendance month" />
          <span>{calendarLoading ? "Loading month…" : "People seen in this room"}</span>
        </div>
        <div className="attendance-month-days">
          {monthCells(selectedMonth).map((cell) => {
            const day = overviewDays.find((item) => item.date === cell.day);
            const count = Number(day?.known_people_count ?? day?.people?.filter((person) => person.inside_evidence).length ?? 0);
            const level = count > 0 ? Math.max(1, Math.min(4, Math.ceil((count / maxMonthCount) * 4))) : 0;
            return (
              <button
                key={cell.day}
                type="button"
                disabled={cell.day > today}
                className={`attendance-month-day level-${level} ${selectedDay === cell.day ? "selected" : ""}`}
                onClick={() => changeSelectedDay(cell.day)}
                title={`${formatDayValue(cell.day)} · ${count} ${count === 1 ? "person" : "people"} seen`}
              >
                <span>{cell.date}</span><i />
              </button>
            );
          })}
          {calendarLoading ? <div className="attendance-calendar-loading">Loading…</div> : null}
        </div>
      </section>

      <div className="attendance-dashboard-grid">
        <main className="attendance-roster-panel">
          <div className="attendance-roster-toolbar">
            <div>
              <strong>People</strong>
              <span>{visibleRows.length === subjects.length ? `${subjects.length} enrolled` : `${visibleRows.length} of ${subjects.length}`}</span>
            </div>
            <div className="attendance-roster-actions">
              <input type="search" placeholder="Search people" value={search} onChange={(event) => setSearch(event.target.value)} />
              <select value={filter} onChange={(event) => setFilter(event.target.value as AttendanceFilter)} aria-label="Attendance filter">
                <option value="all">All people</option>
                <option value="inside">Inside now</option>
                <option value="seen">Seen this day</option>
                <option value="not-seen">Not seen</option>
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
                  onClick={() => setSelectedId(row.subject.id)}
                >
                  <span className="attendance-roster-name"><i>{row.subject.label.slice(0, 1).toUpperCase()}</i><strong>{row.subject.label}</strong></span>
                  <span><em className={`attendance-status status-${row.status}`}>{row.statusLabel}</em></span>
                  <span>{row.firstSeenAt ? clock(row.firstSeenAt) : "—"}</span>
                  <span>{row.lastSeenAt ? clock(row.lastSeenAt) : "—"}</span>
                  <span>{trackedTime(row.likelySeconds)}</span>
                  <span>{row.entries} / {row.exits}</span>
                </button>
              ))}
              {!visibleRows.length ? <div className="attendance-roster-empty">No people match this view.</div> : null}
            </div>
            {dayLoading ? <div className="attendance-roster-loading">Checking saved evidence…</div> : null}
          </div>
        </main>

        <aside className="attendance-person-panel">
          {!selected || !selectedRow ? (
            <div className="attendance-person-empty"><strong>Select a person</strong><span>Daily evidence will appear here.</span></div>
          ) : (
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
          )}
        </aside>
      </div>
    </div>
  );
}
