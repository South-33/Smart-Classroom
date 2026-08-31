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

function monthCells(month: string): Array<{ day: string; date: number } | null> {
  const [year, monthNumber] = month.split("-").map(Number);
  if (!year || !monthNumber) return [];
  const first = new Date(year, monthNumber - 1, 1);
  const offset = (first.getDay() + 6) % 7;
  const count = new Date(year, monthNumber, 0).getDate();
  const cells: Array<{ day: string; date: number } | null> = Array.from({ length: offset }, () => null);
  for (let date = 1; date <= count; date += 1) {
    cells.push({ day: `${month}-${String(date).padStart(2, "0")}`, date });
  }
  return cells;
}

function lastSeenLabel(epochSeconds: number): string {
  if (!epochSeconds) return "No attendance yet";
  const day = localDayKey(epochSeconds);
  const today = localDayKey(Date.now() / 1000);
  return day === today ? `Seen today ${clock(epochSeconds)}` : `Last seen ${formatDayValue(day)}`;
}

function overviewPerson(day: RecordingOverviewDay, label: string) {
  return (day.people ?? []).find((person) => person.identity_label === label) ?? null;
}

function compactTime(epochSeconds: number): string {
  const d = new Date(epochSeconds * 1000);
  const hour = d.getHours() % 12 || 12;
  const minute = d.getMinutes();
  const ampm = d.getHours() >= 12 ? "p" : "a";
  return minute > 0 ? `${hour}:${String(minute).padStart(2, "0")}${ampm}` : `${hour}${ampm}`;
}

function compactTimeRange(startSec?: number | null, endSec?: number | null): string {
  if (!startSec || !endSec) return "";
  const s = compactTime(startSec);
  const e = compactTime(endSec);
  if (s === e) return s;
  return `${s} - ${e}`;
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
  const [selectedDay, setSelectedDay] = useState(() => localDayKey(Date.now() / 1000));
  const [selectedMonth, setSelectedMonth] = useState(() => monthValue(localDayKey(Date.now() / 1000)));
  const [expandedTimelineMoment, setExpandedTimelineMoment] = useState<string | null>(null);
  const selectedDayPerson = useRef<string | null>(null);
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

  const passage = record(status?.passage);

  const visible = subjects.filter((subject) => {
    if (search && !subject.label.toLowerCase().includes(search.toLowerCase())) return false;
    return true;
  });
  const selected = subjects.find((subject) => subject.id === selectedId) ?? null;

  useEffect(() => {
    if (!selected || selectedDayPerson.current === selected.id) return;
    selectedDayPerson.current = selected.id;
    const nextDay = selected.latestAt ? localDayKey(selected.latestAt) : localDayKey(Date.now() / 1000);
    setSelectedDay(nextDay);
    setSelectedMonth(monthValue(nextDay));
  }, [selected]);

  useEffect(() => {
    setExpandedTimelineMoment(null);
  }, [selectedDay, selectedId]);

  const selectedDayEvents = selected ? eventsForDay(selected.events, selectedDay) : [];
  const selectedHistoricalPresence = selected
    ? historicalPresence.filter((event) => (
        event.subject_id === selected.id
        && localDayKey(number(event.occurred_at)) === selectedDay
      ))
    : [];
  const selectedPresenceEvidence = [...selectedDayEvents, ...selectedHistoricalPresence];
  const selectedTimeline = useMemo(
    () => attendanceTimelineMoments(selectedDayEvents),
    [selectedDayEvents],
  );
  const daySummary = selected
    ? attendancePeriodSummary(selected.events, (at) => localDayKey(at) === selectedDay)
    : null;
  const presenceEstimate = selected
    ? attendancePresenceEstimate(selectedPresenceEvidence, () => true)
    : null;
  const minimumSeconds = presenceEstimate?.minimumSeconds ?? 0;
  const likelySeconds = Math.max(daySummary?.trackedSeconds ?? 0, presenceEstimate?.likelySeconds ?? 0);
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
      .filter((day) => Boolean(overviewPerson(day, selected!.label)?.inside_evidence))
      .map((day) => day.date),
  );
  journalDays.forEach((day) => yearDays.add(day));
  const monthDays = [...yearDays].filter((day) => day.startsWith(selectedMonth));
  const overviewLastSeen = selectedOverviewDays.reduce((latest, day) => {
    const person = selected ? overviewPerson(day, selected.label) : null;
    return Math.max(latest, number(person?.last_seen_at));
  }, 0);
  const selectedLastSeen = Math.max(selected?.latestAt ?? 0, overviewLastSeen);
  const dayLoading = evidenceLoading || evidenceLoadedDay !== selectedDay;
  const calendarLoading = overviewLoading || overview?.year !== overviewYear;
  const today = localDayKey(Date.now() / 1000);

  useEffect(() => {
    if (!active || !selectedLastSeen) return;
    const day = localDayKey(selectedLastSeen);
    if (!day || day === today || evidenceCache.current.has(day) || evidencePrefetch.current.has(day)) return;
    evidencePrefetch.current.add(day);
    void apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(day)}`)
      .then((payload) => evidenceCache.current.set(day, payload))
      .catch(() => undefined)
      .finally(() => evidencePrefetch.current.delete(day));
  }, [active, selectedLastSeen, today]);

  const changeSelectedDay = (nextDay: string) => {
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
  };

  const quality = !status
    ? "Engine is offline. Saved attendance history is still available."
    : !passage.enabled
      ? "Passage tracking is disabled. Saved history remains available, but new visits are not being closed."
      : passage.shadow_only
        ? "Passage tracking is in shadow mode. Crossings are logged, but occupancy is not authoritative."
        : null;

  return (
    <div className="page attendance-page compact-page">
      {error && <div className="inline-error" role="alert">{error} Retrying automatically.</div>}
      {quality && <div className="inline-warning">{quality}</div>}

      <div className="attendance-workspace">
        <div className="attendance-sidebar">
          <aside className="attendance-browser">
          <div className="attendance-tools">
            <input type="search" placeholder="Find a person" value={search} onChange={(event) => setSearch(event.target.value)} />
          </div>
          <div className="attendance-list">
            {visible.length > 0 && <div className="list-section-label">Enrolled people</div>}
            {visible.map((subject) => (
              <button key={subject.id} className={`person-row ${selectedId === subject.id ? "selected" : ""}`} onClick={() => setSelectedId(subject.id)}>
                <span className="person-main"><strong>{subject.label}</strong><small>{lastSeenLabel(subject.latestAt)}</small></span>
                {subject.active ? <span className={`person-state state-${subject.state}`}>{subject.stateLabel}</span> : null}
              </button>
            ))}
            {!visible.length && <div className="empty-state">No visits match this view.</div>}
          </div>
          </aside>
        </div>

        <main className="attendance-detail">
          {!selected ? (
            <div className="empty-detail"><h2>Select a person</h2><p>Their current state and timeline will appear here.</p></div>
          ) : (
            <>
              <section className="attendance-overview" aria-label="Attendance calendar">
                <div className="attendance-overview-head">
                  <MonthNavigator value={selectedMonth} onChange={changeMonth} ariaLabel="Attendance month" />
                  <div className="attendance-overview-stats">
                    <span><strong>{monthDays.length}</strong> / month</span>
                    <span><strong>{yearDays.size}</strong> / year</span>
                    <span>Last seen <strong>{selectedLastSeen ? formatDayValue(localDayKey(selectedLastSeen)) : "--"}</strong></span>
                  </div>
                </div>
                <div className="attendance-calendar-weekdays" aria-hidden="true">
                  {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'].map((day) => <span key={day}>{day}</span>)}
                </div>
                <div className={`attendance-calendar ${calendarLoading ? "loading" : ""}`}>
                  {monthCells(selectedMonth).map((cell, index) => {
                    if (!cell) return <span className="attendance-calendar-blank" key={`blank-${index}`} />;
                    const overviewDay = overviewDays.find((day) => day.date === cell.day);
                    const person = overviewDay && selected ? overviewPerson(overviewDay, selected.label) : null;
                    const journalSeen = journalDays.has(cell.day);
                    const hasPresence = Boolean(person?.inside_evidence || journalSeen);
                    const disabled = cell.day > today;
                    return (
                      <button
                        key={cell.day}
                        type="button"
                        disabled={disabled}
                        className={`${hasPresence ? "has-presence" : ""} ${cell.day === selectedDay ? "selected" : ""}`}
                        onClick={() => changeSelectedDay(cell.day)}
                        title={hasPresence ? `${formatDayValue(cell.day)}: ${person?.inside_first_seen_at && person?.inside_last_seen_at ? `${clock(person.inside_first_seen_at)} to ${clock(person.inside_last_seen_at)}` : "attendance evidence available"}` : formatDayValue(cell.day)}
                      >
                        <strong>{cell.date}</strong>
                        <small>{person?.inside_first_seen_at && person?.inside_last_seen_at ? compactTimeRange(person.inside_first_seen_at, person.inside_last_seen_at) : hasPresence ? "Seen inside" : ""}</small>
                      </button>
                    );
                  })}
                  {calendarLoading ? <div className="attendance-calendar-loading">Loading year overview...</div> : null}
                </div>
              </section>

              <div className={`person-metrics person-metrics-4 ${dayLoading ? "is-loading" : ""}`} aria-label="Daily attendance metrics">
                <div><span>First seen</span><strong>{dayLoading ? "..." : presenceEstimate?.firstSeenAt ? clock(presenceEstimate.firstSeenAt) : "--"}</strong><small>First accepted sighting</small></div>
                <div><span>Last seen</span><strong>{dayLoading ? "..." : presenceEstimate?.lastSeenAt ? clock(presenceEstimate.lastSeenAt) : "--"}</strong><small>Last accepted sighting</small></div>
                <div><span>At least in room</span><strong>{dayLoading ? "..." : trackedTime(minimumSeconds)}</strong><small>{dayLoading ? "Checking evidence" : minimumSeconds > 0 ? "Conservative inside continuity" : "No supported interval"}</small></div>
                <div><span>Likely in room</span><strong>{dayLoading ? "..." : likelySeconds > 0 ? `~${trackedTime(likelySeconds)}` : "--"}</strong><small>Camera + crossing estimate</small></div>
              </div>

              <section className="attendance-evidence-card" aria-label={`Evidence for ${formatDayValue(selectedDay)}`}>
                <div className="attendance-card-head">
                  <h3>Timeline</h3>
                  <span>{dayLoading ? "..." : `${selectedTimeline.length} events`}</span>
                </div>
                <div className="attendance-detail-body">
                  {dayLoading ? (
                    <div className="attendance-day-loading" role="status"><i /><strong>Loading {formatDayValue(selectedDay)}</strong><span>Checking saved attendance and recording evidence.</span></div>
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
                                  <button
                                    type="button"
                                    className="timeline-title-link"
                                    onClick={() => onOpenRecording?.(selected.label, number(event.occurred_at))}
                                    title="Jump to recording footage"
                                  >
                                    <strong className={isEntry ? "entry-text" : "exit-text"}>{title}</strong>
                                  </button>
                                ) : (
                                  <strong className={isEntry ? "entry-text" : "exit-text"}>{title}</strong>
                                )}
                                {children.length ? (
                                  <button
                                    type="button"
                                    className={`timeline-branch-toggle ${expanded ? "active" : ""}`}
                                    aria-expanded={expanded}
                                    aria-label={`${expanded ? "Hide" : "Show"} ${children.length} supporting events`}
                                    onClick={() => setExpandedTimelineMoment(expanded ? null : moment.id)}
                                  >
                                    <span>+{children.length}</span>
                                    <svg viewBox="0 0 10 6" width="8" height="5" aria-hidden="true" className="toggle-chevron">
                                      <path d="M1 1L5 5L9 1" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
                                    </svg>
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
                                      <time>{clock(child.occurred_at)}</time>
                                      <div className="timeline-sub-marker">
                                        <span className="timeline-sub-dot" />
                                      </div>
                                      <div className="timeline-sub-copy">
                                        <button
                                          type="button"
                                          className="timeline-sub-link"
                                          onClick={() => onOpenRecording?.(selected.label, number(child.occurred_at))}
                                          title="Jump to recording footage"
                                        >
                                          <strong className={childIsEntry ? "entry-text" : "exit-text"}>
                                            {attendanceTimelineChildTitle(child, moment.events[childIndex])}
                                          </strong>
                                        </button>
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            ) : null}
                          </div>
                        );
                      })}
                      {!selectedTimeline.length && <div className="empty-state attendance-detail-empty-state">No evidence on this day.</div>}
                    </div>
                  )}
                </div>
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
