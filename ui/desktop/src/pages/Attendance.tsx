import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet } from "../api";
import { Segmented } from "../components/Controls";
import { DayNavigator, MonthNavigator, formatDayValue, monthValue } from "../components/DayNavigator";
import {
  type AttendanceSubject,
  attendancePeriodSummary,
  attendancePresenceEstimate,
  attendanceVisits,
  deriveAttendanceSubjects,
  eventsForDay,
  localDayKey,
  mergeAttendanceEvents,
  subjectStatus,
  timeline,
} from "../lib/attendance";
import { clock, number, record } from "../lib/data";
import type {
  AttendanceEvent,
  AttendancePayload,
  RecordingOverviewDay,
  RecordingOverviewPayload,
  SmartCampusStatus,
} from "../types";

type DetailTab = "visits" | "evidence";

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

function trackedTime(seconds: number): string {
  if (seconds <= 0) return "--";
  const rounded = Math.round(seconds);
  const hours = Math.floor(rounded / 3600);
  const minutes = Math.floor((rounded % 3600) / 60);
  const remaining = rounded % 60;
  return hours
    ? `${hours}h ${minutes}m`
    : minutes
      ? `${minutes}m ${remaining}s`
      : `${remaining}s`;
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
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [detailTab, setDetailTab] = useState<DetailTab>("visits");
  const [selectedDay, setSelectedDay] = useState(() => localDayKey(Date.now() / 1000));
  const [selectedMonth, setSelectedMonth] = useState(() => monthValue(localDayKey(Date.now() / 1000)));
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
    const requestId = ++evidenceRequest.current;
    setEvidenceLoading(true);
    void apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(selectedDay)}`)
      .then((payload) => {
        if (evidenceRequest.current !== requestId) return;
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

  const selectedStatus = selected ? subjectStatus(selected) : null;
  const selectedDayEvents = selected ? eventsForDay(selected.events, selectedDay) : [];
  const selectedHistoricalPresence = selected
    ? historicalPresence.filter((event) => (
        event.subject_id === selected.id
        && localDayKey(number(event.occurred_at)) === selectedDay
      ))
    : [];
  const selectedPresenceEvidence = [...selectedDayEvents, ...selectedHistoricalPresence];
  const selectedTimeline = selected ? timeline({ ...selected, events: selectedDayEvents }) : [];
  const selectedVisits = selected
    ? attendanceVisits(selected.events).filter((visit) => localDayKey(visit.start) === selectedDay)
    : [];
  const daySummary = selected
    ? attendancePeriodSummary(selected.events, (at) => localDayKey(at) === selectedDay)
    : null;
  const presenceEstimate = selected
    ? attendancePresenceEstimate(selectedPresenceEvidence, () => true)
    : null;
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

  const changeSelectedDay = (nextDay: string) => {
    setSelectedDay(nextDay);
    const nextMonth = monthValue(nextDay);
    if (nextMonth !== selectedMonth) setSelectedMonth(nextMonth);
  };

  const changeMonth = (nextMonth: string) => {
    setSelectedMonth(nextMonth);
    if (!selectedDay.startsWith(nextMonth)) {
      setSelectedDay(nextMonth === monthValue(today) ? today : `${nextMonth}-01`);
    }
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
              <header className="person-header attendance-person-header">
                <div className="person-header-line">
                  <h2>{selected.label}</h2>
                  {selectedStatus ? (
                    <div className={`attendance-now-state ${selectedStatus.tone}`}>
                      <strong>{selectedStatus.title}</strong>
                      <span>{selectedStatus.detail}</span>
                    </div>
                  ) : null}
                </div>
              </header>

              <section className="attendance-overview" aria-label="Attendance calendar">
                <div className="attendance-overview-head">
                  <MonthNavigator value={selectedMonth} onChange={changeMonth} ariaLabel="Attendance month" />
                  <div className="attendance-overview-stats">
                    <span><strong>{monthDays.length}</strong> days this month</span>
                    <span><strong>{yearDays.size}</strong> days in {overviewYear}</span>
                    <span><strong>{selectedLastSeen ? formatDayValue(localDayKey(selectedLastSeen)) : "--"}</strong> last day seen</span>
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
                        title={hasPresence ? `${formatDayValue(cell.day)}: attendance evidence available` : formatDayValue(cell.day)}
                      >
                        <strong>{cell.date}</strong>
                        <small>{person?.inside_first_seen_at && person?.inside_last_seen_at ? `${clock(person.inside_first_seen_at)} to ${clock(person.inside_last_seen_at)}` : hasPresence ? "Seen inside" : ""}</small>
                      </button>
                    );
                  })}
                  {calendarLoading ? <div className="attendance-calendar-loading">Loading year overview...</div> : null}
                </div>
              </section>

              <div className="attendance-day-header">
                <div><span className="eyebrow">Selected day</span><strong>{formatDayValue(selectedDay)}</strong></div>
                <DayNavigator value={selectedDay} onChange={changeSelectedDay} ariaLabel="Attendance date" />
                <span className={`attendance-load-state ${dayLoading ? "loading" : "ready"}`}>
                  <i aria-hidden="true" />
                  {dayLoading ? "Loading attendance..." : selectedPresenceEvidence.length ? "Evidence loaded" : "No attendance evidence"}
                </span>
              </div>

              <div className={`person-metrics person-metrics-4 ${dayLoading ? "is-loading" : ""}`}>
                <div><span>First seen</span><strong>{dayLoading ? "..." : presenceEstimate?.firstSeenAt ? clock(presenceEstimate.firstSeenAt) : "--"}</strong><small>Earliest accepted evidence that day</small></div>
                <div><span>Last seen</span><strong>{dayLoading ? "..." : presenceEstimate?.lastSeenAt ? clock(presenceEstimate.lastSeenAt) : "--"}</strong><small>Latest accepted evidence that day</small></div>
                <div><span>At least in room</span><strong>{dayLoading ? "..." : trackedTime(daySummary?.trackedSeconds ?? 0)}</strong><small>{dayLoading ? "Checking matched crossings" : daySummary?.exactVisits ? "High-confidence matched entry + exit time" : "No complete matched visit"}</small></div>
                <div><span>Likely in room</span><strong>{dayLoading ? "..." : likelySeconds > 0 ? `~${trackedTime(likelySeconds)}` : "--"}</strong><small>Estimate from sightings + crossing evidence</small></div>
              </div>

              <div className="attendance-detail-tabs">
                <Segmented<DetailTab> value={detailTab} onChange={setDetailTab} options={[
                  { value: "visits", label: `Visits ${dayLoading ? "..." : selectedVisits.length}` },
                  { value: "evidence", label: `Evidence ${dayLoading ? "..." : selectedTimeline.length}` },
                ]} />
              </div>

              <div className="attendance-detail-body">
                {dayLoading ? (
                  <div className="attendance-day-loading" role="status"><i /><strong>Loading {formatDayValue(selectedDay)}</strong><span>Checking saved attendance and recording evidence.</span></div>
                ) : detailTab === "visits" ? (
                  selectedVisits.length ? (
                    <section className="attendance-visits" aria-label={`Visits for ${selectedDay}`}>
                      {selectedVisits.map((visit, index) => {
                        const endDetail = visit.endKind === "exited" && visit.end
                          ? `to ${clock(visit.end)}`
                          : visit.endKind === "seen_outside" && visit.end
                            ? `Seen outside ${clock(visit.end)} / exit not observed`
                            : visit.end
                              ? `Exit before ${clock(visit.end)} not observed`
                              : "Exit not observed";
                        const durationValue = !visit.lowerBound
                          ? trackedTime(visit.trackedSeconds)
                          : visit.observationSpanSeconds > 0
                            ? trackedTime(visit.observationSpanSeconds)
                            : "--";
                        const durationDetail = !visit.lowerBound
                          ? "Confirmed duration"
                          : visit.observationSpanSeconds > 0
                            ? "Observation span, not continuous"
                            : "Duration unknown";
                        return (
                          <button key={`${visit.start}-${index}`} type="button" onClick={() => onOpenRecording?.(selected.label, visit.start)}>
                            <span><strong>{clock(visit.start)}</strong><small>{endDetail}</small></span>
                            <span><strong>{durationValue}</strong><small>{durationDetail}</small></span>
                          </button>
                        );
                      })}
                    </section>
                  ) : <div className="empty-state attendance-detail-empty-state">No visits on this day.</div>
                ) : (
                  <section className="timeline-section attendance-evidence">
                    <div className="timeline">
                      {selectedTimeline.map(({ event, title, detail, duration }, index) => (
                        <div className="timeline-row" key={event.event_id ?? `${event.kind}-${event.occurred_at}-${index}`}>
                          <time>{clock(event.occurred_at)}</time>
                          <div className="timeline-marker" />
                          <div className="timeline-copy">
                            <strong>{title}</strong>
                            <p>{detail}{duration ? ` / ${duration}` : ""}</p>
                            {number(event.occurred_at) > 0 ? <button type="button" onClick={() => onOpenRecording?.(selected.label, number(event.occurred_at))}>Footage</button> : null}
                          </div>
                        </div>
                      ))}
                      {!selectedTimeline.length && <div className="empty-state attendance-detail-empty-state">No evidence on this day.</div>}
                    </div>
                  </section>
                )}
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
