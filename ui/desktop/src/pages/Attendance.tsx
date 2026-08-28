import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet } from "../api";
import { Segmented } from "../components/Controls";
import { DayNavigator } from "../components/DayNavigator";
import {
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
import type { AttendanceEvent, AttendancePayload, SmartCampusStatus } from "../types";

type DetailTab = "visits" | "evidence";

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
  const [error, setError] = useState<string | null>(null);
  const [historySupported, setHistorySupported] = useState<boolean | null>(null);
  const loadingRef = useRef(false);
  const evidenceRequest = useRef(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [detailTab, setDetailTab] = useState<DetailTab>("visits");
  const [selectedDay, setSelectedDay] = useState(() => localDayKey(Date.now() / 1000));
  const selectedDayPerson = useRef<string | null>(null);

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
    void refresh();
    const cadence = historySupported === false ? 30000 : active ? 5000 : 30000;
    const timer = window.setInterval(() => void refresh(), cadence);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, historySupported]);

  useEffect(() => {
    const requestId = ++evidenceRequest.current;
    setHistoricalEvents([]);
    setHistoricalPresence([]);
    void apiGet<AttendancePayload>(`/api/v1/attendance/evidence?date=${encodeURIComponent(selectedDay)}`)
      .then((payload) => {
        if (evidenceRequest.current !== requestId) return;
        setHistoricalEvents(Array.isArray(payload.events) ? payload.events : []);
        setHistoricalPresence(Array.isArray(payload.presence_events) ? payload.presence_events : []);
      })
      .catch(() => {
        if (evidenceRequest.current === requestId) {
          setHistoricalEvents([]);
          setHistoricalPresence([]);
        }
      });
  }, [selectedDay]);

  const events = useMemo(
    () => mergeAttendanceEvents(journalEvents, historicalEvents),
    [historicalEvents, journalEvents],
  );

  const subjects = useMemo(() => deriveAttendanceSubjects(events, status), [events, status]);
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
    setSelectedDay(selected.latestAt ? localDayKey(selected.latestAt) : localDayKey(Date.now() / 1000));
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
  const selectedMonth = selectedDay.slice(0, 7);
  const monthSummary = selected
    ? attendancePeriodSummary(selected.events, (at) => localDayKey(at).startsWith(selectedMonth))
    : null;
  const historicalDay = selectedDayEvents.some((event) => event.historical_source === "recording");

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
                <span className="person-main"><strong>{subject.label}</strong><small>{subject.latestAt ? `Last seen ${clock(subject.latestAt)}` : "No attendance yet"}</small></span>
                <span className={`person-state state-${subject.state}`}>{subject.stateLabel}</span>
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
              <header className="person-header">
                <div className="person-header-line">
                  <h2>{selected.label}</h2>
                  <DayNavigator value={selectedDay} onChange={setSelectedDay} ariaLabel="Attendance date" />
                </div>
                {selectedStatus && <div className={`presence-callout ${selectedStatus.tone}`}><strong>Now · {selectedStatus.title}</strong><span>{selectedStatus.detail}</span></div>}
              </header>

              <div className="person-metrics person-metrics-4">
                <div><span>First seen</span><strong>{presenceEstimate?.firstSeenAt ? clock(presenceEstimate.firstSeenAt) : "--"}</strong><small>Earliest accepted evidence that day</small></div>
                <div><span>Last seen</span><strong>{presenceEstimate?.lastSeenAt ? clock(presenceEstimate.lastSeenAt) : "--"}</strong><small>Latest accepted evidence that day</small></div>
                <div><span>At least in room</span><strong>{trackedTime(daySummary?.trackedSeconds ?? 0)}</strong><small>{daySummary?.exactVisits ? "High-confidence matched entry + exit time" : "No complete matched visit"}</small></div>
                <div><span>Likely in room</span><strong>{likelySeconds > 0 ? `~${trackedTime(likelySeconds)}` : "--"}</strong><small>Estimate from sightings + doorway evidence</small></div>
              </div>

              <div className="attendance-detail-tabs">
                <Segmented<DetailTab> value={detailTab} onChange={setDetailTab} options={[
                  { value: "visits", label: `Visits ${selectedVisits.length}` },
                  { value: "evidence", label: `Evidence ${selectedTimeline.length}` },
                ]} />
                <span className="attendance-month-summary">{monthSummary?.attendedDays ?? 0}{historicalDay ? "+" : ""} days / {monthSummary?.visits ?? 0}{historicalDay ? "+" : ""} visits this month</span>
              </div>

              <div className="attendance-detail-body">
                {detailTab === "visits" ? (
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
