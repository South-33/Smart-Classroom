import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet } from "../api";
import { Segmented } from "../components/Controls";
import { confirmedVisitCount, currentVisit, deriveAttendanceSubjects, subjectStatus, timeline } from "../lib/attendance";
import { clock, number, record, shortDateTime } from "../lib/data";
import type { AttendanceEvent, AttendancePayload, SmartCampusStatus } from "../types";

type Filter = "all" | "inside" | "review" | "unknown";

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

export function AttendancePage({ status, active = true }: { status: SmartCampusStatus | null; active?: boolean }) {
  const [events, setEvents] = useState<AttendanceEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [historySupported, setHistorySupported] = useState<boolean | null>(null);
  const loadingRef = useRef(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<Filter>("all");

  async function refresh() {
    if (loadingRef.current) return;
    loadingRef.current = true;
    try {
      const payload = await apiGet<AttendancePayload>("/api/v1/attendance");
      if (payload.available === false) throw new Error(payload.error || "Attendance history is unavailable");
      setEvents(Array.isArray(payload.events) ? payload.events : []);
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
    const cadence = historySupported === false ? 30000 : active ? 3000 : 12000;
    const timer = window.setInterval(() => void refresh(), cadence);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, historySupported]);

  const subjects = useMemo(() => deriveAttendanceSubjects(events, status), [events, status]);
  useEffect(() => {
    if (selectedId && subjects.some((subject) => subject.id === selectedId)) return;
    setSelectedId(subjects[0]?.id ?? null);
  }, [selectedId, subjects]);

  const occupancy = record(record(status?.passage).occupancy);
  const inside = number(occupancy.total);
  const unknown = number(occupancy.anonymous);
  const named = Array.isArray(occupancy.named) ? occupancy.named.length : 0;
  const uncertain = Array.isArray(occupancy.uncertain) ? occupancy.uncertain.length : 0;
  const known = named + uncertain;
  const passage = record(status?.passage);

  const visible = subjects.filter((subject) => {
    if (search && !subject.label.toLowerCase().includes(search.toLowerCase())) return false;
    if (filter === "inside") return subject.active;
    if (filter === "review") return subject.review;
    if (filter === "unknown") return !subject.known;
    return true;
  });
  const knownSubjects = visible.filter((subject) => subject.known);
  const unknownSubjects = visible.filter((subject) => !subject.known);
  const selected = subjects.find((subject) => subject.id === selectedId) ?? null;
  const selectedStatus = selected ? subjectStatus(selected) : null;
  const selectedVisit = selected ? currentVisit(selected) : null;
  const selectedTimeline = selected ? timeline(selected) : [];
  const lastSeen = selected?.events.reduce((latest, event) => Math.max(latest, number(event.occurred_at)), 0) ?? 0;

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

      <section className="attendance-summary">
        <div><span>Inside now</span><strong>{inside}</strong></div>
        <div><span>Identified</span><strong>{known}</strong></div>
        <div><span>Unidentified</span><strong>{unknown}</strong></div>
        <div className={uncertain ? "attention" : ""}><span>Needs review</span><strong>{uncertain}</strong></div>
      </section>

      <div className="attendance-workspace">
        <aside className="attendance-browser">
          <div className="attendance-tools">
            <input type="search" placeholder="Find a person" value={search} onChange={(event) => setSearch(event.target.value)} />
            <Segmented<Filter>
              value={filter}
              onChange={setFilter}
              options={[
                { value: "all", label: "All" },
                { value: "inside", label: "Inside" },
                { value: "review", label: "Review" },
                { value: "unknown", label: "Unknown" },
              ]}
            />
          </div>
          <div className="attendance-list">
            {knownSubjects.length > 0 && <div className="list-section-label">Enrolled people</div>}
            {knownSubjects.map((subject) => (
              <button key={subject.id} className={`person-row ${selectedId === subject.id ? "selected" : ""}`} onClick={() => setSelectedId(subject.id)}>
                <span className="person-main"><strong>{subject.label}</strong><small>{subject.latestAt ? `Last seen ${clock(subject.latestAt)}` : "No attendance yet"}</small></span>
                <span className={`person-state state-${subject.state}`}>{subject.stateLabel}</span>
              </button>
            ))}
            {unknownSubjects.length > 0 && <div className="list-section-label unknown-label">Unidentified visits</div>}
            {unknownSubjects.map((subject) => (
              <button key={subject.id} className={`person-row ${selectedId === subject.id ? "selected" : ""}`} onClick={() => setSelectedId(subject.id)}>
                <span className="person-main"><strong>{subject.label}</strong><small>{subject.latestAt ? shortDateTime(subject.latestAt) : "No timestamp"}</small></span>
                <span className={`person-state state-${subject.state}`}>{subject.stateLabel}</span>
              </button>
            ))}
            {!visible.length && <div className="empty-state">No visits match this view.</div>}
          </div>
        </aside>

        <main className="attendance-detail">
          {!selected ? (
            <div className="empty-detail"><h2>Select a person or visit</h2><p>Their current state and timeline will appear here.</p></div>
          ) : (
            <>
              <header className="person-header">
                <div className="eyebrow">{selected.known ? "Enrolled person" : "Unidentified visit"}</div>
                <h2>{selected.label}</h2>
                {selectedStatus && <div className={`presence-callout ${selectedStatus.tone}`}><strong>{selectedStatus.title}</strong><p>{selectedStatus.detail}</p></div>}
              </header>

              <div className="person-metrics">
                <div><span>Current visit</span><strong>{selectedVisit?.value ?? "--"}</strong>{selectedVisit?.lowerBound && <small>lower bound from first inside sighting</small>}</div>
                <div><span>Last seen</span><strong>{lastSeen ? clock(lastSeen) : "--"}</strong><small>{lastSeen ? shortDateTime(lastSeen) : "No observation saved"}</small></div>
                <div><span>Confirmed visits</span><strong>{confirmedVisitCount(selected.events)}</strong><small>based on confirmed entries</small></div>
              </div>

              <section className="timeline-section">
                <div className="timeline-heading"><h3>Timeline</h3><span>{selectedTimeline.length} events</span></div>
                <div className="timeline">
                  {selectedTimeline.map(({ event, title, detail, duration }, index) => (
                    <div className="timeline-row" key={event.event_id ?? `${event.kind}-${event.occurred_at}-${index}`}>
                      <time>{clock(event.occurred_at)}</time>
                      <div className="timeline-marker" />
                      <div className="timeline-copy"><strong>{title}</strong><p>{detail}{duration ? ` / ${duration}` : ""}</p></div>
                    </div>
                  ))}
                  {!selectedTimeline.length && <div className="empty-state">No attendance observations have been saved for this person yet.</div>}
                </div>
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
