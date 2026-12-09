import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { apiGet } from "../api";
import { formatDayValue, monthValue } from "../components/MonthNavigator";
import { SiteCalendar } from "../components/SiteCalendar";
import {
  type AttendanceDayState,
  type AttendanceSubject,
  attendanceDayState,
  attendanceTimelineChildTitle,
  attendanceTimelineMoments,
  deriveAttendanceSubjects,
  eventsForDay,
} from "../lib/attendance";
import { clock, number, record } from "../lib/data";
import type { IdentityRole } from "../lib/identityRoles";
import { SITE_TIME_ZONE, siteDayKey, siteDayStartMs, siteDayWeekday } from "../lib/siteTime";
import { useRemoteQuery } from "../lib/useRemoteQuery";
import type {
  AttendanceEvent,
  AttendanceDayPayload,
  AttendanceCalendarPayload,
  AttendanceUnnamedEvent,
  AttendanceUnnamedPayload,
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
  status: AttendanceDayState["status"];
  statusLabel: string;
}

interface RecordingLink {
  sessionId: string;
  atSeconds: number;
}

interface UnnamedWave {
  id: string;
  startAt: number;
  endAt: number;
  events: AttendanceUnnamedEvent[];
}

interface UnnamedHour {
  hour: number;
  events: AttendanceUnnamedEvent[];
  waves: UnnamedWave[];
}

const UNNAMED_WAVE_GAP_SECONDS = 120;

function SelectionBar({ index }: { index: number }) {
  const ref = useRef<HTMLElement>(null);
  const previous = useRef(-1);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    if (index >= 0 && previous.current < 0) {
      element.style.transition = "none";
      element.style.transform = `translateY(calc(var(--row) * ${index}))`;
      void element.offsetHeight;
      element.style.transition = "";
      element.style.opacity = "1";
    } else {
      element.style.transform = `translateY(calc(var(--row) * ${Math.max(index, 0)}))`;
      element.style.opacity = index >= 0 ? "1" : "0";
    }
    previous.current = index;
  }, [index]);
  return <i ref={ref} className="sel" aria-hidden="true" style={{ opacity: 0 }} />;
}

function recordingLink(event: AttendanceEvent): RecordingLink | null {
  const sessionId = String(event.recording_session_id ?? "").trim();
  const atSeconds = event.recording_at_seconds == null ? NaN : Number(event.recording_at_seconds);
  if (!sessionId || !Number.isFinite(atSeconds) || atSeconds < 0) return null;
  return { sessionId, atSeconds };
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

function hourLabel(hour: number): string {
  if (hour === 0) return "12 AM";
  if (hour < 12) return `${hour} AM`;
  if (hour === 12) return "12 PM";
  return `${hour - 12} PM`;
}

function crossingCount(count: number): string {
  return `${count} ${count === 1 ? "crossing" : "crossings"}`;
}

function clockSeconds(epoch: number): string {
  if (!Number.isFinite(epoch) || epoch <= 0) return "";
  return new Intl.DateTimeFormat(undefined, {
    timeZone: SITE_TIME_ZONE,
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(epoch * 1000));
}

function waveLabel(startAt: number, endAt: number): string {
  const start = clock(startAt);
  const end = clock(endAt);
  if (!end || start === end) return start;
  const startParts = start.split(" ");
  const endParts = end.split(" ");
  if (startParts.length === 2 && endParts.length === 2 && startParts[1] === endParts[1]) {
    return `${startParts[0]} - ${end}`;
  }
  return `${start} - ${end}`;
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
  const initialMonth = monthValue(siteDayKey(Date.now() / 1000));
  const [mode, setMode] = useState<"students" | "unnamed">("students");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedDay, setSelectedDay] = useState(() => siteDayKey(Date.now() / 1000));
  const [selectedMonth, setSelectedMonth] = useState(initialMonth);
  const [expandedTimelineMoment, setExpandedTimelineMoment] = useState<string | null>(null);
  const [selectedUnnamedHour, setSelectedUnnamedHour] = useState<number | null>(null);
  const [selectedUnnamedWave, setSelectedUnnamedWave] = useState<string | null>(null);
  const treeRef = useRef<HTMLDivElement>(null);
  const slotRefs = useRef<Array<HTMLDivElement | null>>([]);
  const [linkPaths, setLinkPaths] = useState<[string | null, string | null]>([null, null]);
  const dayCache = useRef(new Map<string, AttendanceDayPayload>());
  const calendarCache = useRef(new Map<string, AttendanceCalendarPayload>());
  const unnamedCache = useRef(new Map<string, AttendanceUnnamedPayload>());
  const fetchDay = useCallback(async (path: string): Promise<AttendanceDayPayload> => {
    const cached = dayCache.current.get(path);
    const query = cached?.revision
      ? `${path}&revision=${encodeURIComponent(cached.revision)}`
      : path;
    try {
      const payload = await apiGet<AttendanceDayPayload>(query);
      if (payload.available === false) throw new Error(payload.error || "Attendance data is unavailable");
      if (payload.unchanged && cached) {
        const merged = { ...cached, ...payload, unchanged: false };
        dayCache.current.set(path, merged);
        return merged;
      }
      const expected = new URL(path, window.location.origin).searchParams.get("date");
      if (expected && payload.date !== expected) {
        throw new Error(`Attendance day mismatch: requested ${expected}, received ${payload.date || "unknown"}`);
      }
      dayCache.current.set(path, payload);
      return payload;
    } catch (error) {
      const state = attendanceError(error);
      if (state.hidden) {
        return {
          available: false,
          date: "",
          journal_available: false,
          journal_complete: false,
          recording_available: false,
          events: [],
        };
      }
      throw new Error(state.message);
    }
  }, []);
  const fetchCalendar = useCallback(async (path: string): Promise<AttendanceCalendarPayload> => {
    const cached = calendarCache.current.get(path);
    const query = cached?.revision
      ? `${path}&revision=${encodeURIComponent(cached.revision)}`
      : path;
    const payload = await apiGet<AttendanceCalendarPayload>(query);
    if (payload.available === false) throw new Error(payload.error || "Calendar is unavailable");
    if (payload.unchanged && cached) {
      const merged = { ...cached, ...payload, unchanged: false };
      calendarCache.current.set(path, merged);
      return merged;
    }
    calendarCache.current.set(path, payload);
    return payload;
  }, []);
  const fetchUnnamed = useCallback(async (path: string) => {
    const cached = unnamedCache.current.get(path);
    const query = cached?.revision
      ? `${path}&revision=${encodeURIComponent(cached.revision)}`
      : path;
    const next = await apiGet<AttendanceUnnamedPayload>(query);
    if (next.available === false) throw new Error(next.error || "Unnamed activity is unavailable");
    if (next.unchanged && cached) {
      const merged = { ...cached, ...next, unchanged: false };
      unnamedCache.current.set(path, merged);
      return merged;
    }
    unnamedCache.current.set(path, next);
    return next;
  }, []);
  const day = useRemoteQuery(
    `/api/v1/attendance?date=${encodeURIComponent(selectedDay)}`, fetchDay,
    { active, intervalMs: selectedDay === siteDayKey(Date.now() / 1000) ? 5000 : 30000, cacheSize: 6 },
  );
  const calendar = useRemoteQuery(
    `/api/v1/attendance/calendar?month=${selectedMonth}`, fetchCalendar,
    { active, intervalMs: 30000, cacheSize: 6 },
  );
  const unnamed = useRemoteQuery(
    `/api/v1/attendance/unnamed?date=${encodeURIComponent(selectedDay)}`,
    fetchUnnamed,
    {
      active: active && mode === "unnamed",
      intervalMs: selectedDay === siteDayKey(Date.now() / 1000) ? 5000 : 30000,
      cacheSize: 6,
    },
  );
  const historySupported = day.data
    ? day.data.journal_available !== false && day.data.journal_complete !== false
    : day.error ? false : null;
  const recordingEvidenceAvailable = day.data ? day.data.recording_available !== false : day.error ? false : null;
  const overviewDays = useMemo(() => (calendar.data?.days ?? []).filter((day) => day.date.startsWith(selectedMonth)), [calendar.data, selectedMonth]);
  const events = useMemo(() => day.data?.events ?? [], [day.data?.events]);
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
    setSelectedUnnamedHour(null);
    setSelectedUnnamedWave(null);
  }, [selectedDay, selectedId]);

  const today = siteDayKey(Date.now() / 1000);
  const dayLoading = day.loading;
  const calendarLoading = calendar.loading;
  const dayEvidenceAvailable = !(historySupported === false && recordingEvidenceAvailable === false);
  const rosterRows = useMemo<AttendanceRosterRow[]>(() => subjects.map((subject) => {
    const dayEvents = eventsForDay(subject.events, selectedDay);
    const observations = dayEvents.filter((event) => (
      event.kind === "entered" || event.kind === "seen_inside"
      || event.kind === "exited" || event.kind === "seen_outside"
    ));
    const dayState = attendanceDayState(subject, dayEvents, selectedDay === today, dayEvidenceAvailable);
    const firstSeenAt = observations.length ? number(observations[0].occurred_at) : 0;
    const lastSeenAt = observations.length ? number(observations[observations.length - 1].occurred_at) : 0;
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
  const movement = day.data?.movement_summary;
  const entries = movement ? number(movement.entries) : rosterRows.reduce((sum, row) => sum + row.entries, 0);
  const exits = movement ? number(movement.exits) : rosterRows.reduce((sum, row) => sum + row.exits, 0);
  const reviewEvents = day.data?.review_events ?? [];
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
    for (const event of events) {
      if (event.kind !== "entered" && event.kind !== "exited") continue;
      const label = String(event.identity_label ?? "").trim();
      if (!label) continue;
      add(siteDayKey(number(event.occurred_at)), label);
    }
    return new Map([...labelsByDay].map(([day, labels]) => [day, labels.size]));
  }, [events, overviewDays, selectedMonth, studentLabels]);

  const changeSelectedDay = (nextDay: string) => {
    if (!nextDay || nextDay > today) return;
    setSelectedDay(nextDay);
    const nextMonth = monthValue(nextDay);
    if (nextMonth !== selectedMonth) setSelectedMonth(nextMonth);
  };

  const changeMonth = (nextMonth: string) => {
    setSelectedMonth(nextMonth);
  };

  useEffect(() => {
    if (selectedDay.startsWith(selectedMonth)) return;
    // The new month's compact calendar loads before we choose a day. Using
    // the previous month's cells here would always fall back to the first.
    if (calendar.data?.month !== selectedMonth && !calendar.error) return;
    const days = calendar.data?.month === selectedMonth ? calendar.data.days : [];
    const activeDays = days.filter((entry) => entry.date.startsWith(selectedMonth)
      && entry.date <= today && entry.labels.length > 0);
    const studentDays = activeDays.filter((entry) => entry.labels.some((label) => studentLabels.has(label)));
    const latest = (studentDays.length ? studentDays : activeDays).map((entry) => entry.date).sort().at(-1);
    setSelectedDay(selectedMonth === monthValue(today) ? today : latest ?? `${selectedMonth}-01`);
  }, [calendar.data, calendar.error, selectedDay, selectedMonth, studentLabels, today]);

  const dataError = day.error || calendar.error;
  const unnamedEvents = useMemo(
    () => unnamed.data?.events ?? [],
    [unnamed.data?.events],
  );
  const unnamedHours = useMemo<UnnamedHour[]>(() => {
    const dayStartMs = siteDayStartMs(selectedDay);
    if (dayStartMs == null) return [];
    const dayStart = dayStartMs / 1000;
    const groups: UnnamedHour[] = [];
    for (let hour = 0; hour < 24; hour += 1) {
      const hourStart = dayStart + hour * 3600;
      const hourEnd = hourStart + 3600;
      const events = unnamedEvents.filter((event) => (
        event.occurred_at >= hourStart && event.occurred_at < hourEnd
      ));
      if (!events.length) continue;
      const waves: UnnamedWave[] = [];
      for (const event of events) {
        const current = waves.at(-1);
        if (current && event.occurred_at - current.endAt <= UNNAMED_WAVE_GAP_SECONDS) {
          current.events.push(event);
          current.endAt = event.occurred_at;
        } else {
          waves.push({
            id: `${hour}:${waves.length}:${event.event_id}`,
            startAt: event.occurred_at,
            endAt: event.occurred_at,
            events: [event],
          });
        }
      }
      groups.push({ hour, events, waves });
    }
    return groups;
  }, [selectedDay, unnamedEvents]);
  const activeUnnamedHour = unnamedHours.find((group) => group.hour === selectedUnnamedHour) ?? null;
  const activeUnnamedWave = activeUnnamedHour?.waves.find((wave) => wave.id === selectedUnnamedWave) ?? null;

  const openUnnamedEvent = (event: AttendanceUnnamedEvent) => {
    onOpenRecording?.(
      "",
      event.occurred_at,
      {
        sessionId: event.session_id,
        atSeconds: event.recording_at_seconds,
      },
    );
  };

  const selectedMoment = selectedTimeline.find((moment) => moment.id === expandedTimelineMoment) ?? null;
  const selectedChildren = selectedMoment?.events.slice(1) ?? [];
  const primarySelectionIndex = mode === "students"
    ? visibleRows.findIndex((row) => row.subject.id === selectedId)
    : unnamedHours.findIndex((group) => group.hour === selectedUnnamedHour);
  const secondarySelectionIndex = mode === "students"
    ? selectedTimeline.findIndex((moment) => moment.id === expandedTimelineMoment)
    : activeUnnamedHour?.waves.findIndex((wave) => wave.id === selectedUnnamedWave) ?? -1;
  const presencePercent = (epoch: number) => {
    if (!epoch) return 0;
    const parts = new Intl.DateTimeFormat("en-GB", {
      timeZone: SITE_TIME_ZONE,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hourCycle: "h23",
    }).formatToParts(new Date(epoch * 1000));
    const values = Object.fromEntries(parts.map((part) => [part.type, part.value]));
    const seconds = Number(values.hour) * 3600 + Number(values.minute) * 60 + Number(values.second);
    return Math.max(0, Math.min(100, (seconds - 8 * 3600) / (10 * 3600) * 100));
  };

  useLayoutEffect(() => {
    const tree = treeRef.current;
    if (!tree) return;
    const draw = () => {
      const treeRect = tree.getBoundingClientRect();
      const pathFor = (level: 0 | 1): string | null => {
        const source = slotRefs.current[level]?.querySelector<HTMLElement>(".card");
        const target = slotRefs.current[level + 1]?.querySelector<HTMLElement>(".card");
        const selectedRow = source?.querySelector<HTMLElement>('.item[aria-pressed="true"]');
        const children = target ? [...target.querySelectorAll<HTMLElement>(".item")] : [];
        if (!source || !target || !selectedRow || !children.length) return null;
        const sourceRect = source.getBoundingClientRect();
        const targetRect = target.getBoundingClientRect();
        const rowMid = (row: HTMLElement) => {
          const rect = row.getBoundingClientRect();
          return rect.top - treeRect.top + rect.height / 2;
        };
        const x1 = sourceRect.right - treeRect.left;
        const x2 = targetRect.left - treeRect.left;
        const xm = Math.round((x1 + x2) / 2);
        const y1 = rowMid(selectedRow);
        const ys = children.map(rowMid);
        const low = Math.min(y1, ...ys);
        const high = Math.max(y1, ...ys);
        return `M${x1} ${y1}H${xm}M${xm} ${low}V${high}${ys.map((y) => `M${xm} ${y}H${x2}`).join("")}`;
      };
      setLinkPaths([pathFor(0), pathFor(1)]);
    };

    draw();
    const frame = window.requestAnimationFrame(draw);
    window.addEventListener("resize", draw);
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(draw);
    if (observer) {
      observer.observe(tree);
      slotRefs.current.forEach((slot) => { if (slot) observer.observe(slot); });
    }
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", draw);
      observer?.disconnect();
    };
  }, [
    activeUnnamedWave?.events.length,
    activeUnnamedHour?.waves.length,
    expandedTimelineMoment,
    mode,
    selectedId,
    selectedMoment?.events.length,
    selectedTimeline.length,
    selectedUnnamedWave,
    selectedUnnamedHour,
    visibleRows.length,
  ]);

  return (
    <div className="att attendance-view">
      <SiteCalendar
        month={selectedMonth}
        selectedDay={selectedDay}
        onMonthChange={changeMonth}
        onDayChange={changeSelectedDay}
        loading={calendarLoading}
        ariaLabel="Student activity calendar"
        meta={<span title={dataError ?? undefined}>{siteDayWeekday(selectedDay)} · {formatDayValue(selectedDay)} · {dayLoading ? "checking…" : dayEvidenceAvailable ? `${presentCount} of ${subjects.length} attended · ${entries} in · ${exits} out` : "evidence unavailable"}</span>}
        cell={(cellDay) => {
          const count = cellDay === selectedDay && !dayLoading ? presentCount : monthStudentCounts.get(cellDay) ?? 0;
          const ratio = subjects.length ? count / subjects.length : 0;
          return {
            tone: count > 0 ? (ratio >= .75 ? "tone-2" : "tone-1") : "",
            aria: `${count} of ${subjects.length} students with confirmed passage`,
            content: <em className={count ? "" : "is-zero"}>{calendarLoading ? "…" : count}<small>/{subjects.length}</small></em>,
          };
        }}
      />

      <div className="tree" ref={treeRef}>
        <div className="slot" ref={(element) => { slotRefs.current[0] = element; }}>
          <section className="card">
            <header className="card-h">
              <div className="seg" role="group">
                <button type="button" aria-pressed={mode === "students"} onClick={() => setMode("students")}>Students</button>
                <button
                  type="button"
                  aria-pressed={mode === "unnamed"}
                  title="Confirmed Passage crossings without a student identity"
                  onClick={() => {
                    setMode("unnamed");
                    setSelectedUnnamedHour(null);
                    setSelectedUnnamedWave(null);
                  }}
                >
                  Unnamed
                </button>
              </div>
            </header>
            <div className="list">
              <SelectionBar index={primarySelectionIndex} />
              {mode === "students" ? visibleRows.map((row) => {
                const first = presencePercent(row.firstSeenAt);
                const last = presencePercent(row.lastSeenAt);
                return (
                  <button
                    className="item"
                    type="button"
                    key={row.subject.id}
                    aria-pressed={selectedId === row.subject.id}
                    disabled={dayLoading || !row.events.some((event) => number(event.occurred_at) > 0)}
                    onClick={() => setSelectedId((current) => current === row.subject.id ? null : row.subject.id)}
                  >
                    <b>{row.subject.label}</b>
                    <span className="presence" title={row.firstSeenAt ? `${clock(row.firstSeenAt)} – ${clock(row.lastSeenAt)}` : "No accepted sighting"}>
                      {row.firstSeenAt ? <i className="span" style={{ left: `${first}%`, width: `${Math.max(.5, last - first)}%` }} /> : null}
                      {row.events.filter((event) => number(event.occurred_at) > 0).map((event, index) => <i className="tick" key={event.event_id ?? index} style={{ left: `${presencePercent(number(event.occurred_at))}%` }} />)}
                    </span>
                  </button>
                );
              }) : unnamedHours.map((group) => {
                const max = Math.max(1, ...unnamedHours.map((item) => item.events.length));
                return (
                  <button
                    className="item"
                    type="button"
                    key={group.hour}
                    aria-pressed={selectedUnnamedHour === group.hour}
                    onClick={() => {
                      setSelectedUnnamedHour(group.hour);
                      setSelectedUnnamedWave(group.waves.length === 1 ? group.waves[0].id : null);
                      if (group.events[0]) openUnnamedEvent(group.events[0]);
                    }}
                  >
                    <b>{hourLabel(group.hour)}</b>
                    <span className="presence" aria-hidden="true">
                      <i className="span" style={{ left: 0, width: `${group.events.length / max * 100}%` }} />
                    </span>
                    <span className="mono muted">{group.events.length}</span>
                  </button>
                );
              })}
              {mode === "students" && !subjects.length ? <div className="empty">No students assigned</div> : null}
              {mode === "unnamed" && unnamed.loading ? <div className="empty">Loading unnamed passages...</div> : null}
              {mode === "unnamed" && unnamed.error ? <div className="empty">{unnamed.error}</div> : null}
              {mode === "unnamed" && !unnamed.loading && !unnamed.error && !unnamedHours.length ? <div className="empty">No unnamed Passage crossings saved for this day.</div> : null}
            </div>
          </section>
        </div>

        <div
          className="slot is-in"
          key={`attendance-middle-${mode}-${selectedId ?? selectedUnnamedHour ?? "none"}`}
          ref={(element) => { slotRefs.current[1] = element; }}
        >
          {mode === "students" && selected && selectedRow ? (
            <section className="card">
              <header className="card-h"><b>{selected.label}</b><span className="card-m">{selectedTimeline.length} moments · {selectedRow.statusLabel}</span></header>
              <div className="list">
                <SelectionBar index={secondarySelectionIndex} />
                {selectedTimeline.map((moment) => {
                  const link = recordingLink(moment.event);
                  const occurredAt = number(moment.event.occurred_at);
                  const canOpen = occurredAt > 0 && (Boolean(link) || recordingEvidenceAvailable !== false);
                  const selectedMomentId = expandedTimelineMoment === moment.id;
                  return (
                    <button
                      className="item"
                      type="button"
                      key={moment.id}
                      aria-pressed={selectedMomentId}
                      onClick={() => {
                        setExpandedTimelineMoment(moment.id);
                        if (canOpen) void onOpenRecording?.(selected.label, occurredAt, link ?? undefined);
                      }}
                      title={canOpen ? "Open exact retained evidence" : "Recording evidence is unavailable"}
                    >
                      <span className="mono">{clock(moment.startAt)}</span>
                      <span className="where"><i className={`dot ${moment.side === "outside" ? "dot--muted" : ""}`} />{moment.side === "inside" ? "Inside" : moment.side === "outside" ? "Outside" : "Doorway"}</span>
                      {moment.events.length > 1 ? <i className="count">×{moment.events.length}</i> : null}
                    </button>
                  );
                })}
                {!selectedTimeline.length ? <div className="empty">{dayEvidenceAvailable ? "No accepted evidence" : "Saved evidence unavailable"}</div> : null}
              </div>
            </section>
          ) : mode === "unnamed" && activeUnnamedHour ? (
            <section className="card">
              <header className="card-h">
                <b>{hourLabel(activeUnnamedHour.hour)}</b>
                <span className="card-m">{crossingCount(activeUnnamedHour.events.length)}</span>
              </header>
              <div className="list">
                <SelectionBar index={secondarySelectionIndex} />
                {activeUnnamedHour.waves.map((wave) => {
                  const max = Math.max(1, ...activeUnnamedHour.waves.map((item) => item.events.length));
                  return (
                    <button
                      className="item"
                      type="button"
                      key={wave.id}
                      aria-pressed={selectedUnnamedWave === wave.id}
                      onClick={() => {
                        setSelectedUnnamedWave(wave.id);
                        if (wave.events[0]) openUnnamedEvent(wave.events[0]);
                      }}
                    >
                      <span className="mono">{waveLabel(wave.startAt, wave.endAt)}</span>
                      <span className="presence" aria-hidden="true">
                        <i className="span" style={{ left: 0, width: `${wave.events.length / max * 100}%` }} />
                      </span>
                      <span className="mono muted">{wave.events.length}</span>
                    </button>
                  );
                })}
              </div>
            </section>
          ) : null}
        </div>

        <div
          className="slot is-in"
          key={`attendance-detail-${mode}-${expandedTimelineMoment ?? selectedUnnamedWave ?? "none"}`}
          ref={(element) => { slotRefs.current[2] = element; }}
        >
          {mode === "students" && selectedMoment ? (
            <section className="card">
              <header className="card-h"><b>{selectedMoment.title}</b><span className="card-m">{clock(selectedMoment.startAt)}</span></header>
              <div className="list">
                {selectedMoment.events.map((event, index) => {
                  const link = recordingLink(event);
                  const occurredAt = number(event.occurred_at);
                  const canOpen = occurredAt > 0 && (Boolean(link) || recordingEvidenceAvailable !== false);
                  const title = index === 0 ? selectedMoment.title : attendanceTimelineChildTitle(event, selectedMoment.events[index - 1]);
                  const camera = String(event.camera_role ?? "").toLowerCase().includes("inside") || event.kind === "seen_inside" || event.kind === "entered" ? "A" : "B";
                  return (
                    <button
                      className="item"
                      type="button"
                      key={event.event_id ?? `${event.kind}-${event.occurred_at}-${index}`}
                      disabled={!canOpen}
                      onClick={() => canOpen && selected && void onOpenRecording?.(selected.label, occurredAt, link ?? undefined)}
                      title={canOpen ? "Open exact retained evidence" : "Recording evidence is unavailable"}
                    >
                      <span className="mono">{clock(event.occurred_at)}</span>
                      <b>{title}</b>
                      <span className="muted">Cam {camera}</span>
                    </button>
                  );
                })}
                {!selectedChildren.length && selectedMoment.events.length === 1 ? <div className="empty">One accepted observation</div> : null}
              </div>
            </section>
          ) : mode === "unnamed" && activeUnnamedHour && activeUnnamedWave ? (
            <section className="card">
              <header className="card-h">
                <b>{waveLabel(activeUnnamedWave.startAt, activeUnnamedWave.endAt)}</b>
                <span className="card-m">{crossingCount(activeUnnamedWave.events.length)}</span>
              </header>
              <div className="list">
                {activeUnnamedWave.events.map((event) => (
                  <button
                    className="item"
                    type="button"
                    key={event.event_id}
                    onClick={() => openUnnamedEvent(event)}
                    title="Open this unnamed Passage crossing"
                  >
                    <span className="mono">{clockSeconds(event.occurred_at)}</span>
                    <span className="where">
                      <i className={`dot ${event.direction === "exit" ? "dot--muted" : ""}`} />
                      {event.direction === "entry" ? "Entry" : "Exit"}
                    </span>
                    <span className="mono muted">{typeof event.confidence === "number" ? `${Math.round(event.confidence * 100)}%` : ""}</span>
                  </button>
                ))}
              </div>
            </section>
          ) : null}
        </div>

        <svg className="links" aria-hidden="true">
          {linkPaths.map((path, index) => (
            <g key={index} style={{ opacity: path ? 1 : 0 }}>
              {path ? <path key={path} className="is-new" pathLength={1} d={path} /> : null}
            </g>
          ))}
        </svg>
      </div>

      {mode === "students" && reviewCount ? (
        <div className="tree-note">
          <span>{reviewCount} crossing{reviewCount === 1 ? "" : "s"} need review.</span>
          {reviewEvents.length ? (
            <div className="tree-note-links">
            {reviewEvents.map((event) => {
              const occurredAt = number(event.occurred_at);
              const sessionId = String(event.session_id || "").trim();
              const atSeconds = event.at_seconds == null ? NaN : Number(event.at_seconds);
              const link = sessionId && Number.isFinite(atSeconds) && atSeconds >= 0 ? { sessionId, atSeconds } : null;
              return occurredAt > 0 && (link || recordingEvidenceAvailable !== false)
                ? <button className="text-button" type="button" key={event.event_id || occurredAt} onClick={() => onOpenRecording?.("", occurredAt, link ?? undefined)}>Open {clock(occurredAt)}</button>
                : null;
            })}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
