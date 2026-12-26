import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { AttendanceHistory, duration, periodDates, type Period } from "./AttendanceHistory";
import { CustomPeriod } from "./AttendanceRange";
import { DayRecord, dayRoster } from "./AttendanceDay";
import { AttendanceRoster, RegisterBack } from "./AttendanceRoster";
import { SiteCalendar } from "../components/SiteCalendar";
import { formatDayValue } from "../components/MonthNavigator";
import {
  attendanceDayState,
  attendanceEvidenceNotice,
  attendanceEventTitle,
  attendanceEvidenceGroups,
  unnamedActivity,
  attendanceTimelineMoments,
  deriveAttendanceSubjects,
  eventsForDay,
} from "../lib/attendance";
import { siteDayValue } from "../lib/siteTime";
import type { AttendanceCalendarPayload, AttendanceDayPayload, AttendanceEvent, AttendanceUnnamedPayload, StudentDay } from "../types";
import { clock, Icon, RollProgress, roster, shortDate, type Status, useSnapshot } from "../common";

export type Moment = {
  at: number;
  direction?: string;
  person?: string;
  session?: string | null;
  seconds?: number | null;
};
export function useDay(date: string, active: boolean, status: Status, interval = 15000) {
  const namedPath = "/api/v1/attendance?date=";
  const unknownPath = "/api/v1/attendance/unnamed?date=";
  const named = useSnapshot<AttendanceDayPayload>(namedPath + date, active, interval);
  const unknown = useSnapshot<AttendanceUnnamedPayload>(unknownPath + date, active, interval);
  const students = new Set(
    roster(status)
      .filter((p) => p.roles.includes("student"))
      .map((p) => p.label),
  );
  const data = named.data?.date === date && !named.error ? named.data : undefined;
  const evidence = data && (data.journal_available || data.recording_available);
  const events = useMemo(() => eventsForDay(data?.events ?? [], date), [data, date]);
  const today = date === siteDayValue();
  const rows = students.size ? deriveAttendanceSubjects(events, today ? status : null, students)
    .filter((s) => students.has(s.label))
    .map((s) => ({
      ...s,
      stay: s.events.reduce((total, event) => total + (event.visit_seconds ?? 0), 0),
      ...attendanceDayState(s, s.events, today, !!evidence),
    })) : [];
  const rosterReady = Array.isArray(status?.enrollment?.identity_states);
  const count = evidence && rosterReady ? rows.filter((s) => s.seen).length : undefined;
  const crossings =
    unknown.data?.date === date && unknown.data.available !== false && !unknown.error && data?.recording_available !== false
      ? unknown.data.events
      : undefined;
  const activity = useMemo(() => {
    if (!data?.recording_available || !crossings) return;
    const result: Moment[] = crossings.map((e) => ({
      at: e.occurred_at,
      direction: e.direction,
      session: e.session_id,
      seconds: e.recording_at_seconds,
    }));
    for (const e of data.events ?? []) {
      if ((e.kind === "entered" || e.kind === "exited") && e.occurred_at)
        result.push({
          at: e.occurred_at,
          direction: e.kind === "entered" ? "entry" : "exit",
          session: e.recording_session_id,
          seconds: e.recording_at_seconds,
        });
    }
    return result.sort((a, b) => a.at - b.at);
  }, [data, crossings]);
  return {
    warm(target: string) {
      named.warm(namedPath + target);
      unknown.warm(unknownPath + target);
    },
    rows,
    students,
    rosterReady,
    date,
    count,
    crossings,
    activity,
    movement: data?.recording_available ? data.movement_summary : undefined,
    namedLoading: named.loading,
    unnamedLoading: unknown.loading,
    loading: named.loading || unknown.loading,
    notice:
      named.error ||
      unknown.error ||
      (data && attendanceEvidenceNotice(data.journal_available, data.recording_available)) ||
      (data?.journal_complete === false ? "Partial day. Some crossings and time in the room may be missing." : null),
  };
}

export type Day = ReturnType<typeof useDay>;
type Row = { id: string; label: string; detail: string; play?: Moment; count?: number; seen?: boolean; expanded?: boolean; child?: boolean };

const formatTime = (at = 0) => clock.format(at * 1000);
const timeRange = (first: number, last: number) =>
  first === last ? formatTime(first) : formatTime(first) + "–" + formatTime(last);

function evidenceRows(events: AttendanceEvent[], person: string, expanded: string): Row[] {
  const rows: Row[] = [];
  for (const group of attendanceEvidenceGroups(events)) {
    const first = group[0];
    if (group.length > 1) {
      const id = "group:" + (first.event_id ?? first.occurred_at);
      rows.push({
        id,
        label: timeRange(first.occurred_at!, group.at(-1)!.occurred_at!),
        detail: attendanceEventTitle(first.kind) + " · " + group.length + " times",
        expanded: expanded === id,
      });
      if (expanded !== id) continue;
    }
    for (const e of group) {
      const source = e.historical_source?.startsWith("recording") ? "Recording" : "Journal";
      rows.push({
        id: e.event_id ?? String(rows.length),
        label: formatTime(e.occurred_at),
        detail: group.length > 1 ? source : attendanceEventTitle(e.kind) +
          (e.visit_seconds ? " · " + duration(e.visit_seconds) : ""),
        child: group.length > 1,
        play: {
          at: e.occurred_at!,
          session: e.recording_session_id,
          seconds: e.recording_at_seconds,
          person,
        },
      });
    }
  }
  return rows;
}

function PhoneTrail({
  day,
  unnamed,
  open,
  matches,
  filter,
  student,
  pick,
  focused,
}: {
  focused?: boolean;
  student: string;
  pick: (label: string) => void;
  day: Day;
  unnamed: boolean;
  open: (m: Moment) => void;
  matches: Set<string>;
  filter: string;
}) {
  const [hour, setHour] = useState("");
  const first = unnamed ? hour : student ? "known:" + student : "";
  function selectRoot(row?: Row) {
    if (unnamed) setHour(row?.id ?? "");
    else pick(row?.label ?? "");
  }
  const [playing, setPlaying] = useState("");
  const [expanded, setExpanded] = useState("");
  // Reveal only the detail the viewer opened, never move their list on a poll.
  const reveal = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    reveal.current?.scrollIntoView?.({ block: "nearest" });
    reveal.current = null;
  }, [first, expanded]);
  useLayoutEffect(() => {
    setHour("");
    setPlaying("");
    setExpanded("");
  }, [day.date]);
  const people = day.rows.filter(
    (row) =>
      (!focused || row.label === student) &&
      matches.has(row.label) &&
      (filter === "all" || (filter === "confirmed" ? row.seen : !row.seen)),
  );
  const groups = new Map<string, NonNullable<Day["crossings"]>>();
  if (unnamed)
    for (const event of day.crossings ?? []) {
      const key = clock.format(event.occurred_at * 1000).slice(0, 2) + ":00";
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(event);
    }
  const roots: (Row & { hasActivity: boolean })[] = unnamed
    ? Array.from(groups, ([id, entries]) => ({ id, label: id, detail: "", count: entries.length, hasActivity: true }))
    : people.map((s) => ({
        id: s.id,
        label: s.label,
        seen: s.seen,
        hasActivity: s.events.length > 0,
        detail: s.stay ? duration(s.stay) + (s.insideNow ? " · Inside" : "")
          : s.insideNow ? "Inside"
          : s.review
            ? "Review"
            : s.status === "sighting"
              ? "Sighting"
              : s.status === "unavailable" && !day.namedLoading
                ? "Unknown"
                : "",
      }));
  const focus = roots.find((r) => r.id === first) ?? roots[0];
  const person = people.find((r) => r.id === focus?.id);
  const moments = attendanceTimelineMoments(person?.events ?? []);
  const bursts = unnamedActivity(groups.get(focus?.id) ?? []);
  const sections = unnamed
    ? bursts.map((group) => {
        const first = group[0];
        const entry = first.direction === "entry";
        const noun = group.length === 1 ? (entry ? "Entry" : "Exit") : (entry ? "Entries" : "Exits");
        return {
          id: first.event_id,
          label: noun + " · " + group.length,
          detail: timeRange(first.occurred_at, group.at(-1)!.occurred_at),
          heading: group.length > 1,
        };
      })
    : moments.map((m) => {
        const manual = m.event.certainty === "manual" || m.event.historical_source === "recording_manual";
        return {
          id: m.id,
          label: m.title + (m.event.visit_seconds ? " · " + duration(m.event.visit_seconds) : ""),
          detail: formatTime(m.transitionAt ?? m.event.occurred_at) +
            (m.transitionAt ? " · Unconfirmed" : manual ? " · Manual" : ""),
          heading: m.events.length > 1 || manual,
        };
      });
  function footage(index: number): Row[] {
    return unnamed
      ? bursts[index].map((e) => ({
          id: e.event_id,
          label: formatTime(e.occurred_at),
          detail: e.direction === "entry" ? "Entry" : "Exit",
          play: { at: e.occurred_at, session: e.session_id, seconds: e.recording_at_seconds },
        }))
      : evidenceRows(moments[index].events, person!.label, expanded);
  }
  function selectEvidence(item: Row, key = item.id) {
    if (item.expanded !== undefined) setExpanded(item.expanded ? "" : item.id);
    else if (item.play) {
      setPlaying(key);
      open(item.play);
    }
  }
  const empty = (unnamed ? day.unnamedLoading : day.namedLoading)
    ? "Checking…"
    : unnamed
      ? day.crossings
        ? "No unnamed crossings"
        : "Unavailable"
      : "No matching students";
  return (
    <section className="phone-trail" aria-label={unnamed ? "By hour" : "Students"}>
      {!roots.length && <p>{empty}</p>}
      {roots.map((row) => {
        const rowOpen = row.id === first;
        const canOpen = row.hasActivity;
        const detail = unnamed
          ? row.count + (row.count === 1 ? " crossing" : " crossings")
          : row.detail || (row.seen ? "Confirmed" : day.namedLoading ? "Checking." : day.notice ? "Unknown" : "No crossing");
        const label = (
          <>
            <span className="student-name" data-seen={row.seen}>{row.label}</span>
            <small>{detail}</small>
            {canOpen && !focused && <Icon name="down" size={16} />}
          </>
        );
        return (
          <div key={row.id}>
            {canOpen && !focused ? (
              <button className="person-row" aria-expanded={rowOpen} onClick={(event) => {
                if (!rowOpen) reveal.current = event.currentTarget.parentElement;
                selectRoot(rowOpen ? undefined : row);
                setExpanded("");
                setPlaying("");
              }}>{label}</button>
            ) : <div className="person-row">{label}</div>}
            {canOpen && rowOpen && sections.map((group, index) => {
              const items = footage(index);
              return (
                <div key={group.id} className="moment">
                  {group.heading && <h3>{group.label} · {group.detail}</h3>}
                  {items.map((item) => {
                    const key = group.id + ":" + item.id;
                    return (
                      <button key={key} className={item.child ? "evidence-time" : undefined}
                        aria-pressed={item.play ? playing === key : undefined}
                        aria-expanded={item.expanded} onClick={(event) => {
                          if (item.expanded === false) reveal.current = event.currentTarget.parentElement;
                          selectEvidence(item, key);
                        }}>
                        <span>{item.detail}</span>
                        <time>{item.label}</time>
                        <Icon name={item.play ? "play" : "down"} size={15} />
                      </button>
                    );
                  })}
                </div>
              );
            })}
          </div>
        );
      })}
    </section>
  );
}

function DayCount({ value, loading }: { value?: number; loading: boolean }) {
  const text = value ?? (loading ? "…" : "—");
  return <span key={text} className="day-count change" aria-busy={loading}>{text}</span>;
}

const calendarStep = new Map([["ArrowLeft", -1], ["ArrowRight", 1], ["ArrowUp", -7], ["ArrowDown", 7]]);

export function Attendance({
  phone,
  day,
  selected,
  select,
  unnamed,
  setUnnamed,
  open,
  visible,
  rosterNotice,
  onReport,
}: {
  onReport?: (active: boolean) => void;
  phone?: boolean;
  day: Day;
  selected: string;
  select: (s: string) => void;
  unnamed: boolean;
  setUnnamed: (v: boolean) => void;
  open: (m: Moment) => void;
  visible: boolean;
  rosterNotice?: string;
}) {
  const [query, search] = useState("");
  const [student, pick] = useState("");
  const [period, setPeriod] = useState<"Day" | Period>("Day");
  const [range, setRange] = useState(() => periodDates("Month", selected, siteDayValue()));
  const [custom, setCustom] = useState<typeof range>();
  const [returnTo, setReturnTo] = useState<{ period: Period; filter: string; report: StudentDay }>();
  const dayMode = period === "Day";
  const [detail, showDetail] = useState(false);
  const [grid, showGrid] = useState(false);
  const [focus, setFocus] = useState("");
  const phoneDay = phone && dayMode && !!returnTo;
  const sheet = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    onReport?.(!!phone && !dayMode);
    return () => onReport?.(false);
  }, [dayMode, phone, onReport]);
  useLayoutEffect(() => {
    if (focus) return;
    if (!phone) {
      if ((detail || unnamed) && !sheet.current?.contains(document.activeElement)) {
        sheet.current?.querySelector<HTMLButtonElement>(".register-back")?.focus({ preventScroll: true });
      }
      return;
    }
    if (detail || !dayMode || phoneDay) {
      sheet.current?.closest(".workspace")?.scrollTo?.(0, 0);
      sheet.current?.querySelector<HTMLButtonElement>(".back-period")?.focus({ preventScroll: true });
    }
  }, [phone, detail, dayMode, phoneDay, period, focus, returnTo, unnamed]);
  const [filter, setFilter] = useState("all");
  const [finding, setFinding] = useState(false);
  const [expanded, expand] = useState(false);
  const [month, change] = useState(selected.slice(0, 7));
  const calendar = useSnapshot<AttendanceCalendarPayload>(
    "/api/v1/attendance/calendar?month=" + month,
    visible && dayMode && (!phone || expanded),
    30000,
  );
  const term = phone && dayMode && unnamed ? "" : query.trim().toLowerCase();
  const matches = term
    ? new Set([...day.students].filter((name) => name.toLowerCase().includes(term)))
    : day.students;
  const confirmed = term && day.count != null
    ? day.rows.filter((row) => row.seen && matches.has(row.label)).length
    : day.count;
  const rows = calendar.data?.days ?? [];
  const counts = new Map(
    rows.map((row) => [row.date, new Set(row.labels.filter((s) => matches.has(s))).size]),
  );
  const calendarRef = useRef<HTMLDivElement>(null);
  const focusDay = useRef("");
  useLayoutEffect(() => {
    if (!expanded || !focusDay.current) return;
    calendarRef.current?.querySelector<HTMLButtonElement>(`.cal-day[data-day="${focusDay.current}"]`)?.focus();
    focusDay.current = "";
  }, [expanded, month]);
  const intent = useRef(0);
  const cancelWarm = () => window.clearTimeout(intent.current);
  useEffect(() => cancelWarm, []);
  function anticipate(target: EventTarget) {
    cancelWarm();
    const button = (target as Element).closest<HTMLButtonElement>("button[data-day]");
    const date = button?.dataset.day;
    if (date && !button?.disabled && date !== selected)
      intent.current = window.setTimeout(() => {
        if (!document.hidden) day.warm(date);
      }, 150);
  }
  const today = siteDayValue();
  const shift = (amount: number) => new Date(Date.parse(selected) + amount * 86400000).toISOString().slice(0, 10);
  function choose(date: string) {
    cancelWarm();
    if (phone) pick("");
    setReturnTo(undefined);
    if (expanded) calendarRef.current?.querySelector<HTMLButtonElement>(".date-picker")?.focus();
    change(date.slice(0, 7));
    select(date);
    expand(false);
  }
  useEffect(() => {
    if (!expanded) return;
    const close = (event: Event) => {
      if (!calendarRef.current?.contains(event.target as Node)) expand(false);
    };
    const key = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        expand(false);
        calendarRef.current?.querySelector<HTMLButtonElement>(".date-picker")?.focus();
        return;
      }
      if (!(event.target instanceof HTMLButtonElement) || !event.target.matches(".cal-day")) return;
      const date = event.target.dataset.day;
      const delta = calendarStep.get(event.key);
      if (!date || !delta) return;
      event.preventDefault();
      const next = new Date(Date.parse(date) + delta * 86400000).toISOString().slice(0, 10);
      if (next > today) return;
      if (next.startsWith(month)) {
        calendarRef.current?.querySelector<HTMLButtonElement>(`.cal-day[data-day="${next}"]`)?.focus();
      } else {
        focusDay.current = next;
        change(next.slice(0, 7));
      }
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("focusin", close);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("focusin", close);
      document.removeEventListener("keydown", key);
    };
  }, [expanded, month, today]);
  useEffect(() => {
    if (!expanded) change(selected.slice(0, 7));
  }, [expanded, selected]);
  function cell(date: string) {
    if (!day.rosterReady) return { tone: "" as const, aria: "Student count unavailable", content: null };
    if (!phone && detail && student && !unnamed) {
      const attended = date === selected && !day.namedLoading
        ? day.rows.some((person) => person.label === student && person.seen)
        : rows.some((row) => row.date === date && row.labels.includes(student));
      return { tone: attended ? "tone-1" as const : "" as const,
        aria: student + (attended ? " attended" : " has no indexed crossing"),
        content: attended ? <i className="archive-mark" /> : null };
    }
    const indexed = counts.get(date);
    const n = date === selected ? confirmed ?? indexed : indexed;
    const activity = n === 0 && indexed != null && !term;
    return {
      tone: n ? ("tone-1" as const) : ("" as const),
      aria: n ? n + (n === 1 ? " student" : " students") : activity ? "Other saved activity" : "No indexed crossings",
      content: n ? (
        <em><Icon name="people" size={12} />{n}</em>
      ) : activity ? (
        <i className="archive-mark" title="Other saved activity" />
      ) : null,
    };
  }
  function changePeriod(value: "Day" | Period) {
    if (value === period) return;
    cancelWarm();
    expand(false);
    setFocus("");
    if (value !== "Day") {
      const anchor = dayMode || (selected >= range.start && selected <= range.end) ? selected : range.end;
      if (!phone && unnamed) showDetail(false);
      if (returnTo?.period !== value && (value !== "Custom" || dayMode))
        setRange(periodDates(value, anchor, today));
      setUnnamed(false);
      setFilter(returnTo?.period === value ? returnTo.filter : "all");
      if (phone && dayMode) showDetail(false);
    } else {
      if (phone && query) setFinding(true);
      if (!phone) {
        setFilter("all");
        if (selected < range.start || selected > range.end) select(range.end);
      }
      if (phone) showDetail(false);
    }
    setReturnTo(undefined);
    setPeriod(value);
  }
  function backToReport() {
    if (!returnTo) return;
    setFocus(selected);
    setFilter(returnTo.filter);
    setPeriod(returnTo.period);
    setReturnTo(undefined);
  }
  const reportBack = returnTo && <button className="back-period" onClick={backToReport}>
    <Icon name="down" />Back to {returnTo.period === "Custom" ? "range" : returnTo.period.toLowerCase()}
  </button>;
  const overview = !phone && dayMode ? dayRoster(day) : undefined;
  const roster = overview?.entries.filter((row) => matches.has(row.label)) ?? [];
  const record = overview?.summaries.find(({ person }) => person.label === student);
  const previous = !expanded && record && !record.person.events.length
    ? rows.filter((row) => row.date < selected && row.labels.includes(student)).at(-1)?.date : undefined;
  function pickStudent(label: string) {
    setFocus("");
    setUnnamed(false);
    pick(label);
    showDetail(true);
  }
  function closeStudent() {
    setFocus(unnamed ? "" : student);
    setUnnamed(false);
    setReturnTo(undefined);
    showDetail(false);
  }
  const inRecord = !phone && (detail || unnamed);
  const goBack = returnTo ? backToReport : closeStudent;
  const backLabel = returnTo ? "Back to " + (returnTo.period === "Custom" ? "range" : returnTo.period.toLowerCase()) : undefined;
  const dateControls = (
    <div className="date-summary">
      <div ref={calendarRef}>
        <button className="date-picker" aria-expanded={expanded} onClick={() => {
          if (!expanded) focusDay.current = selected;
          expand(!expanded);
        }}>
          <span>
            {phone && selected === today ? "Today · " + shortDate.format(new Date()) : formatDayValue(selected)}
          </span>
          <Icon name="down" size={15} />
        </button>
        {expanded && (
          <SiteCalendar
            month={month}
            selectedDay={selected}
            onMonthChange={change}
            onDayChange={choose}
            ariaLabel="Attendance calendar"
            loading={calendar.loading}
            meta={
              <button className="today-link" data-day={today} onClick={() => choose(today)}>
                Today
              </button>
            }
            cell={cell}
          >
            <div className="calendar-key">
              {inRecord && !unnamed ? <span><i className="archive-mark" />{student} attended</span> : <>
                <span><Icon name="people" size={14} />{term ? "Matching students" : "Students"}</span>
                {!term && <span><i className="archive-mark" />Other saved activity</span>}
              </>}
            </div>
            {calendar.error && <p role="alert">{calendar.error}</p>}
          </SiteCalendar>
        )}
      </div>
      <div className="week-arrows">
        <button aria-label="Previous day" data-day={shift(-1)} onClick={() => choose(shift(-1))}>
          <Icon name="down" />
        </button>
        <button
          aria-label="Next day" data-day={shift(1)}
          disabled={selected >= today}
          onClick={() => choose(shift(1))}
        >
          <Icon name="down" />
        </button>
      </div>
      {(!phone || (today !== selected && !expanded)) && <button className="today-link" disabled={today === selected} data-day={today} onClick={() => choose(today)}>
        Today
      </button>}
    </div>
  );
  return (
    <div className="sheet attendance" data-desktop={!phone} ref={sheet}
      onKeyDown={(e) => {
        if (inRecord && e.key === "Escape" && !expanded && !e.defaultPrevented &&
          !(e.target as Element).closest("select, input, .custom-dates")) goBack();
      }} onPointerOver={(e) => anticipate(e.target)}
      onFocus={(e) => anticipate(e.target)} onPointerLeave={cancelWarm} onBlur={cancelWarm}>
      <div className="attendance-scope">
        {phoneDay ? reportBack : phone && detail && !dayMode ? <>
          <button className="back-period" onClick={() => {
            setFocus(student);
            showDetail(false);
          }}><Icon name="down" />Students</button>
          <select aria-label="Report period" value={period} onChange={(e) => changePeriod(e.target.value as Period)}>
            <option>Month</option><option>Year</option><option>Custom</option>
          </select>
        </> : (
          <div className="period-tabs" data-period={period} role="group" aria-label="Attendance period">
            {(["Day", "Month", "Year"] as const).map((value) => (
              <button key={value} aria-pressed={period === value} onClick={() => changePeriod(value)}>{value}</button>
            ))}
            {phone ? <button aria-pressed={period === "Custom"} onClick={() => changePeriod("Custom")}>Custom</button>
              : <CustomPeriod active={period === "Custom"}
                  range={period === "Custom" || returnTo?.period === "Custom" ? range :
                    custom ?? (dayMode ? periodDates("Month", selected, today) : range)}
                  apply={(dates) => {
                    changePeriod("Custom");
                    setFocus("");
                    setCustom(dates);
                    setRange(dates);
                  }} />}
          </div>
        )}
      </div>
      {!dayMode ? (
        <AttendanceHistory {...{ period, range, student, query, visible, phone, detail, focus, filter, setFilter }}
          search={search} back={closeStudent}
          setRange={(value) => {
            setFocus("");
            if (period === "Custom") setCustom(value);
            setRange(value);
          }}
          pick={pickStudent}
          students={matches} calendar={grid} toggle={() => showGrid(!grid)}
          rosterNotice={rosterNotice || (!day.rosterReady ? "Student list unavailable. Retrying…" : undefined)}
          openMonth={(date) => {
            setFilter("all");
            setRange(periodDates("Month", date, today));
            setPeriod("Month");
          }}
          openDay={(report) => {
            select(report.date);
            pick(report.label);
            setFocus("");
            showDetail(true);
            setFinding(!!query);
            setReturnTo({ period, filter, report });
            setFilter("all");
            setPeriod("Day");
          }}
        />
      ) : !phone ? <>
        {dateControls}
        {inRecord ? (
          !unnamed && !record ? <div className="record-unavailable"><RegisterBack back={closeStudent} />
            <p role="status">{rosterNotice || "Student unavailable."}</p></div> :
          <DayRecord key={unnamed ? "unnamed" : "person:" + student} {...{ day, record, unnamed, open }} report={returnTo?.report}
            students={matches} pick={pickStudent} back={<RegisterBack back={goBack} label={backLabel} />}
            previous={previous && <button className="last-day" data-day={previous} onClick={() => choose(previous)}>
              View {formatDayValue(previous)}
            </button>} />
        ) : (
          <AttendanceRoster rows={roster} {...{ query, search, filter, setFilter }} current={focus} day
            columns={<><span>First in</span><span>Last out</span>
              <span className="visit-plot">{overview?.axis}</span><span>Stay</span></>}
            pick={pickStudent} pending={day.namedLoading} unavailable={day.count == null} notice={rosterNotice}
            message={day.notice && <p role="alert">{day.notice}</p>}>
            <div className="room-crossings">
              <div className="movements">
                <span title="All entries"><Icon name="entry" />{day.movement?.entries ?? "—"} {day.movement?.entries === 1 ? "entry" : "entries"}</span>
                <span title="All exits"><Icon name="exit" />{day.movement?.exits ?? "—"} {day.movement?.exits === 1 ? "exit" : "exits"}</span>
              </div>
              <button onClick={() => setUnnamed(true)}>
                {day.crossings?.length ?? (day.unnamedLoading ? "…" : "—")} unnamed {day.crossings?.length === 1 ? "crossing" : "crossings"}
                <Icon name="down" size={15} />
              </button>
            </div>
          </AttendanceRoster>
        )}
      </> : <>
        {phoneDay ? <h2>{formatDayValue(selected)}</h2> : dateControls}
        {day.notice && <div role="alert">{day.notice}</div>}
        {!phoneDay && <div className="attendance-tools">
          {!unnamed && !rosterNotice && (
            <div className="roll-summary">
              <div>
                <b><DayCount value={confirmed} loading={day.namedLoading} /></b>
                {day.rosterReady && <span> / {matches.size}</span>} confirmed
              </div>
              <RollProgress count={confirmed} total={matches.size} />
            </div>
          )}
          <div className="seg">
            <button aria-pressed={!unnamed} onClick={() => setUnnamed(false)}>
              Students
            </button>
            <button aria-pressed={unnamed} onClick={() => setUnnamed(true)}>
              Unnamed <DayCount value={day.crossings?.length} loading={day.unnamedLoading} />
            </button>
            {!unnamed && !rosterNotice && (
              <button className="find-toggle" aria-expanded={finding} aria-label={finding ? "Clear and close filters" : "Find or filter students"}
                onClick={() => {
                  setFinding(!finding);
                  search("");
                  setFilter("all");
                }}>
                <Icon name={finding ? "close" : "search"} size={20} />
              </button>
            )}
          </div>
          {unnamed && <small>Crossings, not unique people</small>}
          {!unnamed && !rosterNotice && finding && (
            <>
              <input
                autoFocus
                type="search"
                aria-label="Find student"
                placeholder="Find student"
                value={query}
                onChange={(e) => search(e.target.value)}
              />
              <select aria-label="Student attendance" value={filter} onChange={(e) => setFilter(e.target.value)}>
                <option value="all">All students</option>
                <option value="confirmed">Confirmed</option>
                <option value="missing">No crossing</option>
              </select>
            </>
          )}
        </div>}
        {!unnamed && rosterNotice ? <p role="status">{rosterNotice}</p> : (
          <PhoneTrail key={String(unnamed)} {...{ day, unnamed, matches, filter, open, student, pick }} focused={phoneDay} />
        )}
      </>}
    </div>
  );
}
