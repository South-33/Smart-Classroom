import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { AttendanceHistory, duration, periodDates, StudentSearch, type Period } from "./AttendanceHistory";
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
import type { AttendanceCalendarPayload, AttendanceDayPayload, AttendanceEvent, AttendanceUnnamedPayload } from "../types";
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

type Day = ReturnType<typeof useDay>;
type Row = { id: string; label: string; detail: string; play?: Moment; count?: number; seen?: boolean; expanded?: boolean; child?: boolean };

type Branch = { x: number; right: number; y: number; ends: number[] };

function branchPath({ x, right, y, ends }: Branch, progress: number) {
  const middle = (right + x) / 2;
  const length = Math.min(1, progress * 3);
  let d = `M${x} ${y}H${x + (middle - x) * length}`;
  if (length < 1) return d;
  const spread = Math.min(1, (progress - 1 / 3) * 2);
  const last = Math.max(0, (progress - 5 / 6) * 6);
  const low = Math.min(y, ...ends),
    high = Math.max(y, ...ends);
  d += `M${middle} ${y + (low - y) * spread}V${y + (high - y) * spread}`;
  if (last > 0) for (const end of ends) d += `M${middle} ${end}H${middle + (right - middle) * last}`;
  return d;
}

function Connections({ first, second }: { first: string; second: string }) {
  const svg = useRef<SVGSVGElement>(null);
  const previous = useRef<{ key: string; shape: Branch; progress: number }[]>([]);
  useLayoutEffect(() => {
    const parent = svg.current!.parentElement!;
    const lists = Array.from(parent.querySelectorAll<HTMLElement>(".lane-list"));
    const frames = [0, 0];
    function update(animate = false) {
      const bounds = parent.getBoundingClientRect();
      [first, second].forEach((key, index) => {
        const path = svg.current!.children[index];
        const source = lists[index],
          target = lists[index + 1];
        const selected = source?.querySelector<HTMLElement>("[aria-pressed=true]");
        const old = previous.current[index];
        const measure = (): Branch | undefined => {
          if (!selected || !target) return;
          const start = source.getBoundingClientRect(),
            end = target.getBoundingClientRect();
          const row = selected.getBoundingClientRect();
          const y = row.top + row.height / 2;
          if (end.left <= start.right || y < start.top || y > start.bottom) return;
          const height = target.querySelector("button")?.getBoundingClientRect().height;
          if (!height) return;
          const ends: number[] = [];
          for (let n = height / 2 - (target.scrollTop % height); n < end.height; n += height)
            if (n >= 0) ends.push(end.top - bounds.top + n);
          if (ends.length)
            return {
              x: source.parentElement!.offsetLeft + source.parentElement!.offsetWidth,
              right: target.parentElement!.offsetLeft,
              y: y - bounds.top,
              ends,
            };
        };
        const next = measure();
        if (!animate && frames[index]) return;
        const render = (shape: Branch | undefined, progress: number) => {
          if (!shape || progress <= 0) {
            path.removeAttribute("d");
            delete previous.current[index];
            return;
          }
          previous.current[index] = { key, shape, progress };
          path.setAttribute("d", branchPath(shape, progress));
        };
        if (
          !animate ||
          (!old && !next) ||
          (old?.key === key && old.progress === 1 && next) ||
          matchMedia("(prefers-reduced-motion:reduce)").matches
        ) {
          render(next, 1);
          return;
        }
        const start = performance.now();
        const fold = old ? 85 * old.progress : 0;
        const delay = index && next && !old ? 55 : 0;
        const tick = (now: number) => {
          const elapsed = now - start - delay;
          if (old && elapsed < fold) render(old.shape, old.progress * (1 - elapsed / fold));
          else if (next) {
            const t = Math.max(0, Math.min(1, (elapsed - fold) / 190));
            render(next, 1 - (1 - t) ** 2);
          } else render(undefined, 0);
          if (elapsed < fold + (next ? 190 : 0)) frames[index] = requestAnimationFrame(tick);
          else {
            frames[index] = 0;
            render(measure(), 1);
          }
        };
        frames[index] = requestAnimationFrame(tick);
      });
    }
    update(true);
    const refresh = () => update();
    const resize = new ResizeObserver(refresh);
    resize.observe(parent);
    for (const list of lists) {
      resize.observe(list);
      list.addEventListener("scroll", refresh);
    }
    return () => {
      frames.forEach(cancelAnimationFrame);
      resize.disconnect();
      for (const list of lists) list.removeEventListener("scroll", refresh);
    };
  }, [first, second]);
  return (
    <svg ref={svg} className="connections" aria-hidden="true">
      <path />
      <path />
    </svg>
  );
}

function Column({
  title,
  items,
  selected,
  onSelect,
  empty,
}: {
  title: string;
  items: Row[];
  selected?: string;
  onSelect: (row: Row) => void;
  empty: string;
}) {
  const index = items.findIndex((row) => row.id === selected);
  const largest = Math.max(1, ...items.map((i) => i.count ?? 0));
  const total = items.filter((i) => !i.child).length;
  return (
    <section className="lane">
      <h3>
        {title}
        <small key={total} className="change">{total}</small>
      </h3>
      <div className="lane-list">
        {index >= 0 && <i style={{ transform: "translateY(" + index * 100 + "%)" }} />}
        {items.map((item) => (
          <button
            key={item.id}
            aria-pressed={item.expanded === undefined ? item.id === selected : undefined}
            aria-expanded={item.expanded}
            className={item.child ? "evidence-time" : undefined}
            onClick={() => onSelect(item)}
          >
            {item.seen !== undefined ? (
              <span className="student-name" title={item.label} data-seen={item.seen}>
                <span>{item.label}</span>
                {item.detail && <small key={item.detail} className="change">{item.detail}</small>}
              </span>
            ) : (
              <span>
                {item.label}
                {item.detail && !item.count && <small key={item.detail} className="change">{item.detail}</small>}
              </span>
            )}
            {item.count && (
              <>
                <meter aria-hidden="true" value={item.count} max={largest} />
                <small key={item.count} className="change">{item.count}</small>
              </>
            )}
            {item.play && <Icon name="play" size={15} />}
            {item.expanded !== undefined && <Icon name="down" size={15} />}
          </button>
        ))}
        {!items.length && <p>{empty}</p>}
      </div>
    </section>
  );
}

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

function Trail({
  phone,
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
  phone?: boolean;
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
  const [second, setSecond] = useState("");
  const [playing, setPlaying] = useState("");
  const [expanded, setExpanded] = useState("");
  // Reveal only the detail the viewer opened, never move their list on a poll.
  const reveal = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    reveal.current?.scrollIntoView?.({ block: "nearest" });
    reveal.current = null;
  }, [first, expanded]);
  useLayoutEffect(() => {
    if (phone) setHour("");
    setSecond("");
    setPlaying("");
    setExpanded("");
  }, [day.date, phone]);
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
  const middleIndex = Math.max(0, sections.findIndex((s) => s.id === second));
  const middle = sections[middleIndex];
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
  if (phone) {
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
  return (
    <div className="trail">
      <Connections first={focus?.id ?? ""} second={middle?.id ?? ""} />
      <Column
        title={unnamed ? "Hour" : "Students"}
        items={roots}
        selected={focus?.id}
        onSelect={(r) => {
          selectRoot(r);
          setSecond("");
          setPlaying("");
        }}
        empty={empty}
      />
      {sections.length > 0 ? (
        <>
          <Column
            key={focus.id}
            title={unnamed ? "Groups" : "Activity"}
            items={sections}
            selected={middle?.id}
            onSelect={(r) => {
              setSecond(r.id);
              setPlaying("");
            }}
            empty=""
          />
          <Column
            key={focus.id + middle.id}
            title={unnamed ? "Footage" : "Evidence"}
            items={footage(middleIndex)}
            selected={playing}
            onSelect={selectEvidence}
            empty="No moments to review"
          />
        </>
      ) : (
        focus && (
          <p className="no-activity">
            {(unnamed ? day.unnamedLoading : day.namedLoading)
              ? "Checking…"
              : day.notice
                ? "Incomplete records"
                : "No recorded activity for " + focus.label}
          </p>
        )
      )}
    </div>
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
  const [returnTo, setReturnTo] = useState<Period>();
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
      if (returnTo) sheet.current?.querySelector<HTMLButtonElement>(".back-period")?.focus();
      return;
    }
    if (detail || !dayMode || phoneDay) {
      sheet.current?.closest(".workspace")?.scrollTo?.(0, 0);
      sheet.current?.querySelector<HTMLButtonElement>(".back-period")?.focus({ preventScroll: true });
    }
  }, [phone, detail, dayMode, phoneDay, period, focus, returnTo]);
  const [filter, setFilter] = useState("all");
  const [finding, setFinding] = useState(false);
  const [expanded, expand] = useState(false);
  const [month, change] = useState(selected.slice(0, 7));
  const calendar = useSnapshot<AttendanceCalendarPayload>(
    "/api/v1/attendance/calendar?month=" + month,
    visible && dayMode && (!phone || expanded),
    30000,
  );
  const term = dayMode && unnamed ? "" : query.trim().toLowerCase();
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
  const [backward, setBackward] = useState(false);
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
  const weekday = (new Date(selected).getUTCDay() + 6) % 7;
  const week = Array.from({ length: 7 }, (_, i) => shift(i - weekday));
  const adjacent = week.find((date) => !date.startsWith(selected.slice(0, 7)))?.slice(0, 7);
  const extra = useSnapshot<AttendanceCalendarPayload>(
    "/api/v1/attendance/calendar?month=" + adjacent,
    visible && dayMode && !phone && !!adjacent && adjacent <= today && !expanded,
    60000,
  );
  for (const row of extra.data?.days ?? [])
    counts.set(row.date, new Set(row.labels.filter((s) => matches.has(s))).size);
  function choose(date: string) {
    cancelWarm();
    if (phone) pick("");
    setReturnTo(undefined);
    if (expanded) calendarRef.current?.querySelector<HTMLButtonElement>(".date-picker")?.focus();
    setBackward(date < selected);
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
      const anchor = dayMode || (period === "Year" && selected.startsWith(range.start.slice(0, 4))) ? selected : range.start;
      if (returnTo !== value && (value !== "Custom" || dayMode))
        setRange(periodDates(value, anchor, today));
      setUnnamed(false);
      setFilter("all");
      if (phone && dayMode) showDetail(false);
    } else {
      if (phone && query) setFinding(true);
      showDetail(false);
    }
    setReturnTo(undefined);
    setPeriod(value);
  }
  function backToReport() {
    if (!returnTo) return;
    setFocus(selected);
    setPeriod(returnTo);
    setReturnTo(undefined);
  }
  const reportBack = returnTo && <button className="back-period" onClick={backToReport}>
    <Icon name="down" />Back to {returnTo === "Custom" ? "range" : returnTo.toLowerCase()}
  </button>;
  return (
    <div className="sheet attendance" ref={sheet} onPointerOver={(e) => anticipate(e.target)}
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
          <div className="period-tabs" role="group" aria-label="Attendance period">
            {(["Day", "Month", "Year", "Custom"] as const).map((value) => (
              <button key={value} aria-pressed={period === value} onClick={() => changePeriod(value)}>{value}</button>
            ))}
          </div>
        )}
        {!phone && (!dayMode || !unnamed) && !rosterNotice && <StudentSearch {...{ query, search }} />}
      </div>
      {!dayMode ? (
        <AttendanceHistory {...{ period, range, student, query, search, visible, phone, detail, focus }}
          setRange={(value) => { setFocus(""); setRange(value); }}
          pick={(label) => {
            setFocus("");
            pick(label);
            showDetail(true);
          }}
          students={matches} calendar={grid} toggle={() => showGrid(!grid)}
          rosterNotice={rosterNotice || (!day.rosterReady ? "Student list unavailable. Retrying…" : undefined)}
          openMonth={(date) => {
            setRange(periodDates("Month", date, today));
            setPeriod("Month");
          }}
          openDay={(label, date) => {
            select(date);
            pick(label);
            setFocus("");
            showDetail(true);
            setFinding(!!query);
            setReturnTo(period);
            setPeriod("Day");
          }}
        />
      ) : <>
        {phoneDay ? <h2>{formatDayValue(selected)}</h2> : <>
          <div className="date-summary">
            <div ref={calendarRef}>
              <button className="date-picker" aria-expanded={expanded} onClick={() => {
                if (!expanded) focusDay.current = selected;
                expand(!expanded);
              }}>
                <span key={selected} className="change">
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
                    <span><Icon name="people" size={14} />{term ? "Matching students" : "Students"}</span>
                    {!term && <span><i className="archive-mark" />Other saved activity</span>}
                  </div>
                </SiteCalendar>
              )}
            </div>
            <div className="week-arrows">
              <button aria-label={phone ? "Previous day" : "Previous week"} onClick={() => choose(shift(phone ? -1 : -7))}>
                <Icon name="down" />
              </button>
              <button
                aria-label={phone ? "Next day" : "Next week"}
                disabled={phone ? selected >= today : week[6] >= today}
                onClick={() => choose(phone ? shift(1) : shift(7) > today ? today : shift(7))}
              >
                <Icon name="down" />
              </button>
            </div>
            {(!phone || (today !== selected && !expanded)) && <button className="today-link" disabled={today === selected} data-day={today} onClick={() => choose(today)}>
              Today
            </button>}
            {!phone && !term && <div className="movements">
              <span><Icon name="entry" /><DayCount value={day.movement?.entries} loading={day.namedLoading} /> Entries</span>
              <span><Icon name="exit" /><DayCount value={day.movement?.exits} loading={day.namedLoading} /> Exits</span>
            </div>}
          </div>
          {!phone && <div className="week" key={week[0]} data-back={backward}>
            {week.map((date, i) => {
              const mark = cell(date);
              return (
                <button
                  key={date}
                  data-day={date}
                  aria-pressed={date === selected}
                  aria-current={date === today ? "date" : undefined}
                  disabled={date > today}
                  onClick={() => choose(date)}
                  aria-label={formatDayValue(date) + ", " + mark.aria}
                >
                  <span>{["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i]}</span>
                  <b>{Number(date.slice(-2))}</b>
                  <div className="week-mark">{mark.content}</div>
                </button>
              );
            })}
          </div>}
        </>}
        {(day.notice || ((!phone || expanded) && calendar.error)) && <div role="alert">{day.notice || calendar.error}</div>}
        {!phoneDay && <div className="attendance-tools">
          {phone && !unnamed && !rosterNotice && (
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
              Students{!phone && <> <DayCount value={confirmed} loading={day.namedLoading} /> / {day.rosterReady ? matches.size : "—"}</>}
            </button>
            <button aria-pressed={unnamed} onClick={() => setUnnamed(true)}>
              Unnamed <DayCount value={day.crossings?.length} loading={day.unnamedLoading} />
            </button>
            {phone && !unnamed && !rosterNotice && (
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
          {!unnamed && reportBack}
          {!unnamed && !rosterNotice && (!phone || finding) && (
            <>
              {phone && <input
                autoFocus
                type="search"
                aria-label="Find student"
                placeholder="Find student"
                value={query}
                onChange={(e) => search(e.target.value)}
              />}
              <select aria-label="Student attendance" value={filter} onChange={(e) => setFilter(e.target.value)}>
                <option value="all">All students</option>
                <option value="confirmed">Confirmed</option>
                <option value="missing">No crossing</option>
              </select>
            </>
          )}
        </div>}
        {!unnamed && rosterNotice ? <p role="status">{rosterNotice}</p> : (
          <Trail key={String(unnamed)} {...{ day, unnamed, matches, filter, open, phone, student, pick }} focused={phoneDay} />
        )}
      </>}
    </div>
  );
}
