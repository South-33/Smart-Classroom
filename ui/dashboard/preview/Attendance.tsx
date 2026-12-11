import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { SiteCalendar } from "../src/components/SiteCalendar";
import { formatDayValue } from "../src/components/MonthNavigator";
import {
  attendanceDayState,
  attendanceEvidenceNotice,
  attendanceTimelineChildTitle,
  attendanceTimelineMoments,
  deriveAttendanceSubjects,
  eventsForDay,
} from "../src/lib/attendance";
import { siteDayValue } from "../src/lib/siteTime";
import type { AttendanceCalendarPayload, AttendanceDayPayload, AttendanceUnnamedPayload } from "../src/types";
import { clock, Icon, roster, type Status, useSnapshot } from "./common";

export type Moment = {
  at: number;
  direction?: string;
  person?: string;
  session?: string | null;
  seconds?: number | null;
};
export function useDay(date: string, active: boolean, status: Status, interval = 15000) {
  const named = useSnapshot<AttendanceDayPayload>("/api/v1/attendance?date=" + date, active, interval);
  const unknown = useSnapshot<AttendanceUnnamedPayload>(
    "/api/v1/attendance/unnamed?date=" + date,
    active,
    interval,
  );
  const students = new Set(
    roster(status)
      .filter((p) => p.roles.includes("student"))
      .map((p) => p.label),
  );
  const data = named.data?.date === date && !named.error ? named.data : undefined;
  const evidence = data && (data.journal_available || data.recording_available);
  const rows = deriveAttendanceSubjects(eventsForDay(data?.events ?? [], date), status, students)
    .filter((s) => students.has(s.label))
    .map((s) => ({
      ...s,
      ...attendanceDayState(s, s.events, date === siteDayValue(), !!evidence),
    }));
  const count =
    evidence && Array.isArray(status?.enrollment?.identity_states) ? rows.filter((s) => s.seen).length : undefined;
  const crossings =
    unknown.data?.date === date && !unknown.error && data?.recording_available !== false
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
    rows,
    students,
    count,
    crossings,
    activity,
    movement: data?.recording_available ? data.movement_summary : undefined,
    loading: named.loading || unknown.loading,
    notice:
      named.error ||
      unknown.error ||
      (data && attendanceEvidenceNotice(data.journal_available, data.recording_available)),
  };
}

type Day = ReturnType<typeof useDay>;
type Row = { id: string; label: string; detail: string; play?: Moment; count?: number; seen?: boolean };

// Link only visible rows. Scrolling either list moves the endpoints with its contents.
function Connections({ first, second }: { first: string; second: string }) {
  const svg = useRef<SVGSVGElement>(null);
  const [lines, draw] = useState<string[][]>([]);
  useLayoutEffect(() => {
    const parent = svg.current!.parentElement!;
    const lists = Array.from(parent.querySelectorAll<HTMLElement>(".lane-list"));
    function update() {
      const bounds = parent.getBoundingClientRect();
      const paths = lists.slice(1).map((target, index) => {
        const source = lists[index];
        const selected = source.querySelector('[aria-pressed="true"]');
        if (!selected) return [];
        const start = source.getBoundingClientRect();
        const end = target.getBoundingClientRect();
        if (end.left <= start.right) return [];
        const row = selected.getBoundingClientRect();
        // Use layout offsets on the animated axis so the links land at the final column edges.
        const origin = source.parentElement!;
        const x = origin.offsetLeft + origin.offsetWidth,
          y = row.top + row.height / 2 - bounds.top;
        const right = target.parentElement!.offsetLeft,
          middle = (x + right) / 2;
        if (y + bounds.top < start.top || y + bounds.top > start.bottom) return [];
        const height = target.querySelector("button")?.getBoundingClientRect().height;
        if (!height) return [];
        const visible: string[] = [];
        for (let offset = height / 2 - (target.scrollTop % height); offset < end.height; offset += height) {
          if (offset < 0) continue;
          const to = end.top - bounds.top + offset;
          visible.push(`M${x},${y} C${middle},${y} ${middle},${to} ${right},${to}`);
        }
        return visible;
      });
      draw(paths);
    }
    update();
    const resize = new ResizeObserver(update);
    resize.observe(parent);
    for (const list of lists) {
      resize.observe(list);
      list.addEventListener("scroll", update);
    }
    return () => {
      resize.disconnect();
      for (const list of lists) list.removeEventListener("scroll", update);
    };
  }, [first, second]);
  return (
    <svg ref={svg} className="connections" aria-hidden="true">
      {lines.map((group, i) => (
        <g key={i}>
          {group.map((d, j) => (
            <path key={j} pathLength="1" d={d} />
          ))}
        </g>
      ))}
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
  return (
    <section className="lane">
      <h3>
        {title}
        <small>{items.length}</small>
      </h3>
      <div className="lane-list">
        {index >= 0 && <i style={{ transform: "translateY(" + index * 100 + "%)" }} />}
        {items.map((item, i) => (
          <button
            key={item.id}
            aria-pressed={item.id === selected}
            style={{ animationDelay: Math.min(i, 7) * 24 + "ms" }}
            onClick={(e) => {
              onSelect(item);
              if (!item.play && matchMedia("(max-width:640px)").matches) {
                const lane = e.currentTarget.closest(".lane");
                requestAnimationFrame(() =>
                  lane?.nextElementSibling?.scrollIntoView({
                    block: "nearest",
                    behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "instant" : "smooth",
                  }),
                );
              }
            }}
          >
            {item.seen !== undefined ? (
              <span className="student-name" title={item.detail || item.label} data-seen={item.seen}>
                {item.label}
                {item.detail && <small>{item.detail}</small>}
              </span>
            ) : (
              <span>
                {item.label}
                {item.detail && !item.count && <small>{item.detail}</small>}
              </span>
            )}
            {item.count && (
              <>
                <meter aria-hidden="true" value={item.count} max={largest} />
                <small>{item.count}</small>
              </>
            )}
            {item.play && <Icon name="play" size={15} />}
          </button>
        ))}
        {!items.length && <p>{empty}</p>}
      </div>
    </section>
  );
}

function Trail({
  day,
  unnamed,
  open,
  query,
  filter,
}: {
  day: Day;
  unnamed: boolean;
  open: (m: Moment) => void;
  query: string;
  filter: string;
}) {
  const [first, setFirst] = useState("");
  const [second, setSecond] = useState("");
  const [playing, setPlaying] = useState("");
  const people = day.rows.filter(
    (row) =>
      row.label.toLowerCase().includes(query.toLowerCase().trim()) &&
      (filter === "all" || (filter === "confirmed" ? row.seen : !row.seen)),
  );
  const groups = new Map<string, NonNullable<Day["crossings"]>>();
  if (unnamed)
    for (const event of day.crossings ?? []) {
      const key = clock.format(event.occurred_at * 1000).slice(0, 2) + ":00";
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(event);
    }
  const roots = unnamed
    ? Array.from(groups, ([id, entries]) => ({ id, label: id, detail: "", count: entries.length }))
    : people.map((s) => ({
        id: s.id,
        label: s.label,
        seen: s.seen,
        detail: s.insideNow
          ? "Inside"
          : s.review
            ? "Review"
            : s.status === "sighting"
              ? "Sighting"
              : s.status === "unavailable"
                ? "Unknown"
                : "",
      }));
  const focus = roots.find((r) => r.id === first) ?? roots[0];
  const person = people.find((r) => r.id === focus?.id);
  const moments = attendanceTimelineMoments(person?.events ?? []);
  const events = groups.get(focus?.id) ?? [];
  const bursts: (typeof events)[] = [];
  for (const event of events) {
    const last = bursts.at(-1);
    if (!last || event.occurred_at - last.at(-1)!.occurred_at > 120) bursts.push([event]);
    else last.push(event);
  }
  const sections = unnamed
    ? bursts.map((group) => {
        const entries = group.filter((e) => e.direction === "entry").length;
        return {
          id: group[0].event_id,
          label: clock.format(group[0].occurred_at * 1000).slice(0, 5),
          detail: [entries && entries + " in", group.length - entries && group.length - entries + " out"]
            .filter(Boolean)
            .join(" · "),
        };
      })
    : moments.map((m) => ({ id: m.id, label: m.title, detail: clock.format(m.startAt * 1000) }));
  const middle = sections.find((r) => r.id === second) ?? sections[0];
  const clips = moments.find((m) => m.id === middle?.id)?.events ?? [];
  const burst = bursts.find((group) => group[0].event_id === middle?.id);
  const footage: Row[] = unnamed
    ? (burst ?? []).map((e) => ({
        id: e.event_id,
        label: clock.format(e.occurred_at * 1000),
        detail: e.direction === "entry" ? "Entry" : "Exit",
        play: { at: e.occurred_at, session: e.session_id, seconds: e.recording_at_seconds },
      }))
    : clips.map((e, i) => ({
        id: e.event_id ?? String(i),
        label: clock.format((e.occurred_at ?? 0) * 1000),
        detail: attendanceTimelineChildTitle(e, clips[i - 1]),
        play: {
          at: e.occurred_at ?? 0,
          session: e.recording_session_id,
          seconds: e.recording_at_seconds,
          person: person?.label,
        },
      }));
  return (
    <div className="trail">
      <Column
        title={unnamed ? "Hour" : "Students"}
        items={roots}
        selected={focus?.id}
        onSelect={(r) => {
          setFirst(r.id);
          setSecond("");
          setPlaying("");
        }}
        empty={
          day.loading
            ? "Checking…"
            : unnamed
              ? day.crossings
                ? "No unnamed crossings"
                : "Unavailable"
              : "No matching students"
        }
      />
      {sections.length > 0 ? (
        <>
          <Column
            key={focus.id}
            title={unnamed ? "By time" : "Activity"}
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
            title="Footage"
            items={footage}
            selected={playing}
            onSelect={(r) => {
              setPlaying(r.id);
              if (r.play) open(r.play);
            }}
            empty="No moments to review"
          />
          <Connections first={focus.id} second={middle.id} />
        </>
      ) : (
        focus && (
          <p key={focus.id} className="no-activity">
            {day.loading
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

export function Attendance({
  day,
  selected,
  select,
  unnamed,
  setUnnamed,
  open,
  visible,
}: {
  status: Status;
  day: Day;
  selected: string;
  select: (s: string) => void;
  unnamed: boolean;
  setUnnamed: (v: boolean) => void;
  open: (m: Moment) => void;
  visible: boolean;
}) {
  const [query, search] = useState("");
  const [filter, setFilter] = useState("all");
  const [month, change] = useState(selected.slice(0, 7));
  const calendar = useSnapshot<AttendanceCalendarPayload>(
    "/api/v1/attendance/calendar?month=" + month,
    visible,
    30000,
  );
  const rows = calendar.data?.days ?? [];
  const counts = new Map(
    rows.map((row) => [row.date, new Set(row.labels.filter((s) => day.students.has(s))).size]),
  );
  if (day.count != null) counts.set(selected, day.count);
  const [expanded, expand] = useState(false);
  const calendarRef = useRef<HTMLDivElement>(null);
  const today = siteDayValue();
  const shift = (amount: number) => new Date(Date.parse(selected) + amount * 86400000).toISOString().slice(0, 10);
  const weekday = (new Date(selected).getUTCDay() + 6) % 7;
  const week = Array.from({ length: 7 }, (_, i) => shift(i - weekday));
  const adjacent = week.find((date) => !date.startsWith(selected.slice(0, 7)))?.slice(0, 7);
  const extra = useSnapshot<AttendanceCalendarPayload>(
    "/api/v1/attendance/calendar?month=" + adjacent,
    visible && !!adjacent && adjacent <= today && !expanded,
    60000,
  );
  for (const row of extra.data?.days ?? [])
    counts.set(row.date, new Set(row.labels.filter((s) => day.students.has(s))).size);
  function choose(date: string) {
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
      if (event.key === "Escape") expand(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("focusin", close);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("focusin", close);
      document.removeEventListener("keydown", key);
    };
  }, [expanded]);
  useEffect(() => {
    if (!expanded) change(selected.slice(0, 7));
  }, [expanded, selected]);
  function cell(date: string) {
    const n = counts.get(date);
    return {
      tone: n ? ("tone-1" as const) : ("" as const),
      aria: n ? n + " students" : n === 0 ? "Saved activity" : "No indexed crossings",
      content: n ? (
        <em>{n}</em>
      ) : n === 0 && date !== selected ? (
        <i className="archive-mark" title="Saved activity" />
      ) : null,
    };
  }
  return (
    <div className="sheet attendance">
      <div className="date-summary">
        <div ref={calendarRef}>
          <button className="date-picker" aria-expanded={expanded} onClick={() => expand(!expanded)}>
            <Icon name="calendar" />
            {formatDayValue(selected)}
            <Icon name="down" size={14} />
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
                <button className="today-link" onClick={() => choose(today)}>
                  Today
                </button>
              }
              cell={cell}
            />
          )}
        </div>
        {today !== selected && (
          <button className="today-link" onClick={() => choose(today)}>
            Today
          </button>
        )}
        <span>
          {day.movement?.entries ?? "—"} entries · {day.movement?.exits ?? "—"} exits
        </span>
      </div>
      <div className="week">
        <button aria-label="Previous week" onClick={() => choose(shift(-7))}>
          ‹
        </button>
        {week.map((date, i) => {
          const mark = cell(date);
          return (
            <button
              key={date}
              aria-pressed={date === selected}
              disabled={date > today}
              onClick={() => choose(date)}
              aria-label={formatDayValue(date) + ", " + mark.aria}
            >
              <span>{["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i]}</span>
              <b>{Number(date.slice(-2))}</b>
              {mark.content}
            </button>
          );
        })}
        <button
          aria-label="Next week"
          disabled={week[6] >= today}
          onClick={() => choose(shift(7) > today ? today : shift(7))}
        >
          ›
        </button>
      </div>
      {(day.notice || calendar.error) && <div role="alert">{day.notice || calendar.error}</div>}
      <div className="attendance-tools">
        <div className="seg">
          <button aria-pressed={!unnamed} onClick={() => setUnnamed(false)}>
            Students {day.count ?? "—"} / {day.students.size}
          </button>
          <button aria-pressed={unnamed} onClick={() => setUnnamed(true)}>
            Unnamed {day.crossings?.length ?? "—"}
          </button>
        </div>
        {!unnamed && (
          <>
            <input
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
      </div>
      <Trail key={selected + unnamed} {...{ day, unnamed, query, filter, open }} />
    </div>
  );
}
