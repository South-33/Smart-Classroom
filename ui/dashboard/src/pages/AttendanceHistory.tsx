import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { clock, Icon, useSnapshot } from "../common";
import { monthCells } from "../components/SiteCalendar";
import { formatDayValue } from "../components/MonthNavigator";
import { siteDayValue } from "../lib/siteTime";
import type { AttendanceHistoryPayload, StudentDay } from "../types";

export type Period = "Month" | "Year" | "Custom";
type Range = { start: string; end: string };

function shiftMonth(day: string, amount: number) {
  const date = new Date(day.slice(0, 7) + "-01");
  date.setUTCMonth(date.getUTCMonth() + amount);
  return date.toISOString().slice(0, 10);
}

export function periodDates(period: Period, day: string, today: string): Range {
  const start = period === "Year" ? day.slice(0, 4) + "-01-01" : day.slice(0, 7) + "-01";
  const next = shiftMonth(start, period === "Year" ? 12 : 1);
  const end = new Date(Date.parse(next) - 86400000).toISOString().slice(0, 10);
  return { start, end: end > today ? today : end };
}

export function duration(seconds: number | null) {
  if (seconds == null) return "—";
  if (seconds < 60) return "<1m";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + "m";
  return Math.floor(minutes / 60) + "h" + (minutes % 60 ? " " + minutes % 60 + "m" : "");
}

function CustomDates({ range, apply }: { range: Range; apply: (range: Range) => void }) {
  const [start, setStart] = useState(range.start);
  const [end, setEnd] = useState(range.end);
  const today = siteDayValue();
  const changed = range.start !== start || range.end !== end;
  const error = !start || !end ? "Choose both dates." : end < start ? "End date must follow the start date."
    : end > today ? "Choose today or an earlier date."
    : Date.parse(end) - Date.parse(start) >= 366 * 86400000 ? "Choose up to 366 days." : "";
  return (
    <form className="custom-dates" onSubmit={(e) => {
      e.preventDefault();
      if (!error) apply({ start, end });
    }}>
      <label>From<input type="date" required max={today} value={start} onChange={(e) => setStart(e.target.value)} /></label>
      <label>To<input type="date" required max={today} value={end} onChange={(e) => setEnd(e.target.value)} /></label>
      {changed && <button disabled={!!error}>Apply</button>}
      {changed && <p>Showing {formatDayValue(range.start)} – {formatDayValue(range.end)}</p>}
      {error && <span role="alert">{error}</span>}
    </form>
  );
}

const monthName = new Intl.DateTimeFormat("en", { month: "long", year: "numeric", timeZone: "UTC" });
const logDate = new Intl.DateTimeFormat("en", { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });
const shortMonth = new Intl.DateTimeFormat("en", { month: "long", timeZone: "UTC" });

function totals(days: StudentDay[]) {
  const visits = days.reduce((n, day) => n + day.visits, 0);
  const seconds = days.reduce((n, day) => n + (day.seconds ?? 0), 0);
  return { visits, seconds, stay: duration(visits ? seconds : null) };
}

function Months({ days, range, openMonth }: { days: StudentDay[]; range: Range; openMonth: (date: string) => void }) {
  const groups: StudentDay[][] = Array.from({ length: Number(range.end.slice(5, 7)) }, () => []);
  for (const day of days) groups[Number(day.date.slice(5, 7)) - 1].push(day);
  const max = Math.max(...groups.map((group) => group.length), 1);
  return (
    <section className="month-list" aria-label="Days attended by month">
      <div className="log-heading"><span>Month</span><span>Days</span><span>Time in room</span></div>
      {groups.map((group, i) => {
        const date = shiftMonth(range.start, i);
        return <button key={date} onClick={() => openMonth(date)} data-date={date}>
          <span>{shortMonth.format(new Date(date))}</span>
          <span><i><b style={{ width: (group.length / max * 100) + "%" }} /></i>{group.length}</span>
          <span>{totals(group).stay}</span>
          <Icon name="down" size={14} />
        </button>;
      })}
    </section>
  );
}

function StudentCalendar({ days, start, openDay }: {
  days: StudentDay[]; start: string; openDay: (date: string) => void;
}) {
  const byDate = new Map(days.map((day) => [day.date, day]));
  return (
    <section className="student-calendar" aria-label="Days attended">
      {["M", "T", "W", "T", "F", "S", "S"].map((name, i) => <small key={i}>{name}</small>)}
      {monthCells(start.slice(0, 7)).map(({ day, date }, i) => {
        if (!day) return <span key={i} />;
        const record = byDate.get(day);
        if (!record) return <span key={day}>{date}</span>;
        return <button key={day} data-date={day} onClick={() => openDay(day)}
          aria-label={formatDayValue(day) + ", " + duration(record.seconds) + (record.unpaired ? ", incomplete" : "")}>
          {date}{record.unpaired > 0 && <i />}
        </button>;
      })}
      <p>Select a highlighted date to review its crossings.</p>
    </section>
  );
}

const time = (value: number | null) => value == null ? "—" : clock.format(value * 1000).slice(0, 5);

function VisitLog({ days, range, openDay }: { days: StudentDay[]; range: Range; openDay: (date: string) => void }) {
  const spansYears = range.start.slice(0, 4) !== range.end.slice(0, 4);
  return (
    <section className="visit-log" aria-label="Days attended">
      <div className="log-heading"><span>Date</span><span>First in</span><span>Last out</span><span>Time in room</span></div>
      {days.map((day) => (
        <button key={day.date} onClick={() => openDay(day.date)} data-date={day.date}
          aria-label={formatDayValue(day.date) + ", first entry " + time(day.first_entry) + ", last exit " + time(day.last_exit)
            + ", " + duration(day.seconds) + (day.unpaired ? ", incomplete" : "") + ", open day"}>
          <time dateTime={day.date}>{spansYears ? formatDayValue(day.date) : logDate.format(new Date(day.date))}</time>
          <span><small>First in </small>{time(day.first_entry)}</span>
          <span><small>Last out </small>{time(day.last_exit)}</span>
          <strong>{day.unpaired > 0 && <i title="Unmatched crossing" />}{day.seconds == null ? "Unknown" : duration(day.seconds)}</strong>
          <Icon name="down" size={14} />
        </button>
      ))}
    </section>
  );
}

function StudentRecord({ label, days, range, period, openMonth, openDay, calendar, toggle, warning }: {
  label: string; days: StudentDay[]; range: Range; period: Period; openMonth: (date: string) => void;
  openDay: (date: string) => void; calendar: boolean; toggle: () => void; warning?: string;
}) {
  const { visits, seconds, stay } = totals(days);
  const partial = days.filter((day) => day.unpaired).length;
  return (
    <section className="student-record" aria-label={label + " attendance"}>
      <div className="student-title">
        <h2>{label}</h2>
        {period === "Month" && days.length > 0 && (
          <button onClick={toggle}><Icon name={calendar ? "menu" : "calendar"} />{calendar ? "List" : "Calendar"}</button>
        )}
      </div>
      {days.length === 0 ? <p>{warning ? "No data in the available records." : "No attendance recorded in this period."}</p> : <>
        <dl className="stay-summary">
          <div><dt>Days attended</dt><dd>{days.length}</dd></div>
          <div><dt>Time in room</dt><dd>{stay}</dd></div>
        </dl>
        <div className="stay-note">
          {visits > 0 && <p>{visits} complete {visits === 1 ? "visit" : "visits"} · {duration(seconds / visits)} on average</p>}
          {partial > 0 && <details>
            <summary><i />{partial} {partial === 1 ? "incomplete day" : "incomplete days"}<Icon name="down" size={14} /></summary>
            <p>An entry, exit, or inside recognition counts as attendance. Time includes stays with both an arrival and departure on the same day.</p>
          </details>}
        </div>
        {period === "Year" ? <Months {...{ days, range, openMonth }} />
          : period === "Month" && calendar ? <StudentCalendar days={days} start={range.start} openDay={openDay} />
          : <VisitLog {...{ days, range, openDay }} />}
      </>}
    </section>
  );
}

export function AttendanceHistory({ period, range: requested, setRange, openMonth, openDay, student, pick, query, search, detail, calendar, toggle, focus,
  students, visible, phone, rosterNotice }: {
  period: Period; range: Range; setRange: (value: Range) => void; openMonth: (date: string) => void;
  openDay: (label: string, date: string) => void; student: string; pick: (label: string) => void;
  query: string; search: (value: string) => void; detail: boolean;
  calendar: boolean; toggle: () => void; focus: string; students: Set<string>; visible: boolean; phone?: boolean; rosterNotice?: string;
}) {
  const today = siteDayValue();
  // Keep a current month or year up to date across campus midnight.
  const range = period === "Custom" ? requested : periodDates(period, requested.start, today);
  const { start, end } = range;
  const { data, error, loading, retry } = useSnapshot<AttendanceHistoryPayload>(
    "/api/v1/attendance/history?start=" + start + "&end=" + end, visible && !rosterNotice, 60000,
  );
  const records = useMemo(() => {
    const grouped = new Map<string, StudentDay[]>();
    for (const row of data?.rows ?? []) {
      const list = grouped.get(row.label);
      if (list) list.push(row);
      else grouped.set(row.label, [row]);
    }
    return grouped;
  }, [data]);
  const people = Array.from(students, (label) => ({ label, days: records.get(label) ?? [] }))
    .sort((a, b) => b.days.length - a.days.length || a.label.localeCompare(b.label));
  const selected = students.has(student) ? student : people[0]?.label;
  const current = periodDates(period, today, today);
  const shift = (n: number) => setRange(periodDates(period, shiftMonth(start, period === "Year" ? 12 * n : n), today));
  const view = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!focus || !data) return;
    const item = Array.from(view.current?.querySelectorAll<HTMLButtonElement>("button") ?? [])
      .find((el) => phone && !detail ? el.dataset.student === focus : el.dataset.date === focus);
    item?.focus({ preventScroll: true });
    item?.scrollIntoView?.({ block: "nearest" });
  }, [focus, !!data, phone, detail]);
  return <>
    {period === "Custom" ? <CustomDates range={range} apply={setRange} /> : (
      <div className="period-nav">
        <h2>{period === "Year" ? start.slice(0, 4) : monthName.format(new Date(start))}</h2>
        <div className="week-arrows">
          <button aria-label={"Previous " + period.toLowerCase()} onClick={() => shift(-1)}><Icon name="down" /></button>
          <button aria-label={"Next " + period.toLowerCase()} disabled={start >= current.start} onClick={() => shift(1)}><Icon name="down" /></button>
        </div>
        {start !== current.start && <button onClick={() => setRange(current)}>This {period.toLowerCase()}</button>}
      </div>
    )}
    {phone && !detail && <StudentSearch query={query} search={search} />}
    {rosterNotice || loading ? <p role="status">{rosterNotice || "Checking attendance…"}</p>
      : error || !data ? <div role="alert">{error || "Couldn’t load attendance."} <button onClick={retry}>Try again</button></div>
      : phone && detail && !students.has(student) ? <p role="status">This student is no longer on the roster.</p>
      : !selected ? <p role="status">{query ? <>No matching students. <button onClick={() => search("")}>Clear search</button></> : "No students on the roster."}</p>
      : <>
        {data.warning && <div role="alert">Partial results. {data.warning}</div>}
        <div className="history-view" ref={view}>
          {(!phone || !detail) && (
            <section className="history-roster" aria-label="Students by days attended">
              <h3><span>Student</span><span>Days</span>{phone && <span>Time in room</span>}</h3>
              {people.map(({ label, days }) => (
                <button key={label} data-student={label} onClick={() => pick(label)} aria-pressed={phone ? undefined : selected === label}>
                  <span>{label}</span><b>{data.warning && !days.length ? "—" : days.length}</b>
                  {phone && <><span>{totals(days).stay}</span><Icon name="down" size={15} /></>}
                </button>
              ))}
            </section>
          )}
          {(!phone || detail) && <StudentRecord key={selected + start + end} label={selected} days={records.get(selected) ?? []}
            {...{ range, period, calendar, toggle }} warning={data.warning}
            openMonth={(date) => { pick(selected); openMonth(date); }} openDay={(date) => openDay(selected, date)} />}
        </div>
      </>}
  </>;
}

export function StudentSearch({ query, search }: { query: string; search: (value: string) => void }) {
  return (
    <label className="student-search">
      <Icon name="search" />
      <input type="search" aria-label="Find student" placeholder="Search students" value={query}
        onChange={(e) => search(e.target.value)} />
    </label>
  );
}
