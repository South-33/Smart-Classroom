import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { AttendanceRoster, RegisterBack, StudentSearch, StudentTitle } from "./AttendanceRoster";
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
  if (seconds < 60) return seconds < 1 ? "<1s" : Math.round(seconds) + "s";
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
      <button disabled={!!error || !changed}>Apply</button>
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

// The same column always means the same date, even across short months.
function DayStrip({ days, start, openDay }: { days: StudentDay[]; start: string; openDay?: (date: string) => void }) {
  const records = new Map(days.map((day) => [day.date, day]));
  return <span className="day-strip" data-interactive={!!openDay}>
    {monthCells(start.slice(0, 7)).map(({ day, date }) => {
      if (!day) return null;
      const record = records.get(day);
      const description = record && formatDayValue(day) + (record.seconds == null ? " · Unknown duration"
        : " · " + duration(record.seconds)) + (record.unpaired ? " · Incomplete" : "");
      if (openDay && record) return <button key={day} title={description} aria-label={description}
        data-date={day} onClick={() => openDay(day)}>{date}</button>;
      return <span key={day} data-present={!!record} title={description}>{openDay && date}</span>;
    })}
  </span>;
}

function Months({ days, range, openMonth, phone }: {
  days: StudentDay[]; range: Range; openMonth: (date: string) => void; phone?: boolean;
}) {
  const groups: StudentDay[][] = Array.from({ length: Number(range.end.slice(5, 7)) }, () => []);
  for (const day of days) groups[Number(day.date.slice(5, 7)) - 1].push(day);
  const max = Math.max(...groups.map((group) => group.length), 1);
  return (
    <section className="month-list" aria-label="Days attended by month">
      <div className="log-heading">
        <span>Month</span>
        {!phone && <span className="strip-scale">{[1, 5, 10, 15, 20, 25, 31].map((d) =>
          <span key={d} style={{ gridColumn: d }}>{d}</span>)}</span>}
        <span>Days</span><span>Recorded</span>
      </div>
      {groups.reverse().map((group, i) => {
        const date = shiftMonth(range.end, -i);
        const { stay, visits } = totals(group);
        return <button key={date} onClick={() => openMonth(date)} data-date={date}>
          <span>{shortMonth.format(new Date(date))}</span>
          {phone ? <span><i><b style={{ width: (group.length / max * 100) + "%" }} /></i>{group.length}</span>
            : <><DayStrip days={group} start={date} /><span>{group.length}</span></>}
          <span className="monthly-stay" data-partial={group.some((day) => day.unpaired)}>
            {group.length && !visits ? "Unknown" : stay}
          </span>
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
      {days.some((day) => day.unpaired) && <p><i /> Missing entry or exit</p>}
    </section>
  );
}

const time = (value: number | null) => value == null ? "—" : clock.format(value * 1000).slice(0, 5);

function VisitLog({ days, range, openDay }: { days: StudentDay[]; range: Range; openDay: (date: string) => void }) {
  const spansYears = range.start.slice(0, 4) !== range.end.slice(0, 4);
  return (
    <section className="visit-log" aria-label="Days attended">
      <div className="log-heading"><span>Date</span><span>First in</span><span>Last out</span><span className="visit-status">Visits</span><span>Recorded</span></div>
      {days.map((day) => (
        <button key={day.date} onClick={() => openDay(day.date)} data-date={day.date}
          aria-label={formatDayValue(day.date) + ", first entry " + time(day.first_entry) + ", last exit " + time(day.last_exit)
            + ", " + duration(day.seconds) + (day.unpaired ? ", incomplete" : "") + ", open day"}>
          <time dateTime={day.date}>{spansYears ? formatDayValue(day.date) : logDate.format(new Date(day.date))}</time>
          <span><small>First in </small>{time(day.first_entry)}</span>
          <span><small>Last out </small>{time(day.last_exit)}</span>
          <span className="visit-status" data-partial={day.unpaired > 0}
            title={day.unpaired ? day.unpaired + (day.unpaired === 1 ? " unmatched crossing" : " unmatched crossings") : undefined}>
            {day.unpaired && !day.visits && day.first_entry == null ? "Exit only"
              : day.unpaired && !day.visits && day.last_exit == null ? "Entry only"
              : day.unpaired ? (day.visits ? day.visits + " complete" : "Incomplete") : day.visits}
          </span>
          <strong>{day.unpaired > 0 && <i title="Missing entry or exit" />}{day.seconds == null ? "Unknown" : duration(day.seconds)}</strong>
          <Icon name="down" size={14} />
        </button>
      ))}
    </section>
  );
}

function StudentRecord({ label, days, range, period, openMonth, openDay, calendar, toggle, warning, students, pick, back, phone }: {
  students: Set<string>; pick: (label: string) => void; back: () => void; phone?: boolean;
  label: string; days: StudentDay[]; range: Range; period: Period; openMonth: (date: string) => void;
  openDay: (date: string) => void; calendar: boolean; toggle: () => void; warning?: string;
}) {
  const { visits, seconds, stay } = totals(days);
  const partial = days.filter((day) => day.unpaired).length;
  return (
    <section className="student-record" aria-label={label + " attendance"}>
      <div className="student-title">
        {phone ? <h2 title={label}>{label}</h2> : <><RegisterBack back={back} /><StudentTitle {...{ label, students, pick }} /></>}
        {period === "Month" && days.length > 0 && (
          <button onClick={toggle}><Icon name={calendar ? "menu" : "calendar"} />{calendar ? "List" : "Calendar"}</button>
        )}
      </div>
      {warning && <div role="alert">Partial results. {warning}</div>}
      {days.length === 0 ? <p>{warning ? "No data in the available records." : "No confirmed crossings in this period."}</p> : <>
        {!phone ? <div className="record-summary">
          <span><b>{days.length}</b> {days.length === 1 ? "day" : "days"} attended</span>
          <span><b>{visits}</b> complete {visits === 1 ? "visit" : "visits"}</span>
          {visits > 0 && <span><b>{stay}</b> recorded</span>}
          {visits > 1 && <span title="Average per complete visit"><b>{duration(seconds / visits)}</b> avg.</span>}
        </div> : <>
          <dl className="stay-summary">
            <div><dt>Days attended</dt><dd>{days.length}</dd></div>
            <div><dt>Time in room</dt><dd>{stay}</dd></div>
          </dl>
          <div className="stay-note">
            {visits > 1 && <p>{visits} visits · {duration(seconds / visits)} on average</p>}
            {visits === 1 && partial > 0 && <p>1 complete visit</p>}
            {partial > 0 && <details>
              <summary><i />{partial} {partial === 1 ? "incomplete day" : "incomplete days"}<Icon name="down" size={14} /></summary>
              <p>A confirmed entry or exit counts as attendance. Time includes only entries paired with an exit on the same day.</p>
            </details>}
          </div>
        </>}
        <div className="record-pages" key={calendar ? "calendar" : "list"}>
          {!phone && period === "Month" && !calendar && <DayStrip {...{ days, openDay }} start={range.start} />}
          {period === "Year" ? <Months {...{ days, range, openMonth, phone }} />
            : period === "Month" && calendar ? <StudentCalendar days={days} start={range.start} openDay={openDay} />
            : <VisitLog {...{ days, range, openDay }} />}
          {!phone && partial > 0 && !(period === "Month" && calendar) && <p className="partial-note">
            {partial} {partial === 1 ? "day has" : "days have"} missing entries or exits. Only complete visits count toward time.
          </p>}
        </div>
      </>}
    </section>
  );
}

export function AttendanceHistory({ period, range: requested, setRange, openMonth, openDay, student, pick, query, search, detail, calendar, toggle, focus,
  students, visible, phone, rosterNotice, filter, setFilter, back }: {
  back: () => void;
  filter: string; setFilter: (filter: string) => void;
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
  const people = Array.from(students, (label) => ({ label, days: records.get(label) ?? [] }));
  if (phone) people.sort((a, b) => b.days.length - a.days.length || a.label.localeCompare(b.label));
  const roster = phone || detail ? [] : people.map(({ label, days }) => {
    const { visits, stay, seconds } = totals(days);
    const incomplete = days.filter((d) => d.unpaired > 0).length;
    const unknown = !data || !!error || (data.warning && !days.length);
    return {
      label, attended: days.length > 0, incomplete: incomplete > 0,
      cells: <>
        <span>{unknown ? "—" : days.length}</span>
        <span>{unknown ? "—" : visits}</span>
        <span>{visits ? duration(seconds / visits) : "—"}</span>
        <small data-partial={!!incomplete} title={incomplete ? incomplete + " days with missing crossings" : undefined}>
          {loading ? "…" : error ? "—" : stay}
        </small>
      </>,
    };
  });
  const selected = student;
  const current = periodDates(period, today, today);
  const shift = (n: number) => setRange(periodDates(period, shiftMonth(start, period === "Year" ? 12 * n : n), today));
  const view = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!focus || !data) return;
    const item = Array.from(view.current?.querySelectorAll<HTMLButtonElement>("button[data-date],button[data-student]") ?? [])
      .find((el) => !detail ? el.dataset.student === focus : !el.closest(".day-strip") && el.dataset.date === focus);
    item?.focus({ preventScroll: true });
    item?.scrollIntoView?.({ block: "nearest" });
  }, [focus, !!data, phone, detail]);
  const nav = period === "Custom" ? phone ? <CustomDates range={range} apply={setRange} />
    : <RangePicker initialOpen={!focus} range={range} apply={setRange} /> : (
      <div className="period-nav">
        <h2>{period === "Year" ? start.slice(0, 4) : monthName.format(new Date(start))}</h2>
        <div className="week-arrows">
          <button aria-label={"Previous " + period.toLowerCase()} onClick={() => shift(-1)}><Icon name="down" /></button>
          <button aria-label={"Next " + period.toLowerCase()} disabled={start >= current.start} onClick={() => shift(1)}><Icon name="down" /></button>
        </div>
        {(!phone || start !== current.start) && <button disabled={start === current.start}
          onClick={() => setRange(current)}>This {period.toLowerCase()}</button>}
      </div>
    );
  const report = selected && <StudentRecord key={selected + start + end} label={selected} days={records.get(selected) ?? []}
    {...{ range, period, calendar, toggle, students, pick, back, phone }} warning={data?.warning}
    openMonth={(date) => { pick(selected); openMonth(date); }} openDay={(date) => openDay(selected, date)} />;
  const status = rosterNotice || loading ? <p role="status">{rosterNotice || "Checking attendance…"}</p>
    : error || !data ? <div role="alert">{error || "Couldn’t load attendance."} <button onClick={retry}>Try again</button></div>
    : null;
  if (!phone) return <>
    {nav}
    {detail ? <div className="history-view" ref={view}>
      {status || !students.has(student) ? <div className="record-unavailable">
        <RegisterBack back={back} />{status || <p role="status">Student unavailable.</p>}
      </div> : report}
    </div> : <AttendanceRoster rows={roster} {...{ query, search, pick, filter, setFilter }} current={focus}
        columns={<><span>Days</span><span>Visits</span><span>Avg. visit</span><span>Recorded</span></>}
        pending={loading} unavailable={!!error || !!data?.warning} notice={rosterNotice}
        message={!rosterNotice && (error ? status : data?.warning && <p role="alert">{data.warning}</p>)} />}
  </>;
  return <>
    {nav}
    {!detail && <StudentSearch query={query} search={search} />}
    {status || (detail && !students.has(student) ? <p role="status">This student is no longer on the roster.</p>
      : !people.length ? <p role="status">{query ? <>No matching students. <button onClick={() => search("")}>Clear search</button></> : "No students on the roster."}</p>
      : <div className="history-view" ref={view}>
          {detail ? report : <>
            {data?.warning && <div role="alert">Partial results. {data.warning}</div>}
            <section className="history-roster" aria-label="Students by days attended">
              <h3><span>Student</span><span>Days</span><span>Time in room</span></h3>
              {people.map(({ label, days }) => (
                <button key={label} data-student={label} onClick={() => pick(label)}>
                  <span>{label}</span><b>{data?.warning && !days.length ? "—" : days.length}</b>
                  <span>{totals(days).stay}</span><Icon name="down" size={15} />
                </button>
              ))}
            </section>
          </>}
        </div>)}
  </>;
}

function RangePicker({ initialOpen, range, apply }: { initialOpen: boolean; range: Range; apply: (dates: Range) => void }) {
  const [expanded, expand] = useState(initialOpen);
  const picker = useRef<HTMLDivElement>(null);
  function close() {
    expand(false);
    picker.current?.querySelector("button")?.focus();
  }
  useLayoutEffect(() => {
    if (!expanded) return;
    function outside(event: Event) {
      if (!picker.current?.contains(event.target as Node)) expand(false);
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    picker.current?.querySelector("input")?.focus();
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [expanded]);
  return (
    <div className="range-picker" ref={picker} onKeyDown={(event) => { if (expanded && event.key === "Escape") { event.stopPropagation(); close(); } }}>
      <button className="date-picker" aria-expanded={expanded} onClick={() => expand(!expanded)}>
        <span>{formatDayValue(range.start)} – {formatDayValue(range.end)}</span><Icon name="down" size={15} />
      </button>
      {expanded && <CustomDates range={range} apply={(dates) => { apply(dates); close(); }} />}
    </div>
  );
}
