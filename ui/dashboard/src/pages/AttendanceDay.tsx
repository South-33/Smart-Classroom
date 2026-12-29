import { useState } from "react";
import { clock, Icon } from "../common";
import {
  attendanceEvidenceGroups, attendanceEventTitle, attendanceTimelineMoments, unnamedActivity,
} from "../lib/attendance";
import type { AttendanceEvent, StudentDay } from "../types";
import type { Day, Moment } from "./Attendance";
import { StudentTitle, type RosterEntry } from "./AttendanceRoster";
import { duration } from "./AttendanceHistory";

type Person = Day["rows"][number];
type Open = (moment: Moment) => void;
type Crossing = NonNullable<Day["crossings"]>[number];
const time = (at: number) => clock.format(at * 1000);

type Interval = { start: number; end: number; missing?: "entry" | "exit" };

function daySummary(person: Person) {
  const intervals: Interval[] = [];
  let visits = 0, missingEntries = 0, missingExits = 0;
  for (const event of person.events) {
    const at = event.occurred_at!;
    if (event.kind === "entered") {
      intervals.push({ start: at, end: at, missing: "exit" });
      missingExits++;
    } else if (event.kind === "exited") {
      const last = intervals.at(-1);
      // The server owns pairing. An unpaired crossing is only a tick, never an inferred stay.
      if (event.visit_seconds != null && last?.missing === "exit") {
        last.end = at;
        last.missing = undefined;
        missingExits--;
        visits++;
      } else {
        intervals.push({ start: at, end: at, missing: "entry" });
        missingEntries++;
      }
    }
  }
  let status = "";
  if (person.insideNow) status = "Inside now";
  else if (missingEntries && missingExits) status = "Unpaired";
  else if (missingExits) status = "No exit";
  else if (missingEntries) status = "No entry";
  else if (person.review || person.status === "sighting") status = person.statusLabel;
  else if (!person.seen) status = "No activity";
  const missing = [
    missingEntries && missingEntries + (missingEntries === 1 ? " missing entry" : " missing entries"),
    missingExits && missingExits + (missingExits === 1 ? " missing exit" : " missing exits"),
  ].filter(Boolean).join(" · ");
  return { status, visits, missing, intervals };
}

function VisitStrip({ intervals, from, to }: { intervals: Interval[]; from: number; to: number }) {
  const percent = (span: number) => span / (to - from) * 100 + "%";
  const x = (at: number) => percent(at - from);
  return (
    <svg className="visit-strip" width="100%" height="16" aria-hidden="true">
      <line x1="0" y1="8" x2="100%" y2="8" stroke="var(--hair)" />
      {intervals.map(({ start, end, missing }, i) => missing ? (
        <line key={i} x1={x(start)} x2={x(start)} y1="1" y2="15" stroke="#a0652e" strokeWidth="2">
          <title>{time(start)} · Missing {missing}</title>
        </line>
      ) : (
        <rect key={i} x={x(start)} y="4" height="8" fill="currentColor"
          style={{ width: "max(2px, " + percent(end - start) + ")" }}>
          <title>{time(start)} – {time(end)}</title>
        </rect>
      ))}
    </svg>
  );
}

// Use the whole roster for the axis so filtering never changes what a bar means.
export function dayRoster(day: Day) {
  let first = Infinity, last = -Infinity;
  const summaries = day.rows.map((person) => {
    const summary = daySummary(person);
    for (const { start, end } of summary.intervals) {
      first = Math.min(first, start);
      last = Math.max(last, end);
    }
    return { person, summary };
  });
  const from = Math.floor(first / 3600) * 3600;
  const to = (Math.floor(last / 3600) + 1) * 3600;
  const axis = first <= last && (
    <div className="visit-axis" aria-label="Visit times">
      <time>{time(from).slice(0, 5)}</time>
      <time>{time(to).slice(0, 5) === "00:00" ? "24:00" : time(to).slice(0, 5)}</time>
    </div>
  );
  const entries: RosterEntry[] = summaries.map(({ person, summary }) => {
    const { status, visits, missing, intervals } = summary;
    const entered = intervals.find((v) => v.missing !== "entry")?.start;
    const exited = intervals.slice().reverse().find((v) => v.missing !== "exit")?.end;
    const stamp = (at?: number) => at == null ? "—" : time(at).slice(0, 5);
    const value = visits ? duration(person.stay) : "—";
    const activity = day.notice && !person.events.length ? "Unknown" : status;
    return {
      label: person.label, attended: person.seen, incomplete: !!missing,
      cells: <>
        {intervals.length ? <>
          <time>{entered == null ? "No entry" : stamp(entered)}</time>
          <time>{exited == null ? person.insideNow ? "Inside" : "No exit" : stamp(exited)}</time>
          <span className="visit-plot"><VisitStrip {...{ intervals, from, to }} /></span>
        </> : <span className="no-crossing">{day.namedLoading ? "…" : activity}</span>}
        <small data-partial={!!missing && !person.insideNow} title={missing || undefined}>
          {day.namedLoading ? "…" : value}
        </small>
      </>,
    };
  });
  return { entries, axis, summaries };
}

function playEvent(event: AttendanceEvent, person: string, open: Open) {
  open({
    at: event.occurred_at!, person, session: event.recording_session_id,
    seconds: event.recording_at_seconds,
  });
}

type ObservationProps = { events: AttendanceEvent[]; person: string; open: Open; selected?: number };

function Observations({ events, ...props }: ObservationProps) {
  if (events.length <= 12) return <ObservationTimes events={events} {...props} />;
  const hours = byHour(events);
  return (
    <div className="observation-hours">
      {Array.from(hours, ([hour, group]) => (
        <details key={hour}>
          <summary><time>{hour}</time>
            <span>{group.length} {group.length === 1 ? "observation" : "observations"}</span>
            <Icon name="down" size={15} />
          </summary>
          <ObservationTimes events={group} {...props} />
        </details>
      ))}
    </div>
  );
}

function ObservationTimes({ events, person, open, selected }: ObservationProps) {
  // Label each camera run once. Keep every original timestamp and source accessible.
  const runs: AttendanceEvent[][][] = [];
  for (const group of attendanceEvidenceGroups(events)) {
    const current = runs.at(-1);
    if (current && current[0][0].kind === group[0].kind) current.push(group);
    else runs.push([group]);
  }
  return (
    <div className="observations">
      {runs.map((run, index) => {
        const title = attendanceEventTitle(run[0][0].kind);
        return <section key={index}>
          <h3>{title}</h3>
          <div className="clip-times">
            {run.map((group, i) => {
              const clips = group.map((event, j) => {
                const source = event.historical_source?.startsWith("recording") ? "Recording" : "Journal";
                const stamp = time(event.occurred_at!);
                return (
                  <button key={event.event_id ?? i + ":" + j} aria-pressed={selected === event.occurred_at}
                    title={source + " · " + stamp} onClick={() => playEvent(event, person, open)}
                    aria-label={"Play " + title + " at " + stamp + " · " + source}>
                    <time>{stamp}</time><Icon name="play" size={12} />
                  </button>
                );
              });
              if (group.length === 1) return clips[0];
              return <details key={group[0].event_id ?? i}>
                <summary><time>{time(group[0].occurred_at!)}</time>
                  <span aria-label={group.length + " times"}>×{group.length}</span><Icon name="down" size={12} />
                </summary>
                {clips}
              </details>;
            })}
          </div>
        </section>;
      })}
    </div>
  );
}

type ActivityMoment = ReturnType<typeof attendanceTimelineMoments>[number];

function ActivityItem({ moment, person, open, visits, selected, showSupporting }: {
  showSupporting: boolean;
  moment: ActivityMoment; person: string; open: Open; visits: number; selected?: number;
}) {
  const [expanded, expand] = useState(false);
  const { event, events, title, transitionAt } = moment;
  const confirmed = event.kind === "entered" || event.kind === "exited";
  const manual = event.certainty === "manual" || event.historical_source === "recording_manual";
  const at = event.occurred_at!;
  // A handoff has no exact crossing. Expose source times, never seek a made-up crossing.
  const supporting = !showSupporting ? [] : transitionAt ? events : events.filter((e) => e !== event);
  function close(item: HTMLLIElement) {
    // When closing a long list from its pinned header, keep that event at the same height.
    const log = item.parentElement;
    if (log) {
      const delta = item.getBoundingClientRect().top - log.getBoundingClientRect().top;
      if (delta < 0) log.scrollTop += delta;
    }
    item.querySelector<HTMLButtonElement>(".disclosure")?.focus({ preventScroll: true });
    expand(false);
  }
  return (
    <li data-crossing={confirmed} data-kind={event.kind} onKeyDown={(e) => {
      if (expanded && e.key === "Escape") {
        e.stopPropagation();
        close(e.currentTarget);
      }
    }}>
      <div className="event-head">
        <div className="event-line">
          <time>{time(transitionAt ?? at)}</time>
          <svg className="passage-mark" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            {confirmed ? <path d="M3 9H15M10 4l5 5-5 5" /> : <rect x="6" y="6" width="6" height="6" />}
          </svg>
          <span>{title}{manual && " · Manual"}{transitionAt && " · Unconfirmed"}</span>
          {visits > 1 && event.visit_seconds != null && <small>{duration(event.visit_seconds)}</small>}
          {!transitionAt && <button aria-label={"Play " + title + " at " + time(at)}
            aria-pressed={selected === at} onClick={() => playEvent(event, person, open)}>
            <Icon name="play" size={16} />
          </button>}
        </div>
        {supporting.length > 0 && (
          <div className="source-times">
            <button className="disclosure" aria-expanded={expanded}
              onClick={(e) => expanded ? close(e.currentTarget.closest("li")!) : expand(true)}>
              {supporting.length} {supporting.length === 1 ? "observation" : "observations"}<Icon name="down" size={14} />
            </button>
          </div>
        )}
      </div>
      {expanded && <Observations events={supporting} {...{ person, open, selected }} />}
    </li>
  );
}

export function StudentActivity({ person, open, summary = daySummary(person) }: {
  person: Person; open: Open; summary?: ReturnType<typeof daySummary>;
}) {
  const { visits, missing } = summary;
  const moments = attendanceTimelineMoments(person.events).reverse();
  // Lead with confirmed crossings. Camera sightings are evidence, never extra visits.
  const crossings = moments.filter(({ event }) => event.kind === "entered" || event.kind === "exited");
  const evidence = crossings.length ? person.events.filter((event) =>
    event.kind !== "entered" && event.kind !== "exited") : [];
  const [selected, select] = useState<number>();
  const [expanded, expand] = useState(false);
  const play: Open = (moment) => {
    select(moment.at);
    open(moment);
  };
  return (
    <ol className="day-log" aria-label={person.label + " activity"}>
      {(crossings.length ? crossings : moments).map((moment) => (
        <ActivityItem key={moment.id} moment={moment} selected={selected} visits={visits}
          person={person.label} open={play} showSupporting={!crossings.length} />
      ))}
      {missing && !person.insideNow && <li className="incomplete-visit">{missing}</li>}
      {evidence.length > 0 && <li>
        <details className="supporting" onToggle={(e) => expand(e.currentTarget.open)}>
          <summary>{evidence.length} {evidence.length === 1 ? "observation" : "observations"}
            <Icon name="down" size={16} />
          </summary>
          {expanded && <Observations events={evidence} person={person.label} open={play} selected={selected} />}
        </details>
      </li>}
    </ol>
  );
}

function CrossingButton({ event, open }: { event: Crossing; open: Open }) {
  return (
    <button className="crossing-time" onClick={() => open({
      at: event.occurred_at, session: event.session_id, seconds: event.recording_at_seconds,
    })}>
      <time>{time(event.occurred_at)}</time><span>{event.direction === "entry" ? "Entry" : "Exit"}</span>
      <Icon name="play" size={15} />
    </button>
  );
}

export function CrossingList({ events, open }: { events: Crossing[]; open: Open }) {
  return (
    <div className="crossing-list">
      {unnamedActivity(events).map((batch) => {
        const first = batch[0];
        if (batch.length === 1) return <CrossingButton key={first.event_id} event={first} open={open} />;
        return (
          <details key={first.event_id}>
            <summary><time>{time(first.occurred_at)}</time>
              <span>{batch.length} {first.direction === "entry" ? "entries" : "exits"} through {time(batch.at(-1)!.occurred_at)}</span>
              <Icon name="down" size={16} />
            </summary>
            {batch.map((event) => <CrossingButton key={event.event_id} event={event} open={open} />)}
          </details>
        );
      })}
    </div>
  );
}

function byHour<T extends { occurred_at?: number }>(events: T[]) {
  const hours = new Map<string, T[]>();
  for (const event of events) {
    const hour = time(event.occurred_at!).slice(0, 2) + ":00";
    if (!hours.has(hour)) hours.set(hour, []);
    hours.get(hour)!.push(event);
  }
  return hours;
}

function UnnamedLog({ events, open }: { events: Crossing[]; open: Open }) {
  const hours = byHour(events);
  const entries = events.filter((event) => event.direction === "entry").length;
  const exits = events.length - entries;
  return (
    <>
      <p>{entries} {entries === 1 ? "entry" : "entries"} · {exits} {exits === 1 ? "exit" : "exits"}</p>
      <div className="unnamed-log">
        {Array.from(hours, ([hour, crossings]) => (
          <section key={hour}>
            <h3>{hour}</h3>
            <CrossingList events={crossings} open={open} />
          </section>
        ))}
      </div>
    </>
  );
}

export function ReportDifference({ day, report, person }: { day: Day; report: StudentDay; person?: Person }) {
  if (!person || day.namedLoading || day.notice || report.label !== person.label || report.date !== day.date) return null;
  const visits = person.events.filter((event) => event.visit_seconds != null).length;
  if (report.visits === visits && Math.abs((report.seconds ?? 0) - person.stay) < 1) return null;
  return <p role="status" className="report-difference">
    History shows {report.visits ? duration(report.seconds) + (report.visits === 1 ? " in one visit" : " across " + report.visits + " visits") : "no complete visits"}.
    {" "}{visits ? "Daily events show a different total." : "No matching entry and exit appear in the daily events."}
  </p>;
}

export function DayRecord({ day, record, report, unnamed, open, previous, back, students, pick }: {
  students: Set<string>; pick: (label: string) => void;
  day: Day; report?: StudentDay; record?: ReturnType<typeof dayRoster>["summaries"][number]; unnamed: boolean; open: Open; previous?: React.ReactNode; back?: React.ReactNode;
}) {
  const { person, summary } = record ?? {};
  const loading = unnamed ? day.unnamedLoading : day.namedLoading;
  const visits = summary?.visits ?? 0;
  const note = person && !person.seen && !person.insideNow ? "No confirmed entry or exit"
    : person?.insideNow || !summary?.missing ? summary?.status : "";
  return (
    <section className="day-record">
      <div className="student-title">
        {back}
        {unnamed ? <h2>Unnamed crossings</h2> : <StudentTitle label={person?.label ?? ""} {...{ students, pick }} />}
      </div>
      {report && !unnamed && <ReportDifference {...{ day, report, person }} />}
      {day.notice && <p role="alert">{day.notice}</p>}
      {loading ? <p role="status">Checking attendance…</p>
        : unnamed ? <>
          {day.crossings?.length ? <UnnamedLog events={day.crossings} open={open} />
            : <p>{day.crossings ? "No unnamed crossings." : "Crossings unavailable."}</p>}
        </> : !person ? null : !person.events.length ? <>
          {!day.notice && <p>{person.insideNow ? "Inside now. No crossing recorded." : "No activity recorded for this day."}</p>}
          {previous}
        </> : <>
          {(visits > 0 || note) && <div className="day-total">
            {visits > 0 && <><strong>{duration(person.stay)}</strong> recorded{visits > 1 && " across " + visits + " visits"}</>}
            {note && <span>{visits > 0 && " · "}{note}</span>}
          </div>}
          <StudentActivity key={day.date + person.id} {...{ person, open, summary }} />
        </>}
    </section>
  );
}
