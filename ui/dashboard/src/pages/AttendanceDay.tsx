import { useState } from "react";
import { clock, Icon } from "../common";
import {
  attendanceEvidenceGroups, attendanceEventTitle, attendanceTimelineMoments, unnamedActivity,
} from "../lib/attendance";
import type { AttendanceEvent } from "../types";
import type { Day, Moment } from "./Attendance";
import type { RosterEntry } from "./AttendanceRoster";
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
  else if (missingEntries && missingExits) status = "Incomplete";
  else if (missingExits) status = "No exit";
  else if (missingEntries) status = "No entry";
  else if (person.review) status = "Review";
  else if (person.status === "sighting") status = "Sighting only";
  else if (!person.seen) status = "No crossing";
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
    <svg className="visit-strip" width="100%" height="10" aria-hidden="true">
      <line x2="100%" y1="5" y2="5" stroke="var(--hair)" />
      {intervals.map(({ start, end, missing }, i) => missing ? (
        <line key={i} x1={x(start)} x2={x(start)} y1="1" y2="9" stroke="#a0652e" strokeWidth="2">
          <title>{time(start)} · Missing {missing}</title>
        </line>
      ) : (
        <rect key={i} x={x(start)} y="3.5" height="3" fill="currentColor"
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
    const value = visits ? duration(person.stay) : status === "No crossing" ? "—" : status;
    return {
      label: person.label, attended: person.seen, incomplete: !!missing,
      value: person.insideNow ? "Inside now" : day.notice && !person.events.length ? "Unknown" : value,
      strip: axis && <VisitStrip {...{ intervals, from, to }} />,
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

function Observations({ events, person, open, selected }: { events: AttendanceEvent[]; person: string; open: Open; selected?: number }) {
  return (
    <div className="observations">
      {attendanceEvidenceGroups(events).map((group, i) => {
        const first = group[0];
        const title = attendanceEventTitle(first.kind);
        const key = first.event_id ?? i;
        const rows = group.map((event, j) => {
          const source = event.historical_source?.startsWith("recording") ? "Recording" : "Journal";
          return (
            <button key={event.event_id ?? i + ":" + j} aria-pressed={selected === event.occurred_at} onClick={() => playEvent(event, person, open)}
              aria-label={"Play " + title + " at " + time(event.occurred_at!) + " · " + source}>
              <time>{time(event.occurred_at!)}</time>
              <span>{group.length > 1 ? source : title}</span>
              <Icon name="play" size={14} />
            </button>
          );
        });
        if (group.length === 1) return rows[0];
        return (
          <details key={key}>
            <summary>
              <time>{time(first.occurred_at!)}</time><span>{title} · {group.length} times</span><Icon name="down" size={14} />
            </summary>
            {rows}
          </details>
        );
      })}
    </div>
  );
}

type ActivityMoment = ReturnType<typeof attendanceTimelineMoments>[number];

function ActivityItem({ moment, person, open, visits, selected }: {
  moment: ActivityMoment; person: string; open: Open; visits: number; selected?: number;
}) {
  const [expanded, expand] = useState(false);
  const { event, events, title, transitionAt } = moment;
  const confirmed = event.kind === "entered" || event.kind === "exited";
  const manual = event.certainty === "manual" || event.historical_source === "recording_manual";
  const at = event.occurred_at!;
  // A handoff has no exact crossing. Expose source times, never seek a made-up crossing.
  const supporting = transitionAt ? events : events.filter((e) => e !== event);
  function close(item: HTMLLIElement) {
    // When closing a long list from its pinned header, keep that event at the same height.
    const log = item.parentElement!;
    const delta = item.getBoundingClientRect().top - log.getBoundingClientRect().top;
    if (delta < 0) log.scrollTop += delta;
    item.querySelector<HTMLButtonElement>(".disclosure")?.focus({ preventScroll: true });
    expand(false);
  }
  return (
    <li data-crossing={confirmed} data-kind={event.kind} onKeyDown={(e) => {
      if (expanded && e.key === "Escape") close(e.currentTarget);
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

function Activity({ person, open, visits }: { person: Person; open: Open; visits: number }) {
  const moments = attendanceTimelineMoments(person.events).reverse();
  const [selected, select] = useState<number>();
  const play: Open = (moment) => {
    select(moment.at);
    open(moment);
  };
  return (
    <ol className="day-log" aria-label={person.label + " activity"}>
      {moments.map((moment) => (
        <ActivityItem key={moment.id} {...{ moment, selected, visits }} person={person.label} open={play} />
      ))}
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

function UnnamedLog({ events, open }: { events: Crossing[]; open: Open }) {
  const hours = new Map<string, Crossing[]>();
  for (const event of events) {
    const hour = time(event.occurred_at).slice(0, 2) + ":00";
    if (!hours.has(hour)) hours.set(hour, []);
    hours.get(hour)!.push(event);
  }
  const entries = events.filter((event) => event.direction === "entry").length;
  const exits = events.length - entries;
  return (
    <>
      <p>{entries} {entries === 1 ? "entry" : "entries"} · {exits} {exits === 1 ? "exit" : "exits"}</p>
      <div className="unnamed-log">
        {Array.from(hours, ([hour, crossings]) => (
          <section key={hour}>
            <h3>{hour}</h3>
            {unnamedActivity(crossings).map((batch) => {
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
          </section>
        ))}
      </div>
    </>
  );
}

export function DayRecord({ day, record, unnamed, open, previous, back }: {
  day: Day; record?: ReturnType<typeof dayRoster>["summaries"][number]; unnamed: boolean; open: Open; previous?: React.ReactNode; back?: React.ReactNode;
}) {
  const { person, summary } = record ?? {};
  const loading = unnamed ? day.unnamedLoading : day.namedLoading;
  const visits = summary?.visits ?? 0;
  const note = person?.insideNow ? summary?.status : summary?.missing || summary?.status;
  return (
    <section className="day-record">
      <div className="student-title">
        <h2 title={unnamed ? undefined : person?.label}>{unnamed ? "Unnamed crossings" : person?.label}</h2>
        {back}
      </div>
      {day.notice && <p role="alert">{day.notice}</p>}
      {loading ? <p role="status">Checking attendance…</p>
        : unnamed ? <>
          {day.crossings?.length ? <UnnamedLog events={day.crossings} open={open} />
            : <p>{day.crossings ? "No unnamed crossings." : "Crossings unavailable."}</p>}
        </> : !person ? null : !person.events.length ? <>
          {!day.notice && <p>{person.insideNow ? "Inside now. No crossing recorded." : "No activity recorded for this day."}</p>}
          {previous}
        </> : <>
          <div className="day-total">
            {visits > 0 && <><strong>{duration(person.stay)}</strong> in room{visits > 1 && " across " + visits + " visits"}</>}
            {note && <span>{visits > 0 && " · "}{note}</span>}
          </div>
          <Activity key={day.date + person.id} {...{ person, open, visits }} />
        </>}
    </section>
  );
}
