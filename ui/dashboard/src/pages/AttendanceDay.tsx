import { useState } from "react";
import { clock, Icon } from "../common";
import {
  attendanceEvidenceGroups, attendanceEventTitle, attendanceTimelineMoments, unnamedActivity,
} from "../lib/attendance";
import type { AttendanceEvent } from "../types";
import type { Day, Moment } from "./Attendance";
import { duration } from "./AttendanceHistory";

type Person = Day["rows"][number];
type Open = (moment: Moment) => void;
type Crossing = NonNullable<Day["crossings"]>[number];
const time = (at: number) => clock.format(at * 1000);

export function daySummary(person: Person) {
  let entries = 0, exits = 0, visits = 0;
  for (const event of person.events) {
    if (event.kind === "entered") entries++;
    if (event.kind === "exited") exits++;
    if (event.visit_seconds != null) visits++;
  }
  const missingExits = entries - visits;
  const missingEntries = exits - visits;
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
  return { status, visits, missing };
}

function playEvent(event: AttendanceEvent, person: string, open: Open) {
  open({
    at: event.occurred_at!, person, session: event.recording_session_id,
    seconds: event.recording_at_seconds,
  });
}

function Observations({ events, person, open }: { events: AttendanceEvent[]; person: string; open: Open }) {
  return (
    <div className="observations">
      {attendanceEvidenceGroups(events).map((group, i) => {
        const first = group[0];
        const title = attendanceEventTitle(first.kind);
        const key = first.event_id ?? i;
        const rows = group.map((event, j) => {
          const source = event.historical_source?.startsWith("recording") ? "Recording" : "Journal";
          return (
            <button key={event.event_id ?? i + ":" + j} onClick={() => playEvent(event, person, open)}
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

function Sources({ events, person, open }: { events: AttendanceEvent[]; person: string; open: Open }) {
  const [expanded, expand] = useState(false);
  return (
    <div className="source-times">
      <button className="disclosure" aria-expanded={expanded} onClick={() => expand(!expanded)}>
        <Icon name="down" size={14} />{events.length} {events.length === 1 ? "observation" : "observations"}
      </button>
      {expanded && <Observations {...{ events, person, open }} />}
    </div>
  );
}

function Activity({ person, open, visits }: { person: Person; open: Open; visits: number }) {
  const moments = attendanceTimelineMoments(person.events).reverse();
  const [selected, select] = useState("");
  const play: Open = (moment) => {
    select(String(moment.at));
    open(moment);
  };
  return (
    <ol className="day-log" aria-label={person.label + " activity"}>
      {moments.map((moment) => {
        const { event, events, title, transitionAt } = moment;
        const confirmed = event.kind === "entered" || event.kind === "exited";
        const manual = event.certainty === "manual" || event.historical_source === "recording_manual";
        const at = event.occurred_at!;
        // A handoff has no exact crossing. Expose its source times, never seek a made-up crossing.
        const supporting = transitionAt ? events : events.filter((e) => e !== event);
        return (
          <li key={moment.id} data-crossing={confirmed}>
            <div className="event-line">
              <time>{time(transitionAt ?? at)}</time>
              <span>{title}{manual && " · Manual"}{transitionAt && " · Unconfirmed"}</span>
              {visits > 1 && event.visit_seconds != null && <small>{duration(event.visit_seconds)}</small>}
              {!transitionAt && <button aria-label={"Play " + title + " at " + time(at)}
                aria-pressed={selected === String(at)} onClick={() => playEvent(event, person.label, play)}>
                <Icon name="play" size={16} />
              </button>}
            </div>
            {supporting.length > 0 && <Sources events={supporting} person={person.label} open={play} />}
          </li>
        );
      })}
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

export function DayRecord({ day, person, unnamed, open, previous, back }: {
  day: Day; person?: Person; unnamed: boolean; open: Open; previous?: React.ReactNode; back?: React.ReactNode;
}) {
  const summary = person && daySummary(person);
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
