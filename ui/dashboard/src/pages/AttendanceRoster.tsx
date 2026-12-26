import { useLayoutEffect, useRef, type ReactNode } from "react";
import { Icon } from "../common";

export function StudentSearch({ query, search }: { query: string; search: (value: string) => void }) {
  return (
    <label className="student-search">
      <Icon name="search" />
      <input type="search" aria-label="Find student" placeholder="Search students" value={query}
        onChange={(e) => search(e.target.value)} />
    </label>
  );
}

export type RosterEntry = {
  label: string;
  attended: boolean;
  incomplete: boolean;
  value: string;
};

export function AttendanceRoster({ rows, query, search, current, pick, filter, setFilter, pending, notice, unavailable, children }: {
  rows: RosterEntry[]; query: string; search: (query: string) => void;
  current: string; pick: (label: string) => void; filter: string; setFilter: (value: string) => void;
  pending?: boolean; unavailable?: boolean; notice?: string; children?: ReactNode;
}) {
  const attended = rows.filter((row) => row.attended).length;
  const selected = useRef<HTMLButtonElement>(null);
  useLayoutEffect(() => {
    selected.current?.scrollIntoView?.({ block: "nearest" });
  }, [current, filter, query]);
  return (
    <aside className="attendance-roster" aria-label="Students">
      <StudentSearch {...{ query, search }} />
      <div className="roster-filter">
        <select aria-label="Student attendance" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="all">All students</option>
          <option value="confirmed">Attended</option>
          <option value="incomplete">Incomplete</option>
          <option value="missing">No crossing</option>
        </select>
        <span title="Students with a confirmed entry or exit in this list">
          {pending ? "…" : unavailable || notice ? "—" : attended + " / " + rows.length}
        </span>
      </div>
      <div className="roster-scroll">
        {notice ? <p role="status">{notice}</p> : rows.length ? rows.map((row) => (
          <button key={row.label} data-student={row.label} aria-pressed={current === row.label}
            ref={current === row.label ? selected : null} onClick={() => pick(row.label)}>
            <span title={row.label}>{row.label}</span>
            <small data-muted={!row.attended} title={row.incomplete ? "Missing entry or exit" : undefined}>
              {pending ? "…" : row.value}
            </small>
          </button>
        )) : !pending && (!unavailable || !!query) && <p role="status">
          {query || filter !== "all" ? <>No matches. <button onClick={() => { search(""); setFilter("all"); }}>Clear filters</button></>
            : "No students on the roster."}
        </p>}
      </div>
      {children}
    </aside>
  );
}

export function filterRoster(entries: RosterEntry[], filter: string) {
  return entries.filter((row) =>
    filter === "all" || (filter === "confirmed" ? row.attended : filter === "incomplete" ? row.incomplete : !row.attended),
  ).sort((a, b) => a.label.localeCompare(b.label));
}
