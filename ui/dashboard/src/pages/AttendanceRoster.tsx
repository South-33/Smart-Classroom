import { useLayoutEffect, useRef, type ReactNode } from "react";
import { Icon } from "../common";

export function StudentSearch({ query, search }: { query: string; search: (value: string) => void }) {
  return (
    <label className="student-search">
      <Icon name="search" />
      <input type="search" aria-label="Find student" placeholder="Find student" value={query}
        onChange={(e) => search(e.target.value)} />
    </label>
  );
}

export type RosterEntry = {
  label: string;
  attended: boolean;
  incomplete: boolean;
  cells: ReactNode;
};

export function RegisterBack({ back, label = "Back to students" }: { back: () => void; label?: string }) {
  return <button className="register-back" aria-label={label} title={label} onClick={back}>
    <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
      <path d="M11 4 3 12l8 8M3 12h18" />
    </svg>
  </button>;
}

export function StudentTitle({ label, students, pick }: {
  label: string; students: Set<string>; pick: (label: string) => void;
}) {
  return <h2 className="student-picker" aria-label={label}>
    <span title={label}>{label}</span>
    {students.size > 1 && <>
      <Icon name="down" size={16} />
      <select aria-label="Switch student" value={label} onChange={(e) => pick(e.target.value)}>
        {Array.from(students).sort((a, b) => a.localeCompare(b)).map((name) => <option key={name}>{name}</option>)}
      </select>
    </>}
  </h2>;
}

export function AttendanceRoster({ rows, columns, query, search, current, pick, filter, setFilter, pending, notice,
  unavailable, children, day, message }: {
  rows: RosterEntry[]; columns: ReactNode; query: string; search: (query: string) => void;
  current: string; pick: (label: string) => void; filter: string; setFilter: (value: string) => void;
  pending?: boolean; unavailable?: boolean; notice?: string; day?: boolean; children?: ReactNode; message?: ReactNode;
}) {
  const list = useRef<HTMLDivElement>(null);
  const visible = rows.filter((row) => filter === "all" || (filter === "confirmed" ? row.attended
    : filter === "incomplete" ? row.incomplete : !row.attended)).sort((a, b) => a.label.localeCompare(b.label));
  const attended = rows.filter((row) => row.attended).length;
  useLayoutEffect(() => {
    if (!current) return;
    const target = [...(list.current?.querySelectorAll<HTMLButtonElement>("[data-student]") ?? [])]
      .find((el) => el.dataset.student === current);
    target?.focus({ preventScroll: true });
    target?.scrollIntoView?.({ block: "nearest" });
  }, [current]);

  return (
    <section className="register" aria-label="Students" data-day-view={!!day}>
      <div className="register-tools">
        <div className="register-count">
          {pending ? "Loading…" : unavailable || notice ? "Students" : filter !== "all" || query.trim()
            ? visible.length + (visible.length === 1 ? " student" : " students")
            : <><b>{attended} of {rows.length}</b> {day ? "confirmed" : "attended"}</>}
        </div>
        {children}
        <select aria-label="Student attendance" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="all">All students</option>
          <option value="confirmed">{day ? "Confirmed" : "Attended"}</option>
          <option value="incomplete">Incomplete</option>
          <option value="missing">{day ? "No crossing" : "No attendance"}</option>
        </select>
        <StudentSearch {...{ query, search }} />
      </div>
      {message}
      <div className="register-list" ref={list} onKeyDown={(event) => {
        if (!(event.target instanceof HTMLButtonElement) || !event.target.dataset.student) return;
        const next = event.key === "ArrowDown" ? event.target.nextElementSibling
          : event.key === "ArrowUp" ? event.target.previousElementSibling : null;
        if (next instanceof HTMLButtonElement) {
          event.preventDefault();
          next.focus();
        }
      }}>
        <div className="register-columns"><span>Student</span>{columns}</div>
        {notice ? <p role="status">{notice}</p> : visible.length ? visible.map((row) => (
          <button key={row.label} className="register-row" data-student={row.label} onClick={() => pick(row.label)}>
            <strong title={row.label}>{row.label}</strong>
            {row.cells}
            <Icon name="down" size={15} />
          </button>
        )) : !pending && !unavailable && <p role="status">
          {query || filter !== "all" ? <>No matching students. <button onClick={() => { search(""); setFilter("all"); }}>Clear filters</button></>
            : "No students on the roster."}
        </p>}
        {!day && !pending && visible.some((row) => row.incomplete) &&
          <p className="missing-key">Missing entry or exit. Time includes complete visits only.</p>}
      </div>
    </section>
  );
}
