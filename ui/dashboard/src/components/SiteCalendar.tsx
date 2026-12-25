import type { ReactNode } from "react";
import { MonthNavigator, formatDayValue } from "./MonthNavigator";
import { siteDayValue } from "../lib/siteTime";

export interface CalendarCell {
  tone?: "" | "tone-1" | "tone-2";
  aria: string;
  content: ReactNode;
}

export function monthCells(month: string): Array<{ day: string | null; date: number | null }> {
  const [year, monthNumber] = month.split("-").map(Number);
  if (!year || !monthNumber) return [];
  const count = new Date(Date.UTC(year, monthNumber, 0)).getUTCDate();
  const mondayOffset = (new Date(Date.UTC(year, monthNumber - 1, 1)).getUTCDay() + 6) % 7;
  const cells: Array<{ day: string | null; date: number | null }> = Array.from(
    { length: mondayOffset },
    () => ({ day: null, date: null }),
  );
  for (let index = 0; index < count; index += 1) {
    cells.push({
      day: `${month}-${String(index + 1).padStart(2, "0")}`,
      date: index + 1,
    });
  }
  return cells;
}

export function SiteCalendar({
  month,
  selectedDay,
  meta,
  children,
  onMonthChange,
  onDayChange,
  cell,
  loading = false,
  ariaLabel = "Calendar",
}: {
  month: string;
  selectedDay: string;
  meta: ReactNode;
  children?: ReactNode;
  onMonthChange: (month: string) => void;
  onDayChange: (day: string) => void;
  cell: (day: string) => CalendarCell;
  loading?: boolean;
  ariaLabel?: string;
}) {
  const today = siteDayValue();
  return (
    <section className="card" aria-label={ariaLabel}>
      <header className="card-h cal-h">
        <div className="cal-nav"><MonthNavigator value={month} onChange={onMonthChange} ariaLabel={`${ariaLabel} month`} /></div>
        {meta && <span className="card-m">{meta}</span>}
      </header>
      <div className="cal-body">
        <div className="cal-week" aria-hidden="true">
          {["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map((name) => <span key={name}>{name}</span>)}
        </div>
        <div className="cal-grid">
          {monthCells(month).map((entry, index) => {
            if (!entry.day || entry.date == null) return <i key={`blank-${index}`} />;
            const future = entry.day > today;
            const value = cell(entry.day);
            return (
              <button
                className={`cal-day ${loading ? "" : value.tone ?? ""}`}
                type="button"
                key={entry.day}
                data-day={entry.day}
                disabled={future}
                aria-current={entry.day === today ? "date" : undefined}
                aria-pressed={entry.day === selectedDay}
                aria-label={`${formatDayValue(entry.day)}, ${future ? "Future date" : loading ? "Loading" : value.aria}`}
                onClick={() => onDayChange(entry.day as string)}
              >
                <span>{entry.date}</span>
                {entry.day === today ? <i className="today" /> : null}
                {!future ? loading ? <i className="skel" style={{ width: 22 }} /> : value.content : null}
              </button>
            );
          })}
        </div>
        {children}
      </div>
    </section>
  );
}
