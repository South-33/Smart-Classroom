import { useRef } from "react";

function parseLocalDay(value: string): Date | null {
  const [year, month, day] = value.split("-").map(Number);
  if (!year || !month || !day) return null;
  const date = new Date(year, month - 1, day);
  return Number.isNaN(date.getTime()) ? null : date;
}

export function localDayValue(date = new Date()): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

export function formatDayValue(value: string): string {
  const date = parseLocalDay(value);
  if (!date) return value;
  return new Intl.DateTimeFormat(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(date);
}

export function monthValue(value = localDayValue()): string {
  return value.slice(0, 7);
}

export function formatMonthValue(value: string): string {
  const [year, month] = value.split("-").map(Number);
  if (!year || !month) return value;
  return new Intl.DateTimeFormat(undefined, { month: "long", year: "numeric" }).format(new Date(year, month - 1, 1));
}

export function shiftedMonth(value: string, amount: number): string | null {
  const [year, month] = value.split("-").map(Number);
  if (!year || !month) return null;
  const date = new Date(year, month - 1 + amount, 1);
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}`;
}

function shiftedDay(value: string, amount: number): string | null {
  const date = parseLocalDay(value);
  if (!date) return null;
  date.setDate(date.getDate() + amount);
  return localDayValue(date);
}

export function DayNavigator({
  value,
  onChange,
  max = localDayValue(),
  ariaLabel = "Date",
}: {
  value: string;
  onChange: (value: string) => void;
  max?: string;
  ariaLabel?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const atToday = value === localDayValue();
  const next = shiftedDay(value, 1);
  const nextDisabled = Boolean(max && next && next > max);

  const openPicker = () => {
    const input = inputRef.current;
    if (!input) return;
    try {
      input.showPicker?.();
    } catch {
      input.focus();
      input.click();
    }
  };

  const move = (amount: number) => {
    const nextValue = shiftedDay(value, amount);
    if (!nextValue || (max && nextValue > max)) return;
    onChange(nextValue);
  };

  return (
    <div className="day-navigator" aria-label={ariaLabel}>
      <button type="button" className="day-nav-arrow" onClick={() => move(-1)} aria-label="Previous day">
        <span aria-hidden="true">&lt;</span>
      </button>
      <button type="button" className="day-nav-date" onClick={openPicker} aria-label={`Choose date, ${formatDayValue(value)}`}>
        <strong>{formatDayValue(value)}</strong>
        <svg viewBox="0 0 16 16" aria-hidden="true">
          <path d="M4 1.5v2M12 1.5v2M2.5 5.25h11M3.5 3h9a1 1 0 0 1 1 1v8.5a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1Z" />
        </svg>
      </button>
      <button type="button" className="day-nav-arrow" onClick={() => move(1)} aria-label="Next day" disabled={nextDisabled}>
        <span aria-hidden="true">&gt;</span>
      </button>
      <button type="button" className="day-nav-today" disabled={atToday} onClick={() => onChange(localDayValue())}>Today</button>
      <input
        ref={inputRef}
        className="day-nav-native"
        type="date"
        aria-label={ariaLabel}
        aria-hidden="true"
        tabIndex={-1}
        value={value}
        max={max}
        onChange={(event) => event.target.value && onChange(event.target.value)}
      />
    </div>
  );
}

export function MonthNavigator({
  value,
  onChange,
  max = monthValue(),
  ariaLabel = "Month",
}: {
  value: string;
  onChange: (value: string) => void;
  max?: string;
  ariaLabel?: string;
}) {
  const next = shiftedMonth(value, 1);
  const nextDisabled = Boolean(max && next && next > max);
  const atCurrent = value === monthValue();
  const move = (amount: number) => {
    const target = shiftedMonth(value, amount);
    if (!target || (max && target > max)) return;
    onChange(target);
  };
  return (
    <div className="month-navigator" aria-label={ariaLabel}>
      <button type="button" onClick={() => move(-1)} aria-label="Previous month">&lt;</button>
      <strong>{formatMonthValue(value)}</strong>
      <button type="button" onClick={() => move(1)} aria-label="Next month" disabled={nextDisabled}>&gt;</button>
      <button type="button" disabled={atCurrent} onClick={() => onChange(monthValue())}>This month</button>
    </div>
  );
}
