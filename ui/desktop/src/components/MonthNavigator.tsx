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
    </div>
  );
}
