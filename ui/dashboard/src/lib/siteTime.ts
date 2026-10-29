export const SITE_TIME_ZONE = "Asia/Phnom_Penh";
const SITE_UTC_OFFSET = "+07:00";

const siteDayFormatter = new Intl.DateTimeFormat("en-US", {
  timeZone: SITE_TIME_ZONE,
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
});

export function siteDayValue(date = new Date()): string {
  if (!Number.isFinite(date.getTime())) return "";
  const parts = Object.fromEntries(
    siteDayFormatter
      .formatToParts(date)
      .filter((part) => part.type === "year" || part.type === "month" || part.type === "day")
      .map((part) => [part.type, part.value]),
  );
  return `${parts.year}-${parts.month}-${parts.day}`;
}

export function siteDayKey(epochSeconds: number): string {
  return siteDayValue(new Date(epochSeconds * 1000));
}

export function siteDayStartMs(day: string): number | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return null;
  const value = Date.parse(day + "T00:00:00" + SITE_UTC_OFFSET);
  return Number.isFinite(value) ? value : null;
}

export function siteDayWeekday(day: string): string {
  const start = siteDayStartMs(day);
  if (start == null) return "";
  return new Intl.DateTimeFormat("en-US", {
    timeZone: SITE_TIME_ZONE,
    weekday: "long",
  }).format(new Date(start));
}
