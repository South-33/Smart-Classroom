const SITE_TIME_ZONE = "Asia/Phnom_Penh";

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
