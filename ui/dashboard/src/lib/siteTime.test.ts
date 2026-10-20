import { describe, expect, it } from "vitest";
import { siteDayKey, siteDayStartMs, siteDayValue, siteDayWeekday } from "./siteTime";

function dayIn(timeZone: string, date: Date): string {
  const parts = Object.fromEntries(
    new Intl.DateTimeFormat("en-US", {
      timeZone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    })
      .formatToParts(date)
      .filter((part) => part.type === "year" || part.type === "month" || part.type === "day")
      .map((part) => [part.type, part.value]),
  );
  return `${parts.year}-${parts.month}-${parts.day}`;
}

describe("site day", () => {
  it("uses Phnom Penh even when the client is on the previous day", () => {
    const instant = new Date("2026-10-07T17:30:00Z");

    expect(dayIn("America/Los_Angeles", instant)).toBe("2026-10-07");
    expect(siteDayValue(instant)).toBe("2026-10-08");
    expect(siteDayKey(instant.getTime() / 1000)).toBe("2026-10-08");
  });

  it("keeps campus weekday identity stable for plain calendar days", () => {
    expect(siteDayWeekday("2026-10-16")).toBe("Friday");
    expect(siteDayWeekday("2026-10-19")).toBe("Monday");
    expect(new Date(siteDayStartMs("2026-10-16")!).toISOString()).toBe("2026-10-15T17:00:00.000Z");
  });
});
