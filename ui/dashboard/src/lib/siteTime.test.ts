import { describe, expect, it } from "vitest";
import { siteDayKey, siteDayValue } from "./siteTime";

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
});
