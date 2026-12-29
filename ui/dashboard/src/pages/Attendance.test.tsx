// @vitest-environment jsdom
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
}));
import { apiGet } from "../api";
import { Attendance, useDay, type Moment } from "./Attendance";
import { siteDayValue } from "../lib/siteTime";
import type { SmartCampusStatus } from "../types";

function AttendancePage({status,active,phone,onOpenRecording=vi.fn()}:{status:SmartCampusStatus|null;active:boolean;phone?:boolean;onOpenRecording?:(m:Moment)=>void}) {
 const [selected,select]=useState(siteDayValue);
 const [unnamed,setUnnamed]=useState(false);
 const day=useDay(selected,active,status);
 return <Attendance {...{phone,day,selected,select,unnamed,setUnnamed,open:onOpenRecording,visible:active}}/>;
}
async function calendarPanel(){
  await act(async()=>host.querySelector<HTMLButtonElement>(".date-picker")!.click());
  return host.querySelector('section[aria-label="Attendance calendar"]')!;
}

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.stubGlobal("ResizeObserver",class { observe(){} disconnect(){} });
  vi.stubGlobal("matchMedia",()=>({matches:false}));
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("settles unavailable attendance without infinite spinners or absent-student claims", async () => {
  vi.mocked(apiGet).mockRejectedValue(new Error("Connection timed out"));
  await act(async () => root.render(<AttendancePage status={null} active />));
  expect(host.querySelector("[role=alert]")?.textContent).toContain("Connection timed out");
  expect(host.textContent).not.toContain("Absent");
});


it("requests a compact calendar and only one day of detailed attendance", async () => {
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar?")) return { available: true, days: [] };
    return {
      available: true,
      date: "2026-09-25",
      journal: { available: true, complete: true, events: [] },
      recording: { available: true, events: [], presence_events: [] },
    };
  });
  await act(async () => root.render(<AttendancePage status={null} active />));
  const paths = vi.mocked(apiGet).mock.calls.map(([path]) => path);
  expect(paths.some((path) => path.includes("/attendance/calendar?month="))).toBe(true);
  const dayRequests = paths.filter((path) => path.startsWith("/api/v1/attendance?"));
  expect(dayRequests).toHaveLength(1);
  expect(new URL(dayRequests[0], "http://test").searchParams.get("date")).toBeTruthy();
});

it("counts only enrolled students in an earlier month and requests details on selection", async () => {
  vi.setSystemTime(new Date("2026-10-30T04:00:00Z"));
  const requestedDays: string[] = [];
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/attendance/calendar?")) {
      const month = new URL(path, "http://test").searchParams.get("month");
      return { available: true, month, days: month === "2026-09"
        ? [
            { date: "2026-09-21", labels: ["Alice"] },
            { date: "2026-09-28", labels: ["Alice"] },
            { date: "2026-09-29", labels: ["Guest"] },
            { date: "2026-09-30", labels: [] },
          ]
        : [] };
    }
    const date = new URL(path, "http://test").searchParams.get("date")!;
    if (path.startsWith("/api/v1/attendance?")) requestedDays.push(date);
    return {
      available: true, date, journal_available: true, journal_complete: true,
      recording_available: true, events: [], movement_summary: { entries: 0, exits: 0, needs_review: 0 },
    };
  });
  const status = { enrollment: { identity_states: [{ label: "Alice", roles: ["student"], enabled: true }] } } as never;
  await act(async () => root.render(<AttendancePage status={status} active />));
  const calendar = await calendarPanel();
  await act(async () => calendar.querySelector<HTMLButtonElement>('[aria-label="Previous month"]')!.click());
  const date=(d:number)=>calendar.querySelector<HTMLButtonElement>('[aria-label^="Sep '+d+', 2026"]')!;
  expect(date(28).getAttribute("aria-label")).toContain("1 student");
  expect(date(29).getAttribute("aria-label")).not.toContain("1 student");
  expect(requestedDays).toEqual(["2026-10-30"]);
  await act(async()=>date(28).click());
  expect(requestedDays).toEqual(["2026-10-30", "2026-09-28"]);
});

it("does not override a manually selected day when the month's calendar finishes loading", async () => {
  vi.setSystemTime(new Date("2026-10-30T04:00:00Z"));
  let finishSeptember!: (value: unknown) => void;
  const september = new Promise((resolve) => { finishSeptember = resolve; });
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/attendance/calendar?")) {
      const month = new URL(path, "http://test").searchParams.get("month");
      return month === "2026-09" ? september : { available: true, month, days: [] };
    }
    const date = new URL(path, "http://test").searchParams.get("date");
    return { available: true, date, journal_available: true, journal_complete: true, recording_available: true, events: [] };
  });
  await act(async () => root.render(<AttendancePage status={null} active />));
  const calendar = await calendarPanel();
  await act(async () => calendar.querySelector<HTMLButtonElement>('[aria-label="Previous month"]')!.click());
  await act(async () => calendar.querySelector<HTMLButtonElement>('[aria-label^="Sep 21, 2026"]')!.click());
  finishSeptember({ available: true, month: "2026-09", days: [{ date: "2026-09-28", labels: ["Alice"] }] });
  await act(async () => Promise.resolve());
  expect(host.querySelector(".date-picker")?.textContent).toContain("Sep 21, 2026");
});


it("keeps a sighting-only student clickable and opens the saved outside evidence", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const occurredAt = new Date("2026-10-19T12:34:56+07:00").getTime() / 1000;
  const openRecording = vi.fn();
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/attendance/calendar?")) return { available: true, month: "2026-10", days: [] };
    return {
      available: true,
      date: "2026-10-19",
      journal_available: true,
      journal_complete: true,
      recording_available: true,
      events: [{
        event_id: "journal:alice",
        occurred_at: occurredAt,
        kind: "seen_outside",
        subject_id: "known:Alice",
        identity_label: "Alice",
        camera_role: "outside",
      }],
      movement_summary: { entries: 0, exits: 0, needs_review: 0 },
      review_events: [],
    };
  });
  const status = {
    enrollment: { identity_states: [{ label: "Alice", roles: ["student"], enabled: true }] },
  } as never;

  await act(async () => root.render(
    <AttendancePage status={status} active onOpenRecording={openRecording} />,
  ));
  const student = host.querySelector<HTMLButtonElement>('[data-student="Alice"]')!;
  expect(student.disabled).toBe(false);
  await act(async () => student.click());
  expect(host.textContent).toContain("Seen outside");
  await tap(".event-line button");
  expect(openRecording).toHaveBeenCalledWith(expect.objectContaining({person:"Alice",at:occurredAt}));
});

it("expands named and unnamed phone rows in place and keeps the exact clip offsets", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const at = Date.parse("2026-10-19T12:34:56+07:00") / 1000;
  const open = vi.fn();
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar?")) return { available: true, days: [] };
    return {
      available: true, date: "2026-10-19", journal_available: true, recording_available: true,
      events: path.includes("/unnamed?")
        ? [{ event_id: "other", occurred_at: at - 10, session_id: "second", recording_at_seconds: 7, direction: "exit" }]
        : [{ event_id: "named", occurred_at: at, subject_id: "known:Alice", kind: "entered",
            recording_session_id: "first", recording_at_seconds: null }],
    };
  });
  const status = { enrollment: { identity_states: [{ label: "Alice", roles: ["student"] }] } } as never;
  await act(async () => root.render(<AttendancePage status={status} active phone onOpenRecording={open} />));
  const tap = (selector: string) => act(async () => host.querySelector<HTMLButtonElement>(selector)!.click());
  expect(host.querySelector(".moment")).toBeNull();
  expect(vi.mocked(apiGet).mock.calls.some(([path]) => path.includes("/calendar?"))).toBe(false);
  await tap(".toggle-search");
  expect(host.querySelector("input[type=search]")).toBeTruthy();
  const filter = host.querySelector<HTMLSelectElement>('select[aria-label="Student attendance"]')!;
  filter.value = "missing";
  await act(async () => filter.dispatchEvent(new Event("change", { bubbles: true })));
  expect(host.querySelector(".person-row")).toBeNull();
  filter.value = "all";
  await act(async () => filter.dispatchEvent(new Event("change", { bubbles: true })));
  const reveal = vi.fn();
  host.querySelector<HTMLElement>(".person-row")!.parentElement!.scrollIntoView = reveal;
  await tap(".person-row");
  expect(reveal).toHaveBeenCalledWith({ block: "nearest" });
  await act(async () => vi.advanceTimersByTimeAsync(15000));
  expect(host.querySelector(".moment")?.textContent).toContain("12:34:56");
  await tap(".moment button");
  expect(open).toHaveBeenCalledWith({ person: "Alice", at, session: "first", seconds: null });
  await tap(".person-row");
  expect(reveal).toHaveBeenCalledTimes(1);
  expect(host.querySelector(".moment")).toBeNull();
  await tap(".attendance-tools .seg button:nth-child(2)");
  await tap(".person-row");
  await tap(".moment button");
  expect(open).toHaveBeenLastCalledWith({ at: at - 10, session: "second", seconds: 7 });
});

it("does not treat a null recording offset as an exact link to the start of the file", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const occurredAt = new Date("2026-10-19T12:34:56+07:00").getTime() / 1000;
  const openRecording = vi.fn();
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/attendance/calendar?")) return { available: true, month: "2026-10", days: [] };
    return {
      available: true, date: "2026-10-19", journal_available: true, journal_complete: true,
      recording_available: true,
      events: [{
        event_id: "journal:alice", occurred_at: occurredAt, kind: "seen_inside",
        subject_id: "known:Alice", identity_label: "Alice", camera_role: "inside",
        recording_session_id: "unverified-session", recording_at_seconds: null,
      }],
      movement_summary: { entries: 0, exits: 0, needs_review: 1 },
      review_events: [{ event_id: "unlocated-crossing", occurred_at: occurredAt, session_id: "unverified-session", at_seconds: null }],
    };
  });
  const status = {
    enrollment: { identity_states: [{ label: "Alice", roles: ["student"], enabled: true }] },
  } as never;
  await act(async () => root.render(<AttendancePage status={status} active onOpenRecording={openRecording} />));
  const student = host.querySelector<HTMLButtonElement>('[data-student="Alice"]')!;
  await act(async () => student.click());
  await tap(".event-line button");
  expect(openRecording).toHaveBeenCalledWith(expect.objectContaining({person:"Alice",at:occurredAt}));
  expect(openRecording.mock.calls[0][0].seconds).toBeNull();
});

it.each([false, true])("groups a cross-camera handoff without inventing a crossing or replacing the missing instant (phone=%s)", async (phone) => {
  vi.setSystemTime(new Date("2026-12-12T04:00:00Z"));
  const at = (seconds: number) => Date.parse("2026-12-11T14:06:00+07:00") / 1000 + seconds;
  const events = [53.801, 56.326, 59.199, 65.864].map((seconds, i) => ({
    event_id: String(i), kind: i ? "seen_inside" : "seen_outside", subject_id: "known:Alice",
    occurred_at: at(seconds), ...(i > 1 ? {
      historical_source: "recording", recording_session_id: "clip", recording_at_seconds: seconds - 59.199,
    } : {}),
  }));
  vi.mocked(apiGet).mockImplementation(async (path) => {
    const date = new URL(path, "http://test").searchParams.get("date");
    return { available: true, date, days: [], journal_available: true, recording_available: true,
      events: path.includes("unnamed") ? [] : events, movement_summary: { entries: 0, exits: 0 } };
  });
  const status = { enrollment: { identity_states: [{ label: "Alice", roles: ["student"], enabled: true }] } } as never;
  const open = vi.fn();
  await act(async () => root.render(<AttendancePage status={status} active phone={phone} onOpenRecording={open} />));
  await tap('[aria-label="Previous day"]');
  const row = phone ? ".person-row" : "[data-student=Alice]";
  expect(host.querySelector(row)?.textContent).toContain("Seen on both cameras");
  await tap(row);
  expect(host.querySelectorAll(".event-line")).toHaveLength(1);
  expect(host.querySelector(".event-line")?.textContent).toContain("Outside → inside");
  expect(host.querySelector(".event-line")?.textContent).toContain("Unconfirmed");
  expect(host.querySelector(".event-line button")).toBeNull();
  expect(host.querySelector(".observations")).toBeNull();
  await tap(".source-times .disclosure");
  expect(host.querySelector(".observations summary span")?.getAttribute("aria-label")).toBe("3 times");
  await tap(".observations summary");
  expect(open).not.toHaveBeenCalled();
  expect(host.querySelector(".observations details[open]")).toBeTruthy();
  const clips = host.querySelectorAll<HTMLButtonElement>(".observations details button");
  expect([...clips].map((e) => e.textContent?.slice(0, 8))).toEqual(["14:06:56", "14:06:59", "14:07:05"]);
  await act(async () => clips[0].click());
  expect(open).toHaveBeenLastCalledWith({ at: at(56.326), person: "Alice" });
  await act(async () => clips[1].click());
  expect(open).toHaveBeenLastCalledWith({ at: at(59.199), person: "Alice", session: "clip", seconds: 0 });
  await tap(".source-times .disclosure");
  expect(host.querySelector(".observations")).toBeNull();
});

it("shows a long stay as two crossings with optional observations by hour", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const start = Date.parse("2026-10-19T09:00:00+07:00") / 1000;
  const event = (kind: string, offset: number) => ({
    event_id: String(offset), subject_id: "known:Alice", kind, occurred_at: start + offset,
    recording_session_id: "room", recording_at_seconds: offset,
  });
  vi.mocked(apiGet).mockResolvedValue({
    available: true, date: "2026-10-19", journal_available: true, recording_available: true,
    events: [event("entered", 0), ...Array.from({ length: 120 }, (_, i) => event("seen_inside", 60 * i + 1)),
      { ...event("exited", 7200), visit_seconds: 7200 }],
  });
  const status = { enrollment: { identity_states: [{ label: "Alice", roles: ["student"] }] } } as never;
  const open = vi.fn();
  await act(async () => root.render(<AttendancePage status={status} active phone onOpenRecording={open} />));
  const tap = (selector: string) => act(async () => host.querySelector<HTMLElement>(selector)!.click());
  await tap(".person-row");
  expect(host.querySelectorAll(".event-line")).toHaveLength(2);
  expect(host.querySelector(".person-row")?.textContent).toContain("2h");
  expect(host.querySelector(".supporting summary")?.textContent).toContain("120 observations");
  expect(host.querySelector(".observations")).toBeNull();
  await tap(".supporting summary");
  await act(async () => vi.advanceTimersByTimeAsync(1));
  expect(host.querySelectorAll(".observation-hours>details")).toHaveLength(2);
  await tap(".observation-hours summary");
  await tap(".clip-times button");
  expect(open).toHaveBeenCalledWith({ at: start + 1, person: "Alice", session: "room", seconds: 1 });
});

it("drills unnamed Passage crossings by hour, direction and bounded time window", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const openRecording = vi.fn();
  const crossing = new Date("2026-10-19T12:59:50+07:00").getTime() / 1000;
  const first = new Date("2026-10-19T13:04:05+07:00").getTime() / 1000;
  const second = new Date("2026-10-19T13:05:30+07:00").getTime() / 1000;
  const third = new Date("2026-10-19T13:15:10+07:00").getTime() / 1000;
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/attendance/calendar?")) return { available: true, month: "2026-10", days: [] };
    if (path.includes("/attendance/unnamed?")) {
      return {
        available: true,
        date: "2026-10-19",
        revision: "unnamed-r1",
        events: [
          { event_id: "crossing", session_id: "session-crossing", occurred_at: crossing, recording_at_seconds: 1, direction: "entry", confidence: 0.82 },
          { event_id: "a", session_id: "session-a", occurred_at: first, recording_at_seconds: 4, direction: "entry", confidence: 0.91 },
          { event_id: "b", session_id: "session-b", occurred_at: second, recording_at_seconds: 9, direction: "exit", confidence: 0.76 },
          { event_id: "c", session_id: "session-c", occurred_at: third, recording_at_seconds: 2, direction: "entry", confidence: 0.88 },
        ],
      };
    }
    return {
      available: true,
      date: "2026-10-19",
      journal_available: true,
      journal_complete: true,
      recording_available: true,
      events: [],
      movement_summary: { entries: 0, exits: 0, needs_review: 0 },
      review_events: [],
    };
  });

  await act(async () => root.render(<AttendancePage status={null} active onOpenRecording={openRecording} />));
  await tap(".room-crossings button");
  expect([...host.querySelectorAll(".unnamed-log h3")].map((el) => el.textContent)).toEqual(["12:00", "13:00"]);
  const clips = host.querySelectorAll<HTMLButtonElement>(".crossing-time");
  expect([...clips].map((el) => el.querySelector("time")?.textContent)).toEqual(["12:59:50", "13:04:05", "13:05:30", "13:15:10"]);
  expect(clips[1].textContent).toContain("Entry");
  expect(clips[2].textContent).toContain("Exit");
  await act(async () => clips[2].click());
  expect(openRecording).toHaveBeenLastCalledWith({ at: second, session: "session-b", seconds: 9 });
});

it("keeps the roster and date controls in place as the day and room totals change", async () => {
  vi.setSystemTime(new Date("2026-12-12T04:00:00Z"));
  vi.mocked(apiGet).mockImplementation(async (path) => {
    const date = new URL(path, "http://test").searchParams.get("date");
    return { available: true, date, days: [], journal_available: true, recording_available: true,
      events: [], movement_summary: { entries: date === "2026-12-05" ? 7 : 2, exits: 1 } };
  });
  await act(async () => root.render(<AttendancePage status={null} active />));
  const previous = host.querySelector<HTMLButtonElement>('[aria-label="Previous day"]')!;
  const input = host.querySelector("input[type=search]");
  await calendarPanel();
  await tap('.cal-day[data-day="2026-12-05"]');
  expect(host.querySelector('[title="All entries"]')?.textContent).toBe("7 entries");
  await act(async () => previous.click());
  expect(host.querySelector(".date-picker")?.textContent).toContain("Dec 4, 2026");
  expect(host.querySelector('[title="All entries"]')?.textContent).toBe("2 entries");
  await tap('[aria-label="Next day"]');
  expect(host.querySelector(".date-picker")?.textContent).toContain("Dec 5, 2026");
  expect(host.querySelector('[aria-label="Previous day"]')).toBe(previous);
  expect(host.querySelector("input[type=search]")).toBe(input);
});


const tap = (selector: string) => act(async () => host.querySelector<HTMLButtonElement>(selector)!.click());
async function enterValue(selector: string, value: string) {
  const input = host.querySelector<HTMLInputElement>(selector)!;
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, value);
  await act(async () => input.dispatchEvent(new Event("input", { bubbles: true })));
}

const roster = { enrollment: { identity_states: ["Ada", "Dalin"].map((label) => ({ label, roles: ["student"] })) } } as never;

it.each([false, true])("keeps the chosen student from annual totals through calendar, evidence and back (phone=%s)", async (phone) => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const at = Date.parse("2026-09-10T08:15:00+07:00") / 1000;
  const rangeReads: string[] = [];
  const dayReads: string[] = [];
  vi.mocked(apiGet).mockImplementation(async (path) => {
    const params = new URL(path, "http://test").searchParams;
    const date = params.get("date");
    if (path.includes("/history?")) {
      rangeReads.push(path);
      return { available: true, rows: [
        { label: "Dalin", date: "2026-09-10", visits: 2, seconds: 9000, first_entry: at, last_exit: at + 14000, unpaired: 0 },
        { label: "Dalin", date: "2026-09-09", visits: 0, seconds: null, first_entry: null, last_exit: at - 86400, unpaired: 1 },
        { label: "Guest", date: "2026-09-10", visits: 1, seconds: 60, unpaired: 0 },
      ] };
    }
    if (path.includes("/attendance?")) dayReads.push(date!);
    return { available: true, date, days: [], journal_available: true, recording_available: true,
      events: path.includes("/attendance?") ? [
        { event_id: "a", subject_id: "known:Dalin", kind: "entered", occurred_at: at },
        { event_id: "b", subject_id: "known:Dalin", kind: "exited", occurred_at: at + 3600, visit_seconds: 3600 },
        { event_id: "c", subject_id: "known:Dalin", kind: "entered", occurred_at: at + 8600 },
        { event_id: "d", subject_id: "known:Dalin", kind: "exited", occurred_at: at + 14000, visit_seconds: 5400 },
      ] : [] };
  });
  await act(async () => root.render(<AttendancePage status={roster} active phone={phone} />));
  await tap(".period-tabs button:nth-child(3)");
  expect(rangeReads).toEqual(["/api/v1/attendance/history?start=2026-01-01&end=2026-10-19"]);
  expect(host.querySelectorAll("[data-student]")).toHaveLength(2);
  await enterValue("input[type=search]", " dAL ");
  expect(host.querySelectorAll("[data-student]")).toHaveLength(1);
  if (phone) expect(host.querySelector(".student-record")).toBeNull();
  await tap("[data-student=Dalin]");
  if (phone) {
    expect(host.querySelector(".history-roster")).toBeNull();
    expect([...host.querySelectorAll(".stay-summary dd")].map((item) => item.textContent)).toEqual(["2", "2h 30m"]);
    expect(host.querySelector(".stay-note")?.textContent).toContain("1h 15m on average");
    expect(host.querySelector(".stay-note summary")?.textContent).toContain("1 incomplete day");
  } else {
    expect(host.querySelector(".record-summary")?.textContent).toContain("2 days attended");
    expect(host.querySelector(".record-summary")?.textContent).toContain("2h 30m recorded");
    expect(host.querySelector(".record-summary")?.textContent).toContain("1h 15m avg.");
    expect(host.querySelector(".partial-note")?.textContent).toContain("1 day has");
  }
  await tap('[data-date="2026-09-01"]');
  expect(rangeReads[1]).toBe("/api/v1/attendance/history?start=2026-09-01&end=2026-09-30");
  expect(host.querySelector(".visit-log")?.textContent).toContain("08:15");
  expect(host.querySelector(".visit-log")?.textContent).toContain("Unknown");
  await tap(".student-title button:last-child");
  expect(host.querySelectorAll(".student-calendar button")).toHaveLength(2);
  if (!phone) expect(host.querySelector(".student-calendar button:last-of-type small")?.textContent).toBe("2h 30m");
  expect(dayReads).toEqual(["2026-10-19"]);
  await tap('[data-date="2026-09-10"]');
  expect(dayReads).toEqual(["2026-10-19", "2026-09-10"]);
  expect(host.textContent).toContain("2h 30m");
  expect(host.textContent).toContain("1h 30m");
  expect(host.querySelector(".report-difference")).toBeNull();
  await tap(phone ? ".back-period" : ".register-back");
  expect(host.querySelector(".student-record h2")?.textContent).toContain("Dalin");
  expect(host.querySelector(".student-calendar")).not.toBeNull();
  await tap(phone ? ".back-period" : ".register-back");
  expect(host.querySelector<HTMLInputElement>("input[type=search]")?.value).toBe(" dAL ");
});

it("keeps a conflicting history total separate from the events on that day", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const at = Date.parse("2026-10-12T10:00:00+07:00") / 1000;
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/history?")) return { available: true, rows: [
      { label: "Dalin", date: "2026-10-12", visits: 1, seconds: 3600, first_entry: at, last_exit: at + 3600, unpaired: 0 },
    ] };
    const date = new URL(path, "http://test").searchParams.get("date");
    return { available: true, date, days: [], journal_available: true, recording_available: true,
      events: path.includes("/attendance?") ? [
        { event_id: "exit", subject_id: "known:Dalin", kind: "exited", occurred_at: at + 3600 },
      ] : [] };
  });
  await act(async () => root.render(<AttendancePage status={roster} active />));
  await tap(".period-tabs button:nth-child(2)");
  await tap("[data-student=Dalin]");
  await tap('.visit-log [data-date="2026-10-12"]');
  expect(host.querySelector(".report-difference")?.textContent).toContain("History shows 1h");
  expect(host.querySelector(".incomplete-visit")?.textContent).toContain("1 missing entry");
  expect(host.querySelector(".day-total strong")).toBeNull();
});

it("only loads an applied, valid custom range and never reports an unavailable history as zero", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const reads: string[] = [];
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/history?")) {
      reads.push(path);
      return { available: false, error: "Journal unavailable" };
    }
    return { available: true, date: "2026-10-19", days: [], events: [] };
  });
  await act(async () => root.render(<AttendancePage status={roster} active />));
  await tap(".period-tabs button:nth-child(4)");
  await enterValue(".range-fields input", "2024-01-01");
  expect(host.querySelector<HTMLButtonElement>('.range-actions button[type="submit"]')?.disabled).toBe(true);
  expect(host.textContent).toContain("366 days");
  await enterValue(".range-fields input", "2026-09-21");
  expect(reads).toHaveLength(0);
  expect(host.querySelector(".period-tabs")?.getAttribute("data-period")).toBe("Day");
  await act(async () => host.querySelector(".range-editor")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  expect(reads).toEqual(["/api/v1/attendance/history?start=2026-09-21&end=2026-10-19"]);
  expect(host.querySelector(".range-editor")).toBeNull();
  await tap(".custom-trigger");
  await tap(".range-presets button");
  expect(host.querySelector<HTMLInputElement>(".range-fields input")?.value).toBe("2026-10-13");
  await tap(".range-actions button");
  await tap(".custom-trigger");
  expect(host.querySelector<HTMLInputElement>(".range-fields input")?.value).toBe("2026-09-21");
  expect(reads).toHaveLength(1);
  expect(host.textContent).toContain("Try again");
  expect(host.querySelector(".stay-summary")).toBeNull();
  expect(host.querySelector("[data-student] small")?.textContent).toBe("—");
});
