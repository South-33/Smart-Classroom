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
const lane=(n:number)=>[...host.querySelectorAll(".lane-list")[n].querySelectorAll("button")];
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
  const student = lane(0)
    .find((button) => button.textContent?.includes("Alice"))!;
  expect(student.disabled).toBe(false);
  await act(async () => student.click());
  expect(host.textContent).toContain("Sighting");
  await act(async()=>lane(1)[0].click());
  await act(async()=>lane(2)[0].click());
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
  expect(host.querySelector("input[type=search]")).toBeNull();
  await tap(".find-toggle");
  const filter = host.querySelector<HTMLSelectElement>('select[aria-label="Student attendance"]')!;
  filter.value = "missing";
  await act(async () => filter.dispatchEvent(new Event("change", { bubbles: true })));
  expect(host.querySelector(".person-row")).toBeNull();
  await tap(".find-toggle");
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
  const student = lane(0)
    .find((button) => button.textContent?.includes("Alice"))!;
  await act(async () => student.click());
  await act(async()=>lane(1)[0].click());
  await act(async()=>lane(2)[0].click());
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
  const previous = phone ? '[aria-label="Previous day"]' : '[data-day="2026-12-11"]';
  await act(async () => host.querySelector<HTMLButtonElement>(previous)!.click());
  if (phone) {
    const person = host.querySelector<HTMLButtonElement>(".person-row")!;
    expect(person.textContent).toContain("Sighting");
    await act(async () => person.click());
    const group = host.querySelector<HTMLButtonElement>(".moment button[aria-expanded]")!;
    expect(host.querySelector(".moment h3")?.textContent).toContain("Outside → inside");
    expect(host.querySelector(".moment h3")?.textContent).toContain("Unconfirmed");
    expect(group.textContent).toContain("3 times");
    const reveal = vi.fn();
    group.parentElement!.scrollIntoView = reveal;
    await act(async () => group.click());
    expect(reveal).toHaveBeenCalledWith({ block: "nearest" });
    expect(open).not.toHaveBeenCalled();
    const clips = host.querySelectorAll<HTMLButtonElement>(".moment .evidence-time");
    expect([...clips].map((el) => el.querySelector("time")?.textContent)).toEqual(["14:06:56", "14:06:59", "14:07:05"]);
    await act(async () => clips[0].click());
    expect(open).toHaveBeenLastCalledWith({ at: at(56.326), person: "Alice" });
    await act(async () => clips[1].click());
    expect(open).toHaveBeenLastCalledWith({ at: at(59.199), person: "Alice", session: "clip", seconds: 0 });
    await act(async () => group.click());
    expect(host.querySelector(".moment .evidence-time")).toBeNull();
    return;
  }
  expect(lane(0)[0].textContent).toContain("Sighting");
  expect(lane(1)).toHaveLength(1);
  expect(lane(1)[0].textContent).toContain("Outside → inside");
  expect(lane(1)[0].textContent).toContain("Unconfirmed");
  expect(lane(2)).toHaveLength(2);
  expect(lane(2)[1].textContent).toContain("3 times");
  await act(async () => lane(2)[1].click());
  expect(open).not.toHaveBeenCalled();
  expect(lane(2)[1].getAttribute("aria-expanded")).toBe("true");
  expect(lane(2).slice(2).map((e) => e.textContent?.slice(0, 8))).toEqual(["14:06:56", "14:06:59", "14:07:05"]);
  await act(async () => lane(2)[2].click());
  expect(open).toHaveBeenLastCalledWith({ at: at(56.326), person: "Alice" });
  await act(async () => lane(2)[3].click());
  expect(open).toHaveBeenLastCalledWith({ at: at(59.199), person: "Alice", session: "clip", seconds: 0 });
  await act(async () => lane(2)[1].click());
  expect(lane(2)).toHaveLength(2);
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
  const unnamed=host.querySelectorAll<HTMLButtonElement>(".attendance-tools .seg button")[1];
 await act(async()=>unnamed.click());
 expect(lane(0)).toHaveLength(2);
 await act(async()=>lane(0).find(b=>b.textContent?.includes("12:00"))!.click());
 expect(lane(2)).toHaveLength(1);
 expect(lane(2)[0].textContent).toContain("12:59:50");
 await act(async()=>lane(0).find(b=>b.textContent?.includes("13:00"))!.click());
 expect(lane(1)).toHaveLength(3);
 expect(lane(1)[0].textContent).toContain("Entry");
 expect(lane(1)[1].textContent).toContain("Exit");
 await act(async()=>lane(1).find(b=>b.textContent?.includes("13:05"))!.click());
 expect(lane(2)).toHaveLength(1);
 await act(async()=>lane(2).find(b=>b.textContent?.includes("Exit"))!.click());
 expect(openRecording).toHaveBeenLastCalledWith({at:second,session:"session-b",seconds:9});
});

it("animates week changes in the requested direction without remounting day controls", async () => {
  vi.setSystemTime(new Date("2026-12-12T04:00:00Z"));
  vi.mocked(apiGet).mockImplementation(async (path) => {
    const date = new URL(path, "http://test").searchParams.get("date");
    return { available: true, date, days: [], journal_available: true, recording_available: true,
      events: [], movement_summary: { entries: date === "2026-12-05" ? 7 : 2, exits: 1 } };
  });
  await act(async () => root.render(<AttendancePage status={null} active />));
  const previous = host.querySelector<HTMLButtonElement>('[aria-label="Previous week"]')!;
  const week = host.querySelector(".week");
  await act(async () => previous.click());
  expect(host.querySelector(".week")).not.toBe(week);
  expect(host.querySelector(".week")?.getAttribute("data-back")).toBe("true");
  expect(host.querySelector(".movements")?.textContent).toContain("7 Entries");
  const day = host.querySelector<HTMLButtonElement>('.week [data-day="2026-12-04"]')!;
  await act(async () => day.click());
  expect(day.getAttribute("aria-pressed")).toBe("true");
  expect(host.querySelector(".week-selection")).toBeNull();
  await act(async () => host.querySelector<HTMLButtonElement>('[aria-label="Next week"]')!.click());
  expect(host.querySelector(".week")?.getAttribute("data-back")).toBe("false");
  expect(host.querySelector('[aria-label="Previous week"]')).toBe(previous);
});
