// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
}));
import { apiGet } from "../api";
import { AttendancePage } from "./Attendance";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

it("settles unavailable attendance without infinite spinners or absent-student claims", async () => {
  vi.mocked(apiGet).mockRejectedValue(new Error("Connection timed out"));
  await act(async () => root.render(<AttendancePage status={null} active />));
  expect(host.textContent).not.toContain("Retry now");
  expect(host.querySelector(".attendance-banner")).toBeNull();
  expect(host.querySelector(".attendance-calendar-loading")).toBeNull();
  expect(host.querySelector(".attendance-roster-loading")).toBeNull();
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

it("selects the latest student activity instead of a later guest or empty day in an earlier month", async () => {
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
    requestedDays.push(date);
    return {
      available: true, date, journal_available: true, journal_complete: true,
      recording_available: true, events: [], movement_summary: { entries: 0, exits: 0, needs_review: 0 },
    };
  });
  const status = { enrollment: { identity_states: [{ label: "Alice", roles: ["student"], enabled: true }] } } as never;
  await act(async () => root.render(<AttendancePage status={status} active />));
  const calendar = host.querySelector('section[aria-label="Student activity calendar"]')!;
  await act(async () => calendar.querySelector<HTMLButtonElement>('[aria-label="Previous month"]')!.click());
  const selected = calendar.querySelector<HTMLButtonElement>('.cal-day[aria-pressed="true"]');
  expect(selected?.getAttribute("aria-label")).toContain("Sep 28, 2026");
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
  const calendar = host.querySelector('section[aria-label="Student activity calendar"]')!;
  await act(async () => calendar.querySelector<HTMLButtonElement>('[aria-label="Previous month"]')!.click());
  await act(async () => calendar.querySelector<HTMLButtonElement>('[aria-label^="Sep 21, 2026"]')!.click());
  finishSeptember({ available: true, month: "2026-09", days: [{ date: "2026-09-28", labels: ["Alice"] }] });
  await act(async () => Promise.resolve());
  expect(calendar.querySelector<HTMLButtonElement>('.cal-day[aria-pressed="true"]')?.getAttribute("aria-label"))
    .toContain("Sep 21, 2026");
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
  const student = [...host.querySelectorAll<HTMLButtonElement>(".slot:first-child .item")]
    .find((button) => button.textContent?.includes("Alice"))!;
  expect(student.disabled).toBe(false);
  await act(async () => student.click());
  expect(host.textContent).toContain("Sighting only");
  const moment = [...host.querySelectorAll<HTMLButtonElement>(".slot:nth-child(2) .item")]
    .find((button) => button.textContent?.includes("Outside"))!;
  expect(moment.disabled).toBe(false);
  await act(async () => moment.click());
  expect(openRecording).toHaveBeenCalledWith("Alice", occurredAt, undefined);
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
  const student = [...host.querySelectorAll<HTMLButtonElement>(".slot:first-child .item")]
    .find((button) => button.textContent?.includes("Alice"))!;
  await act(async () => student.click());
  const moment = [...host.querySelectorAll<HTMLButtonElement>(".slot:nth-child(2) .item")]
    .find((button) => button.textContent?.includes("Inside"))!;
  await act(async () => moment.click());
  expect(openRecording).toHaveBeenCalledWith("Alice", occurredAt, undefined);
  const openCrossing = host.querySelector<HTMLButtonElement>(".tree-note button")!;
  expect(openCrossing).not.toBeNull();
  expect(host.querySelector(".tree .tree-note")).toBeNull();
  expect(host.querySelector(".tree-note .tree-note-links button")).toBe(openCrossing);
  await act(async () => openCrossing.click());
  expect(openRecording).toHaveBeenLastCalledWith("", occurredAt, undefined);
});

it("drills unnamed Passage crossings by hour and natural activity wave", async () => {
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
  const unnamed = [...host.querySelectorAll<HTMLButtonElement>(".seg button")].find((button) => button.textContent === "Unnamed")!;
  await act(async () => unnamed.click());
  expect(host.textContent).toContain("12 PM");
  expect(host.textContent).toContain("1 PM");
  // Single-wave hour (12 PM) auto-expands into Column 3 and uses singular "1 crossing"
  const noon = [...host.querySelectorAll<HTMLButtonElement>(".slot:first-child .item")].find((button) => button.textContent?.includes("12 PM"))!;
  await act(async () => noon.click());
  expect(host.textContent).toContain("1 crossing");
  expect(host.textContent).not.toContain("1 crossings");
  expect(host.textContent).toContain(":50");
  // Multi-wave hour (1 PM) groups <=2min bursts into one wave and separates >2min lulls
  const hour = [...host.querySelectorAll<HTMLButtonElement>(".slot:first-child .item")].find((button) => button.textContent?.includes("1 PM"))!;
  await act(async () => hour.click());
  expect(host.textContent).toContain("3 crossings");
  const wave = [...host.querySelectorAll<HTMLButtonElement>(".slot:nth-child(2) .item")].find((button) => button.textContent?.includes("1:04"))!;
  await act(async () => wave.click());
  expect(host.textContent).toContain("Entry");
  expect(host.textContent).toContain("Exit");
  expect(host.textContent).toContain(":05");
  expect(host.textContent).toContain(":30");
  const exit = [...host.querySelectorAll<HTMLButtonElement>(".slot:nth-child(3) .item")].find((button) => button.textContent?.includes("Exit"))!;
  await act(async () => exit.click());
  expect(openRecording).toHaveBeenLastCalledWith("", second, { sessionId: "session-b", atSeconds: 9 });
});
