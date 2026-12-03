// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
  getFaceGalleryCaptureImage: vi.fn(),
  recordingFramePair: vi.fn(),
  roomControl: vi.fn(),
  sendControl: vi.fn(),
  setDoorAccess: vi.fn(),
  setFaceGalleryReviewAction: vi.fn(),
  setRecordingPassageIdentity: vi.fn(),
  setRoomAutomation: vi.fn(),
}));
vi.mock("../components/CameraPreview", () => ({ CameraPreview: ({ notice }: { notice?: string }) => notice ? <div role="status">{notice}</div> : null }));
import {
  apiGet,
  getFaceGalleryCaptureImage,
  recordingFramePair,
  roomControl,
  sendControl,
  setFaceGalleryReviewAction,
} from "../api";
import { AttendancePage } from "./Attendance";
import { CandidateProfilesPage } from "./CandidateProfiles";
import { RecordingsPage } from "./Recordings";
import { RoomPage } from "./Room";
import type { FaceGalleryReviewPayload } from "../types";
import { siteDayValue } from "../lib/siteTime";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  vi.mocked(getFaceGalleryCaptureImage).mockReset();
  vi.mocked(getFaceGalleryCaptureImage).mockResolvedValue("data:image/png;base64,AA==");
  vi.mocked(recordingFramePair).mockReset();
  vi.mocked(roomControl).mockReset();
  vi.mocked(setFaceGalleryReviewAction).mockReset();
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

it("loads one catalog on opening and retries failures without a manual retry banner", async () => {
  let catalogAttempts = 0;
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path === "/api/v1/recordings/calendar") {
      return { available: true, revision: "calendar-r1", days: [] };
    }
    catalogAttempts += 1;
    if (catalogAttempts === 1) throw new Error("Connection timed out");
    return new Promise(() => undefined);
  });
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes showLabels showPose={false} />));
  expect(apiGet).toHaveBeenCalledTimes(2);
  const catalogPath = vi.mocked(apiGet).mock.calls.map(([path]) => path).find((path) => path.includes("/api/v1/recordings?"))!;
  expect(catalogPath).toContain("include_days=false");
  expect(host.textContent?.toLowerCase()).toContain("unavailable");
  expect(host.textContent).not.toContain("Retry now");
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(apiGet).toHaveBeenCalledTimes(3);
  expect(host.querySelector(".recordings-loading")).toBeNull();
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
  await act(async () => openCrossing.click());
  expect(openRecording).toHaveBeenLastCalledWith("", occurredAt, undefined);
});

it("drills unnamed Passage crossings by hour and block", async () => {
  vi.setSystemTime(new Date("2026-10-19T06:00:00Z"));
  const openRecording = vi.fn();
  const crossing = new Date("2026-10-19T12:59:50+07:00").getTime() / 1000;
  const first = new Date("2026-10-19T13:04:00+07:00").getTime() / 1000;
  const second = new Date("2026-10-19T13:07:00+07:00").getTime() / 1000;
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
  const hour = [...host.querySelectorAll<HTMLButtonElement>(".slot:first-child .item")].find((button) => button.textContent?.includes("1 PM"))!;
  await act(async () => hour.click());
  expect(host.textContent).toContain("1:00 PM");
  expect(host.textContent).toContain("2 crossings");
  const block = [...host.querySelectorAll<HTMLButtonElement>(".slot:nth-child(2) .item")].find((button) => button.textContent?.includes("1:00 PM"))!;
  await act(async () => block.click());
  expect(host.textContent).toContain("Entry");
  expect(host.textContent).toContain("Exit");
  const exit = [...host.querySelectorAll<HTMLButtonElement>(".slot:nth-child(3) .item")].find((button) => button.textContent?.includes("Exit"))!;
  await act(async () => exit.click());
  expect(openRecording).toHaveBeenLastCalledWith("", second, { sessionId: "session-b", atSeconds: 9 });
});
it("opens attendance evidence at its exact wall-clock time instead of a nearby recording marker", async () => {
  const recordingStart = new Date("2026-09-25T14:16:35.197+07:00").getTime();
  const evidenceTime = new Date("2026-09-25T14:17:49.352+07:00").getTime();
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    date: "2026-09-25",
    revision: "test",
    recordings: [{
      session_id: "20260925_141635_test",
      started_at: new Date(recordingStart).toISOString(),
      duration_seconds: 180,
      target_fps: 4,
      playable: true,
      videos: { A: true, B: true },
    }],
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null,
    cameraB: null,
    atSeconds,
    durationSeconds: 180,
    sampleIndex: null,
  }));

  await act(async () => root.render(
    <RecordingsPage
      active
      status={null}
      showBoxes={false}
      showLabels={false}
      showPose={false}
      openRequest={{
        id: 1,
        person: "Visal",
        atMs: evidenceTime,
        sessionId: "20260925_141635_test",
        atSeconds: (evidenceTime - recordingStart) / 1000,
      }}
    />,
  ));

  expect(recordingFramePair).toHaveBeenCalled();
  const [, atSeconds] = vi.mocked(recordingFramePair).mock.calls.at(-1)!;
  expect(atSeconds).toBeCloseTo((evidenceTime - recordingStart) / 1000, 3);
  expect(atSeconds).toBeCloseTo(74.155, 3);
});

it("starts an exact attendance frame before its recording catalog finishes loading", async () => {
  vi.setSystemTime(new Date("2026-09-25T08:00:00Z"));
  let resolveCatalog!: (value: unknown) => void;
  const catalog = new Promise((resolve) => { resolveCatalog = resolve; });
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path === "/api/v1/recordings/calendar") {
      return { available: true, revision: "calendar", days: [] };
    }
    return catalog;
  });
  vi.mocked(recordingFramePair).mockResolvedValue({
    cameraA: null,
    cameraB: null,
    atSeconds: 74.155,
    durationSeconds: 180,
    sampleIndex: 296,
  });

  const atMs = new Date("2026-09-25T14:17:49.352+07:00").getTime();
  await act(async () => root.render(
    <RecordingsPage
      active
      status={null}
      showBoxes={false}
      showLabels={false}
      showPose={false}
      openRequest={{
        id: 1,
        atMs,
        sessionId: "20260925_141635_test",
        atSeconds: 74.155,
      }}
    />,
  ));

  expect(recordingFramePair).toHaveBeenCalledWith(
    "20260925_141635_test",
    74.155,
    true,
    true,
    { boxes: false, pose: false, labels: false },
    expect.any(Function),
  );
  resolveCatalog({
    available: true,
    date: "2026-09-25",
    revision: "catalog",
    recordings: [],
  });
  await act(async () => Promise.resolve());
});

it("does not snap an uncovered attendance timestamp to the nearest recording", async () => {
  const recordingStart = new Date("2026-09-25T14:21:57.697+07:00").getTime();
  const evidenceTime = new Date("2026-09-25T14:17:49.352+07:00").getTime();
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    date: "2026-09-25",
    revision: "test-gap",
    recordings: [{
      session_id: "20260925_142157_test",
      started_at: new Date(recordingStart).toISOString(),
      duration_seconds: 180,
      target_fps: 4,
      playable: true,
      videos: { A: true, B: true },
    }],
  });

  await act(async () => root.render(
    <RecordingsPage
      active
      status={null}
      showBoxes={false}
      showLabels={false}
      showPose={false}
      openRequest={{ id: 1, person: "Visal", atMs: evidenceTime }}
    />,
  ));

  expect(recordingFramePair).not.toHaveBeenCalled();
});

it("keeps the live rail compact with one date/live surface and day navigation", async () => {
  vi.setSystemTime(new Date("2026-10-20T05:10:00Z"));
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path === "/api/v1/recordings/calendar") {
      return { available: true, revision: "calendar", days: [] };
    }
    const date = new URL(path, "http://test").searchParams.get("date");
    return { available: true, date, revision: "catalog", recordings: [] };
  });
  const previewHost = document.createElement("div");
  document.body.appendChild(previewHost);
  const onRequestReview = vi.fn();
  const onReviewDay = vi.fn();
  await act(async () => root.render(
    <RecordingsPage
      active
      live
      status={null}
      showBoxes
      showLabels
      showPose={false}
      previewHost={previewHost}
      onRequestReview={onRequestReview}
      onReviewDay={onReviewDay}
    />,
  ));

  const timeline = previewHost.querySelector<HTMLElement>(".tl")!;
  expect(timeline.querySelector(".tl-hours")?.nextElementSibling?.classList.contains("tl-track")).toBe(true);
  expect(timeline.querySelector(".tl-head.is-live .tl-flag")).toBeNull();
  expect(timeline.querySelectorAll(".tl-live")).toHaveLength(1);
  expect(timeline.querySelectorAll(".tl-day")).toHaveLength(1);
  expect(timeline.textContent?.match(/Oct 20, 2026/g)).toHaveLength(1);

  const previousDay = timeline.querySelector<HTMLButtonElement>('[aria-label="Previous day"]')!;
  await act(async () => previousDay.click());
  expect(onReviewDay).toHaveBeenCalledTimes(1);
  expect(onRequestReview).not.toHaveBeenCalled();

  const calendarDay = host.querySelector<HTMLButtonElement>(
    'section[aria-label="Recording calendar"] button[aria-label^="Oct 19, 2026"]',
  )!;
  await act(async () => calendarDay.click());
  expect(onReviewDay).toHaveBeenCalledTimes(2);
  expect(onRequestReview).not.toHaveBeenCalled();

  onRequestReview.mockClear();
  const pause = timeline.querySelector<HTMLButtonElement>(".tl-btn--play")!;
  expect(pause.getAttribute("aria-label")).toBe("Pause");
  await act(async () => pause.click());
  expect(onRequestReview).toHaveBeenCalledTimes(1);
  expect(onRequestReview.mock.calls[0][1]).toBe(false);
  previewHost.remove();
});

it("keeps the full saved-footage scrub, skip and speed controls in the shared read-only view", async () => {
  vi.setSystemTime(new Date("2026-10-20T09:00:00Z"));
  const startedAt = new Date("2026-10-20T14:00:00+07:00").getTime();
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar")) return { available: true, days: [] };
    return {
      available: true, date: "2026-10-20", revision: "shared-review",
      recordings: [{
        session_id: "saved-session", started_at: new Date(startedAt).toISOString(),
        duration_seconds: 300, target_fps: 4, playable: true, videos: { A: true, B: true },
      }],
    };
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null, cameraB: null, atSeconds, durationSeconds: 300, sampleIndex: Math.floor(atSeconds * 4),
  }));
  const previewHost = document.createElement("div");
  document.body.appendChild(previewHost);
  await act(async () => root.render(
    <RecordingsPage active live={false} status={null} showBoxes showLabels showPose={false}
      canEditIdentity={false} showStorageDetails={false} previewHost={previewHost}
      openRequest={{ id: 1, atMs: startedAt + 15000, sessionId: "saved-session", atSeconds: 15 }} />,
  ));
  expect(previewHost.querySelector<HTMLInputElement>('input[aria-label="Timeline time"]')?.disabled).toBe(false);
  expect(previewHost.querySelector('.tl-track[role="slider"]')).not.toBeNull();
  expect(previewHost.querySelector('[aria-label="Back 10 seconds"]')).not.toBeNull();
  expect(previewHost.querySelector('[aria-label="Forward 10 seconds"]')).not.toBeNull();
  expect(previewHost.querySelector<HTMLButtonElement>('.tl-speed')?.textContent).toBe("1x");
  await act(async () => previewHost.querySelector<HTMLButtonElement>('[aria-label="Forward 10 seconds"]')!.click());
  expect(vi.mocked(recordingFramePair).mock.calls.at(-1)?.[1]).toBeCloseTo(25, 1);
  await act(async () => previewHost.querySelector<HTMLButtonElement>('.tl-speed')!.click());
  expect(previewHost.querySelector<HTMLButtonElement>('.tl-speed')?.textContent).toBe("2x");
  expect([...host.querySelectorAll<HTMLElement>('.recordings-view .card-h > b')]
    .some((heading) => heading.textContent === "Storage")).toBe(false);
  previewHost.remove();
});

it("keeps play or pause intent across skips and timeline scrubs", async () => {
  vi.setSystemTime(new Date("2026-10-20T05:10:00Z"));
  const startedAt = "2026-10-20T08:00:00+07:00";
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path === "/api/v1/recordings/calendar") {
      return { available: true, revision: "calendar", days: [] };
    }
    const date = new URL(path, "http://test").searchParams.get("date");
    return {
      available: true,
      date,
      revision: "catalog",
      recordings: [{
        session_id: "sticky-player",
        started_at: startedAt,
        duration_seconds: 600,
        target_fps: 2,
        playable: true,
        videos: { A: true, B: true },
      }],
    };
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null,
    cameraB: null,
    atSeconds,
    durationSeconds: 600,
    sampleIndex: Math.round(atSeconds * 2),
  }));
  const previewHost = document.createElement("div");
  document.body.appendChild(previewHost);

  await act(async () => root.render(
    <RecordingsPage
      active
      status={null}
      showBoxes
      showLabels
      showPose={false}
      previewHost={previewHost}
      openRequest={{ id: 1, atMs: new Date("2026-10-20T08:01:00+07:00").getTime(), sessionId: "sticky-player", atSeconds: 60 }}
    />,
  ));
  expect(recordingFramePair).toHaveBeenCalled();
  expect(vi.mocked(recordingFramePair).mock.calls.at(-1)?.[5]).toEqual(expect.any(Function));

  const play = previewHost.querySelector<HTMLButtonElement>(".tl-btn--play")!;
  const forward = previewHost.querySelector<HTMLButtonElement>('[aria-label="Forward 10 seconds"]')!;
  const back = previewHost.querySelector<HTMLButtonElement>('[aria-label="Back 10 seconds"]')!;
  const range = previewHost.querySelector<HTMLInputElement>('[aria-label="Timeline time"]')!;

  expect(play.getAttribute("aria-label")).toBe("Play");
  await act(async () => play.click());
  expect(play.getAttribute("aria-label")).toBe("Pause");
  await act(async () => forward.click());
  expect(play.getAttribute("aria-label")).toBe("Pause");

  await act(async () => {
    range.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(range, "28860");
    range.dispatchEvent(new Event("input", { bubbles: true }));
    range.dispatchEvent(new Event("pointerup", { bubbles: true }));
  });
  expect(play.getAttribute("aria-label")).toBe("Pause");

  await act(async () => play.click());
  expect(play.getAttribute("aria-label")).toBe("Play");
  await act(async () => back.click());
  expect(play.getAttribute("aria-label")).toBe("Play");

  await act(async () => {
    range.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(range, "28920");
    range.dispatchEvent(new Event("input", { bubbles: true }));
    range.dispatchEvent(new Event("pointerup", { bubbles: true }));
  });
  expect(play.getAttribute("aria-label")).toBe("Play");
  previewHost.remove();
});

it("stops saved playback at the selected day boundary", async () => {
  const startedAt = Date.parse("2026-10-29T23:59:50+07:00");
  vi.setSystemTime(new Date(startedAt + 8000));
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar")) return { available: true, days: [] };
    if (path.includes("/locate?")) throw new Error("Playback crossed into another day");
    return {
      available: true,
      date: "2026-10-29",
      revision: "end-of-day",
      recordings: [{
        session_id: "day-end",
        started_at: new Date(startedAt).toISOString(),
        duration_seconds: 10,
        target_fps: 2,
        playable: true,
        videos: { A: true, B: true },
      }],
    };
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null, cameraB: null, atSeconds, durationSeconds: 10, sampleIndex: null,
  }));
  const previewHost = document.createElement("div");
  document.body.appendChild(previewHost);
  await act(async () => root.render(
    <RecordingsPage active status={null} showBoxes showLabels showPose={false}
      previewHost={previewHost}
      openRequest={{ id: 1, atMs: startedAt + 8000, sessionId: "day-end", atSeconds: 8, autoplay: true }} />,
  ));
  const play = previewHost.querySelector<HTMLButtonElement>(".tl-btn--play")!;
  expect(play.getAttribute("aria-label")).toBe("Pause");
  await act(async () => vi.advanceTimersByTimeAsync(3000));
  expect(play.getAttribute("aria-label")).toBe("Play");
  expect(vi.mocked(apiGet).mock.calls.some(([path]) => path.includes("/recordings/locate?"))).toBe(false);
  previewHost.remove();
});

it.each([true, false])("resolves unloaded playback coverage without jumping to a later catalog page (retained=%s)", async (retained) => {
  const start = new Date("2026-10-20T08:00:00+07:00").getTime();
  vi.setSystemTime(start + 3600000);
  const item = (session: string, offset: number) => ({
    session_id: session, started_at: new Date(start + offset).toISOString(),
    duration_seconds: 5, target_fps: 2, playable: true, videos: { A: true, B: true },
  });
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar")) return { available: true, days: [] };
    if (path.includes("/locate?")) return { available: retained, session_id: retained ? "next" : undefined };
    const focus = new URL(path, "http://test").searchParams.get("focus");
    return {
      available: true, date: "2026-10-20", revision: "paged",
      recordings: [item("first", 0), item("later-page", 3600000), ...(focus === "next" ? [item("next", 5000)] : [])],
    };
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null, cameraB: null, atSeconds, durationSeconds: 5,
    sampleIndex: Math.round(atSeconds * 2),
  }));
  const previewHost = document.createElement("div");
  document.body.appendChild(previewHost);
  await act(async () => root.render(
    <RecordingsPage active status={null} showBoxes showLabels showPose={false}
      previewHost={previewHost}
      openRequest={{ id: 1, atMs: start + 4500, sessionId: "first", atSeconds: 4.5 }} />,
  ));
  await act(async () => previewHost.querySelector<HTMLButtonElement>(".tl-btn--play")!.click());
  await act(async () => vi.advanceTimersByTimeAsync(2500));
  const sessions = vi.mocked(recordingFramePair).mock.calls.map(([session]) => session);
  expect(sessions).not.toContain("later-page");
  expect(sessions.includes("next")).toBe(retained);
  expect(apiGet).toHaveBeenCalledWith(expect.stringContaining("/recordings/locate?at="));
  if (!retained) {
    expect(previewHost.textContent).toContain("No retained footage at this time.");
    expect(previewHost.querySelector(".tl-btn--play")?.getAttribute("aria-label")).toBe("Play");
  }
  previewHost.remove();
});

it("lists continuous coverage across hour boundaries and separates recording gaps", async () => {
  vi.stubEnv("TZ", "America/Los_Angeles");
  vi.mocked(apiGet).mockImplementation(async (path) => {
    const date = new URL(path, "http://test").searchParams.get("date");
    return {
      available: true, date, revision: "coverage",
      recordings: [
        { session_id: "a", started_at: `${date}T08:58:00+07:00`, duration_seconds: 300, playable: true },
        { session_id: "b", started_at: `${date}T09:03:00+07:00`, duration_seconds: 300, playable: true },
        { session_id: "c", started_at: `${date}T09:09:00+07:00`, duration_seconds: 60, playable: true },
      ],
    };
  });
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes showLabels showPose={false} />));
  const footage = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "Footage");
  await act(async () => footage?.click());
  const rows = host.querySelectorAll(".recordings-review-card .list > div > .item");
  expect(rows).toHaveLength(2);
  const firstStart = new Date(`${siteDayValue()}T08:58:00+07:00`);
  const campusClock = new Intl.DateTimeFormat(undefined, {
    timeZone: "Asia/Phnom_Penh", hour: "numeric", minute: "2-digit", second: "2-digit",
  }).format(firstStart);
  expect(rows[0].textContent).toContain(campusClock);
  expect(rows[0].textContent).toContain("10m continuous footage");
  expect(rows[1].textContent).toContain("1m continuous footage");
  expect([...host.querySelectorAll(".recordings-review-card .row--note")].some((row) => row.textContent?.includes("1m gap"))).toBe(true);
});

it.each([12 * 3600, null])("does not misreport one recording page as the full day (calendar coverage=%s)", async (dayCoverage) => {
  vi.setSystemTime(new Date("2026-10-29T11:00:00Z"));
  const date = siteDayValue();
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path === "/api/v1/recordings/calendar") {
      return {
        available: true,
        days: dayCoverage === null ? [] : [{ date, coverage_seconds: dayCoverage }],
      };
    }
    return {
      available: true,
      date,
      revision: "paged-day",
      recordings: [{
        session_id: "recent",
        started_at: `${date}T15:00:00+07:00`,
        duration_seconds: 360,
        playable: true,
        videos: { A: true, B: true },
      }],
      next_before: "older-session",
    };
  });
  vi.mocked(recordingFramePair).mockResolvedValue({
    cameraA: null, cameraB: null, atSeconds: 359, durationSeconds: 360, sampleIndex: null,
  });
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes showLabels showPose={false} />));
  const stats = [...host.querySelectorAll(".grid-2 .stats .stat")].map((item) => item.textContent);
  expect(stats[0]).toContain("sessions shown");
  expect(stats[1]).toBe(dayCoverage === null ? "0.1 hshown" : "12.0 hcovered");
  expect(stats[2]).toContain("events shown");
  expect(stats[3]).toContain("review shown");
  expect(host.textContent).toContain("Play shown footage");
  expect(host.textContent).not.toContain("Play day");
});

it("keeps the first-page revision after loading older footage and drops removed sessions on revision change", async () => {
  vi.setSystemTime(new Date("2026-10-29T11:00:00Z"));
  const day = siteDayValue();
  let revision = "catalog-1";
  const session = (id: string, hour: number) => ({
    session_id: id,
    started_at: `${day}T${String(hour).padStart(2, "0")}:00:00+07:00`,
    duration_seconds: 60,
    playable: true,
    videos: { A: true, B: true },
  });
  const catalogRequests: URL[] = [];
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar")) return { available: true, days: [] };
    const url = new URL(path, "http://test");
    catalogRequests.push(url);
    if (url.searchParams.has("before")) {
      return { available: true, date: day, revision: "older-page-revision", recordings: [session("older", 8)], next_before: null };
    }
    if (url.searchParams.get("revision") === revision) {
      return { available: true, date: day, revision, unchanged: true };
    }
    return {
      available: true, date: day, revision,
      recordings: revision === "catalog-1" ? [session("newest", 10)] : [],
      next_before: revision === "catalog-1" ? "newest" : null,
    };
  });
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes={false} showLabels={false} showPose={false} />));
  const loadOlder = [...host.querySelectorAll<HTMLButtonElement>("button")]
    .find((button) => button.textContent?.includes("Load older footage"));
  expect(loadOlder).toBeDefined();
  await act(async () => loadOlder!.click());
  expect(host.textContent).toContain("2sessions");

  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(catalogRequests.at(-1)?.searchParams.get("revision")).toBe("catalog-1");
  expect(host.textContent).toContain("2sessions");

  revision = "catalog-2"; // Retention removed both sessions while this day was open.
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(host.textContent).toContain("No saved footage on this day.");
  expect(host.textContent).not.toContain("2sessions");
});

it("ignores an older-footage page that finishes after a day change", async () => {
  vi.setSystemTime(new Date("2026-10-29T11:00:00Z"));
  const today = siteDayValue();
  let finishOlder!: (value: unknown) => void;
  const older = new Promise((resolve) => { finishOlder = resolve; });
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar")) return { available: true, days: [] };
    const url = new URL(path, "http://test");
    const date = url.searchParams.get("date");
    if (url.searchParams.has("before")) return older;
    return {
      available: true, date, revision: `revision-${date}`,
      recordings: [{
        session_id: date === today ? "today-recording" : "yesterday-recording",
        started_at: `${date}T08:00:00+07:00`,
        duration_seconds: 60,
        playable: true,
      }],
      next_before: date === today ? "today-recording" : null,
    };
  });
  const previewHost = document.createElement("div");
  document.body.appendChild(previewHost);
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes={false} showLabels={false} showPose={false} previewHost={previewHost} />));
  const loadOlder = [...host.querySelectorAll<HTMLButtonElement>("button")]
    .find((button) => button.textContent?.includes("Load older footage"))!;
  await act(async () => loadOlder.click());
  await act(async () => previewHost.querySelector<HTMLButtonElement>('[aria-label="Previous day"]')!.click());
  expect(host.textContent).toContain("Oct 28");
  finishOlder({
    available: true, date: today, revision: "older-revision",
    recordings: [{ session_id: "late-older", started_at: `${today}T07:00:00+07:00`, duration_seconds: 60, playable: true }],
  });
  await act(async () => Promise.resolve());
  expect(host.textContent).toContain("Oct 28");
  expect(host.textContent).not.toContain("late-older");
  expect(host.textContent).not.toContain("Loading footage");
  previewHost.remove();
});

it("does not poll room devices while their page is hidden", async () => {
  vi.mocked(apiGet).mockResolvedValue({});
  await act(async () => root.render(<RoomPage active={false} />));
  await act(async () => vi.advanceTimersByTimeAsync(30000));
  expect(apiGet).not.toHaveBeenCalled();
  await act(async () => root.render(<RoomPage active />));
  expect(apiGet).toHaveBeenCalledTimes(1);
  await act(async () => root.render(<RoomPage active={false} />));
  await act(async () => vi.advanceTimersByTimeAsync(30000));
  expect(apiGet).toHaveBeenCalledTimes(1);
});

it("keeps AC edits pending until Save and preserves accepted light state through stale Tuya readback", async () => {
  const roomState = {
    available: true,
    ac: { power: false, temperature: 24, mode: "cool", fan: "low" },
    lights: { front: false, back: false },
    lights_online: false,
    automation: { policy: { enabled: false }, inside: { total: 0, named: [] }, state: "disabled" },
    door: { policy: { enabled: false, allowed_roles: [], relock_seconds: 30 } },
  };
  vi.mocked(apiGet).mockResolvedValue(roomState);
  vi.mocked(roomControl).mockImplementation(async (payload) => {
    const command = payload as Record<string, unknown>;
    if (command.target === "ac") {
      return { accepted: true, target: "ac", ac: { power: true, temperature: 24, mode: "cool", fan: "low" } };
    }
    return { accepted: true, target: "light", load: "front", state: true };
  });

  await act(async () => root.render(<RoomPage active />));
  const acPower = host.querySelector<HTMLInputElement>('input[aria-label="AC power command"]')!;
  const warmer = host.querySelector<HTMLButtonElement>('button[aria-label="Warmer"]')!;
  const save = host.querySelector<HTMLButtonElement>(".ac-remote-save .btn")!;
  expect(acPower.checked).toBe(false);
  await act(async () => acPower.click());
  await act(async () => warmer.click());
  expect(acPower.checked).toBe(true);
  expect(roomControl).not.toHaveBeenCalled();
  expect(host.textContent).toContain("Pending command not sent");

  await act(async () => save.click());
  expect(roomControl).toHaveBeenCalledWith({
    target: "ac", power: true, temperature: 25, mode: "cool", fan: "low",
  });
  expect(host.textContent).toContain("No pending changes");

  const front = [...host.querySelectorAll<HTMLButtonElement>(".zone-btn")]
    .find((button) => button.textContent?.includes("Front"))!;
  await act(async () => front.click());
  expect(front.textContent).toContain("On");
  await act(async () => vi.advanceTimersByTimeAsync(6000));
  expect(front.textContent).toContain("On");
});

it("keeps working lights available when the independent IR hub is offline", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    ac: { power: true, temperature: 24, mode: "cool", fan: "low" },
    ac_online: false,
    lights: { front: false, back: false },
    lights_online: true,
    automation: { policy: { enabled: false }, inside: { total: 0, named: [] }, state: "disabled" },
    door: { policy: { enabled: false, allowed_roles: [], relock_seconds: 30 } },
  });
  vi.mocked(roomControl).mockResolvedValue({ accepted: true, target: "light", load: "front", state: true });

  await act(async () => root.render(<RoomPage active />));

  expect(host.textContent).toContain("IR hub offline");
  expect(host.textContent).toContain("Last virtual state");
  expect(host.textContent).toContain("Reconnect IR 5 in Smart Life");
  expect(host.querySelector<HTMLInputElement>('input[aria-label="AC power command"]')!.disabled).toBe(true);
  expect(host.querySelector<HTMLButtonElement>('.ac-remote-save .btn')!.disabled).toBe(true);

  const front = [...host.querySelectorAll<HTMLButtonElement>(".zone-btn")]
    .find((button) => button.textContent?.includes("Front"))!;
  expect(front.disabled).toBe(false);
  await act(async () => front.click());
  expect(roomControl).toHaveBeenCalledWith({ target: "light", load: "front", state: true });
});

it("keeps AC controls available when only the independent light status fails", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    ac: { power: false, temperature: 24, mode: "cool", fan: "low" },
    ac_online: true,
    lights: {},
    lights_online: false,
    lights_error: "light cloud path unavailable",
    automation: { policy: { enabled: false }, inside: { total: 0, named: [] }, state: "disabled" },
    door: { policy: { enabled: false, allowed_roles: [], relock_seconds: 30 } },
  });

  await act(async () => root.render(<RoomPage active />));

  expect(host.textContent).toContain("Lights · light cloud path unavailable");
  expect(host.textContent).not.toContain("Control unavailable");
  expect(host.querySelector<HTMLInputElement>('input[aria-label="AC power command"]')!.disabled).toBe(false);
  const front = [...host.querySelectorAll<HTMLButtonElement>(".zone-btn")]
    .find((button) => button.textContent?.includes("Front"))!;
  expect(front.disabled).toBe(true);
});

function candidateReport(): FaceGalleryReviewPayload {
  return {
    available: true,
    profiles: [{
      profile_id: "candidate-a", display_name: "Unnamed abc123", encounter_id: "encounter-a",
      encounter_ids: ["encounter-a", "encounter-b"], capture_count: 3, usable_capture_count: 2,
      selected_capture_ids: ["capture-a"], suggested_group: true,
      current_crop_contract: true,
      created_at: 1000, last_seen_at: 2000, ready_to_review: true, coverage_complete: false,
      slots: [{ view: "center", label: "Forward", capture_id: "capture-a", selection_score: 0.8 }],
    }],
    encounters: [
      { encounter_id: "encounter-a", captures: [{ capture_id: "capture-a", eligible: true, selection_score: 0.8, native_face_side_px: 112 }] },
      { encounter_id: "encounter-b", captures: [
        { capture_id: "capture-b", eligible: true, selection_score: 0.75, native_face_side_px: 80, defects: [] },
        { capture_id: "capture-poor", eligible: false, selection_score: 0.99, native_face_side_px: 45, defects: ["Small native face"] },
      ] },
    ],
  };
}

it("shows exact profile sources and quality without treating suggestions as confirmed", async () => {
  vi.mocked(apiGet).mockResolvedValue(candidateReport());
  await act(async () => root.render(<CandidateProfilesPage active />));
  const profile = host.querySelector<HTMLButtonElement>(".candidate-profile-card");
  await act(async () => profile?.click());
  expect(host.textContent).toContain("suggested group");
  expect(host.textContent).toContain("112 native px");
  expect(host.textContent).toContain("Selection rank");
  expect(host.textContent).toContain("Excluded from enrollment");
  expect(getFaceGalleryCaptureImage).toHaveBeenCalledWith("capture-a");
  expect(host.querySelector<HTMLImageElement>("img.candidate-face")?.src).toContain("data:image/png");
});

it("shows the automatic lifecycle only as a read-only preview", async () => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v2",
    full_profiles_loaded: 6,
    half_profiles: 87,
    locked_half_profiles: 37,
    persisted: false,
  };
  vi.mocked(apiGet).mockResolvedValue(report);
  await act(async () => root.render(<CandidateProfilesPage active />));
  expect(host.textContent).toContain("Automatic lifecycle preview: 87 half profiles, 37 locked, 6 full enrollments competing.");
  expect(host.textContent).toContain("Not yet persisted; automatic profiles are read-only; review groups remain operator-controlled and do not route identities.");
});

it("names a persisted automatic profile from its exact lifecycle source snapshot", async () => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v4",
    full_profiles_loaded: 6,
    half_profiles: 1,
    locked_half_profiles: 1,
    persisted: true,
  };
  report.lifecycle_profiles = [{
    ...report.profiles![0]!,
    profile_id: "half:encounter-a",
    display_name: "Unnamed encounter-a",
    lifecycle_state: "locked",
  }];
  report.encounters = [...(report.encounters ?? [])].reverse();
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(sendControl).mockResolvedValue({ ok: true });
  await act(async () => root.render(<CandidateProfilesPage active />));
  expect(host.textContent).toContain("Automatic lifecycle state: 1 half profile, 1 locked, 6 full enrollments competing.");
  expect(host.textContent).toContain("Automatic profiles");
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  expect(host.textContent).toContain("persisted automatic half identity");
  expect(host.textContent).not.toContain("Separate person");
  const input = host.querySelector<HTMLInputElement>("#candidate-profile-name")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "Student One");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => host.querySelector<HTMLFormElement>(".candidate-profile-name")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  expect(sendControl).toHaveBeenCalledWith("face_gallery.promote", {
    encounter_id: "encounter-a",
    label: "Student One",
    confirmed_encounter_ids: ["encounter-a", "encounter-b"],
    capture_ids: ["capture-a", "capture-b"],
    lifecycle_profile_id: "half:encounter-a",
  });
});

it("filters automatic profiles by lock state, labels mature state, and deletes an automatic profile atomically", async () => {
  const report = candidateReport();
  report.lifecycle = {
    candidate_id: "adaface-staged-provisional-v4",
    full_profiles_loaded: 6,
    half_profiles: 2,
    locked_half_profiles: 1,
    persisted: true,
  };
  report.lifecycle_profiles = [
    {
      ...report.profiles![0]!,
      profile_id: "half:encounter-a",
      display_name: "Unnamed encounter-a",
      lifecycle_state: "locked",
    },
    {
      ...report.profiles![0]!,
      profile_id: "half:encounter-b",
      encounter_id: "encounter-b",
      encounter_ids: ["encounter-b"],
      display_name: "Unnamed encounter-b",
      lifecycle_state: "mature",
    },
  ];
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({ ok: true });
  const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
  try {
    await act(async () => root.render(<CandidateProfilesPage active />));
    expect(host.textContent).toContain("Locked half identity");
    expect(host.textContent).toContain("Mature half identity");
    const lockedBtn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Locked (1)");
    await act(async () => lockedBtn?.click());
    expect(host.querySelectorAll(".candidate-profile-card")).toHaveLength(1);
    expect(host.textContent).not.toContain("Mature half identity");
    await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
    const deleteBtn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Delete profile");
    await act(async () => deleteBtn?.click());
    expect(setFaceGalleryReviewAction).toHaveBeenCalledWith("delete", "encounter-a", undefined, ["encounter-a", "encounter-b"]);
  } finally {
    confirmSpy.mockRestore();
  }
});

it("names only explicitly included encounters and the displayed source faces", async () => {
  vi.mocked(apiGet).mockResolvedValue(candidateReport());
  vi.mocked(sendControl).mockResolvedValue({ ok: true });
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  const input = host.querySelector<HTMLInputElement>("#candidate-profile-name")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "Student One");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => host.querySelector<HTMLFormElement>(".candidate-profile-name")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  expect(sendControl).toHaveBeenCalledWith("face_gallery.promote", {
    encounter_id: "encounter-a", label: "Student One",
    confirmed_encounter_ids: ["encounter-a", "encounter-b"],
    capture_ids: ["capture-a", "capture-b"],
  });
});

it("separates a suggested encounter through one explicit correction", async () => {
  vi.mocked(apiGet).mockResolvedValue(candidateReport());
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({});
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  const separate = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "Separate person");
  await act(async () => separate?.click());
  expect(setFaceGalleryReviewAction).toHaveBeenCalledWith("separate", "encounter-a", "encounter-b");
});

it("combines every confirmed member and shows the other profile's sources", async () => {
  const report = candidateReport();
  const first = report.profiles![0]!;
  report.profiles!.push({ ...first, profile_id: "other-profile", encounter_id: "encounter-c",
    display_name: "Unnamed other", encounter_ids: ["encounter-c", "encounter-d"], selected_capture_ids: ["capture-c"] });
  report.encounters!.push(
    { encounter_id: "encounter-c", captures: [{ capture_id: "capture-c", eligible: true, selection_score: 0.8, native_face_side_px: 112 }] },
    { encounter_id: "encounter-d", captures: [{ capture_id: "capture-d", eligible: true, selection_score: 0.8, native_face_side_px: 112 }] },
  );
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({});
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")?.click());
  const profilePicker = host.querySelector<HTMLButtonElement>(".candidate-profile-correction .pick")!;
  await act(async () => profilePicker.click());
  const other = [...document.body.querySelectorAll<HTMLButtonElement>(".popover.is-open .opt")]
    .find((button) => button.textContent?.includes("Unnamed other"))!;
  await act(async () => other.click());
  expect(host.textContent).toContain("Check every face in both profiles");
  expect(getFaceGalleryCaptureImage).toHaveBeenCalledWith("capture-d");
  const combine = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "Same person");
  await act(async () => combine?.click());
  expect(setFaceGalleryReviewAction).toHaveBeenCalledWith("link", "encounter-a", "encounter-c",
    ["encounter-a", "encounter-b", "encounter-c", "encounter-d"]);
});

it("does not poll profiles while the page is hidden", async () => {
  await act(async () => root.render(<CandidateProfilesPage active={false} />));
  await act(async () => vi.advanceTimersByTimeAsync(30000));
  expect(apiGet).not.toHaveBeenCalled();
});

it("reuses the profile report when the server revision is unchanged", async () => {
  const report = candidateReport();
  report.revision = "profiles-r1";
  vi.mocked(apiGet)
    .mockResolvedValueOnce(report)
    .mockResolvedValue({ available: true, revision: "profiles-r1", unchanged: true });
  await act(async () => root.render(<CandidateProfilesPage active />));
  await act(async () => vi.advanceTimersByTimeAsync(10000));
  expect(apiGet).toHaveBeenCalledTimes(2);
  expect(vi.mocked(apiGet).mock.calls[1]![0]).toContain("revision=profiles-r1");
  expect(host.querySelector(".candidate-profile-card")).not.toBeNull();
});

it("keeps rejected evidence inspectable without offering it for enrollment", async () => {
  const report = candidateReport();
  report.profiles![0].usable_capture_count = 0;
  report.profiles![0].ready_to_review = false;
  for (const encounter of report.encounters!) for (const capture of encounter.captures!) capture.eligible = false;
  vi.mocked(apiGet).mockResolvedValue(report);
  vi.mocked(sendControl).mockClear();
  await act(async () => root.render(<CandidateProfilesPage active />));
  expect(host.querySelector(".candidate-profile-card")).toBeNull();
  const show = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent?.startsWith("Show excluded profiles"))!;
  await act(async () => show.click());
  await act(async () => host.querySelector<HTMLButtonElement>(".candidate-profile-card")!.click());
  expect(host.textContent).toContain("Needs clearer faces");
  expect(host.textContent).toContain("Excluded from enrollment");
  const input = host.querySelector<HTMLInputElement>("#candidate-profile-name")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "Student One");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  expect(host.querySelector<HTMLButtonElement>(".candidate-profile-name button")!.disabled).toBe(true);
  await act(async () => host.querySelector<HTMLFormElement>(".candidate-profile-name")!.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true })));
  expect(sendControl).not.toHaveBeenCalled();
});
