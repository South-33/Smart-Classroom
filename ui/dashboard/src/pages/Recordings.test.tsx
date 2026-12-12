// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
  recordingFramePair: vi.fn(),
  setRecordingPassageIdentity: vi.fn(),
}));
vi.mock("../components/CameraPreview", () => ({ CameraPreview: ({ notice }: { notice?: string }) => notice ? <div role="status">{notice}</div> : null }));
import { apiGet, recordingFramePair } from "../api";
import { RecordingsPage } from "./Recordings";
import { siteDayValue } from "../lib/siteTime";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  vi.mocked(recordingFramePair).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
  vi.unstubAllEnvs();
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
    expect.any(AbortSignal),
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

it("resolves a sighting against the exact source rather than a loaded legacy range", async () => {
  const date = "2026-10-20";
  const started_at = date + "T08:00:00+07:00";
  const atMs = Date.parse(started_at) + 1750;
  vi.setSystemTime(atMs + 60000);
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar")) return { available: true, days: [] };
    if (path.includes("/locate?")) return { available: true, session_id: "indexed", at_seconds: 1.7495 };
    const focus = new URL(path, "http://test").searchParams.get("focus");
    return {
      date, available: true, revision: "source", recordings: [{
        session_id: focus || "legacy", started_at, duration_seconds: 10, playable: true,
        timing_quality: focus ? "source_indexed" : "approximate_legacy", target_fps: focus ? 15 : 2,
      }],
    };
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null, cameraB: null, atSeconds, durationSeconds: 10, sampleIndex: 26,
  }));
  await act(async () => root.render(
    <RecordingsPage active status={null} showBoxes showLabels showPose={false} openRequest={{ id: 5, atMs }} />,
  ));
  expect(vi.mocked(recordingFramePair).mock.calls.map(([session, seconds]) => [session, seconds]))
    .toEqual([["indexed", 1.7495]]);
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
      canEditIdentity={false} previewHost={previewHost}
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
    if (path.includes("/locate?")) {
      const at = Number(new URL(path, "http://test").searchParams.get("at"));
      if (retained || at >= (start + 8250) / 1000) return { available: true, session_id: "next" };
      return { available: false, previous_end: (start + 5000) / 1000, next_at: (start + 8250) / 1000 };
    }
    const focus = new URL(path, "http://test").searchParams.get("focus");
    return {
      available: true, date: "2026-10-20", revision: "paged",
      recordings: [item("first", 0), item("later-page", 3600000), ...(focus === "next"
        ? [{ ...item("next", retained ? 5000 : 8250), target_fps: 15, retention_class: "event" }] : [])],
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
    expect(previewHost.textContent).toContain("Recording gap at this time.");
    expect(previewHost.textContent).toContain("3.25 seconds without indexed footage");
    expect(previewHost.querySelector(".tl-btn--play")?.getAttribute("aria-label")).toBe("Play");
    await act(async () => previewHost.querySelector<HTMLButtonElement>(".resume-recording")!.click());
    expect(vi.mocked(recordingFramePair).mock.calls.at(-1)?.[0]).toBe("next");
    expect(previewHost.textContent).toContain("Event · 15 FPS target");
    expect(previewHost.querySelector(".tl-btn--play")?.getAttribute("aria-label")).toBe("Pause");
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
  const selected = host.querySelector('.cal-day[aria-pressed="true"]');
  expect(selected?.getAttribute("aria-label")).toContain(dayCoverage === null ? "6m shown" : "12h saved");
  expect(host.textContent).toContain("Older");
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
  expect(host.querySelectorAll(".recordings-review-grid .item")).toHaveLength(2);

  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(catalogRequests.at(-1)?.searchParams.get("revision")).toBe("catalog-1");
  expect(host.querySelectorAll(".recordings-review-grid .item")).toHaveLength(2);

  revision = "catalog-2"; // Retention removed both sessions while this day was open.
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(host.textContent).toContain("No saved footage on this day.");
  expect(host.querySelectorAll(".recordings-review-grid .item")).toHaveLength(0);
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
  expect(host.querySelector('.cal-day[aria-pressed="true"]')?.getAttribute("aria-label")).toContain("Oct 28");
  expect(previewHost.querySelector(".tl-day b")?.textContent).toContain("Oct 28");
  finishOlder({
    available: true, date: today, revision: "older-revision",
    recordings: [{ session_id: "late-older", started_at: `${today}T07:00:00+07:00`, duration_seconds: 60, playable: true }],
  });
  await act(async () => Promise.resolve());
  expect(host.querySelector('.cal-day[aria-pressed="true"]')?.getAttribute("aria-label")).toContain("Oct 28");
  expect(previewHost.querySelector(".tl-day b")?.textContent).toContain("Oct 28");
  const periods = host.querySelectorAll(".recordings-review-grid .item");
  expect(periods).toHaveLength(1);
  expect(periods[0].textContent).toContain("8:00");
  expect(periods[0].textContent).not.toContain("7:00");
  expect(host.textContent).not.toContain("Loading footage");
  previewHost.remove();
});

