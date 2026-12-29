// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { apiGet, recordingFramePair, sendControl } from "./api";
import type { AttendanceEvent } from "./types";

vi.mock("./api", () => ({ apiGet: vi.fn(), recordingFramePair: vi.fn(), prefetchGet: vi.fn(), sendControl: vi.fn(async () => ({ controls: [] })) }));
vi.mock("./components/CameraPreview", () => ({
  CameraPreview: ({ slot, active }: { slot: string; active: boolean }) =>
    active ? <video aria-label={slot} /> : null,
}));

const sharedPages = ["Home", "Health", "Attendance", "Recordings"];
const phonePages = ["Home", "Attendance", "Health"];
const operatorPages = ["Home", "Health", "Attendance", "Cameras", "Room", "Enrollment", "Profiles", "Recordings"];
const get = vi.mocked(apiGet);
const scroll = HTMLElement.prototype.scrollTo;
let root: Root;
let host: HTMLElement;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  HTMLElement.prototype.scrollTo = vi.fn();
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
  HTMLElement.prototype.scrollTo = scroll;
  get.mockReset();
  vi.mocked(recordingFramePair).mockReset();
  vi.mocked(sendControl).mockClear();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function renderDashboard(
  profile: "shared" | "operator", mobile = false, authenticated = true,
  readStatus = async (): Promise<Record<string, unknown>> => ({ state: "running", recorder: { effective_fps: 2 } }),
  crossingAt?: number, sightings: AttendanceEvent[] = [],
) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: mobile && query.includes("max-width"),
    addEventListener() {},
    removeEventListener() {},
  }));
  const admin = profile === "operator";
  get.mockImplementation(async (path) => {
    if (path === "/api/v1/bootstrap") return {
      profile,
      authenticated,
      pages: (admin ? operatorPages : sharedPages).slice(1).map((label) => label.toLowerCase()),
      capabilities: {
        live: true,
        recording_overlays: true,
        live_overlays: admin,
        recording_identity_edit: admin,
        service_control: admin,
        lcd: admin,
      },
    };
    if (path === "/api/v1/status") return readStatus();
    const date = new URL(path, location.origin).searchParams.get("date");
    return {
      available: true, date, days: [], recordings: [], recording_available: true, journal_available: true,
      events: crossingAt && path.startsWith("/api/v1/attendance?")
        ? [{ event_id: "arrival", occurred_at: crossingAt, kind: "entered", subject_id: "known:Arun" }] : path.startsWith("/api/v1/attendance?") ? sightings : [],
      movement_summary: { entries: crossingAt ? 1 : 0, exits: 0 },
    };
  });
  await act(async () => root.render(<App />));
}

const click = async (selector: string) =>
  act(async () => host.querySelector<HTMLButtonElement>(selector)!.click());
const tabNames = () => [...host.querySelectorAll("nav button")].map((b) => b.textContent);
const currentPage = () => host.querySelector("main")?.getAttribute("aria-label");
const privateControl = () => host.querySelector(".engine-state, .door-link, .layers, button.device, .more");

it.each([false, true])("keeps shared pages and the archive reachable and read-only (mobile=%s)", async (mobile) => {
  await renderDashboard("shared", mobile);
  const tabs = mobile ? phonePages : sharedPages;
  expect(tabNames()).toEqual(tabs);
  expect(host.querySelector(".mobile-nav")).toBeNull();
  expect(privateControl()).toBeNull();
  expect(currentPage()).toBe("Home");
  await click('button[aria-label="Browse recordings"]');
  expect(currentPage()).toBe("Recordings");
  expect(host.querySelector('[aria-label="Recording calendar"]')).toBeTruthy();
  for (const [index, page] of tabs.entries()) {
    await click("nav button:nth-child(" + (index + 1) + ")");
    expect(currentPage()).toBe(page);
    expect(host.querySelector("nav [aria-current=page]")?.textContent).toBe(page);
    if (page === "Health") expect(host.textContent).toContain("2 FPS");
    expect(privateControl()).toBeNull();
  }
  expect(get.mock.calls.every(([path]) => /^\/api\/v1\/(bootstrap|status|attendance|recordings)\b/.test(path))).toBe(true);
});

it.each(["shared", "operator"] as const)("keeps both live feeds mounted across %s phone tabs", async (profile) => {
  await renderDashboard(profile, true);
  const pair = [...host.querySelectorAll("video")];
  expect(pair.map((v) => v.getAttribute("aria-label"))).toEqual(["A", "B"]);
  expect(host.querySelector(".light-field")).toBeNull();
  expect(host.querySelector(".recent .movement-counts")?.textContent).toBe("No crossings yet");
  expect(!!host.querySelector(".door-link")).toBe(profile === "operator");
  await click(".roll");
  expect(currentPage()).toBe("Attendance");
  expect(host.querySelector(".tl")).toBeTruthy();
  expect(recordingFramePair).not.toHaveBeenCalled();
  await click('button[aria-label="Enlarge Outside"]');
  expect(host.querySelector(".tl")).toBeTruthy();
  expect(!!host.querySelector(".layers")).toBe(profile === "operator");
  if (profile === "operator") {
    await click('button[aria-label="Pose"]');
    expect(sendControl).toHaveBeenCalledWith("preview.overlay.set", { name: "pose", enabled: true });
  }
  await click(".fullscreen");
  expect(host.querySelector(".monitor")?.getAttribute("data-full")).toBe("true");
  expect(host.querySelector(".tl")).toBeTruthy();
  await act(async () => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" })); });
  expect(host.querySelector(".monitor")?.getAttribute("data-full")).toBe("false");
  expect(host.querySelector(".monitor")?.getAttribute("data-zoom")).toBe("B");
  await click('[data-cam="B"] .zoom');
  expect(host.querySelector(".monitor")?.getAttribute("data-zoom")).toBe("");
  for (const [index, page] of phonePages.entries()) {
    await click("nav button:nth-child(" + (index + 1) + ")");
    expect(currentPage()).toBe(page);
    const next = host.querySelectorAll("video");
    expect(next).toHaveLength(2);
    expect(next[0]).toBe(pair[0]);
    expect(next[1]).toBe(pair[1]);
  }
  expect(host.querySelector(".tl")).toBeTruthy();
  if (profile === "operator") {
    await click('button[aria-label="More pages"]');
    expect(host.querySelector(".engine-state")).toBeTruthy();
    expect(tabNames()).toEqual(expect.arrayContaining(operatorPages));
  } else {
    expect(privateControl()).toBeNull();
    expect(get.mock.calls.some(([path]) => path.includes("/room"))).toBe(false);
  }
});

it.each(["shared", "operator"] as const)("leaves %s phone playback at the same expanded student", async (profile) => {
  vi.setSystemTime(new Date("2026-12-12T09:15:00+07:00"));
  await renderDashboard(profile, true, true, async () => ({
    state: "running", enrollment: { identity_states: [{ label: "Arun", roles: ["student"] }] },
  }), Date.now() / 1000 - 60);
  expect(host.querySelector(".recent .crossing")?.textContent).toContain("09:14:00");
  await click(".roll");
  await click(".person-row");
  const event = host.querySelector<HTMLButtonElement>(".moment button")!;
  event.focus();
  const workspace = host.querySelector<HTMLElement>(".workspace")!;
  const desk = host.querySelector<HTMLElement>(".desk")!;
  desk.scrollTop = 240;
  await act(async () => event.click());
  expect(workspace.dataset.review).toBe("true");
  expect(document.activeElement).toBe(host.querySelector(".tl-live"));
  expect(host.querySelector<HTMLElement>(".timeline-drawer")?.hidden).toBe(true);
  await click('button[aria-label="Timeline options"]');
  expect(host.querySelector<HTMLElement>(".timeline-drawer")?.hidden).toBe(false);
  expect(host.querySelector('button[aria-label="Diagnostics"]')).toBeNull();
  await click(".tl-live");
  expect(document.activeElement).toBe(event);
  expect(desk.scrollTo).toHaveBeenLastCalledWith(0, 240);
  expect(host.querySelector(".person-row")?.getAttribute("aria-expanded")).toBe("true");
  expect(host.querySelector(".tl-live")?.getAttribute("aria-pressed")).toBe("true");
  expect(host.querySelectorAll("video")).toHaveLength(2);
});

it("keeps playing from live at a crossing and respects a later pause", async () => {
  vi.setSystemTime(new Date("2026-12-12T09:15:00+07:00"));
  const at = Date.now() / 1000 - 60;
  vi.mocked(recordingFramePair).mockResolvedValue({
    cameraA: null, cameraB: null, atSeconds: 0, durationSeconds: 120, sampleIndex: 0,
  });
  await renderDashboard("shared", true, true, undefined, undefined, [{
    event_id: "crossing", kind: "entered", occurred_at: at, subject_id: "known:Arun",
    recording_session_id: "door", recording_at_seconds: 0,
  }]);
  const transport = () => host.querySelector(".tl-btn--play")?.getAttribute("aria-label");
  await click(".crossings button");
  expect(transport()).toBe("Pause");
  expect(vi.mocked(recordingFramePair).mock.calls[0].slice(0, 2)).toEqual(["door", 0]);
  await click(".tl-btn--play");
  await click(".crossings button");
  expect(transport()).toBe("Play");
});

it("lets phone viewers choose an archive day before playing it and keeps it on return", async () => {
  vi.setSystemTime(new Date("2026-12-12T09:15:00+07:00"));
  await renderDashboard("shared", true);
  await click('button[aria-label="Browse recordings"]');
  const date = '.archive [data-day="2026-12-11"]';
  await click(date);
  expect(host.querySelector(date)?.getAttribute("aria-pressed")).toBe("true");
  expect(host.querySelector(".tl-live")?.getAttribute("aria-pressed")).toBe("true");
  expect(host.querySelector<HTMLInputElement>(".finder input")?.value).toBe("08:00:00");
  await click('button[aria-label="Open footage at selected time"]');
  expect(host.querySelector(".tl-live")?.getAttribute("aria-pressed")).toBe("false");
  await click(".tl-live");
  expect(host.querySelector(".tl-live")?.getAttribute("aria-pressed")).toBe("true");
  expect(host.querySelector(date)?.getAttribute("aria-pressed")).toBe("true");
  expect(host.querySelector<HTMLInputElement>(".finder input")?.value).toBe("08:00:00");
});

it("does not present missing operator telemetry as a zero-sized class on phones", async () => {
  await renderDashboard("operator", true);
  expect(host.querySelector(".roll")?.textContent).not.toContain("/ 0");
  await click(".roll");
  expect(host.textContent).toContain("Student list unavailable");
  expect(host.querySelector(".attendance-tools .seg button")?.textContent).toBe("Students");
});

it("keeps unauthenticated viewers at the PIN screen without starting data polls", async () => {
  await renderDashboard("shared", false, false);
  await act(async () => vi.advanceTimersByTimeAsync(20000));
  expect(host.querySelector("#viewer-access-code")).toBeTruthy();
  expect(host.querySelector("nav, .workspace")).toBeNull();
  expect(get.mock.calls.map(([path]) => path)).toEqual(["/api/v1/bootstrap"]);
});

const sharedStatus = {
  state: "running",
  streams: { A: { processed: { current_2s: 30 } } },
  enrollment: { identity_states: Array.from({ length: 5 }, (_, i) => ({ label: "Student " + i, roles: ["student"] })) },
};
const headline = () => host.querySelector(".overview h1")?.textContent;
const nextPoll = () => act(async () => vi.advanceTimersByTimeAsync(1000));

it("warns on the affected phone feed only if darkness actually prevents recording", async () => {
  await renderDashboard("shared", true, true, async () => ({
    ...sharedStatus,
    presence: { available: true, total: 0 },
    streams: {
      A: { processed: { current_2s: 30 }, detector_signal: { enabled: true, usable: false } },
      B: { processed: { current_2s: 30 }, exposure: { adaptive_exposure_firmware_low_light_active: true } },
    },
  }));
  expect(host.querySelector('[data-cam="A"] .feed-notice')?.textContent).toBe("Too dark to record");
  expect(host.querySelector('[data-cam="B"] .feed-notice')).toBeNull();
  expect(headline()).toBe("Count unavailable");
  expect(host.querySelectorAll("video")).toHaveLength(1);
  const outside = host.querySelector('[data-cam="B"] video');
  await click(".sleeping-feed");
  expect(host.querySelectorAll("video")).toHaveLength(2);
  await click('[data-cam="A"] .zoom');
  expect(host.querySelectorAll("video")).toHaveLength(1);
  expect(host.querySelector('[data-cam="B"] video')).toBe(outside);
});

it("does not link an unsaved detector hit to background footage", async () => {
  await renderDashboard("operator", true, true, async () => ({
    ...sharedStatus, presence: { available: true, total: 0 },
    streams: { A: { processed: { current_2s: 30 }, last_person_detected_at_ns: 1e9 } },
    published_at_monotonic_ns: 1621e9,
  }));
  expect(host.querySelector(".sighting")).toBeNull();
});

it("opens the latest indexed indoor sighting at its saved offset, independently of crossings", async () => {
  vi.setSystemTime(new Date("2026-12-12T09:15:00+07:00"));
  const at = Date.parse("2026-12-12T08:48:03+07:00") / 1000;
  const saved = {
    occurred_at: at, kind: "seen_inside", historical_source: "recording_presence",
    recording_timing_quality: "source_indexed", recording_session_id: "indoor", recording_at_seconds: 0,
  };
  vi.mocked(recordingFramePair).mockResolvedValue({
    cameraA: null, cameraB: null, atSeconds: 0, durationSeconds: 60, sampleIndex: 0,
  });
  await renderDashboard("operator", true, true, async () => ({
    ...sharedStatus, presence: { available: true, total: 0 },
  }), undefined, [
    saved,
    { ...saved, occurred_at: at - 120, recording_at_seconds: 20 },
    { ...saved, occurred_at: at + 120, kind: "seen_outside" },
    { ...saved, occurred_at: at + 180, recording_at_seconds: null },
    { ...saved, occurred_at: at + 240, recording_timing_quality: "estimated" },
    { kind: "seen_inside", occurred_at: at + 300 },
  ]);
  expect(host.querySelector(".sighting")?.textContent).toContain("08:48");
  expect(host.querySelector(".movement-counts")?.textContent).toBe("No crossings yet");
  await click(".sighting");
  expect(vi.mocked(recordingFramePair).mock.calls[0].slice(0, 2)).toEqual(["indoor", 0]);
  expect(get.mock.calls.some(([path]) => path.includes("/recordings/locate"))).toBe(false);
  expect(currentPage()).toBe("Home");
});

it("keeps the shared count independent of daily zeros and unverified detector times", async () => {
  vi.setSystemTime(new Date("2026-12-12T09:15:00+07:00"));
  const presence = {
    available: true, total: 0, stale: false,
    last_detected_at: Date.parse("2026-12-12T08:40:00+07:00") / 1000,
  };
  let snapshot: Record<string, unknown> = { ...sharedStatus, presence };
  await renderDashboard("shared", false, true, async () => snapshot);
  expect(headline()).toBe("0 inside");
  expect(host.querySelector(".room-detail")).toBeNull();
  expect(host.querySelector(".roll")?.textContent).toContain("0 / 5");
  snapshot = { ...sharedStatus, presence: { ...presence, total: 3, named: ["Private name"] } };
  await nextPoll();
  expect(headline()).toBe("3 inside");
  expect(host.textContent).not.toContain("Private name");
  expect(host.querySelector(".sighting")).toBeNull();
  snapshot = { ...sharedStatus, presence: { ...presence, last_detected_at: presence.last_detected_at - 86400 } };
  await nextPoll();
  expect(host.querySelector(".room-detail")).toBeNull();
  snapshot = { ...sharedStatus, presence: { ...presence, stale: true } };
  await nextPoll();
  expect(headline()).toBe("Count delayed");
  snapshot = { ...sharedStatus, presence, streams: {
    A: { processed: { current_2s: 30 }, detector_signal: { enabled: true, usable: false } },
  } };
  await nextPoll();
  expect(headline()).toBe("Low light");
  snapshot = { ...sharedStatus, presence, streams: {} };
  await nextPoll();
  expect(headline()).toBe("No signal");
  for (const value of [undefined, { available: false, total: 0 }, { available: true }, { available: true, total: -1 }]) {
    snapshot = { ...sharedStatus, presence: value };
    await nextPoll();
    expect(headline()).toBe("Count unavailable");
    expect(host.querySelector(".room-detail")).toBeNull();
  }
});

it("drops a frozen count, distinguishes a missing roster from zero and recovers automatically", async () => {
  const healthy = { ...sharedStatus, presence: { available: true, total: 2 } };
  let finish!: (value: typeof healthy) => void;
  const stalled = new Promise<typeof healthy>((resolve) => { finish = resolve; });
  const read = vi.fn().mockResolvedValueOnce(healthy).mockReturnValueOnce(stalled)
    .mockRejectedValueOnce(new Error("Network offline")).mockResolvedValue(healthy);
  await renderDashboard("shared", true, true, read);
  expect(headline()).toBe("2 inside");
  await act(async () => vi.advanceTimersByTimeAsync(4500));
  expect(headline()).toBe("Status delayed");
  await act(async () => finish(healthy));
  expect(headline()).toBe("Status delayed");
  await nextPoll();
  expect(headline()).toBe("Offline");
  await click("nav button:nth-child(3)");
  expect(host.textContent).toContain("Live readings are unavailable");
  await click("nav button:nth-child(2)");
  expect(host.textContent).toContain("Student list unavailable");
  expect(host.textContent).not.toContain("No matching students");
  expect(host.textContent).not.toContain("/ 0");
  await nextPoll();
  expect(host.textContent).toContain("0 / 5");
  await click("nav button:first-child");
  expect(headline()).toBe("2 inside");
});

it("unmounts the dashboard and stops polling when the shared session expires", async () => {
  await renderDashboard("shared");
  expect(currentPage()).toBe("Home");
  get.mockRejectedValue({ status: 401 });
  await act(async () => vi.advanceTimersByTimeAsync(1000));
  expect(host.querySelector("#viewer-access-code")).toBeTruthy();
  expect(host.querySelector(".workspace, .monitor, .desk")).toBeNull();
  const calls = get.mock.calls.length;
  await act(async () => vi.advanceTimersByTimeAsync(30000));
  expect(get).toHaveBeenCalledTimes(calls);
});

it("does not label failed shared recording or crossing queries as empty history", async () => {
  await renderDashboard("shared");
  get.mockImplementation(async (path) => path === "/api/v1/status" ? sharedStatus : { available: false });
  await act(async () => vi.advanceTimersByTimeAsync(15000));
  await click('button[aria-label="Browse recordings"]');
  expect(host.textContent).toContain("Calendar unavailable");
  expect(host.querySelector(".cal-day")?.getAttribute("aria-label")).toContain("Coverage unknown");
  expect(host.querySelector(".hour-scale button")?.getAttribute("aria-label")).toContain("crossings unavailable");
  expect(host.querySelector(".recordings-review-grid")?.textContent).toContain("Recordings unavailable");
});

it("keeps the approved operator pages and navigates from Home without sending device commands", async () => {
  await renderDashboard("operator");
  expect(tabNames()).toEqual(operatorPages);
  expect(host.querySelector(".engine-state")).toBeTruthy();
  expect(host.querySelector(".layers")).toBeTruthy();
  await click(".roll");
  expect(currentPage()).toBe("Attendance");
  await click('button[aria-label="Browse recordings"]');
  expect(currentPage()).toBe("Recordings");
  expect(host.querySelector('[aria-label="Recording calendar"]')).toBeTruthy();
});

it("warms driver limits once and keeps adaptive readings ready across camera visits", async () => {
  const channel = { processed: { current_2s: 30 }, exposure: { adaptive_exposure_enabled: true, adaptive_exposure_exposure: 18 } };
  vi.mocked(sendControl).mockResolvedValue({ controls: [{ name: "gain", minimum: 0, maximum: 60, value: 12 }] });
  await renderDashboard("operator", false, true, async () => ({ state: "running", streams: { A: channel, B: channel } }));
  expect(sendControl).toHaveBeenCalledTimes(2);
  expect(sendControl).toHaveBeenCalledWith("camera.controls.get", { slot_id: "A" });
  expect(sendControl).toHaveBeenCalledWith("camera.controls.get", { slot_id: "B" });
  for (let visit = 0; visit < 2; visit++) {
    await click("nav button:nth-child(4)");
    expect(host.querySelector<HTMLInputElement>('input[aria-label="Inside gain value"]')?.value).toBe("18");
    await click("nav button:first-child");
  }
  expect(sendControl).toHaveBeenCalledTimes(2);
});

it("resumes a phone attendance report from the tab and opens today from the Home shortcut", async () => {
  await renderDashboard("shared", true, true, async () => sharedStatus);
  const feed = host.querySelector(".monitor video");
  expect(feed).toBeTruthy();
  await click(".roll");
  await click(".period-tabs button:nth-child(2)");
  await click("nav button:first-child");
  await click("nav button:nth-child(2)");
  expect(host.querySelector(".period-tabs")?.getAttribute("data-period")).toBe("Month");
  expect(host.querySelector(".monitor video")).toBe(feed);
  await click("nav button:first-child");
  await click(".roll");
  expect(host.querySelector(".period-tabs")?.getAttribute("data-period")).toBe("Day");
  expect(host.querySelector(".monitor")).toBeTruthy();
});
