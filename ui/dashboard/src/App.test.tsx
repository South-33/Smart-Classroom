// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { apiGet } from "./api";

vi.mock("./api", () => ({ apiGet: vi.fn() }));
vi.mock("./components/CameraPreview", () => ({ CameraPreview: () => null }));

const sharedPages = ["Home", "Health", "Attendance", "Recordings"];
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
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function renderDashboard(profile: "shared" | "operator", mobile = false, authenticated = true) {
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
    if (path === "/api/v1/status") return { state: "running", recorder: { effective_fps: 2 } };
    const date = new URL(path, location.origin).searchParams.get("date");
    return { available: true, date, days: [], events: [], recordings: [], recording_available: true, journal_available: true };
  });
  await act(async () => root.render(<App />));
}

const click = async (selector: string) =>
  act(async () => host.querySelector<HTMLButtonElement>(selector)!.click());
const tabNames = () => [...host.querySelectorAll("nav button")].map((b) => b.textContent);
const currentPage = () => host.querySelector("main")?.getAttribute("aria-label");
const privateControl = () => host.querySelector(".engine-state, .door-link, .layers, button.device, .more");

it.each([false, true])("keeps the shared dashboard read-only with four direct pages (mobile=%s)", async (mobile) => {
  await renderDashboard("shared", mobile);
  expect(tabNames()).toEqual(sharedPages);
  expect(privateControl()).toBeNull();
  expect(currentPage()).toBe("Home");
  await click('button[aria-label="Browse recordings"]');
  expect(currentPage()).toBe("Recordings");
  expect(host.querySelector('[aria-label="Recording calendar"]')).toBeTruthy();
  for (const [index, page] of sharedPages.entries()) {
    if (mobile) await click(".mobile-nav");
    await click("nav button:nth-child(" + (index + 1) + ")");
    expect(currentPage()).toBe(page);
    expect(host.querySelector("nav [aria-current=page]")?.textContent).toBe(page);
    if (page === "Health") expect(host.textContent).toContain("2 FPS");
    expect(privateControl()).toBeNull();
  }
  expect(get.mock.calls.every(([path]) => /^\/api\/v1\/(bootstrap|status|attendance|recordings)\b/.test(path))).toBe(true);
});

it("keeps unauthenticated viewers at the PIN screen without starting data polls", async () => {
  await renderDashboard("shared", false, false);
  await act(async () => vi.advanceTimersByTimeAsync(20000));
  expect(host.querySelector("#viewer-access-code")).toBeTruthy();
  expect(host.querySelector("nav, .workspace")).toBeNull();
  expect(get.mock.calls.map(([path]) => path)).toEqual(["/api/v1/bootstrap"]);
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
