// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({ apiGet: vi.fn(), setDisplayPower: vi.fn() }));
import { apiGet, setDisplayPower } from "../api";
import { DisplayControls } from "./DisplayControls";

let host: HTMLDivElement;
let root: Root;
const button = (name: string) => [...host.querySelectorAll("button")].find((item) => item.textContent === name)!;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset().mockResolvedValue({ mode: "off", requested_on: false, on: false, idle_seconds: 5 });
  vi.mocked(setDisplayPower).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
});

it("reads power without waking the screen and stops reading when hidden", async () => {
  await act(async () => root.render(<DisplayControls active />));
  expect(host.textContent).toContain("Screen: Off");
  expect(setDisplayPower).not.toHaveBeenCalled();
  await act(async () => root.render(<DisplayControls active={false} />));
  const count = vi.mocked(apiGet).mock.calls.length;
  await act(async () => vi.advanceTimersByTimeAsync(6000));
  expect(apiGet).toHaveBeenCalledTimes(count);
});

it("waits for a power change, then reads the reported state", async () => {
  let finish!: () => void;
  vi.mocked(setDisplayPower).mockImplementation(() => new Promise((resolve) => {
    finish = () => resolve({ mode: "on", requested_on: true, on: true, idle_seconds: 5 });
  }));
  await act(async () => root.render(<DisplayControls active />));
  const buttons = host.querySelectorAll("button");
  await act(async () => button("Screen on").click());
  expect(setDisplayPower).toHaveBeenCalledWith("on");
  expect(buttons[0].disabled).toBe(true);
  expect(buttons[1].disabled).toBe(true);
  expect(host.textContent).toContain("Changing");
  vi.mocked(apiGet).mockResolvedValue({ mode: "on", requested_on: true, on: true, idle_seconds: 5 });
  await act(async () => finish());
  expect(host.textContent).toContain("Screen: On");
  expect(buttons[0].disabled).toBe(false);
});

it("keeps Auto selected while the physical screen sleeps", async () => {
  vi.mocked(apiGet).mockResolvedValue({ mode: "auto", requested_on: null, on: false, idle_seconds: 5 });
  await act(async () => root.render(<DisplayControls active />));
  expect(button("Auto").getAttribute("aria-pressed")).toBe("true");
  expect(button("Screen off").getAttribute("aria-pressed")).toBe("false");
  expect(host.textContent).toContain("5 seconds");
  await act(async () => button("Auto").click());
  expect(setDisplayPower).toHaveBeenCalledWith("auto");
});

it("shows a failed change without claiming that the screen changed", async () => {
  vi.mocked(setDisplayPower).mockRejectedValue(new Error("Display disconnected"));
  await act(async () => root.render(<DisplayControls active />));
  await act(async () => button("Auto").click());
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Display disconnected");
  expect(host.textContent).toContain("Screen: Off");
});

it("shows the device's daytime schedule and lets the operator select it", async () => {
  vi.mocked(apiGet).mockResolvedValue({ mode: "daytime", requested_on: null, on: true, idle_seconds: 5,
    schedule: { start: "07:00", end: "19:00", timezone: "Asia/Phnom_Penh" } });
  await act(async () => root.render(<DisplayControls active />));
  expect(button("Daytime").getAttribute("aria-pressed")).toBe("true");
  expect(button("Auto").getAttribute("aria-pressed")).toBe("false");
  expect(host.textContent).toContain("07:00–19:00 campus time, then uses Auto");
  await act(async () => button("Daytime").click());
  expect(setDisplayPower).toHaveBeenCalledWith("daytime");
});
