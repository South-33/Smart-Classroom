// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("../api", () => ({ apiGet: vi.fn(), setDisplayPower: vi.fn() }));

import { apiGet, setDisplayPower } from "../api";
import { DisplayControls } from "./DisplayControls";

let host: HTMLDivElement;
let root: Root;
const close = vi.fn<() => void>();

const button = (name: string) =>
  [...host.querySelectorAll("button")].find((item) => item.textContent === name)!;
const powerSwitch = () => host.querySelector<HTMLInputElement>('input[role="switch"]')!;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset().mockResolvedValue({
    mode: "off",
    requested_on: false,
    on: false,
    idle_seconds: 5,
  });
  vi.mocked(setDisplayPower).mockReset();
  close.mockClear();
  host = document.createElement("div");
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
});

it("renders only the four LCD controls", async () => {
  await act(async () => root.render(<DisplayControls active onClose={close} />));
  expect(powerSwitch().checked).toBe(false);
  expect(powerSwitch().getAttribute("aria-label")).toBe("On/Off");
  expect([...host.querySelectorAll("button")].map((item) => item.textContent)).toEqual(["Auto", "Daytime", "×"]);
  expect(host.textContent).not.toContain("Mode:");
  expect(host.querySelectorAll("p")).toHaveLength(0);
});

it("does not report unknown screen state as off", async () => {
  vi.mocked(apiGet).mockRejectedValue(new Error("Display unavailable"));
  await act(async () => root.render(<DisplayControls active onClose={close} />));
  expect(host.querySelector(".lcd-power-switch span")?.textContent).toBe("Unknown");
  expect(powerSwitch().disabled).toBe(true);
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Display unavailable");
});

it("manual switch sets the requested physical state", async () => {
  await act(async () => root.render(<DisplayControls active onClose={close} />));
  await act(async () => powerSwitch().click());
  expect(setDisplayPower).toHaveBeenCalledWith("on");
});

it("marks Auto and Daytime as mutually exclusive modes", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    mode: "auto",
    requested_on: null,
    on: false,
    idle_seconds: 5,
  });
  await act(async () => root.render(<DisplayControls active onClose={close} />));
  expect(button("Auto").getAttribute("aria-pressed")).toBe("true");
  expect(button("Daytime").getAttribute("aria-pressed")).toBe("false");
  await act(async () => button("Auto").click());
  expect(setDisplayPower).not.toHaveBeenCalled();
});

it("reflects physical on state while Daytime remains selected", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    mode: "daytime",
    requested_on: null,
    on: true,
    idle_seconds: 5,
    schedule: { start: "07:00", end: "19:00", timezone: "Asia/Phnom_Penh" },
  });
  await act(async () => root.render(<DisplayControls active onClose={close} />));
  expect(button("Daytime").getAttribute("aria-pressed")).toBe("true");
  expect(powerSwitch().checked).toBe(true);
  expect(host.textContent).toContain("On");
});

it("closes from the X button and keeps errors compact", async () => {
  vi.mocked(setDisplayPower).mockRejectedValue(new Error("Display disconnected"));
  await act(async () => root.render(<DisplayControls active onClose={close} />));
  await act(async () => button("Auto").click());
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Display disconnected");
  await act(async () => button("×").click());
  expect(close).toHaveBeenCalledTimes(1);
});
