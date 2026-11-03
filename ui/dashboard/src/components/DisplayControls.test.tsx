// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("../api", () => ({ apiGet: vi.fn(), setDisplayPower: vi.fn() }));

import { apiGet, setDisplayPower } from "../api";
import { DisplayControls } from "./DisplayControls";

let host: HTMLDivElement;
let root: Root;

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
  host = document.createElement("div");
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
});

it("shows one manual power switch plus Auto and Daytime", async () => {
  await act(async () => root.render(<DisplayControls active />));
  expect(host.textContent).toContain("Mode: Manual Off");
  expect(powerSwitch().checked).toBe(false);
  expect([...host.querySelectorAll("button")].map((item) => item.textContent)).toEqual(["Auto", "Daytime"]);
  expect(setDisplayPower).not.toHaveBeenCalled();
});

it("manual switch exits automation and sets the requested physical state", async () => {
  await act(async () => root.render(<DisplayControls active />));
  await act(async () => powerSwitch().click());
  expect(setDisplayPower).toHaveBeenCalledWith("on");
});

it("Auto remains selected while the physical screen follows outside activity", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    mode: "auto",
    requested_on: null,
    on: false,
    idle_seconds: 5,
  });
  await act(async () => root.render(<DisplayControls active />));
  expect(button("Auto").getAttribute("aria-pressed")).toBe("true");
  expect(button("Daytime").getAttribute("aria-pressed")).toBe("false");
  expect(powerSwitch().checked).toBe(false);
  expect(host.textContent).toContain("Auto wakes for outside-person activity");
  await act(async () => button("Auto").click());
  expect(setDisplayPower).not.toHaveBeenCalled();
});

it("Daytime explains the hard-on window and Auto fallback", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    mode: "daytime",
    requested_on: null,
    on: true,
    idle_seconds: 5,
    schedule: { start: "07:00", end: "19:00", timezone: "Asia/Phnom_Penh" },
  });
  await act(async () => root.render(<DisplayControls active />));
  expect(button("Daytime").getAttribute("aria-pressed")).toBe("true");
  expect(powerSwitch().checked).toBe(true);
  expect(host.textContent).toContain("Daytime stays on from 07:00 to 19:00 campus time, then uses Auto.");
});

it("does not claim a mode change when the request fails", async () => {
  vi.mocked(setDisplayPower).mockRejectedValue(new Error("Display disconnected"));
  await act(async () => root.render(<DisplayControls active />));
  await act(async () => button("Auto").click());
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Display disconnected");
  expect(host.textContent).toContain("Mode: Manual Off");
});
