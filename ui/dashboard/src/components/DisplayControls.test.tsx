// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({ apiGet: vi.fn(), setDisplayPower: vi.fn() }));
import { apiGet, setDisplayPower } from "../api";
import { DisplayControls } from "./DisplayControls";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset().mockResolvedValue({ requested_on: false, on: false });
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
    finish = () => resolve({ requested_on: true, on: true });
  }));
  await act(async () => root.render(<DisplayControls active />));
  const buttons = host.querySelectorAll("button");
  await act(async () => buttons[0].click());
  expect(setDisplayPower).toHaveBeenCalledWith(true);
  expect(buttons[0].disabled).toBe(true);
  expect(buttons[1].disabled).toBe(true);
  expect(host.textContent).toContain("Changing");
  vi.mocked(apiGet).mockResolvedValue({ requested_on: true, on: true });
  await act(async () => finish());
  expect(host.textContent).toContain("Screen: On");
  expect(buttons[0].disabled).toBe(false);
});

it("shows a failed change without claiming that the screen changed", async () => {
  vi.mocked(setDisplayPower).mockRejectedValue(new Error("Display disconnected"));
  await act(async () => root.render(<DisplayControls active />));
  await act(async () => host.querySelectorAll("button")[0].click());
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Display disconnected");
  expect(host.textContent).toContain("Screen: Off");
});
