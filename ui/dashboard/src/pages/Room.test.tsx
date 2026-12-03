// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
  roomControl: vi.fn(),
  setDoorAccess: vi.fn(),
  setRoomAutomation: vi.fn(),
}));
import { apiGet, roomControl } from "../api";
import { RoomPage } from "./Room";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  vi.mocked(roomControl).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
  vi.unstubAllEnvs();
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
