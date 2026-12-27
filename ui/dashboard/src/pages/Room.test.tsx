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
import { apiGet, roomControl, setDoorAccess } from "../api";
import { Room, useRoom } from "./Room";
import {Home} from "./Home";
const notify=vi.fn();
function RoomPage({active}:{active:boolean}){
  const room=useRoom(active, notify);
  return <>
    <Room room={room} notify={notify}/>
    <Home room={room} status={null} admin notify={notify} go={vi.fn()} attendance={vi.fn()}
    day={{students:new Set(),count:undefined,movement:undefined}}/>
  </>;
}

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  vi.mocked(roomControl).mockReset();
  vi.mocked(setDoorAccess).mockReset();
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
  const acPower = host.querySelector<HTMLInputElement>('input[aria-label="AC power"]')!;
  const warmer = host.querySelector<HTMLButtonElement>('button[aria-label="Warmer"]')!;
  expect(acPower.checked).toBe(false);
  expect(host.querySelector(".room-settings fieldset:nth-child(2) footer .btn:not(.btn--ghost)")).toBeNull();
  await act(async () => acPower.click());
  await act(async () => warmer.click());
  expect(acPower.checked).toBe(true);
  expect(roomControl).not.toHaveBeenCalled();
  expect(host.textContent).toContain("Pending command");

  const save = host.querySelector<HTMLButtonElement>(".room-settings fieldset:nth-child(2) footer .btn:not(.btn--ghost)")!;
  await act(async () => save.click());
  expect(roomControl).toHaveBeenCalledWith({
    target: "ac", power: true, temperature: 25, mode: "cool", fan: "low",
  });
  expect(host.querySelector(".room-settings fieldset:nth-child(2) footer .btn:not(.btn--ghost)")).toBeNull();

  const front = [...host.querySelectorAll<HTMLButtonElement>(".device")]
    .find((button) => button.textContent?.includes("Front"))!;
  await act(async () => front.click());
  expect(host.querySelectorAll('button[data-zone="front"][aria-pressed=true]:disabled')).toHaveLength(2);
  await act(async () => vi.advanceTimersByTimeAsync(6000));
  expect(front.getAttribute("aria-pressed")).toBe("true");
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
  expect(host.querySelector('input[aria-label="AC power"]')).toBeNull();
  expect(host.querySelector('.room-settings fieldset:nth-child(2) footer .btn:not(.btn--ghost)')).toBeNull();

  const front = [...host.querySelectorAll<HTMLButtonElement>(".device")]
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

  expect(host.querySelector('[data-zone="front"].device')?.getAttribute("aria-label")).toContain("Unavailable");
  expect(host.textContent).not.toContain("Control unavailable");
  expect(host.querySelector<HTMLInputElement>('input[aria-label="AC power"]')!.disabled).toBe(false);
  const front = [...host.querySelectorAll<HTMLButtonElement>(".device")]
    .find((button) => button.textContent?.includes("Front"))!;
  expect(front.disabled).toBe(true);
});
