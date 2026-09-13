// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({ apiGet: vi.fn(), recordingFramePair: vi.fn(), setRecordingPassageIdentity: vi.fn() }));
vi.mock("../components/CameraPreview", () => ({ CameraPreview: () => null }));
import { apiGet } from "../api";
import { AttendancePage } from "./Attendance";
import { RecordingsPage } from "./Recordings";
import { RoomPage } from "./Room";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  host = document.createElement("div");
  root = createRoot(host);
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.useRealTimers();
});

it("settles unavailable attendance without infinite spinners or absent-student claims", async () => {
  vi.mocked(apiGet).mockRejectedValue(new Error("Connection timed out"));
  await act(async () => root.render(<AttendancePage status={null} active />));
  expect(host.textContent).toContain("Retry now");
  expect(host.textContent).toContain("Evidence unavailable for this day");
  expect(host.querySelector(".attendance-calendar-loading")).toBeNull();
  expect(host.querySelector(".attendance-roster-loading")).toBeNull();
});

it("loads one catalog on opening, settles failures, and retries without blanking the error state", async () => {
  vi.mocked(apiGet).mockRejectedValueOnce(new Error("Connection timed out"));
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes showLabels showPose={false} />));
  expect(apiGet).toHaveBeenCalledTimes(1);
  expect(vi.mocked(apiGet).mock.calls[0][0]).toContain("include_days=false");
  expect(host.textContent).toContain("Recordings could not be loaded");
  vi.mocked(apiGet).mockReturnValue(new Promise(() => undefined));
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(apiGet).toHaveBeenCalledTimes(2);
  expect(host.querySelector(".recordings-loading")).toBeNull();
  expect(host.textContent).toContain("Retry now");
});

it("requests a compact calendar and only one day of detailed attendance", async () => {
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar?")) return { available: true, days: [] };
    return { available: true, complete: true, events: [], presence_events: [] };
  });
  await act(async () => root.render(<AttendancePage status={null} active />));
  const paths = vi.mocked(apiGet).mock.calls.map(([path]) => path);
  expect(paths.some((path) => path.includes("/attendance/calendar?month="))).toBe(true);
  expect(paths.some((path) => path.includes("/recordings/overview"))).toBe(false);
  const journal = new URL(paths.find((path) => path.startsWith("/api/v1/attendance?"))!, "http://test");
  expect(Number(journal.searchParams.get("end")) - Number(journal.searchParams.get("start"))).toBe(86400);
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
