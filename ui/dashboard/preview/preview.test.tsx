// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { markers, timeWindow } from "./Timeline";
import { footageTime } from "./FindFootage";
import { bounds as cameraBounds } from "./Cameras";
import { cameraRate, storage, loadWindow } from "./Health";
import { useDay } from "./Attendance";
import { Enrollment } from "./Enrollment";
import { apiGet, sendControl } from "../src/api";

vi.mock("../src/api", () => ({ apiGet: vi.fn(), sendControl: vi.fn() }));

const hour = 3600000;
const bounds = { start: 9 * hour, end: 17 * hour, position: 11 * hour };

it("follows live, anchors near a reviewed frame and stays still during playback", () => {
  expect(timeWindow(bounds, 60, true)).toEqual({ left: 16 * hour, width: hour });
  const review = timeWindow(bounds, 60, false);
  expect(review.left).toBe(10.5 * hour);
  expect(timeWindow({ ...bounds, position: bounds.position + 12000 }, 60, false, review.left)).toEqual(review);
  expect(timeWindow(bounds, 0, false)).toEqual({ left: 9 * hour, width: 8 * hour });
});

it("keeps all zoom levels on the selected campus day just after midnight", () => {
  const nearMidnight = { ...bounds, end: bounds.start + 30000, position: bounds.start };
  for (const scale of [0, 10, 60])
    expect(timeWindow(nearMidnight, scale, true)).toEqual({ left: bounds.start, width: 30000 });
});

it("keeps crowded crossings together until zoom gives each a separate target", () => {
  const first = { at: 1 },
    second = { at: 2 },
    third = { at: 56 };
  const events = [{ at: -1 }, first, second, third, { at: 80 }];
  const day = markers(events, 0, 60000, 600);
  expect(day.map((m) => [m.first, m.count])).toEqual([
    [first, 2],
    [third, 1],
  ]);
  const close = markers(events, 0, 6000, 600);
  expect(close.map((m) => m.first)).toEqual([first, second]);
});

it("combines matching camera rates and identifies the affected stream when one stalls", () => {
  const channel = (current_2s: number) => ({ processed: { current_2s } });
  const status = { state: "running", streams: { A: channel(30), B: channel(30) } };
  expect(cameraRate(status)).toBe("30 FPS");
  status.streams.B = channel(0);
  expect(cameraRate(status)).toBe("Inside 30 FPS · Outside Offline");
  expect(cameraRate(null)).toBe("Offline");
});

it("distinguishes missing disk data from exhausted recording space", () => {
  expect(storage(null).available).toBeUndefined();
  const disk = (free: number) =>
    storage({ recorder: { retention: { disk_free_bytes: free, reserve_bytes: 200 } } });
  expect(disk(150).available).toBe(0);
  expect(disk(300).available).toBe(100);
});

it("counts unique named students separately from sightings, staff and unnamed crossings", async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const date = "2026-12-11";
  const occurred_at = Date.parse(date + "T09:00:00+07:00") / 1000;
  const events = [
    ["A", "entered"],
    ["A", "exited"],
    ["B", "seen_inside"],
    ["C", "entered"],
  ].map(([label, kind]) => ({ kind, occurred_at, subject_id: "known:" + label, identity_label: label }));
  vi.mocked(apiGet).mockImplementation(async (path) => ({
    available: true,
    date,
    journal_available: true,
    recording_available: true,
    events: path.includes("/unnamed") ? [{ event_id: "1" }, { event_id: "2" }] : events,
  }));
  const status = {
    enrollment: {
      identity_states: [
        { label: "A", roles: ["admin", "student"] },
        { label: "B", roles: ["student"] },
        { label: "C", roles: ["teacher"] },
      ],
    },
  };
  function Counter() {
    const day = useDay(date, true, status);
    return (
      <output>
        {day.count}/{day.students.size} students, {day.crossings?.length} unnamed crossings
      </output>
    );
  }
  const host = document.createElement("div");
  const root = createRoot(host);
  try {
    await act(async () => root.render(<Counter />));
    expect(host.textContent).toBe("1/2 students, 2 unnamed crossings");
  } finally {
    await act(async () => root.unmount());
  }
});

it("seeks to a local clock time without offsetting for the viewer's time zone", () => {
  expect(footageTime("2026-12-11", "09:29:03")).toBe(Date.parse("2026-12-11T09:29:03+07:00") / 1000);
  expect(footageTime("2026-12-11", "24:01:11")).toBeUndefined();
  expect(footageTime("2026-12-11", "09:29")).toBeUndefined();
});

it("keeps manual values reachable above the adaptive cap and below the device maximum", () => {
  const gain = { name: "gain", minimum: 100, maximum: 20000, step: 1 };
  expect(cameraBounds(gain, 16000, 14100)?.max).toBe(16000);
  expect(cameraBounds(gain, 16000, 18000)?.max).toBe(18000);
  expect(cameraBounds(gain, 22000, 18000)?.max).toBe(20000);
  expect(cameraBounds({ name: "gain" }, 16000, 100)).toBeUndefined();
});

it("weights each Jetson sample once, including true zeroes, and forgets stale readings", () => {
  const sample = (seconds: number, util_percent: number) => ({
    host_resources: { sampled_at_monotonic_ns: seconds * 1e9, gpu: { util_percent } },
  });
  const first = loadWindow([], sample(1, 20));
  expect(loadWindow(first, sample(1, 20))).toBe(first);
  const next = loadWindow(first, sample(4, 0));
  expect(next.map((p) => p.gpu)).toEqual([20, 0]);
  expect(loadWindow(next, sample(13, 25)).map((p) => p.gpu)).toEqual([0, 25]);
  expect(loadWindow(next, sample(0, 18)).map((p) => p.gpu)).toEqual([18]);
  expect(loadWindow(next, null)).toEqual([]);
});

it("cancels inline rename on blur and rolls back a rejected role edit", async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  const host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  const notify = vi.fn();
  const status = { enrollment: { identity_states: [{ label: "Example", roles: ["student"], enabled: true }] } };
  const control = vi.mocked(sendControl);
  control.mockReset();
  try {
    await act(async () => root.render(<Enrollment status={status} notify={notify} />));
    await act(async () => host.querySelector<HTMLButtonElement>(".person-name")!.click());
    expect(host.querySelector(".rename")).toBeTruthy();
    await act(async () => host.querySelector<HTMLInputElement>(".rename")!.blur());
    expect(host.querySelector(".rename")).toBeNull();
    expect(control).not.toHaveBeenCalled();
    control.mockRejectedValueOnce(new Error("Role change failed"));
    const teacher = Array.from(host.querySelectorAll<HTMLButtonElement>(".role-menu button")).find(
      (b) => b.textContent === "Teacher",
    )!;
    await act(async () => teacher.click());
    expect(control).toHaveBeenCalledWith("identity.set_roles", {
      label: "Example",
      roles: ["student", "teacher"],
    });
    expect(teacher.getAttribute("aria-pressed")).toBe("false");
    expect(notify).toHaveBeenCalledWith("Role change failed");
  } finally {
    await act(async () => root.unmount());
    host.remove();
  }
});
