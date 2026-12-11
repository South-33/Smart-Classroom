// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { expect, it, vi } from "vitest";
import { markers, timeWindow } from "./Timeline";
import { cameraRate, storage } from "./Health";
import { useDay } from "./Attendance";
import { apiGet } from "../src/api";

vi.mock("../src/api", () => ({ apiGet: vi.fn() }));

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
