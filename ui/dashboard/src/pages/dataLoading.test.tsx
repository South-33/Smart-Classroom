// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
vi.mock("../api", () => ({
  apiGet: vi.fn(),
  getFaceGalleryCaptureImage: vi.fn(),
  recordingFramePair: vi.fn(),
  sendControl: vi.fn(),
  setFaceGalleryReviewAction: vi.fn(),
  setRecordingPassageIdentity: vi.fn(),
}));
vi.mock("../components/CameraPreview", () => ({ CameraPreview: () => null }));
import {
  apiGet,
  getFaceGalleryCaptureImage,
  recordingFramePair,
  setFaceGalleryReviewAction,
} from "../api";
import { AttendancePage } from "./Attendance";
import { EnrollmentPage } from "./Enrollment";
import { RecordingsPage } from "./Recordings";
import { RoomPage } from "./Room";

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  vi.useFakeTimers();
  vi.mocked(apiGet).mockReset();
  vi.mocked(getFaceGalleryCaptureImage).mockReset();
  vi.mocked(getFaceGalleryCaptureImage).mockResolvedValue("data:image/png;base64,AA==");
  vi.mocked(recordingFramePair).mockReset();
  vi.mocked(setFaceGalleryReviewAction).mockReset();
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
  expect(host.textContent).not.toContain("Retry now");
  expect(host.querySelector(".attendance-banner")).toBeNull();
  expect(host.querySelector(".attendance-calendar-loading")).toBeNull();
  expect(host.querySelector(".attendance-roster-loading")).toBeNull();
});

it("loads one catalog on opening and retries failures without a manual retry banner", async () => {
  vi.mocked(apiGet).mockRejectedValueOnce(new Error("Connection timed out"));
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes showLabels showPose={false} />));
  expect(apiGet).toHaveBeenCalledTimes(1);
  expect(vi.mocked(apiGet).mock.calls[0][0]).toContain("include_days=false");
  expect(host.textContent).toContain("Syncing recordings");
  expect(host.textContent).not.toContain("Retry now");
  vi.mocked(apiGet).mockReturnValue(new Promise(() => undefined));
  await act(async () => vi.advanceTimersByTimeAsync(5000));
  expect(apiGet).toHaveBeenCalledTimes(2);
  expect(host.querySelector(".recordings-loading")).toBeNull();
});

it("requests a compact calendar and only one day of detailed attendance", async () => {
  vi.mocked(apiGet).mockImplementation(async (path) => {
    if (path.includes("/calendar?")) return { available: true, days: [] };
    return {
      available: true,
      date: "2026-09-25",
      journal: { available: true, complete: true, events: [] },
      recording: { available: true, events: [], presence_events: [] },
    };
  });
  await act(async () => root.render(<AttendancePage status={null} active />));
  const paths = vi.mocked(apiGet).mock.calls.map(([path]) => path);
  expect(paths.some((path) => path.includes("/attendance/calendar?month="))).toBe(true);
  const dayRequests = paths.filter((path) => path.startsWith("/api/v1/attendance?"));
  expect(dayRequests).toHaveLength(1);
  expect(new URL(dayRequests[0], "http://test").searchParams.get("date")).toBeTruthy();
});

it("opens attendance evidence at its exact wall-clock time instead of a nearby recording marker", async () => {
  const recordingStart = new Date("2026-09-25T14:16:35.197+07:00").getTime();
  const evidenceTime = new Date("2026-09-25T14:17:49.352+07:00").getTime();
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    date: "2026-09-25",
    revision: "test",
    recordings: [{
      session_id: "20260925_141635_test",
      started_at: new Date(recordingStart).toISOString(),
      duration_seconds: 180,
      target_fps: 4,
      playable: true,
      videos: { A: true, B: true },
    }],
  });
  vi.mocked(recordingFramePair).mockImplementation(async (_session, atSeconds) => ({
    cameraA: null,
    cameraB: null,
    atSeconds,
    durationSeconds: 180,
    sampleIndex: null,
  }));

  await act(async () => root.render(
    <RecordingsPage
      active
      status={null}
      showBoxes={false}
      showLabels={false}
      showPose={false}
      openRequest={{
        id: 1,
        person: "Visal",
        atMs: evidenceTime,
        sessionId: "20260925_141635_test",
        atSeconds: (evidenceTime - recordingStart) / 1000,
      }}
    />,
  ));

  expect(recordingFramePair).toHaveBeenCalled();
  const [, atSeconds] = vi.mocked(recordingFramePair).mock.calls.at(-1)!;
  expect(atSeconds).toBeCloseTo((evidenceTime - recordingStart) / 1000, 3);
  expect(atSeconds).toBeCloseTo(74.155, 3);
});

it("does not snap an uncovered attendance timestamp to the nearest recording", async () => {
  const recordingStart = new Date("2026-09-25T14:21:57.697+07:00").getTime();
  const evidenceTime = new Date("2026-09-25T14:17:49.352+07:00").getTime();
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    date: "2026-09-25",
    revision: "test-gap",
    recordings: [{
      session_id: "20260925_142157_test",
      started_at: new Date(recordingStart).toISOString(),
      duration_seconds: 180,
      target_fps: 4,
      playable: true,
      videos: { A: true, B: true },
    }],
  });

  await act(async () => root.render(
    <RecordingsPage
      active
      status={null}
      showBoxes={false}
      showLabels={false}
      showPose={false}
      openRequest={{ id: 1, person: "Visal", atMs: evidenceTime }}
    />,
  ));

  expect(recordingFramePair).not.toHaveBeenCalled();
});

it("lists continuous coverage across hour boundaries and separates recording gaps", async () => {
  vi.mocked(apiGet).mockImplementation(async (path) => {
    const date = new URL(path, "http://test").searchParams.get("date");
    return {
      available: true, date, revision: "coverage",
      recordings: [
        { session_id: "a", started_at: `${date}T08:58:00+07:00`, duration_seconds: 300, playable: true },
        { session_id: "b", started_at: `${date}T09:03:00+07:00`, duration_seconds: 300, playable: true },
        { session_id: "c", started_at: `${date}T09:09:00+07:00`, duration_seconds: 60, playable: true },
      ],
    };
  });
  await act(async () => root.render(<RecordingsPage active status={null} showBoxes showLabels showPose={false} />));
  const footage = [...host.querySelectorAll<HTMLButtonElement>("button")].find((button) => button.textContent === "Footage");
  await act(async () => footage?.click());
  const rows = host.querySelectorAll(".recording-coverage-row");
  expect(rows).toHaveLength(2);
  expect(rows[0].textContent).toContain("10m continuous footage");
  expect(rows[1].textContent).toContain("1m continuous footage");
  expect(host.querySelector(".recording-coverage-gap")?.textContent).toBe("1m gap");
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

it("renders exact native candidate faces for review", async () => {
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    mode: "capture_review",
    automatic_linking: false,
    similarity_role: "retrieval_only",
    encounters: [{
      encounter_id: "abc123def4567890",
      capture_count: 1,
      profile_id: "profile-a",
      profile_size: 1,
      candidate_encounter_ids: [],
      captures: [{
        capture_id: "capture-a",
        face_width: 112,
        face_height: 112,
      }],
    }],
  });

  await act(async () => root.render(
    <EnrollmentPage
      status={null}
      pageActive
    />,
  ));

  expect(host.textContent).toContain("Candidate face review");
  expect(host.textContent).toContain("Encounter abc123def4567890");
  expect(host.textContent).toContain("exact face");
  expect(getFaceGalleryCaptureImage).toHaveBeenCalledWith("capture-a");
  await act(async () => Promise.resolve());
  expect(host.querySelector<HTMLImageElement>("img.candidate-face")?.src)
    .toContain("data:image/png");
});

it("links only the two explicitly selected provisional encounters", async () => {
  vi.mocked(setFaceGalleryReviewAction).mockResolvedValue({});
  vi.mocked(apiGet).mockResolvedValue({
    available: true,
    mode: "capture_review",
    automatic_linking: false,
    similarity_role: "retrieval_only",
    encounters: [
      {
        encounter_id: "encounter-a",
        capture_count: 1,
        profile_id: "profile-a",
        profile_size: 1,
        candidate_encounter_ids: ["encounter-b"],
        captures: [{ capture_id: "capture-a" }],
      },
      {
        encounter_id: "encounter-b",
        capture_count: 1,
        captures: [{ capture_id: "capture-b" }],
        profile_id: "profile123",
        profile_size: 2,
        cannot_link_count: 1,
      },
    ],
  });

  await act(async () => root.render(
    <EnrollmentPage
      status={null}
      pageActive
    />,
  ));

  const selectButtons = [...host.querySelectorAll<HTMLButtonElement>(".provisional-review-select")];
  expect(selectButtons).toHaveLength(2);
  await act(async () => selectButtons[0].click());
  await act(async () => selectButtons[1].click());
  const link = [...host.querySelectorAll<HTMLButtonElement>("button")]
    .find((button) => button.textContent?.trim() === "Same person");
  expect(link?.disabled).toBe(false);
  await act(async () => link?.click());
  expect(setFaceGalleryReviewAction).toHaveBeenCalledWith(
    "link",
    "encounter-a",
    "encounter-b",
  );
  expect(host.textContent).toContain("Marked same person");
  expect(host.textContent).toContain("2 linked encounters");
  expect(host.textContent).toContain("1 known-different");
});
