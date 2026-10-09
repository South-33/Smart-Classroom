// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";
import type { SmartCampusStatus } from "../types";
import { HealthPage } from "./Health";

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
});

function statusWithTracks(trackCount: number): SmartCampusStatus {
  const hasWork = trackCount > 0;
  return {
    health: {
      global_stages: {
        recognition_ms: {
          current_2s: hasWork ? 0.105 : 0,
          p50_30s: hasWork ? 0.098 : 0,
          p95_30s: hasWork ? 0.134 : 0,
        },
        recognition_prepare_ms: {
          current_2s: hasWork ? 0.094 : 0,
          p50_30s: hasWork ? 0.087 : 0,
          p95_30s: hasWork ? 0.122 : 0,
        },
        recognition_resolve_ms: {
          current_2s: hasWork ? 0.011 : 0,
          p50_30s: hasWork ? 0.011 : 0,
          p95_30s: hasWork ? 0.012 : 0,
        },
        inline_adaface_ms: { current_2s: 0, p50_30s: 0, p95_30s: 0 },
        deferred_adaface_ms: { current_2s: hasWork ? 9.8 : 0, p50_30s: hasWork ? 9.5 : 0, p95_30s: hasWork ? 12 : 0 },
        passage_ms: { current_2s: 0.143, p50_30s: 0.131, p95_30s: 0.171 },
      },
    },
    streams: {
      A: { tracks: Array.from({ length: trackCount }, () => ({})), processed: { current_2s: 30 } },
      B: { tracks: [], processed: { current_2s: 30 } },
    },
    passage: {
      enabled: true,
      mode: "scene_crossing",
      candidate_id: "scene-crossing",
      active_track_buffers: 0,
      pending_boundary_evidence: 0,
      worker: { compute_ms: { current_2s: .143, p50_30s: .131, p95_30s: .171 } },
    },
  };
}

function pipelineCard(label: string): HTMLElement {
  const card = [...host.querySelectorAll<HTMLElement>(".pipeline-metric")]
    .find((candidate) => candidate.querySelector(":scope > span")?.textContent === label);
  if (!card) throw new Error(`missing ${label} pipeline card`);
  return card;
}

it("shows actual pose calls separately from idle camera updates", async () => {
  const status = statusWithTracks(0);
  status.health = { ...status.health, global_stages: {
    pose_decode_ms: { current_2s: 6, p50_30s: 6, p95_30s: 7, count_2s: 1 },
    pose_batch_size: { current_2s: 1 },
  } };
  await act(async () => root.render(<HealthPage status={status} />));
  const pose = pipelineCard("Pose");
  expect(pose.querySelector(":scope > strong")?.textContent).toBe("6.00 ms");
  expect(pose.querySelector(":scope > small")?.textContent).toBe("1 call in last 2 s");
  expect(pose.textContent).toContain("Images per call1.0");

  status.health.global_stages!.pose_decode_ms = {
    current_2s: null, p50_30s: 6, p95_30s: 7, count_2s: 0,
  };
  await act(async () => root.render(<HealthPage status={status} />));
  expect(pose.querySelector(":scope > strong")?.textContent).toBe("Idle");
  expect(pose.querySelector(":scope > small")?.textContent).toBe("No model calls in last 2 s");
  expect(pose.textContent).toContain("p95 / 30s7.00 ms");
});

it("shows zero recognition work when there are no person tracks or face candidates", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(0)} />));

  const recognition = pipelineCard("Face ID batch");
  expect(recognition.querySelector(":scope > strong")?.textContent).toBe("0.00 ms");
  expect(recognition.textContent).toContain("Prepare");
  expect(recognition.textContent).toContain("0.00 ms");
});

it("shows Passage work without internal model identifiers", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(0)} />));

  const passage = pipelineCard("Passage");
  expect(passage.querySelector(":scope > strong")?.textContent).toBe("0.14 ms");
  expect(passage.textContent).not.toContain("scene_crossing");
  expect(passage.textContent).not.toContain("scene-crossing");
  expect(passage.textContent).toContain("Pending evidence");
});

it("shows actual Passage worker compute from the worker", async () => {
  const status = statusWithTracks(0);
  status.passage = {
    ...status.passage,
    worker: {
      state: "running",
      queue_depth: 0,
      queue_capacity: 8,
      dropped_batches: 0,
      compute_ms: { current_2s: 4.08, p50_30s: 1.21, p95_30s: 10.58 },
      lag_ms: { current_2s: 4.75, p50_30s: 3.89, p95_30s: 10.88 },
    },
  };
  await act(async () => root.render(<HealthPage status={status} />));

  const passage = pipelineCard("Passage");
  expect(passage.querySelector(":scope > strong")?.textContent).toBe("4.08 ms");
  expect(passage.querySelector(":scope > small")?.textContent).toBe("Separate worker");
  expect(passage.textContent).toContain("10.6 ms");
  expect(passage.textContent).toContain("Worker");
  expect(passage.textContent).toContain("Dropped batches");
  expect(passage.textContent).toContain("Lag p95 / 30s");
});

it("separates face batches, camera resize and model tensor setup", async () => {
  const status = statusWithTracks(1);
  status.health = { ...status.health, global_stages: {
    ...status.health?.global_stages,
    yolo_ms: { current_2s: 8 },
    yolo_preprocess_ms: { current_2s: .8 },
  } };
  status.streams = { ...status.streams, A: { ...status.streams?.A,
    capture_health: { capture_stages: { detector_prepare_ms: { current_2s: 4 } } },
  } };
  await act(async () => root.render(<HealthPage status={status} />));

  const recognition = pipelineCard("Face ID batch");
  expect(recognition.querySelector(":scope > strong")?.textContent).toBe("9.80 ms");
  expect(recognition.textContent).toContain("Between camera batches");
  expect(recognition.textContent).toContain("Whole model call; CPU and GPU");
  expect(recognition.textContent).toContain("Prepare");
  expect(pipelineCard("YOLO").textContent).toContain("Tensor setup / upload0.80 ms");
  expect(host.textContent).toContain("Resize / pad 4.00 ms");
});

it("shows recorder headroom above the protected storage reserve", async () => {
  const status = statusWithTracks(0);
  status.recorder = {
    retention: {
      disk_free_bytes: 70 * 1024 ** 3,
      disk_total_bytes: 256 * 1024 ** 3,
      reserve_bytes: 64 * 1024 ** 3,
      storage_pressure: false,
      bytes: {
        background: 32 * 1024 ** 3,
        context: 2 * 1024 ** 3,
        event: 80 * 1024 ** 3,
      },
      background_bytes: 24 * 1024 ** 2,
      background_count: 3,
      pre_roll_fps: 2,
      pre_roll_chunk_seconds: 30,
      pre_roll_chunks: 2,
      validation_audit_bytes: 7 * 1024 ** 3,
      validation_audit_count: 148,
    },
  };
  await act(async () => root.render(<HealthPage status={status} />));

  const storage = [...host.querySelectorAll<HTMLElement>(".resource-stat")]
    .find((candidate) => candidate.querySelector(":scope > span")?.textContent === "Storage");
  expect(storage).toBeTruthy();
  expect(storage?.querySelector(":scope > strong")?.textContent).toContain("6.0");
  expect(storage?.textContent).toContain("headroom");
  expect(storage?.textContent).toContain("Protected reserve");
  expect(storage?.textContent).toContain("Background footage");
  expect(storage?.textContent).toContain("3 sessions");
  expect(storage?.textContent).toContain("Validation audits");
  expect(storage?.textContent).toContain("148 sessions");
});

it("shows when low light skips inside footage and clears the notice on recovery", async () => {
  const status = statusWithTracks(0);
  status.state = "running";
  status.recorder = { mode: "background", effective_fps: 2, health_allowed: true };
  status.streams = { A: { detector_signal: { enabled: true, usable: false } } };
  await act(async () => root.render(<HealthPage status={status} />));
  const recorder = [...host.querySelectorAll<HTMLElement>(".resource-stat")]
    .find((candidate) => candidate.querySelector(":scope > span")?.textContent === "Recording target");
  expect(recorder?.querySelector(":scope > strong")?.textContent).toBe("2.0 FPS");
  expect(recorder?.querySelector(":scope > small")?.textContent).toContain("Inside skipped: low light");

  status.streams = { A: { detector_signal: { enabled: true, usable: true } } };
  await act(async () => root.render(<HealthPage status={status} />));
  expect(recorder?.querySelector(":scope > small")?.textContent).toBe("background");
});
