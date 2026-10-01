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
        passage_ms: { current_2s: 0.143, p50_30s: 0.131, p95_30s: 0.171 },
      },
    },
    streams: {
      A: { tracks: Array.from({ length: trackCount }, () => ({})), processed: { current_2s: 30 } },
      B: { tracks: [], processed: { current_2s: 30 } },
    },
    passage: {
      enabled: true,
      mode: "active_residual",
      candidate_id: "active-residual-h025-s421",
      active_track_buffers: 0,
      pending_residual_states: 0,
    },
  };
}

function pipelineCard(label: string): HTMLElement {
  const card = [...host.querySelectorAll<HTMLElement>(".pipeline-metric")]
    .find((candidate) => candidate.querySelector(":scope > span")?.textContent === label);
  if (!card) throw new Error(`missing ${label} pipeline card`);
  return card;
}

it("shows zero recognition work when there are no person tracks or face candidates", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(0)} />));

  const recognition = pipelineCard("Recognition");
  expect(recognition.querySelector(":scope > strong")?.textContent).toBe("0.00 ms");
  expect(recognition.textContent).toContain("Prepare");
  expect(recognition.textContent).toContain("0.00 ms");
});

it("keeps Passage beside Recognition without leaking internal implementation IDs", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(0)} />));

  const cards = [...host.querySelectorAll<HTMLElement>(".pipeline-metric")];
  const recognitionIndex = cards.findIndex((card) => card.querySelector(":scope > span")?.textContent === "Recognition");
  const passageIndex = cards.findIndex((card) => card.querySelector(":scope > span")?.textContent === "Passage");
  expect(passageIndex).toBe(recognitionIndex + 1);

  const passage = pipelineCard("Passage");
  expect(passage.querySelector(":scope > strong")?.textContent).toBe("0.14 ms");
  expect(passage.textContent).not.toContain("active_residual");
  expect(passage.textContent).not.toContain("active-residual-h025-s421");
  expect(passage.textContent).toContain("Pending evidence");
});

it("shows actual Passage worker compute when the runtime is shadowed", async () => {
  const status = statusWithTracks(0);
  status.passage = {
    ...status.passage,
    shadow: true,
    shadow_worker: {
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
  expect(passage.querySelector(":scope > small")?.textContent).toBe("p95 10.6 ms");
  expect(passage.textContent).toContain("Execution");
  expect(passage.textContent).toContain("shadow worker");
  expect(passage.textContent).toContain("Dropped batches");
  expect(passage.textContent).toContain("Lag p95 / 30s");
});

it("shows recognition timing once an active person track exists", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(1)} />));

  const recognition = pipelineCard("Recognition");
  expect(recognition.querySelector(":scope > strong")?.textContent).toBe("0.10 ms");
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
      pre_roll_bytes: 24 * 1024 ** 2,
      pre_roll_count: 3,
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
  expect(storage?.textContent).toContain("Pre-roll buffer");
  expect(storage?.textContent).toContain("3 sessions");
  expect(storage?.textContent).toContain("Validation audits");
  expect(storage?.textContent).toContain("148 sessions");
});
