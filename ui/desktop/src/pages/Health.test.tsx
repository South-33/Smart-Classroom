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
  return {
    health: {
      global_stages: {
        recognition_prepare_ms: { current_2s: 0.094, p50_30s: 0.087, p95_30s: 0.122 },
        recognition_resolve_ms: { current_2s: 0.011, p50_30s: 0.011, p95_30s: 0.012 },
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

it("shows recognition as idle when there are no active person tracks or face work", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(0)} />));

  const recognition = pipelineCard("Recognition");
  expect(recognition.querySelector(":scope > strong")?.textContent).toBe("Idle");
  expect(recognition.querySelector(":scope > small")?.textContent).toBe("no active person tracks");
  expect(recognition.textContent).toContain("Prepare loop");
  expect(recognition.textContent).toContain("0.09 ms");
});

it("restores Passage beside Recognition and shows its live timing", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(0)} />));

  const cards = [...host.querySelectorAll<HTMLElement>(".pipeline-metric")];
  const recognitionIndex = cards.findIndex((card) => card.querySelector(":scope > span")?.textContent === "Recognition");
  const passageIndex = cards.findIndex((card) => card.querySelector(":scope > span")?.textContent === "Passage");
  expect(passageIndex).toBe(recognitionIndex + 1);

  const passage = pipelineCard("Passage");
  expect(passage.querySelector(":scope > strong")?.textContent).toBe("0.14 ms");
  expect(passage.textContent).toContain("active_residual");
  expect(passage.textContent).toContain("active-residual-h025-s421");
});

it("shows recognition timing once an active person track exists", async () => {
  await act(async () => root.render(<HealthPage status={statusWithTracks(1)} />));

  const recognition = pipelineCard("Recognition");
  expect(recognition.querySelector(":scope > strong")?.textContent).toBe("0.09 ms");
});
