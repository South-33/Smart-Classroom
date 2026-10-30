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

function status(): SmartCampusStatus {
  return {
    state: "running",
    pid: 42,
    streams: {
      A: { processed: { current_2s: 30 }, detector_signal: { enabled: true, usable: true } },
      B: { processed: { current_2s: 30 } },
    },
    health: {
      target_pair_fps: 30,
      uptime_seconds: 3600,
      cpu_temp_c: 55,
      gpu_temp_c: 54,
      board_power_w: 9.4,
      memory_used_bytes: 4 * 1024 ** 3,
      memory_total_bytes: 8 * 1024 ** 3,
      memory_available_bytes: 3.5 * 1024 ** 3,
      global_stages: {
        batch_cycle_ms: { current_2s: 32, p95_30s: 34 },
        batch_total_ms: { current_2s: 8 },
        yolo_ms: { current_2s: 5.1, p95_30s: 6 },
        yolo_preprocess_ms: { current_2s: .8 },
        tracking_ms: { current_2s: .4 },
        recognition_ms: { current_2s: .1 },
        deferred_adaface_ms: { current_2s: null, count_2s: 0 },
        pose_decode_ms: { current_2s: null, count_2s: 0 },
        anti_spoof_ms: { current_2s: null, count_2s: 0 },
        enrollment_ms: { current_2s: null, count_2s: 0 },
      },
    },
    host_resources: {
      cpu: { overall_percent: 28, cores: [{}, {}, {}, {}] },
      gpu: { util_percent: 11, clock_mhz: 816 },
      services: {
        engine: { active: true },
        terminal: { active: true },
        recorder: { active: true },
        media: { active: true, cpu_percent: 14.6, memory_mib: 50.2 },
        remote: { active: true },
        shared: { active: true },
        telemetry: { active: true },
      },
    },
    passage: {
      enabled: true,
      worker: { state: "running", dropped_batches: 0, compute_ms: { current_2s: 2.7, p95_30s: 3.1 } },
    },
    recorder: {
      mode: "background",
      effective_fps: 2,
      writer_drops: 0,
      health_allowed: true,
      retention: {
        disk_free_bytes: 70 * 1024 ** 3,
        reserve_bytes: 64 * 1024 ** 3,
        storage_pressure: false,
      },
    },
    remote_transport: {
      active: true,
      codec: "h264",
      video_bitrate_kbps: 900,
      output_fps: { A: { current_2s: 30 }, B: { current_2s: 30 } },
    },
  };
}

function model(label: string): HTMLElement {
  const row = [...host.querySelectorAll<HTMLElement>(".pipeline-metric")]
    .find((candidate) => candidate.querySelector(":scope > span")?.textContent === label);
  if (!row) throw new Error(`missing model row: ${label}`);
  return row;
}

function system(label: string): HTMLElement {
  const row = [...host.querySelectorAll<HTMLElement>(".resource-stat")]
    .find((candidate) => candidate.querySelector(":scope > span")?.textContent?.includes(label));
  if (!row) throw new Error(`missing system row: ${label}`);
  return row;
}

it("uses the approved health hierarchy with real throughput and frame budget", async () => {
  await act(async () => root.render(<HealthPage status={status()} />));
  expect(host.querySelector(".hl-hero")).not.toBeNull();
  expect(host.querySelector(".hl-fps")?.textContent).toContain("30");
  expect(host.querySelectorAll(".hl-level")).toHaveLength(4);
  expect(host.textContent).toContain("Each processed frame has 33 ms at 30 FPS");
  expect(host.querySelectorAll(".grid-2 > .card")).toHaveLength(2);
});

it("shows the same useful health cards from a restricted shared-view status", async () => {
  const projected: SmartCampusStatus = {
    state: "running",
    streams: {
      A: { processed: { current_2s: 29.5 }, detector_signal: { enabled: true, usable: false } },
      B: { processed: { current_2s: 29.9 } },
    },
    health: {
      target_pair_fps: 30, uptime_seconds: 60, board_power_w: 9.3,
      cpu_temp_c: 55, gpu_temp_c: 54, memory_used_bytes: 4 * 1024 ** 3,
      memory_total_bytes: 8 * 1024 ** 3,
      global_stages: { yolo_ms: { current_2s: 5.9 }, batch_cycle_ms: { current_2s: 32 } },
    },
    host_resources: {
      cpu: { overall_percent: 45, cores: [{}, {}, {}, {}] },
      gpu: { util_percent: 32 },
      services: Object.fromEntries(["engine", "terminal", "recorder", "media", "remote", "shared", "telemetry"]
        .map((name) => [name, { active: true }])),
    },
    recorder: { mode: "background", effective_fps: 2, writer_drops: 0 },
    remote_transport: { active: true, output_fps: { A: { current_2s: 29.5 }, B: { current_2s: 29.9 } } },
  };
  await act(async () => root.render(<HealthPage status={projected} />));
  expect(host.querySelector(".hl-fps")?.textContent).toContain("30");
  expect(model("YOLO").textContent).toContain("5.9");
  expect(system("Services").textContent).toContain("7/7 active");
  expect(system("Recorder").textContent).toContain("2 FPS");
  expect(system("Inside vision").textContent).toContain("Unavailable");
});

it("uses actual Passage worker compute and keeps internal model identifiers out", async () => {
  const value = status();
  value.passage = {
    enabled: true,
    mode: "scene_crossing",
    candidate_id: "secret-candidate",
    worker: { state: "running", dropped_batches: 2, compute_ms: { current_2s: 4.08, p95_30s: 10.58 } },
  };
  await act(async () => root.render(<HealthPage status={value} />));
  expect(model("Passage").textContent).toContain("4.1");
  expect(model("Passage").title).toContain("Dropped batches: 2");
  expect(host.textContent).not.toContain("scene_crossing");
  expect(host.textContent).not.toContain("secret-candidate");
});

it("shows idle face/pose work without turning missing samples into zero-duration calls", async () => {
  await act(async () => root.render(<HealthPage status={status()} />));
  const idle = host.querySelector(".hl-idle")?.textContent ?? "";
  expect(idle).toContain("Pose");
  expect(idle).toContain("Face ID");
  expect(idle).toContain("Anti-spoof");
  expect(idle).toContain("Enrollment");
});

it("keeps detailed YOLO timing available without cluttering the primary card", async () => {
  await act(async () => root.render(<HealthPage status={status()} />));
  const yolo = model("YOLO");
  expect(yolo.textContent).toContain("5.1");
  expect(yolo.title).toContain("Tensor setup / upload: 0.80 ms");
});

it("shows recorder headroom above the protected reserve", async () => {
  await act(async () => root.render(<HealthPage status={status()} />));
  const storage = system("Storage");
  expect(storage.textContent).toContain("6.0 GiB headroom");
  expect(storage.title).toContain("Protected reserve: 64.0 GiB");
});

it("shows low light as unavailable evidence, not an empty room", async () => {
  const value = status();
  value.streams = { ...value.streams, A: { ...value.streams?.A, detector_signal: { enabled: true, usable: false } } };
  await act(async () => root.render(<HealthPage status={value} />));
  expect(system("Inside vision").textContent).toContain("Unavailable");
  expect(system("Inside vision").className).toContain("is-warn");
});

it("does not call inactive services healthy", async () => {
  const value = status();
  value.host_resources = {
    ...value.host_resources,
    services: {
      engine: { active: true },
      terminal: { active: false },
      recorder: { active: true },
      media: { active: true, cpu_percent: 14.6, memory_mib: 50.2 },
      remote: { active: true },
      shared: { active: true },
      telemetry: { active: true },
    },
  };
  await act(async () => root.render(<HealthPage status={value} />));
  const services = system("Services");
  expect(services.textContent).toContain("6/7 active");
  expect(services.title).toContain("Media: active · CPU 14.6% of one core · Memory 50.2 MiB");
  expect(services.title).toContain("Shared dashboard: active");
  expect(services.className).toContain("is-warn");
});

it("reports an unreadable service as unknown rather than hiding it from the total", async () => {
  const value = status();
  const host = value.host_resources as Record<string, unknown>;
  const services = host.services as Record<string, unknown>;
  services.shared = {};
  await act(async () => root.render(<HealthPage status={value} />));
  expect(system("Services").textContent).toContain("6/7 active · 1 unknown");
  expect(system("Services").className).toContain("is-warn");
});

it("smooths the headline GPU gauge while retaining the raw sample in details", async () => {
  const value = status();
  value.host_resources = {
    ...value.host_resources,
    gpu: { util_percent: 50, clock_mhz: 816 },
  };
  await act(async () => root.render(<HealthPage status={value} />));

  value.host_resources = {
    ...value.host_resources,
    gpu: { util_percent: 0, clock_mhz: 816 },
  };
  await act(async () => root.render(<HealthPage status={{ ...value }} />));

  const gpu = [...host.querySelectorAll<HTMLElement>(".hl-level")]
    .find((candidate) => candidate.querySelector(".legend")?.textContent === "GPU")!;
  expect(gpu.querySelector(".value b")?.textContent).toBe("25");
  expect(gpu.querySelector(".sub .b")?.textContent).toContain("raw 0%");
});
