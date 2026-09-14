import { captureMetric, fmt, fmtMetric, metric, record, streamMetric } from "../lib/data";
import type { MetricWindow, SmartCampusStatus } from "../types";

type Source = "global" | "captureA" | "captureB" | "streamA" | "streamB";

interface Row {
  key: string;
  label: string;
  unit?: string;
  note: string;
  warn?: number;
  bad?: number;
}

interface Section {
  title: string;
  source: Source;
  rows: Row[];
}

const sections: Section[] = [
  {
    title: "Camera A / Inside",
    source: "captureA",
    rows: [
      { key: "read_ms", label: "Capture read / wait", note: "Mostly USB cadence wait; ~33 ms is normal at 30 FPS.", warn: 40, bad: 50 },
      { key: "normalize_ms", label: "Frame normalize", note: "Camera format normalization in the isolated capture process.", warn: 0.5, bad: 2 },
      { key: "shared_publish_ms", label: "Camera ring publish", note: "Publishes the full frame into the bounded shared camera ring.", warn: 2, bad: 5 },
      { key: "detector_prepare_ms", label: "Detector resize / letterbox", note: "CPU prep before the detector wakes; overlaps camera wait.", warn: 8, bad: 12 },
    ],
  },
  {
    title: "Camera B / Outside",
    source: "captureB",
    rows: [
      { key: "read_ms", label: "Capture read / wait", note: "Mostly USB cadence wait; ~33 ms is normal at 30 FPS.", warn: 40, bad: 50 },
      { key: "normalize_ms", label: "Frame normalize", note: "Camera format normalization in the isolated capture process.", warn: 0.5, bad: 2 },
      { key: "shared_publish_ms", label: "Camera ring publish", note: "Publishes the full frame into the bounded shared camera ring.", warn: 2, bad: 5 },
      { key: "detector_prepare_ms", label: "Detector resize / letterbox", note: "CPU prep before the detector wakes; overlaps camera wait.", warn: 8, bad: 12 },
    ],
  },
  {
    title: "Cycle accounting",
    source: "global",
    rows: [
      { key: "batch_cycle_ms", label: "Full A+B cycle", note: "Exact scheduler wait plus dispatched hot-path wall for the same batch.", warn: 34, bad: 40 },
      { key: "batch_wait_ms", label: "Fresh A+B pair / wait", note: "Scheduler sleeps until both cameras have a fresh prepared frame.", warn: 30, bad: 45 },
      { key: "batch_total_ms", label: "Dispatch to frame release", note: "Main hot-path wall after a fresh pair is dispatched.", warn: 25, bad: 33.3 },
      { key: "batch_model_ms", label: "Model pipeline wall", note: "Detector, pose, tracking, recognition prepare and resolve.", warn: 25, bad: 33.3 },
      { key: "batch_exposure_ms", label: "Exposure observe total", note: "Per-camera exposure observations within the dispatched batch." },
      { key: "batch_recording_hotpath_ms", label: "Recording handoff", note: "Queue/lease handoff only; recording resize and publish run off the hot path.", warn: 4, bad: 7 },
      { key: "passage_ms", label: "Passage total", note: "Current V32 passage wall including any synchronous body-ReID work. Successor budget: <=2 ms p95 for passage-owned work.", warn: 2, bad: 4 },
      { key: "batch_other_ms", label: "Other / residual", note: "Named hot-path remainder; growth catches otherwise invisible work.", warn: 2, bad: 5 },
    ],
  },
  {
    title: "Model substages",
    source: "global",
    rows: [
      { key: "yolo_ms", label: "YOLO total", note: "Prepared detector call: input prep, TensorRT inference, compact decode." },
      { key: "yolo_preprocess_ms", label: "YOLO input prep", note: "Upload, color/layout conversion and FP16 normalization.", warn: 3, bad: 5 },
      { key: "yolo_inference_ms", label: "YOLO TensorRT", note: "Detector inference for the B2 camera batch.", warn: 15, bad: 25 },
      { key: "yolo_postprocess_ms", label: "YOLO result decode", note: "Copy and filter compact end-to-end detections.", warn: 2, bad: 5 },
      { key: "pose_decode_ms", label: "Pose total", note: "Pose preprocess, accelerator inference and result decode." },
      { key: "pose_preprocess_ms", label: "Pose preprocess", note: "Known-box pose input preparation." },
      { key: "pose_inference_ms", label: "Pose TensorRT", note: "Top-down pose accelerator inference." },
      { key: "pose_postprocess_ms", label: "Pose result decode", note: "Pose output decode and keypoint projection." },
      { key: "tracking_ms", label: "Person tracking", note: "Per-stream tracker updates after detector output.", warn: 3, bad: 8 },
      { key: "recognition_prepare_ms", label: "Recognition prepare", note: "Face opportunity and crop preparation across both streams.", warn: 3, bad: 8 },
      { key: "inline_adaface_ms", label: "Inline AdaFace", note: "Synchronous embedding; production pose mode should usually be near zero." },
      { key: "recognition_resolve_ms", label: "Recognition resolve", note: "Resolves observations into per-track recognition state." },
      { key: "passage_personvit_ms", label: "V32 PersonViT", note: "Sparse body-ReID batch currently executed synchronously inside V32 passage. The successor must consume cached shared ReID instead of waiting here.", warn: 3, bad: 6 },
      { key: "passage_personvit_batch_size", label: "V32 ReID batch size", unit: "", note: "Number of person crops in the synchronous PersonViT call when one runs." },
      { key: "batch_model_residual_ms", label: "Model residual", note: "Model wall minus named substages; catches orchestration/copy regressions.", warn: 3, bad: 8 },
    ],
  },
  {
    title: "Recognition + access",
    source: "global",
    rows: [
      { key: "anti_spoof_ms", label: "PAD MiniFAS", note: "Anti-spoof batch running only in available camera slack." },
      { key: "anti_spoof_batch_size", label: "PAD batch size", unit: "", note: "Immediate batch; scheduler never waits to fill it." },
      { key: "deferred_adaface_ms", label: "Deferred AdaFace TRT", note: "Low-priority embedding serviced when no fresh detector batch is ready." },
      { key: "deferred_matching_ms", label: "Deferred identity match", note: "Identity update after a deferred embedding batch." },
      { key: "enrollment_ms", label: "Enrollment GPU work", note: "Runs in detector-idle GPU slots when enrollment work exists." },
    ],
  },
  {
    title: "Inside-camera recognition path",
    source: "streamA",
    rows: [
      { key: "exposure_ms", label: "Exposure observe", note: "Inside-camera exposure metering and control decision." },
      { key: "face_candidate_ms", label: "Face candidate prep", note: "Inside-camera face candidate path." },
      { key: "quality_ms", label: "Quality gate", note: "Inside-camera recognition quality scoring." },
      { key: "matching_ms", label: "Live match", note: "Inside-camera identity matching." },
      { key: "anti_spoof_live_score", label: "Bona-fide score", unit: "", note: "Latest MiniFAS live probability for the inside camera." },
      { key: "anti_spoof_spoof_score", label: "Spoof score", unit: "", note: "Latest attack probability for the inside camera." },
    ],
  },
  {
    title: "Background",
    source: "global",
    rows: [
      { key: "preview_ms", label: "Preview render + IPC", note: "Background preview worker; not on the detector hot path.", warn: 5, bad: 10 },
      { key: "recording_prepare_ms", label: "Recording resize / camera", note: "Per-camera recording resize on a latest-only worker." },
      { key: "recording_publish_ms", label: "Recording worker batch", note: "Resize and shared-memory publication off the engine hot path." },
      { key: "status_ms", label: "Status snapshot publish", note: "Background JSON/status publisher.", warn: 100, bad: 250 },
    ],
  },
];

function getMetric(status: SmartCampusStatus | null, source: Source, key: string): MetricWindow {
  if (source === "global") return metric(status, key);
  if (source === "captureA") return captureMetric(status, "A", key);
  if (source === "captureB") return captureMetric(status, "B", key);
  if (source === "streamA") return streamMetric(status, "A", key);
  return streamMetric(status, "B", key);
}

function tone(value: unknown, row: Row) {
  if (typeof value !== "number") return "";
  if (row.bad != null && value >= row.bad) return "trace-bad";
  if (row.warn != null && value >= row.warn) return "trace-warn";
  return "";
}

export function TracePage({ status }: { status: SmartCampusStatus | null }) {
  const resources = record(status?.host_resources);
  const cpu = record(resources.cpu);
  const gpu = record(resources.gpu);
  const services = record(resources.services);
  const summary = [
    ["Cycle", metric(status, "batch_cycle_ms")],
    ["Wait", metric(status, "batch_wait_ms")],
    ["Hot path", metric(status, "batch_total_ms")],
    ["YOLO", metric(status, "yolo_ms")],
    ["Pose", metric(status, "pose_decode_ms")],
    ["Tracking", metric(status, "tracking_ms")],
  ] as const;

  return (
    <div className="page trace-page compact-page">
      <div className="trace-summary-strip">
        {summary.map(([label, value]) => (
          <div key={label}><span>{label}</span><strong>{fmtMetric(value)}</strong><small>p95 {fmtMetric(value, "p95_30s")}</small></div>
        ))}
      </div>
      <div className="trace-column-labels" aria-hidden="true">
        <span>Stage</span><span>Current</span><span>p50</span><span>p95</span>
      </div>
      <div className="trace-sections">
        {sections.map((section, index) => (
          <details className="trace-section" key={section.title} open={index < 4}>
            <summary>{section.title}<span>{section.rows.length}</span></summary>
            <div className="trace-table">
              {section.rows.map((row) => {
                const value = getMetric(status, section.source, row.key);
                const unit = row.unit ?? " ms";
                return (
                  <div className="trace-row" key={`${section.source}-${row.key}`} title={row.note}>
                    <div className="trace-name">{row.label}</div>
                    <div className={`trace-number ${tone(value.current_2s, row)}`}>{fmtMetric(value, "current_2s", unit)}</div>
                    <div className="trace-number">{fmtMetric(value, "p50_30s", unit)}</div>
                    <div className="trace-number">{fmtMetric(value, "p95_30s", unit)}</div>
                  </div>
                );
              })}
            </div>
          </details>
        ))}
        <details className="trace-section resource-trace">
          <summary>Host resources<span>CPU / GPU / services</span></summary>
          <div className="resource-trace-grid">
            <div className="resource-block">
              <div className="resource-block-title">CPU</div>
              <div className="resource-row"><span>Overall</span><strong>{fmt(cpu.overall_percent, 1, "%")}</strong></div>
              {(Array.isArray(cpu.cores) ? cpu.cores : []).map((item) => {
                const core = record(item);
                return <div className="resource-row" key={String(core.id)}><span>Core {String(core.id ?? "--")}</span><strong>{fmt(core.util_percent, 0, "%")} / {fmt(core.frequency_mhz, 0, " MHz")}</strong></div>;
              })}
              <div className="resource-foot">load {fmt(cpu.load1, 2)} / {fmt(cpu.load5, 2)} / {fmt(cpu.load15, 2)}</div>
            </div>
            <div className="resource-block">
              <div className="resource-block-title">GPU</div>
              <div className="resource-row"><span>Utilization</span><strong>{fmt(gpu.util_percent, 1, "%")}</strong></div>
              <div className="resource-row"><span>Clock</span><strong>{fmt(gpu.clock_mhz, 0, " MHz")}</strong></div>
            </div>
            <div className="resource-block services-block">
              <div className="resource-block-title">Services / 100% = one CPU core</div>
              {Object.entries(services).map(([name, raw]) => {
                const service = record(raw);
                return <div className="resource-row" key={name}><span>{name}</span><strong>{service.active === false ? "off" : `${fmt(service.cpu_percent, 1, "% CPU")} / ${fmt(service.memory_mib, 0, " MiB")}`}</strong></div>;
              })}
            </div>
          </div>
        </details>
        <RemoteTransportTrace status={status} />
      </div>
    </div>
  );
}

function RemoteTransportTrace({ status }: { status: SmartCampusStatus | null }) {
  const remote = record(status?.remote_transport);
  const metrics = record(remote.metrics);
  const outputFps = record(remote.output_fps);
  const rows = [
    ["JPEG encode A", record(metrics.encode_A_ms), "ms", "Jetson bridge CPU cost for Camera A."],
    ["JPEG encode B", record(metrics.encode_B_ms), "ms", "Jetson bridge CPU cost for Camera B."],
    ["JPEG payload A", record(metrics.jpeg_A_kib), "KiB", "Compressed bytes per Camera A frame."],
    ["JPEG payload B", record(metrics.jpeg_B_kib), "KiB", "Compressed bytes per Camera B frame."],
    ["Remote output A", record(outputFps.A), "FPS", "Actual remote Camera A output cadence."],
    ["Remote output B", record(outputFps.B), "FPS", "Actual remote Camera B output cadence."],
  ] as const;
  return (
    <details className="trace-section">
      <summary>Remote viewer<span>live camera rail</span></summary>
      <div className="trace-table">
        {rows.map(([label, value, unit, note]) => (
          <div className="trace-row" key={label} title={note}>
            <div className="trace-name">{label}</div>
            <div className="trace-number">{fmtMetric(value, "current_2s", ` ${unit}`)}</div>
            <div className="trace-number">{fmtMetric(value, "p50_30s", ` ${unit}`)}</div>
            <div className="trace-number">{fmtMetric(value, "p95_30s", ` ${unit}`)}</div>
          </div>
        ))}
      </div>
    </details>
  );
}
