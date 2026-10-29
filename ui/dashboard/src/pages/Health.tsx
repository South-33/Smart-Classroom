import { duration, fmt, fmtMetric, metric, record, text } from "../lib/data";
import { useEffect, useRef, useState } from "react";
import type { MetricWindow, SmartCampusStatus } from "../types";

type Detail = { label: string; value: string };

function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function streamFps(status: SmartCampusStatus | null, slot: "A" | "B"): number | null {
  return finite(record(record(record(status?.streams)[slot]).processed).current_2s);
}

function bytes(value: unknown, digits = 1): string {
  const amount = finite(value);
  if (amount == null || amount < 0) return "--";
  if (amount >= 1024 ** 3) return `${(amount / 1024 ** 3).toFixed(digits)} GiB`;
  return `${(amount / 1024 ** 2).toFixed(digits)} MiB`;
}

function detailTitle(details: Detail[]): string | undefined {
  const useful = details.filter((item) => item.value && item.value !== "--");
  return useful.length ? useful.map((item) => `${item.label}: ${item.value}`).join("\n") : undefined;
}

function useRollingMean(value: number | null, sampleCount: number) {
  const samples = useRef<number[]>([]);
  const [mean, setMean] = useState<number | null>(value);
  useEffect(() => {
    if (value == null) {
      samples.current = [];
      setMean(null);
      return;
    }
    const next = [...samples.current.slice(-(sampleCount - 1)), value];
    samples.current = next;
    setMean(next.reduce((sum, sample) => sum + sample, 0) / next.length);
  }, [sampleCount, value]);
  return mean;
}

function HealthLevel({
  label,
  value,
  unit,
  percent,
  primaryDetail,
  secondaryDetail,
}: {
  label: string;
  value: string;
  unit?: string;
  percent: number | null;
  primaryDetail: string;
  secondaryDetail: string;
}) {
  const circumference = 188.5;
  const amount = Math.max(0, Math.min(100, percent ?? 0));
  return (
    <div className="hl-level" tabIndex={0}>
      <svg className="ring" viewBox="0 0 72 72" aria-hidden="true">
        <circle r="30" cx="36" cy="36" />
        <circle
          className="arc"
          r="30"
          cx="36"
          cy="36"
          style={{ strokeDasharray: `${(amount / 100 * circumference).toFixed(1)} ${circumference}` }}
          transform="rotate(-90 36 36)"
        />
      </svg>
      <div style={{ minWidth: 0 }}>
        <div className="legend">{label}</div>
        <div className="value"><b>{value}</b>{unit ? <small>{unit}</small> : null}</div>
        <div className="sub"><i className="a">{primaryDetail}</i><i className="b">{secondaryDetail}</i></div>
      </div>
    </div>
  );
}

function ModelRow({
  label,
  value,
  maxMs = 10,
  details = [],
}: {
  label: string;
  value: MetricWindow;
  maxMs?: number;
  details?: Detail[];
}) {
  const current = finite(value.current_2s);
  const width = current == null ? 0 : Math.max(0, Math.min(100, current / maxMs * 100));
  return (
    <div className="bar-row pipeline-metric" title={detailTitle([
      { label: "Current", value: fmtMetric(value) },
      { label: "p50 / 30s", value: fmtMetric(value, "p50_30s") },
      { label: "p95 / 30s", value: fmtMetric(value, "p95_30s") },
      ...details,
    ])}>
      <span>{label}</span>
      <div className="bar"><i className="bar-fill" style={{ width: `${width}%` }} /></div>
      <b className="mono">{current == null ? "--" : current < 10 ? current.toFixed(1) : current.toFixed(0)}</b>
    </div>
  );
}

function SystemLine({
  label,
  value,
  state = "ok",
  details = [],
  className = "",
}: {
  label: string;
  value: string;
  state?: "ok" | "warn" | "bad" | "muted";
  details?: Detail[];
  className?: string;
}) {
  const dotClass = state === "warn" || state === "bad"
    ? "dot dot--warn"
    : state === "muted" ? "dot dot--muted" : "dot";
  return (
    <div
      className={`hl-line resource-stat ${state === "warn" || state === "bad" ? "is-warn" : ""} ${className}`.trim()}
      title={detailTitle(details)}
    >
      <span><i className={dotClass} />{label}</span>
      <b className="mono">{value}</b>
    </div>
  );
}

export function HealthPage({ status, loading = false }: { status: SmartCampusStatus | null; loading?: boolean }) {
  const health = record(status?.health);
  const resources = record(status?.host_resources);
  const cpu = record(resources.cpu);
  const gpu = record(resources.gpu);
  const services = record(resources.services);
  const recorder = record(status?.recorder);
  const retention = record(recorder.retention);
  const remote = record(status?.remote_transport);

  const fpsA = streamFps(status, "A");
  const fpsB = streamFps(status, "B");
  const pairFps = fpsA != null && fpsB != null ? Math.min(fpsA, fpsB) : null;
  const targetFps = finite(health.target_pair_fps) ?? 30;
  const frameBudgetMs = 1000 / Math.max(1, targetFps);

  const cycle = metric(status, "batch_cycle_ms");
  const cameraWork = metric(status, "batch_total_ms");
  const yolo = metric(status, "yolo_ms");
  const tracking = metric(status, "tracking_ms");
  const recognition = metric(status, "recognition_ms");
  const deferredAda = metric(status, "deferred_adaface_ms");
  const pose = metric(status, "pose_decode_ms");
  const antiSpoof = metric(status, "anti_spoof_ms");
  const enrollmentWork = metric(status, "enrollment_ms");

  const passage = record(status?.passage);
  const passageWorker = record(passage.worker);
  const passageCompute = record(passageWorker.compute_ms) as MetricWindow;
  const passageMetric = finite(passageCompute.current_2s) != null ? passageCompute : metric(status, "passage_ms");

  const cpuPct = finite(cpu.overall_percent);
  const gpuRawPct = finite(gpu.util_percent);
  // Jetson GPU utilization is an instantaneous sample. At the dashboard's
  // one-second poll cadence it can legitimately jump from near-idle to ~50%
  // and back while the steady 30 FPS pipeline continues. Use a short recent
  // mean for the large gauge; keep the raw sample available in its details.
  const gpuPct = useRollingMean(gpuRawPct, 5);
  const cpuTemp = finite(health.cpu_temp_c);
  const gpuTemp = finite(health.gpu_temp_c);
  const memoryUsed = finite(health.memory_used_bytes);
  const memoryTotal = finite(health.memory_total_bytes);
  const memoryAvailable = finite(health.memory_available_bytes);
  const memoryPct = memoryUsed != null && memoryTotal != null && memoryTotal > 0
    ? memoryUsed / memoryTotal * 100
    : null;
  const boardPower = finite(health.board_power_w);

  const currentCycle = finite(cycle.current_2s);
  const currentWork = finite(cameraWork.current_2s);
  const [cycleHistory, setCycleHistory] = useState<number[]>([]);
  useEffect(() => {
    if (currentCycle == null) return;
    setCycleHistory((current) => [...current.slice(-59), currentCycle]);
  }, [currentCycle, status]);
  const budgetWork = currentWork ?? currentCycle;
  const workPct = budgetWork == null ? 0 : Math.max(0, Math.min(100, budgetWork / frameBudgetMs * 100));
  const spareMs = budgetWork == null ? null : Math.max(0, frameBudgetMs - budgetWork);
  const chartMaxMs = Math.max(frameBudgetMs * 1.35, frameBudgetMs + 5);
  const budgetY = Math.max(5, Math.min(95, 100 - (frameBudgetMs / chartMaxMs) * 100));
  const cyclePath = cycleHistory.length
    ? `M${cycleHistory.map((value, index) => {
      const x = cycleHistory.length === 1 ? 100 : index / (cycleHistory.length - 1) * 100;
      const y = Math.max(5, Math.min(95, 100 - value / chartMaxMs * 100));
      return `${x.toFixed(1)} ${y.toFixed(1)}`;
    }).join("L")}`
    : "";

  const serviceEntries = [
    ["Engine", record(services.engine)],
    ["Terminal", record(services.terminal)],
    ["Recorder", record(services.recorder)],
    ["Media", record(services.media)],
    ["Dashboard", record(services.remote)],
    ["Shared dashboard", record(services.shared)],
    ["Telemetry", record(services.telemetry)],
  ] as const;
  const knownServices = serviceEntries.filter(([, service]) => typeof service.active === "boolean");
  const activeServices = knownServices.filter(([, service]) => service.active === true).length;
  const unknownServices = serviceEntries.length - knownServices.length;
  const serviceDetails = serviceEntries.map(([label, service]) => {
    const state = service.active === true ? "active" : service.active === false ? "inactive" : "unknown";
    const cpu = finite(service.cpu_percent);
    const memory = finite(service.memory_mib);
    return {
      label,
      value: `${state} · CPU ${cpu == null ? "--" : `${cpu.toFixed(1)}% of one core`} · Memory ${memory == null ? "--" : `${memory.toFixed(1)} MiB`}`,
    };
  });

  const writerDrops = finite(recorder.writer_drops);
  const recorderFps = finite(recorder.effective_fps);
  const recorderHealthy = recorder.health_allowed !== false && !recorder.last_error;
  const recorderLabel = recorderFps == null ? text(recorder.mode, "--") : `${recorderFps.toFixed(0)} FPS · ${writerDrops ?? 0} dropped`;

  const insideSignal = record(record(record(status?.streams).A).detector_signal);
  const insideUnavailable = text(status?.state).toLowerCase() === "running"
    && insideSignal.enabled === true
    && insideSignal.usable === false;

  const diskFree = finite(retention.disk_free_bytes);
  const diskReserve = finite(retention.reserve_bytes);
  const headroom = diskFree != null && diskReserve != null ? Math.max(0, diskFree - diskReserve) : null;

  const inactiveModels = [
    [pose, "Pose"],
    [deferredAda, "Face ID"],
    [antiSpoof, "Anti-spoof"],
    [enrollmentWork, "Enrollment"],
  ].filter(([value]) => finite((value as MetricWindow).count_2s) === 0 || finite((value as MetricWindow).current_2s) == null)
    .map(([, label]) => label as string);

  const engineRunning = text(status?.state).toLowerCase() === "running";
  const previewOutput = record(remote.output_fps);
  const previewA = finite(record(previewOutput.A).current_2s);
  const previewB = finite(record(previewOutput.B).current_2s);

  if (loading) {
    return (
      <div className="health-view">
        <div className="hl-hero"><i className="skel skel--block" /></div>
        <div className="hl-levels"><i className="skel skel--block" /></div>
        <div className="grid-2">
          <section className="card"><header className="card-h"><b>Models</b></header><div className="hl-body"><i className="skel skel--block" /></div></section>
          <section className="card"><header className="card-h"><b>System</b></header><div className="hl-body"><i className="skel skel--block" /></div></section>
        </div>
      </div>
    );
  }

  return (
    <div className="health-view">
      <div className="hl-hero">
        <div className="hl-fps">
          <b>{pairFps == null ? "--" : pairFps.toFixed(0)}</b><small>FPS</small>
          <div className="hl-cams">
            <i className={`dot ${fpsA != null && fpsA >= targetFps * .9 ? "dot--live" : "dot--warn"}`} />
            <span>A {fpsA == null ? "--" : fpsA.toFixed(0)}</span>
            <i className={`dot ${fpsB != null && fpsB >= targetFps * .9 ? "dot--live" : "dot--warn"}`} />
            <span>B {fpsB == null ? "--" : fpsB.toFixed(0)}</span>
          </div>
        </div>
        <div className="hl-pulse" title={detailTitle([
          { label: "Current full cycle", value: fmtMetric(cycle) },
          { label: "p95 / 30s", value: fmtMetric(cycle, "p95_30s") },
          { label: "Frame budget", value: `${frameBudgetMs.toFixed(1)} ms` },
        ])}>
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <line className="limit" x1="0" x2="100" y1={budgetY} y2={budgetY} />
            <path d={cyclePath} />
          </svg>
          <div className="hl-note"><span>Cycle time · recent samples</span><span>dashed = {frameBudgetMs.toFixed(0)} ms budget</span></div>
        </div>
      </div>

      <div className="hl-budget">
        <div className="cap">Each processed frame has {frameBudgetMs.toFixed(0)} ms at {targetFps.toFixed(0)} FPS</div>
        <div className="hl-bar">
          <i className="hl-work" style={{ width: `${workPct}%` }}><em style={{ fontStyle: "normal" }}>{budgetWork == null ? "--" : budgetWork.toFixed(0)} ms work</em></i>
          <i className="hl-spare"><em style={{ fontStyle: "normal" }}>{spareMs == null ? "--" : spareMs.toFixed(0)} ms spare</em></i>
        </div>
      </div>

      <div className="hl-levels">
        <HealthLevel
          label="CPU"
          value={cpuPct == null ? "--" : cpuPct.toFixed(0)}
          unit="%"
          percent={cpuPct}
          primaryDetail={cpuTemp == null ? "temperature --" : `${cpuTemp.toFixed(0)} °C`}
          secondaryDetail={`${Array.isArray(cpu.cores) ? cpu.cores.length : "--"} cores`}
        />
        <HealthLevel
          label="GPU"
          value={gpuPct == null ? "--" : gpuPct.toFixed(0)}
          unit="%"
          percent={gpuPct}
          primaryDetail={gpuTemp == null ? "temperature --" : `${gpuTemp.toFixed(1)} °C`}
          secondaryDetail={[
            gpuRawPct == null ? "" : `raw ${gpuRawPct.toFixed(0)}%`,
            fmt(record(gpu).clock_mhz, 0, " MHz"),
          ].filter(Boolean).join(" · ")}
        />
        <HealthLevel
          label="Memory"
          value={memoryPct == null ? "--" : memoryPct.toFixed(0)}
          unit="%"
          percent={memoryPct}
          primaryDetail={memoryUsed != null && memoryTotal != null ? `${bytes(memoryUsed, 1)}/${bytes(memoryTotal, 1)}` : "--"}
          secondaryDetail={memoryAvailable == null ? "available --" : `avail ${bytes(memoryAvailable, 1)}`}
        />
        <HealthLevel
          label="Power"
          value={boardPower == null ? "--" : boardPower.toFixed(1)}
          unit="W"
          percent={boardPower == null ? null : boardPower / 25 * 100}
          primaryDetail="board draw"
          secondaryDetail={finite(health.oc3_count) == null ? "overcurrent --" : `${finite(health.oc3_count)} overcurrent`}
        />
      </div>

      <div className="grid-2">
        <section className="card">
          <header className="card-h"><b>Models</b><span className="card-m">ms per call</span></header>
          <div className="hl-body">
            <ModelRow
              label="YOLO"
              value={yolo}
              details={[
                { label: "Tensor setup / upload", value: fmtMetric(metric(status, "yolo_preprocess_ms")) },
                { label: "Inference", value: fmtMetric(metric(status, "yolo_inference_ms")) },
                { label: "Postprocess", value: fmtMetric(metric(status, "yolo_postprocess_ms")) },
              ]}
            />
            <ModelRow
              label="Passage"
              value={passageMetric}
              details={[
                { label: "Worker", value: text(passageWorker.state, passage.enabled === true ? "enabled" : "--") },
                { label: "Dropped batches", value: fmt(passageWorker.dropped_batches, 0) },
              ]}
            />
            <ModelRow label="Tracking" value={tracking} />
            <ModelRow
              label="Recognition"
              value={finite(deferredAda.current_2s) != null ? deferredAda : recognition}
              details={[
                { label: "Resolve bookkeeping", value: fmtMetric(recognition) },
                { label: "Face model", value: fmtMetric(deferredAda) },
              ]}
            />
            <div className="hl-idle">{inactiveModels.length ? `Idle · ${inactiveModels.join(" · ")}` : "Face work active"}</div>
          </div>
        </section>

        <section className="card">
          <header className="card-h"><b>System</b><span className="card-m">{text(status?.state, "unknown")}</span></header>
          <div className="hl-body">
            <SystemLine
              label="Engine"
              value={engineRunning ? `up ${duration(health.uptime_seconds)}` : text(status?.state, "Unavailable")}
              state={engineRunning ? "ok" : "warn"}
              details={[{ label: "PID", value: finite(status?.pid) == null ? "--" : String(status?.pid) }]}
            />
            <SystemLine
              label="Services"
              value={knownServices.length ? `${activeServices}/${serviceEntries.length} active${unknownServices ? ` · ${unknownServices} unknown` : ""}` : "--"}
              state={!knownServices.length ? "muted" : activeServices !== serviceEntries.length ? "warn" : "ok"}
              details={serviceDetails}
            />
            <SystemLine
              label="Recorder"
              value={recorderLabel}
              state={recorderHealthy ? "ok" : "warn"}
              details={[
                { label: "Mode", value: text(recorder.mode, "--") },
                { label: "Last error", value: text(recorder.last_error, "none") },
              ]}
              className="recording-target"
            />
            <SystemLine
              label="Inside vision"
              value={insideUnavailable ? "Unavailable" : "Available"}
              state={insideUnavailable ? "warn" : "ok"}
              details={[{ label: "Detector signal", value: insideSignal.usable === true ? "usable" : insideSignal.usable === false ? "not usable" : "unknown" }]}
            />
            <SystemLine
              label="Storage"
              value={headroom != null ? `${bytes(headroom)} headroom` : diskFree != null ? `${bytes(diskFree)} free` : "--"}
              state={retention.storage_pressure === true ? "warn" : "ok"}
              details={[
                { label: "Disk free", value: bytes(diskFree) },
                { label: "Protected reserve", value: bytes(diskReserve) },
                { label: "Storage pressure", value: retention.storage_pressure === true ? "yes" : retention.storage_pressure === false ? "no" : "--" },
              ]}
              className="storage-status"
            />
            <SystemLine
              label="Preview"
              value={previewA != null && previewB != null ? `${Math.min(previewA, previewB).toFixed(0)} FPS` : remote.active === false ? "Idle" : "--"}
              state={remote.active === false ? "muted" : "ok"}
              details={[
                { label: "Camera A", value: previewA == null ? "--" : `${previewA.toFixed(1)} FPS` },
                { label: "Camera B", value: previewB == null ? "--" : `${previewB.toFixed(1)} FPS` },
                { label: "Codec", value: String(remote.codec || "--").toUpperCase() },
                { label: "Bitrate / camera", value: remote.video_bitrate_kbps == null ? "--" : `${fmt(remote.video_bitrate_kbps, 0)} kbps` },
              ]}
            />
          </div>
        </section>
      </div>
    </div>
  );
}
