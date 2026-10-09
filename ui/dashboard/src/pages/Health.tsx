import { captureMetric, duration, fmt, fmtMetric, metric, record, text } from "../lib/data";
import type { MetricWindow, SmartCampusStatus } from "../types";
import { liveRoomPresence } from "../lib/presence";

type Detail = { label: string; value: string };

function streamFps(status: SmartCampusStatus | null, slot: "A" | "B") {
  const processed = record(record(record(status?.streams)[slot]).processed);
  return typeof processed.current_2s === "number" ? processed.current_2s : null;
}

function captureHealth(status: SmartCampusStatus | null, slot: "A" | "B") {
  return record(record(record(status?.streams)[slot]).capture_health);
}

function cameraCpuHelp(capture: ReturnType<typeof captureHealth>, read: MetricWindow, prep: MetricWindow): string {
  const cpu = record(capture.capture_cpu);
  return `Read wall ${fmtMetric(read)} includes sensor wait and decoding. Capture process CPU per delivered frame: all threads ${fmt(cpu.all_threads_ms, 2, " ms")}; calling thread ${fmt(cpu.caller_thread_ms, 2, " ms")}. Both include capture bookkeeping. Separate parent resize/pad ${fmtMetric(prep)} per prepared image. Do not add these as one camera cycle.`;
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function bytes(value: unknown, digits = 1): string {
  const amount = finiteNumber(value);
  if (amount == null || amount < 0) return "--";
  if (amount >= 1024 ** 3) return `${(amount / 1024 ** 3).toFixed(digits)} GiB`;
  return `${(amount / 1024 ** 2).toFixed(digits)} MiB`;
}

function serviceCpu(value: unknown): string {
  const percent = finiteNumber(value);
  if (percent == null) return "--";
  return `${percent.toFixed(0)}% / ${(percent / 100).toFixed(2)} cores`;
}

function tone(value: unknown, warn?: number, bad?: number) {
  if (typeof value !== "number") return "";
  if (bad != null && value >= bad) return "bad";
  if (warn != null && value >= warn) return "warn";
  return "good";
}

function metricDetails(value: MetricWindow): Detail[] {
  return [
    { label: "Current", value: fmtMetric(value) },
    { label: "p50 / 30s", value: fmtMetric(value, "p50_30s") },
    { label: "p95 / 30s", value: fmtMetric(value, "p95_30s") },
  ];
}

function PipelineMetric({
  label,
  value,
  display,
  subvalue,
  warn,
  bad,
  details = [],
}: {
  label: string;
  value?: MetricWindow;
  display?: string;
  subvalue?: string;
  warn?: number;
  bad?: number;
  details?: Detail[];
}) {
  const current = value?.current_2s;
  const toneClass = value ? tone(current, warn, bad) : "";
  const hoverDetails = [...(value ? metricDetails(value) : []), ...details];
  return (
    <div className={`pipeline-metric ${toneClass}`} tabIndex={0}>
      <span>{label}</span>
      <strong>{display ?? fmtMetric(value)}</strong>
      <small>{subvalue ?? (value ? `p95 ${fmtMetric(value, "p95_30s")}` : "")}</small>
      {hoverDetails.length > 0 && (
        <div className="pipeline-hover">
          <div className="pipeline-hover-title">{label}</div>
          {hoverDetails.map((detail) => (
            <div className="pipeline-hover-row" key={`${label}-${detail.label}`}>
              <span>{detail.label}</span><strong>{detail.value}</strong>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function Resource({
  label,
  value,
  detail,
  state = "",
  details = [],
}: {
  label: string;
  value: string;
  detail?: string;
  state?: string;
  details?: Detail[];
}) {
  return (
    <div className={`resource-stat ${state}`} tabIndex={0}>
      <span>{label}</span>
      <strong>{value}</strong>
      {detail && <small>{detail}</small>}
      {details.length > 0 && (
        <div className="pipeline-hover">
          <div className="pipeline-hover-title">{label}</div>
          {details.map((item) => (
            <div className="pipeline-hover-row" key={`${label}-${item.label}`}>
              <span>{item.label}</span><strong>{item.value}</strong>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function HealthPage({ status }: { status: SmartCampusStatus | null }) {
  const health = record(status?.health);
  const resources = record(status?.host_resources);
  const cpu = record(resources.cpu);
  const gpu = record(resources.gpu);
  const enrollment = record(status?.enrollment);
  const pad = record(health.anti_spoof);

  const fpsA = streamFps(status, "A");
  const fpsB = streamFps(status, "B");
  const pairFps = fpsA != null && fpsB != null ? Math.min(fpsA, fpsB) : null;

  const cycle = metric(status, "batch_cycle_ms");
  const wait = metric(status, "batch_wait_ms");
  const hot = metric(status, "batch_total_ms");
  const modelWall = metric(status, "batch_model_ms");
  const modelOverlap = metric(status, "batch_model_overlap_ms");
  const residual = metric(status, "batch_other_ms");
  const exposure = metric(status, "batch_exposure_ms");
  const recording = metric(status, "batch_recording_hotpath_ms");

  const yolo = metric(status, "yolo_ms");
  const yoloBatch = metric(status, "batch_size");
  const yoloPre = metric(status, "yolo_preprocess_ms");
  const yoloInfer = metric(status, "yolo_inference_ms");
  const yoloPost = metric(status, "yolo_postprocess_ms");

  const pose = metric(status, "pose_decode_ms");
  const poseBatch = metric(status, "pose_batch_size");
  const posePre = metric(status, "pose_preprocess_ms");
  const poseInfer = metric(status, "pose_inference_ms");
  const posePost = metric(status, "pose_postprocess_ms");
  const poseCalls = finiteNumber(pose.count_2s);

  const tracking = metric(status, "tracking_ms");
  const recognition = metric(status, "recognition_ms");
  const recognitionPrepare = metric(status, "recognition_prepare_ms");
  const recognitionResolve = metric(status, "recognition_resolve_ms");
  const inlineAda = metric(status, "inline_adaface_ms");
  const deferredAda = metric(status, "deferred_adaface_ms");
  const deferredMatch = metric(status, "deferred_matching_ms");
  const antiSpoof = metric(status, "anti_spoof_ms");
  const enrollmentWork = metric(status, "enrollment_ms");
  const passageSubmit = metric(status, "passage_ms");

  const prepA = captureMetric(status, "A", "detector_prepare_ms");
  const prepB = captureMetric(status, "B", "detector_prepare_ms");
  const readA = captureMetric(status, "A", "read_ms");
  const readB = captureMetric(status, "B", "read_ms");
  const captureA = captureHealth(status, "A");
  const captureB = captureHealth(status, "B");

  const cpuPct = finiteNumber(cpu.overall_percent);
  const gpuPct = finiteNumber(gpu.util_percent);
  const memoryUsed = finiteNumber(health.memory_used_bytes);
  const memoryTotal = finiteNumber(health.memory_total_bytes);
  const memoryPct = memoryTotal != null && memoryTotal > 0 && memoryUsed != null
    ? memoryUsed / memoryTotal * 100
    : null;
  const gpuTemp = finiteNumber(health.gpu_temp_c);
  const cpuTemp = finiteNumber(health.cpu_temp_c);
  const boardPower = finiteNumber(health.board_power_w);
  const swapUsed = finiteNumber(health.swap_used_bytes);
  const swapTotal = finiteNumber(health.swap_total_bytes);
  const memAvail = finiteNumber(health.memory_available_bytes);
  const engineRss = finiteNumber(health.process_rss_bytes);
  const cudaAlloc = finiteNumber(health.pytorch_cuda_allocated_bytes);
  const cudaReserved = finiteNumber(health.pytorch_cuda_reserved_bytes);
  const cudaPeak = finiteNumber(health.pytorch_cuda_peak_allocated_bytes);
  const services = record(resources.services);
  const coreCount = Array.isArray(cpu.cores) && cpu.cores.length > 0 ? cpu.cores.length : null;
  const engineSvc = record(services.engine);
  const terminalSvc = record(services.terminal);
  const recorderSvc = record(services.recorder);
  const remoteSvc = record(services.remote);
  const telemetrySvc = record(services.telemetry);
  const savedIdentities = finiteNumber(enrollment.identity_count);
  const activeIdentities = finiteNumber(enrollment.enabled_identity_count) ?? savedIdentities;
  const padStates = record(pad.track_states);
  const padLive = finiteNumber(padStates.live);
  const padSuspicious = finiteNumber(padStates.suspicious);
  const padSpoof = finiteNumber(padStates.spoof);
  const padAlerts = padSuspicious != null || padSpoof != null
    ? (padSuspicious ?? 0) + (padSpoof ?? 0)
    : null;

  const cameraAState = text(captureA.scheduler_state, "unknown");
  const cameraBState = text(captureB.scheduler_state, "unknown");
  const passage = record(status?.passage);
  const passageEnabled = passage.enabled === true;
  const passageWorker = record(passage.worker);
  const passageCompute = record(passageWorker.compute_ms) as MetricWindow;
  const passageLag = record(passageWorker.lag_ms) as MetricWindow;

  const recorder = record(status?.recorder);
  const retention = record(recorder.retention);
  const retentionBytes = record(retention.bytes);
  const backgroundBytes = finiteNumber(retention.background_bytes) ?? finiteNumber(retentionBytes.background);
  const validationAuditBytes = finiteNumber(retention.validation_audit_bytes);
  const backgroundCount = finiteNumber(retention.background_count);
  const validationAuditCount = finiteNumber(retention.validation_audit_count);
  const diskFree = finiteNumber(retention.disk_free_bytes);
  const diskTotal = finiteNumber(retention.disk_total_bytes);
  const diskReserve = finiteNumber(retention.reserve_bytes);
  const recordingHeadroom = diskFree != null && diskReserve != null
    ? Math.max(0, diskFree - diskReserve)
    : null;
  const diskUsedPct = diskTotal != null && diskTotal > 0 && diskFree != null
    ? (diskTotal - diskFree) / diskTotal * 100
    : null;
  const recorderFps = finiteNumber(recorder.effective_fps);
  const writerDrops = finiteNumber(recorder.writer_drops);
  const recorderMode = text(recorder.mode, "--");
  const recorderModeLabel = recorderMode;
  const insideSignal = record(record(record(status?.streams).A).detector_signal);
  const insideLowLight = text(status?.state).toLowerCase() === "running"
    && insideSignal.enabled === true && insideSignal.usable === false;

  const remote = record(status?.remote_transport);
  const remoteOutput = record(remote.output_fps);
  const remoteA = finiteNumber(record(remoteOutput.A).current_2s);
  const remoteB = finiteNumber(record(remoteOutput.B).current_2s);
  const remoteFps = remoteA != null && remoteB != null ? Math.min(remoteA, remoteB) : null;
  const remoteMetrics = record(remote.metrics);
  const remoteEncodeA = record(remoteMetrics.encode_A_ms) as MetricWindow;
  const remoteEncodeB = record(remoteMetrics.encode_B_ms) as MetricWindow;
  const remoteJpegA = record(remoteMetrics.jpeg_A_kib) as MetricWindow;
  const remoteJpegB = record(remoteMetrics.jpeg_B_kib) as MetricWindow;

  const serviceEntries = [
    ["Engine", engineSvc],
    ["Terminal", terminalSvc],
    ["Recorder", recorderSvc],
    ["Dashboard", remoteSvc],
    ["Telemetry", telemetrySvc],
  ] as const;
  const knownServices = serviceEntries.filter(([, service]) => typeof service.active === "boolean");
  const activeServices = knownServices.filter(([, service]) => service.active === true).length;

  const roomPresence = liveRoomPresence(status);
  const peopleInside = roomPresence.labels;
  const anonymous = roomPresence.anonymous;
  const inside = roomPresence.total;

  return (
    <div className="page health-page compact-page">
      <section className="health-section">
        <div className="compact-section-title">Pipeline</div>
        <p className="health-timing-note">Times are means per call over 2 seconds. Stages can overlap. They are not separate GPU timers and must not be added.</p>
        <div className="pipeline-grid pipeline-primary-grid">
          <PipelineMetric
            label="Throughput"
            display={pairFps != null ? `${pairFps.toFixed(1)} FPS` : "--"}
            subvalue="Processed FPS per camera"
            details={[
              { label: "Target", value: finiteNumber(health.target_pair_fps) == null ? "--" : `${finiteNumber(health.target_pair_fps)?.toFixed(1)} FPS` },
              { label: "Camera A processed", value: fpsA == null ? "--" : `${fpsA.toFixed(1)} FPS` },
              { label: "Camera B processed", value: fpsB == null ? "--" : `${fpsB.toFixed(1)} FPS` },
              { label: "Camera A resize / pad", value: fmtMetric(prepA) },
              { label: "Camera B resize / pad", value: fmtMetric(prepB) },
            ]}
          />
          <PipelineMetric
            label="Full cycle"
            value={cycle}
            subvalue="Camera + face work + waits"
            warn={34}
            bad={40}
            details={[
              { label: "Fresh-pair wait", value: fmtMetric(wait) },
              { label: "Camera work", value: fmtMetric(hot) },
              { label: "Model wall", value: fmtMetric(modelWall) },
              { label: "Tracker + pose overlap", value: fmtMetric(modelOverlap) },
              { label: "Other camera work", value: fmtMetric(residual) },
            ]}
          />
          <PipelineMetric
            label="Camera work"
            value={hot}
            subvalue="Excludes later face batches"
            warn={25}
            bad={33.3}
            details={[
              { label: "Model wall", value: fmtMetric(modelWall) },
              { label: "Tracker + pose overlap", value: fmtMetric(modelOverlap) },
              { label: "Exposure", value: fmtMetric(exposure) },
              { label: "Recording handoff", value: fmtMetric(recording) },
              { label: "Other camera work", value: fmtMetric(residual) },
            ]}
          />
          <PipelineMetric label="Frame wait" value={wait} subvalue="Waiting for fresh camera frames" />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Camera processing</div>
        <div className="pipeline-grid">
          <PipelineMetric
            label="YOLO"
            value={yolo}
            subvalue="Model call for camera batch"
            warn={15}
            bad={25}
            details={[
              { label: "Batch", value: fmt(yoloBatch.current_2s, 0) },
              { label: "Tensor setup / upload", value: fmtMetric(yoloPre) },
              { label: "Model execution / wait", value: fmtMetric(yoloInfer) },
              { label: "Result copy / filtering", value: fmtMetric(yoloPost) },
              { label: "Input", value: "Already resized and padded by camera workers" },
              { label: "GPU conversion", value: "Queued setup can finish during model execution" },
            ]}
          />
          <PipelineMetric
            label="Pose"
            value={pose}
            display={poseCalls === 0 ? "Idle" : undefined}
            subvalue={poseCalls === 0 ? "No model calls in last 2 s" : poseCalls != null ? `${poseCalls} ${poseCalls === 1 ? "call" : "calls"} in last 2 s` : "Runs alongside CPU tracking"}
            details={[
              { label: "Images per call", value: fmt(poseBatch.current_2s, 1) },
              { label: "Tensor setup", value: fmtMetric(posePre) },
              { label: "Model execution / wait", value: fmtMetric(poseInfer) },
              { label: "Result copy / decode", value: fmtMetric(posePost) },
              { label: "Input", value: "Reuses the YOLO camera tensor when possible" },
              { label: "When used", value: "Person detections or enrollment images" },
            ]}
          />
          <PipelineMetric label="Tracking" value={tracking} subvalue="CPU updates for camera batch" warn={12} bad={18} />
          <PipelineMetric label="Face checks" value={recognitionPrepare} subvalue="Crop checks and queue preparation" />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Face batches and background work</div>
        <div className="pipeline-grid">
          <PipelineMetric
            label="Face ID batch"
            value={deferredAda}
            subvalue="Between camera batches"
            details={[
              { label: "Timing", value: "Whole model call; CPU and GPU" },
              { label: "CPU preparation / resolution", value: fmtMetric(recognition) },
              { label: "Prepare", value: fmtMetric(recognitionPrepare) },
              { label: "Resolve", value: fmtMetric(recognitionResolve) },
              { label: "Inline AdaFace", value: fmtMetric(inlineAda) },
              { label: "Deferred AdaFace", value: fmtMetric(deferredAda) },
              { label: "Deferred match", value: fmtMetric(deferredMatch) },
            ]}
          />
          <PipelineMetric label="Anti-spoof batch" value={antiSpoof} subvalue="Between camera batches" />
          <PipelineMetric label="Enrollment work" value={enrollmentWork} subvalue="One bounded GPU queue unit" />
          <PipelineMetric
            label="Passage"
            value={passageCompute}
            display={passageEnabled ? undefined : "Off"}
            subvalue={passageEnabled ? "Separate worker" : "disabled"}
            details={passageEnabled ? [
              { label: "Worker", value: text(passageWorker.state, "--") },
              {
                label: "Queue",
                value: finiteNumber(passageWorker.queue_depth) != null && finiteNumber(passageWorker.queue_capacity) != null
                  ? `${finiteNumber(passageWorker.queue_depth)} / ${finiteNumber(passageWorker.queue_capacity)}`
                  : "--",
              },
              { label: "Dropped batches", value: finiteNumber(passageWorker.dropped_batches) == null ? "--" : `${finiteNumber(passageWorker.dropped_batches)}` },
              { label: "Lag p95 / 30s", value: fmtMetric(passageLag, "p95_30s") },
              { label: "Submit overhead p95", value: fmtMetric(passageSubmit, "p95_30s") },
              { label: "Track buffers", value: finiteNumber(passage.active_track_buffers) == null ? "--" : `${finiteNumber(passage.active_track_buffers)}` },
              { label: "Pending evidence", value: finiteNumber(passage.pending_boundary_evidence) == null ? "--" : `${finiteNumber(passage.pending_boundary_evidence)}` },
            ] : []}
          />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Jetson</div>
        <div className="resource-grid">
          <Resource
            label="CPU"
            value={cpuPct == null ? "--" : `${cpuPct.toFixed(0)}%`}
            detail={`${cpuTemp != null ? `${cpuTemp.toFixed(0)} C` : "--"} / ${coreCount ?? "--"} cores`}
            state={cpuPct != null && cpuPct > 90 ? "warn" : ""}
            details={[
              { label: "AI Engine CPU", value: serviceCpu(engineSvc.cpu_percent) },
              { label: "Terminal CPU", value: serviceCpu(terminalSvc.cpu_percent) },
              { label: "Recorder CPU", value: serviceCpu(recorderSvc.cpu_percent) },
              { label: "Dashboard CPU", value: serviceCpu(remoteSvc.cpu_percent) },
              { label: "Telemetry CPU", value: serviceCpu(telemetrySvc.cpu_percent) },
              { label: "Load 1 / 5 / 15", value: `${fmt(cpu.load1, 2)} / ${fmt(cpu.load5, 2)} / ${fmt(cpu.load15, 2)}` },
              { label: "CPU Temp", value: cpuTemp != null ? `${cpuTemp.toFixed(1)} C` : "--" },
            ]}
          />
          <Resource
            label="GPU"
            value={gpuPct == null ? "--" : `${gpuPct.toFixed(0)}%`}
            detail={`${gpuTemp != null ? `${gpuTemp.toFixed(0)} C` : "--"} / ${fmt(gpu.clock_mhz, 0, " MHz")}`}
            state={gpuTemp != null && gpuTemp >= 72 ? "bad" : gpuTemp != null && gpuTemp >= 65 ? "warn" : ""}
            details={[
              { label: "GPU Temp", value: gpuTemp != null ? `${gpuTemp.toFixed(1)} C` : "--" },
              { label: "GPU Clock", value: fmt(gpu.clock_mhz, 0, " MHz") },
              { label: "Profile", value: text(health.performance_gpu_profile, "--") },
              { label: "CUDA allocated", value: bytes(cudaAlloc) },
              { label: "CUDA reserved", value: bytes(cudaReserved) },
              { label: "CUDA peak allocated", value: bytes(cudaPeak) },
            ]}
          />
          <Resource
            label="Memory"
            value={memoryPct == null ? "--" : `${memoryPct.toFixed(0)}%`}
            detail={memoryTotal != null && memoryUsed != null ? `${bytes(memoryUsed, 0)} / ${bytes(memoryTotal, 0)}` : undefined}
            state={memoryPct != null && memoryPct > 90 ? "warn" : ""}
            details={[
              { label: "Available RAM", value: bytes(memAvail, 0) },
              { label: "Swap Used", value: swapTotal != null && swapUsed != null ? `${bytes(swapUsed, 0)} / ${bytes(swapTotal, 0)}` : "--" },
              { label: "Engine RSS", value: bytes(engineRss, 0) },
              { label: "Memory Pressure", value: text(health.memory_pressure, "--") },
            ]}
          />
          <Resource
            label="Power"
            value={boardPower != null ? `${boardPower.toFixed(1)} W` : "--"}
            detail={`uptime ${duration(health.uptime_seconds)}`}
            details={[
              { label: "Board Power", value: boardPower != null ? `${boardPower.toFixed(1)} W` : "--" },
              { label: "Engine Uptime", value: duration(health.uptime_seconds) },
              { label: "System Uptime", value: duration(health.system_uptime_seconds) },
              { label: "CPU Temp", value: cpuTemp != null ? `${cpuTemp.toFixed(1)} C` : "--" },
              { label: "GPU Temp", value: gpuTemp != null ? `${gpuTemp.toFixed(1)} C` : "--" },
              { label: "Performance lease", value: health.performance_profile_active === true ? "active" : health.performance_profile_active === false ? "inactive" : "--" },
              { label: "OC events", value: finiteNumber(health.oc3_count) == null ? "--" : `${finiteNumber(health.oc3_count)}` },
            ]}
          />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Runtime</div>
        <div className="resource-grid">
          <Resource
            label="Recording target"
            value={recorder.health_allowed === false ? "Blocked" : recorderFps == null ? "--" : `${recorderFps.toFixed(1)} FPS`}
            detail={insideLowLight ? `${recorderModeLabel} · Inside skipped: low light` : recorderModeLabel}
            state={recorder.health_allowed === false || Boolean(recorder.last_error) ? "bad" : writerDrops != null && writerDrops > 0 ? "warn" : ""}
            details={[
              { label: "Health", value: recorder.health_allowed === true ? "allowed" : recorder.health_allowed === false ? "blocked" : "--" },
              {
                label: "Health reasons",
                value: Array.isArray(recorder.health_reasons) && recorder.health_reasons.length
                  ? recorder.health_reasons.map(String).join(", ")
                  : "none",
              },
              { label: "Writer pairs", value: finiteNumber(recorder.writer_pairs) == null ? "--" : `${finiteNumber(recorder.writer_pairs)}` },
              { label: "Writer drops", value: writerDrops == null ? "--" : `${writerDrops}` },
              { label: "Session age", value: duration(finiteNumber(recorder.session_age_seconds)) },
              { label: "Last error", value: text(recorder.last_error, "none") },
            ]}
          />
          <Resource
            label="Storage"
            value={recordingHeadroom != null
              ? `${bytes(recordingHeadroom)} headroom`
              : diskFree == null ? "--" : `${bytes(diskFree)} free`}
            detail={diskFree != null && diskReserve != null
              ? `${bytes(diskFree)} free · ${bytes(diskReserve)} reserve`
              : diskUsedPct == null ? undefined : `${diskUsedPct.toFixed(0)}% used`}
            state={retention.storage_pressure === true ? "bad" : diskUsedPct != null && diskUsedPct >= 90 ? "warn" : ""}
            details={[
              { label: "Disk total", value: bytes(diskTotal) },
              { label: "Disk free", value: bytes(diskFree) },
              { label: "Protected reserve", value: bytes(diskReserve) },
              { label: "Recorder headroom", value: bytes(recordingHeadroom) },
              {
                label: "Background footage",
                value: backgroundBytes == null
                  ? "--"
                  : `${bytes(backgroundBytes)}${backgroundCount == null ? "" : ` · ${backgroundCount} sessions`}`,
              },
              {
                label: "Pre-roll policy",
                value: finiteNumber(retention.pre_roll_chunks) != null && finiteNumber(retention.pre_roll_chunk_seconds) != null
                  ? `${finiteNumber(retention.pre_roll_chunks)} × ${finiteNumber(retention.pre_roll_chunk_seconds)}s @ ${fmt(retention.pre_roll_fps, 1)} FPS`
                  : "--",
              },
              {
                label: "Validation audits",
                value: validationAuditBytes == null
                  ? "--"
                  : `${bytes(validationAuditBytes)}${validationAuditCount == null ? "" : ` · ${validationAuditCount} sessions`}`,
              },
              { label: "Saved context", value: bytes(retentionBytes.context) },
              { label: "Event footage", value: bytes(retentionBytes.event) },
              { label: "Storage pressure", value: retention.storage_pressure === true ? "yes" : retention.storage_pressure === false ? "no" : "--" },
            ]}
          />
          <Resource
            label="Preview output"
            value={remote.active === false ? "Idle" : remoteFps == null ? "--" : `${remoteFps.toFixed(1)} FPS`}
            detail={`Encoded on device / JPEG ${fmt(remote.jpeg_quality, 0)}`}
            details={[
              { label: "Encoder", value: remote.active === true ? "streaming" : remote.active === false ? "idle" : "--" },
              { label: "Target", value: fmt(remote.target_fps, 1, " FPS") },
              { label: "Delivery", value: "Client/network delivery is measured separately" },
              { label: "Camera A output", value: remoteA == null ? "--" : `${remoteA.toFixed(1)} FPS` },
              { label: "Camera B output", value: remoteB == null ? "--" : `${remoteB.toFixed(1)} FPS` },
              { label: "Encode A p95", value: fmtMetric(remoteEncodeA, "p95_30s") },
              { label: "Encode B p95", value: fmtMetric(remoteEncodeB, "p95_30s") },
              { label: "JPEG A", value: fmtMetric(remoteJpegA, "current_2s", " KiB") },
              { label: "JPEG B", value: fmtMetric(remoteJpegB, "current_2s", " KiB") },
            ]}
          />
          <Resource
            label="Services"
            value={knownServices.length ? `${activeServices} / ${knownServices.length}` : "--"}
            detail={knownServices.length ? (activeServices === knownServices.length ? "all active" : `${knownServices.length - activeServices} inactive`) : undefined}
            state={knownServices.length && activeServices !== knownServices.length ? "bad" : ""}
            details={serviceEntries.map(([label, service]) => ({
              label,
              value: service.active === false
                ? "off"
                : `${serviceCpu(service.cpu_percent)} / ${fmt(service.memory_mib, 1, " MiB")}`,
            }))}
          />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Cameras & Recognition</div>
        <div className="health-camera-grid">
          <div className="camera-stat-card" title={cameraCpuHelp(captureA, readA, prepA)}>
            <span>A / Inside</span>
            <strong>{fpsA == null ? "--" : `${fpsA.toFixed(1)} FPS`}</strong>
            <small>{cameraAState !== "healthy" && cameraAState !== "connected" && cameraAState !== "unknown" ? cameraAState : `Resize / pad ${fmtMetric(prepA)}`}</small>
          </div>

          <div className="camera-stat-card" title={cameraCpuHelp(captureB, readB, prepB)}>
            <span>B / Outside</span>
            <strong>{fpsB == null ? "--" : `${fpsB.toFixed(1)} FPS`}</strong>
            <small>{cameraBState !== "healthy" && cameraBState !== "connected" && cameraBState !== "unknown" ? cameraBState : `Resize / pad ${fmtMetric(prepB)}`}</small>
          </div>

          <div className="camera-stat-card">
            <span>Enrolled IDs</span>
            <strong>{activeIdentities ?? "--"}</strong>
            <small>{savedIdentities == null ? "Enrollment unavailable" : savedIdentities > 0 ? `${savedIdentities} total enrolled` : "No identities registered"}</small>
          </div>

          <div className="camera-stat-card">
            <span>Anti-Spoofing (PAD)</span>
            <strong className={padAlerts != null && padAlerts > 0 ? "warn-text" : ""}>
              {padLive == null ? "--" : `${padLive} live`}
            </strong>
            <small>{padAlerts == null ? "PAD status unavailable" : padAlerts > 0 ? `${padAlerts} verification alerts` : "No verification alerts"}</small>
          </div>
        </div>
      </section>

      <section className="health-section">
        <div className="section-head-with-stats">
          <div className="compact-section-title">Room Occupancy</div>
          <div className="room-summary-chips">
            <span><strong>{roomPresence.available ? inside : "--"}</strong> inside</span>
            <span><strong>{roomPresence.available ? anonymous : "--"}</strong> unknown</span>
          </div>
        </div>

        {!roomPresence.available ? (
          <div className="occupancy-empty-card">
            <span className="empty-dot" />
            <div>
              <strong>Presence unavailable</strong>
              <small>Inside camera state is not currently trustworthy</small>
            </div>
          </div>
        ) : inside === 0 && peopleInside.length === 0 ? (
          <div className="occupancy-empty-card">
            <span className="empty-dot" />
            <div>
              <strong>Room is empty</strong>
              <small>0 persons currently detected inside the room</small>
            </div>
          </div>
        ) : (
          <div className="occupants-grid">
            {peopleInside.map((person) => (
              <div className="occupant-card" key={person}>
                <span className="occupant-dot good" />
                <div>
                  <strong className="occupant-name">{person}</strong>
                  <small className="occupant-role">Inside room</small>
                </div>
              </div>
            ))}
            {anonymous > 0 && (
              <div className="occupant-card unknown">
                <span className="occupant-dot idle" />
                <div>
                  <strong className="occupant-name">{anonymous} Unidentified</strong>
                  <small className="occupant-role">Anonymous visitor</small>
                </div>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
