import { captureMetric, duration, fmt, fmtMetric, metric, number, record, text } from "../lib/data";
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
  const streams = record(status?.streams);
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
  const residual = metric(status, "batch_other_ms");
  const exposure = metric(status, "batch_exposure_ms");
  const recording = metric(status, "batch_recording_hotpath_ms");

  const yolo = metric(status, "yolo_ms");
  const yoloPre = metric(status, "yolo_preprocess_ms");
  const yoloInfer = metric(status, "yolo_inference_ms");
  const yoloPost = metric(status, "yolo_postprocess_ms");

  const pose = metric(status, "pose_decode_ms");
  const posePre = metric(status, "pose_preprocess_ms");
  const poseInfer = metric(status, "pose_inference_ms");
  const posePost = metric(status, "pose_postprocess_ms");

  const tracking = metric(status, "tracking_ms");
  const recognition = metric(status, "recognition_prepare_ms");
  const recognitionResolve = metric(status, "recognition_resolve_ms");
  const inlineAda = metric(status, "inline_adaface_ms");
  const deferredAda = metric(status, "deferred_adaface_ms");
  const deferredMatch = metric(status, "deferred_matching_ms");
  const passageMs = metric(status, "passage_ms");

  const prepA = captureMetric(status, "A", "detector_prepare_ms");
  const prepB = captureMetric(status, "B", "detector_prepare_ms");
  const readA = captureMetric(status, "A", "read_ms");
  const readB = captureMetric(status, "B", "read_ms");
  const captureA = captureHealth(status, "A");
  const captureB = captureHealth(status, "B");

  const cpuPct = typeof cpu.overall_percent === "number" ? cpu.overall_percent : null;
  const gpuPct = typeof gpu.util_percent === "number" ? gpu.util_percent : null;
  const memoryUsed = number(health.memory_used_bytes);
  const memoryTotal = number(health.memory_total_bytes);
  const memoryPct = memoryTotal > 0 ? memoryUsed / memoryTotal * 100 : null;
  const gpuTemp = typeof health.gpu_temp_c === "number" ? health.gpu_temp_c : null;
  const cpuTemp = typeof health.cpu_temp_c === "number" ? health.cpu_temp_c : null;
  const boardPower = typeof health.board_power_w === "number" ? health.board_power_w : null;
  const swapUsed = number(health.swap_used_bytes);
  const swapTotal = number(health.swap_total_bytes);
  const memAvail = number(health.memory_available_bytes);
  const engineRss = number(health.process_rss_bytes);
  const cudaAlloc = number(health.pytorch_cuda_allocated_bytes);
  const cudaPeak = number(health.pytorch_cuda_peak_allocated_bytes);
  const services = record(resources.services);
  const coreCount = Array.isArray(cpu.cores) && cpu.cores.length > 0 ? cpu.cores.length : 6;
  const engineSvc = record(services.engine);
  const terminalSvc = record(services.terminal);
  const recorderSvc = record(services.recorder);
  const remoteSvc = record(services.remote);
  const engineCpuPct = typeof engineSvc.cpu_percent === "number" ? engineSvc.cpu_percent / coreCount : null;
  const terminalCpuPct = typeof terminalSvc.cpu_percent === "number" ? terminalSvc.cpu_percent / coreCount : null;
  const recorderCpuPct = typeof recorderSvc.cpu_percent === "number" ? recorderSvc.cpu_percent / coreCount : null;
  const remoteCpuPct = typeof remoteSvc.cpu_percent === "number" ? remoteSvc.cpu_percent / coreCount : null;
  const savedIdentities = number(enrollment.identity_count);
  const activeIdentities = number(enrollment.enabled_identity_count, savedIdentities);
  const padStates = record(pad.track_states);

  const cameraAState = text(captureA.scheduler_state, "unknown");
  const cameraBState = text(captureB.scheduler_state, "unknown");
  const frameAgeA = typeof captureA.latest_frame_age_ms === "number" ? captureA.latest_frame_age_ms : null;
  const frameAgeB = typeof captureB.latest_frame_age_ms === "number" ? captureB.latest_frame_age_ms : null;
  const liveTrackCount = Object.values(streams).reduce<number>((total, value) => {
    const tracks = record(value).tracks;
    return total + (Array.isArray(tracks) ? tracks.length : 0);
  }, 0);
  const faceWorkActive =
    liveTrackCount > 0
    || number(inlineAda.current_2s) > 0
    || number(deferredAda.current_2s) > 0
    || number(deferredMatch.current_2s) > 0;
  const passage = record(status?.passage);
  const passageEnabled = passage.enabled === true;
  const passageMode = text(passage.mode, "unknown");
  const passageCandidate = text(passage.candidate_id, "--");

  const roomPresence = liveRoomPresence(status);
  const peopleInside = roomPresence.labels;
  const anonymous = roomPresence.anonymous;
  const inside = roomPresence.total;

  return (
    <div className="page health-page compact-page">
      <section className="health-section">
        <div className="compact-section-title">Pipeline</div>
        <div className="pipeline-grid pipeline-primary-grid">
          <PipelineMetric
            label="Throughput"
            display={pairFps != null ? `${pairFps.toFixed(1)} FPS` : "--"}
            subvalue="paired cameras"
            details={[
              { label: "Camera A processed", value: fpsA == null ? "--" : `${fpsA.toFixed(1)} FPS` },
              { label: "Camera B processed", value: fpsB == null ? "--" : `${fpsB.toFixed(1)} FPS` },
              { label: "Camera A prep", value: fmtMetric(prepA) },
              { label: "Camera B prep", value: fmtMetric(prepB) },
              { label: "Camera A USB cadence", value: fmtMetric(readA) },
              { label: "Camera B USB cadence", value: fmtMetric(readB) },
            ]}
          />
          <PipelineMetric
            label="Full cycle"
            value={cycle}
            warn={34}
            bad={40}
            details={[
              { label: "Fresh-pair wait", value: fmtMetric(wait) },
              { label: "Hot path", value: fmtMetric(hot) },
              { label: "Model wall", value: fmtMetric(modelWall) },
              { label: "Other / residual", value: fmtMetric(residual) },
            ]}
          />
          <PipelineMetric
            label="Hot path"
            value={hot}
            warn={25}
            bad={33.3}
            details={[
              { label: "Model wall", value: fmtMetric(modelWall) },
              { label: "Exposure", value: fmtMetric(exposure) },
              { label: "Recording handoff", value: fmtMetric(recording) },
              { label: "Residual", value: fmtMetric(residual) },
            ]}
          />
          <PipelineMetric
            label="YOLO"
            value={yolo}
            warn={15}
            bad={25}
            details={[
              { label: "Input prep", value: fmtMetric(yoloPre) },
              { label: "TensorRT", value: fmtMetric(yoloInfer) },
              { label: "Decode", value: fmtMetric(yoloPost) },
            ]}
          />
          <PipelineMetric
            label="Pose"
            value={pose}
            details={[
              { label: "Preprocess", value: fmtMetric(posePre) },
              { label: "TensorRT", value: fmtMetric(poseInfer) },
              { label: "Decode", value: fmtMetric(posePost) },
            ]}
          />
          <PipelineMetric label="Tracking" value={tracking} warn={3} bad={8} />
          <PipelineMetric
            label="Recognition"
            value={recognition}
            display={faceWorkActive ? undefined : "Idle"}
            subvalue={faceWorkActive ? undefined : "no active person tracks"}
            warn={3}
            bad={8}
            details={[
              { label: "Active tracks", value: `${liveTrackCount}` },
              { label: "Prepare loop", value: fmtMetric(recognition) },
              { label: "Resolve", value: fmtMetric(recognitionResolve) },
              { label: "Inline AdaFace", value: fmtMetric(inlineAda) },
              { label: "Deferred AdaFace", value: fmtMetric(deferredAda) },
              { label: "Deferred match", value: fmtMetric(deferredMatch) },
            ]}
          />
          <PipelineMetric
            label="Passage"
            value={passageMs}
            display={passageEnabled ? undefined : "Off"}
            subvalue={passageEnabled ? undefined : "disabled"}
            details={[
              { label: "Mode", value: passageMode },
              { label: "Candidate", value: passageCandidate },
              { label: "Track buffers", value: `${number(passage.active_track_buffers)}` },
              { label: "Pending residual", value: `${number(passage.pending_residual_states)}` },
            ]}
          />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Jetson</div>
        <div className="resource-grid">
          <Resource
            label="CPU"
            value={cpuPct == null ? "--" : `${cpuPct.toFixed(0)}%`}
            detail={`${cpuTemp != null ? `${cpuTemp.toFixed(0)} C` : "--"} · ${coreCount} cores`}
            state={cpuPct != null && cpuPct > 90 ? "warn" : ""}
            details={[
              { label: "AI Engine", value: engineCpuPct != null ? `${engineCpuPct.toFixed(0)}%` : "--" },
              { label: "Terminal LCD", value: terminalCpuPct != null ? `${terminalCpuPct.toFixed(0)}%` : "--" },
              { label: "Video Recorder", value: recorderCpuPct != null ? `${recorderCpuPct.toFixed(0)}%` : "--" },
              { label: "Remote Stream", value: remoteCpuPct != null ? `${remoteCpuPct.toFixed(0)}%` : "--" },
              { label: "CPU Temp", value: cpuTemp != null ? `${cpuTemp.toFixed(1)} C` : "--" },
            ]}
          />
          <Resource
            label="GPU"
            value={gpuPct == null ? "--" : `${gpuPct.toFixed(0)}%`}
            detail={`${gpuTemp != null ? `${gpuTemp.toFixed(0)} C` : "--"} · ${fmt(gpu.clock_mhz, 0, " MHz")}`}
            state={gpuTemp != null && gpuTemp >= 72 ? "bad" : gpuTemp != null && gpuTemp >= 65 ? "warn" : ""}
            details={[
              { label: "GPU Temp", value: gpuTemp != null ? `${gpuTemp.toFixed(1)} C` : "--" },
              { label: "GPU Clock", value: fmt(gpu.clock_mhz, 0, " MHz") },
              { label: "Profile", value: text(health.performance_gpu_profile, "turbo") },
              { label: "PyTorch CUDA", value: cudaAlloc ? `${(cudaAlloc / 1024 ** 2).toFixed(1)} MiB` : "--" },
              { label: "Peak CUDA", value: cudaPeak ? `${(cudaPeak / 1024 ** 2).toFixed(1)} MiB` : "--" },
            ]}
          />
          <Resource
            label="Memory"
            value={memoryPct == null ? "--" : `${memoryPct.toFixed(0)}%`}
            detail={memoryTotal ? `${(memoryUsed / 1024 ** 2).toFixed(0)} / ${(memoryTotal / 1024 ** 2).toFixed(0)} MiB` : undefined}
            state={memoryPct != null && memoryPct > 90 ? "warn" : ""}
            details={[
              { label: "Available RAM", value: memAvail ? `${(memAvail / 1024 ** 2).toFixed(0)} MiB` : "--" },
              { label: "Swap Used", value: swapTotal ? `${(swapUsed / 1024 ** 2).toFixed(0)} / ${(swapTotal / 1024 ** 2).toFixed(0)} MiB` : "--" },
              { label: "Engine RSS", value: engineRss ? `${(engineRss / 1024 ** 2).toFixed(0)} MiB` : "--" },
              { label: "Memory Pressure", value: text(health.memory_pressure, "normal") },
            ]}
          />
          <Resource
            label="Power"
            value={boardPower != null ? `${boardPower.toFixed(1)} W` : "--"}
            detail={`uptime ${duration(number(health.uptime_seconds))}`}
            details={[
              { label: "Board Power", value: boardPower != null ? `${boardPower.toFixed(1)} W` : "--" },
              { label: "Engine Uptime", value: duration(number(health.uptime_seconds)) },
              { label: "System Uptime", value: duration(number(health.system_uptime_seconds)) },
              { label: "CPU Temp", value: cpuTemp != null ? `${cpuTemp.toFixed(1)} C` : "--" },
              { label: "GPU Temp", value: gpuTemp != null ? `${gpuTemp.toFixed(1)} C` : "--" },
            ]}
          />
        </div>
      </section>

      <section className="health-section">
        <div className="compact-section-title">Cameras & Recognition</div>
        <div className="health-camera-grid">
          <div className="camera-stat-card" title={`Prep ${fmtMetric(prepA)} / USB cadence ${fmtMetric(readA)}`}>
            <span>A / Inside</span>
            <strong>{fpsA == null ? "--" : `${fpsA.toFixed(1)} FPS`}</strong>
            <small>{cameraAState !== "healthy" && cameraAState !== "connected" && cameraAState !== "unknown" ? cameraAState : `prep ${fmtMetric(prepA)}`}{frameAgeA == null ? "" : ` / ${frameAgeA.toFixed(0)} ms old`}</small>
          </div>

          <div className="camera-stat-card" title={`Prep ${fmtMetric(prepB)} / USB cadence ${fmtMetric(readB)}`}>
            <span>B / Outside</span>
            <strong>{fpsB == null ? "--" : `${fpsB.toFixed(1)} FPS`}</strong>
            <small>{cameraBState !== "healthy" && cameraBState !== "connected" && cameraBState !== "unknown" ? cameraBState : `prep ${fmtMetric(prepB)}`}{frameAgeB == null ? "" : ` / ${frameAgeB.toFixed(0)} ms old`}</small>
          </div>

          <div className="camera-stat-card">
            <span>Enrolled IDs</span>
            <strong>{activeIdentities}</strong>
            <small>{savedIdentities ? `${savedIdentities} total enrolled` : "No identities registered"}</small>
          </div>

          <div className="camera-stat-card">
            <span>Anti-Spoofing (PAD)</span>
            <strong className={number(padStates.suspicious) || number(padStates.spoof) ? "warn-text" : ""}>
              {number(padStates.live)} live
            </strong>
            <small>{number(padStates.suspicious) + number(padStates.spoof) > 0 ? `${number(padStates.suspicious) + number(padStates.spoof)} verification alerts` : "Normal verification"}</small>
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
