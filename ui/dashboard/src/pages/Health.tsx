import { memo } from "react";
import { record } from "../lib/data";
import { cameraState, Icon, reading, revealDetails, type Status } from "../common";

const gib = 2 ** 30;
const bytes = (value: unknown) => (typeof value === "number" ? (value / gib).toFixed(1) + " GiB" : "—");
const capacityBytes = (value: unknown) =>
  typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;

export function storage(status: Status) {
  const retention = record(status?.recorder?.retention);
  const free = capacityBytes(retention.disk_free_bytes);
  const total = capacityBytes(retention.disk_total_bytes);
  const reserve = capacityBytes(retention.reserve_bytes);
  const available = free != null && reserve != null ? Math.max(0, free - reserve) : undefined;
  return { total, free, reserve, available, pressure: retention.storage_pressure === true };
}

export function cameraRate(status: Status) {
  const a = cameraState(status, "A"),
    b = cameraState(status, "B");
  const rate = (s: typeof a) => (s.live ? reading(s.fps, " FPS") : "Offline");
  return rate(a) === rate(b) ? rate(a) : "Inside " + rate(a) + " · Outside " + rate(b);
}
// Compare rates, not individual frame paths.
const FrameFlow = memo(function FrameFlow({ input, output }: { input: number; output: number }) {
  const count = Math.min(60, Math.round(input));
  const ends = Math.min(count, Math.round(output));
  if (count < 1 || ends < 1) return <div />;
  return (
    <svg className="frame-flow" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
      <defs>
        <linearGradient id="flow">
          <stop stopColor="#aeccaf" />
          <stop offset="1" stopColor="#edffb8" />
        </linearGradient>
      </defs>
      {Array.from({ length: count }, (_, i) => {
        const from = ((i + 0.5) * 120) / count;
        const to = 60 + ((Math.floor((i * ends) / count) + 0.5) / ends - 0.5) * Math.min(110, ends * 29);
        const path = "M0 " + from + "H28 C153 " + from + " 172 " + to + " 318 " + to + "H360";
        return (
          <g key={i}>
            <path d={path} stroke="url(#flow)" pathLength="1" style={{ animationDelay: i * 13 + "ms" }} />
            {i % 3 === 0 && (
              <path className="frame" d={path} pathLength="1" style={{ animationDelay: -i * 0.19 + "s" }} />
            )}
          </g>
        );
      })}
    </svg>
  );
});

type Sample = { at: number; cpu?: number; gpu?: number };
// Polls can repeat the same Jetson sample.
export function loadWindow(previous: Sample[], status: Status) {
  const host = status?.host_resources;
  const at = host?.sampled_at_monotonic_ns;
  if (typeof at !== "number") return [];
  if (previous.at(-1)?.at === at) return previous;
  const cpu = record(host?.cpu).overall_percent,
    gpu = record(host?.gpu).util_percent;
  return [
    ...previous.filter((p) => p.at < at && at - p.at < 12e9),
    { at, cpu: typeof cpu === "number" ? cpu : undefined, gpu: typeof gpu === "number" ? gpu : undefined },
  ];
}

function average(samples: Sample[], metric: "cpu" | "gpu", current: unknown) {
  if (typeof current !== "number" || !samples.length) return current;
  const values = samples.flatMap((sample) => sample[metric] ?? []);
  return values.length ? values.reduce((a, b) => a + b, 0) / values.length : current;
}

function Capacity({ status, phone }: { status: Status; phone?: boolean }) {
  const { total, free, reserve, available, pressure } = storage(status);
  const used = total != null && total > 0 && free != null && total >= free ? total - free : undefined;
  if (free == null && reserve == null) return (
    <section className="capacity" aria-label="Storage">
      <div className="capacity-heading"><b>Storage</b><span>Reading unavailable</span></div>
    </section>
  );
  const warning = free === 0 ? "Disk full" : available === 0
    ? free === reserve ? "Reserve reached" : "Below reserve"
    : pressure ? "Storage pressure" : null;
  return (
    <section className="capacity" aria-label="Storage" data-warning={!!warning}>
      <div className="capacity-heading">
        {phone && available != null ? (
          <span className="recording-space"><i className="available" /><b>{bytes(available)}</b> for recording</span>
        ) : <span>Free<b>{bytes(free)}</b>{used != null && <small>of {bytes(total)}</small>}</span>}
        {warning ? <strong className="is-warn" role="status">{warning}</strong>
          : available == null ? <span>Reading unavailable</span>
          : phone && <small>{bytes(free)} free</small>}
      </div>
      {free != null && reserve != null && (used != null || free > 0) && (
        <div className="capacity-bar" aria-hidden="true">
          {used != null && <i className="used" style={{ flex: used }} />}
          <i className="available" style={{ flex: available }} />
          <i className="reserved" style={{ flex: Math.min(free, reserve) }} />
        </div>
      )}
      <div className="capacity-key">
        {used != null && <span><i className="used" />Used<b>{bytes(used)}</b></span>}
        {(!phone || available == null) && <span><i className="available" />For recording<b>{bytes(available)}</b></span>}
        <span><i className="reserved" />Reserve target<b>{bytes(reserve)}</b></span>
      </div>
    </section>
  );
}

export function Health({ status, samples, phone }: { status: Status; samples: Sample[]; phone?: boolean }) {
  const host = status?.host_resources;
  const board = status?.health;
  const recorder = status?.recorder;
  const resources = [
    {
      name: "CPU",
      load: average(samples, "cpu", record(host?.cpu).overall_percent),
      detail: reading(board?.cpu_temp_c, " °C"),
    },
    {
      name: "GPU",
      load: average(samples, "gpu", record(host?.gpu).util_percent),
      detail: reading(board?.gpu_temp_c, " °C"),
    },
    {
      name: "Memory",
      load:
        typeof board?.memory_used_bytes === "number" &&
        typeof board.memory_total_bytes === "number" &&
        board.memory_total_bytes > 0
          ? (board.memory_used_bytes / board.memory_total_bytes) * 100
          : null,
      detail: bytes(board?.memory_used_bytes),
    },
  ];
  const settings = record(recorder?.settings);
  const services = Object.values(record(host?.services));
  const down = services.filter((s) => record(s).active === false).length;
  const unknown = services.filter((s) => typeof record(s).active !== "boolean").length;
  const reasons = Array.isArray(recorder?.health_reasons) ? recorder.health_reasons : [];
  const state = recorder?.last_error
    ? "Recording error"
    : recorder?.health_allowed === false
      ? "Paused"
      : recorder?.mode === "event"
        ? "Event"
        : recorder?.mode === "background"
          ? "Background"
          : recorder?.mode === "idle"
            ? "Idle"
            : "—";
  const a = cameraState(status, "A"),
    b = cameraState(status, "B");
  const input =
    a.live && b.live && typeof a.fps === "number" && typeof b.fps === "number" ? Math.min(a.fps, b.fps) : 0;
  const output =
    typeof recorder?.effective_fps === "number" && state !== "Paused" && state !== "Recording error" && state !== "Idle"
      ? recorder.effective_fps
      : undefined;
  const rate = cameraRate(status);
  const signal = !input ? "Check signal" : a.dark && b.dark ? "Low light · both"
    : a.dark ? "Low light · inside" : b.dark && !phone ? "Low light · outside" : "Online";
  const instruments = (
    <div className="instruments">
      {resources.map((item) => (
        <div className="load" key={item.name}>
          <span title={item.name === "Memory" || !samples.length ? undefined : "Average load over the last 12 seconds"}>
            {item.name}
          </span>
          <b>{reading(item.load, "%")}</b>
          <small>{item.detail}</small>
        </div>
      ))}
      <div className="load">
        <span>Power</span>
        <b>{typeof board?.board_power_w === "number" ? board.board_power_w.toFixed(1) + " W" : "—"}</b>
        <small>Board draw</small>
      </div>
    </div>
  );
  return (
    <div className="sheet health">
      <section className="rates">
        <div className="pipeline-rate">
          <div>
            Cameras<b data-split={rate.startsWith("Inside")}>{rate}</b>
            <small>{signal}</small>
          </div>
          <FrameFlow input={Math.round(input)} output={Math.round(output ?? 0)} />
          <div>
            Recording<b>{reading(output, " FPS")}</b>
            <small>{state}</small>
          </div>
        </div>
        <footer>
          <span>{reading(recorder?.writer_drops, " dropped")}</span>
          {reasons.includes("engine_status_unavailable") ? <span>Waiting for engine status</span>
            : reasons.includes("engine_status_delayed") ? <span>Engine status delayed</span>
            : state === "Background" && typeof settings.event_fps === "number" && (
              <span>{reading(settings.event_fps, " FPS during events")}</span>
            )}
        </footer>
      </section>
      <Capacity status={status} phone={phone} />
      <section className="resources">
        {!phone && instruments}
        {unknown > 0 && <p role="status">{unknown} {unknown === 1 ? "service" : "services"} with unknown status</p>}
        {down > 0 && (
          <p role="alert">
            {down} {down === 1 ? "service" : "services"} offline
          </p>
        )}
        {phone && (
          <details onToggle={revealDetails}>
            <summary>
              Device readings
              {services.length > 0 && down + unknown === 0 && (
                <small>{services.length} {services.length === 1 ? "service" : "services"} online</small>
              )}
              <Icon name="down" />
            </summary>
            {instruments}
          </details>
        )}
      </section>
    </div>
  );
}
