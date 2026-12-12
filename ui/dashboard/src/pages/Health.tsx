import { memo } from "react";
import { record } from "../lib/data";
import { cameraState, reading, type Status } from "../common";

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

const Dial = memo(function Dial({ value }: { value: number }) {
  return (
    <svg viewBox="0 0 100 100" className="dial" aria-hidden="true">
      <circle
        className="rim"
        cx="50"
        cy="50"
        r="36"
        pathLength="100"
        transform="rotate(125 50 50)"
        strokeDasharray={Math.max(0, Math.min(100, value)) * 0.805 + " 100"}
      />
      {Array.from({ length: 50 }, (_, i) => (
        <path
          key={i}
          transform={"rotate(" + (-145 + (i * 290) / 49) + " 50 50)"}
          d={i % 7 === 0 ? "M50 1v13" : "M50 2v9"}
          className={i < Math.round(value / 2) ? "lit" : ""}
          style={{ animationDelay: i * 11 + "ms", transitionDelay: i * 4 + "ms" }}
        />
      ))}
    </svg>
  );
});

function Capacity({ status }: { status: Status }) {
  const { total, free, reserve, available, pressure } = storage(status);
  const used = total != null && total > 0 && free != null && total >= free ? total - free : undefined;
  const share = available != null && free ? 100 * available / free : 0;
  const percent = share > 0 && share < 1 ? "<1" : share > 99 && share < 100 ? ">99" : Math.round(share);
  const warning = free === 0 ? "Disk full" : available === 0
    ? free === reserve ? "Reserve reached" : "Below reserve"
    : pressure ? "Storage pressure" : null;
  return (
    <section className="capacity" aria-label="Storage">
      <header>
        <h2>Storage</h2>
        {warning ? <span className="is-warn" role="status">{warning}</span>
          : available == null && <span>Reading unavailable</span>}
        {used != null && <span>{bytes(total)} total</span>}
      </header>
      <div className="capacity-body">
        <div className="headroom" data-warning={!!warning}>
          {available != null && (
            <svg viewBox="0 0 220 112" aria-hidden="true">
              <path d="M8 110a102 102 0 0 1 204 0" />
              <path d="M8 110a102 102 0 0 1 204 0" pathLength="100" strokeDasharray={share + " 100"} />
              <path d="M8 110a102 102 0 0 1 204 0" pathLength="100" strokeDasharray=".45 1.55" />
            </svg>
          )}
          <span>For recording<b>{bytes(available)}</b>
            {available != null && !!free && <small>{percent}% of free space</small>}
          </span>
        </div>
        <div className="capacity-ledger">
          {used != null && <span>Used<b>{bytes(used)}</b></span>}
          <span>Free<b>{bytes(free)}</b></span>
          <span>Reserve target<b>{bytes(reserve)}</b></span>
        </div>
      </div>
    </section>
  );
}
export function Health({ status, samples }: { status: Status; samples: Sample[] }) {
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
  const services=Object.values(record(host?.services));
  const down=services.filter(s=>record(s).active===false).length;
  const unknown=services.filter(s=>typeof record(s).active!=="boolean").length;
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
    typeof recorder?.effective_fps === "number" && (state === "Event" || state === "Background")
      ? recorder.effective_fps
      : 0;
  const rate = cameraRate(status);
  return (
    <div className="sheet health">
      <section className="rates">
        <div className="pipeline-rate">
          <div>
            Cameras<b data-split={rate.startsWith("Inside")}>{rate}</b>
            <small>{!input ? "Check signal" : a.dark || b.dark ? "Low light" : "Online"}</small>
          </div>
          <FrameFlow input={Math.round(input)} output={Math.round(output)} />
          <div>
            Recording<b>{reading(recorder?.effective_fps, " FPS")}</b>
            <small>{state}</small>
          </div>
        </div>
        <footer>
          <span>{reading(recorder?.writer_drops, " dropped")}</span>
          {state === "Background" && typeof settings.event_fps === "number" && (
            <span>{reading(settings.event_fps, " FPS during events")}</span>
          )}
        </footer>
      </section>
      <Capacity status={status} />
      <section className="resources">
        <header>
          <h2>Jetson</h2>
          <span>{typeof board?.board_power_w === "number" ? board.board_power_w.toFixed(1) + " W" : "—"}</span>
        </header>
        <div className="instruments">
          {resources.map((item) => (
            <div className="load" key={item.name}>
              <div>
                <Dial value={typeof item.load === "number" ? Math.round(item.load) : 0} />
                <b>{reading(item.load, "%")}</b>
              </div>
              <span title={item.name === "Memory" || !samples.length ? undefined : "Average load over the last 12 seconds"}>
                {item.name}
              </span>
              <small>{item.detail}</small>
            </div>
          ))}
        </div>
        {unknown > 0 && <p role="status">{unknown} {unknown===1?"service":"services"} with unknown status</p>}
        {down > 0 && (
          <p role="alert">
            {down} {down === 1 ? "service" : "services"} offline
          </p>
        )}
      </section>
    </div>
  );
}
