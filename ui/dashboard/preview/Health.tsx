import { record } from "../src/lib/data";
import { cameraState, reading, type Status } from "./common";

const gib = 2 ** 30;
const bytes = (value: unknown) => (typeof value === "number" ? (value / gib).toFixed(1) + " GiB" : "—");

export function storage(status: Status) {
  const retention = record(status?.recorder?.retention);
  const { disk_free_bytes: free, disk_total_bytes: total, reserve_bytes: reserve } = retention;
  const available =
    typeof free === "number" && typeof reserve === "number" ? Math.max(0, free - reserve) : undefined;
  return { total, free, reserve, available, pressure: retention.storage_pressure === true };
}

export function cameraRate(status: Status) {
  const a = cameraState(status, "A"),
    b = cameraState(status, "B");
  const rate = (s: typeof a) => (s.live ? reading(s.fps, " FPS") : "Offline");
  return rate(a) === rate(b) ? rate(a) : "Inside " + rate(a) + " · Outside " + rate(b);
}
// Each strand represents one processed frame per second. Paths converge on
// the effective recording cadence. This is a rate comparison, not a frame trace.
function FrameFlow({ input, output }: { input: number; output: number }) {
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
}

function Dial({ value }: { value: number }) {
  return (
    <svg viewBox="0 0 100 100" className="dial" aria-hidden="true">
      {Array.from({ length: 50 }, (_, i) => (
        <path
          key={i}
          transform={"rotate(" + (-145 + (i * 290) / 49) + " 50 50)"}
          d={i % 7 === 0 ? "M50 1v13" : "M50 2v9"}
          className={i < Math.round(value / 2) ? "lit" : ""}
          style={{ animationDelay: i * 11 + "ms" }}
        />
      ))}
    </svg>
  );
}
function uptime(seconds: unknown) {
  if (typeof seconds !== "number") return "—";
  const minutes = Math.floor(seconds / 60);
  return Math.floor(minutes / 60) + "h " + (minutes % 60) + "m";
}

function Capacity({ status }: { status: Status }) {
  const { total, free, reserve, available, pressure } = storage(status);
  const used = typeof total === "number" && typeof free === "number" ? total - free : undefined;
  return (
    <section className="capacity">
      <header>
        <h2>Storage</h2>
        <span>{pressure ? "Storage pressure" : bytes(total) + " total"}</span>
      </header>
      {typeof total === "number" && total > 0 && used != null && available != null && (
        <div className="allocation" aria-hidden="true">
          <i style={{ width: (used / total) * 100 + "%" }} />
          <i style={{ width: (available / total) * 100 + "%" }} />
          <i />
        </div>
      )}
      <div className="breakdown">
        <span>
          Used<b>{bytes(used)}</b>
        </span>
        <span className={pressure ? "is-warn" : ""}>
          For recording<b>{bytes(available)}</b>
        </span>
        <span>
          Reserve target<b>{bytes(reserve)}</b>
        </span>
      </div>
    </section>
  );
}
export function Health({ status }: { status: Status }) {
  const host = status?.host_resources;
  const board = status?.health;
  const recorder = status?.recorder;
  const resources = [
    { name: "CPU", load: record(host?.cpu).overall_percent, detail: reading(board?.cpu_temp_c, " °C") },
    { name: "GPU", load: record(host?.gpu).util_percent, detail: reading(board?.gpu_temp_c, " °C") },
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
  const split = cameraRate(status).startsWith("Inside");
  return (
    <div className="sheet health">
      <section className="rates">
        <div className="pipeline-rate">
          <div>
            Cameras<b data-split={split}>{cameraRate(status)}</b>
            <small>{!input ? "Check signal" : a.dark || b.dark ? "Low light" : "Online"}</small>
          </div>
          <FrameFlow input={input} output={output} />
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
                <Dial value={typeof item.load === "number" ? item.load : 0} />
                <b>{reading(item.load, "%")}</b>
              </div>
              <span>{item.name}</span>
              <small>{item.detail}</small>
            </div>
          ))}
        </div>
        <footer>
          {services.length > 0 && (
            <span>
              {services.filter((s) => record(s).active === true).length} of {services.length} services active
            </span>
          )}
          <span>{uptime(board?.uptime_seconds)} uptime</span>
        </footer>
      </section>
    </div>
  );
}
