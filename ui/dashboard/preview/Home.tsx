import { memo, useEffect, useState } from "react";
import { roomControl } from "../src/api";
import { storage } from "./Health";
import { liveRoomPresence } from "../src/lib/presence";
import type { RoomQuery } from "./Room";
import { cameraState, clock, dateline, Icon, message, reading, type Page, type Status } from "./common";
import type { useDay } from "./Attendance";

// Each pane turns in its own plane before projecting onto the shared diagonal.
// Light circuits tint the two halves. Luma changes the twist, not the animation rate.
const LightField = memo(function LightField({
  front,
  back,
  brightness,
}: {
  front?: boolean;
  back?: boolean;
  brightness: number;
}) {
  const panes = 40;
  return (
    <svg className="light-field" viewBox="0 0 420 280" aria-hidden="true">
      <defs>
        <linearGradient id="crystal" x1="0" y1="0" x2=".4" y2="1">
          <stop stopColor="#ecfff2" stopOpacity=".59" />
          <stop offset=".19" stopColor="#99fdd0" stopOpacity=".24" />
          <stop offset=".49" stopColor="#0f5749" stopOpacity=".08" />
          <stop offset=".78" stopColor="#022b2b" stopOpacity=".29" />
          <stop offset="1" stopColor="#85ffcc" stopOpacity=".4" />
        </linearGradient>
        <linearGradient id="sunlit" x1=".1" x2=".64" y2="1">
          <stop stopColor="#fff9c3" stopOpacity=".85" />
          <stop offset=".27" stopColor="#ffce63" stopOpacity=".29" />
          <stop offset=".73" stopColor="#906d43" stopOpacity=".13" />
          <stop offset="1" stopColor="#ffe383" stopOpacity=".66" />
        </linearGradient>
        <linearGradient id="glass-rim" x1=".17" x2=".75" y2="1">
          <stop stopColor="#ffffff" />
          <stop offset=".26" stopColor="#ccffe7" />
          <stop offset=".54" stopColor="#62bfa7" stopOpacity=".53" />
          <stop offset=".86" stopColor="#9bffd1" />
          <stop offset="1" stopColor="#eaffd3" />
        </linearGradient>
      </defs>
      {Array.from({ length: panes }, (_, i) => {
        const t = i / (panes - 1),
          frontHalf = i < panes / 2;
        const lit = frontHalf ? front : back;
        const size = 132 - 36 * Math.sin(Math.PI * t);
        const turn = 148 * t - 72 + brightness * 24 + (lit ? 18 : 0);
        const x = 62 + t * 296,
          y = 173 - 67 * t + 12 * Math.sin(Math.PI * t * 2);
        return (
          <g
            key={i}
            className="pane"
            data-zone={frontHalf ? "front" : "back"}
            transform={`translate(${x} ${y}) matrix(.54 .25 0 1 0 0)`}
          >
            <g className="pane-angle" style={{ transform: `rotate(${turn}deg)` }}>
              <g className="pane-drift" style={{ animationDelay: -t * 7 + "s" }}>
                <rect
                  x={-size / 2}
                  y={-size / 2}
                  width={size}
                  height={size}
                  rx="1.5"
                  fill={lit ? "url(#sunlit)" : "url(#crystal)"}
                  stroke={lit ? "#ffecad" : "url(#glass-rim)"}
                  strokeWidth="1.35"
                  style={{ animationDelay: i * 12 + "ms" }}
                />
              </g>
            </g>
          </g>
        );
      })}
    </svg>
  );
});

function lastDetection(status: Status) {
  const last = status?.streams?.A?.last_person_detected_at_ns;
  const now = status?.published_at_monotonic_ns;
  if (typeof last !== "number" || last <= 0 || typeof now !== "number" || last > now) return;
  const mins = Math.floor((now - last) / 6e10);
  const h = Math.floor(mins / 60),
    m = mins % 60;
  if (!mins) return "just now";
  return [h && h + "h", m && m + "m"].filter(Boolean).join(" ") + " ago";
}

type Zone = "front" | "back";
function Light({
  zone,
  state,
  retry,
  notify,
}: {
  zone: Zone;
  state?: boolean;
  retry: () => void;
  notify: (s: string) => void;
}) {
  const [target, set] = useState<boolean>();
  const [sending, send] = useState(false);
  useEffect(() => {
    if (target == null || sending) return;
    if (target === state) {
      set(undefined);
      return;
    }
    const timeout = setTimeout(() => {
      set(undefined);
      retry();
      notify("Light change could not be verified.");
    }, 12000);
    return () => clearTimeout(timeout);
  }, [state, target, sending, retry, notify]);
  async function change() {
    if (state == null) return;
    set(!state);
    send(true);
    try {
      await roomControl({ target: "light", load: zone, state: !state });
      retry();
    } catch (error) {
      set(undefined);
      notify(message(error));
    } finally {
      send(false);
    }
  }
  const on = target ?? state;
  return (
    <button
      className="device"
      data-zone={zone}
      aria-pressed={on === true}
      aria-busy={target != null}
      disabled={state == null || target != null}
      onClick={change}
    >
      <Icon name="bulb" size={23} />
      <span>
        {zone === "front" ? "Front" : "Back"} lights
        <small>{target != null ? "Updating…" : state == null ? "Unavailable" : state ? "On" : "Off"}</small>
      </span>
    </button>
  );
}
export function Home({
  status,
  admin,
  room,
  go,
  day,
  attendance,
  notify,
}: {
  status: Status;
  admin: boolean;
  room: RoomQuery;
  go: (p: Page) => void;
  day: ReturnType<typeof useDay>;
  attendance: () => void;
  notify: (s: string) => void;
}) {
  const current = room.error ? undefined : room.data;
  const lights = current?.lights_error ? undefined : current?.lights;
  const ac = current?.ac_error || current?.ac_online === false ? undefined : current?.ac;
  const door = current?.door;
  const live = liveRoomPresence(status);
  const now = new Date();
  const rec = status?.recorder;
  const problem =
    !!rec?.last_error || rec?.health_allowed === false || storage(status).pressure || rec?.mode === "idle";
  const doorKnown = door?.hardware_configured && !door.error && typeof door.unlocked === "boolean";
  const last = lastDetection(status);
  const inside = cameraState(status, "A");
  const luma = status?.streams?.A?.exposure?.adaptive_exposure_scene_luma;
  const brightness = typeof luma === "number" ? Math.round(luma / 5) / 51 : 0;
  const detail = live.available
    ? admin && live.total > 0
      ? [live.labels.join(", "), live.anonymous ? live.anonymous + " unidentified" : ""]
          .filter(Boolean)
          .join(" · ")
      : admin && inside.live && last
        ? "Last detected " + last
        : ""
    : admin && inside.dark
      ? "Live count unavailable"
      : "";

  return (
    <div className="home">
      <section className="room-overview">
        <header>
          <div className="date">
            {dateline.format(now)} <time>{clock.format(now).slice(0, 5)}</time>
          </div>
          {admin && (
            <button className="door-link" onClick={() => go("room")} title="Door access">
              <Icon name={doorKnown && door?.unlocked ? "unlock" : "lock"} />
              Door {doorKnown ? (door?.unlocked ? "unlocked" : "locked") : "unavailable"}
            </button>
          )}
        </header>
        <div className="overview">
          <h1>
            {live.available ? (
              <>
                <strong key={live.total}>{live.total}</strong>
                <span> inside</span>
              </>
            ) : admin ? (
              inside.dark ? (
                "Low light"
              ) : (
                "Count unavailable"
              )
            ) : (
              "Room activity"
            )}
          </h1>
          {detail && (
            <div className="room-detail" title={detail}>
              {detail}
            </div>
          )}
          {problem && (
            <button className="fault" onClick={() => go(admin ? "health" : "recordings")}>
              Check recording
            </button>
          )}
        </div>
        <LightField front={lights?.front} back={lights?.back} brightness={brightness} />
      </section>
      {admin ? (
        <div className="devices">
          {(["front", "back"] as const).map((zone) => (
            <Light key={zone} zone={zone} state={lights?.[zone]} retry={room.retry} notify={notify} />
          ))}
          <button className="device" disabled={ac?.power == null} onClick={() => go("room")}>
            <Icon name="ac" size={23} />
            <span>
              Air conditioner
              <small>
                {ac?.power == null
                  ? room.loading
                    ? "Checking…"
                    : "Unavailable"
                  : "Last sent · " + (ac.power ? reading(ac.temperature, "°C") : "Off")}
              </small>
            </span>
          </button>
        </div>
      ) : (
        <div className="devices shared-cams">
          {(["A", "B"] as const).map((id) => {
            const cam = cameraState(status, id);
            return (
              <div key={id} className="device">
                <Icon name="camera" size={22} />
                <span>
                  {id === "A" ? "Inside" : "Outside"}
                  <small>{cam.label}</small>
                </span>
                <b>{reading(cam.fps, " FPS")}</b>
              </div>
            );
          })}
        </div>
      )}
      <button className="roll" onClick={() => attendance()}>
        <Icon name="people" size={22} />
        Attendance today
        <span className="seats" aria-hidden="true">
          {day.rows.slice(0, 40).map((row, i) => (
            <i key={row.id} data-seen={row.seen} style={{ animationDelay: i * 20 + "ms" }} />
          ))}
        </span>
        <b>
          {day.count ?? "—"} <span>/ {day.students.size}</span>
        </b>
        <Icon name="down" size={18} />
      </button>
    </div>
  );
}
