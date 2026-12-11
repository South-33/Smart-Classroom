import { useEffect, useState } from "react";
import { roomControl } from "../src/api";
import { storage } from "./Health";
import { liveRoomPresence } from "../src/lib/presence";
import type { RoomQuery } from "./Room";
import { cameraState, clock, dateline, Icon, message, reading, type Page, type Status } from "./common";
import type { useDay } from "./Attendance";

// Project parallel square panes along a common axis. Their angle responds to
// measured brightness. The two halves track the front and back light circuits.
function LightField({ front, back, luma }: { front?: boolean; back?: boolean; luma: unknown }) {
  const light = typeof luma === "number" ? Math.min(1, luma / 255) : 0;
  return (
    <svg className="light-field" aria-hidden="true" viewBox="0 0 380 230">
      <defs>
        <linearGradient id="glass" x2=".78" y2="1">
          <stop stopColor="#eaffd6" stopOpacity=".47" />
          <stop offset=".3" stopColor="#7ff7c4" stopOpacity=".21" />
          <stop offset=".67" stopColor="#043932" stopOpacity=".37" />
          <stop offset="1" stopColor="#63d9b4" stopOpacity=".44" />
        </linearGradient>
        <linearGradient id="rim" x1=".25" x2=".55" y2="1">
          <stop stopColor="#edffdf" />
          <stop offset=".35" stopColor="#96f6cc" />
          <stop offset=".6" stopColor="#548c84" />
          <stop offset="1" stopColor="#acffca" />
        </linearGradient>
        <linearGradient id="lit" x2=".28" y2="1">
          <stop stopColor="#fffbd0" stopOpacity=".88" />
          <stop offset=".48" stopColor="#ffc658" stopOpacity=".26" />
          <stop offset="1" stopColor="#faec8c" stopOpacity=".46" />
        </linearGradient>
      </defs>
      {Array.from({ length: 34 }, (_, i) => {
        const t = i / 33,
          zone = i < 17 ? "front" : "back",
          on = i < 17 ? front : back;
        const angle = (t - 0.5) * 2.65 + light * 0.55 + (on ? 0.42 : 0);
        const radius = 80 - 29 * Math.sin(Math.PI * t) + 8 * light;
        const points = [0, 1, 2, 3].map((n) => {
          const a = angle + Math.PI * (0.25 + n * 0.5);
          const z = radius * Math.sin(a);
          return [190 + (t - 0.5) * 270 + z * 0.46, 115 + (0.5 - t) * 54 + Math.cos(a) * radius + z * 0.2]
            .map((v) => v.toFixed(2))
            .join(" ");
        });
        return (
          <g key={i} data-zone={zone} data-lit={!!on} style={{ animationDelay: 12 * i + "ms" }}>
            <path
              d={"M" + points.join("L") + "Z"}
              fill={on ? "url(#lit)" : "url(#glass)"}
              stroke={on ? "#ffef97" : "url(#rim)"}
            />
          </g>
        );
      })}
    </svg>
  );
}

function lastDetection(status: Status) {
  const last = status?.streams?.A?.last_person_detected_at_ns;
  const now = status?.published_at_monotonic_ns;
  if (typeof last !== "number" || last <= 0 || typeof now !== "number" || last > now) return;
  const mins = Math.floor((now - last) / 6e10);
  return mins < 1 ? "< 1 min ago" : mins >= 60 ? Math.floor(mins / 60) + " h ago" : mins + " min ago";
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
                <strong key={live.total}>{live.total}</strong> inside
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
          <div className="room-detail">
            {problem ? (
              <button className="fault" onClick={() => go(admin ? "health" : "recordings")}>
                Check recording
              </button>
            ) : live.available ? (
              admin && live.labels.length ? (
                <button onClick={() => attendance()} title={live.labels.join(", ")}>
                  {live.labels.join(", ")}
                  {live.anonymous ? " + " + live.anonymous : ""}
                </button>
              ) : live.total ? (
                admin ? (
                  live.anonymous + " unidentified"
                ) : null
              ) : (
                "Room empty"
              )
            ) : admin ? (
              "Live count unavailable"
            ) : null}
          </div>
          {admin && inside.live && (!live.available || live.total === 0) && last && (
            <div className="last-seen">Last person detected · {last}</div>
          )}
        </div>
        <LightField
          front={lights?.front}
          back={lights?.back}
          luma={status?.streams?.A?.exposure?.adaptive_exposure_scene_luma}
        />
        <footer className="room-totals">
          <div>
            <Icon name="entry" />
            <b>{day.movement?.entries ?? "—"}</b> {day.movement?.entries === 1 ? "entry" : "entries"}
          </div>
          <div>
            <Icon name="exit" />
            <b>{day.movement?.exits ?? "—"}</b> {day.movement?.exits === 1 ? "exit" : "exits"}
          </div>
        </footer>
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
