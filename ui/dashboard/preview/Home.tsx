import { useEffect, useState } from "react";
import { roomControl } from "../src/api";
import { text } from "../src/lib/data";
import { storage } from "./Health";
import { liveRoomPresence } from "../src/lib/presence";
import type { RoomQuery } from "./Room";
import { cameraState, clock, dateline, Icon, message, reading, type Page, type Status } from "./common";
import type { useDay } from "./Attendance";

function Digits({ value }: { value: string }) {
  return (
    <>
      {[...value].map((v, i) =>
        v === ":" ? (
          <span key={i}>:</span>
        ) : (
          <span key={i} className="digit">
            <span key={v}>{v}</span>
          </span>
        ),
      )}
    </>
  );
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
  attendance: (unknown: boolean) => void;
  notify: (s: string) => void;
}) {
  const current = room.error ? undefined : room.data;
  const lights = current?.lights_error ? undefined : current?.lights;
  const ac = current?.ac_error || current?.ac_online === false ? undefined : current?.ac;
  const door = current?.door;
  const live = liveRoomPresence(status);
  const now = new Date();
  const rec = status?.recorder;
  const { available, pressure } = storage(status);
  const problem = !!rec?.last_error || rec?.health_allowed === false || pressure;
  const mode = text(rec?.mode);
  const writing = mode === "event" || mode === "background";
  const inside = cameraState(status, "A");
  return (
    <div className="home">
      <div className="room-overview">
        <div className="overview">
          <div className="date">{dateline.format(now)}</div>
          <h1 aria-label={clock.format(now)}>
            <Digits value={clock.format(now).slice(0, 5)} />
            <small>
              <Digits value={clock.format(now).slice(5)} />
            </small>
          </h1>
        </div>
        {admin ? (
          <div className="facts">
            <div>
              <Icon name="people" />
              {live.available ? live.total + " inside" : inside.dark ? "Too dark to count" : "Count unavailable"}
            </div>
            <button onClick={() => go("room")}>
              <Icon name="lock" />
              {door?.hardware_configured && !door.error && typeof door.unlocked === "boolean"
                ? door.unlocked
                  ? "Door unlocked"
                  : "Door locked"
                : "Door state unknown"}
            </button>
          </div>
        ) : (
          <div className="facts">
            <div>
              <Icon name="entry" />
              {day.movement?.entries ?? "—"} entries today
            </div>
            <div>
              <Icon name="exit" />
              {day.movement?.exits ?? "—"} exits today
            </div>
          </div>
        )}
      </div>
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
      <div className="summaries">
        <section>
          <button className="jump" onClick={() => attendance(false)}>
            Attendance today
            <span className="metric">
              {day.count ?? "—"}
              <small>/ {status ? day.students.size : "—"}</small>
              <span>students</span>
            </span>
          </button>
          <div className="line">
            Entries / exits
            <b>
              {day.movement?.entries ?? "—"} / {day.movement?.exits ?? "—"}
            </b>
          </div>
          <button className="line" onClick={() => attendance(true)}>
            Unnamed crossings<b>{day.crossings?.length ?? "—"}</b>
          </button>
        </section>
        <section>
          <button className="jump" onClick={() => go("recordings")}>
            Recording
            <span className="metric">
              <i className={problem ? "warn" : writing ? "ok" : ""} />
              {problem ? "Check" : writing ? "Active" : mode === "idle" ? "Idle" : "—"}
            </span>
          </button>
          <div className="line">
            Capture rate<b>{reading(rec?.effective_fps, " FPS")}</b>
          </div>
          {admin ? (
            <button className="line" onClick={() => go("health")}>
              Available for recording<b>{available == null ? "—" : (available / 2 ** 30).toFixed(1) + " GiB"}</b>
            </button>
          ) : (
            <div className="line">
              Dropped frames<b>{reading(rec?.writer_drops)}</b>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
