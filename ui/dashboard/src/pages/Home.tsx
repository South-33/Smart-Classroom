import { memo, useEffect, useState } from "react";
import { roomControl } from "../api";
import { storage } from "./Health";
import { liveRoomPresence } from "../lib/presence";
import { siteDayValue } from "../lib/siteTime";
import { DoorButton, useRoomCommand, type RoomQuery } from "./Room";
import { cameraState, clock, dateline, Icon, message, reading, RollProgress, shortDate, type Page, type Status } from "../common";
import type { Moment, useDay } from "./Attendance";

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

function sharedDetection(status: Status, now: Date) {
  const at = status?.presence?.last_detected_at;
  if (typeof at !== "number" || !Number.isSafeInteger(at) || at <= 0 || at * 1000 > now.getTime()) return "";
  const when = new Date(at * 1000);
  const date = siteDayValue(when) === siteDayValue(now) ? "at " : shortDate.format(when) + ", ";
  return "Last detected " + date + clock.format(when).slice(0, 5);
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
  statusIssue,
  rosterNotice,
  phone,
  open,
}: {
  phone?: boolean;
  open?: (moment: Moment) => void;
  status: Status;
  admin: boolean;
  room: RoomQuery;
  go: (p: Page) => void;
  day: Pick<ReturnType<typeof useDay>, "movement" | "count" | "students"> & { activity?: Moment[]; notice?: string | null };
  attendance: () => void;
  notify: (s: string) => void;
  statusIssue?: string;
  rosterNotice?: string;
}) {
  const current = room.error ? undefined : room.data;
  const lights = current?.lights_error ? undefined : current?.lights;
  const ac = current?.ac_error || current?.ac_online === false ? undefined : current?.ac;
  const command = useRoomCommand(room, notify);
  const { entries, exits } = day.movement ?? {};
  const live = liveRoomPresence(status);
  const now = new Date();
  const rec = status?.recorder;
  const problem =
    !!rec?.last_error || rec?.health_allowed === false || storage(status).pressure || rec?.mode === "idle";
  const inside = cameraState(status, "A");
  const luma = status?.streams?.A?.exposure?.adaptive_exposure_scene_luma;
  const brightness = typeof luma === "number" ? Math.round(luma / 5) / 51 : 0;
  const total = status?.presence?.total;
  const delayed = status?.presence?.stale === true;
  const showCount = live.available && (admin || (
    inside.live && !inside.dark && !delayed &&
    typeof total === "number" && Number.isSafeInteger(total) && total >= 0
  ));
  function unavailable() {
    if (!admin) {
      if (!status) return statusIssue ?? "Checking room…";
      if (delayed) return "Count delayed";
      if (!inside.live) return "No signal";
    }
    return !phone && inside.dark ? "Low light" : "Count unavailable";
  }
  function roomDetail() {
    if (!admin) {
      if (statusIssue) return "Reconnecting…";
      return showCount && live.total > 0 ? "" : sharedDetection(status, now);
    }
    if (!live.available) return !phone && inside.dark ? "Live count unavailable" : "";
    if (live.total > 0)
      return [live.labels.join(", "), live.anonymous ? live.anonymous + " unidentified" : ""]
        .filter(Boolean)
        .join(" · ");
    const last = lastDetection(status);
    return inside.live && last ? "Last detected " + last : "";
  }
  const detail = roomDetail();
  const door = admin && <DoorButton room={room} {...command} settings={() => go("room")} />;
  const headline = (
    <h1 aria-live={admin ? undefined : "polite"} aria-atomic={admin ? undefined : true}>
      {showCount ? (
        <>
          <strong key={live.total}>{live.total}</strong>
          <span> inside</span>
        </>
      ) : unavailable()}
    </h1>
  );
  const presence = <div className="overview"><Icon name="people" size={19} />{headline}</div>;
  const fault = problem && (
    <button className="fault" onClick={() => go("health")}>
      Check recording
    </button>
  );
  const totals = (
    <>
      <span>
        <Icon name="entry" size={20} />
        <b>{entries ?? "—"}</b> {entries === 1 ? "entry" : "entries"}
      </span>
      <span>
        <Icon name="exit" size={20} />
        <b>{exits ?? "—"}</b> {exits === 1 ? "exit" : "exits"}
      </span>
    </>
  );
  const roll = (
    <button className="roll" onClick={attendance} title="View today’s attendance">
      Attendance
      <b>
        {day.count ?? "—"}
        {!rosterNotice && <span> / {day.students.size}</span>}
      </b>
      <Icon name="down" size={16} />
      {phone && !rosterNotice && <RollProgress count={day.count} total={day.students.size} />}
    </button>
  );
  const devices = admin && (
    <div className="devices">
      {(["front", "back"] as const).map((zone) => (
        <Light key={zone} zone={zone} state={lights?.[zone]} retry={room.retry} notify={notify} />
      ))}
      <button className="device" disabled={ac?.power == null} onClick={() => go("room")}>
        <Icon name="ac" size={23} />
        <span>
          {phone ? "AC" : "Air conditioner"}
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
  );

  return (
    <div className="home">
      {phone ? (
        <>
          <section className="quick-row">
            {admin ? door : presence}
            {roll}
          </section>
          {(admin || detail || problem) && (
            <div className="phone-summary">
              {admin && presence}
              {detail && <div className="room-detail">{detail}</div>}
              {fault}
            </div>
          )}
          <section className="recent">
            <header>
              <h2>Today <time>{shortDate.format(now)}</time></h2>
              {open && (
                <button aria-label="Browse recordings" onClick={() => go("recordings")}>
                  <Icon name="history" size={17} />Recordings<Icon name="down" size={14} />
                </button>
              )}
            </header>
            <div className="today-strip">{totals}</div>
            {open && day.activity?.slice(-3).reverse().map((event, index) => {
              const exit = event.direction === "exit";
              const time = clock.format(event.at * 1000);
              return (
                <button key={event.at + ":" + index} className="crossing" data-direction={event.direction}
                  aria-label={"Review " + (exit ? "exit" : "entry") + " at " + time} onClick={() => open(event)}>
                  <Icon name={exit ? "exit" : "entry"} size={18} />
                  {exit ? "Exit" : "Entry"}
                  <time>{time}</time>
                  <Icon name="play" size={15} />
                </button>
              );
            })}
            {day.notice ? <p role="status">{day.notice}</p> : (
              day.activity?.length === 0 && entries === 0 && exits === 0 && <p>No crossings recorded today.</p>
            )}
          </section>
          {admin && (
            <details className="room-tools" onToggle={({ currentTarget }) => {
              if (currentTarget.open) currentTarget.scrollIntoView({ block: "nearest" });
            }}>
              <summary>Lights &amp; AC<Icon name="down" /></summary>
              {devices}
            </details>
          )}
        </>
      ) : (
        <section className="room-overview">
          <header>
            <div className="date">
              {dateline.format(now)} <time>{clock.format(now).slice(0, 5)}</time>
            </div>
            {door}
          </header>
          <div className="overview">
            {headline}
            {detail && <div className="room-detail" title={detail}>{detail}</div>}
            {fault}
          </div>
          <LightField front={lights?.front} back={lights?.back} brightness={brightness} />
          <footer className="day-totals" aria-label="Today">{totals}{roll}</footer>
        </section>
      )}
      {!phone && (admin ? devices : (
        <div className="devices shared-cams">
          {(["A", "B"] as const).map((id) => {
            const cam = cameraState(status, id);
            return (
              <div key={id} className="device">
                <Icon name="camera" size={22} />
                <span>
                  {id === "A" ? "Inside" : "Outside"}
                  <small>{!status ? statusIssue ?? "Checking…" : id === "A" && delayed ? "Delayed" : cam.label}</small>
                </span>
                <b>{reading(id === "A" && delayed ? null : cam.fps, " FPS")}</b>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}
