import { memo, useMemo } from "react";
import { storage } from "./Health";
import { liveRoomPresence } from "../lib/presence";
import { siteDayValue } from "../lib/siteTime";
import { DoorButton, useRoomCommand, type RoomQuery } from "./Room";
import { cameraState, clock, dateline, Icon, reading, shortDate, type Page, type Status } from "../common";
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
              <rect
                x={-size / 2}
                y={-size / 2}
                width={size}
                height={size}
                rx="1.5"
                fill={lit ? "url(#sunlit)" : "url(#crystal)"}
                stroke={lit ? "#ffecad" : "url(#glass-rim)"}
                strokeWidth="1.35"
              />
            </g>
          </g>
        );
      })}
    </svg>
  );
});

function lastDetection(status: Status, now: Date) {
  // Shared status exposes only the minute. Operator timestamps use the engine's monotonic clock.
  const shared = status?.presence?.last_detected_at;
  if (typeof shared === "number" && Number.isSafeInteger(shared) && shared > 0 && shared * 1000 <= now.getTime())
    return shared;
  const last = status?.streams?.A?.last_person_detected_at_ns;
  const published = status?.published_at_monotonic_ns;
  if (typeof last !== "number" || last <= 0 || typeof published !== "number" || last > published) return;
  const age = typeof status?.age_seconds === "number" ? status.age_seconds : 0;
  return now.getTime() / 1000 - age - (published - last) / 1e9;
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
  const detected = useMemo(() => lastDetection(status, new Date()), [status]);
  function roomDetail() {
    if (!admin && statusIssue) return "Reconnecting…";
    if (admin && !live.available) return !phone && inside.dark ? "Live count unavailable" : "";
    if (showCount && live.total > 0)
      return admin ? [live.labels.join(", "), live.anonymous ? live.anonymous + " unidentified" : ""]
        .filter(Boolean).join(" · ") : "";
    if (!detected || (admin && !inside.live)) return "";
    const when = new Date(detected * 1000);
    const date = siteDayValue(when) === siteDayValue(now) ? "" : shortDate.format(when) + ", ";
    const time = date + clock.format(when).slice(0, 5);
    const label = "Last seen inside · " + time;
    return open ? (
      <button className="sighting" title="Last person seen inside. Door crossings are counted separately."
        aria-label={"Review inside camera at " + time} onClick={() => open({ at: detected })}>
        <Icon name="play" size={14} />{label}
      </button>
    ) : label;
  }
  const detail = roomDetail();
  const door = admin && <DoorButton room={room} {...command} settings={() => go("room")} />;
  const headline = (
    <h1 aria-live={admin ? undefined : "polite"} aria-atomic={admin ? undefined : true}>
      {showCount ? (
        <>
          <strong>{live.total}</strong>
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
    </button>
  );
  const acLabel = ac?.power == null
    ? room.loading ? "Checking air conditioner" : "Air conditioner unavailable"
    : "Air conditioner · Last sent " + (ac.power ? reading(ac.temperature, "°C") : "Off");
  const devices = admin && (
    <div className="devices" role="group" aria-label="Lights and AC">
      {room.lights}
      <button className="device" disabled={ac?.power == null} onClick={() => go("room")}
        title={acLabel} aria-label={acLabel}>
        <Icon name="ac" size={26} />
        <span>AC</span>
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
          {((admin && !inside.dark) || detail || problem) && (
            <div className="phone-summary">
              {admin && !inside.dark && presence}
              {detail && <div className="room-detail">{detail}</div>}
              {fault}
            </div>
          )}
          {devices}
          <section className="recent">
            <header>
              <h2 title={dateline.format(now)}>Today</h2>
              {entries != null && exits != null && (
                <span className="movement-counts">
                  {entries || exits ? <>{entries} in · {exits} out</> : !day.notice && "No crossings yet"}
                </span>
              )}
              {open && (
                <button aria-label="Browse recordings" onClick={() => go("recordings")}>
                  <Icon name="history" size={17} />Recordings
                </button>
              )}
            </header>
            {open && day.activity?.slice(-5).reverse().map((event, index) => {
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
            {day.notice && <p role="status">{day.notice}</p>}
          </section>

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
            {detail && <div className="room-detail" title={typeof detail === "string" ? detail : undefined}>{detail}</div>}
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
