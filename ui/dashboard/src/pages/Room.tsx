import { useEffect, useRef, useState } from "react";
import { apiGet, roomControl, setDoorAccess, setRoomAutomation } from "../api";
import { Switch } from "../components/Controls";
import { IDENTITY_ROLES, identityRoleGroupLabels } from "../lib/identityRoles";
import { useRemoteQuery } from "../lib/useRemoteQuery";
import { Icon, message } from "../common";

interface Air {
  power: boolean;
  temperature: number;
  mode: string;
  fan: string;
}
interface Access {
  enabled: boolean;
  allowed_roles: string[];
  relock_seconds: number;
}
interface Rules {
  enabled: boolean;
  empty_minutes: number;
  ac_empty_minutes: number;
  access_mode: string;
  arrival_action: string;
  arrival_setup: { front_light: boolean; back_light: boolean; ac_power: boolean; ac_temperature: number };
}
interface RoomReading {
  lights?: Partial<Record<"front" | "back", boolean>>;
  lights_error?: string;
  ac?: Air;
  ac_error?: string;
  ac_online?: boolean;
  door?: {
    hardware_configured?: boolean;
    unlocked?: boolean;
    error?: string;
    policy?: Access;
    reason?: string;
    relock_seconds_remaining?: number;
  };
  automation?: {
    state?: string;
    light_empty_seconds_remaining?: number;
    ac_empty_seconds_remaining?: number;
    policy?: Rules;
    error?: string;
  };
}
const readRoom = () => apiGet<RoomReading>("/api/v1/room");
type RoomSnapshot = ReturnType<typeof useRemoteQuery<RoomReading>>;
export function useRoom(active: boolean, notify: (s: string) => void) {
  const room = useRemoteQuery("room", readRoom, { active, intervalMs: 5000 });
  // Own commands here so a pending light change follows the operator between Home and Room.
  const front = useLight("front", room, notify);
  const back = useLight("back", room, notify);
  return { ...room, lights: [front, back] };
}
export type RoomQuery = Pick<ReturnType<typeof useRoom>, "data" | "loading" | "error" | "retry" | "lights">;

type Zone = "front" | "back";
function useLight(zone: Zone, room: RoomSnapshot, notify: (s: string) => void) {
  const { loading, retry } = room;
  const state = room.error || room.data?.lights_error ? undefined : room.data?.lights?.[zone];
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
  const label = zone === "front" ? "Front" : "Back";
  const action = target != null ? "Updating…" : state == null ? (loading ? "Checking…" : "Unavailable") : "";
  return (
    <button
      key={zone}
      className="device"
      data-zone={zone}
      aria-label={label + " lights" + (action ? ", " + action : "")}
      title={label + " lights · " + (action || (on ? "On" : "Off"))}
      aria-pressed={on}
      aria-busy={target != null}
      disabled={state == null || target != null}
      onClick={change}
    >
      <Lamp />
      <span>{label}</span>
    </button>
  );
}

function Lamp() {
  return (
    <svg className="lamp" width="28" height="28" viewBox="0 0 32 32" fill="none" stroke="currentColor"
      strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path className="rays" d="M16 2v3M6.5 5.5l2 2M25.5 5.5l-2 2M2.5 15h3M26.5 15h3M5.5 24l2-2M26.5 24l-2-2" />
      <path className="glass" d="M12 23c0-3-3-4.2-3-8a7 7 0 1 1 14 0c0 3.8-3 5-3 8z" />
      <path d="M13 26h6m-5 3h4" />
    </svg>
  );
}

function Options({
  label,
  value,
  choices,
  onChange,
}: {
  label: string;
  value: string;
  choices: Record<string, string>;
  onChange: (v: string) => void;
}) {
  return (
    <label className="setting">
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {Object.entries(choices).map(([key, title]) => (
          <option key={key} value={key}>
            {title}
          </option>
        ))}
      </select>
    </label>
  );
}
const delays = Object.fromEntries(
  [0, 1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((n) => [n, n ? n + " min" : "3 seconds"]),
);
function Save({ reset, save, title = "Save" }: { reset: () => void; save: () => void; title?: string }) {
  return (
    <footer>
      <button className="btn btn--ghost" onClick={reset}>
        Cancel
      </button>
      <button className="btn" onClick={save}>
        {title}
      </button>
    </footer>
  );
}

export function useRoomCommand(room: RoomQuery, notify: (s: string) => void) {
  const [busy, setBusy] = useState(false);
  async function apply(write: () => Promise<unknown>, reset?: () => void) {
    if (busy || room.error) return;
    setBusy(true);
    try {
      await write();
      reset?.();
      room.retry();
      notify("Command accepted");
    } catch (e) {
      notify(message(e));
    } finally {
      setBusy(false);
    }
  }
  return { busy, apply };
}

function doorState(room: RoomQuery) {
  const door = room.error ? undefined : room.data?.door;
  const available = door?.hardware_configured && !door.error && typeof door.unlocked === "boolean";
  const heldOpen = door?.policy?.enabled && !door.policy.allowed_roles.length;
  return { available, heldOpen, unlocked: door?.unlocked, policy: door?.policy };
}

export function DoorButton({
  room,
  busy,
  apply,
  settings,
}: ReturnType<typeof useRoomCommand> & { room: RoomQuery; settings?: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const { available, heldOpen, unlocked, policy } = doorState(room);
  const action = unlocked ? "Lock" : "Unlock";
  const state = room.loading ? "Checking door…" : !available ? "Door unavailable" : unlocked ? "Door unlocked" : "Door locked";
  const icon = available && unlocked ? "unlock" : "lock";
  if (!available || heldOpen || !policy) {
    if (!settings) return null;
    return (
      <button className="door-link" disabled={!available || busy} onClick={settings} title="Door access">
        <Icon name={icon} />
        {state}
      </button>
    );
  }
  // A changed lock or policy must dismiss the old confirmation, never reverse its action.
  const confirmation = JSON.stringify([unlocked, policy.enabled, policy.allowed_roles, policy.relock_seconds]);
  return (
    <>
      <button
        type="button"
        className={settings ? "door-link" : undefined}
        disabled={busy}
        aria-haspopup="dialog"
        title={action + " door"}
        onClick={() => dialog.current?.showModal()}
      >
        <Icon name={settings ? icon : unlocked ? "lock" : "unlock"} />
        {settings ? state : action}
      </button>
      <dialog
        key={confirmation}
        className="door-confirm"
        ref={dialog}
        aria-labelledby="door-question"
        aria-describedby="door-note"
        onClick={(e) => {
          if (e.target === e.currentTarget) dialog.current?.close();
        }}
      >
        <div>
          <h2 id="door-question">
            <Icon name={unlocked ? "lock" : "unlock"} size={22} />
            {action} the door?
          </h2>
          <p id="door-note">
            {unlocked
              ? policy.enabled
                ? "Automatic access will stay on."
                : "The door will stay locked until you unlock it."
              : policy.enabled
                ? `The door relocks ${policy.relock_seconds} s after the last authorized detection.`
                : "The door will stay unlocked until you lock it."}
          </p>
          <div className="door-actions">
            <button className="btn btn--ghost" onClick={() => dialog.current?.close()}>
              Cancel
            </button>
            <button
              className="btn"
              disabled={busy}
              onClick={() => {
                dialog.current?.close();
                void apply(() => setDoorAccess({ manual_unlocked: !unlocked }));
              }}
            >
              {action} door
            </button>
          </div>
        </div>
      </dialog>
    </>
  );
}

export function Room({ room, notify }: { room: RoomQuery; notify: (s: string) => void }) {
  const [air, editAir] = useState<Air>();
  const [access, editAccess] = useState<Access>();
  const [rules, editRules] = useState<Rules>();
  const { busy, apply } = useRoomCommand(room, notify);
  const { data, error } = room;
  const ac = air ?? data?.ac;
  const door = data?.door;
  const policy = access ?? door?.policy;
  const auto = rules ?? data?.automation?.policy;
  const { available, heldOpen } = doorState(room);
  const paused = data?.automation?.state?.includes("paused");
  const offline = data?.ac_online === false;
  const unavailable = offline || !!data?.ac_error || !data?.ac;
  function saveAccess() {
    if (!access) return;
    if (access.enabled && !access.allowed_roles.length && !window.confirm("Leave the door unlocked for everyone?"))
      return;
    void apply(
      () => setDoorAccess(access),
      () => editAccess(undefined),
    );
  }
  return (
    <div className="sheet room-settings">
      {error && <p role="alert">{error}</p>}
      <div className="devices room-lights" role="group" aria-label="Lights">{room.lights}</div>
      <div className="settings-grid" aria-busy={room.loading}>
        <div className="room-column">
          <fieldset disabled={busy || !!error || !policy}>
            <h2>
              <Icon name={door?.unlocked ? "unlock" : "lock"} size={21} />
              Door access
            </h2>
            {door?.error && <p role="alert">{door.error}</p>}
            {policy && (
              <>
                <div className="lock-state" data-available={!!available}>
                  <div>
                    <b>{!available ? "Unavailable" : door?.unlocked ? "Unlocked" : "Locked"}</b>
                    {heldOpen ? (
                      <small>Open to everyone</small>
                    ) : door?.unlocked && door.relock_seconds_remaining && door.relock_seconds_remaining > 0 ? (
                      <small>Relocks in {Math.ceil(door.relock_seconds_remaining)} s</small>
                    ) : null}
                  </div>
                  <DoorButton room={room} busy={busy} apply={apply} />
                </div>
                <div className="setting">
                  <b>Automatic access</b>
                  <Switch
                    ariaLabel="Automatic access"
                    checked={policy.enabled}
                    onChange={(enabled) => editAccess({ ...policy, enabled })}
                  />
                </div>
                {policy.enabled && (
                  <>
                    <div className="role-options" role="group" aria-label="Who can enter">
                      <button
                        aria-pressed={!policy.allowed_roles.length}
                        onClick={() => editAccess({ ...policy, allowed_roles: [] })}
                      >
                        Everyone
                      </button>
                      {IDENTITY_ROLES.map((role) => {
                        const selected = policy.allowed_roles.includes(role);
                        return (
                          <button
                            key={role}
                            aria-pressed={selected}
                            onClick={() => {
                              if (selected && policy.allowed_roles.length === 1) {
                                notify("Choose Everyone to leave the door unlocked.");
                                return;
                              }
                              editAccess({
                                ...policy,
                                allowed_roles: selected
                                  ? policy.allowed_roles.filter((v) => v !== role)
                                  : [...policy.allowed_roles, role],
                              });
                            }}
                          >
                            {identityRoleGroupLabels[role]}
                          </button>
                        );
                      })}
                    </div>
                    {!policy.allowed_roles.length ? (
                      <p className="open-warning">
                        <Icon name="unlock" />
                        Door stays unlocked for everyone
                      </p>
                    ) : (
                      <Options
                        label="Relock after"
                        value={String(policy.relock_seconds)}
                        choices={Object.fromEntries(
                          [1, 5, 10, 30, 60, 300, policy.relock_seconds].map((seconds) => {
                            const unit = seconds % 60 === 0 ? "minute" : "second";
                            const n = unit === "minute" ? seconds / 60 : seconds;
                            return [seconds, n + " " + unit + (n === 1 ? "" : "s")];
                          }),
                        )}
                        onChange={(v) => editAccess({ ...policy, relock_seconds: Number(v) })}
                      />
                    )}
                  </>
                )}
                {access && <Save title="Save access" reset={() => editAccess(undefined)} save={saveAccess} />}
              </>
            )}
          </fieldset>
          <fieldset disabled={busy || !!error || unavailable}>
            <h2>
              <Icon name="ac" size={22} />
              Air conditioner
            </h2>
            {unavailable && (
              <p className="notice" title={data?.ac_error}>
                {room.loading
                  ? "Checking the remote…"
                  : offline
                    ? "IR hub offline"
                    : data?.ac_error?.includes("1106")
                      ? "Remote unavailable. Tuya denied access."
                      : "AC remote unavailable."}
              </p>
            )}
            {ac && !unavailable && (
              <>
                <div className="setting">
                  <span>{air ? "Pending command" : "Last IR command"}</span>
                  <Switch
                    checked={ac.power}
                    label={ac.power ? "On" : "Off"}
                    ariaLabel="AC power"
                    onChange={(power) => editAir({ ...ac, power })}
                  />
                </div>
                <div className="temperature">
                  <button
                    aria-label="Cooler"
                    disabled={ac.temperature <= 16}
                    onClick={() => editAir({ ...ac, temperature: ac.temperature - 1 })}
                  >
                    −
                  </button>
                  <b>{ac.temperature}°C</b>
                  <button
                    aria-label="Warmer"
                    disabled={ac.temperature >= 30}
                    onClick={() => editAir({ ...ac, temperature: ac.temperature + 1 })}
                  >
                    +
                  </button>
                </div>
                <Options
                  label="Mode"
                  value={ac.mode}
                  choices={{ cool: "Cool", dry: "Dry", fan: "Fan", auto: "Auto", heat: "Heat" }}
                  onChange={(mode) => editAir({ ...ac, mode })}
                />
                <Options
                  label="Fan"
                  value={ac.fan}
                  choices={{ auto: "Auto", low: "Low", medium: "Medium", high: "High" }}
                  onChange={(fan) => editAir({ ...ac, fan })}
                />
                {air && (
                  <Save
                    title="Send command"
                    reset={() => editAir(undefined)}
                    save={() =>
                      apply(
                        () =>
                          roomControl({
                            target: "ac",
                            power: air.power,
                            mode: air.mode,
                            temperature: air.temperature,
                            fan: air.fan,
                          }),
                        () => editAir(undefined),
                      )
                    }
                  />
                )}
              </>
            )}
          </fieldset>
        </div>
        <fieldset className="rules" disabled={busy || !!error || !auto}>
          <h2>
            <Icon name="automation" size={21} />
            Automation
            {auto && (
              <Switch
                checked={auto.enabled}
                label={auto.enabled && paused ? "Paused" : undefined}
                ariaLabel="Automation"
                onChange={(enabled) => editRules({ ...auto, enabled })}
              />
            )}
          </h2>
          {data?.automation?.error && <p role="alert">{data.automation.error}</p>}
          {auto && (
            <>
              <h3>
                <Icon name="entry" />
                On arrival
              </h3>
              <Options
                label="Activate for"
                value={auto.access_mode}
                choices={{
                  open: "Anyone",
                  recognized_only: "Recognized people",
                  hosted_guests: "Host and guests",
                }}
                onChange={(access_mode) => editRules({ ...auto, access_mode })}
              />
              <Options
                label="Action"
                value={auto.arrival_action}
                choices={{ restore: "Restore lights", preset: "Apply preset", nothing: "Do nothing" }}
                onChange={(arrival_action) => editRules({ ...auto, arrival_action })}
              />
              {auto.arrival_action === "preset" && auto.arrival_setup && (
                <div className="preset">
                  {(["front_light", "back_light", "ac_power"] as const).map((key, i) => (
                    <button
                      key={key}
                      aria-pressed={auto.arrival_setup[key]}
                      onClick={() =>
                        editRules({
                          ...auto,
                          arrival_setup: { ...auto.arrival_setup, [key]: !auto.arrival_setup[key] },
                        })
                      }
                    >
                      {key === "ac_power" ? <Icon name="ac" size={25} /> : <Lamp />}
                      {["Front", "Back", "AC"][i]}
                    </button>
                  ))}
                  {auto.arrival_setup.ac_power && (
                    <Options
                      label="Temperature"
                      value={String(auto.arrival_setup.ac_temperature)}
                      choices={Object.fromEntries(Array.from({ length: 15 }, (_, i) => [16 + i, 16 + i + "°C"]))}
                      onChange={(v) =>
                        editRules({ ...auto, arrival_setup: { ...auto.arrival_setup, ac_temperature: Number(v) } })
                      }
                    />
                  )}
                </div>
              )}
              <h3>
                <Icon name="exit" />
                After the last eligible person leaves
              </h3>
              <Options
                label="Lights off"
                value={String(auto.empty_minutes)}
                choices={delays}
                onChange={(v) => editRules({ ...auto, empty_minutes: Number(v) })}
              />
              <Options
                label="AC off"
                value={String(auto.ac_empty_minutes)}
                choices={delays}
                onChange={(v) => editRules({ ...auto, ac_empty_minutes: Number(v) })}
              />
              {rules ? (
                <Save
                  reset={() => editRules(undefined)}
                  save={() =>
                    apply(
                      () => setRoomAutomation(rules),
                      () => editRules(undefined),
                    )
                  }
                />
              ) : (
                auto.enabled && <p>{paused ? "Waiting for a reliable inside count" : data?.automation?.state}</p>
              )}
            </>
          )}
        </fieldset>
      </div>
    </div>
  );
}
