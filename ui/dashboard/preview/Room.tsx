import { useState } from "react";
import { apiGet, roomControl, setDoorAccess, setRoomAutomation } from "../src/api";
import { Switch } from "../src/components/Controls";
import { IDENTITY_ROLES, identityRoleGroupLabels } from "../src/lib/identityRoles";
import { useRemoteQuery } from "../src/lib/useRemoteQuery";
import { Icon, message } from "./common";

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
  door?: { hardware_configured?: boolean; unlocked?: boolean; error?: string; policy?: Access; reason?: string };
  automation?: { state?: string; policy?: Rules; error?: string };
}
const readRoom = () => apiGet<RoomReading>("/api/v1/room");
export function useRoom(active: boolean) {
  return useRemoteQuery("room", readRoom, { active, intervalMs: 5000 });
}
export type RoomQuery = ReturnType<typeof useRoom>;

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
  [0, 1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((n) => [n, n ? n + " min" : "Immediately"]),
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

export function Room({ room, notify }: { room: RoomQuery; notify: (s: string) => void }) {
  const [air, editAir] = useState<Air>();
  const [access, editAccess] = useState<Access>();
  const [rules, editRules] = useState<Rules>();
  const [busy, setBusy] = useState(false);
  const { data, error } = room;
  const ac = air ?? data?.ac;
  const door = data?.door;
  const policy = access ?? door?.policy;
  const auto = rules ?? data?.automation?.policy;
  const offline = data?.ac_online === false;
  const unavailable = offline || !!data?.ac_error || !data?.ac;
  async function apply(write: () => Promise<unknown>, reset?: () => void) {
    if (busy || error) return;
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
  function override(unlock: boolean) {
    if (unlock && !window.confirm("Manually unlock the classroom door?")) return;
    void apply(() => setDoorAccess({ manual_unlocked: unlock }));
  }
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
      <div className="settings-grid">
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
        <fieldset disabled={busy || !!error || !policy}>
          <h2>
            <Icon name="lock" size={21} />
            Door access
          </h2>
          {door?.error && <p role="alert">{door.error}</p>}
          {policy && (
            <>
              <div className="setting">
                {door?.hardware_configured && !door.error && door.unlocked != null
                  ? door.unlocked
                    ? "Unlocked"
                    : "Locked"
                  : "State unknown"}
                <div className="seg">
                  <button disabled={!door?.hardware_configured} onClick={() => override(false)}>
                    Lock
                  </button>
                  <button disabled={!door?.hardware_configured} onClick={() => override(true)}>
                    Unlock
                  </button>
                </div>
              </div>
              <div className="setting">
                Automatic access
                <Switch
                  ariaLabel="Automatic access"
                  checked={policy.enabled}
                  onChange={(enabled) => editAccess({ ...policy, enabled })}
                />
              </div>
              {policy.enabled && (
                <>
                  <p>
                    {policy.allowed_roles.length ? "Allow entry for" : "No roles selected. Everyone can enter."}
                  </p>
                  <div className="role-options">
                    {IDENTITY_ROLES.map((role) => {
                      const selected = policy.allowed_roles.includes(role);
                      return (
                        <button
                          key={role}
                          aria-pressed={selected}
                          onClick={() =>
                            editAccess({
                              ...policy,
                              allowed_roles: selected
                                ? policy.allowed_roles.filter((v) => v !== role)
                                : [...policy.allowed_roles, role],
                            })
                          }
                        >
                          {identityRoleGroupLabels[role]}
                        </button>
                      );
                    })}
                  </div>
                  {!!policy.allowed_roles.length && (
                    <Options
                      label="Relock after"
                      value={String(policy.relock_seconds)}
                      choices={{
                        1: "1 second",
                        5: "5 seconds",
                        10: "10 seconds",
                        30: "30 seconds",
                        60: "1 minute",
                        300: "5 minutes",
                      }}
                      onChange={(v) => editAccess({ ...policy, relock_seconds: Number(v) })}
                    />
                  )}
                </>
              )}
              {access && <Save reset={() => editAccess(undefined)} save={saveAccess} />}
            </>
          )}
        </fieldset>
        <fieldset className="rules" disabled={busy || !!error || !auto}>
          <h2>
            Automation
            {auto && (
              <Switch
                checked={auto.enabled}
                label={auto.enabled ? "On" : "Off"}
                ariaLabel="Automation"
                onChange={(enabled) => editRules({ ...auto, enabled })}
              />
            )}
          </h2>
          {data?.automation?.error && <p role="alert">{data.automation.error}</p>}
          {auto && (
            <>
              <h3>On arrival</h3>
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
                <p>
                  Front {auto.arrival_setup.front_light ? "on" : "off"} · Back{" "}
                  {auto.arrival_setup.back_light ? "on" : "off"} · AC{" "}
                  {auto.arrival_setup.ac_power ? auto.arrival_setup.ac_temperature + "°C" : "off"}
                </p>
              )}
              <h3>When the room empties</h3>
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
                auto.enabled && <p>{data?.automation?.state}</p>
              )}
            </>
          )}
        </fieldset>
      </div>
    </div>
  );
}
