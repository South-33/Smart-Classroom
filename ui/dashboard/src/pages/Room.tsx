import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, roomControl, setDoorAccess, setRoomAutomation } from "../api";
import { Switch } from "../components/Controls";
import { number, record, text } from "../lib/data";
import { startSerialPoll } from "../lib/serialPoll";
import type { UnknownRecord } from "../types";

interface AutomationDraft {
  enabled: boolean;
  empty_minutes: number;
  ac_empty_minutes: number;
  access_mode: "open" | "recognized_only" | "hosted_guests";
  arrival_action: "restore" | "preset" | "nothing";
  arrival_setup: {
    front_light: boolean;
    back_light: boolean;
    ac_power: boolean;
    ac_temperature: number;
    ac_mode: string;
    ac_fan: string;
  };
}

interface AcDraft {
  power: boolean;
  temperature: number;
  mode: string;
  fan: string;
}

type IdentityRole = "student" | "teacher" | "admin" | "cleaner";

interface DoorDraft {
  enabled: boolean;
  allowed_roles: IdentityRole[];
  relock_seconds: number;
}

const roleLabels: Record<IdentityRole, string> = {
  student: "Students",
  teacher: "Teachers",
  admin: "Admins",
  cleaner: "Cleaners",
};

const accessModes: Array<{ value: AutomationDraft["access_mode"]; label: string; hint: string }> = [
  { value: "open", label: "Anyone", hint: "Any occupied room keeps power active." },
  { value: "recognized_only", label: "Recognized", hint: "A recognized occupant activates the room; current presence can bridge a temporary ID loss." },
  { value: "hosted_guests", label: "Host + guests", hint: "A recognized host permits the occupied session." },
];

export function RoomPage({ active = true }: { active?: boolean }) {
  const [room, setRoom] = useState<UnknownRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [acWorking, setAcWorking] = useState(false);
  const [automationWorking, setAutomationWorking] = useState(false);
  const [doorWorking, setDoorWorking] = useState(false);
  const [acDirty, setAcDirty] = useState(false);
  const [automationDirty, setAutomationDirty] = useState(false);
  const [doorDirty, setDoorDirty] = useState(false);
  const [acDraft, setAcDraft] = useState<AcDraft>({ power: false, temperature: 23, mode: "cool", fan: "auto" });
  const [automationDraft, setAutomationDraft] = useState<AutomationDraft>({
    enabled: false,
    empty_minutes: 15,
    ac_empty_minutes: 15,
    access_mode: "open",
    arrival_action: "restore",
    arrival_setup: {
      front_light: true,
      back_light: true,
      ac_power: true,
      ac_temperature: 23,
      ac_mode: "cool",
      ac_fan: "auto",
    },
  });
  const [doorDraft, setDoorDraft] = useState<DoorDraft>({ enabled: false, allowed_roles: [], relock_seconds: 30 });
  const [lightOverrides, setLightOverrides] = useState<Partial<Record<"front" | "back", boolean>>>({});
  const [lightPending, setLightPending] = useState<Partial<Record<"front" | "back", boolean>>>({});
  const lightRequestId = useRef<Record<"front" | "back", number>>({ front: 0, back: 0 });
  const lightOverrideTimers = useRef<Partial<Record<"front" | "back", number>>>({});
  const refreshRequestId = useRef(0);
  const acDirtyRef = useRef(false);
  const automationDirtyRef = useRef(false);
  const doorDirtyRef = useRef(false);

  const markAcDirty = useCallback((dirty: boolean) => {
    acDirtyRef.current = dirty;
    setAcDirty(dirty);
  }, []);

  const markAutomationDirty = useCallback((dirty: boolean) => {
    automationDirtyRef.current = dirty;
    setAutomationDirty(dirty);
  }, []);

  const markDoorDirty = useCallback((dirty: boolean) => {
    doorDirtyRef.current = dirty;
    setDoorDirty(dirty);
  }, []);

  const refresh = useCallback(async () => {
    const requestId = ++refreshRequestId.current;
    try {
      const next = await apiGet<UnknownRecord>("/api/v1/room");
      if (refreshRequestId.current !== requestId) return;
      setRoom(next);
      setError(null);
      const ac = record(next.ac);
      if (!acDirtyRef.current) {
        setAcDraft({ power: Boolean(ac.power), temperature: number(ac.temperature, 23), mode: text(ac.mode, "cool"), fan: text(ac.fan, "auto") });
      }
      const policy = record(record(next.automation).policy);
      if (!automationDirtyRef.current) {
        const setup = record(policy.arrival_setup);
        setAutomationDraft({
          enabled: Boolean(policy.enabled),
          empty_minutes: number(policy.empty_minutes, 15),
          ac_empty_minutes: number(policy.ac_empty_minutes, 15),
          access_mode: text(policy.access_mode, "open") as AutomationDraft["access_mode"],
          arrival_action: text(policy.arrival_action, "restore") as AutomationDraft["arrival_action"],
          arrival_setup: {
            front_light: setup.front_light !== false,
            back_light: setup.back_light !== false,
            ac_power: setup.ac_power !== false,
            ac_temperature: number(setup.ac_temperature, 23),
            ac_mode: text(setup.ac_mode, "cool"),
            ac_fan: text(setup.ac_fan, "auto"),
          },
        });
      }
      const doorPolicy = record(record(next.door).policy);
      if (!doorDirtyRef.current) {
        const allowed = Array.isArray(doorPolicy.allowed_roles)
          ? doorPolicy.allowed_roles.filter((role): role is IdentityRole => typeof role === "string" && role in roleLabels)
          : [];
        setDoorDraft({
          enabled: Boolean(doorPolicy.enabled),
          allowed_roles: allowed,
          relock_seconds: number(doorPolicy.relock_seconds, 30),
        });
      }
    } catch (reason) {
      if (refreshRequestId.current === requestId) {
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    const stop = startSerialPoll(async () => { await refresh(); }, 5000);
    return () => {
      stop();
      refreshRequestId.current += 1;
    };
  }, [active, refresh]);

  const lights = record(room?.lights);
  const lightsOnline = room == null ? false : room.lights_online !== false;
  const roomControlError = text(room?.error);

  useEffect(() => {
    setLightOverrides((current) => {
      let changed = false;
      const next = { ...current };
      for (const load of ["front", "back"] as const) {
        if (next[load] != null && Boolean(lights[load]) === next[load]) {
          const timer = lightOverrideTimers.current[load];
          if (timer != null) window.clearTimeout(timer);
          delete lightOverrideTimers.current[load];
          delete next[load];
          changed = true;
        }
      }
      return changed ? next : current;
    });
  }, [lights.front, lights.back]);

  useEffect(() => () => {
    for (const timer of Object.values(lightOverrideTimers.current)) {
      if (timer != null) window.clearTimeout(timer);
    }
  }, []);
  const automation = record(room?.automation);
  const inside = record(automation.inside);
  const insideTotal = number(inside.total);
  const named = Array.isArray(inside.named) ? inside.named.length : 0;
  const runtimeState = text(automation.state, automationDraft.enabled ? "starting" : "manual");
  const automationError = text(automation.error);
  const door = record(room?.door);
  const doorReason = text(door.reason, doorDraft.enabled ? "locked" : "disabled");
  const doorRemaining = number(door.relock_seconds_remaining);
  const doorUnlocked = Boolean(door.unlocked);
  const doorHardwareConfigured = Boolean(door.hardware_configured);
  const doorError = text(door.error);
  const lightRemaining = typeof automation.light_empty_seconds_remaining === "number" ? automation.light_empty_seconds_remaining : null;
  const acRemaining = typeof automation.ac_empty_seconds_remaining === "number" ? automation.ac_empty_seconds_remaining : null;
  const runtimeLine = useMemo(() => {
    if (!automationDraft.enabled) return "Automation off";
    if (runtimeState.includes("lights off") && acRemaining != null) {
      return `${Math.floor(acRemaining / 60)}:${Math.floor(acRemaining % 60).toString().padStart(2, "0")} to AC off`;
    }
    if (runtimeState.includes("AC off") && lightRemaining != null) {
      return `${Math.floor(lightRemaining / 60)}:${Math.floor(lightRemaining % 60).toString().padStart(2, "0")} to lights off`;
    }
    if (runtimeState.toLowerCase().includes("countdown")) {
      const next = [
        lightRemaining == null ? null : { seconds: lightRemaining, label: "lights off" },
        acRemaining == null ? null : { seconds: acRemaining, label: "AC off" },
      ].filter((value): value is { seconds: number; label: string } => value != null).sort((a, b) => a.seconds - b.seconds)[0];
      if (next) return `${Math.floor(next.seconds / 60)}:${Math.floor(next.seconds % 60).toString().padStart(2, "0")} to ${next.label}`;
    }
    return runtimeState;
  }, [acRemaining, automationDraft.enabled, lightRemaining, runtimeState]);

  async function toggleLight(load: "front" | "back", state: boolean) {
    if (!room || lightPending[load]) return;
    const requestId = ++lightRequestId.current[load];
    setLightPending((current) => ({ ...current, [load]: true }));
    const oldTimer = lightOverrideTimers.current[load];
    if (oldTimer != null) window.clearTimeout(oldTimer);
    delete lightOverrideTimers.current[load];
    setLightOverrides((current) => ({ ...current, [load]: state }));
    try {
      await roomControl({ target: "light", load, state });
      window.setTimeout(() => void refresh(), 3200);
      lightOverrideTimers.current[load] = window.setTimeout(() => {
        if (lightRequestId.current[load] !== requestId) return;
        delete lightOverrideTimers.current[load];
        setLightOverrides((current) => {
          if (current[load] !== state) return current;
          const next = { ...current };
          delete next[load];
          return next;
        });
        void refresh();
      }, 5500);
    } catch (reason) {
      if (lightRequestId.current[load] === requestId) {
        const timer = lightOverrideTimers.current[load];
        if (timer != null) window.clearTimeout(timer);
        delete lightOverrideTimers.current[load];
        setLightOverrides((current) => {
          const next = { ...current };
          delete next[load];
          return next;
        });
        setError(reason instanceof Error ? reason.message : String(reason));
        void refresh();
      }
    } finally {
      if (lightRequestId.current[load] === requestId) {
        setLightPending((current) => ({ ...current, [load]: false }));
      }
    }
  }

  async function applyAc() {
    setAcWorking(true);
    try {
      await roomControl({ target: "ac", ...acDraft });
      markAcDirty(false);
      setError(null);
      window.setTimeout(() => void refresh(), 1500);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setAcWorking(false);
    }
  }

  async function saveAutomation() {
    setAutomationWorking(true);
    try {
      const nextAutomation = await setRoomAutomation(automationDraft);
      markAutomationDirty(false);
      setError(null);
      setRoom((current) => current ? { ...current, automation: nextAutomation } : current);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setAutomationWorking(false);
    }
  }

  async function saveDoor() {
    setDoorWorking(true);
    try {
      const nextDoor = await setDoorAccess(doorDraft);
      markDoorDirty(false);
      setError(null);
      setRoom((current) => current ? { ...current, door: nextDoor } : current);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setDoorWorking(false);
    }
  }

  function toggleDoorRole(role: IdentityRole) {
    setDoorDraft((current) => ({
      ...current,
      allowed_roles: current.allowed_roles.includes(role)
        ? current.allowed_roles.filter((value) => value !== role)
        : [...current.allowed_roles, role],
    }));
    markDoorDirty(true);
  }

  return (
    <div className="page room-page compact-page">
      <div className="room-runtime-bar">
        <div className="room-runtime-stat"><strong>{room ? insideTotal : "…"}</strong> <span>inside</span></div>
        <div className="room-runtime-stat"><strong>{room ? named : "…"}</strong> <span>recognized</span></div>
        <div className="room-runtime-state"><span className={`status-dot ${automationDraft.enabled ? "good" : "idle"}`} /><strong>{room ? runtimeLine : error ? "Room unavailable" : "Connecting to room…"}</strong></div>
      </div>
      {error && <div className="inline-error">{error}</div>}
      {!error && roomControlError && <div className="inline-error">Room controls: {roomControlError}</div>}
      {!error && automationError && <div className="inline-error">Automation: {automationError}</div>}
      {!error && doorError && <div className="inline-error">Door: {doorError}</div>}

      <div className="room-grid">
        {/* Left Column: Environmental Devices */}
        <div className="room-col">
          {/* Section: Lights */}
          <section className="room-card lights-card">
            <div className="room-card-head">
              <h3 className="compact-section-title">Lights</h3>
              <span className={`connection-tag ${lightsOnline ? "online" : "offline"}`}>
                {!room && !error ? "Connecting…" : lightsOnline ? "Gateway online" : "Gateway offline"}
              </span>
            </div>
            {room && !lightsOnline && (
              <div className="inline-error">
                Light gateway offline — front/back lights cannot be controlled. Check GW006 power and network.
              </div>
            )}
            <div className="lights-grid">
              {(["front", "back"] as const).map((load) => {
                const on = lightOverrides[load] ?? Boolean(lights[load]);
                return (
                  <button
                    key={load}
                    type="button"
                    className={`light-tile ${on ? "on" : "off"}`}
                    onClick={() => void toggleLight(load, !on)}
                    disabled={!room || !lightsOnline || Boolean(lightPending[load])}
                    title={!lightsOnline ? "GW006 light gateway is offline" : lightPending[load] ? "Sending command..." : undefined}
                  >
                    <div className="light-tile-info">
                      <span className="light-tile-label">{load === "front" ? "Front Light" : "Back Light"}</span>
                      <strong className="light-tile-state">{on ? "ON" : "OFF"}</strong>
                    </div>
                    <span className="light-tile-bulb" />
                  </button>
                );
              })}
            </div>
          </section>

          {/* Section: Air Conditioner */}
          <section className="room-card ac-card">
            <div className="room-card-head">
              <div className="room-card-title-group">
                <h3 className="compact-section-title">Air Conditioner</h3>
                <span className="subtle-badge" title="One IR command controls both ACs together; state reflects the last sent command.">
                  Dual-unit IR
                </span>
              </div>
              <button
                type="button"
                className={`ac-power-toggle ${acDraft.power ? "on" : ""}`}
                onClick={() => { setAcDraft((value) => ({ ...value, power: !value.power })); markAcDirty(true); }}
                disabled={!room || acWorking}
              >
                <span className="power-indicator-dot" />
                <span>{acDraft.power ? "POWER ON" : "POWER OFF"}</span>
              </button>
            </div>

            <div className="ac-controls-deck">
              <div className="ac-temp-deck">
                <span className="card-sub-label">Temperature</span>
                <div className="ac-stepper">
                  <button
                    type="button"
                    disabled={acWorking}
                    onClick={() => { setAcDraft((value) => ({ ...value, temperature: Math.max(16, value.temperature - 1) })); markAcDirty(true); }}
                    aria-label="Decrease temperature"
                  >
                    −
                  </button>
                  <strong className="ac-temp-display">{acDraft.temperature}°C</strong>
                  <button
                    type="button"
                    disabled={acWorking}
                    onClick={() => { setAcDraft((value) => ({ ...value, temperature: Math.min(30, value.temperature + 1) })); markAcDirty(true); }}
                    aria-label="Increase temperature"
                  >
                    +
                  </button>
                </div>
              </div>

              <div className="ac-actions-row">
                <label className="ac-field">
                  <span className="card-sub-label">Mode</span>
                  <select
                    aria-label="AC mode"
                    disabled={acWorking}
                    value={acDraft.mode}
                    onChange={(event) => { setAcDraft((value) => ({ ...value, mode: event.target.value })); markAcDirty(true); }}
                  >
                    {['cool', 'dry', 'fan', 'auto', 'heat'].map((mode) => (
                      <option key={mode} value={mode}>{mode[0].toUpperCase() + mode.slice(1)}</option>
                    ))}
                  </select>
                </label>

                <label className="ac-field">
                  <span className="card-sub-label">Fan Speed</span>
                  <select
                    aria-label="AC fan"
                    disabled={acWorking}
                    value={acDraft.fan}
                    onChange={(event) => { setAcDraft((value) => ({ ...value, fan: event.target.value })); markAcDirty(true); }}
                  >
                    {['auto', 'low', 'medium', 'high'].map((fan) => (
                      <option key={fan} value={fan}>{fan[0].toUpperCase() + fan.slice(1)}</option>
                    ))}
                  </select>
                </label>

                <div className="ac-apply-col">
                  {acDirty && <span className="unsaved-hint">Unsaved</span>}
                  <button
                    className="primary-button compact-button"
                    onClick={() => void applyAc()}
                    disabled={!acDirty || acWorking || !room}
                  >
                    {acWorking ? "Applying..." : "Apply AC"}
                  </button>
                </div>
              </div>
            </div>
          </section>
        </div>

        {/* Right Column: Automation & Access */}
        <div className="room-col">
          <section className="room-card automation-card">
            <div className="room-card-head">
              <h3 className="compact-section-title">Room Automation</h3>
              <Switch
                checked={automationDraft.enabled}
                onChange={(enabled) => { setAutomationDraft((value) => ({ ...value, enabled })); markAutomationDirty(true); }}
                disabled={!room || automationWorking}
                label={automationDraft.enabled ? "Active" : "Disabled"}
              />
            </div>

            <div className="automation-section">
              <span className="card-sub-label">Who activates the room</span>
              <div className="segmented-group">
                {accessModes.map((mode) => (
                  <button
                    key={mode.value}
                    type="button"
                    disabled={automationWorking}
                    title={mode.hint}
                    className={`segmented-pill ${automationDraft.access_mode === mode.value ? "selected" : ""}`}
                    onClick={() => { setAutomationDraft((value) => ({ ...value, access_mode: mode.value })); markAutomationDirty(true); }}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="automation-section">
              <span className="card-sub-label">When occupants arrive</span>
              <div className="segmented-group">
                {([
                  ["nothing", "Do nothing"],
                  ["restore", "Restore lights"],
                  ["preset", "Fixed preset"],
                ] as const).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    disabled={automationWorking}
                    className={`segmented-pill ${automationDraft.arrival_action === value ? "selected" : ""}`}
                    onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_action: value })); markAutomationDirty(true); }}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {automationDraft.arrival_action === "preset" && (
                <div className="preset-panel">
                  <div className="preset-switches-grid">
                    <button
                      type="button"
                      disabled={automationWorking}
                      className={`preset-chip ${automationDraft.arrival_setup.front_light ? "on" : ""}`}
                      onClick={() => {
                        setAutomationDraft((draft) => ({
                          ...draft,
                          arrival_setup: { ...draft.arrival_setup, front_light: !draft.arrival_setup.front_light },
                        }));
                        markAutomationDirty(true);
                      }}
                    >
                      <span>Front Light</span>
                      <strong>{automationDraft.arrival_setup.front_light ? "ON" : "OFF"}</strong>
                    </button>
                    <button
                      type="button"
                      disabled={automationWorking}
                      className={`preset-chip ${automationDraft.arrival_setup.back_light ? "on" : ""}`}
                      onClick={() => {
                        setAutomationDraft((draft) => ({
                          ...draft,
                          arrival_setup: { ...draft.arrival_setup, back_light: !draft.arrival_setup.back_light },
                        }));
                        markAutomationDirty(true);
                      }}
                    >
                      <span>Back Light</span>
                      <strong>{automationDraft.arrival_setup.back_light ? "ON" : "OFF"}</strong>
                    </button>
                    <button
                      type="button"
                      disabled={automationWorking}
                      className={`preset-chip ${automationDraft.arrival_setup.ac_power ? "on" : ""}`}
                      onClick={() => {
                        setAutomationDraft((draft) => ({
                          ...draft,
                          arrival_setup: { ...draft.arrival_setup, ac_power: !draft.arrival_setup.ac_power },
                        }));
                        markAutomationDirty(true);
                      }}
                    >
                      <span>AC</span>
                      <strong>{automationDraft.arrival_setup.ac_power ? "ON" : "OFF"}</strong>
                    </button>
                  </div>

                  <div className="preset-ac-grid">
                    <div className="preset-stepper">
                      <button
                        type="button"
                        disabled={automationWorking}
                        onClick={() => {
                          setAutomationDraft((draft) => ({
                            ...draft,
                            arrival_setup: { ...draft.arrival_setup, ac_temperature: Math.max(16, draft.arrival_setup.ac_temperature - 1) },
                          }));
                          markAutomationDirty(true);
                        }}
                      >
                        −
                      </button>
                      <strong>{automationDraft.arrival_setup.ac_temperature}°C</strong>
                      <button
                        type="button"
                        disabled={automationWorking}
                        onClick={() => {
                          setAutomationDraft((draft) => ({
                            ...draft,
                            arrival_setup: { ...draft.arrival_setup, ac_temperature: Math.min(30, draft.arrival_setup.ac_temperature + 1) },
                          }));
                          markAutomationDirty(true);
                        }}
                      >
                        +
                      </button>
                    </div>

                    <select
                      aria-label="Arrival AC mode"
                      disabled={automationWorking}
                      value={automationDraft.arrival_setup.ac_mode}
                      onChange={(event) => {
                        setAutomationDraft((draft) => ({
                          ...draft,
                          arrival_setup: { ...draft.arrival_setup, ac_mode: event.target.value },
                        }));
                        markAutomationDirty(true);
                      }}
                    >
                      {['cool', 'dry', 'fan', 'auto', 'heat'].map((mode) => (
                        <option key={mode} value={mode}>{mode[0].toUpperCase() + mode.slice(1)}</option>
                      ))}
                    </select>

                    <select
                      aria-label="Arrival AC fan"
                      disabled={automationWorking}
                      value={automationDraft.arrival_setup.ac_fan}
                      onChange={(event) => {
                        setAutomationDraft((draft) => ({
                          ...draft,
                          arrival_setup: { ...draft.arrival_setup, ac_fan: event.target.value },
                        }));
                        markAutomationDirty(true);
                      }}
                    >
                      {['auto', 'low', 'medium', 'high'].map((fan) => (
                        <option key={fan} value={fan}>{fan[0].toUpperCase() + fan.slice(1)}</option>
                      ))}
                    </select>
                  </div>
                </div>
              )}
            </div>

            <div className="automation-section">
              <div className="vacancy-action-row">
                <label className="vacancy-field">
                  <span className="card-sub-label">Lights off after</span>
                  <select
                    disabled={automationWorking}
                    value={automationDraft.empty_minutes}
                    onChange={(event) => { setAutomationDraft((value) => ({ ...value, empty_minutes: Number(event.target.value) })); markAutomationDirty(true); }}
                  >
                    <option value={0}>3 sec test</option>
                    {[1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((minutes) => (
                      <option key={minutes} value={minutes}>{minutes} min</option>
                    ))}
                  </select>
                </label>
                <label className="vacancy-field">
                  <span className="card-sub-label">AC off after</span>
                  <select
                    disabled={automationWorking}
                    value={automationDraft.ac_empty_minutes}
                    onChange={(event) => { setAutomationDraft((value) => ({ ...value, ac_empty_minutes: Number(event.target.value) })); markAutomationDirty(true); }}
                  >
                    <option value={0}>3 sec test</option>
                    {[1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((minutes) => (
                      <option key={minutes} value={minutes}>{minutes} min</option>
                    ))}
                  </select>
                </label>
                <div className="vacancy-save-field">
                  <span className="card-sub-label save-spacer">&nbsp;</span>
                  <button
                    className="primary-button compact-button vacancy-save-btn"
                    onClick={() => void saveAutomation()}
                    disabled={!automationDirty || automationWorking || !room}
                  >
                    {automationWorking ? "Saving..." : "Save Automation"}
                  </button>
                </div>
              </div>
            </div>
          </section>

          {/* Section: Door & Access */}
          <section className="room-card door-card">
            <div className="room-card-head">
              <div className="room-card-title-group">
                <h3 className="compact-section-title">Door & Access</h3>
                {!doorHardwareConfigured && (
                  <span className="subtle-badge" title="Physical GPIO is not configured yet. Commands operate in logical mode.">
                    GPIO pending
                  </span>
                )}
              </div>
              <Switch
                checked={doorDraft.enabled}
                onChange={(enabled) => { setDoorDraft((value) => ({ ...value, enabled })); markDoorDirty(true); }}
                disabled={!room || doorWorking}
                label={doorDraft.enabled ? "On" : "Off"}
              />
            </div>

            <div className={`door-status-banner ${doorUnlocked ? "unlocked" : "locked"}`}>
              <div className="door-status-main">
                <span className="door-status-indicator" />
                <strong>{doorUnlocked ? "UNLOCKED" : "LOCKED"}</strong>
                <span className="door-status-reason">
                  {doorReason}{doorUnlocked && doorReason === "relock countdown" ? ` (${doorRemaining}s)` : ""}
                </span>
              </div>
            </div>

            <div className="room-card-section">
              <span className="card-sub-label">Allowed from outside</span>
              <div className="door-role-pills">
                {(Object.keys(roleLabels) as IdentityRole[]).map((role) => (
                  <button
                    key={role}
                    type="button"
                    disabled={doorWorking}
                    className={`door-role-pill ${doorDraft.allowed_roles.includes(role) ? "selected" : ""}`}
                    onClick={() => toggleDoorRole(role)}
                  >
                    {roleLabels[role]}
                  </button>
                ))}
              </div>
            </div>

            <div className="door-action-row">
              <div className="door-relock-group">
                <span className="door-relock-label">Auto-relock delay</span>
                <div className="number-stepper">
                  <input
                    type="number"
                    min={1}
                    max={600}
                    value={doorDraft.relock_seconds}
                    disabled={doorWorking}
                    onChange={(event) => { setDoorDraft((value) => ({ ...value, relock_seconds: Number(event.target.value) })); markDoorDirty(true); }}
                  />
                  <span className="unit-label">sec</span>
                </div>
              </div>
              <div className="card-action-group">
                {doorDirty && <span className="unsaved-hint">Unsaved</span>}
                <button
                  className="primary-button compact-button"
                  onClick={() => void saveDoor()}
                  disabled={!doorDirty || doorWorking || !room}
                >
                  {doorWorking ? "Saving..." : "Save Door"}
                </button>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
