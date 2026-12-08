import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, roomControl, setDoorAccess, setRoomAutomation } from "../api";
import { Picker, Switch } from "../components/Controls";
import { number, record, text } from "../lib/data";
import { IDENTITY_ROLES, identityRoleGroupLabels, isIdentityRole, type IdentityRole } from "../lib/identityRoles";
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

interface DoorDraft {
  enabled: boolean;
  allowed_roles: IdentityRole[];
  relock_seconds: number;
}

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
          ? doorPolicy.allowed_roles.filter(isIdentityRole)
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
  const lightsAvailable = room != null && typeof lights.front === "boolean" && typeof lights.back === "boolean";
  const acOnline = room == null ? null : room.ac_online !== false;
  const acError = text(room?.ac_error);
  const lightsError = text(room?.lights_error);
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
      window.setTimeout(() => void refresh(), 3500);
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
      }, 12000);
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

  async function saveAc() {
    setAcWorking(true);
    try {
      const result = await roomControl({ target: "ac", ...acDraft });
      const accepted = record(result.ac);
      const applied: AcDraft = {
        power: accepted.power == null ? acDraft.power : Boolean(accepted.power),
        temperature: number(accepted.temperature, acDraft.temperature),
        mode: text(accepted.mode, acDraft.mode),
        fan: text(accepted.fan, acDraft.fan),
      };
      setAcDraft(applied);
      setRoom((current) => current ? { ...current, ac: applied } : current);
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

  async function setDoorManual(unlocked: boolean) {
    setDoorWorking(true);
    try {
      const nextDoor = await setDoorAccess({ manual_unlocked: unlocked });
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

  const cap = (value: string) => value ? value[0].toUpperCase() + value.slice(1) : "--";
  const delayLabel = (minutes: number) => minutes === 0 ? "test / immediate" : minutes === 1 ? "1 min" : minutes < 60 ? `${minutes} min` : minutes === 60 ? "1 hour" : `${minutes / 60} hours`;
  const lightState = (load: "front" | "back") => lightOverrides[load] ?? Boolean(lights[load]);
  const roomReady = Boolean(room);
  const acDisabled = !roomReady || acWorking || acOnline === false || Boolean(acError);
  const controlUnavailable = Boolean(error || roomControlError);
  const lastAction = text(automation.last_action, runtimeLine);
  const allowedLabel = doorDraft.allowed_roles.length === 0
    ? "Everyone (always unlocked)"
    : doorDraft.allowed_roles.length === IDENTITY_ROLES.length
      ? "All enrolled (excludes unknown)"
      : doorDraft.allowed_roles.map((role) => identityRoleGroupLabels[role]).join(", ");
  const allowedSummary = doorDraft.allowed_roles.length === 0
    ? "Everyone"
    : doorDraft.allowed_roles.length === IDENTITY_ROLES.length
      ? "All enrolled"
      : doorDraft.allowed_roles.length <= 2
        ? doorDraft.allowed_roles.map((role) => identityRoleGroupLabels[role]).join(", ")
        : `${doorDraft.allowed_roles.slice(0, 2).map((role) => identityRoleGroupLabels[role]).join(", ")} +${doorDraft.allowed_roles.length - 2}`;
  const doorStatusNote = doorError
    || (doorUnlocked && doorReason === "relock countdown"
      ? `Relocking in ${doorRemaining}s`
      : doorReason && doorReason !== "disabled" && doorReason !== "locked"
        ? doorReason
        : "");

  return (
    <div className="grid-2 room-view">
      <div className="column">
        <section className="card">
          <header className="card-h">
            <b>Now</b>
            <span className="card-m">
              {controlUnavailable
                ? <span className="is-bad">Control unavailable</span>
                : acError
                  ? <span className="is-bad">AC unavailable</span>
                : acOnline === false
                  ? <span className="is-bad">IR hub offline</span>
                  : "IR remote"}
            </span>
          </header>

          <div className="ac-remote">
            <div className="ac-remote-head">
              <div>
                <b>Air conditioner</b>
                {acOnline === false ? <span>Reconnect IR 5 in Smart Life</span> : null}
              </div>
              <Switch
                checked={acDraft.power}
                label={acDraft.power ? "On" : "Off"}
                ariaLabel="AC power command"
                disabled={acDisabled}
                title="Command sent on Save. IR AC has no physical readback."
                onChange={(power) => { setAcDraft((value) => ({ ...value, power })); markAcDirty(true); }}
              />
            </div>

            <div className="ac-controls">
              <div className="stepper" role="group" aria-label="Temperature">
                <button type="button" disabled={acDisabled} aria-label="Cooler" onClick={() => { setAcDraft((value) => ({ ...value, temperature: Math.max(16, value.temperature - 1) })); markAcDirty(true); }}>−</button>
                <b>{acDraft.temperature}°C</b>
                <button type="button" disabled={acDisabled} aria-label="Warmer" onClick={() => { setAcDraft((value) => ({ ...value, temperature: Math.min(30, value.temperature + 1) })); markAcDirty(true); }}>+</button>
              </div>
              <div className="cycle"><i>Mode</i>
                <Picker
                  ariaLabel="AC mode"
                  value={acDraft.mode}
                  disabled={acDisabled}
                  options={["cool", "dry", "fan", "auto", "heat"].map((mode) => ({ value: mode, label: cap(mode) }))}
                  onChange={(mode) => { setAcDraft((value) => ({ ...value, mode })); markAcDirty(true); }}
                />
              </div>
              <div className="cycle"><i>Fan</i>
                <Picker
                  ariaLabel="AC fan"
                  value={acDraft.fan}
                  disabled={acDisabled}
                  options={["auto", "low", "medium", "high"].map((fan) => ({ value: fan, label: cap(fan) }))}
                  onChange={(fan) => { setAcDraft((value) => ({ ...value, fan })); markAcDirty(true); }}
                />
              </div>
            </div>

            {acDirty || acWorking ? (
              <div className="ac-remote-save">
                <span className="muted">Pending command not sent</span>
                <button className="btn" type="button" onClick={() => void saveAc()} disabled={!acDirty || acDisabled}>{acWorking ? "Saving…" : "Save"}</button>
              </div>
            ) : null}
          </div>

          {acError ? <div className="row row--note is-warn"><span>AC control · {acError}</span></div> : null}

          <div className="room-lights">
            <div className="room-section-label">Lights</div>
            <div className="plan">
            {(["front", "back"] as const).map((load) => {
              const on = lightState(load);
              return (
                <button
                  className={`zone-btn ${on && lightsAvailable ? "is-lit" : ""}`}
                  type="button"
                  key={load}
                  disabled={!roomReady || !lightsAvailable || Boolean(lightPending[load])}
                  aria-pressed={on}
                  onClick={() => void toggleLight(load, !on)}
                >
                  <svg viewBox="0 0 16 16" width="24" height="24" fill="currentColor" aria-hidden="true"><path d="M8 1a5 5 0 0 0-3 9v2h6v-2a5 5 0 0 0-3-9zM6 13h4v1.5H6z" /></svg>
                  <b>{cap(load)}</b>
                  <span>{!lightsAvailable ? "Unknown" : on ? "On" : "Off"}</span>
                </button>
              );
            })}
            </div>
          </div>
          {lightsError ? <div className="row row--note is-warn"><span>Lights · {lightsError}</span></div> : null}
          {error ? <div className="row row--note is-warn"><span>{error}</span></div> : null}
          {!error && roomControlError ? <div className="row row--note is-warn"><span>Room controls · {roomControlError}</span></div> : null}
        </section>

        <section className="card">
          <header className="card-h">
            <b>Door</b>
            <span className="card-m">
              <span className="swap">
                <span className="swap-text" title={doorHardwareConfigured ? "Door GPIO configured" : "Policy saved; physical GPIO is not configured yet."}>{doorHardwareConfigured ? (doorUnlocked ? "Unlocked" : "Locked") : "Logical policy"}</span>
                <button className="btn btn--defer" data-visible={doorDirty ? "true" : "false"} type="button" onClick={() => void saveDoor()} disabled={!doorDirty || doorWorking || !roomReady}>{doorWorking ? "Saving…" : "Save"}</button>
              </span>
            </span>
          </header>
          <div className="row">
            <span className="label">State</span>
            <div className="seg door-seg" role="group" aria-label="Manual door control">
              <button
                type="button"
                aria-pressed={!doorUnlocked}
                disabled={!roomReady || doorWorking}
                onClick={() => void setDoorManual(false)}
              >
                Lock
              </button>
              <button
                type="button"
                aria-pressed={doorUnlocked}
                disabled={!roomReady || doorWorking}
                onClick={() => void setDoorManual(true)}
              >
                Unlock
              </button>
            </div>
          </div>
          <div className="row">
            <span className="label">Auto</span>
            <Switch checked={doorDraft.enabled} label={doorDraft.enabled ? "On" : "Off"} onChange={(enabled) => { setDoorDraft((value) => ({ ...value, enabled })); markDoorDirty(true); }} disabled={!roomReady || doorWorking} />
          </div>
          {doorDraft.enabled ? (
            <>
              <div className="row">
                <span className="label">Open for</span>
                <details className="role-picker role-picker--door">
                  <summary className="pick pick--roles" aria-label="Open for roles" title={allowedLabel}>
                    <span className="door-roles-text">{allowedSummary}</span>
                    <span className="chev" aria-hidden="true">▾</span>
                  </summary>
                  <div className="role-menu">
                    {IDENTITY_ROLES.map((role) => {
                      const selected = doorDraft.allowed_roles.includes(role);
                      return (
                        <button
                          className="opt"
                          type="button"
                          key={role}
                          disabled={doorWorking}
                          aria-selected={selected}
                          onClick={() => toggleDoorRole(role)}
                        >
                          <span>{identityRoleGroupLabels[role]}</span>
                          <span aria-hidden="true">{selected ? "✓" : ""}</span>
                        </button>
                      );
                    })}
                  </div>
                </details>
              </div>
              {doorDraft.allowed_roles.length > 0 ? (
                <div className="row">
                  <span className="label">Relocks after</span>
                  <Picker
                    className="pick--field"
                    ariaLabel="Relock delay"
                    value={doorDraft.relock_seconds}
                    disabled={doorWorking}
                    options={[1, 5, 10, 30, 60, 300].map((seconds) => ({ value: seconds, label: seconds < 60 ? `${seconds} s` : seconds === 60 ? "1 min" : "5 min" }))}
                    onChange={(seconds) => { setDoorDraft((value) => ({ ...value, relock_seconds: seconds })); markDoorDirty(true); }}
                  />
                </div>
              ) : null}
            </>
          ) : null}
          {doorStatusNote ? (
            <div className="row row--note">
              <span className="muted">{doorStatusNote}</span>
            </div>
          ) : null}
        </section>
      </div>

      <section className="card">
        <header className="card-h">
          <b>Rules</b>
          <span className="card-m">
            <span className="swap">
              <span className="swap-text">Automation</span>
              <button className="btn btn--defer" data-visible={automationDirty ? "true" : "false"} type="button" onClick={() => void saveAutomation()} disabled={!automationDirty || automationWorking || !roomReady}>{automationWorking ? "Saving…" : "Save"}</button>
            </span>
            <Switch checked={automationDraft.enabled} ariaLabel="Automation" onChange={(enabled) => { setAutomationDraft((value) => ({ ...value, enabled })); markAutomationDirty(true); }} disabled={!roomReady || automationWorking} />
          </span>
        </header>

        {automationError || (!roomReady && error) ? <div className="row row--note is-warn"><span>{automationError || "Automation unavailable"}</span></div> : null}

        <div className="row row--sentence">
          <span>When <Picker<AutomationDraft["access_mode"]>
            className="pick--inline"
            ariaLabel="Arrival access"
            value={automationDraft.access_mode}
            disabled={automationWorking}
            options={accessModes.map((mode) => ({ value: mode.value as AutomationDraft["access_mode"], label: mode.label.toLowerCase() }))}
            onChange={(accessMode) => { setAutomationDraft((value) => ({ ...value, access_mode: accessMode })); markAutomationDirty(true); }}
          /> arrives</span>
        </div>
        <div className="row row--sentence">
          <span>then <Picker<AutomationDraft["arrival_action"]>
            className="pick--inline"
            ariaLabel="Arrival action"
            value={automationDraft.arrival_action}
            disabled={automationWorking}
            options={[
              { value: "restore", label: "restore the lights" },
              { value: "preset", label: "apply the preset" },
              { value: "nothing", label: "do nothing" },
            ]}
            onChange={(arrivalAction) => { setAutomationDraft((value) => ({ ...value, arrival_action: arrivalAction })); markAutomationDirty(true); }}
          /></span>
        </div>

        {automationDraft.arrival_action === "preset" ? (
          <div className="row row--compact">
            <span className="label">Preset</span>
            <span className="muted">
              {automationDraft.arrival_setup.front_light ? "Front on" : "Front off"} · {automationDraft.arrival_setup.back_light ? "Back on" : "Back off"} · {automationDraft.arrival_setup.ac_power ? `AC ${automationDraft.arrival_setup.ac_temperature}°C ${cap(automationDraft.arrival_setup.ac_mode)}` : "AC off"}
            </span>
          </div>
        ) : null}

        <div className="row row--sentence">
          <span>Lights off <Picker
            className="pick--inline"
            ariaLabel="Lights off delay"
            value={automationDraft.empty_minutes}
            disabled={automationWorking}
            options={[0, 1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((minutes) => ({ value: minutes, label: delayLabel(minutes) }))}
            onChange={(minutes) => { setAutomationDraft((value) => ({ ...value, empty_minutes: minutes })); markAutomationDirty(true); }}
          /> after it empties</span>
        </div>
        <div className="row row--sentence">
          <span>AC off <Picker
            className="pick--inline"
            ariaLabel="AC off delay"
            value={automationDraft.ac_empty_minutes}
            disabled={automationWorking}
            options={[0, 1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((minutes) => ({ value: minutes, label: delayLabel(minutes) }))}
            onChange={(minutes) => { setAutomationDraft((value) => ({ ...value, ac_empty_minutes: minutes })); markAutomationDirty(true); }}
          /> after it empties</span>
        </div>

        <div className="timeline" aria-hidden="true"><div className="timeline-line">
          <b style={{ left: 0 }} />
          <b style={{ left: `${Math.min(100, automationDraft.empty_minutes / 60 * 100)}%` }}><em>Lights off</em></b>
          <b style={{ left: `${Math.min(100, automationDraft.ac_empty_minutes / 60 * 100)}%` }}><em className="is-below">AC off</em></b>
        </div></div>

        <div className="row row--note"><span className="label">Now</span><span className="muted">{room ? `${insideTotal} inside · ${named} recognized · ${runtimeLine}` : "Room state unavailable"}</span></div>
        <div className="row row--note"><span className="label">Last action</span><span className="muted">{lastAction}</span></div>
      </section>
    </div>
  );
}
