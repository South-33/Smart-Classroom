import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, roomControl, setRoomAutomation } from "../api";
import { Switch } from "../components/Controls";
import { number, record, text } from "../lib/data";
import type { UnknownRecord } from "../types";

interface AutomationDraft {
  enabled: boolean;
  empty_minutes: number;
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

const accessModes: Array<{ value: AutomationDraft["access_mode"]; label: string; hint: string }> = [
  { value: "open", label: "Anyone", hint: "Any occupied room keeps power active." },
  { value: "recognized_only", label: "Recognized", hint: "A recognized occupant is required." },
  { value: "hosted_guests", label: "Host + guests", hint: "A recognized host permits the occupied session." },
];

export function RoomPage({ active = true }: { active?: boolean }) {
  const [room, setRoom] = useState<UnknownRecord | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [working, setWorking] = useState(false);
  const [acDirty, setAcDirty] = useState(false);
  const [automationDirty, setAutomationDirty] = useState(false);
  const [acDraft, setAcDraft] = useState<AcDraft>({ power: false, temperature: 23, mode: "cool", fan: "auto" });
  const [automationDraft, setAutomationDraft] = useState<AutomationDraft>({
    enabled: false,
    empty_minutes: 15,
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
  const [lightOverrides, setLightOverrides] = useState<Partial<Record<"front" | "back", boolean>>>({});
  const lightRequestId = useRef<Record<"front" | "back", number>>({ front: 0, back: 0 });
  const lightOverrideTimers = useRef<Partial<Record<"front" | "back", number>>>({});

  const refresh = useCallback(async () => {
    try {
      const next = await apiGet<UnknownRecord>("/api/v1/room");
      setRoom(next);
      setError(null);
      const ac = record(next.ac);
      if (!acDirty) {
        setAcDraft({ power: Boolean(ac.power), temperature: number(ac.temperature, 23), mode: text(ac.mode, "cool"), fan: text(ac.fan, "auto") });
      }
      const policy = record(record(next.automation).policy);
      if (!automationDirty) {
        const setup = record(policy.arrival_setup);
        setAutomationDraft({
          enabled: Boolean(policy.enabled),
          empty_minutes: number(policy.empty_minutes, 15),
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
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  }, [acDirty, automationDirty]);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), active ? 5000 : 15000);
    return () => window.clearInterval(timer);
  }, [active, refresh]);

  const lights = record(room?.lights);
  const lightsOnline = room == null ? false : room.lights_online !== false;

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
  const remaining = typeof automation.empty_seconds_remaining === "number" ? automation.empty_seconds_remaining : null;
  const runtimeLine = useMemo(() => {
    if (!automationDraft.enabled) return "Automation off";
    if (remaining != null && runtimeState.toLowerCase().includes("countdown")) {
      return `${Math.floor(remaining / 60)}:${Math.floor(remaining % 60).toString().padStart(2, "0")} to power off`;
    }
    return runtimeState;
  }, [automationDraft.enabled, remaining, runtimeState]);

  async function toggleLight(load: "front" | "back", state: boolean) {
    if (!room) return;
    const requestId = ++lightRequestId.current[load];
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
    }
  }

  async function applyAc() {
    setWorking(true);
    try {
      await roomControl({ target: "ac", ...acDraft });
      setAcDirty(false);
      setError(null);
      window.setTimeout(() => void refresh(), 1500);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  async function saveAutomation() {
    setWorking(true);
    try {
      const nextAutomation = await setRoomAutomation(automationDraft);
      setAutomationDirty(false);
      setError(null);
      setRoom((current) => current ? { ...current, automation: nextAutomation } : current);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setWorking(false);
    }
  }

  return (
    <div className="page room-page compact-page">
      <div className="room-runtime-bar">
        <div><strong>{insideTotal}</strong><span>inside</span></div>
        <div><strong>{named}</strong><span>recognized</span></div>
        <div className="room-runtime-state"><span className={`status-dot ${automationDraft.enabled ? "good" : "idle"}`} /><strong>{runtimeLine}</strong></div>
      </div>
      {error && <div className="inline-error">{error}</div>}
      {!error && automationError && <div className="inline-error">Automation: {automationError}</div>}

      <section className="room-block">
        <div className="compact-section-title">Lights</div>
        {room && !lightsOnline && (
          <div className="inline-error">Light gateway offline — front/back lights cannot be controlled from SmartCampus. Check GW006 power, cable, and network. AC control remains available separately.</div>
        )}
        <div className="light-buttons">
          {(["front", "back"] as const).map((load) => {
            const on = lightOverrides[load] ?? Boolean(lights[load]);
            return (
              <button
                key={load}
                className={`light-button ${on ? "on" : "off"}`}
                onClick={() => void toggleLight(load, !on)}
                disabled={!room || !lightsOnline}
                title={!lightsOnline ? "GW006 light gateway is offline" : undefined}
              >
                <span>{load === "front" ? "Front" : "Back"}</span>
                <strong>{on ? "ON" : "OFF"}</strong>
              </button>
            );
          })}
        </div>
      </section>

      <section className="room-block">
        <div className="compact-section-title">Air conditioner</div>
        <div className="room-ac-state-note">One IR command controls both ACs together. The state shown is only the last SmartCampus/Tuya command — the physical ACs do not report their real state back.</div>
        <div className="ac-control-panel" title="IR state is the last reported or accepted command; the air conditioner has no physical feedback channel.">
          <button
            className={`ac-power-button ${acDraft.power ? "on" : ""}`}
            onClick={() => { setAcDraft((value) => ({ ...value, power: !value.power })); setAcDirty(true); }}
            disabled={!room || working}
          >
            <span>Power</span><strong>{acDraft.power ? "ON" : "OFF"}</strong>
          </button>
          <div className="ac-temp-control">
            <button onClick={() => { setAcDraft((value) => ({ ...value, temperature: Math.max(16, value.temperature - 1) })); setAcDirty(true); }}>-</button>
            <strong>{acDraft.temperature} C</strong>
            <button onClick={() => { setAcDraft((value) => ({ ...value, temperature: Math.min(30, value.temperature + 1) })); setAcDirty(true); }}>+</button>
          </div>
          <select aria-label="AC mode" value={acDraft.mode} onChange={(event) => { setAcDraft((value) => ({ ...value, mode: event.target.value })); setAcDirty(true); }}>
            {['cool','dry','fan','auto','heat'].map((mode) => <option key={mode} value={mode}>{mode[0].toUpperCase() + mode.slice(1)}</option>)}
          </select>
          <select aria-label="AC fan" value={acDraft.fan} onChange={(event) => { setAcDraft((value) => ({ ...value, fan: event.target.value })); setAcDirty(true); }}>
            {['auto','low','medium','high'].map((fan) => <option key={fan} value={fan}>{fan[0].toUpperCase() + fan.slice(1)}</option>)}
          </select>
          <button className="primary-button" onClick={() => void applyAc()} disabled={!acDirty || working || !room}>{working ? "Applying..." : "Apply"}</button>
        </div>
      </section>

      <section className="room-block automation-block">
        <div className="automation-head">
          <div className="compact-section-title">Automation</div>
          <Switch checked={automationDraft.enabled} onChange={(enabled) => { setAutomationDraft((value) => ({ ...value, enabled })); setAutomationDirty(true); }} disabled={!room || working} label={automationDraft.enabled ? "On" : "Off"} />
        </div>
        <div className="automation-rule-grid">
          <div className="automation-rule">
            <span className="automation-rule-label">Who activates the room</span>
            <div className="access-mode-buttons">
              {accessModes.map((mode) => (
                <button key={mode.value} title={mode.hint} className={automationDraft.access_mode === mode.value ? "selected" : ""} onClick={() => { setAutomationDraft((value) => ({ ...value, access_mode: mode.value })); setAutomationDirty(true); }}>
                  {mode.label}
                </button>
              ))}
            </div>
          </div>

          <div className="automation-rule">
            <span className="automation-rule-label">When they arrive</span>
            <div className="arrival-action-buttons">
              {([
                ["nothing", "Do nothing"],
                ["restore", "Restore last lights"],
                ["preset", "Use fixed setup"],
              ] as const).map(([value, label]) => (
                <button key={value} className={automationDraft.arrival_action === value ? "selected" : ""} onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_action: value })); setAutomationDirty(true); }}>
                  {label}
                </button>
              ))}
            </div>
            <div className="automation-rule-note">Restore uses confirmed light state only. AC is one-way IR; use a fixed setup if you want automation to send an AC configuration when someone arrives.</div>

            {automationDraft.arrival_action === "preset" && (
              <div className="arrival-preset">
                <button className={`preset-toggle ${automationDraft.arrival_setup.front_light ? "on" : ""}`} onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, front_light: !draft.arrival_setup.front_light } })); setAutomationDirty(true); }}>
                  <span>Front light</span><strong>{automationDraft.arrival_setup.front_light ? "ON" : "OFF"}</strong>
                </button>
                <button className={`preset-toggle ${automationDraft.arrival_setup.back_light ? "on" : ""}`} onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, back_light: !draft.arrival_setup.back_light } })); setAutomationDirty(true); }}>
                  <span>Back light</span><strong>{automationDraft.arrival_setup.back_light ? "ON" : "OFF"}</strong>
                </button>
                <button className={`preset-toggle ${automationDraft.arrival_setup.ac_power ? "on" : ""}`} onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, ac_power: !draft.arrival_setup.ac_power } })); setAutomationDirty(true); }}>
                  <span>AC</span><strong>{automationDraft.arrival_setup.ac_power ? "ON" : "OFF"}</strong>
                </button>
                <div className="preset-temperature">
                  <button onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, ac_temperature: Math.max(16, draft.arrival_setup.ac_temperature - 1) } })); setAutomationDirty(true); }}>-</button>
                  <strong>{automationDraft.arrival_setup.ac_temperature} C</strong>
                  <button onClick={() => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, ac_temperature: Math.min(30, draft.arrival_setup.ac_temperature + 1) } })); setAutomationDirty(true); }}>+</button>
                </div>
                <select aria-label="Arrival AC mode" value={automationDraft.arrival_setup.ac_mode} onChange={(event) => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, ac_mode: event.target.value } })); setAutomationDirty(true); }}>
                  {['cool','dry','fan','auto','heat'].map((mode) => <option key={mode} value={mode}>{mode[0].toUpperCase() + mode.slice(1)}</option>)}
                </select>
                <select aria-label="Arrival AC fan" value={automationDraft.arrival_setup.ac_fan} onChange={(event) => { setAutomationDraft((draft) => ({ ...draft, arrival_setup: { ...draft.arrival_setup, ac_fan: event.target.value } })); setAutomationDirty(true); }}>
                  {['auto','low','medium','high'].map((fan) => <option key={fan} value={fan}>{fan[0].toUpperCase() + fan.slice(1)}</option>)}
                </select>
              </div>
            )}
          </div>

          <div className="automation-rule automation-leave-rule">
            <span className="automation-rule-label">When nobody eligible remains</span>
            <div className="leave-rule-line">
              <span>After</span>
              <select value={automationDraft.empty_minutes} onChange={(event) => { setAutomationDraft((value) => ({ ...value, empty_minutes: Number(event.target.value) })); setAutomationDirty(true); }}>
                <option value={0}>3 sec test</option>
                {[1, 5, 10, 15, 20, 30, 45, 60, 90, 120].map((minutes) => <option key={minutes} value={minutes}>{minutes} min</option>)}
              </select>
              <span>remember the current light state, then switch the lights and AC off.</span>
            </div>
          </div>

          <div className="automation-save-row">
            <span>{automationDirty ? "Unsaved changes" : ""}</span>
            <button className="primary-button" onClick={() => void saveAutomation()} disabled={!automationDirty || working || !room}>{working ? "Saving..." : "Save automation"}</button>
          </div>
        </div>
      </section>
    </div>
  );
}
