import { useEffect, useMemo, useRef, useState } from "react";
import { sendControl } from "../api";
import { Picker, Switch } from "../components/Controls";
import { fmt, number, record, text } from "../lib/data";
import type { CameraControl, SmartCampusStatus } from "../types";

type Slot = "A" | "B";
type ControlGroup = "Exposure" | "Image" | "Lens" | "Other";

function cameraError(error: unknown, live = false) {
  const raw = error instanceof Error ? error.message : String(error);
  const lower = raw.toLowerCase();
  if (lower.includes("no such file or directory") || lower.includes("control channel is reconnecting")) {
    return live
      ? { title: "Settings reconnecting", detail: "Live camera is running. Camera settings are reconnecting automatically.", soft: true }
      : { title: "Camera settings reconnecting", detail: "The engine control channel is starting. Retrying automatically.", soft: true };
  }
  if (lower.includes("not found") || lower.includes("404")) {
    return {
      title: "Camera settings unavailable",
      detail: "The connected SmartCampus bridge does not expose camera controls. Live video can still work; update or restart the remote service. Retrying automatically.",
    };
  }
  if (lower.includes("401") || lower.includes("unauthorized") || lower.includes("forbidden")) {
    return { title: "Camera settings blocked", detail: "The Jetson rejected this dashboard connection. Check the remote token. Retrying automatically." };
  }
  if (lower.includes("timed out") || lower.includes("connection") || lower.includes("request")) {
    return { title: "Jetson unavailable", detail: "Camera settings could not be reached. Live status will recover automatically when the connection returns." };
  }
  return { title: "Camera settings failed", detail: `${raw}. Retrying automatically.` };
}

function cameraActionError(action: string, error: unknown) {
  const state = cameraError(error);
  if (state.soft || state.title === "Camera settings unavailable" || state.title === "Jetson unavailable" || state.title === "Camera settings blocked") {
    return state;
  }
  return { title: `${action} failed`, detail: state.detail.replace(/\. Retrying automatically\.$/, ".") };
}

function groupFor(name: string): ControlGroup {
  const value = name.toLowerCase();
  if (["exposure", "gain", "backlight", "auto_exposure"].some((part) => value.includes(part))) return "Exposure";
  if (["brightness", "contrast", "saturation", "sharpness", "gamma", "white_balance", "hue"].some((part) => value.includes(part))) return "Image";
  if (["focus", "zoom", "pan", "tilt"].some((part) => value.includes(part))) return "Lens";
  return "Other";
}

function inputValue(control: CameraControl, value: unknown, onChange: (value: unknown) => void) {
  const disabled = Boolean(control.inactive || control.read_only);
  if (control.type === "bool") return <Switch checked={Boolean(value)} onChange={onChange} disabled={disabled} />;
  if (control.type === "menu" || control.type === "integer_menu") {
    const options = (control.options ?? []).map((option) => ({
      value: String(option.value),
      label: option.label ?? String(option.value),
    }));
    return (
      <Picker
        className="pick--field"
        value={String(value ?? "")}
        options={options}
        disabled={disabled}
        ariaLabel={control.label ?? control.name}
        onChange={(selectedValue) => {
          const selected = control.options?.find((option) => String(option.value) === selectedValue);
          onChange(selected?.value ?? selectedValue);
        }}
      />
    );
  }
  const numeric = typeof value === "number" ? value : Number(value ?? 0);
  const minimum = control.minimum ?? Math.min(0, numeric);
  const maximum = control.maximum ?? Math.max(100, numeric);
  return (
    <div className="range">
      <input
        type="range"
        value={numeric}
        min={minimum}
        max={maximum}
        step={control.step ?? 1}
        disabled={disabled}
        aria-label={control.label ?? control.name}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <input
        className="field"
        inputMode="numeric"
        type="number"
        value={numeric}
        min={minimum}
        max={maximum}
        step={control.step ?? 1}
        disabled={disabled}
        aria-label={`${control.label ?? control.name} value`}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

function CameraControlPanel({ slot, status, active }: { slot: Slot; status: SmartCampusStatus | null; active: boolean }) {
  const [controls, setControls] = useState<CameraControl[]>([]);
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [applied, setApplied] = useState<Record<string, unknown>>({});
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<{ title: string; detail: string; soft?: boolean } | null>(null);
  const [adaptiveOverride, setAdaptiveOverride] = useState<boolean | null>(null);
  const [openGroups, setOpenGroups] = useState<Record<ControlGroup, boolean>>({
    Exposure: true,
    Image: false,
    Lens: false,
    Other: false,
  });
  const adaptiveRequestId = useRef(0);
  const loadInFlight = useRef(false);

  const stream = record(record(status?.streams)[slot]);
  const camera = record(stream.camera);
  const exposure = record(stream.exposure);
  const processed = record(stream.processed);
  const role = text(camera.role, slot === "A" ? "Inside" : "Outside").replace("_cam", "").replaceAll("_", " ");
  const serverAdaptive = Boolean(exposure.adaptive_exposure_enabled);
  const adaptive = adaptiveOverride ?? serverAdaptive;
  const live = number(processed.current_2s) > 0;
  const statusAvailable = status != null;
  const liveControlName = text(exposure.adaptive_exposure_control_name).trim();
  const liveControlValue = typeof exposure.adaptive_exposure_exposure === "number"
    ? exposure.adaptive_exposure_exposure
    : null;
  const liveShutterName = text(exposure.adaptive_exposure_shutter_control_name).trim();
  const liveShutterValue = typeof exposure.adaptive_exposure_shutter_exposure === "number"
    ? exposure.adaptive_exposure_shutter_exposure
    : null;
  const detectorSignal = record(stream.detector_signal);
  const luma = typeof detectorSignal.luma === "number" ? detectorSignal.luma : null;

  useEffect(() => {
    if (adaptiveOverride != null && serverAdaptive === adaptiveOverride) {
      setAdaptiveOverride(null);
    }
  }, [adaptiveOverride, serverAdaptive]);

  async function loadControls() {
    if (loadInFlight.current) return;
    loadInFlight.current = true;
    if (!controls.length) setLoading(true);
    try {
      const response = await sendControl<{ controls?: CameraControl[] }>("camera.controls.get", { slot_id: slot });
      const next = Array.isArray(response.controls) ? response.controls : [];
      setControls(next);
      setDraft(Object.fromEntries(next.map((control) => [control.name, control.value])));
      setApplied({});
      setLoadError(null);
      setMessage(null);
    } catch (error) {
      setLoadError(cameraError(error, live));
    } finally {
      loadInFlight.current = false;
      setLoading(false);
    }
  }

  useEffect(() => {
    // Camera panels stay mounted even while another page is visible. Do not
    // probe the engine control socket during desktop startup just because the
    // hidden Cameras page exists. Load immediately when the operator opens the
    // page, or when status comes back after a disconnect.
    if (!active || !statusAvailable || controls.length) return;
    void loadControls();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, statusAvailable]);

  useEffect(() => {
    if (!active || !loadError || !statusAvailable) return;
    // Status is polled every second and returns a new object each time. Using
    // the whole status object as a dependency used to reset a 1.5 s retry
    // timer every 1 s, so a single transient control-socket miss could stay on
    // screen forever even while preview/status were healthy. Retry from stable
    // booleans instead, and schedule one attempt at a time.
    const timer = window.setTimeout(() => void loadControls(), live ? 1000 : 3000);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, live, loadError, statusAvailable]);

  useEffect(() => {
    if (!active || !adaptive || !controls.length) return;
    const liveValues = new Map<string, unknown>();
    if (liveControlName && liveControlValue != null) liveValues.set(liveControlName, liveControlValue);
    if (liveShutterName && liveShutterValue != null) liveValues.set(liveShutterName, liveShutterValue);
    if (!liveValues.size) return;

    // Status already arrives at 2 Hz, so use the controller's confirmed
    // values instead of adding camera-control reads to the Jetson. Preserve a
    // value the operator has edited locally until Apply is pressed.
    setDraft((current) => {
      let changed = false;
      const next = { ...current };
      for (const control of controls) {
        if (!liveValues.has(control.name)) continue;
        const value = liveValues.get(control.name);
        if (current[control.name] === control.value && current[control.name] !== value) {
          next[control.name] = value;
          changed = true;
        }
      }
      return changed ? next : current;
    });
    setControls((current) => {
      let changed = false;
      const next = current.map((control) => {
        if (!liveValues.has(control.name)) return control;
        const value = liveValues.get(control.name);
        if (control.value === value) return control;
        changed = true;
        return { ...control, value };
      });
      return changed ? next : current;
    });
    // controls.length is sufficient here. Live status values drive later
    // refreshes, while keeping the full controls array out avoids a render loop.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, adaptive, controls.length, liveControlName, liveControlValue, liveShutterName, liveShutterValue]);

  const dirtyNames = useMemo(() => controls.filter((control) => draft[control.name] !== control.value).map((control) => control.name), [controls, draft]);
  const groups = useMemo(() => {
    const result: Record<ControlGroup, CameraControl[]> = { Exposure: [], Image: [], Lens: [], Other: [] };
    controls.forEach((control) => result[groupFor(control.name)].push(control));
    return result;
  }, [controls]);

  async function applyChanges() {
    if (!dirtyNames.length) return;
    setSaving(true);
    try {
      const readbacks: Record<string, unknown> = {};
      for (const name of dirtyNames) {
        const result = await sendControl<{ readback?: unknown }>("camera.controls.set", { slot_id: slot, name, value: draft[name] });
        readbacks[name] = result.readback ?? draft[name];
      }
      setApplied((previous) => ({ ...previous, ...readbacks }));
      setControls((previous) => previous.map((control) => readbacks[control.name] === undefined ? control : { ...control, value: readbacks[control.name] }));
      setDraft((previous) => ({ ...previous, ...readbacks }));
      setMessage(null);
    } catch (error) {
      setLoadError(cameraActionError("Applying camera settings", error));
    } finally {
      setSaving(false);
    }
  }

  async function setAdaptive(enabled: boolean) {
    const requestId = ++adaptiveRequestId.current;
    setAdaptiveOverride(enabled);
    setMessage(null);
    try {
      await sendControl("camera.exposure.set_enabled", { slot_id: slot, enabled });
    } catch (error) {
      if (adaptiveRequestId.current === requestId) {
        setAdaptiveOverride(null);
        setLoadError(cameraActionError("Adaptive exposure", error));
      }
    }
  }

  async function saveProfile() {
    if (!Object.keys(applied).length) return;
    setSaving(true);
    try {
      await sendControl("camera.profile.save", { slot_id: slot, controls: applied });
      setApplied({});
      setMessage("Startup profile saved.");
    } catch (error) {
      setLoadError(cameraActionError("Saving startup profile", error));
    } finally {
      setSaving(false);
    }
  }

  function restoreDefaults() {
    setDraft((previous) => {
      const next = { ...previous };
      controls.forEach((control) => {
        if (!control.read_only && !control.inactive && control.default !== undefined) next[control.name] = control.default;
      });
      return next;
    });
  }

  return (
    <section className="card camera-control-panel">
      <header className="card-h">
        <b>{slot} · {role}</b>
        <span className="card-m">
          {fmt(processed.current_2s, 1, " FPS")}
          <Switch checked={adaptive} label="Adaptive" ariaLabel={`Camera ${slot} adaptive exposure`} onChange={(enabled) => void setAdaptive(enabled)} disabled={!status || Boolean(loadError && !controls.length)} />
        </span>
      </header>
      {message && <div className="row row--note"><span className="muted">{message}</span></div>}
      {loadError && (
        <div className={`row row--note ${loadError.soft ? "" : "is-warn"}`} role={loadError.soft ? "status" : "alert"}>
          <span><strong>{loadError.title}</strong> · {loadError.detail}</span>
        </div>
      )}
      {loading ? <div className="row"><span className="muted">Reading controls…</span></div> : (
        <div className="camera-settings">
          {(Object.entries(groups) as Array<[ControlGroup, CameraControl[]]>).filter(([, values]) => values.length).map(([group, values]) => (
            <div className="camera-setting-group" key={group}>
              <button
                className="disclosure"
                type="button"
                aria-expanded={openGroups[group]}
                onClick={() => setOpenGroups((current) => ({ ...current, [group]: !current[group] }))}
              >
                <span className="label">{group}</span>
                <span className="muted">{values.length}<i className="chev">›</i></span>
              </button>
              {openGroups[group] && values.map((control) => {
                const hint = [
                  control.minimum != null && control.maximum != null ? `${control.minimum}-${control.maximum}` : "",
                  control.default !== undefined ? `default ${String(control.default)}` : "",
                  control.inactive ? "inactive" : "",
                ].filter(Boolean).join(" / ");
                return (
                  <div className={`row row--compact ${control.inactive || control.read_only ? "is-disabled" : ""}`} key={control.name} title={hint}>
                    <span className="label">{control.label ?? control.name.replaceAll("_", " ")}</span>
                    {inputValue(control, draft[control.name], (value) => {
                      setDraft((previous) => ({ ...previous, [control.name]: value }));
                    })}
                  </div>
                );
              })}
              {group === "Exposure" && luma != null && (
                <div className="row row--compact">
                  <span className="label">Scene</span>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <div className="scene" aria-hidden="true"><i style={{ left: `${Math.max(0, Math.min(100, luma / 2.55)).toFixed(1)}%` }} /></div>
                    <span className="mono">{luma.toFixed(0)} luma</span>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
      <footer className="card-f">
        <span className="muted" style={{ marginRight: "auto" }}>{dirtyNames.length ? `${dirtyNames.length} pending` : Object.keys(applied).length ? "Applied" : ""}</span>
        <button className="btn btn--ghost" onClick={restoreDefaults} disabled={loading || saving || !controls.length}>Defaults</button>
        <button className="btn btn--ghost" onClick={() => void saveProfile()} disabled={saving || !Object.keys(applied).length}>Save startup</button>
        <button className="btn" onClick={() => void applyChanges()} disabled={saving || !dirtyNames.length}>{saving ? "Working…" : "Apply"}</button>
      </footer>
    </section>
  );
}

export function CamerasPage({ status, active = true }: { status: SmartCampusStatus | null; active?: boolean }) {
  return (
    <div className="grid-2 cameras-view">
        <CameraControlPanel slot="A" status={status} active={active} />
        <CameraControlPanel slot="B" status={status} active={active} />
    </div>
  );
}
