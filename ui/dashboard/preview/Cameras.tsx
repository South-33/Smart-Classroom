import { useEffect, useState } from "react";
import { sendControl } from "../src/api";
import type { CameraControl } from "../src/types";
import { text } from "../src/lib/data";
import { cameraState, message, reading, type Status } from "./common";

interface Props {
  status: Status;
  notify: (s: string) => void;
}
type Setting = "exposure_time_absolute" | "gain";
function Channel({ status, notify, slot }: Props & { slot: "A" | "B" }) {
  const { live, label } = cameraState(status, slot);
  const exposure = status?.streams?.[slot]?.exposure;
  const firmware = exposure?.adaptive_exposure_firmware_low_light_active;
  const auto = exposure?.adaptive_exposure_enabled;
  const [pending, request] = useState<boolean>();
  const [controls, setControls] = useState<CameraControl[]>();
  const [failure, fail] = useState("");
  const [reload, retry] = useState(0);
  const [draft, edit] = useState<Partial<Record<Setting, number>>>({});
  const [saving, save] = useState(false);
  const adaptive = pending ?? auto;
  const slot_id = slot;
  const title = slot === "A" ? "Inside" : "Outside";

  useEffect(() => {
    if (pending == null) return;
    if (auto === pending) {
      request(undefined);
      return;
    }
    const timeout = setTimeout(() => {
      request(undefined);
      notify("Exposure change could not be verified.");
    }, 8000);
    return () => clearTimeout(timeout);
  }, [auto, pending, notify]);
  // Leaving firmware low-light mode changes which driver controls are writable.
  useEffect(() => {
    setControls(undefined);
    edit({});
    fail("");
    if (!live || auto !== false) return;
    let current = true;
    sendControl<{ controls: CameraControl[] }>("camera.controls.get", { slot_id })
      .then((result) => {
        if (current) setControls(result.controls);
      })
      .catch((e) => {
        if (current) fail(message(e));
      });
    return () => {
      current = false;
    };
  }, [auto, live, slot_id, reload]);

  async function change(enabled: boolean) {
    if (enabled === auto) return;
    request(enabled);
    try {
      await sendControl("camera.exposure.set_enabled", { slot_id, enabled });
    } catch (error) {
      request(undefined);
      notify(message(error));
    }
  }
  async function apply() {
    if (saving || !live || auto !== false) return;
    save(true);
    try {
      for (const [name, value] of Object.entries(draft)) {
        const { readback } = await sendControl<{ readback: number }>("camera.controls.set", {
          slot_id,
          name,
          value,
        });
        if (readback !== value)
          notify(title + " adjusted " + (name === "gain" ? "gain" : "exposure") + " to its supported value.");
      }
    } catch (e) {
      notify(message(e));
    } finally {
      save(false);
      retry((n) => n + 1);
    }
  }
  const dirty = Object.keys(draft).length > 0;
  function adjust(name: Setting, n: number, control: CameraControl) {
    const changes = { ...draft, [name]: n };
    if (n === control.value) delete changes[name];
    edit(changes);
  }
  const values = {
    exposure_time_absolute: firmware
      ? exposure?.adaptive_exposure_firmware_shutter_exposure
      : exposure?.adaptive_exposure_shutter_exposure,
    gain: firmware ? exposure?.adaptive_exposure_firmware_exposure : exposure?.adaptive_exposure_exposure,
  };
  return (
    <section className="channel" aria-label={title}>
      <header>
        <b>
          <strong>{slot}</strong>
          {title}
        </b>
        <span>{label}</span>
        <div className="modes" role="group" aria-label={title + " exposure"}>
          {[true, false].map((mode) => (
            <button
              key={String(mode)}
              aria-pressed={adaptive === mode}
              disabled={!live || typeof auto !== "boolean" || pending != null || saving}
              onClick={() => change(mode)}
            >
              {mode ? "Adaptive" : "Manual"}
            </button>
          ))}
        </div>
      </header>
      {(["exposure_time_absolute", "gain"] as const).map((name) => {
        const shutter = name === "exposure_time_absolute";
        const label = shutter ? "Exposure" : "Gain";
        const control = controls?.find((c) => c.name === name);
        const value = adaptive ? values[name] : (draft[name] ?? control?.value);
        const min = control?.minimum,
          max = control?.maximum;
        const writable = !adaptive && !saving && !control?.inactive && !control?.read_only;
        const scale = shutter ? 10 : 1;
        const fmt = (v: number) => (shutter ? (v / 10).toFixed(1) + " ms" : reading(v));
        const cap = shutter
          ? exposure?.adaptive_exposure_max_shutter_exposure
          : exposure?.adaptive_exposure_max_exposure;
        return (
          <div className="adjustment" key={name}>
            <span>{label}</span>
            {adaptive ? (
              <div className="meter">
                {typeof value === "number" && typeof cap === "number" && cap > 0 && (
                  <i style={{ width: Math.min(value / cap, 1) * 100 + "%" }} />
                )}
              </div>
            ) : typeof value === "number" && control && min != null && max != null ? (
              <input
                aria-label={title + " " + label}
                type="range"
                disabled={!writable}
                aria-valuetext={fmt(value)}
                min={min}
                max={max}
                step={control.step || 1}
                value={value}
                style={{ backgroundSize: (100 * (value - min)) / Math.max(1, max - min) + "% 6px,100% 6px" }}
                onChange={(e) => adjust(name, e.currentTarget.valueAsNumber, control)}
              />
            ) : (
              <span />
            )}
            {writable && control && typeof value === "number" && min != null && max != null ? (
              <label className="precise">
                <input
                  type="number"
                  aria-label={title + " " + (shutter ? "exposure in milliseconds" : "gain value")}
                  min={min / scale}
                  max={max / scale}
                  step={(control.step || 1) / scale}
                  key={value}
                  defaultValue={value / scale}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") event.currentTarget.blur();
                  }}
                  onBlur={(event) => {
                    const input = event.currentTarget;
                    if (!input.validity.valid || !input.value) {
                      input.value = String(value / scale);
                      notify("Use a value from " + fmt(min) + " to " + fmt(max));
                      return;
                    }
                    adjust(name, Math.round(input.valueAsNumber * scale), control);
                  }}
                />
                {shutter && "ms"}
              </label>
            ) : (
              <output>{live && typeof value === "number" ? fmt(value) : "—"}</output>
            )}
          </div>
        );
      })}
      <footer>
        <span>
          Scene luma <b>{live ? reading(exposure?.adaptive_exposure_scene_luma) : "—"}</b>
        </span>
        {dirty && (
          <>
            <button className="btn btn--ghost" disabled={saving} onClick={() => edit({})}>
              Reset
            </button>
            <button className="btn" disabled={saving || !live} onClick={apply}>
              {saving ? "Applying…" : "Apply"}
            </button>
          </>
        )}
        {failure && (
          <button className="btn" title={failure} onClick={() => retry((n) => n + 1)}>
            Retry controls
          </button>
        )}
      </footer>
      {text(exposure?.adaptive_exposure_error) && <p role="alert">{text(exposure?.adaptive_exposure_error)}</p>}
    </section>
  );
}
export function Cameras(props: Props) {
  return (
    <div className="sheet cameras">
      <Channel {...props} slot="A" />
      <Channel {...props} slot="B" />
    </div>
  );
}
