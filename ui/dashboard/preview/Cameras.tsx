import { useEffect, useState, useRef, useCallback } from "react";
import { sendControl } from "../src/api";
import { Switch } from "../src/components/Controls";
import type { CameraControl } from "../src/types";
import { cameraState, message, reading, type Status } from "./common";

interface Props {
  status: Status;
  notify: (s: string) => void;
}
type Setting = "exposure_time_absolute" | "gain";
type Range = { min: number; max: number; step: number };

export function bounds(control: CameraControl, cap: unknown, current: number) {
  const { minimum, maximum } = control;
  if (minimum == null || maximum == null || maximum <= minimum) return;
  const step = control.step || 1;
  // Preserve the fine adjustment range used by the adaptive controller.
  // The numeric field still accepts the entire native driver range.
  const top = typeof cap === "number" && cap > minimum ? Math.max(cap, current) : maximum;
  return { min: minimum, max: Math.min(top, maximum), step };
}

function Meter({
  label,
  channel,
  range,
  value,
  maximum,
  shutter,
  disabled,
  write,
}: {
  label: string;
  channel: string;
  range: Range;
  value: number;
  maximum: number;
  shutter: boolean;
  disabled: boolean;
  write: (n: number) => void;
}) {
  const [preview, set] = useState<number>();
  const [draft, edit] = useState<string>();
  const { min, max, step } = range;
  const divisor = shutter ? 10 : 1;
  const display = preview ?? value;
  const format = (n: number) => (shutter ? (n / 10).toFixed(1) : String(n));
  function commit() {
    if (preview != null && !disabled) write(preview);
    set(undefined);
  }
  return (
    <div className="adjustment">
      <span>{label}</span>
      <div className="scale">
        <div className="meter" data-dragging={preview != null}>
          <i style={{ width: Math.max(0, Math.min(100, (100 * (display - min)) / (max - min))) + "%" }} />
        </div>
        <input
          type="range"
          aria-label={channel + " " + label}
          min={min}
          max={max}
          step={step}
          value={display}
          disabled={disabled}
          aria-valuetext={format(display) + (shutter ? " ms" : "")}
          onChange={(e) => set(e.currentTarget.valueAsNumber)}
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onPointerCancel={() => set(undefined)}
          onPointerUp={(e) => {
            if (!disabled) write(e.currentTarget.valueAsNumber);
            set(undefined);
          }}
          onBlur={commit}
          onKeyUp={commit}
          onKeyDown={(e) => {
            if (e.key === "Escape") set(undefined);
          }}
        />
      </div>
      <label className="precise">
        <input
          type="number"
          min={min / divisor}
          max={maximum / divisor}
          step={step / divisor}
          disabled={disabled}
          aria-label={channel + " " + (shutter ? "exposure in milliseconds" : "gain value")}
          value={draft ?? format(display)}
          onFocus={(e) => {
            edit(e.target.value);
            e.target.select();
          }}
          onChange={(e) => edit(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              if (e.currentTarget.reportValidity()) e.currentTarget.blur();
            } else if (e.key === "Escape") {
              edit(undefined);
              e.currentTarget.value = format(value);
              e.currentTarget.blur();
            }
          }}
          onBlur={(e) => {
            const input = e.currentTarget;
            edit(undefined);
            if (input.value && input.validity.valid && !disabled) {
              const n = Math.round(input.valueAsNumber * divisor);
              if (n !== value) write(n);
            }
          }}
        />
        {shutter && "ms"}
      </label>
    </div>
  );
}

function Channel({ status, slot, notify }: Props & { slot: "A" | "B" }) {
  const { live, label } = cameraState(status, slot);
  const exp = status?.streams?.[slot]?.exposure;
  const firmware = exp?.adaptive_exposure_firmware_low_light_active === true;
  const auto = exp?.adaptive_exposure_enabled;
  const [pending, request] = useState<boolean>();
  const [busy, save] = useState(false);
  const [controls, load] = useState<CameraControl[]>([]);
  const [failure, fail] = useState("");
  const [revision, retry] = useState(0);
  const mounted = useRef(false);
  const title = slot === "A" ? "Inside" : "Outside";
  const adaptive = pending ?? auto;
  const read = useCallback(
    async () =>
      (await sendControl<{ controls: CameraControl[] }>("camera.controls.get", { slot_id: slot })).controls,
    [slot],
  );
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (!live || busy) return;
    let current = true;
    read()
      .then((next) => {
        if (current) {
          load(next);
          fail("");
        }
      })
      .catch((e) => {
        if (current) fail(message(e));
      });
    return () => {
      current = false;
    };
  }, [auto, live, read, revision, busy]);
  useEffect(() => {
    if (pending == null || busy) return;
    if (auto === pending) {
      request(undefined);
      return;
    }
    const timeout = setTimeout(() => {
      request(undefined);
      notify(title + " exposure change could not be verified.");
    }, 8000);
    return () => clearTimeout(timeout);
  }, [pending, auto, busy, notify, title]);

  async function change(enabled: boolean, setting?: { name: Setting; value: number }) {
    if (busy || !live || pending != null) return;
    save(true);
    request(enabled);
    try {
      // A direct write already disables adaptive exposure. Camera B can also
      // be in firmware auto mode, whose asynchronous release must finish first.
      if (!setting || firmware) {
        await sendControl("camera.exposure.set_enabled", { slot_id: slot, enabled });
      }
      if (setting) {
        if (firmware) {
          let ready = false;
          for (let i = 0; i < 10 && mounted.current; i++) {
            await new Promise((resolve) => setTimeout(resolve, 120));
            const result = await read();
            const shutter = result.find((c) => c.name === "exposure_time_absolute");
            if (shutter && !shutter.inactive) {
              ready = true;
              break;
            }
          }
          if (!mounted.current) return;
          if (!ready) throw new Error("Camera still adjusting. Try again.");
        }
        const { readback } = await sendControl<{ readback: number }>("camera.controls.set", {
          slot_id: slot,
          ...setting,
        });
        load((old) => old.map((c) => (c.name === setting.name ? { ...c, value: readback } : c)));
        if (readback !== setting.value) notify(title + " adjusted to the nearest supported value.");
      }
    } catch (e) {
      request(undefined);
      notify(message(e));
    } finally {
      save(false);
    }
  }

  return (
    <section className="channel" aria-label={title}>
      <header>
        <b>{title}</b>
        <span>{label}</span>
        <Switch
          label="Adaptive"
          ariaLabel={title + " adaptive exposure"}
          checked={adaptive === true}
          disabled={!live || busy || pending != null || typeof auto !== "boolean"}
          onChange={(v) => change(v)}
        />
      </header>
      {(["exposure_time_absolute", "gain"] as const).map((name) => {
        const shutter = name === "exposure_time_absolute";
        const label = shutter ? "Exposure" : "Gain";
        const control = controls.find((c) => c.name === name);
        const measured = shutter
          ? firmware
            ? exp?.adaptive_exposure_firmware_shutter_exposure
            : exp?.adaptive_exposure_shutter_exposure
          : firmware
            ? exp?.adaptive_exposure_firmware_exposure
            : exp?.adaptive_exposure_exposure;
        const value = auto === false ? control?.value : (measured ?? control?.value);
        const cap = shutter ? exp?.adaptive_exposure_max_shutter_exposure : exp?.adaptive_exposure_max_exposure;
        const range = control && typeof value === "number" ? bounds(control, cap, value) : undefined;
        if (!range || !control || typeof value !== "number" || !live)
          return (
            <div key={name} className="adjustment">
              <span>{label}</span>
              <div className="meter" />
              <output>
                {live && typeof value === "number" ? (shutter ? (value / 10).toFixed(1) + " ms" : value) : "—"}
              </output>
            </div>
          );
        return (
          <Meter
            key={name}
            label={label}
            channel={title}
            range={range}
            maximum={control.maximum!}
            value={value}
            shutter={shutter}
            disabled={
              busy ||
              pending != null ||
              !!failure ||
              typeof auto !== "boolean" ||
              !!control.read_only ||
              (!!control.inactive && !firmware)
            }
            write={(value) => change(false, { name, value })}
          />
        );
      })}
      <footer>
        <span>
          Scene luma <b>{live ? reading(exp?.adaptive_exposure_scene_luma) : "—"}</b>
        </span>
        {failure && (
          <button title={failure} onClick={() => retry((n) => n + 1)}>
            Retry controls
          </button>
        )}
      </footer>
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
