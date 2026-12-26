import { useEffect, useState, useRef, useCallback } from "react";
import { sendControl } from "../api";
import { Switch } from "../components/Controls";
import type { CameraControl } from "../types";
import { cameraState, message, reading, type Status } from "../common";

interface Props {
  active?: boolean;
  visible?: boolean;
  status: Status;
  notify: (s: string) => void;
}
type Setting = "exposure_time_absolute" | "gain";
type Range = { min: number; max: number; step: number };

export function bounds(control: CameraControl, cap: unknown, current: number) {
  const { minimum, maximum } = control;
  if (minimum == null || maximum == null || maximum <= minimum) return;
  const step = control.step || 1;
  // Use the adaptive range for fine tuning, the full driver range for typed values.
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

function SceneLuma({ value, target, held }: { value: unknown; target: unknown; held: boolean }) {
  const position = (v: number) => Math.max(0, Math.min(1, v / 255)) * 100 + "%";
  const available = typeof value === "number" && Number.isFinite(value);
  const aiming = available && typeof target === "number" && Number.isFinite(target);
  return (
    <div className="adjustment luma" data-available={available}>
      <span title={held ? "Scene metering pauses in manual mode" : undefined}>
        {held ? "Last luma" : "Scene luma"}
      </span>
      <div
        className="tonal-scale"
        title={
          available
            ? "Scene brightness on a 0–255 scale" + (aiming ? " · Adaptive target " + reading(target) : "")
            : "Scene reading unavailable"
        }
      >
        {aiming && <i className="luma-target" style={{ left: position(target) }} />}
        {available && <i className="luma-reading" style={{ left: position(value) }} />}
      </div>
      <output>
        {available ? reading(value) : "—"}
        {aiming && <small>Target {reading(target)}</small>}
      </output>
    </div>
  );
}

type Edit = { name: Setting; value: number } | { name: "adaptive"; enabled: boolean };
type LocalValues = Partial<Record<Setting, number>>;

function Channel({ status, slot, notify, active = true, visible = true }: Props & { slot: "A" | "B" }) {
  const { live, label } = cameraState(status, slot);
  const exp = status?.streams?.[slot]?.exposure;
  const firmware = exp?.adaptive_exposure_firmware_low_light_active === true;
  const auto = exp?.adaptive_exposure_enabled;
  const [pending, request] = useState<boolean>();
  const [busy, save] = useState(false);
  const [controls, load] = useState<CameraControl[]>();
  const [failure, fail] = useState("");
  const [revision, retry] = useState(0);
  // Serialize per camera; coalesce edits per control.
  const queue = useRef(new Map<Edit["name"], Edit>());
  const sending = useRef(false);
  const generation = useRef(0);
  const [local, display] = useState<LocalValues>({});
  const title = slot === "A" ? "Inside" : "Outside";
  const adaptive = pending ?? auto;
  const read = useCallback(
    async () =>
      (await sendControl<{ controls: CameraControl[] }>("camera.controls.get", { slot_id: slot })).controls,
    [slot],
  );
  // Keep limits across navigation. Adaptive readings arrive in status.
  // Manual values need a new readback when the operator returns.
  const manualOpen = auto === false && active;
  useEffect(() => {
    if (!visible || !live) {
      load(undefined);
      fail("");
      return;
    }
    if (sending.current) return;
    const current = ++generation.current;
    read()
      .then((next) => {
        if (current === generation.current) {
          load(next);
          fail("");
        }
      })
      .catch((e) => {
        if (current === generation.current) fail(message(e));
      });
    return () => {
      generation.current++;
    };
  }, [auto, firmware, live, manualOpen, read, revision, visible]);
  useEffect(() => {
    if (pending == null || busy) return;
    if (auto === pending) {
      request(undefined);
      display({});
      return;
    }
    const timeout = setTimeout(() => {
      retry((n) => n + 1);
      request(undefined);
      display({});
      notify(title + " exposure change could not be verified.");
    }, 8000);
    return () => clearTimeout(timeout);
  }, [pending, auto, busy, notify, title]);

  async function change(edit: Edit) {
    if (!live) return;
    const edits = queue.current;
    if (edit.name === "adaptive") {
      edits.clear();
      request(edit.enabled);
      display({});
    } else {
      edits.delete("adaptive");
      request(false);
      display((old) => ({ ...old, [edit.name]: edit.value }));
    }
    edits.set(edit.name, edit);
    if (sending.current) return;
    sending.current = true;
    save(true);
    generation.current++;
    let releaseFirmware = firmware;
    let refresh = false;
    try {
      while (edits.size) {
        const next = edits.values().next().value!;
        if (next.name === "adaptive") {
          refresh = true;
          edits.delete(next.name);
          await sendControl("camera.exposure.set_enabled", { slot_id: slot, enabled: next.enabled });
          continue;
        }
        // Outside firmware must release the shutter before a manual write.
        if (releaseFirmware) {
          refresh = true;
          await sendControl("camera.exposure.set_enabled", { slot_id: slot, enabled: false });
          for (let attempt = 0; attempt < 10; attempt++) {
            await new Promise((resolve) => setTimeout(resolve, 120));
            const shutter = (await read()).find((c) => c.name === "exposure_time_absolute");
            if (shutter && !shutter.inactive) {
              releaseFirmware = false;
              break;
            }
          }
          if (releaseFirmware) throw new Error("Camera still adjusting. Try again.");
          continue;
        }
        edits.delete(next.name);
        const { readback } = await sendControl<{ readback: number }>("camera.controls.set", {
          slot_id: slot,
          ...next,
        });
        if (!Number.isFinite(readback)) throw new Error(title + " camera did not confirm the setting.");
        load((old) => old?.map((c) => (c.name === next.name ? { ...c, value: readback } : c)));
        if (!edits.has(next.name) && !edits.has("adaptive")) {
          display((old) => ({ ...old, [next.name]: readback }));
          if (readback !== next.value) notify(title + " adjusted to the nearest supported value.");
        }
      }
    } catch (e) {
      refresh = true;
      edits.clear();
      request(undefined);
      display({});
      notify(message(e));
    } finally {
      sending.current = false;
      save(false);
      if (refresh) retry((n) => n + 1);
    }
  }

  if (!active) return null;
  const readingControls = live && !failure && !controls;
  return (
    <section className="channel" aria-label={title} aria-busy={busy || pending != null || readingControls}>
      <header>
        <b>{title}</b>
        <span>{status ? label : "Connecting…"}</span>
        {failure && (
          <button className="retry-camera" title={failure} onClick={() => retry((n) => n + 1)}>
            Retry controls
          </button>
        )}
        <Switch
          label="Adaptive"
          ariaLabel={title + " adaptive exposure"}
          checked={adaptive === true}
          disabled={!live || typeof auto !== "boolean"}
          onChange={(enabled) => change({ name: "adaptive", enabled })}
        />
      </header>
      {(["exposure_time_absolute", "gain"] as const).map((name) => {
        const shutter = name === "exposure_time_absolute";
        const label = shutter ? "Exposure" : "Gain";
        const control = controls?.find((c) => c.name === name);
        const measured = shutter
          ? firmware
            ? exp?.adaptive_exposure_firmware_shutter_exposure
            : exp?.adaptive_exposure_shutter_exposure
          : firmware
            ? exp?.adaptive_exposure_firmware_exposure
            : exp?.adaptive_exposure_exposure;
        const value = local[name] ?? (auto === false ? control?.value : (measured ?? control?.value));
        const cap = shutter ? exp?.adaptive_exposure_max_shutter_exposure : exp?.adaptive_exposure_max_exposure;
        const range = control && typeof value === "number" ? bounds(control, cap, value) : undefined;
        if (!range || !control || typeof value !== "number" || !live)
          return (
            <div key={name} className="adjustment">
              <span>{label}</span>
              <div className="scale"><div className="meter" /></div>
              <output className="precise">
                {live && typeof value === "number" ? (shutter ? (value / 10).toFixed(1) + " ms" : value)
                  : readingControls ? "…" : "—"}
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
              !!failure || typeof auto !== "boolean" || !!control.read_only || (!!control.inactive && !firmware)
            }
            write={(value) => change({ name, value })}
          />
        );
      })}
      <SceneLuma
        held={live && (adaptive === false || auto === false || exp?.adaptive_exposure_source === "idle")}
        value={live ? exp?.adaptive_exposure_scene_luma : null}
        target={
          adaptive === true && exp?.adaptive_exposure_source === "scene"
            ? exp?.adaptive_exposure_target_luma
            : null
        }
      />
    </section>
  );
}
export function Cameras(props: Props) {
  return (
    <div className="sheet cameras" hidden={props.active === false}>
      <Channel {...props} slot="A" />
      <Channel {...props} slot="B" />
    </div>
  );
}
