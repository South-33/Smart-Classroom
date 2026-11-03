import { useState } from "react";
import { apiGet, setDisplayPower, type DisplayPowerState } from "../api";
import { useRemoteQuery } from "../lib/useRemoteQuery";
import { Switch } from "./Controls";

const MODE_LABELS: Record<DisplayPowerState["mode"], string> = {
  auto: "Auto",
  daytime: "Daytime",
  on: "Manual On",
  off: "Manual Off",
};

export function DisplayControls({ active }: { active: boolean }) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const query = useRemoteQuery<DisplayPowerState>("/api/v1/display", apiGet, {
    active: active && !working,
    intervalMs: 2000,
  });

  async function changePower(mode: DisplayPowerState["mode"]) {
    setWorking(true);
    setError(null);
    try {
      await setDisplayPower(mode);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      query.retry();
      setWorking(false);
    }
  }

  const data = query.error ? undefined : query.data;
  const mode = data?.mode;
  const reportedOn = data?.on;
  const modeLabel = working ? "Changing..." : mode ? MODE_LABELS[mode] : "Unknown";

  return (
    <section className="lcd-controls" aria-label="Physical screen power">
      <div className="lcd-power-row">
        <span role="status">Mode: {modeLabel}</span>
        <div className="lcd-power-buttons">
          <Switch
            checked={reportedOn === true}
            onChange={(on) => void changePower(on ? "on" : "off")}
            disabled={!active || working || reportedOn == null}
            label={reportedOn == null ? "Screen unknown" : reportedOn ? "Screen On" : "Screen Off"}
            ariaLabel="Screen power"
          />
          <button
            type="button"
            className="text-button"
            disabled={!active || working}
            aria-pressed={mode === "auto"}
            onClick={() => {
              if (mode !== "auto") void changePower("auto");
            }}
          >
            Auto
          </button>
          <button
            type="button"
            className="text-button"
            disabled={!active || working}
            aria-pressed={mode === "daytime"}
            onClick={() => {
              if (mode !== "daytime") void changePower("daytime");
            }}
          >
            Daytime
          </button>
        </div>
      </div>
      <p>
        Auto wakes for outside-person activity
        {data ? ` and turns off ${data.idle_seconds} seconds after the last detection` : ""}.
      </p>
      {data?.schedule && (
        <p>
          Daytime stays on from {data.schedule.start} to {data.schedule.end} campus time, then uses Auto.
        </p>
      )}
      <p>The LCD preview is the Jetson&apos;s real X11/DisplayPort desktop. Cameras and recording keep running when the panel is off.</p>
      {(error || query.error) && <p role="alert">{error || query.error}</p>}
    </section>
  );
}
