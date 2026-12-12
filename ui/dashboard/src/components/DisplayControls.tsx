import { useState } from "react";
import { apiGet, setDisplayPower, type DisplayPowerState } from "../api";
import { useRemoteQuery } from "../lib/useRemoteQuery";

const readDisplay = (path: string) => apiGet<DisplayPowerState>(path);

export function DisplayControls({
  active,
  onClose,
}: {
  active: boolean;
  onClose: () => void;
}) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const query = useRemoteQuery("/api/v1/display", readDisplay, {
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

  const data = query.data;
  const mode = data?.mode;
  const reportedOn = data?.on;
  const powerLabel = reportedOn == null ? "Unknown" : reportedOn ? "On" : "Off";

  return (
    <section className="lcd-controls" aria-label="Physical screen power">
      <label className="lcd-power-switch">
        <span>{powerLabel}</span>
        <input
          type="checkbox"
          role="switch"
          aria-label="On/Off"
          checked={reportedOn === true}
          disabled={!active || working || reportedOn == null}
          onChange={(event) => void changePower(event.target.checked ? "on" : "off")}
        />
        <i />
      </label>

      <button
        type="button"
        className="lcd-mode-button"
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
        className="lcd-mode-button"
        disabled={!active || working}
        aria-pressed={mode === "daytime"}
        onClick={() => {
          if (mode !== "daytime") void changePower("daytime");
        }}
      >
        Daytime
      </button>

      <button type="button" className="lcd-close-button" aria-label="Close" onClick={onClose}>
        ×
      </button>

      {(error || query.error) && <span className="lcd-control-error" role="alert">{error || query.error}</span>}
    </section>
  );
}
