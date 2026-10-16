import { useState } from "react";
import { apiGet, setDisplayPower, type DisplayPowerState } from "../api";
import { useRemoteQuery } from "../lib/useRemoteQuery";

export function DisplayControls({ active }: { active: boolean }) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const query = useRemoteQuery<DisplayPowerState>("/api/v1/display", apiGet, {
    active: active && !working, intervalMs: 2000,
  });

  async function changePower(on: boolean) {
    setWorking(true);
    setError(null);
    try {
      await setDisplayPower(on);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      query.retry();
      setWorking(false);
    }
  }

  const reportedOn = query.error ? null : query.data?.on;
  return (
    <section className="lcd-controls" aria-label="Physical screen power">
      <div className="lcd-power-row">
        <span role="status">Screen: {working ? "Changing…" : reportedOn === true ? "On" : reportedOn === false ? "Off" : "Unknown"}</span>
        <div className="lcd-power-buttons">
          <button type="button" className="text-button" disabled={!active || working} aria-pressed={reportedOn === true} onClick={() => void changePower(true)}>Screen on</button>
          <button type="button" className="text-button" disabled={!active || working} aria-pressed={reportedOn === false} onClick={() => void changePower(false)}>Screen off</button>
        </div>
      </div>
      <p>Only the physical screen sleeps. Cameras and recording keep running.</p>
      {(error || query.error) && <p role="alert">{error || query.error}</p>}
    </section>
  );
}
