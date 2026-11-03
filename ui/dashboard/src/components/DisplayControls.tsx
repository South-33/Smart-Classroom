import { useState } from "react";
import { apiGet, setDisplayPower, type DisplayPowerState } from "../api";
import { useRemoteQuery } from "../lib/useRemoteQuery";

export function DisplayControls({ active }: { active: boolean }) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const query = useRemoteQuery<DisplayPowerState>("/api/v1/display", apiGet, {
    active: active && !working, intervalMs: 2000,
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

  const mode = query.error ? null : query.data?.mode;
  return (
    <section className="lcd-controls" aria-label="Physical screen power">
      <div className="lcd-power-row">
        <span role="status">Mode: {working ? "Changing…" : mode === "daytime" ? "Daytime" : mode === "on" ? "On" : mode === "off" ? "Off" : "Unknown"}</span>
        <div className="lcd-power-buttons">
          <button type="button" className="text-button" disabled={!active || working} aria-pressed={mode === "on"} onClick={() => void changePower("on")}>On</button>
          <button type="button" className="text-button" disabled={!active || working} aria-pressed={mode === "off"} onClick={() => void changePower("off")}>Off</button>
          <button type="button" className="text-button" disabled={!active || working} aria-pressed={mode === "daytime"} onClick={() => void changePower("daytime")}>Daytime</button>
        </div>
      </div>
      {query.data?.schedule && <p>Daytime stays on {query.data.schedule.start}–{query.data.schedule.end} campus time. After that, outside activity wakes it{query.data ? ` for ${query.data.idle_seconds} seconds` : ""}.</p>}
      <p>The LCD preview is the Jetson&apos;s real X11/DisplayPort desktop. Cameras and recording keep running when the panel is off.</p>
      {(error || query.error) && <p role="alert">{error || query.error}</p>}
    </section>
  );
}
