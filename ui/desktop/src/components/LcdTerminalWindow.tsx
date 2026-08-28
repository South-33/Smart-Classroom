import { useEffect, useState } from "react";
import { apiGet, getLaunchConfig, setConnection } from "../api";
import { CameraPreview } from "./CameraPreview";
import { record, text } from "../lib/data";
import type { SmartCampusStatus } from "../types";

function getTerminalPresence(status: SmartCampusStatus | null) {
  const passage = record(status?.passage);
  const occupancy = record(passage.occupancy);
  const streams = record(status?.streams);
  const insideStream = Object.values(streams)
    .map((value) => record(value))
    .find((stream) => {
      const camera = record(stream.camera);
      return `${text(camera.role)} ${text(camera.profile_id)}`.toLowerCase().includes("inside");
    });
  const tracks = Array.isArray(insideStream?.tracks) ? insideStream.tracks.map(record) : [];
  const liveLabels = tracks
    .filter((track) => track.is_known === true && text(track.label).trim())
    .map((track) => text(track.label).trim())
    .filter(Boolean);
  const ledgerLabels = (Array.isArray(occupancy.named) ? occupancy.named : [])
    .map((label) => text(label).trim())
    .filter(Boolean);
  const labels = [...new Set([...ledgerLabels, ...liveLabels])].sort((a, b) => a.localeCompare(b));
  const anonymous = tracks.filter((track) => !(track.is_known === true && text(track.label).trim())).length;
  const total = labels.length + anonymous;
  return { total, labels, anonymous };
}

export function LcdTerminalWindow() {
  const [status, setStatus] = useState<SmartCampusStatus | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const launch = await getLaunchConfig();
        const storedUrl = window.localStorage.getItem("smartcampus.remoteUrl");
        const usesDefault = launch.remoteUrl === "http://127.0.0.1:8765" || launch.remoteUrl === "127.0.0.1";
        const remoteUrl = usesDefault && storedUrl ? storedUrl : launch.remoteUrl;
        await setConnection(remoteUrl, launch.token);
        if (!cancelled) setReady(true);
      } catch {
        if (!cancelled) setReady(true);
      }
    }
    void init();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!ready) return;
    let cancelled = false;
    async function refresh() {
      try {
        const next = await apiGet<SmartCampusStatus>("/api/v1/status");
        if (!cancelled) setStatus(next);
      } catch {
        if (!cancelled) setStatus(null);
      }
    }
    void refresh();
    const timer = window.setInterval(() => void refresh(), 1000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [ready]);

  const presence = getTerminalPresence(status);

  return (
    <div className="terminal-display-root">
      <div className="terminal-camera-pane terminal-camera-top">
        <CameraPreview slot="B" active={ready} role="Outside" showCaption={false} className="terminal-camera" />
      </div>
      <div className="terminal-camera-pane terminal-camera-bottom">
        <CameraPreview slot="A" active={ready} role="Inside" showCaption={false} className="terminal-camera" />
      </div>
      <div className="terminal-attendance-pane">
        <div className="terminal-attendance-header">
          <span className="terminal-inside-count">{presence.total} INSIDE</span>
        </div>
        <div className="terminal-roster">
          {presence.labels.length > 0 ? (
            presence.labels.slice(0, 3).map((label) => (
              <div className="terminal-roster-name" key={label}>
                {label}
              </div>
            ))
          ) : (
            <div className="terminal-empty-text">
              {presence.total === 0 ? "Room is empty" : "No identified names"}
            </div>
          )}
          {presence.labels.length > 3 && (
            <div className="terminal-secondary-count">+ {presence.labels.length - 3} more</div>
          )}
        </div>
        {presence.anonymous > 0 && (
          <div className="terminal-unconfirmed-footer">+ {presence.anonymous} unconfirmed</div>
        )}
      </div>
    </div>
  );
}
