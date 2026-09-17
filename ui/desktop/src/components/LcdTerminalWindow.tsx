import { useEffect, useState } from "react";
import { apiGet, getLaunchConfig, setConnection } from "../api";
import { CameraPreview } from "./CameraPreview";
import { liveRoomPresence } from "../lib/presence";
import type { SmartCampusStatus } from "../types";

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

  const presence = liveRoomPresence(status);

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
          <span className="terminal-inside-count">{presence.available ? presence.total : "--"} INSIDE</span>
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
              {!presence.available ? "Presence unavailable" : presence.total === 0 ? "Room is empty" : "No identified names"}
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
