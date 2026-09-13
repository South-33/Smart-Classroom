import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet, getLaunchConfig, openLcdWindow, sendControl, serviceAction, setConnection } from "./api";
import { CameraPreview } from "./components/CameraPreview";
import { Switch } from "./components/Controls";
import { record, text } from "./lib/data";
import { startSerialPoll } from "./lib/serialPoll";
import { AttendancePage } from "./pages/Attendance";
import { CamerasPage } from "./pages/Cameras";
import { EnrollmentPage } from "./pages/Enrollment";
import { HealthPage } from "./pages/Health";
import { RecordingsPage } from "./pages/Recordings";
import { RoomPage } from "./pages/Room";
import { TracePage } from "./pages/Trace";
import type { RecordingOpenRequest, SmartCampusStatus } from "./types";

type Page = "health" | "attendance" | "room" | "cameras" | "recordings" | "enrollment" | "trace";
type OverlayName = "boxes" | "pose" | "labels";

const nav: Array<{ page: Page; label: string }> = [
  { page: "health", label: "Health" },
  { page: "trace", label: "Trace" },
  { page: "cameras", label: "Cameras" },
  { page: "room", label: "Room" },
  { page: "attendance", label: "Attendance" },
  { page: "recordings", label: "Recordings" },
  { page: "enrollment", label: "Enrollment" },
];

interface ConnectionForm {
  remoteUrl: string;
  token: string;
}

export default function App() {
  const [page, setPage] = useState<Page>("health");
  const [visible, setVisible] = useState(() => document.visibilityState !== "hidden");
  const statusPollDelay = useRef(1000);
  statusPollDelay.current = page === "trace" ? 700 : 1000;
  const [status, setStatus] = useState<SmartCampusStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [connection, setConnectionForm] = useState<ConnectionForm>({ remoteUrl: "", token: "" });
  const [connectionReady, setConnectionReady] = useState(false);
  const [connectionRevision, setConnectionRevision] = useState(0);
  const [connectionOpen, setConnectionOpen] = useState(false);
  const [serviceWorking, setServiceWorking] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [overlayOverrides, setOverlayOverrides] = useState<Partial<Record<OverlayName, boolean>>>({});
  const [recordingOverlays, setRecordingOverlays] = useState<Record<OverlayName, boolean>>({
    boxes: true,
    pose: false,
    labels: true,
  });
  const overlayRequestId = useRef<Record<OverlayName, number>>({ boxes: 0, pose: 0, labels: 0 });
  const recordingRequestId = useRef(0);
  const connectionGeneration = useRef(0);
  const [recordingOpenRequest, setRecordingOpenRequest] = useState<RecordingOpenRequest | null>(null);
  const [recordingPreviewHost, setRecordingPreviewHost] = useState<HTMLDivElement | null>(null);

  useEffect(() => {
    const update = () => setVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function initialize() {
      const launch = await getLaunchConfig();
      const storedUrl = window.localStorage.getItem("smartcampus.remoteUrl");
      const usesDefaultLocal = launch.remoteUrl === "http://127.0.0.1:8765" || launch.remoteUrl === "127.0.0.1";
      const remoteUrl = usesDefaultLocal && storedUrl ? storedUrl : launch.remoteUrl;
      if (cancelled) return;
      try {
        const normalized = await setConnection(remoteUrl, launch.token);
        if (cancelled) return;
        connectionGeneration.current += 1;
        setConnectionForm({ remoteUrl: normalized.remoteUrl, token: launch.token });
        setConnectionRevision((value) => value + 1);
        setConnectionReady(true);
      } catch (error) {
        setConnectionError(error instanceof Error ? error.message : String(error));
        setConnectionForm({ remoteUrl, token: launch.token });
        setConnectionOpen(true);
      }
    }
    void initialize();
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!connectionReady || !visible) return;
    const generation = connectionGeneration.current;
    const stop = startSerialPoll(async (isCurrent) => {
      try {
        const next = await apiGet<SmartCampusStatus>("/api/v1/status");
        if (!isCurrent() || connectionGeneration.current !== generation) return;
        setStatus(next);
        setStatusError(null);
      } catch (error) {
        if (!isCurrent() || connectionGeneration.current !== generation) return;
        setStatus(null);
        setStatusError(error instanceof Error ? error.message : String(error));
      }
    }, () => statusPollDelay.current);
    return stop;
  }, [connectionReady, connectionRevision, visible]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 3500);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const running = text(status?.state).toLowerCase() === "running";
  const streams = record(status?.streams);
  const health = record(status?.health);
  const overlays = record(health.preview_overlays);
  const serverOverlay = (name: OverlayName): boolean => {
    if (name === "pose") return Boolean(overlays.pose);
    return overlays[name] !== false;
  };
  const overlayChecked = (name: OverlayName): boolean => overlayOverrides[name] ?? serverOverlay(name);

  useEffect(() => {
    setOverlayOverrides((current) => {
      let changed = false;
      const next = { ...current };
      (Object.keys(current) as OverlayName[]).forEach((name) => {
        if (current[name] === serverOverlay(name)) {
          delete next[name];
          changed = true;
        }
      });
      return changed ? next : current;
    });
  }, [overlays.boxes, overlays.pose, overlays.labels]);
  const cameraRoles = useMemo(() => ({
    A: text(record(record(streams.A).camera).role, "Inside").replace("_cam", "").replaceAll("_", " "),
    B: text(record(record(streams.B).camera).role, "Outside").replace("_cam", "").replaceAll("_", " "),
  }), [streams]);
  const livePreviewActive = visible && connectionReady && page !== "recordings";

  async function saveConnection(event: React.FormEvent) {
    event.preventDefault();
    connectionGeneration.current += 1;
    try {
      const normalized = await setConnection(connection.remoteUrl, connection.token);
      setConnectionForm({ remoteUrl: normalized.remoteUrl, token: connection.token });
      window.localStorage.setItem("smartcampus.remoteUrl", normalized.remoteUrl);
      setConnectionReady(true);
      setConnectionOpen(false);
      setConnectionError(null);
      setStatusError(null);
      setToast("Connection updated");
    } catch (error) {
      setConnectionError(error instanceof Error ? error.message : String(error));
    } finally {
      // Restart polling after either a successful switch or a rejected edit.
      // The generation bump above makes any old-device response stale before
      // the Tauri connection mutation completes.
      setConnectionRevision((value) => value + 1);
    }
  }

  async function runService(action: "start" | "stop" | "restart") {
    setServiceWorking(true);
    try {
      await serviceAction(action);
      setToast(`Engine ${action} request accepted`);
    } catch (error) {
      setToast(error instanceof Error ? error.message : String(error));
    } finally {
      setServiceWorking(false);
    }
  }

  async function toggleOverlay(name: OverlayName, enabled: boolean) {
    const requestId = overlayRequestId.current[name] + 1;
    overlayRequestId.current[name] = requestId;
    setOverlayOverrides((current) => ({ ...current, [name]: enabled }));
    try {
      await sendControl("preview.overlay.set", { name, enabled });
    } catch (error) {
      if (overlayRequestId.current[name] === requestId) {
        setOverlayOverrides((current) => {
          const next = { ...current };
          delete next[name];
          return next;
        });
      }
      setToast(error instanceof Error ? error.message : String(error));
    }
  }

  function openAttendanceFootage(person: string, occurredAt: number) {
    if (!Number.isFinite(occurredAt) || occurredAt <= 0) return;
    recordingRequestId.current += 1;
    setRecordingOpenRequest({ id: recordingRequestId.current, person, atMs: occurredAt * 1000 });
    setPage("recordings");
  }

  function setActiveOverlay(name: OverlayName, enabled: boolean) {
    if (page === "recordings") {
      setRecordingOverlays((current) => ({ ...current, [name]: enabled }));
      return;
    }
    void toggleOverlay(name, enabled);
  }

  const activeOverlayChecked = (name: OverlayName): boolean => (
    page === "recordings" ? recordingOverlays[name] : overlayChecked(name)
  );
  return (
    <div className="app-shell">
      <aside className={`camera-rail ${page === "recordings" ? "recording-rail" : ""}`}>
        {page === "recordings" ? (
          <div className="recording-rail-host" ref={setRecordingPreviewHost} />
        ) : (
          <div className="camera-stack">
            <CameraPreview slot="A" active={livePreviewActive} role={cameraRoles.A} className="rail-camera" resetKey={connectionRevision} />
            <CameraPreview slot="B" active={livePreviewActive} role={cameraRoles.B} className="rail-camera" resetKey={connectionRevision} />
          </div>
        )}
        <div className="rail-overlays" aria-label={page === "recordings" ? "Recording overlays" : "Preview overlays"}>
          <Switch checked={activeOverlayChecked("boxes")} onChange={(value) => setActiveOverlay("boxes", value)} label="Boxes" disabled={page !== "recordings" && !running} />
          <Switch checked={activeOverlayChecked("pose")} onChange={(value) => setActiveOverlay("pose", value)} label="Pose" disabled={page !== "recordings" && !running} />
          <Switch checked={activeOverlayChecked("labels")} onChange={(value) => setActiveOverlay("labels", value)} label="Names" disabled={page !== "recordings" && !running} />
        </div>
        <div className="rail-foot">
          <button className="connection-button" onClick={() => setConnectionOpen(true)}>
            <span className={`status-dot ${status ? "good" : statusError ? "bad" : "idle"}`} />
            <span><strong>{status ? "Jetson connected" : "Connection"}</strong><small>{connection.remoteUrl.replace(/^https?:\/\//, "") || "Not configured"}</small></span>
          </button>
        </div>
      </aside>

      <div className="app-main">
        <header className="topbar">
          <nav className="topnav" aria-label="SmartCampus pages">
            {nav.map((item) => (
              <button key={item.page} className={page === item.page ? "active" : ""} aria-current={page === item.page ? "page" : undefined} onClick={() => setPage(item.page)}>{item.label}</button>
            ))}
          </nav>
          <div className="topbar-actions">
            <button className="topbar-button" onClick={() => void openLcdWindow()}>LCD</button>
            <div className="topbar-state" title={statusError || undefined}>
              <span className={`status-dot ${running ? "good" : status ? "warn" : "bad"}`} />
              <span>{running ? "Running" : status ? text(status.state, "Idle") : "Offline"}</span>
            </div>
            <details className="engine-menu">
              <summary>Engine</summary>
              <div className="popover-menu">
                <button onClick={() => void runService("start")} disabled={serviceWorking}>Start</button>
                <button onClick={() => void runService("restart")} disabled={serviceWorking}>Restart</button>
                <button className="danger" onClick={() => void runService("stop")} disabled={serviceWorking}>Stop</button>
              </div>
            </details>
          </div>
        </header>
        <div className="content-scroll page-stack">
          <div className={`page-pane ${page === "health" ? "active" : ""}`} aria-hidden={page !== "health"}>
            {page === "health" && <HealthPage status={status} />}
          </div>
          {connectionReady && (
            <>
              <div className={`page-pane ${page === "attendance" ? "active" : ""}`} aria-hidden={page !== "attendance"}>
                <AttendancePage key={`attendance-${connectionRevision}`} status={status} active={visible && page === "attendance"} onOpenRecording={openAttendanceFootage} />
              </div>
              <div className={`page-pane ${page === "room" ? "active" : ""}`} aria-hidden={page !== "room"}>
                <RoomPage key={`room-${connectionRevision}`} active={visible && page === "room"} />
              </div>
              <div className={`page-pane ${page === "cameras" ? "active" : ""}`} aria-hidden={page !== "cameras"}>
                <CamerasPage key={`cameras-${connectionRevision}`} status={status} active={visible && page === "cameras"} />
              </div>
              <div className={`page-pane ${page === "recordings" ? "active" : ""}`} aria-hidden={page !== "recordings"}>
                <RecordingsPage
                  key={`recordings-${connectionRevision}`}
                  active={visible && page === "recordings"}
                  status={status}
                  showBoxes={recordingOverlays.boxes}
                  showPose={recordingOverlays.pose}
                  showLabels={recordingOverlays.labels}
                  openRequest={recordingOpenRequest}
                  previewHost={recordingPreviewHost}
                />
              </div>
              <div className={`page-pane ${page === "enrollment" ? "active" : ""}`} aria-hidden={page !== "enrollment"}>
                <EnrollmentPage key={`enrollment-${connectionRevision}`} status={status} />
              </div>
              <div className={`page-pane ${page === "trace" ? "active" : ""}`} aria-hidden={page !== "trace"}>
                {page === "trace" && <TracePage status={status} />}
              </div>
            </>
          )}
        </div>
      </div>

      {connectionOpen && (
        <div className="modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget && connectionReady) setConnectionOpen(false); }}>
          <form className="connection-modal" onSubmit={(event) => void saveConnection(event)}>
            <h2>Connect to SmartCampus</h2>
            <label><span>Jetson address</span><input autoFocus value={connection.remoteUrl} placeholder="jetson-host:8765" onChange={(event) => setConnectionForm((value) => ({ ...value, remoteUrl: event.target.value }))} /></label>
            <label><span>Access token <small>optional</small></span><input type="password" value={connection.token} placeholder="Bearer token" onChange={(event) => setConnectionForm((value) => ({ ...value, token: event.target.value }))} /></label>
            {connectionError && <div className="connection-error">{connectionError}</div>}
            <div className="modal-actions">{connectionReady && <button type="button" className="secondary-button" onClick={() => setConnectionOpen(false)}>Cancel</button>}<button className="primary-button" type="submit">Connect</button></div>
          </form>
        </div>
      )}

      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
