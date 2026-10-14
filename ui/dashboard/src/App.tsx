import { useEffect, useMemo, useRef, useState } from "react";
import { apiGet, getLaunchConfig, sendControl, serviceAction, setConnection } from "./api";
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
import type { RecordingOpenRequest, SmartCampusStatus } from "./types";

type Page = "health" | "attendance" | "room" | "cameras" | "recordings" | "enrollment";
type RecordingOverlayName = "boxes" | "pose" | "labels";
type OverlayName = RecordingOverlayName | "diagnostics";

const nav: Array<{ page: Page; label: string }> = [
  { page: "health", label: "Health" },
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
  const [status, setStatus] = useState<SmartCampusStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [connection, setConnectionForm] = useState<ConnectionForm>({ remoteUrl: "", token: "" });
  const [connectionReady, setConnectionReady] = useState(false);
  const [connectionRevision, setConnectionRevision] = useState(0);
  const [connectionOpen, setConnectionOpen] = useState(false);
  const [lcdOpen, setLcdOpen] = useState(false);
  const [serviceWorking, setServiceWorking] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [overlayOverrides, setOverlayOverrides] = useState<Partial<Record<OverlayName, boolean>>>({});
  const [recordingOverlays, setRecordingOverlays] = useState<Record<RecordingOverlayName, boolean>>({
    boxes: true,
    pose: false,
    labels: true,
  });
  const overlayRequestId = useRef<Record<OverlayName, number>>({ boxes: 0, pose: 0, labels: 0, diagnostics: 0 });
  const recordingRequestId = useRef(0);
  const connectionGeneration = useRef(0);
  const lcdDialog = useRef<HTMLDialogElement>(null);
  const [recordingOpenRequest, setRecordingOpenRequest] = useState<RecordingOpenRequest | null>(null);
  const [recordingPreviewHost, setRecordingPreviewHost] = useState<HTMLDivElement | null>(null);

  useEffect(() => {
    const update = () => setVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, []);

  useEffect(() => {
    if (lcdOpen && lcdDialog.current && !lcdDialog.current.open) lcdDialog.current.showModal();
  }, [lcdOpen]);

  useEffect(() => {
    let cancelled = false;
    async function initialize() {
      const launch = await getLaunchConfig();
      if (cancelled) return;
      try {
        const normalized = await setConnection(launch.remoteUrl, launch.token);
        if (cancelled) return;
        connectionGeneration.current += 1;
        setConnectionForm({ remoteUrl: normalized.remoteUrl, token: launch.token });
        setConnectionRevision((value) => value + 1);
        setConnectionReady(true);
      } catch (error) {
        setConnectionError(error instanceof Error ? error.message : String(error));
        setConnectionForm(launch);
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
    }, 1000);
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
    if (name === "pose" || name === "diagnostics") return Boolean(overlays[name]);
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
  }, [overlays.boxes, overlays.pose, overlays.labels, overlays.diagnostics]);
  const cameraRoles = useMemo(() => ({
    A: text(record(record(streams.A).camera).role, "Inside").replace("_cam", "").replaceAll("_", " "),
    B: text(record(record(streams.B).camera).role, "Outside").replace("_cam", "").replaceAll("_", " "),
  }), [streams]);
  const livePreviewActive = visible && connectionReady && page !== "recordings";
  const insideSignal = record(record(streams.A).detector_signal);
  const insideLowLight = running && insideSignal.enabled === true && insideSignal.usable === false;

  async function saveConnection(event: React.FormEvent) {
    event.preventDefault();
    connectionGeneration.current += 1;
    try {
      const normalized = await setConnection(connection.remoteUrl, connection.token);
      setConnectionForm({ remoteUrl: normalized.remoteUrl, token: connection.token });
      setConnectionReady(true);
      setConnectionOpen(false);
      setConnectionError(null);
      setStatusError(null);
      setToast("Connection updated");
    } catch (error) {
      setConnectionError(error instanceof Error ? error.message : String(error));
    } finally {
      // Restart polling after either an accepted token update or a rejected edit.
      // The generation bump above makes any earlier response stale.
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

  function openAttendanceFootage(
    person: string,
    occurredAt: number,
    recording?: { sessionId?: string | null; atSeconds?: number | null },
  ) {
    if (!Number.isFinite(occurredAt) || occurredAt <= 0) return;
    recordingRequestId.current += 1;
    setRecordingOpenRequest({
      id: recordingRequestId.current,
      person,
      atMs: occurredAt * 1000,
      sessionId: recording?.sessionId || undefined,
      atSeconds: recording?.atSeconds ?? undefined,
    });
    setPage("recordings");
  }

  function openGalleryFootage(
    encounterId: string,
    startedAt: string | number,
    sessionId: string,
    atSeconds: number,
  ) {
    const startedAtMs = new Date(startedAt).getTime();
    if (!Number.isFinite(startedAtMs) || !sessionId || !Number.isFinite(atSeconds)) return;
    recordingRequestId.current += 1;
    setRecordingOpenRequest({
      id: recordingRequestId.current,
      person: `Encounter ${encounterId}`,
      atMs: startedAtMs + Math.max(0, atSeconds) * 1000,
      sessionId,
      atSeconds: Math.max(0, atSeconds),
    });
    setPage("recordings");
  }

  function setActiveOverlay(name: RecordingOverlayName, enabled: boolean) {
    if (page === "recordings") {
      setRecordingOverlays((current) => ({ ...current, [name]: enabled }));
      return;
    }
    void toggleOverlay(name, enabled);
  }

  const activeOverlayChecked = (name: RecordingOverlayName): boolean => (
    page === "recordings" ? recordingOverlays[name] : overlayChecked(name)
  );
  return (
    <div className="app-shell">
      <aside className={`camera-rail ${page === "recordings" ? "recording-rail" : ""}`}>
        {page === "recordings" ? (
          <div className="recording-rail-host" ref={setRecordingPreviewHost} />
        ) : (
          <div className="camera-stack">
            <CameraPreview slot="A" active={livePreviewActive} role={cameraRoles.A} className="rail-camera" resetKey={connectionRevision} notice={insideLowLight ? "Low light · Inside footage skipped" : undefined} />
            <CameraPreview slot="B" active={livePreviewActive} role={cameraRoles.B} className="rail-camera" resetKey={connectionRevision} />
          </div>
        )}
        <div className="rail-overlays" aria-label={page === "recordings" ? "Recording overlays" : "Preview overlays"} title={page === "recordings" ? undefined : "These controls change the shared live preview for all viewers."}>
          <Switch checked={activeOverlayChecked("boxes")} onChange={(value) => setActiveOverlay("boxes", value)} label="Boxes" disabled={page !== "recordings" && !running} />
          <Switch checked={activeOverlayChecked("pose")} onChange={(value) => setActiveOverlay("pose", value)} label="Pose" disabled={page !== "recordings" && !running} />
          <Switch checked={activeOverlayChecked("labels")} onChange={(value) => setActiveOverlay("labels", value)} label="Names" disabled={page !== "recordings" && !running} />
          {page !== "recordings" && <Switch checked={overlayChecked("diagnostics")} onChange={(enabled) => {
            void toggleOverlay("diagnostics", enabled);
          }} label="Diagnostics" title="Live evidence only. Cyan corners: YOLO candidates. White boxes: tracker IDs. Face/PAD values are the latest attempts, not confidence in a retained name. Two recent ID changes are shown for up to 12 seconds." disabled={!running} />}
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
            <button className={`topbar-button ${lcdOpen ? "active" : ""}`} aria-haspopup="dialog" aria-expanded={lcdOpen} onClick={() => setLcdOpen((prev) => !prev)}>LCD</button>
            <button className="topbar-state" aria-label="Connection settings" title={statusError || "Connection settings"} onClick={() => setConnectionOpen(true)}>
              <span className={`status-dot ${running ? "good" : status ? "warn" : "bad"}`} />
              <span>{running ? "Running" : status ? text(status.state, "Idle") : "Offline"}</span>
            </button>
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
                <EnrollmentPage
                  key={`enrollment-${connectionRevision}`}
                  status={status}
                  pageActive={visible && page === "enrollment"}
                  onOpenGalleryRecording={openGalleryFootage}
                />
              </div>
            </>
          )}
        </div>
      </div>

      {connectionOpen && (
        <div className="modal-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget && connectionReady) setConnectionOpen(false); }}>
          <form className="connection-modal" onSubmit={(event) => void saveConnection(event)}>
            <h2>Connect to SmartCampus</h2>
            <label><span>Jetson address</span><input value={connection.remoteUrl} readOnly /></label>
            <label><span>Access token <small>optional</small></span><input autoFocus type="password" value={connection.token} placeholder="Bearer token" onChange={(event) => setConnectionForm((value) => ({ ...value, token: event.target.value }))} /></label>
            {connectionError && <div className="connection-error">{connectionError}</div>}
            <div className="modal-actions">{connectionReady && <button type="button" className="secondary-button" onClick={() => setConnectionOpen(false)}>Cancel</button>}<button className="primary-button" type="submit">Connect</button></div>
          </form>
        </div>
      )}

      {lcdOpen && (
        <dialog ref={lcdDialog} className="lcd-modal" aria-label="Jetson screen" onClose={() => setLcdOpen(false)} onClick={(event) => { if (event.target === event.currentTarget) setLcdOpen(false); }}>
          <header className="lcd-modal-header">
            <span>LCD</span>
            <button type="button" className="text-button" onClick={() => setLcdOpen(false)}>Close</button>
          </header>
          <div className="lcd-modal-body">
            <CameraPreview
              slot="TERMINAL"
              active={lcdOpen && visible}
              role="Jetson screen"
              showCaption={false}
              resetKey={connectionRevision}
            />
          </div>
        </dialog>
      )}

      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
