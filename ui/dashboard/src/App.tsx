import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  apiGet,
  getLaunchConfig,
  sendControl,
  serviceAction,
  setConnection,
  unlockSharedViewer,
  type DashboardBootstrap,
} from "./api";
import { CameraPreview } from "./components/CameraPreview";
import { DisplayControls } from "./components/DisplayControls";
import { Switch } from "./components/Controls";
import { record, text } from "./lib/data";
import { startSerialPoll } from "./lib/serialPoll";
import { AttendancePage } from "./pages/Attendance";
import { CamerasPage } from "./pages/Cameras";
import { CandidateProfilesPage } from "./pages/CandidateProfiles";
import { EnrollmentPage } from "./pages/Enrollment";
import { HealthPage } from "./pages/Health";
import { RecordingsPage } from "./pages/Recordings";
import { RoomPage } from "./pages/Room";
import type { RecordingOpenRequest, SmartCampusStatus } from "./types";

type Page = "health" | "attendance" | "room" | "cameras" | "recordings" | "enrollment" | "profiles";
type RecordingOverlayName = "boxes" | "pose" | "labels";
type OverlayName = RecordingOverlayName | "diagnostics";

const nav: Array<{ page: Page; label: string }> = [
  { page: "health", label: "Health" },
  { page: "cameras", label: "Cameras" },
  { page: "room", label: "Room" },
  { page: "attendance", label: "Attendance" },
  { page: "recordings", label: "Recordings" },
  { page: "enrollment", label: "Enrollment" },
  { page: "profiles", label: "Profiles" },
];

interface ConnectionForm {
  remoteUrl: string;
  token: string;
}

export default function App() {
  const [page, setPage] = useState<Page>("health");
  const [bootstrap, setBootstrap] = useState<DashboardBootstrap | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() => (
    window.localStorage.getItem("smartcampus.theme") === "dark" ? "dark" : "light"
  ));
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [railCamera, setRailCamera] = useState<"A" | "B">("A");
  const [reviewing, setReviewing] = useState(false);
  const [compactRail, setCompactRail] = useState(() => window.matchMedia("(max-width: 899px)").matches);
  const [visible, setVisible] = useState(() => document.visibilityState !== "hidden");
  const [status, setStatus] = useState<SmartCampusStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [connection, setConnectionForm] = useState<ConnectionForm>({ remoteUrl: "", token: "" });
  const [connectionReady, setConnectionReady] = useState(false);
  const [viewerCode, setViewerCode] = useState("");
  const [viewerCodeError, setViewerCodeError] = useState<string | null>(null);
  const [viewerCodeWorking, setViewerCodeWorking] = useState(false);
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
  const navRoot = useRef<HTMLElement>(null);
  const mainRoot = useRef<HTMLElement>(null);
  const [navIndicator, setNavIndicator] = useState({ left: 0, width: 0 });
  const [recordingOpenRequest, setRecordingOpenRequest] = useState<RecordingOpenRequest | null>(null);
  const [recordingPreviewHost, setRecordingPreviewHost] = useState<HTMLDivElement | null>(null);

  useEffect(() => {
    const update = () => setVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", update);
    return () => document.removeEventListener("visibilitychange", update);
  }, []);

  useEffect(() => {
    const media = window.matchMedia("(max-width: 899px)");
    const update = () => setCompactRail(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("smartcampus.theme", theme);
  }, [theme]);

  useLayoutEffect(() => {
    const body = document.body;
    body.classList.add("is-intro");
    const timer = window.setTimeout(() => body.classList.remove("is-intro"), 2600);
    return () => {
      window.clearTimeout(timer);
      body.classList.remove("is-intro");
    };
  }, []);

  useLayoutEffect(() => {
    const main = mainRoot.current;
    const active = main?.querySelector<HTMLElement>(".page-pane.active");
    if (!main || !active) return;

    active.querySelectorAll<HTMLElement>(".card,.hl-hero,.hl-levels").forEach((element, index) => {
      element.style.setProperty("--i", String(Math.min(index, 8)));
    });
    active.querySelectorAll<HTMLElement>(".cal-day").forEach((element, index) => {
      element.style.setProperty("--j", String(index));
    });
    active.scrollTop = 0;

    main.classList.remove("is-entering");
    void main.offsetHeight;
    main.classList.add("is-entering");
    const timer = window.setTimeout(() => main.classList.remove("is-entering"), 1300);
    return () => window.clearTimeout(timer);
  }, [page, connectionReady]);

  useEffect(() => {
    const navElement = navRoot.current;
    if (!navElement) return;
    const update = () => {
      const selected = navElement.querySelector<HTMLElement>('.nav-tab[aria-selected="true"]');
      if (!selected) return;
      setNavIndicator({
        left: selected.offsetLeft + 14,
        width: Math.max(0, selected.offsetWidth - 28),
      });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(navElement);
    return () => observer.disconnect();
  }, [page]);

  useEffect(() => {
    if (lcdOpen && lcdDialog.current && !lcdDialog.current.open) lcdDialog.current.showModal();
  }, [lcdOpen]);

  useEffect(() => {
    let cancelled = false;
    async function initialize() {
      const launch = await getLaunchConfig();
      let detectedProfile: DashboardBootstrap | null = null;
      if (cancelled) return;
      try {
        const profile = await apiGet<DashboardBootstrap>("/api/v1/bootstrap");
        detectedProfile = profile;
        if (cancelled) return;
        setBootstrap(profile);
        const firstPage = profile.pages.find((value): value is Page => nav.some((item) => item.page === value));
        if (firstPage && !profile.pages.includes(page)) setPage(firstPage);
        const normalized = await setConnection(launch.remoteUrl, launch.token);
        if (cancelled) return;
        connectionGeneration.current += 1;
        setConnectionForm({ remoteUrl: normalized.remoteUrl, token: launch.token });
        setConnectionRevision((value) => value + 1);
        setConnectionReady(true);
      } catch (error) {
        setConnectionError(error instanceof Error ? error.message : String(error));
        setConnectionForm(launch);
        setConnectionOpen(detectedProfile?.profile !== "shared");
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
        if (bootstrap?.profile === "shared" && /unauthorized/i.test(String(error))) {
          setConnectionReady(false);
          setViewerCodeError("Your viewing session ended. Enter the code again.");
        }
      }
    }, 1000);
    return stop;
  }, [bootstrap?.profile, connectionReady, connectionRevision, visible]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 3500);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const running = text(status?.state).toLowerCase() === "running";
  const allowedPages = bootstrap?.pages ?? nav.map((item) => item.page);
  const availableNav = nav.filter((item) => allowedPages.includes(item.page));
  const capability = bootstrap?.capabilities;
  const pageAllowed = (value: Page) => allowedPages.includes(value);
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
  const livePreviewActive = visible && connectionReady && !reviewing;
  const insideSignal = record(record(streams.A).detector_signal);
  const insideLowLight = running && insideSignal.enabled === true && insideSignal.usable === false;
  const outsideExposure = record(record(streams.B).exposure);
  const outsideLowLight = running && outsideExposure.adaptive_exposure_firmware_low_light_active === true;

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

  async function unlockViewer(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!viewerCode.trim() || viewerCodeWorking) return;
    setViewerCodeWorking(true);
    setViewerCodeError(null);
    try {
      await unlockSharedViewer(viewerCode);
      const normalized = await setConnection(window.location.origin, "");
      connectionGeneration.current += 1;
      setConnectionForm({ remoteUrl: normalized.remoteUrl, token: "" });
      setConnectionRevision((value) => value + 1);
      setConnectionReady(true);
      setConnectionError(null);
      setViewerCode("");
    } catch (error) {
      setViewerCodeError(error instanceof Error ? error.message : "Could not unlock viewer");
    } finally {
      setViewerCodeWorking(false);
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

  async function openAttendanceFootage(
    person: string,
    occurredAt: number,
    recording?: { sessionId?: string | null; atSeconds?: number | null },
  ) {
    if (!Number.isFinite(occurredAt) || occurredAt <= 0) return;
    const id = ++recordingRequestId.current;
    let sessionId = String(recording?.sessionId ?? "").trim();
    let atSeconds = recording?.atSeconds == null ? NaN : Number(recording.atSeconds);
    if (!sessionId || !Number.isFinite(atSeconds) || atSeconds < 0) {
      try {
        const located = await apiGet<{
          available: boolean;
          session_id?: string;
          at_seconds?: number;
        }>(`/api/v1/recordings/locate?at=${encodeURIComponent(String(occurredAt))}`);
        if (recordingRequestId.current !== id) return;
        sessionId = String(located.session_id ?? "").trim();
        atSeconds = located.at_seconds == null ? NaN : Number(located.at_seconds);
        if (!located.available || !sessionId || !Number.isFinite(atSeconds) || atSeconds < 0) {
          setToast("Footage for this attendance event is no longer retained.");
          return;
        }
      } catch (error) {
        if (recordingRequestId.current !== id) return;
        setToast(error instanceof Error ? error.message : String(error));
        return;
      }
    }
    setRecordingOpenRequest({
      id,
      exact: true,
      person,
      atMs: occurredAt * 1000,
      sessionId,
      atSeconds,
    });
    setReviewing(true);
  }

  function reviewAtTime(atMs: number, autoplay = true) {
    if (!Number.isFinite(atMs) || atMs <= 0) return;
    recordingRequestId.current += 1;
    setRecordingOpenRequest({
      id: recordingRequestId.current,
      exact: false,
      autoplay,
      atMs,
    });
    setReviewing(true);
  }

  function setActiveOverlay(name: RecordingOverlayName, enabled: boolean) {
    if (reviewing) {
      setRecordingOverlays((current) => ({ ...current, [name]: enabled }));
      return;
    }
    void toggleOverlay(name, enabled);
  }

  const activeOverlayChecked = (name: RecordingOverlayName): boolean => (
    reviewing ? recordingOverlays[name] : overlayChecked(name)
  );
  const issueCount = (insideLowLight ? 1 : 0) + (outsideLowLight ? 1 : 0) + (statusError ? 1 : 0);
  const shortLabel = (item: Page) => ({
    attendance: "Attend.",
    recordings: "Records",
    enrollment: "Enroll",
    profiles: "Profiles",
  } as Partial<Record<Page, string>>)[item];
  const viewerLocked = bootstrap?.profile === "shared" && !connectionReady;

  return (
    <>
      <div className={`app ${viewerLocked ? "is-viewer-locked" : ""}`}>
        <aside className={`rail ${railCollapsed ? "is-collapsed" : ""}`} data-cam={railCamera} aria-label="Cameras and timeline">
          <div className="rail-mobile">
            <button className="rail-toggle" type="button" aria-expanded={!railCollapsed} onClick={() => setRailCollapsed((value) => !value)}>
              Cameras <span aria-hidden="true">⌄</span>
            </button>
            <div className="seg rail-cam-seg" role="group" aria-label="Camera">
              <button type="button" aria-pressed={railCamera === "A"} onClick={() => setRailCamera("A")}>Inside</button>
              <button type="button" aria-pressed={railCamera === "B"} onClick={() => setRailCamera("B")}>Outside</button>
            </div>
          </div>

          <div className="cams" hidden={reviewing}>
              {(["A", "B"] as const).map((slot) => (
                <div className="cam-wrap" data-cam={slot} key={slot}>
                  <div className="cam-frame" id={"frame-" + slot}>
                    <CameraPreview
                      slot={slot}
                      active={livePreviewActive && (!compactRail || (!railCollapsed && railCamera === slot))}
                      role={cameraRoles[slot]}
                      showCaption={false}
                      className="design-camera"
                      resetKey={connectionRevision}
                      notice={slot === "A" && insideLowLight
                        ? "Low light · Inside footage skipped"
                        : slot === "B" && outsideLowLight ? "Low light · Sensor noise limits detail" : undefined}
                    />
                  </div>
                  <div className="cam-label"><b>Camera {slot}</b><span>{cameraRoles[slot]}</span></div>
                </div>
              ))}
          </div>
          <div className={`recording-rail-host ${reviewing ? "" : "is-live"}`} ref={setRecordingPreviewHost} />

          {(reviewing ? capability?.recording_overlays !== false : capability?.live_overlays !== false) && (
            <div className="rail-toggles" aria-label={reviewing ? "Recording overlays" : "Preview overlays"}>
            <Switch checked={activeOverlayChecked("boxes")} onChange={(value) => setActiveOverlay("boxes", value)} label="Boxes" disabled={!reviewing && !running} />
            <Switch checked={activeOverlayChecked("pose")} onChange={(value) => setActiveOverlay("pose", value)} label="Pose" disabled={!reviewing && !running} />
            <Switch checked={activeOverlayChecked("labels")} onChange={(value) => setActiveOverlay("labels", value)} label="Names" disabled={!reviewing && !running} />
            {!reviewing && (
              <Switch
                checked={overlayChecked("diagnostics")}
                onChange={(enabled) => void toggleOverlay("diagnostics", enabled)}
                label="Diagnostics"
                title="Live evidence only. Cyan corners are detector candidates; white boxes are tracker IDs."
                disabled={!running}
              />
            )}
          </div>
          )}
        </aside>

        <section className="stage">
          <nav className="nav" ref={navRoot} role="tablist" aria-label="Sections">
            {viewerLocked && <span className="viewer-nav-label">SmartCampus / Public viewer</span>}
            {availableNav.map((item) => {
              const short = shortLabel(item.page);
              const selected = page === item.page;
              return (
                <button
                  key={item.page}
                  id={`tab-${item.page}`}
                  className="nav-tab"
                  role="tab"
                  aria-selected={selected}
                  tabIndex={selected ? 0 : -1}
                  data-issue={item.page === "health" && issueCount > 0 ? "" : undefined}
                  onClick={() => setPage(item.page)}
                  onKeyDown={(event) => {
                    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
                    event.preventDefault();
                    const current = availableNav.findIndex((entry) => entry.page === page);
                    const next = event.key === "Home"
                      ? 0
                      : event.key === "End"
                        ? availableNav.length - 1
                        : (current + (event.key === "ArrowRight" ? 1 : -1) + availableNav.length) % availableNav.length;
                    const nextPage = availableNav[next].page;
                    setPage(nextPage);
                    window.requestAnimationFrame(() => document.getElementById(`tab-${nextPage}`)?.focus());
                  }}
                >
                  {short ? <><span className="long">{item.label}</span><span className="short">{short}</span></> : item.label}
                </button>
              );
            })}
            <i className="nav-ind" style={{ left: navIndicator.left, width: navIndicator.width }} />
            <div className="nav-status">
              <button
                className="nav-theme"
                type="button"
                onClick={() => setTheme((value) => value === "dark" ? "light" : "dark")}
                aria-label={theme === "dark" ? "Use light theme" : "Use dark theme"}
                title={theme === "dark" ? "Use light theme" : "Use dark theme"}
              >
                {theme === "dark" ? "Light" : "Dark"}
              </button>
              {capability?.lcd !== false && <button type="button" onClick={() => setLcdOpen(true)}>LCD</button>}
              {pageAllowed("health") ? (
                <details className="engine-menu issue-menu">
                  <summary className="nav-issue">
                    <i className={`dot ${issueCount ? "dot--warn dot--live" : "dot--live"}`} />
                    {issueCount ? `${issueCount} issue${issueCount === 1 ? "" : "s"}` : "Running"}
                  </summary>
                  <div className="popover-menu issue-details" role="status">
                    {insideLowLight && <p><b>Inside camera: low light</b><br />Inside vision and footage capture are paused until the room is bright enough.</p>}
                    {outsideLowLight && <p><b>Outside camera: low light</b><br />The sensor is using low-light exposure. Colored noise is present before video encoding, so more bitrate cannot recover missing image detail.</p>}
                    {statusError && <p><b>Connection</b><br />{statusError}</p>}
                    {!issueCount && <p>No current camera or connection issues.</p>}
                    <button type="button" onClick={() => setPage("health")}>Open health</button>
                  </div>
                </details>
              ) : (
                <span className="nav-issue"><i className="dot dot--live" />{running ? "Running" : "Unavailable"}</span>
              )}
              {capability?.service_control !== false && <details className="engine-menu">
                <summary>Engine</summary>
                <div className="popover-menu">
                  <button onClick={() => void runService("start")} disabled={serviceWorking}>Start</button>
                  <button onClick={() => void runService("restart")} disabled={serviceWorking}>Restart</button>
                  <button className="danger" onClick={() => void runService("stop")} disabled={serviceWorking}>Stop</button>
                </div>
              </details>}
            </div>
          </nav>

          <main ref={mainRoot} className="main page-stack" role="tabpanel" aria-labelledby={`tab-${page}`}>
            {bootstrap?.profile === "shared" && !connectionReady && (
              <div className="page-pane active">
                <section className="card">
                  <header className="card-h"><b>SmartCampus viewer</b><span className="card-m">Secure access</span></header>
                  <div className="hl-body viewer-access">
                    <h2>Watch SmartCampus</h2>
                    <p>Enter the four-digit code to see live cameras, system health, attendance, and saved footage. Video starts when you watch.</p>
                    <form onSubmit={(event) => void unlockViewer(event)}>
                      <label htmlFor="viewer-access-code">4-digit viewing code</label>
                      <input
                        id="viewer-access-code"
                        type="password"
                        value={viewerCode}
                        maxLength={4}
                        minLength={4}
                        inputMode="numeric"
                        pattern="[0-9]{4}"
                        autoComplete="off"
                        spellCheck={false}
                        placeholder="Enter 4 digits"
                        onChange={(event) => { setViewerCode(event.target.value); setViewerCodeError(null); }}
                        required
                      />
                      <button type="submit" className="primary-button" disabled={viewerCodeWorking || !viewerCode.trim()}>
                        {viewerCodeWorking ? "Connecting..." : "Open dashboard"}
                      </button>
                    </form>
                    {viewerCodeError && <p role="alert" className="connection-error">{viewerCodeError}</p>}
                    <small>The viewing session lasts up to 12 hours. This code is not kept in your browser's local storage or URL.</small>
                  </div>
                </section>
              </div>
            )}
            {pageAllowed("health") && (connectionReady || bootstrap?.profile !== "shared") && <div className={`page-pane ${page === "health" ? "active" : ""}`} aria-hidden={page !== "health"}>
              {page === "health" && <HealthPage status={status} loading={status == null && statusError == null} />}
            </div>}
            {connectionReady && (
              <>
                {pageAllowed("attendance") && <div className={`page-pane ${page === "attendance" ? "active" : ""}`} aria-hidden={page !== "attendance"}>
                  <AttendancePage key={`attendance-${connectionRevision}`} status={status} active={visible && page === "attendance"} onOpenRecording={openAttendanceFootage} />
                </div>}
                {pageAllowed("room") && <div className={`page-pane ${page === "room" ? "active" : ""}`} aria-hidden={page !== "room"}>
                  <RoomPage key={`room-${connectionRevision}`} active={visible && page === "room"} />
                </div>}
                {pageAllowed("cameras") && <div className={`page-pane ${page === "cameras" ? "active" : ""}`} aria-hidden={page !== "cameras"}>
                  <CamerasPage key={`cameras-${connectionRevision}`} status={status} active={visible && page === "cameras"} />
                </div>}
                {pageAllowed("recordings") && <div className={`page-pane ${page === "recordings" ? "active" : ""}`} aria-hidden={page !== "recordings"}>
                  <RecordingsPage
                    key={`recordings-${connectionRevision}`}
                    active={visible && connectionReady}
                    pageActive={visible && page === "recordings"}
                    status={status}
                    showBoxes={recordingOverlays.boxes}
                    showPose={recordingOverlays.pose}
                    showLabels={recordingOverlays.labels}
                    live={!reviewing}
                    openRequest={recordingOpenRequest}
                    previewHost={recordingPreviewHost}
                    onRequestReview={reviewAtTime}
                    onReviewDay={() => {
                      setRecordingOpenRequest(null);
                      setReviewing(true);
                    }}
                    onReturnLive={() => setReviewing(false)}
                    canEditIdentity={capability?.recording_identity_edit !== false}
                    showStorageDetails={capability?.storage_details !== false}
                  />
                </div>}
                {pageAllowed("enrollment") && <div className={`page-pane ${page === "enrollment" ? "active" : ""}`} aria-hidden={page !== "enrollment"}>
                  <EnrollmentPage key={`enrollment-${connectionRevision}`} status={status} />
                </div>}
                {pageAllowed("profiles") && <div className={`page-pane ${page === "profiles" ? "active" : ""}`} aria-hidden={page !== "profiles"}>
                  <CandidateProfilesPage key={`profiles-${connectionRevision}`} active={visible && page === "profiles"} status={status} />
                </div>}
              </>
            )}
          </main>
        </section>
      </div>

      {connectionOpen && bootstrap?.profile !== "shared" && (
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
          <DisplayControls key={connectionRevision} active={lcdOpen && visible && connectionReady} />
          <div className="lcd-modal-body">
            <CameraPreview slot="TERMINAL" active={lcdOpen && visible} role="Jetson screen" showCaption={false} resetKey={connectionRevision} />
          </div>
        </dialog>
      )}

      {toast && <div className="toast" role="status">{toast}</div>}
    </>
  );
}
