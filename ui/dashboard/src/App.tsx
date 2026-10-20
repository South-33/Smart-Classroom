import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { apiGet, getLaunchConfig, sendControl, serviceAction, setConnection } from "./api";
import { CameraPreview } from "./components/CameraPreview";
import { DisplayControls } from "./components/DisplayControls";
import { Switch } from "./components/Controls";
import { record, text } from "./lib/data";
import { siteDayStartMs, siteDayValue } from "./lib/siteTime";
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
  { page: "profiles", label: "Unnamed profiles" },
];

interface ConnectionForm {
  remoteUrl: string;
  token: string;
}

export default function App() {
  const [page, setPage] = useState<Page>("health");
  const [theme, setTheme] = useState<"light" | "dark">(() => (
    window.localStorage.getItem("smartcampus.theme") === "dark" ? "dark" : "light"
  ));
  const [railCollapsed, setRailCollapsed] = useState(false);
  const [railCamera, setRailCamera] = useState<"A" | "B">("A");
  const [railMode, setRailMode] = useState<"live" | "recorded">("live");
  const [compactRail, setCompactRail] = useState(() => window.matchMedia("(max-width: 899px)").matches);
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
  const navRoot = useRef<HTMLElement>(null);
  const mainRoot = useRef<HTMLElement>(null);
  const [navIndicator, setNavIndicator] = useState({ left: 0, width: 0 });
  const [recordingOpenRequest, setRecordingOpenRequest] = useState<RecordingOpenRequest | null>(null);
  const [recordingPreviewHost, setRecordingPreviewHost] = useState<HTMLDivElement | null>(null);
  const [liveSeeking, setLiveSeeking] = useState(false);
  const [liveScrubMs, setLiveScrubMs] = useState(() => Date.now());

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
  const livePreviewActive = visible && connectionReady && railMode === "live";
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
    setRailMode("recorded");
  }

  function openLiveDvr(atMs: number) {
    const now = Date.now();
    if (!Number.isFinite(atMs) || atMs >= now - 1500) {
      setLiveSeeking(false);
      setLiveScrubMs(now);
      return;
    }
    recordingRequestId.current += 1;
    setRecordingOpenRequest({
      id: recordingRequestId.current,
      atMs,
    });
    setLiveSeeking(false);
    setRailMode("recorded");
  }

  function setActiveOverlay(name: RecordingOverlayName, enabled: boolean) {
    if (railMode === "recorded") {
      setRecordingOverlays((current) => ({ ...current, [name]: enabled }));
      return;
    }
    void toggleOverlay(name, enabled);
  }

  const activeOverlayChecked = (name: RecordingOverlayName): boolean => (
    railMode === "recorded" ? recordingOverlays[name] : overlayChecked(name)
  );
  const liveNowMs = Date.now();
  const liveDayStartMs = siteDayStartMs(siteDayValue()) ?? liveNowMs - 10 * 60 * 60 * 1000;
  const liveWindowStartMs = Math.max(liveDayStartMs, liveNowMs - 10 * 60 * 60 * 1000);
  const liveWindowSeconds = Math.max(1, (liveNowMs - liveWindowStartMs) / 1000);
  const livePositionMs = liveSeeking
    ? Math.max(liveWindowStartMs, Math.min(liveNowMs, liveScrubMs))
    : liveNowMs;
  const livePositionPct = Math.max(0, Math.min(100, (livePositionMs - liveWindowStartMs) / Math.max(1, liveNowMs - liveWindowStartMs) * 100));
  const liveClock = (value: number) => new Intl.DateTimeFormat(undefined, {
    timeZone: "Asia/Phnom_Penh",
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(value));
  const issueCount = (insideLowLight ? 1 : 0) + (statusError ? 1 : 0);
  const shortLabel = (item: Page) => ({
    attendance: "Attend.",
    recordings: "Records",
    enrollment: "Enroll",
    profiles: "Profiles",
  } as Partial<Record<Page, string>>)[item];

  return (
    <>
      <div className="app">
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

          <div className="cams" hidden={railMode === "recorded"}>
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
                      notice={slot === "A" && insideLowLight ? "Low light · Inside footage skipped" : undefined}
                    />
                  </div>
                  <div className="cam-label"><b>Camera {slot}</b><span>{cameraRoles[slot]}</span></div>
                </div>
              ))}
          </div>
          <div className="recording-rail-host" ref={setRecordingPreviewHost} hidden={railMode !== "recorded"} />

          {railMode === "live" && (
            <div className={`tl ${liveSeeking ? "is-drag" : ""}`} aria-label="Live timeline">
              <div className="tl-track">
                <span className={`tl-head ${liveSeeking ? "" : "is-live"}`} style={{ left: `${livePositionPct}%` }}>
                  <span className="tl-flag">{liveSeeking ? liveClock(livePositionMs) : "Live"}</span>
                </span>
                <input
                  className="tl-range"
                  aria-label="Live DVR time"
                  type="range"
                  min={0}
                  max={liveWindowSeconds}
                  step={1}
                  value={(livePositionMs - liveWindowStartMs) / 1000}
                  onPointerDown={() => {
                    setLiveScrubMs(liveNowMs);
                    setLiveSeeking(true);
                  }}
                  onChange={(event) => {
                    setLiveScrubMs(liveWindowStartMs + Number(event.target.value) * 1000);
                  }}
                  onPointerUp={(event) => {
                    openLiveDvr(liveWindowStartMs + Number(event.currentTarget.value) * 1000);
                  }}
                  onPointerCancel={() => setLiveSeeking(false)}
                  onKeyDown={() => setLiveSeeking(true)}
                  onKeyUp={(event) => openLiveDvr(liveWindowStartMs + Number(event.currentTarget.value) * 1000)}
                  onBlur={() => setLiveSeeking(false)}
                />
              </div>
              <div className="tl-hours">
                <span style={{ left: 0, transform: "none" }}>{liveClock(liveWindowStartMs)}</span>
                <span style={{ left: "100%", transform: "translateX(-100%)" }}>Live</span>
              </div>
              <div className="tl-bar">
                <span className="tl-caption">{liveSeeking ? `Release to review ${liveClock(livePositionMs)}` : "Drag back to review retained footage"}</span>
                <button className="tl-live" type="button" aria-pressed="true" onClick={() => {
                  setLiveSeeking(false);
                  setLiveScrubMs(Date.now());
                }}><i className="dot" />Live</button>
              </div>
            </div>
          )}

          <div className="rail-toggles" aria-label={railMode === "recorded" ? "Recording overlays" : "Preview overlays"}>
            <Switch checked={activeOverlayChecked("boxes")} onChange={(value) => setActiveOverlay("boxes", value)} label="Boxes" disabled={railMode !== "recorded" && !running} />
            <Switch checked={activeOverlayChecked("pose")} onChange={(value) => setActiveOverlay("pose", value)} label="Pose" disabled={railMode !== "recorded" && !running} />
            <Switch checked={activeOverlayChecked("labels")} onChange={(value) => setActiveOverlay("labels", value)} label="Names" disabled={railMode !== "recorded" && !running} />
            {railMode !== "recorded" && (
              <Switch
                checked={overlayChecked("diagnostics")}
                onChange={(enabled) => void toggleOverlay("diagnostics", enabled)}
                label="Diagnostics"
                title="Live evidence only. Cyan corners are detector candidates; white boxes are tracker IDs."
                disabled={!running}
              />
            )}
          </div>
        </aside>

        <section className="stage">
          <nav className="nav" ref={navRoot} role="tablist" aria-label="Sections">
            {nav.map((item) => {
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
                  onClick={() => {
                    setPage(item.page);
                    if (item.page === "recordings") setRailMode("recorded");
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
              <button type="button" onClick={() => setLcdOpen(true)}>LCD</button>
              <button className="nav-issue" type="button" onClick={() => setPage("health")} title={statusError ?? undefined}>
                <i className={`dot ${issueCount ? "dot--warn dot--live" : "dot--live"}`} />
                {issueCount ? `${issueCount} issue${issueCount === 1 ? "" : "s"}` : "Running"}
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
          </nav>

          <main ref={mainRoot} className="main page-stack" role="tabpanel" aria-labelledby={`tab-${page}`}>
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
                    active={visible && connectionReady}
                    pageActive={visible && page === "recordings"}
                    status={status}
                    showBoxes={recordingOverlays.boxes}
                    showPose={recordingOverlays.pose}
                    showLabels={recordingOverlays.labels}
                    openRequest={recordingOpenRequest}
                    previewHost={recordingPreviewHost}
                    onReturnLive={() => setRailMode("live")}
                  />
                </div>
                <div className={`page-pane ${page === "enrollment" ? "active" : ""}`} aria-hidden={page !== "enrollment"}>
                  <EnrollmentPage key={`enrollment-${connectionRevision}`} status={status} />
                </div>
                <div className={`page-pane ${page === "profiles" ? "active" : ""}`} aria-hidden={page !== "profiles"}>
                  <CandidateProfilesPage key={`profiles-${connectionRevision}`} active={visible && page === "profiles"} status={status} />
                </div>
              </>
            )}
          </main>
        </section>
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
