import { Activity, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { apiGet, prefetchGet, serviceAction, setConnection, unlockSharedViewer, type DashboardBootstrap } from "./api";
import { CameraPreview } from "./components/CameraPreview";
import { DisplayControls } from "./components/DisplayControls";
import { ViewerGate } from "./components/ViewerGate";
import { recordingDeepLink } from "./lib/recordingLink";
import { startSerialPoll } from "./lib/serialPoll";
import { siteDayValue } from "./lib/siteTime";
import { record, text } from "./lib/data";
import { RecordingsPage } from "./pages/Recordings";
import { Room, useRoom } from "./pages/Room";
import { Enrollment } from "./pages/Enrollment";
import type { RecordingOpenRequest, SmartCampusStatus } from "./types";
import { Icon, message, pages, reading, type Page, type Status } from "./common";
import { Video } from "./components/Video";
import { FindFootage } from "./pages/FindFootage";
import { Home } from "./pages/Home";
import { Health, loadWindow } from "./pages/Health";
import { Attendance, type Moment, useDay } from "./pages/Attendance";
import { Cameras } from "./pages/Cameras";
import { Profiles } from "./pages/Profiles";

const sharedPages: Page[] = ["home", "health", "attendance", "recordings"];
const phonePages: Page[] = ["home", "attendance", "health"];
const phoneIcons = { home: "home", attendance: "attendance", health: "diagnostics" } as const;
const operatorPriority: Page[] = ["home", "health", "attendance", "cameras", "room", "enrollment", "profiles", "recordings"];

function usePhoneLayout() {
  const [media] = useState(() => matchMedia("(max-width:959px)"));
  const [phone, setPhone] = useState(media.matches);
  useEffect(() => {
    const update = () => setPhone(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [media]);
  return phone;
}

function Brand() {
  return (
    <div className="brand">
      <svg viewBox="0 0 32 32" width="29" height="29" aria-hidden="true">
        <path
          fill="currentColor"
          d="M1 10 16 2l15 8-15 8zM1 15l4-2 11 6 11-6 4 2-15 8zM1 20l4-2 11 6 11-6 4 2-15 8z"
        />
      </svg>
      SmartCampus
    </div>
  );
}

export default function App() {
  const [profile, setProfile] = useState<DashboardBootstrap>();
  const [code, setCode] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function connect(unlock = false) {
    setBusy(true);
    setError("");
    try {
      if (unlock) {
        if (profile?.profile === "shared") await unlockSharedViewer(code);
        else await setConnection(location.origin, code);
      }
      const next = await apiGet<DashboardBootstrap>("/api/v1/bootstrap");
      if (!["shared", "operator"].includes(next.profile)) throw new Error("Unknown dashboard");
      setProfile(next);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
      setCode("");
    }
  }
  useEffect(() => {
    void connect();
  }, []);
  if (profile?.authenticated)
    return (
      <Dashboard
        profile={profile}
        expire={() => {
          setProfile({ ...profile, authenticated: false, initial_status: null });
          setError("Session ended. Sign in again.");
        }}
      />
    );
  return (
    <div className="access">
      <Brand />
      {!profile ? (
        error ? (
          <>
            <p role="alert">{error}</p>
            <button className="btn" onClick={() => connect()}>
              Reconnect
            </button>
          </>
        ) : (
          <p>Connecting…</p>
        )
      ) : profile.profile === "shared" ? (
        <>
          <p>Enter your viewing PIN</p>
          <ViewerGate
            loading={false}
            working={busy}
            code={code}
            onCodeChange={(v) => {
              setCode(v);
              setError("");
            }}
            error={error}
            onUnlock={(e) => {
              e.preventDefault();
              void connect(true);
            }}
          />
        </>
      ) : (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void connect(true);
          }}
        >
          <input
            type="password"
            className="field"
            aria-label="Access token"
            placeholder="Access token"
            value={code}
            onChange={(e) => setCode(e.target.value)}
          />
          <button className="btn" disabled={busy}>
            Connect
          </button>
          <p role="alert">{error}</p>
        </form>
      )}
    </div>
  );
}

function System({ status, control, notify }: { status: Status; control: boolean; notify: (s: string) => void }) {
  const [busy, working] = useState(false);
  const host = status?.host_resources;
  const health = status?.health;
  const services = Object.values(record(host?.services));
  async function request(action: "start" | "stop" | "restart") {
    if (
      !window.confirm(
        action[0].toUpperCase() +
          action.slice(1) +
          " the campus engine? This affects live cameras and attendance.",
      )
    )
      return;
    working(true);
    try {
      await serviceAction(action);
      notify("Engine " + action + " requested");
    } catch (e) {
      notify(message(e));
    } finally {
      working(false);
    }
  }
  return (
    <section className="system-panel">
      <h2>Jetson</h2>
      {Object.entries({
        Engine: text(status?.state, "Unavailable"),
        Uptime: reading(typeof health?.uptime_seconds === "number" ? health.uptime_seconds / 60 : null, " min"),
        Services: services.length
          ? services.filter((s) => record(s).active === true).length + " / " + services.length + " active"
          : "—",
        ...(!control && {
          CPU: reading(record(host?.cpu).overall_percent, "%") + " · " + reading(health?.cpu_temp_c, " °C"),
          GPU: reading(record(host?.gpu).util_percent, "%") + " · " + reading(health?.gpu_temp_c, " °C"),
          Memory:
            typeof health?.memory_used_bytes === "number"
              ? (health.memory_used_bytes / 2 ** 30).toFixed(1) + " GiB"
              : "—",
          Power: typeof health?.board_power_w === "number" ? health.board_power_w.toFixed(1) + " W" : "—",
        }),
      }).map(([key, value]) => (
        <div className="line" key={key}>
          {key}
          <b>{value}</b>
        </div>
      ))}
      {control && (
        <footer>
          {(["start", "restart", "stop"] as const)
            .filter((action) => (action === "start") !== (status?.state === "running"))
            .map((action) => (
              <button className="btn" key={action} disabled={busy || !status} onClick={() => request(action)}>
                {action}
              </button>
            ))}
        </footer>
      )}
    </section>
  );
}

function Dashboard({ profile, expire }: { profile: DashboardBootstrap; expire: () => void }) {
  const admin = profile.profile === "operator";
  const phone = usePhoneLayout();
  const allowed = (admin ? operatorPriority : sharedPages).filter((page) =>
    profile.pages.includes(page === "home" ? "health" : page),
  );
  const can = profile.capabilities;
  const link = allowed.includes("recordings") ? recordingDeepLink(location.search) : null;
  const params = new URLSearchParams(location.search);
  const attendanceLink = allowed.includes("attendance") && params.get("page") === "attendance";
  const [page, setPage] = useState<Page>(link ? "recordings" : attendanceLink ? "attendance" : allowed[0]);
  const [status, setStatus] = useState<Status>(profile.initial_status ?? null);
  const [loads, setLoads] = useState(() => loadWindow([], profile.initial_status ?? null));
  const [statusIssue, setStatusIssue] = useState<"Offline" | "Status delayed">();
  const [phase, setPhase] = useState(document.hidden ? "away" : "ready");
  const visible = phase === "ready";
  const pollStatus = phase !== "away";
  const statusAt = useRef(profile.initial_status ? Date.now() : 0);
  const [modal, setModal] = useState<"lcd" | "engine" | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [toast, notify] = useState("");
  const [more, showMore] = useState(false);
  const [limit, setLimit] = useState(8);
  const showAll = !admin || allowed.length <= limit + 1;
  const primary = phone ? phonePages.filter((p) => allowed.includes(p)) : showAll ? allowed : allowed.slice(0, limit);
  const overflow = phone && !admin ? [] : allowed.filter((p) => !primary.includes(p));
  const nav = useRef<HTMLElement>(null);
  const workspace = useRef<HTMLDivElement>(null);
  const desk = useRef<HTMLElement>(null);
  const [full, setFull] = useState(false);
  const toggleFull = useCallback(() => {
    if (full) {
      if (document.fullscreenElement === workspace.current) void document.exitFullscreen();
    } else {
      // Keep the CSS viewer available where native fullscreen is unsupported.
      void workspace.current?.requestFullscreen?.().catch(() => {});
    }
    setFull(!full);
  }, [full]);
  useEffect(() => {
    const sync = () => setFull(document.fullscreenElement === workspace.current);
    document.addEventListener("fullscreenchange", sync);
    return () => document.removeEventListener("fullscreenchange", sync);
  }, []);
  const [zoom, setZoom] = useState("");
  const [host, setHost] = useState<HTMLDivElement | null>(null);
  const [phoneTools, setPhoneTools] = useState<HTMLDivElement | null>(null);
  const [saved, setSaved] = useState({ boxes: true, labels: true, pose: false });
  const [review, setReview] = useState(!!link);
  const seq = useRef(1);
  const [request, setRequest] = useState<RecordingOpenRequest | null>(
    link && { ...link, exact: true, autoplay: false, id: 1 },
  );
  const previousView = useRef<{ top: number; focus: Element | null } | null>(null);
  const closeReview = useCallback(() => {
    seq.current++;
    setRequest(null);
    setReview(false);
  }, []);
  const today = siteDayValue();
  const [selected, select] = useState(() => {
    const date = attendanceLink && params.get("date");
    if (!date || date > today || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return today;
    const parsed = new Date(date);
    return !Number.isNaN(parsed.getTime()) && siteDayValue(parsed) === date ? date : today;
  });
  const [unnamed, setUnnamed] = useState(false);
  const [attendanceKey, resetAttendance] = useState(0);
  const [reporting, setReporting] = useState(false);
  const phoneReport = phone && page === "attendance" && reporting && !review;
  const [intent, aim] = useState<Page>();
  useEffect(() => {
    if (!intent) return;
    const timer = window.setTimeout(() => aim(undefined), 2000);
    return () => window.clearTimeout(timer);
  }, [intent]);
  const room = useRoom(admin && visible && (page === "home" || page === "room" || intent === "room"), notify);
  const [playerDate, setPlayerDate] = useState(today);
  const syncPlayerDay = useCallback(
    (value: string) => {
      setPlayerDate(value);
      // Keep the phone roster on its selected day while the viewer browses footage.
      if (!phone && value !== playerDate && page === "attendance" && review) select(value);
    },
    [page, phone, review, playerDate],
  );
  const date = page === "attendance" ? selected : page === "home" ? today : playerDate;
  const showRoster = page === "attendance" || page === "home";
  const showPlayer = allowed.includes("recordings");
  const timelineDate = review ? playerDate : today;
  const day = useDay(date, visible && ((showPlayer && date === timelineDate) || (showRoster && !phoneReport) || page === "recordings"), showRoster ? status : null);
  const otherDay = useDay(timelineDate, visible && showPlayer && date !== timelineDate, null);
  const rosterNotice = (!admin || phone) && !Array.isArray(status?.enrollment?.identity_states)
    ? !status && !statusIssue ? "Checking the student list…" : "Student list unavailable. Retrying…"
    : undefined;

  useEffect(() => {
    // Revalidate before showing prior frames after a long absence.
    let pause = 0;
    let hiddenAt = 0;
    const update = () => {
      window.clearTimeout(pause);
      if (document.hidden) {
        hiddenAt = Date.now();
        pause = window.setTimeout(() => setPhase("away"), 900);
      } else {
        if (Date.now() - statusAt.current >= 4000) setStatus(null);
        if (Date.now() - hiddenAt >= 900) setPhase("returning");
      }
    };
    document.addEventListener("visibilitychange", update);
    window.addEventListener("dashboard:expired", expire);
    return () => {
      window.clearTimeout(pause);
      document.removeEventListener("visibilitychange", update);
      window.removeEventListener("dashboard:expired", expire);
    };
  }, [expire]);
  // A stalled status request must not keep a frozen count on screen.
  useEffect(() => {
    if (admin || !status) return;
    const timer = window.setTimeout(() => {
      setStatus(null);
      setStatusIssue("Status delayed");
    }, 4000);
    return () => window.clearTimeout(timer);
  }, [admin, status]);
  useEffect(() => {
    if (!pollStatus) return;
    let revalidating = !visible;
    return startSerialPoll(async (current) => {
      const started = Date.now();
      try {
        const fresh = await apiGet<SmartCampusStatus>("/api/v1/status", revalidating);
        revalidating = false;
        if (current()) {
          setPhase("ready");
          if (!admin && Date.now() - started > 3000) {
            setStatus(null);
            setStatusIssue("Status delayed");
            return;
          }
          statusAt.current = Date.now();
          setStatus(fresh);
          setLoads((previous) => loadWindow(previous, fresh));
          setStatusIssue(undefined);
        }
      } catch (e) {
        if (!current()) return;
        const code = (e as { status?: number }).status;
        setStatus(null);
        setStatusIssue(!admin && code === 503 ? "Status delayed" : "Offline");
        if (code === 401) expire();
        else if (code === 503) setPhase("ready");
      }
    }, 1000);
  }, [admin, pollStatus, expire]);
  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => notify(""), 4500);
    return () => clearTimeout(id);
  }, [toast]);
  useEffect(() => {
    if (modal) dialog.current?.showModal();
  }, [modal]);
  useLayoutEffect(() => {
    const root = nav.current!;
    const observer = new ResizeObserver(([entry]) => {
      const width = entry.contentRect.width;
      const em = width / parseFloat(getComputedStyle(root.parentElement!).fontSize);
      setLimit(em >= 64 ? 8 : em >= 52 ? 5 : 3);
    });
    if (admin && !phone) observer.observe(root.parentElement!);
    function close(e: Event) {
      if (!root.parentElement!.contains(e.target as Node)) {
        showMore(false);
      }
    }
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") {
        if (root.querySelector(".more-list")) root.querySelector<HTMLButtonElement>(".more")?.focus();
        showMore(false);
      }
    }
    document.addEventListener("pointerdown", close);
    document.addEventListener("focusin", close);
    document.addEventListener("keydown", escape);
    return () => {
      observer.disconnect();
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("focusin", close);
      document.removeEventListener("keydown", escape);
    };
  }, [admin, phone]);
  useLayoutEffect(() => {
    const root = nav.current!;
    const tab = root.querySelector<HTMLElement>(':scope > [aria-current="page"]');
    if (!tab) return;
    const label = tab.querySelector("span") ?? tab;
    function update() {
      root.style.setProperty("--tab-x", tab!.offsetLeft + "px");
      root.style.setProperty("--tab-w", label.offsetWidth + "px");
    }
    update();
    const resize = new ResizeObserver(update);
    resize.observe(root);
    resize.observe(label);
    return () => resize.disconnect();
  }, [page, phone, limit]);

  // Warm only the destination a viewer is aiming for. Never fetch images or issue writes here.
  function prepare(target: Page) {
    if (!visible || target === page || !allowed.includes(target)) return;
    if (target === "recordings") prefetchGet("/api/v1/recordings/calendar");
    if (target === "profiles" || target === "room") aim(target);
    if (target === "attendance" || target === "home") day.warm(target === "home" ? today : selected);
  }
  function go(target: Page) {
    if (!allowed.includes(target)) return;
    showMore(false);
    aim(undefined);
    setPage(target);
    previousView.current = null;
    desk.current?.scrollTo(0, 0);
  }
  function tab(p: Page) {
    return {
      onPointerEnter: () => prepare(p),
      onFocus: () => prepare(p),
      onPointerLeave: () => aim(undefined),
      onBlur: () => aim(undefined),
      onClick: () => go(p),
    };
  }
  async function open({ at, person, session, seconds }: Moment, autoplay = true) {
    if (!Number.isFinite(at) || at <= 0) return;
    if (!allowed.includes("recordings")) return notify("Recordings are not available for this viewer.");
    // The player owns exact time lookup and gap handling. Only bypass lookup
    // when the attendance record already provides a complete source offset.
    const linked = session && seconds != null && Number.isFinite(seconds) && seconds >= 0;
    setRequest({
      id: ++seq.current, person, atMs: at * 1000, exact: true, autoplay,
      ...(linked ? { sessionId: session, atSeconds: seconds } : {}),
    });
    if (phone && !review && desk.current?.contains(document.activeElement)) previousView.current = {
      top: desk.current?.scrollTop ?? 0, focus: document.activeElement,
    };
    setReview(true);
  }
  useLayoutEffect(() => {
    if (phone && review) {
      if (!previousView.current) return;
      workspace.current?.querySelector<HTMLButtonElement>(".tl-live")?.focus({ preventScroll: true });
      return;
    }
    const previous = previousView.current;
    previousView.current = null;
    if (phone && previous) {
      desk.current?.scrollTo(0, previous.top);
      if (previous.focus instanceof HTMLElement && previous.focus.isConnected) {
        previous.focus.focus({ preventScroll: true });
      }
    }
  }, [phone, review]);
  const running = status?.state === "running";
  const engine = admin && (
    <button className="engine-state" title="System status and controls" onClick={() => {
      showMore(false);
      setModal("engine");
    }}>
      <i className={running ? "ok" : "warn"} />
      {statusIssue ?? (running ? "Running" : text(status?.state, "Connecting"))}
      <Icon name="down" size={13} />
    </button>
  );
  return (
    <div className="workspace" ref={workspace} data-page={page} data-review={review} data-profile={profile.profile} data-paused={!visible}>
      {!visible && <div role="status" className="resume-status">{statusIssue === "Offline" ? "Offline. Retrying…" : "Reconnecting…"}</div>}
      <header className="topbar">
        <nav ref={nav} aria-label="Dashboard">
          {primary.map((p) => (
            <button key={p} aria-current={page === p ? "page" : undefined} {...tab(p)}>
              {phone && <Icon name={phoneIcons[p as keyof typeof phoneIcons]} size={21} />}
              {pages[p]}
            </button>
          ))}
          {(overflow.length > 0 || (phone && admin)) && (
            <>
              <button
                className="more"
                title={overflow.includes(page) ? pages[page] : "More pages"}
                aria-label="More pages"
                aria-current={overflow.includes(page) ? "page" : undefined}
                aria-expanded={more}
                onClick={() => showMore(!more)}
              >
                {phone ? <><Icon name={more ? "close" : "menu"} size={21} />More</> : (
                  <>
                    <span>{overflow.includes(page) ? pages[page] : "More"}</span>
                    <Icon name="down" size={14} />
                  </>
                )}
              </button>
              {more && (
                <div className="more-list">
                  {overflow.map((p) => (
                    <button key={p} aria-current={p === page ? "page" : undefined} {...tab(p)}>
                      {pages[p]}
                    </button>
                  ))}
                  {phone && engine}
                </div>
              )}
            </>
          )}
        </nav>
        {!phone && <div className="utilities">{engine}</div>}
      </header>
      <Video
        zoom={zoom}
        setZoom={setZoom}
        status={status}
        phone={phone}
        returnLive={closeReview}
        full={full}
        toggleFull={toggleFull}
        phoneTools={phoneTools}
        visible={visible && can.live}
        review={review}
        host={host}
        setHost={setHost}
        overlays={review ? can.recording_overlays : admin && can.live_overlays}
        saved={saved}
        setSaved={setSaved}
        notify={notify}
      />
      <main ref={desk} className="desk" aria-label={pages[page]}>
        {page === "health" && ((!admin || phone) && !status ? (
          <section className="sheet" role="status">
            <h1>{statusIssue ?? "Checking status…"}</h1>
            {statusIssue && <p>Live readings are unavailable. Retrying automatically.</p>}
          </section>
        ) : <Health status={status} samples={loads} phone={phone} />)}
        {page === "home" && (
          <Home
            {...{ status, admin, day, go, room, notify, statusIssue, rosterNotice, phone }}
            open={allowed.includes("recordings") ? open : undefined}
            attendance={() => {
              resetAttendance((key) => key + 1);
              setReporting(false);
              select(today);
              setUnnamed(false);
              go("attendance");
            }}
          />
        )}
        {allowed.includes("attendance") && <Activity mode={page === "attendance" ? "visible" : "hidden"}>
          <Attendance key={attendanceKey} onReport={setReporting} {...{ day, selected, select, unnamed, setUnnamed, open, visible, rosterNotice, phone }} />
        </Activity>}
        {admin && allowed.includes("cameras") && <Cameras status={status} notify={notify} active={page === "cameras"} visible={visible} />}
        {admin && page === "room" && <Room room={room} notify={notify} />}
        {admin && page === "enrollment" && <Enrollment status={status} notify={notify} />}
        {admin && allowed.includes("profiles") && <Profiles active={page === "profiles"} visible={visible && (page === "profiles" || intent === "profiles")} {...{ status, notify }} />}
        {showPlayer && (
          <div className="sheet archive" hidden={page !== "recordings"}>
            {page === "recordings" && (
              <FindFootage
                key={playerDate}
                date={playerDate}
                shared={!admin}
                activity={day.activity}
                open={open}
              />
            )}
            <RecordingsPage
              status={status}
              shared={!admin}
              active={visible}
              pageActive={visible && (review || page === "recordings")}
              showArchive={page === "recordings"}
              previewHost={host}
              timeline={{
                browse: () => {
                  if (full) toggleFull();
                  go("recordings");
                },
                phoneTools: phone ? setPhoneTools : undefined,
                onDay: syncPlayerDay,
                open,
                activity: timelineDate === date ? day.activity : otherDay.activity,
              }}
              showBoxes={saved.boxes}
              showLabels={saved.labels}
              showPose={saved.pose}
              live={!review}
              openRequest={request}
              canEditIdentity={admin && can.recording_identity_edit}
              onRequestReview={(atMs, autoplay = true) => {
                setRequest({ id: ++seq.current, atMs, exact: false, autoplay });
                setReview(true);
              }}
              onReviewDay={() => {
                seq.current++;
                setRequest(null);
                setReview(true);
              }}
              onReturnLive={closeReview}
            />
          </div>
        )}
      </main>
      {admin && modal && (
        <dialog
          ref={dialog}
          className={modal === "lcd" ? "lcd-modal" : "system-dialog"}
          onClose={() => setModal(null)}
          onClick={(e) => {
            if (e.target === e.currentTarget) dialog.current?.close();
          }}
        >
          {modal === "lcd" ? (
            <>
              <DisplayControls active={visible} onClose={() => dialog.current?.close()} />
              <div className="lcd-modal-body">
                <CameraPreview slot="TERMINAL" role="Jetson screen" active={visible} showCaption={false} />
              </div>
            </>
          ) : (
            <>
              <button className="dismiss" aria-label="Close" onClick={() => dialog.current?.close()}>
                <Icon name="close" />
              </button>
              <System status={status} control={admin && can.service_control} notify={notify} />
              {admin && can.lcd && (
                <button className="screen-link" onClick={() => setModal("lcd")}>
                  <Icon name="screen" />
                  View LCD
                </button>
              )}
            </>
          )}
        </dialog>
      )}
      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}
