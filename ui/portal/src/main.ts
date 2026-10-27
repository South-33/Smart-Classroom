import "./styles.css";
import {
  campusDate,
  escapeHtml,
  formatBytes,
  formatCampusTime,
  formatDuration,
} from "./lib";

type Page = "overview" | "attendance" | "recordings";
type CameraHealth = {
  processed_fps: number | null;
  capture_fps: number | null;
  latest_frame_age_ms: number | null;
};
type Health = {
  available: boolean;
  fresh: boolean;
  healthy: boolean;
  measured_at: string | null;
  telemetry_age_seconds: number | null;
  engine: { state: string | null; uptime_seconds: number | null; error_present: boolean };
  cameras: Record<"A" | "B", CameraHealth>;
  resources: {
    memory_available_bytes: number | null;
    cpu_temp_c: number | null;
    gpu_temp_c: number | null;
    board_power_w: number | null;
  };
  recorder: {
    available: boolean;
    mode: string | null;
    recording: boolean;
    effective_fps: number | null;
    writer_drops: number | null;
    health_allowed: boolean | null;
    health_reasons: string[];
    error_present: boolean;
    age_seconds: number | null;
    storage: {
      disk_free_bytes: number | null;
      disk_total_bytes: number | null;
      reserve_bytes: number | null;
    };
  };
};

type RecordingLink = { session_id: string; at_seconds: number } | null;
type AttendancePerson = {
  label: string;
  first_seen: number;
  last_seen: number;
  observations: number;
  first_recording: RecordingLink;
  last_recording: RecordingLink;
};
type Attendance = {
  available: boolean;
  date: string;
  complete: boolean;
  people: AttendancePerson[];
  movement: { entries: number; exits: number; needs_review: number };
  error?: string;
};
type Recording = {
  session_id: string;
  started_at: string | null;
  duration_seconds: number | null;
  timing_quality: string | null;
  known_labels: string[];
  entries: number;
  exits: number;
  unconfirmed_passages: number;
  review_at_seconds: number | null;
  videos: Record<"A" | "B", boolean>;
};
type Recordings = {
  available: boolean;
  date: string;
  recordings: Recording[];
  next_before: string | null;
  error?: string;
};
const portalRoot = document.querySelector<HTMLDivElement>("#app");
if (!portalRoot) throw new Error("portal root is missing");
const app: HTMLDivElement = portalRoot;

let page: Page = "overview";
let attendanceDate = campusDate();
let recordingDate = campusDate();
let attendance: Attendance | null = null;
let recordings: Recordings | null = null;
let health: Health | null = null;
let selectedRecording: Recording | null = null;
let selectedSeconds = 0;
let healthTimer: number | null = null;
let listRequestId = 0;
let frameRequestId = 0;

async function api<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    const payload = (await response.json().catch(() => ({}))) as { error?: string };
    throw new Error(payload.error || `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

function metric(value: number | null | undefined, suffix = ""): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "-";
  return `${Math.round(value * 10) / 10}${suffix}`;
}

function navButton(target: Page, label: string): string {
  return `<button class="nav-button ${page === target ? "active" : ""}" data-page="${target}" type="button">${label}</button>`;
}

function shell(content: string): string {
  return `
    <header class="topbar">
      <div class="brand"><span class="brand-mark">SC</span><div><strong>SmartCampus</strong><small>Stakeholder view</small></div></div>
      <div class="connection ${health?.healthy ? "ok" : "warn"}"><span></span>${health?.healthy ? "System healthy" : health?.fresh ? "Needs attention" : "Status unavailable"}</div>
    </header>
    <div class="layout">
      <nav class="nav" aria-label="Portal sections">
        ${navButton("overview", "Overview")}
        ${navButton("attendance", "Attendance")}
        ${navButton("recordings", "Recordings")}
      </nav>
      <main>${content}</main>
    </div>`;
}

function loading(message: string): string {
  return `<div class="state"><span class="spinner"></span><p>${escapeHtml(message)}</p></div>`;
}

function empty(title: string, detail: string): string {
  return `<div class="state empty"><strong>${escapeHtml(title)}</strong><p>${escapeHtml(detail)}</p></div>`;
}

function healthCard(label: string, value: string, detail: string): string {
  return `<article class="metric"><small>${label}</small><strong>${value}</strong><span>${detail}</span></article>`;
}

function cameraDetail(camera: CameraHealth): string {
  return camera.latest_frame_age_ms === null
    ? "Freshness unavailable"
    : `${Math.round(camera.latest_frame_age_ms)} ms source age`;
}

function renderOverview(): string {
  if (!health) return loading("Loading system health...");
  const recorder = health.recorder;
  const free = recorder.storage.disk_free_bytes;
  const total = recorder.storage.disk_total_bytes;
  const storagePercent = free && total
    ? Math.max(0, Math.min(100, ((total - free) / total) * 100))
    : null;
  return `
    <section class="page-head"><div><p class="eyebrow">Campus system</p><h1>Overview</h1><p>Read-only operational health. Updated from the device telemetry already produced by SmartCampus.</p></div><button class="button secondary" id="refresh-health" type="button">Refresh</button></section>
    <section class="hero-status ${health.healthy ? "healthy" : "stale"}">
      <div><span class="status-dot"></span><strong>${health.healthy ? "Operating normally" : health.fresh ? "System needs attention" : "Latest status is stale"}</strong></div>
      <small>${health.measured_at ? `Measured ${escapeHtml(formatCampusTime(health.measured_at))}` : "No telemetry available"}</small>
    </section>
    <section class="metric-grid">
      ${healthCard("Inside camera", metric(health.cameras.A.processed_fps, " fps"), cameraDetail(health.cameras.A))}
      ${healthCard("Outside camera", metric(health.cameras.B.processed_fps, " fps"), cameraDetail(health.cameras.B))}
      ${healthCard("Recorder", recorder.available ? escapeHtml(recorder.mode || "Available") : "Unavailable", recorder.health_allowed === false ? "Health protection active" : metric(recorder.effective_fps, " fps"))}
      ${healthCard("Free storage", formatBytes(free), storagePercent === null ? "Capacity unavailable" : `${Math.round(storagePercent)}% used`)}
      ${healthCard("CPU temperature", metric(health.resources.cpu_temp_c, " C"), "Device thermal state")}
      ${healthCard("GPU temperature", metric(health.resources.gpu_temp_c, " C"), `${metric(health.resources.board_power_w, " W")} board power`)}
    </section>
    <section class="note"><strong>What this means</strong><p>This page reports system evidence only. It does not expose controls, enrollment data, face profiles, roles, or device administration.</p></section>`;
}

function attendanceRow(person: AttendancePerson): string {
  const link = person.first_recording || person.last_recording;
  return `<div class="table-row"><strong>${escapeHtml(person.label)}</strong><span>${escapeHtml(formatCampusTime(person.first_seen))}</span><span>${escapeHtml(formatCampusTime(person.last_seen))}</span><span class="row-action"><small>${person.observations} observation${person.observations === 1 ? "" : "s"}</small>${link ? `<button class="text-button" type="button" data-evidence-session="${escapeHtml(link.session_id)}" data-evidence-at="${link.at_seconds}">View evidence</button>` : ""}</span></div>`;
}

function renderAttendance(): string {
  const rows = attendance?.people ?? [];
  let body: string;
  if (attendance === null) {
    body = loading("Loading attendance evidence...");
  } else if (!attendance.available) {
    body = empty(
      "Attendance evidence is unavailable",
      attendance.error || "The device could not read its attendance sources.",
    );
  } else if (!rows.length) {
    body = empty(
      "No observations for this date",
      "This does not establish that nobody attended; it means SmartCampus has no named observation evidence for this day.",
    );
  } else {
    body = `
      <section class="summary-strip">
        <div><strong>${rows.length}</strong><span>people observed</span></div>
        <div><strong>${attendance.movement.entries}</strong><span>confirmed entries</span></div>
        <div><strong>${attendance.movement.exits}</strong><span>confirmed exits</span></div>
      </section>
      ${!attendance.complete ? `<div class="notice">Some evidence sources are incomplete for this day. Values shown are the observations that are available.</div>` : ""}
      <section class="table-card">
        <div class="table-head"><span>Person</span><span>First observed</span><span>Last observed</span><span>Evidence</span></div>
        ${rows.map(attendanceRow).join("")}
      </section>`;
  }
  return `
    <section class="page-head"><div><p class="eyebrow">Observed activity</p><h1>Attendance</h1><p>People observed by SmartCampus on the campus day. No observation is not treated as proof of absence.</p></div></section>
    <section class="toolbar">
      <label>Date<input id="attendance-date" type="date" value="${escapeHtml(attendanceDate)}" max="${campusDate()}" /></label>
      <span class="toolbar-meta">${rows.length} observed</span>
    </section>
    ${body}`;
}

function recordingCard(item: Recording): string {
  const labels = item.known_labels.length ? item.known_labels.join(", ") : "No named person";
  const selected = selectedRecording?.session_id === item.session_id ? "selected" : "";
  const review = item.unconfirmed_passages ? ` / ${item.unconfirmed_passages} review` : "";
  return `<button class="recording-card ${selected}" type="button" data-recording="${escapeHtml(item.session_id)}"><div><strong>${escapeHtml(formatCampusTime(item.started_at))}</strong><span>${formatDuration(item.duration_seconds)}</span></div><p>${escapeHtml(labels)}</p><small>${item.entries} entries / ${item.exits} exits${review}</small></button>`;
}

function frame(slot: "A" | "B", available: boolean): string {
  const role = slot === "A" ? "inside" : "outside";
  return `<figure><div class="frame-shell ${available ? "" : "unavailable"}">${available ? `<img id="frame-${slot}" alt="Saved ${role} camera frame" />` : `<span>No saved camera</span>`}</div><figcaption>${slot === "A" ? "Inside" : "Outside"}</figcaption></figure>`;
}

function renderViewer(): string {
  const item = selectedRecording;
  if (!item) return `<aside class="viewer empty-viewer"><p>Select a recording to review saved evidence.</p></aside>`;
  const max = Math.max(0, item.duration_seconds ?? 0);
  return `<aside class="viewer">
    <div class="viewer-head"><div><small>Selected recording</small><strong>${escapeHtml(formatCampusTime(item.started_at))}</strong></div><span>${escapeHtml(item.timing_quality || "saved")}</span></div>
    <div class="frames">${frame("A", item.videos.A)}${frame("B", item.videos.B)}</div>
    <div class="scrubber"><input id="recording-position" type="range" min="0" max="${max}" step="0.25" value="${Math.min(selectedSeconds, max)}" ${max <= 0 ? "disabled" : ""}/><div><span id="position-label">${formatDuration(selectedSeconds)}</span><span>${formatDuration(max)}</span></div></div>
    <p class="viewer-hint">Frames load only when you choose a moment, which keeps classroom compute available for SmartCampus itself.</p>
  </aside>`;
}

function renderRecordings(): string {
  const items = recordings?.recordings ?? [];
  let body: string;
  if (recordings === null) {
    body = loading("Loading recording catalog...");
  } else if (!recordings.available) {
    body = empty(
      "Recording archive unavailable",
      recordings.error || "The device could not read its saved recording archive.",
    );
  } else if (!items.length) {
    body = empty("No retained recordings", "There is no saved footage for this date.");
  } else {
    const more = recordings?.next_before
      ? `<button class="load-more" id="load-more-recordings" type="button">Load older recordings</button>`
      : "";
    body = `<div class="recording-layout"><section class="recording-list">${items.map(recordingCard).join("")}${more}</section>${renderViewer()}</div>`;
  }
  return `
    <section class="page-head"><div><p class="eyebrow">Saved evidence</p><h1>Recordings</h1><p>Review retained footage on demand. The portal does not run live camera streams or continuous background playback.</p></div></section>
    <section class="toolbar"><label>Date<input id="recording-date" type="date" value="${escapeHtml(recordingDate)}" max="${campusDate()}" /></label><span class="toolbar-meta">${items.length}${recordings?.next_before ? "+" : ""} retained session${items.length === 1 ? "" : "s"}</span></section>
    ${body}`;
}

function render(): void {
  app.querySelectorAll<HTMLImageElement>("img[data-object-url]").forEach((image) => {
    const url = image.dataset.objectUrl;
    if (url) URL.revokeObjectURL(url);
  });
  const content = page === "overview"
    ? renderOverview()
    : page === "attendance"
      ? renderAttendance()
      : renderRecordings();
  app.innerHTML = shell(content);
  bind();
}

function bind(): void {
  app.querySelectorAll<HTMLButtonElement>("[data-page]").forEach((button) => {
    button.addEventListener("click", () => void setPage(button.dataset.page as Page));
  });
  app.querySelector<HTMLButtonElement>("#refresh-health")?.addEventListener("click", () => void loadHealth(true));
  app.querySelector<HTMLInputElement>("#attendance-date")?.addEventListener("change", (event) => {
    attendanceDate = (event.currentTarget as HTMLInputElement).value;
    attendance = null;
    render();
    void loadAttendance();
  });
  app.querySelector<HTMLInputElement>("#recording-date")?.addEventListener("change", (event) => {
    recordingDate = (event.currentTarget as HTMLInputElement).value;
    recordings = null;
    selectedRecording = null;
    render();
    void loadRecordings();
  });
  app.querySelectorAll<HTMLButtonElement>("[data-recording]").forEach((button) => {
    button.addEventListener("click", () => {
      const item = recordings?.recordings.find(
        (recording) => recording.session_id === button.dataset.recording,
      ) ?? null;
      selectRecording(item);
    });
  });
  app.querySelector<HTMLButtonElement>("#load-more-recordings")?.addEventListener("click", (event) => {
    const button = event.currentTarget as HTMLButtonElement;
    button.disabled = true;
    button.textContent = "Loading...";
    void loadRecordings(true);
  });
  app.querySelectorAll<HTMLButtonElement>("[data-evidence-session]").forEach((button) => {
    button.addEventListener("click", () => {
      const session = button.dataset.evidenceSession;
      if (session) void openEvidence(session, Number(button.dataset.evidenceAt ?? 0));
    });
  });
  const slider = app.querySelector<HTMLInputElement>("#recording-position");
  slider?.addEventListener("input", () => {
    const label = app.querySelector<HTMLElement>("#position-label");
    if (label) label.textContent = formatDuration(Number(slider.value));
  });
  slider?.addEventListener("change", () => {
    selectedSeconds = Number(slider.value);
    void loadFrames();
  });
}

async function setPage(next: Page): Promise<void> {
  page = next;
  render();
  if (next === "overview") await loadHealth();
  if (next === "attendance") await loadAttendance();
  if (next === "recordings") await loadRecordings();
  updateHealthTimer();
}

function updateHealthTimer(): void {
  if (healthTimer !== null) window.clearInterval(healthTimer);
  healthTimer = page === "overview" && !document.hidden
    ? window.setInterval(() => void loadHealth(), 30_000)
    : null;
}

async function loadHealth(force = false): Promise<void> {
  try {
    health = await api<Health>(`/api/v1/health${force ? `?refresh=${Date.now()}` : ""}`);
  } catch {
    health = null;
  }
  if (page === "overview") render();
}

async function loadAttendance(): Promise<void> {
  const id = ++listRequestId;
  try {
    const next = await api<Attendance>(
      `/api/v1/attendance?date=${encodeURIComponent(attendanceDate)}`,
    );
    if (id !== listRequestId) return;
    attendance = next;
  } catch (error) {
    if (id !== listRequestId) return;
    attendance = {
      available: false,
      date: attendanceDate,
      complete: false,
      people: [],
      movement: { entries: 0, exits: 0, needs_review: 0 },
      error: error instanceof Error ? error.message : String(error),
    };
  }
  if (page === "attendance") render();
}

async function loadRecordings(append = false): Promise<Recordings | null> {
  const id = ++listRequestId;
  try {
    const cursor = append ? recordings?.next_before : null;
    if (append && !cursor) return recordings;
    const next = await api<Recordings>(
      `/api/v1/recordings?date=${encodeURIComponent(recordingDate)}${cursor ? `&before=${encodeURIComponent(cursor)}` : ""}`,
    );
    if (id !== listRequestId) return null;
    if (append && recordings?.date === next.date) {
      const seen = new Set(recordings.recordings.map((item) => item.session_id));
      recordings = {
        ...next,
        recordings: [
          ...recordings.recordings,
          ...next.recordings.filter((item) => !seen.has(item.session_id)),
        ],
      };
    } else {
      recordings = next;
    }
    if (selectedRecording) {
      selectedRecording = next.recordings.find(
        (item) => item.session_id === selectedRecording?.session_id,
      ) ?? null;
    }
  } catch (error) {
    if (id !== listRequestId) return null;
    recordings = {
      available: false,
      date: recordingDate,
      recordings: [],
      next_before: null,
      error: error instanceof Error ? error.message : String(error),
    };
  }
  if (page === "recordings") render();
  return recordings;
}

function selectRecording(item: Recording | null, atSeconds?: number): void {
  selectedRecording = item;
  const requested = atSeconds ?? item?.review_at_seconds ?? 0;
  selectedSeconds = Math.max(0, Math.min(item?.duration_seconds ?? 0, requested));
  render();
  void loadFrames();
}

async function openEvidence(sessionId: string, atSeconds: number): Promise<void> {
  page = "recordings";
  recordingDate = attendanceDate;
  recordings = null;
  render();
  const [current, direct] = await Promise.all([
    loadRecordings(),
    api<Recording>(`/api/v1/recordings/${encodeURIComponent(sessionId)}`).catch(() => null),
  ]);
  const item = direct ?? current?.recordings.find(
    (recording) => recording.session_id === sessionId,
  ) ?? null;
  if (item) selectRecording(item, atSeconds);
}

async function loadFrames(): Promise<void> {
  const item = selectedRecording;
  if (!item) return;
  const currentId = ++frameRequestId;
  await Promise.all((["A", "B"] as const).map(async (slot) => {
    if (!item.videos[slot]) return;
    const image = app.querySelector<HTMLImageElement>(`#frame-${slot}`);
    if (!image) return;
    image.classList.add("loading");
    const path = `/api/v1/recordings/${encodeURIComponent(item.session_id)}/frame/${slot}?at=${selectedSeconds.toFixed(3)}`;
    try {
      const response = await fetch(path, { headers: { Accept: "image/jpeg" } });
      if (!response.ok) throw new Error(`Frame unavailable (${response.status})`);
      const blob = await response.blob();
      if (currentId !== frameRequestId) return;
      const old = image.dataset.objectUrl;
      const next = URL.createObjectURL(blob);
      image.src = next;
      image.dataset.objectUrl = next;
      if (old) URL.revokeObjectURL(old);
    } catch {
      if (currentId === frameRequestId) image.removeAttribute("src");
    } finally {
      image.classList.remove("loading");
    }
  }));
}

render();
void loadHealth();
updateHealthTimer();
document.addEventListener("visibilitychange", () => {
  updateHealthTimer();
  if (!document.hidden && page === "overview") void loadHealth();
});
