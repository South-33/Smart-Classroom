import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, recordingFrame } from "../api";
import type { RecordingFocus, RecordingItem, RecordingsPayload } from "../types";

type Slot = "A" | "B";
type RecordingFilter = "all" | "event" | "context" | "background";

const REVIEW_FPS_CAP = 8;

function localDateValue(date = new Date()): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function formatClock(value?: string): string {
  if (!value) return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
}

function formatDayLabel(value: string): string {
  if (value === localDateValue()) return "Today";
  const [year, month, day] = value.split("-").map(Number);
  if (!year || !month || !day) return value;
  const date = new Date(year, month - 1, day);
  return new Intl.DateTimeFormat(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(date);
}

function formatDuration(value?: number): string {
  const seconds = Math.max(0, Math.round(value ?? 0));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const remainder = seconds % 60;
  if (hours) return `${hours}h ${String(minutes).padStart(2, "0")}m`;
  if (minutes) return `${minutes}m ${String(remainder).padStart(2, "0")}s`;
  return `${remainder}s`;
}

function formatPlaybackTime(value: number): string {
  const seconds = Math.max(0, Math.floor(value));
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds % 60;
  return `${minutes}:${String(remainder).padStart(2, "0")}`;
}

function formatBytes(value?: number): string {
  const bytes = Math.max(0, value ?? 0);
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

function recordingKind(item: RecordingItem): string {
  if (item.retention_class === "event") return "Event";
  if (item.retention_class === "context") return "Context";
  return "Background";
}

function cameraLabel(item: RecordingItem, slot: Slot): string {
  const role = item.cameras?.[slot]?.role;
  if (typeof role === "string" && role) {
    const normalized = role.replace("_cam", "").replaceAll("_", " ");
    return normalized.charAt(0).toUpperCase() + normalized.slice(1);
  }
  return slot === "A" ? "Inside" : "Outside";
}

function recordingError(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  const lower = raw.toLowerCase();
  if (lower.includes("404") || lower.includes("route unavailable")) {
    return "The connected Jetson does not expose the recording browser yet. Deploy or restart the remote service and this page will recover automatically.";
  }
  if (lower.includes("unauthorized") || lower.includes("forbidden")) {
    return "The Jetson rejected this desktop connection. Check the remote access token.";
  }
  if (lower.includes("timed out") || lower.includes("connection")) {
    return "The recording library could not be reached. It will retry automatically when the Jetson connection returns.";
  }
  return raw;
}

export function RecordingsPage({ active }: { active: boolean }) {
  const [date, setDate] = useState(localDateValue);
  const [filter, setFilter] = useState<RecordingFilter>("all");
  const [payload, setPayload] = useState<RecordingsPayload | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [slot, setSlot] = useState<Slot>("A");
  const [frameSrc, setFrameSrc] = useState<string | null>(null);
  const [position, setPosition] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [viewerBusy, setViewerBusy] = useState(false);
  const catalogRequest = useRef(0);
  const frameRequest = useRef(0);
  const focusRequest = useRef(0);
  const positionRef = useRef(0);
  const autoDaySelected = useRef(false);
  const dateInputRef = useRef<HTMLInputElement>(null);

  const recordings = useMemo(
    () => (Array.isArray(payload?.recordings) ? payload.recordings : []),
    [payload],
  );
  const filteredRecordings = useMemo(
    () => filter === "all"
      ? recordings
      : recordings.filter((item) => item.retention_class === filter),
    [filter, recordings],
  );
  const selected = useMemo(
    () => recordings.find((item) => item.session_id === selectedId) ?? null,
    [recordings, selectedId],
  );
  const summary = useMemo(() => ({
    clips: recordings.length,
    seconds: recordings.reduce((sum, item) => sum + Math.max(0, item.duration_seconds ?? 0), 0),
    bytes: recordings.reduce((sum, item) => sum + Math.max(0, item.payload_bytes ?? 0), 0),
    events: recordings.filter((item) => item.retention_class === "event").length,
  }), [recordings]);

  useEffect(() => {
    setSelectedId((current) => {
      if (filteredRecordings.some((item) => item.session_id === current)) return current;
      return (filteredRecordings.find((item) => item.playable) ?? filteredRecordings[0])?.session_id ?? "";
    });
  }, [filteredRecordings]);

  const loadCatalog = useCallback(async () => {
    const requestId = ++catalogRequest.current;
    try {
      const next = await apiGet<RecordingsPayload>(`/api/v1/recordings?date=${encodeURIComponent(date)}`);
      if (catalogRequest.current !== requestId) return;
      const nextRecordings = Array.isArray(next.recordings) ? next.recordings : [];
      if (
        !autoDaySelected.current
        && nextRecordings.length === 0
        && Array.isArray(next.days)
        && next.days.length
        && next.days[0] !== date
      ) {
        autoDaySelected.current = true;
        setDate(next.days[0]);
        return;
      }
      autoDaySelected.current = true;
      setPayload(next);
      setCatalogError(null);
      setSelectedId((current) => {
        if (nextRecordings.some((item) => item.session_id === current)) return current;
        return (nextRecordings.find((item) => item.playable) ?? nextRecordings[0])?.session_id ?? "";
      });
    } catch (error) {
      if (catalogRequest.current !== requestId) return;
      setCatalogError(recordingError(error));
    }
  }, [date]);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  useEffect(() => {
    if (!active) return;
    const timer = window.setInterval(() => void loadCatalog(), 15000);
    return () => window.clearInterval(timer);
  }, [active, loadCatalog]);

  const showFrame = useCallback(async (
    item: RecordingItem,
    camera: Slot,
    atSeconds: number,
    busy = false,
  ) => {
    if (!item.playable || item.videos?.[camera] === false) return;
    const requestId = ++frameRequest.current;
    if (busy) setViewerBusy(true);
    try {
      const packet = await recordingFrame(item.session_id, camera, atSeconds);
      if (frameRequest.current !== requestId) return;
      setFrameSrc(packet.dataUrl);
      const nextDuration = Math.max(packet.durationSeconds, item.duration_seconds ?? 0);
      setDuration(nextDuration);
      positionRef.current = Math.min(packet.atSeconds, nextDuration || packet.atSeconds);
      setPosition(positionRef.current);
      setViewerError(null);
    } catch (error) {
      if (frameRequest.current !== requestId) return;
      setViewerError(recordingError(error));
      setPlaying(false);
    } finally {
      if (busy && frameRequest.current === requestId) setViewerBusy(false);
    }
  }, []);

  useEffect(() => {
    const requestId = ++focusRequest.current;
    setPlaying(false);
    positionRef.current = 0;
    setPosition(0);
    setDuration(Math.max(0, selected?.duration_seconds ?? 0));
    setViewerError(null);
    setFrameSrc(null);
    if (!selected) return;

    const available = (["A", "B"] as Slot[]).filter(
      (camera) => selected.videos?.[camera] !== false,
    );
    const fallback = available.includes(slot) ? slot : (available[0] ?? "A");
    if (!active || !selected.playable) {
      setSlot(fallback);
      return;
    }

    const loadInitialFrame = async () => {
      let camera = fallback;
      let atSeconds = 0;
      if (selected.retention_class === "event" || selected.retention_class === "context") {
        try {
          const focus = await apiGet<RecordingFocus>(
            `/api/v1/recordings/${encodeURIComponent(selected.session_id)}/focus`,
          );
          if (focusRequest.current !== requestId) return;
          const suggested = String(focus.primary_camera || "").toUpperCase();
          if ((suggested === "A" || suggested === "B") && available.includes(suggested)) {
            camera = suggested;
          }
          const suggestedTime = Number(focus.at_seconds);
          if (Number.isFinite(suggestedTime) && suggestedTime >= 0) {
            atSeconds = Math.min(suggestedTime, Math.max(0, selected.duration_seconds ?? suggestedTime));
          }
        } catch {
          // Focus metadata is an enhancement. A recording remains usable if an
          // older bridge cannot provide it or the sample metadata is missing.
        }
      }
      if (focusRequest.current !== requestId) return;
      setSlot(camera);
      positionRef.current = atSeconds;
      setPosition(atSeconds);
      await showFrame(selected, camera, atSeconds, true);
    };

    void loadInitialFrame();
    return () => {
      focusRequest.current += 1;
      frameRequest.current += 1;
    };
  }, [
    active,
    selected?.duration_seconds,
    selected?.playable,
    selected?.retention_class,
    selected?.session_id,
    selected?.state,
    selected?.videos?.A,
    selected?.videos?.B,
    showFrame,
  ]);

  useEffect(() => {
    if (active) return;
    setPlaying(false);
    frameRequest.current += 1;
  }, [active]);

  useEffect(() => {
    if (!active || !playing || !selected?.playable) return;
    let cancelled = false;
    let timer = 0;
    const reviewFps = Math.min(
      REVIEW_FPS_CAP,
      Math.max(1, selected.target_fps && selected.target_fps > 0 ? selected.target_fps : REVIEW_FPS_CAP),
    );
    const step = 1 / reviewFps;

    const tick = async () => {
      if (cancelled) return;
      const maxDuration = Math.max(duration, selected.duration_seconds ?? 0);
      if (maxDuration > 0 && positionRef.current >= maxDuration) {
        setPlaying(false);
        return;
      }
      await showFrame(selected, slot, positionRef.current);
      if (cancelled) return;
      const next = positionRef.current + step;
      positionRef.current = maxDuration > 0 ? Math.min(next, maxDuration) : next;
      setPosition(positionRef.current);
      if (maxDuration > 0 && positionRef.current >= maxDuration) {
        setPlaying(false);
        return;
      }
      timer = window.setTimeout(() => void tick(), 1000 / reviewFps);
    };

    void tick();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      frameRequest.current += 1;
    };
  }, [active, duration, playing, selected?.session_id, selected?.playable, selected?.target_fps, slot, showFrame]);

  const commitSeek = () => {
    if (!selected?.playable) return;
    setPlaying(false);
    void showFrame(selected, slot, positionRef.current, true);
  };

  const selectCamera = (camera: Slot) => {
    if (camera === slot || !selected?.playable || selected.videos?.[camera] === false) return;
    focusRequest.current += 1;
    setPlaying(false);
    setSlot(camera);
    void showFrame(selected, camera, positionRef.current, true);
  };

  const openDatePicker = () => {
    const input = dateInputRef.current;
    if (!input) return;
    try {
      input.showPicker?.();
    } catch {
      input.focus();
      input.click();
    }
  };

  return (
    <div className="page recordings-page compact-page">
      <div className="recordings-toolbar">
        <div className="recordings-toolbar-main">
          <div className="recordings-day-control">
            <span>Day</span>
            <button className="recordings-day-button" type="button" onClick={openDatePicker}>
              <strong>{formatDayLabel(date)}</strong>
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M4 1.5v2M12 1.5v2M2.5 5.25h11M3.5 3h9a1 1 0 0 1 1 1v8.5a1 1 0 0 1-1 1h-9a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1Z" />
              </svg>
            </button>
            <input
              ref={dateInputRef}
              className="recordings-native-date"
              type="date"
              aria-label="Recording day"
              value={date}
              onChange={(event) => {
                if (!event.target.value) return;
                autoDaySelected.current = true;
                setDate(event.target.value);
                setPlaying(false);
              }}
            />
          </div>
          <div className="segmented recordings-filter" aria-label="Recording type">
            {([
              ["all", "All"],
              ["event", "Events"],
              ["context", "Context"],
              ["background", "Background"],
            ] as const).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className={filter === value ? "active" : ""}
                onClick={() => setFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        <div className="recordings-summary">
          <strong>{summary.clips}</strong> clips
          <span>{summary.events} event{summary.events === 1 ? "" : "s"}</span>
          <span>{formatDuration(summary.seconds)}</span>
          <span>{formatBytes(summary.bytes)}</span>
        </div>
      </div>

      {catalogError && <div className="recordings-error" role="alert">{catalogError}</div>}

      <div className="recordings-workspace">
        <aside className="recordings-browser" aria-label="Recordings for selected day">
          <div className="recordings-list-head">
            <strong>{formatDayLabel(date)}</strong>
            <span>
              {filteredRecordings.length
                ? `${filteredRecordings.length}${filter === "all" ? "" : ` of ${recordings.length}`} clips`
                : "No clips"}
            </span>
          </div>
          <div className="recordings-list">
            {filteredRecordings.map((item) => (
              <button
                key={item.session_id}
                className={`recording-row ${selectedId === item.session_id ? "selected" : ""}`}
                onClick={() => setSelectedId(item.session_id)}
              >
                <span className="recording-row-main">
                  <strong>{formatClock(item.started_at)}</strong>
                  <small>{formatDuration(item.duration_seconds)} · {formatBytes(item.payload_bytes)}</small>
                </span>
                <span className={`recording-kind kind-${item.retention_class ?? "background"}`}>
                  {recordingKind(item)}
                </span>
              </button>
            ))}
            {!filteredRecordings.length && !catalogError && (
              <div className="recordings-empty">
                {recordings.length
                  ? `No ${filter} recordings were saved on this day.`
                  : "No recordings were saved on this day."}
              </div>
            )}
          </div>
        </aside>

        <section className="recording-viewer">
          {selected ? (
            <>
              <div className="recording-viewer-head">
                <div>
                  <span>{recordingKind(selected)}</span>
                  <strong>{formatClock(selected.started_at)}</strong>
                </div>
                <div className="segmented recording-camera-tabs" aria-label="Recording camera">
                  {(["A", "B"] as Slot[]).map((camera) => (
                    <button
                      key={camera}
                      className={slot === camera ? "active" : ""}
                      disabled={selected.videos?.[camera] === false}
                      onClick={() => selectCamera(camera)}
                    >
                      {cameraLabel(selected, camera)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="recording-frame-wrap">
                {frameSrc ? (
                  <img src={frameSrc} alt={`${cameraLabel(selected, slot)} recorded view`} />
                ) : (
                  <div className="recording-frame-empty">
                    {selected.state === "recording"
                      ? "This chunk is still being written. It will be available when the recorder closes it."
                      : selected.playable
                        ? "Loading recording..."
                        : "No playable camera file is available for this recording."}
                  </div>
                )}
                {viewerBusy && frameSrc && <div className="recording-frame-loading">Loading...</div>}
              </div>

              {viewerError && <div className="recording-viewer-error" role="alert">{viewerError}</div>}

              <div className="recording-controls">
                <button
                  className="recording-play-button"
                  disabled={!selected.playable || selected.videos?.[slot] === false}
                  onClick={() => {
                    if (positionRef.current >= duration && duration > 0) {
                      positionRef.current = 0;
                      setPosition(0);
                    }
                    setPlaying((value) => !value);
                  }}
                >
                  {playing ? "Pause" : "Play"}
                </button>
                <span>{formatPlaybackTime(position)}</span>
                <input
                  aria-label="Recording position"
                  type="range"
                  min={0}
                  max={Math.max(0.01, duration || selected.duration_seconds || 0.01)}
                  step={0.1}
                  value={Math.min(position, Math.max(0.01, duration || selected.duration_seconds || 0.01))}
                  disabled={!selected.playable}
                  onChange={(event) => {
                    const next = Number(event.target.value);
                    positionRef.current = next;
                    setPosition(next);
                  }}
                  onPointerUp={commitSeek}
                  onKeyUp={commitSeek}
                />
                <span>{formatPlaybackTime(duration || selected.duration_seconds || 0)}</span>
              </div>

              <div className="recording-meta">
                <span>{selected.target_fps ? `${selected.target_fps} FPS recorded` : "Recorded"}</span>
                <span>Review playback ≤ {REVIEW_FPS_CAP} FPS</span>
                {selected.trigger_reasons?.length ? (
                  <span>{selected.trigger_reasons.map((reason) => reason.replaceAll("_", " ")).join(", ")}</span>
                ) : null}
                {selected.dropped_pairs ? <span className="warn-text">{selected.dropped_pairs} recorder drops</span> : null}
              </div>
            </>
          ) : (
            <div className="recording-detail-empty">
              <strong>No recording selected</strong>
              <span>Choose a day with saved footage.</span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
