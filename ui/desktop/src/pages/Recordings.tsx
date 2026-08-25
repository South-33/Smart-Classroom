import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, recordingFramePair } from "../api";
import type { RecordingFocus, RecordingItem, RecordingsPayload } from "../types";

type RecordingKindFilter = "all" | "event" | "context" | "background";
type PassageFilter = "all" | "entry" | "exit" | "unconfirmed" | "activity";
type CameraFilter = "all" | "A" | "B";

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
  return new Intl.DateTimeFormat(undefined, {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(new Date(year, month - 1, day));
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
  if (item.retention_class === "context") return "Pre-event";
  return "Background";
}

function cameraLabel(item: RecordingItem, slot: "A" | "B"): string {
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
    return "The connected Jetson does not expose this recording API yet. Restart the remote service after deployment and this page will recover automatically.";
  }
  if (lower.includes("unauthorized") || lower.includes("forbidden")) {
    return "The Jetson rejected this desktop connection. Check the remote access token.";
  }
  if (lower.includes("timed out") || lower.includes("connection")) {
    return "The recording library could not be reached. It will retry automatically when the Jetson connection returns.";
  }
  return raw;
}

function allKnownLabels(item: RecordingItem): string[] {
  return Array.from(new Set([...(item.known_labels ?? []), ...(item.related_known_labels ?? [])])).sort();
}

function localMinutes(value?: string): number | null {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  return date.getHours() * 60 + date.getMinutes() + date.getSeconds() / 60;
}

function parseTimeValue(value: string): number | null {
  if (!value) return null;
  const [hours, minutes] = value.split(":").map(Number);
  if (!Number.isFinite(hours) || !Number.isFinite(minutes)) return null;
  return hours * 60 + minutes;
}

function cameraHasActivity(item: RecordingItem, slot: "A" | "B"): boolean {
  const camera = item.cameras?.[slot];
  return Boolean((camera?.unique_tracks ?? 0) > 0 || (camera?.peak_people ?? 0) > 0);
}

function primaryEvent(item: RecordingItem) {
  const events = Array.isArray(item.passage_events) ? item.passage_events : [];
  return events.find((event) => event.status === "confirmed") ?? events[0] ?? null;
}

function eventSummary(item: RecordingItem): string {
  const known = allKnownLabels(item);
  const event = primaryEvent(item);
  const entryCount = Math.max(0, item.entries ?? 0);
  const exitCount = Math.max(0, item.exits ?? 0);
  const unconfirmed = Math.max(0, item.unconfirmed_passages ?? 0);

  const parts: string[] = [];
  if (entryCount) parts.push(`${entryCount} ${entryCount === 1 ? "entry" : "entries"}`);
  if (exitCount) parts.push(`${exitCount} ${exitCount === 1 ? "exit" : "exits"}`);
  if (!entryCount && !exitCount && unconfirmed) parts.push("unconfirmed passage");
  if (!parts.length && item.has_people) {
    const peak = Math.max(1, item.peak_people ?? 1);
    parts.push(`${peak} ${peak === 1 ? "person" : "people"}`);
  }
  if (known.length) parts.push(known.slice(0, 2).join(", "));
  if (event?.source_role || event?.arrival_role) {
    const source = String(event.source_role || "").replace("_cam", "");
    const arrival = String(event.arrival_role || "").replace("_cam", "");
    if (source && arrival) parts.push(`${source} -> ${arrival}`);
  } else if (item.has_people) {
    const activeCameras = (["A", "B"] as const).filter((slot) => cameraHasActivity(item, slot));
    if (activeCameras.length === 1) parts.push(cameraLabel(item, activeCameras[0]));
    if (activeCameras.length === 2) parts.push("both cameras");
  }
  if (!parts.length) parts.push(recordingKind(item));
  return parts.join(" ? ");
}

function badgeLabel(item: RecordingItem): string {
  if ((item.entries ?? 0) > 0 && (item.exits ?? 0) === 0) return "Entry";
  if ((item.exits ?? 0) > 0 && (item.entries ?? 0) === 0) return "Exit";
  if (item.retention_class === "context") return "Pre-event";
  return recordingKind(item);
}

function triggerSummary(item: RecordingItem): string | null {
  const reasons = item.trigger_reasons ?? [];
  if (reasons.includes("passage_confirmed")) return "confirmed passage";
  if (reasons.includes("passage_pending")) return "doorway handoff";
  if (reasons.includes("doorway_person")) return "inside doorway activity";
  if (reasons.includes("passage_expired")) return "unconfirmed passage";
  return reasons.length ? reasons.map((reason) => reason.replaceAll("_", " ")).join(", ") : null;
}

export function RecordingsPage({
  active,
  showBoxes,
  showPose,
  showLabels,
}: {
  active: boolean;
  showBoxes: boolean;
  showPose: boolean;
  showLabels: boolean;
}) {
  const [date, setDate] = useState(localDateValue);
  const [kindFilter, setKindFilter] = useState<RecordingKindFilter>("event");
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("all");
  const [personFilter, setPersonFilter] = useState("all");
  const [cameraFilter, setCameraFilter] = useState<CameraFilter>("all");
  const [timeFrom, setTimeFrom] = useState("");
  const [timeTo, setTimeTo] = useState("");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [payload, setPayload] = useState<RecordingsPayload | null>(null);
  const [selectedId, setSelectedId] = useState("");
  const [frameA, setFrameA] = useState<string | null>(null);
  const [frameB, setFrameB] = useState<string | null>(null);
  const [trackCountA, setTrackCountA] = useState(0);
  const [trackCountB, setTrackCountB] = useState(0);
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
  const filterMenuRef = useRef<HTMLDivElement>(null);

  const passageRelevant = kindFilter !== "background";

  const recordings = useMemo(
    () => (Array.isArray(payload?.recordings) ? payload.recordings : []),
    [payload],
  );

  const knownPeople = useMemo(
    () => Array.from(new Set(recordings.flatMap((item) => allKnownLabels(item)))).sort(),
    [recordings],
  );

  const filteredRecordings = useMemo(() => {
    const fromMinutes = parseTimeValue(timeFrom);
    const toMinutes = parseTimeValue(timeTo);
    return recordings.filter((item) => {
      if (kindFilter !== "all" && item.retention_class !== kindFilter) return false;

      const labels = allKnownLabels(item);
      if (personFilter === "known" && labels.length === 0) return false;
      if (personFilter === "unknown" && (item.unknown_track_count ?? 0) <= 0) return false;
      if (personFilter.startsWith("label:") && !labels.includes(personFilter.slice(6))) return false;

      if (passageRelevant) {
        if (passageFilter === "entry" && (item.entries ?? 0) <= 0) return false;
        if (passageFilter === "exit" && (item.exits ?? 0) <= 0) return false;
        if (passageFilter === "unconfirmed" && (item.unconfirmed_passages ?? 0) <= 0) return false;
        if (
          passageFilter === "activity"
          && (!item.has_people || (item.entries ?? 0) > 0 || (item.exits ?? 0) > 0)
        ) return false;
      }

      if (cameraFilter !== "all" && !cameraHasActivity(item, cameraFilter)) return false;

      const start = localMinutes(item.started_at);
      if (start !== null && (fromMinutes !== null || toMinutes !== null)) {
        const end = start + Math.max(0, item.duration_seconds ?? 0) / 60;
        if (fromMinutes !== null && end < fromMinutes) return false;
        if (toMinutes !== null && start > toMinutes) return false;
      }
      return true;
    });
  }, [cameraFilter, kindFilter, passageFilter, passageRelevant, personFilter, recordings, timeFrom, timeTo]);

  const selected = useMemo(
    () => recordings.find((item) => item.session_id === selectedId) ?? null,
    [recordings, selectedId],
  );

  const summary = useMemo(() => ({
    clips: recordings.length,
    seconds: recordings.reduce((sum, item) => sum + Math.max(0, item.duration_seconds ?? 0), 0),
    bytes: recordings.reduce((sum, item) => sum + Math.max(0, item.payload_bytes ?? 0), 0),
    events: recordings.filter((item) => item.retention_class === "event").length,
    entries: recordings.reduce((sum, item) => sum + Math.max(0, item.entries ?? 0), 0),
    exits: recordings.reduce((sum, item) => sum + Math.max(0, item.exits ?? 0), 0),
  }), [recordings]);

  const filtersActive = (passageRelevant && passageFilter !== "all")
    || personFilter !== "all"
    || cameraFilter !== "all"
    || Boolean(timeFrom)
    || Boolean(timeTo);

  const activeFilterCount = Number(personFilter !== "all")
    + Number(passageRelevant && passageFilter !== "all")
    + Number(cameraFilter !== "all")
    + Number(Boolean(timeFrom) || Boolean(timeTo));

  useEffect(() => {
    if (!filtersOpen) return;
    const closeOnPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof Node && !filterMenuRef.current?.contains(target)) {
        setFiltersOpen(false);
      }
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setFiltersOpen(false);
    };
    document.addEventListener("pointerdown", closeOnPointerDown);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnPointerDown);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [filtersOpen]);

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

  const showPair = useCallback(async (
    item: RecordingItem,
    atSeconds: number,
    busy = false,
  ) => {
    if (!item.playable) return;
    const includeA = item.videos?.A !== false;
    const includeB = item.videos?.B !== false;
    if (!includeA && !includeB) return;
    const requestId = ++frameRequest.current;
    if (busy) setViewerBusy(true);
    try {
      const packet = await recordingFramePair(
        item.session_id,
        atSeconds,
        includeA,
        includeB,
        { boxes: showBoxes, pose: showPose, labels: showLabels },
      );
      if (frameRequest.current !== requestId) return;
      if (includeA) setFrameA(packet.cameraA?.dataUrl ?? null);
      if (includeB) setFrameB(packet.cameraB?.dataUrl ?? null);
      setTrackCountA(Math.max(0, packet.cameraA?.trackCount ?? 0));
      setTrackCountB(Math.max(0, packet.cameraB?.trackCount ?? 0));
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
  }, [showBoxes, showLabels, showPose]);

  useEffect(() => {
    const requestId = ++focusRequest.current;
    setPlaying(false);
    positionRef.current = 0;
    setPosition(0);
    setDuration(Math.max(0, selected?.duration_seconds ?? 0));
    setViewerError(null);
    setFrameA(null);
    setFrameB(null);
    setTrackCountA(0);
    setTrackCountB(0);
    if (!selected || !active || !selected.playable) return;

    const loadInitialPair = async () => {
      let atSeconds = 0;
      if (selected.retention_class === "event" || selected.retention_class === "context") {
        try {
          const focus = await apiGet<RecordingFocus>(
            `/api/v1/recordings/${encodeURIComponent(selected.session_id)}/focus`,
          );
          if (focusRequest.current !== requestId) return;
          const suggestedTime = Number(focus.at_seconds);
          if (Number.isFinite(suggestedTime) && suggestedTime >= 0) {
            atSeconds = Math.min(suggestedTime, Math.max(0, selected.duration_seconds ?? suggestedTime));
          }
        } catch {
          // The saved clip remains usable if an older bridge cannot provide a
          // focus hint. Both synchronized cameras still start at time zero.
        }
      }
      if (focusRequest.current !== requestId) return;
      positionRef.current = atSeconds;
      setPosition(atSeconds);
      await showPair(selected, atSeconds, true);
    };

    void loadInitialPair();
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
    showPair,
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
      await showPair(selected, positionRef.current);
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
  }, [active, duration, playing, selected?.playable, selected?.session_id, selected?.target_fps, showPair]);

  const commitSeek = () => {
    if (!selected?.playable) return;
    setPlaying(false);
    void showPair(selected, positionRef.current, true);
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

  const clearFilters = () => {
    setPassageFilter("all");
    setPersonFilter("all");
    setCameraFilter("all");
    setTimeFrom("");
    setTimeTo("");
  };

  const selectedEvent = selected ? primaryEvent(selected) : null;
  const selectedKnown = selected ? allKnownLabels(selected) : [];
  const selectedTrigger = selected ? triggerSummary(selected) : null;
  const personFilterLabel = personFilter === "known"
    ? "Known people"
    : personFilter === "unknown"
      ? "Unknown people"
      : personFilter.startsWith("label:")
        ? personFilter.slice(6)
        : null;
  const passageFilterLabel = passageFilter === "entry"
    ? "Entries"
    : passageFilter === "exit"
      ? "Exits"
      : passageFilter === "unconfirmed"
        ? "Unconfirmed"
        : passageFilter === "activity"
          ? "Person activity"
          : null;
  const cameraFilterLabel = cameraFilter === "A"
    ? "Inside activity"
    : cameraFilter === "B"
      ? "Outside activity"
      : null;
  const timeFilterLabel = timeFrom || timeTo
    ? `${timeFrom || "Start"}-${timeTo || "End"}`
    : null;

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
              ["context", "Pre-event"],
              ["background", "Background"],
            ] as const).map(([value, label]) => (
              <button
                key={value}
                type="button"
                className={kindFilter === value ? "active" : ""}
                onClick={() => setKindFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="recordings-filter-menu" ref={filterMenuRef}>
            <button
              className={`recordings-filter-button ${filtersOpen || filtersActive ? "active" : ""}`}
              type="button"
              aria-expanded={filtersOpen}
              aria-controls="recordings-filter-panel"
              onClick={() => setFiltersOpen((value) => !value)}
            >
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M2 4h12M4.5 8h7M6.5 12h3" />
              </svg>
              <span>Filters</span>
              {activeFilterCount > 0 ? <strong>{activeFilterCount}</strong> : null}
            </button>
            {filtersOpen ? (
              <div id="recordings-filter-panel" className="recordings-filter-panel" aria-label="Recording filters">
                <label>
                  <span>Person</span>
                  <select value={personFilter} onChange={(event) => setPersonFilter(event.target.value)}>
                    <option value="all">Anyone</option>
                    <option value="known">Known people</option>
                    <option value="unknown">Unknown people</option>
                    {knownPeople.map((name) => <option key={name} value={`label:${name}`}>{name}</option>)}
                  </select>
                </label>
                {passageRelevant ? (
                  <label>
                    <span>Passage</span>
                    <select value={passageFilter} onChange={(event) => setPassageFilter(event.target.value as PassageFilter)}>
                      <option value="all">Any activity</option>
                      <option value="entry">Entries</option>
                      <option value="exit">Exits</option>
                      <option value="unconfirmed">Unconfirmed</option>
                      <option value="activity">Person activity only</option>
                    </select>
                  </label>
                ) : null}
                <label>
                  <span>Camera</span>
                  <select value={cameraFilter} onChange={(event) => setCameraFilter(event.target.value as CameraFilter)}>
                    <option value="all">Either camera</option>
                    <option value="A">Inside activity</option>
                    <option value="B">Outside activity</option>
                  </select>
                </label>
                <label className="recordings-time-filter">
                  <span>From</span>
                  <input type="time" value={timeFrom} onChange={(event) => setTimeFrom(event.target.value)} />
                </label>
                <label className="recordings-time-filter">
                  <span>To</span>
                  <input type="time" value={timeTo} onChange={(event) => setTimeTo(event.target.value)} />
                </label>
                {filtersActive ? (
                  <button className="recordings-clear-filters" type="button" onClick={clearFilters}>Clear all</button>
                ) : null}
              </div>
            ) : null}
          </div>
        </div>
        <div className="recordings-summary">
          <strong>{summary.events}</strong> events
          {summary.entries ? <span>{summary.entries} in</span> : null}
          {summary.exits ? <span>{summary.exits} out</span> : null}
          <span>{summary.clips} clips</span>
          <span>{formatBytes(summary.bytes)}</span>
        </div>
      </div>

      {!filtersOpen && filtersActive ? (
        <div className="recordings-active-filters" aria-label="Active recording filters">
          {personFilterLabel ? (
            <button type="button" onClick={() => setPersonFilter("all")}>{personFilterLabel}<span>x</span></button>
          ) : null}
          {passageRelevant && passageFilterLabel ? (
            <button type="button" onClick={() => setPassageFilter("all")}>{passageFilterLabel}<span>x</span></button>
          ) : null}
          {cameraFilterLabel ? (
            <button type="button" onClick={() => setCameraFilter("all")}>{cameraFilterLabel}<span>x</span></button>
          ) : null}
          {timeFilterLabel ? (
            <button type="button" onClick={() => { setTimeFrom(""); setTimeTo(""); }}>{timeFilterLabel}<span>x</span></button>
          ) : null}
        </div>
      ) : null}

      {catalogError && <div className="recordings-error" role="alert">{catalogError}</div>}

      <div className="recordings-workspace">
        <aside className="recordings-browser" aria-label="Recordings for selected day">
          <div className="recordings-list-head">
            <strong>{formatDayLabel(date)}</strong>
            <span>
              {filteredRecordings.length
                ? `${filteredRecordings.length}${filteredRecordings.length === recordings.length ? "" : ` of ${recordings.length}`}`
                : "No matches"}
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
                  <span className="recording-row-description">{eventSummary(item)}</span>
                  <small>{formatDuration(item.duration_seconds)} ? {formatBytes(item.payload_bytes)}</small>
                </span>
                <span className={`recording-kind kind-${item.retention_class ?? "background"}`}>
                  {badgeLabel(item)}
                </span>
              </button>
            ))}
            {!filteredRecordings.length && !catalogError && (
              <div className="recordings-empty">
                {recordings.length
                  ? "No recordings match these filters."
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
                  <span>{badgeLabel(selected)}</span>
                  <strong>{formatClock(selected.started_at)}</strong>
                  <small>{eventSummary(selected)}</small>
                </div>
                <div className="recording-sync-label">Synchronized cameras</div>
              </div>

              <div className="recording-synced-views">
                {(["A", "B"] as const).map((camera) => {
                  const src = camera === "A" ? frameA : frameB;
                  const count = camera === "A" ? trackCountA : trackCountB;
                  const available = selected.videos?.[camera] !== false;
                  return (
                    <div className="recording-camera-view" key={camera}>
                      <div className="recording-camera-label">
                        <strong>{cameraLabel(selected, camera)}</strong>
                        <span>{count > 0 ? `${count} ${count === 1 ? "person" : "people"}` : ""}</span>
                      </div>
                      <div className="recording-frame-wrap">
                        {src ? (
                          <img src={src} alt={`${cameraLabel(selected, camera)} recorded view`} />
                        ) : (
                          <div className="recording-frame-empty">
                            {!available
                              ? "Camera file unavailable for this clip."
                              : selected.state === "recording"
                                ? "This chunk is still being written."
                                : selected.playable
                                  ? "Loading recording..."
                                  : "No playable camera file is available."}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
                {viewerBusy && (frameA || frameB) ? <div className="recording-frame-loading">Loading...</div> : null}
              </div>

              {viewerError && <div className="recording-viewer-error" role="alert">{viewerError}</div>}

              <div className="recording-controls">
                <button
                  className="recording-play-button"
                  disabled={!selected.playable}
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

              <div className="recording-meta recording-meta-primary">
                {selectedKnown.length ? <span>{selectedKnown.join(", ")}</span> : null}
                {selectedEvent?.direction ? <span>{selectedEvent.direction}</span> : null}
                {selectedEvent?.source_role && selectedEvent?.arrival_role ? (
                  <span>{String(selectedEvent.source_role).replace("_cam", "")}{" -> "}{String(selectedEvent.arrival_role).replace("_cam", "")}</span>
                ) : null}
                {selectedEvent?.confidence != null ? <span>{Math.round(selectedEvent.confidence * 100)}% passage confidence</span> : null}
                {selected.peak_people ? <span>peak {selected.peak_people} people</span> : null}
                {(selected.cameras?.A?.peak_people ?? 0) > 0 ? <span>inside peak {selected.cameras?.A?.peak_people}</span> : null}
                {(selected.cameras?.B?.peak_people ?? 0) > 0 ? <span>outside peak {selected.cameras?.B?.peak_people}</span> : null}
              </div>
              <div className="recording-meta">
                <span>{selected.target_fps ? `${selected.target_fps} FPS recorded` : "Recorded"}</span>
                <span>Synced review up to {REVIEW_FPS_CAP} FPS</span>
                {selectedTrigger ? <span>{selectedTrigger}</span> : null}
                {selected.retention_class === "context" ? <span>footage immediately before its linked event</span> : null}
                {selected.dropped_pairs ? <span className="warn-text">{selected.dropped_pairs} recorder drops</span> : null}
              </div>
            </>
          ) : (
            <div className="recording-detail-empty">
              <strong>No recording selected</strong>
              <span>Choose a recording from the filtered list.</span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
