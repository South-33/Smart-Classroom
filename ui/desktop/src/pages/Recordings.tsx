import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, recordingFramePair } from "../api";
import {
  buildTimelineEvents,
  buildTimelineSegments,
  containingTimelineSegment,
  mergedCoverageSeconds,
  recordingStartMs,
  resolveTimelineTime,
  type TimelineEvent,
  type TimelineSegment,
} from "../lib/recordingTimeline";
import type { RecordingFocus, RecordingItem, RecordingsPayload } from "../types";

type PassageFilter = "all" | "entry" | "exit" | "unconfirmed" | "activity";
type CameraFilter = "all" | "A" | "B";
type PlaybackSpeed = 1 | 2 | 4;

const REVIEW_FPS_CAP = 8;
const PLAYBACK_SPEEDS: PlaybackSpeed[] = [1, 2, 4];

function localDateValue(date = new Date()): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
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

function formatClock(value?: string | number): string {
  if (value === undefined || value === null || value === "") return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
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

function formatBytes(value?: number): string {
  const bytes = Math.max(0, value ?? 0);
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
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

function parseTimeValue(value: string): number | null {
  if (!value) return null;
  const [hours, minutes] = value.split(":").map(Number);
  if (!Number.isFinite(hours) || !Number.isFinite(minutes)) return null;
  return hours * 60 + minutes;
}

function localMinutes(valueMs: number): number {
  const date = new Date(valueMs);
  return date.getHours() * 60 + date.getMinutes() + date.getSeconds() / 60;
}

function cameraLabel(item: RecordingItem | null, slot: "A" | "B"): string {
  const role = item?.cameras?.[slot]?.role;
  if (typeof role === "string" && role) {
    const normalized = role.replace("_cam", "").replaceAll("_", " ");
    return normalized.charAt(0).toUpperCase() + normalized.slice(1);
  }
  return slot === "A" ? "Inside" : "Outside";
}

function eventPeriodLabel(valueMs: number): string {
  const hour = new Date(valueMs).getHours();
  if (hour < 12) return "Morning";
  if (hour < 17) return "Afternoon";
  return "Evening";
}

function eventPrimaryLabel(event: TimelineEvent): string {
  if (event.knownLabels.length) return event.knownLabels.slice(0, 2).join(", ");
  if (event.peakPeople <= 0) return "Activity";
  return `${event.peakPeople} ${event.peakPeople === 1 ? "person" : "people"}`;
}

function eventLocationLabel(event: TimelineEvent): string {
  if (event.cameraA && event.cameraB) return "Inside + Outside";
  if (event.cameraA) return "Inside";
  if (event.cameraB) return "Outside";
  return "Doorway";
}

function eventSignalLabel(event: TimelineEvent): string | null {
  if (event.entries && !event.exits) return "Entry";
  if (event.exits && !event.entries) return "Exit";
  if (event.knownLabels.length) return "Known";
  if (event.unconfirmedPassages > 0) return "Review";
  return null;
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
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("all");
  const [personFilter, setPersonFilter] = useState("all");
  const [cameraFilter, setCameraFilter] = useState<CameraFilter>("all");
  const [timeFrom, setTimeFrom] = useState("");
  const [timeTo, setTimeTo] = useState("");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [payload, setPayload] = useState<RecordingsPayload | null>(null);
  const [selectedEventId, setSelectedEventId] = useState("");
  const [frameA, setFrameA] = useState<string | null>(null);
  const [frameB, setFrameB] = useState<string | null>(null);
  const [trackCountA, setTrackCountA] = useState(0);
  const [trackCountB, setTrackCountB] = useState(0);
  const [positionMs, setPositionMs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [viewerError, setViewerError] = useState<string | null>(null);

  const catalogRequest = useRef(0);
  const frameRequest = useRef(0);
  const focusRequest = useRef(0);
  const positionRef = useRef(0);
  const autoDaySelected = useRef(false);
  const initializedDate = useRef("");
  const dateInputRef = useRef<HTMLInputElement>(null);
  const filterMenuRef = useRef<HTMLDivElement>(null);
  const seekingRef = useRef(false);
  const resumeAfterSeekRef = useRef(false);

  const recordings = useMemo(
    () => (Array.isArray(payload?.recordings) ? payload.recordings : []),
    [payload],
  );
  const segments = useMemo(() => buildTimelineSegments(recordings), [recordings]);
  const events = useMemo(() => buildTimelineEvents(recordings), [recordings]);
  const timelineStartMs = segments[0]?.startMs ?? 0;
  const timelineEndMs = segments.length ? segments[segments.length - 1].endMs : 0;
  const timelineDurationSeconds = Math.max(0, (timelineEndMs - timelineStartMs) / 1000);

  const knownPeople = useMemo(
    () => Array.from(new Set(events.flatMap((event) => event.knownLabels))).sort(),
    [events],
  );

  const filteredEvents = useMemo(() => {
    const fromMinutes = parseTimeValue(timeFrom);
    const toMinutes = parseTimeValue(timeTo);
    return events.filter((event) => {
      if (personFilter === "known" && event.knownLabels.length === 0) return false;
      if (personFilter === "unknown" && event.unknownTrackCount <= 0) return false;
      if (personFilter.startsWith("label:") && !event.knownLabels.includes(personFilter.slice(6))) return false;

      if (passageFilter === "entry" && event.entries <= 0) return false;
      if (passageFilter === "exit" && event.exits <= 0) return false;
      if (passageFilter === "unconfirmed" && event.unconfirmedPassages <= 0) return false;
      if (passageFilter === "activity" && (event.entries > 0 || event.exits > 0)) return false;

      if (cameraFilter === "A" && !event.cameraA) return false;
      if (cameraFilter === "B" && !event.cameraB) return false;

      const eventStart = localMinutes(event.startMs);
      const eventEnd = localMinutes(event.endMs);
      if (fromMinutes !== null && eventEnd < fromMinutes) return false;
      if (toMinutes !== null && eventStart > toMinutes) return false;
      return true;
    });
  }, [cameraFilter, events, passageFilter, personFilter, timeFrom, timeTo]);

  const groupedFilteredEvents = useMemo(() => {
    const groups: Array<{ label: string; events: TimelineEvent[] }> = [];
    for (const event of filteredEvents) {
      const label = eventPeriodLabel(event.startMs);
      const current = groups[groups.length - 1];
      if (current?.label === label) current.events.push(event);
      else groups.push({ label, events: [event] });
    }
    return groups;
  }, [filteredEvents]);

  const currentSegment = useMemo(
    () => containingTimelineSegment(segments, positionMs),
    [positionMs, segments],
  );

  const totalBytes = useMemo(
    () => recordings.reduce((sum, item) => sum + Math.max(0, item.payload_bytes ?? 0), 0),
    [recordings],
  );
  const coverageSeconds = useMemo(() => mergedCoverageSeconds(segments), [segments]);

  const filtersActive = passageFilter !== "all"
    || personFilter !== "all"
    || cameraFilter !== "all"
    || Boolean(timeFrom)
    || Boolean(timeTo);
  const activeFilterCount = Number(passageFilter !== "all")
    + Number(personFilter !== "all")
    + Number(cameraFilter !== "all")
    + Number(Boolean(timeFrom || timeTo));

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

  useEffect(() => {
    if (!filtersOpen) return;
    const close = (event: MouseEvent) => {
      if (!filterMenuRef.current?.contains(event.target as Node)) setFiltersOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setFiltersOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", escape);
    };
  }, [filtersOpen]);

  const showAt = useCallback(async (
    requestedMs: number,
    direction: "nearest" | "forward" = "nearest",
  ): Promise<{ segment: TimelineSegment; timeMs: number } | null> => {
    const resolved = resolveTimelineTime(segments, requestedMs, direction);
    if (!resolved) return null;
    const { segment } = resolved;
    const localSeconds = Math.max(0, Math.min(
      (resolved.timeMs - segment.startMs) / 1000,
      Math.max(0, segment.item.duration_seconds ?? 0),
    ));
    const includeA = segment.item.videos?.A !== false;
    const includeB = segment.item.videos?.B !== false;
    if (!includeA && !includeB) return null;

    const requestId = ++frameRequest.current;
    try {
      const packet = await recordingFramePair(
        segment.item.session_id,
        localSeconds,
        includeA,
        includeB,
        { boxes: showBoxes, pose: showPose, labels: showLabels },
      );
      if (frameRequest.current !== requestId) return null;
      setFrameA(includeA ? packet.cameraA?.dataUrl ?? null : null);
      setFrameB(includeB ? packet.cameraB?.dataUrl ?? null : null);
      setTrackCountA(Math.max(0, packet.cameraA?.trackCount ?? 0));
      setTrackCountB(Math.max(0, packet.cameraB?.trackCount ?? 0));
      const actualLocal = Number.isFinite(packet.atSeconds) ? packet.atSeconds : localSeconds;
      const actualMs = segment.startMs + Math.max(0, actualLocal) * 1000;
      positionRef.current = actualMs;
      setPositionMs(actualMs);
      setViewerError(null);
      return { segment, timeMs: actualMs };
    } catch (error) {
      if (frameRequest.current !== requestId) return null;
      setViewerError(recordingError(error));
      setPlaying(false);
      return null;
    }
  }, [segments, showBoxes, showLabels, showPose]);

  const jumpToEvent = useCallback(async (event: TimelineEvent) => {
    setPlaying(false);
    setSelectedEventId(event.id);
    const requestId = ++focusRequest.current;
    let targetMs = event.markerMs;
    try {
      const focus = await apiGet<RecordingFocus>(
        `/api/v1/recordings/${encodeURIComponent(event.focusItem.session_id)}/focus`,
      );
      if (focusRequest.current !== requestId) return;
      const atSeconds = Number(focus.at_seconds);
      const itemStart = recordingStartMs(event.focusItem);
      if (itemStart !== null && Number.isFinite(atSeconds) && atSeconds >= 0) {
        targetMs = itemStart + atSeconds * 1000;
      }
    } catch {
      // The group start remains a valid jump target on an older bridge.
    }
    if (focusRequest.current !== requestId) return;
    await showAt(targetMs, "nearest");
  }, [showAt]);

  useEffect(() => {
    if (!active || !segments.length) return;
    if (initializedDate.current === date) return;
    initializedDate.current = date;
    const firstEvent = filteredEvents[0] ?? events[0] ?? null;
    if (firstEvent) {
      void jumpToEvent(firstEvent);
      return;
    }
    const target = Math.max(segments[0].startMs, timelineEndMs - 1000);
    positionRef.current = target;
    setPositionMs(target);
    void showAt(target);
  }, [active, date, events, filteredEvents, jumpToEvent, segments, showAt, timelineEndMs]);

  useEffect(() => {
    if (!selectedEventId) return;
    if (filteredEvents.some((event) => event.id === selectedEventId)) return;
    const next = filteredEvents[0];
    if (next) void jumpToEvent(next);
    else setSelectedEventId("");
  }, [filteredEvents, jumpToEvent, selectedEventId]);

  useEffect(() => {
    if (active) return;
    setPlaying(false);
    frameRequest.current += 1;
    focusRequest.current += 1;
  }, [active]);

  useEffect(() => {
    if (!active || !playing || !segments.length) return;
    let cancelled = false;
    let timer = 0;

    const tick = async () => {
      if (cancelled) return;
      const resolved = resolveTimelineTime(segments, positionRef.current, "forward");
      if (!resolved) {
        setPlaying(false);
        return;
      }
      const shown = await showAt(resolved.timeMs, "forward");
      if (cancelled || !shown) return;

      const sourceFps = Math.max(1, shown.segment.item.target_fps ?? 1);
      const reviewFps = Math.min(REVIEW_FPS_CAP, sourceFps);
      const stepMs = (1000 / reviewFps) * playbackSpeed;
      const nextRequested = shown.timeMs + stepMs;
      const next = resolveTimelineTime(segments, nextRequested, "forward");
      if (!next) {
        setPlaying(false);
        return;
      }
      positionRef.current = next.timeMs;
      setPositionMs(next.timeMs);
      timer = window.setTimeout(() => void tick(), 1000 / reviewFps);
    };

    void tick();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      frameRequest.current += 1;
    };
  }, [active, playbackSpeed, playing, segments, showAt]);

  const clearFilters = () => {
    setPassageFilter("all");
    setPersonFilter("all");
    setCameraFilter("all");
    setTimeFrom("");
    setTimeTo("");
  };

  const beginSeek = () => {
    if (seekingRef.current) return;
    seekingRef.current = true;
    resumeAfterSeekRef.current = playing;
    if (playing) setPlaying(false);
  };

  const commitSeek = async () => {
    if (!seekingRef.current) return;
    const resume = resumeAfterSeekRef.current;
    seekingRef.current = false;
    resumeAfterSeekRef.current = false;
    setSelectedEventId("");
    const shown = await showAt(positionRef.current, "nearest");
    if (resume && shown) setPlaying(true);
  };

  const jumpBy = async (seconds: number) => {
    const nextMs = Math.max(timelineStartMs, Math.min(timelineEndMs, positionRef.current + seconds * 1000));
    const resume = playing;
    if (resume) setPlaying(false);
    setSelectedEventId("");
    positionRef.current = nextMs;
    setPositionMs(nextMs);
    const shown = await showAt(nextMs, "nearest");
    if (resume && shown) setPlaying(true);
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
  const timeFilterLabel = timeFrom || timeTo ? `${timeFrom || "Start"}-${timeTo || "End"}` : null;

  const sliderValue = timelineStartMs && positionMs
    ? Math.max(0, Math.min(timelineDurationSeconds, (positionMs - timelineStartMs) / 1000))
    : 0;

  return (
    <div className="page recordings-page compact-page">
      <div className="recordings-toolbar" ref={filterMenuRef}>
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
                initializedDate.current = "";
                setDate(event.target.value);
                setSelectedEventId("");
                setPlaying(false);
              }}
            />
          </div>

          <div className="recordings-filter-menu">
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
              <div id="recordings-filter-panel" className="recordings-filter-panel" aria-label="Event filters">
                <label>
                  <span>Person</span>
                  <select value={personFilter} onChange={(event) => setPersonFilter(event.target.value)}>
                    <option value="all">Anyone</option>
                    <option value="known">Known people</option>
                    <option value="unknown">Unknown people</option>
                    {knownPeople.map((name) => <option key={name} value={`label:${name}`}>{name}</option>)}
                  </select>
                </label>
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
          <strong>{events.length}</strong> events
          <span>{formatDuration(coverageSeconds)} recorded</span>
          <span>{formatBytes(totalBytes)}</span>
        </div>
      </div>

      {!filtersOpen && filtersActive ? (
        <div className="recordings-active-filters" aria-label="Active event filters">
          {personFilterLabel ? (
            <button type="button" onClick={() => setPersonFilter("all")}>{personFilterLabel}<span>x</span></button>
          ) : null}
          {passageFilterLabel ? (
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
        <aside className="recordings-browser" aria-label="Events for selected day">
          <div className="recordings-list-head">
            <strong>Moments</strong>
            <span>{filteredEvents.length}{filteredEvents.length === events.length ? "" : ` of ${events.length}`}</span>
          </div>
          <div className="recordings-list">
            {groupedFilteredEvents.map((group) => (
              <div className="recordings-event-group" key={group.label}>
                <div className="recordings-event-group-label">{group.label}</div>
                {group.events.map((event) => {
                  const signal = eventSignalLabel(event);
                  return (
                    <button
                      key={event.id}
                      className={`recording-row ${selectedEventId === event.id ? "selected" : ""} ${signal ? "has-signal" : ""}`}
                      onClick={() => void jumpToEvent(event)}
                    >
                      <span className="recording-row-time">{formatClock(event.startMs)}</span>
                      <span className="recording-row-main">
                        <strong>{eventPrimaryLabel(event)}</strong>
                        <small>{eventLocationLabel(event)} / {formatDuration((event.endMs - event.startMs) / 1000)}</small>
                      </span>
                      {signal ? <span className={`recording-signal signal-${signal.toLowerCase()}`}>{signal}</span> : null}
                    </button>
                  );
                })}
              </div>
            ))}
            {!filteredEvents.length && !catalogError ? (
              <div className="recordings-empty">
                {events.length ? "No events match these filters." : "No events were detected on this day."}
              </div>
            ) : null}
          </div>
        </aside>

        <section className="recording-viewer">
          {segments.length ? (
            <>
              <div className="recording-synced-views">
                {(["A", "B"] as const).map((camera) => {
                  const src = camera === "A" ? frameA : frameB;
                  const count = camera === "A" ? trackCountA : trackCountB;
                  const available = currentSegment?.item.videos?.[camera] !== false;
                  return (
                    <div className="recording-camera-view" key={camera}>
                      <div className="recording-camera-label">
                        <strong>{cameraLabel(currentSegment?.item ?? null, camera)}</strong>
                        <span>{count > 0 ? `${count} ${count === 1 ? "person" : "people"}` : ""}</span>
                      </div>
                      <div className="recording-frame-wrap">
                        {src ? (
                          <img src={src} alt={`${cameraLabel(currentSegment?.item ?? null, camera)} recorded view`} />
                        ) : (
                          <div className="recording-frame-empty">
                            {!available ? "Camera footage is unavailable here." : "Loading recording..."}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>

              {viewerError && <div className="recording-viewer-error" role="alert">{viewerError}</div>}

              <div className="recording-controls recording-day-controls">
                <div className="recording-transport" aria-label="Playback controls">
                  <button
                    className="recording-play-button"
                    type="button"
                    onClick={() => {
                      if (positionRef.current >= timelineEndMs - 1) {
                        positionRef.current = timelineStartMs;
                        setPositionMs(timelineStartMs);
                      }
                      setPlaying((value) => !value);
                    }}
                  >
                    {playing ? "Pause" : "Play"}
                  </button>
                  <button type="button" onClick={() => void jumpBy(-10)} aria-label="Back 10 seconds">−10s</button>
                  <button type="button" onClick={() => void jumpBy(10)} aria-label="Forward 10 seconds">+10s</button>
                </div>
                <span className="recording-current-time">{formatClock(positionMs || timelineStartMs)}</span>
                <div className="recording-day-timeline">
                  <div className="recording-day-coverage" aria-hidden="true">
                    {segments.map((segment) => {
                      const left = timelineDurationSeconds > 0
                        ? ((segment.startMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100
                        : 0;
                      const width = timelineDurationSeconds > 0
                        ? ((segment.endMs - segment.startMs) / 1000 / timelineDurationSeconds) * 100
                        : 0;
                      return (
                        <span
                          key={segment.item.session_id}
                          className={segment.item.retention_class === "event" ? "event" : "background"}
                          style={{ left: `${left}%`, width: `${Math.max(width, 0.08)}%` }}
                        />
                      );
                    })}
                    {events.map((event) => {
                      const left = timelineDurationSeconds > 0
                        ? ((event.markerMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100
                        : 0;
                      return <i key={event.id} style={{ left: `${Math.max(0, Math.min(100, left))}%` }} />;
                    })}
                  </div>
                  <input
                    aria-label="Recording time"
                    type="range"
                    min={0}
                    max={Math.max(0.01, timelineDurationSeconds)}
                    step={0.1}
                    value={sliderValue}
                    onChange={(event) => {
                      const nextMs = timelineStartMs + Number(event.target.value) * 1000;
                      positionRef.current = nextMs;
                      setPositionMs(nextMs);
                    }}
                    onPointerDown={beginSeek}
                    onPointerUp={() => void commitSeek()}
                    onPointerCancel={() => void commitSeek()}
                    onKeyDown={beginSeek}
                    onKeyUp={() => void commitSeek()}
                    onBlur={() => void commitSeek()}
                  />
                </div>
                <span className="recording-end-time">{formatClock(timelineEndMs)}</span>
                <div className="recording-speed-controls" aria-label="Playback speed">
                  {PLAYBACK_SPEEDS.map((speed) => (
                    <button
                      key={speed}
                      type="button"
                      className={playbackSpeed === speed ? "active" : ""}
                      onClick={() => setPlaybackSpeed(speed)}
                    >
                      {speed}x
                    </button>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div className="recording-detail-empty">
              <strong>No recorded footage</strong>
              <span>Choose another day or wait for the current recording segment to close.</span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
