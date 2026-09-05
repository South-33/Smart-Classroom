import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  apiGet,
  recordingFramePair,
  setRecordingPassageIdentity,
  type RecordingFramePairPacket,
} from "../api";
import { CameraPreview } from "../components/CameraPreview";
import { Segmented } from "../components/Controls";
import { formatDayValue, localDayValue } from "../components/MonthNavigator";
import {
  allKnownLabels,
  buildCoveragePeriods,
  buildKnownTimelineEvents,
  buildPassageTimelineEvents,
  buildTimelineEvents,
  buildTimelineSegments,
  containingTimelineSegment,
  eventReviewStartMs,
  focusedPassageEvent,
  mergedCoverageSeconds,
  playbackTargetMs,
  recordingStartMs,
  resolveTimelineTime,
  timelineGapAt,
  type TimelineEvent,
  type TimelineSegment,
} from "../lib/recordingTimeline";
import { record, text } from "../lib/data";
import { startSerialPoll } from "../lib/serialPoll";
import type {
  RecordingFocus,
  RecordingItem,
  RecordingOpenRequest,
  RecordingsPayload,
  SmartCampusStatus,
} from "../types";

type PassageFilter = "crossings" | "entry" | "exit" | "unconfirmed" | "activity";
type CameraFilter = "all" | "A" | "B";
type PlaybackSpeed = 1 | 2 | 4;
type RecordingMode = "all" | "events" | "known";

const REVIEW_FPS_CAP = 10;
const FRAME_CACHE_SIZE = 24;
const CATALOG_CACHE_SIZE = 4;
const PLAYBACK_SPEEDS: PlaybackSpeed[] = [1, 2, 4];

function formatClockMinute(value?: string | number): string {
  if (value === undefined || value === null || value === "") return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
  }).format(date);
}

function formatClockPrecise(value?: string | number): string {
  if (value === undefined || value === null || value === "") return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
}

function formatSavedDuration(value?: number): string {
  const seconds = Math.max(0, Number(value ?? 0));
  if (seconds < 60) return seconds > 0 ? "<1m" : "0m";
  const minutes = Math.max(1, Math.round(seconds / 60));
  const hours = Math.floor(minutes / 60);
  const remainder = minutes % 60;
  if (hours && remainder) return `${hours}h ${String(remainder).padStart(2, "0")}m`;
  if (hours) return `${hours}h`;
  return `${minutes}m`;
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
  if (
    lower.includes("timed out")
    || lower.includes("connection")
    || lower.includes("error sending request")
    || lower.includes("request failed")
  ) {
    return "The recording library could not be reached. It will retry automatically when the Jetson connection returns.";
  }
  return raw;
}

function isSupersededRecordingRequest(error: unknown): boolean {
  const raw = error instanceof Error ? error.message : String(error);
  return raw.toLowerCase().includes("recording request superseded");
}

function eventPeriodLabel(valueMs: number): string {
  return new Intl.DateTimeFormat(undefined, { hour: "numeric" }).format(new Date(valueMs));
}

function eventPrimaryLabel(event: TimelineEvent): string {
  const passage = focusedPassageEvent(event);
  const direction = String(passage?.direction || "").toLowerCase();
  const confirmed = String(passage?.status || "").toLowerCase() === "confirmed";
  const identity = passageIdentityLabel(passage);
  if (confirmed && direction === "entry") return identity ? `${identity} entered` : "Someone entered";
  if (confirmed && direction === "exit") return identity ? `${identity} exited` : "Someone exited";
  if (!confirmed && direction === "entry") return "Possible entry";
  if (!confirmed && direction === "exit") return "Possible exit";
  if (!confirmed && passage) return "Unconfirmed crossing";
  if (event.entries > 0) return "Entry";
  if (event.exits > 0) return "Exit";
  if (event.knownLabels.length) return event.knownLabels.slice(0, 2).join(", ");
  if (event.peakPeople <= 0) return "Activity";
  return `${event.peakPeople} ${event.peakPeople === 1 ? "person" : "people"}`;
}

function passageIdentityLabel(event?: TimelineEvent["passageEvents"][number]): string | null {
  const label = String(event?.identity_label || "").trim();
  if (!label || label.toLowerCase().startsWith("unknown")) return null;
  return label;
}

function passageConfidenceLabel(event?: TimelineEvent["passageEvents"][number]): string | null {
  if (event?.confidence === null || event?.confidence === undefined) return null;
  const confidence = Number(event.confidence);
  if (!Number.isFinite(confidence)) return null;
  return `${Math.round(Math.max(0, Math.min(1, confidence)) * 100)}%`;
}

function eventLocationLabel(event: TimelineEvent): string {
  const passage = focusedPassageEvent(event);
  const direction = String(passage?.direction || "").toLowerCase();
  if (direction === "entry") return "Outside to inside";
  if (direction === "exit") return "Inside to outside";
  if (event.cameraA && event.cameraB) return "Inside and outside";
  if (event.cameraA) return "Inside";
  if (event.cameraB) return "Outside";
  return event.unconfirmedPassages > 0 ? "Crossing not confirmed" : "Activity";
}

function eventSignalLabel(event: TimelineEvent): string | null {
  const confirmed = focusedPassageEvent(event);
  const direction = String(confirmed?.direction || "").toLowerCase();
  const isConfirmed = String(confirmed?.status || "").toLowerCase() === "confirmed";
  if (isConfirmed && direction === "entry") return "Entry";
  if (isConfirmed && direction === "exit") return "Exit";
  if (event.entries && !event.exits) return "Entry";
  if (event.exits && !event.entries) return "Exit";
  if (event.unconfirmedPassages > 0) return "Unconfirmed";
  if (event.cameraA && !event.cameraB) return "Inside";
  if (event.cameraB && !event.cameraA) return "Outside";
  if (event.knownLabels.length) return "Seen";
  return null;
}

function passageMomentLabel(event: TimelineEvent["passageEvents"][number]): string {
  const direction = String(event.direction || "").toLowerCase();
  const confirmed = String(event.status || "").toLowerCase() === "confirmed";
  const identity = passageIdentityLabel(event);
  if (confirmed && direction === "entry") return identity ? `${identity} entered` : "Someone entered";
  if (confirmed && direction === "exit") return identity ? `${identity} exited` : "Someone exited";
  if (direction === "entry") return "Possible entry";
  if (direction === "exit") return "Possible exit";
  return "Unconfirmed crossing";
}

function recorderHealthReason(reason?: string): string | null {
  switch (reason) {
    case "engine_throughput_low":
      return "AI throughput is low";
    case "camera_ring_backpressure":
      return "camera capture is under pressure";
    case "memory_critical":
      return "memory pressure is critical";
    case "temperature_high":
      return "the Jetson is too hot";
    case "engine_not_running":
      return "the engine is not running";
    default:
      return reason ? reason.replaceAll("_", " ") : null;
  }
}

function recorderPauseReason(item: RecordingItem): string | null {
  if (item.ended_reason !== "health_suspension") return null;
  const reason = item.health_reasons?.[0];
  const detail = recorderHealthReason(reason);
  return detail ? `Recorder paused because ${detail}` : "Recorder paused to protect the live pipeline";
}

function cachedCatalog(
  cache: Map<string, RecordingsPayload>,
  day: string,
): RecordingsPayload | undefined {
  const cached = cache.get(day);
  if (!cached) return undefined;
  cache.delete(day);
  cache.set(day, cached);
  return cached;
}

function rememberCatalog(
  cache: Map<string, RecordingsPayload>,
  day: string,
  payload: RecordingsPayload,
): void {
  cache.delete(day);
  cache.set(day, payload);
  while (cache.size > CATALOG_CACHE_SIZE) {
    const oldest = cache.keys().next().value as string | undefined;
    if (!oldest) break;
    cache.delete(oldest);
  }
}

function recordingFrameCacheKey(
  item: RecordingItem,
  localSeconds: number,
  includeA: boolean,
  includeB: boolean,
  showBoxes: boolean,
  showPose: boolean,
  showLabels: boolean,
): string {
  const fps = Math.max(1, Number(item.target_fps ?? 1));
  const frameIndex = Math.max(0, Math.round(localSeconds * fps));
  return `${item.session_id}:${frameIndex}:${includeA ? 1 : 0}${includeB ? 1 : 0}:${showBoxes ? 1 : 0}${showPose ? 1 : 0}${showLabels ? 1 : 0}`;
}

function cachedFrame(
  cache: Map<string, RecordingFramePairPacket>,
  key: string,
): RecordingFramePairPacket | undefined {
  const packet = cache.get(key);
  if (!packet) return undefined;
  cache.delete(key);
  cache.set(key, packet);
  return packet;
}

function rememberFrame(
  cache: Map<string, RecordingFramePairPacket>,
  key: string,
  packet: RecordingFramePairPacket,
): void {
  cache.delete(key);
  cache.set(key, packet);
  while (cache.size > FRAME_CACHE_SIZE) {
    const oldest = cache.keys().next().value as string | undefined;
    if (!oldest) break;
    cache.delete(oldest);
  }
}

export function RecordingsPage({
  active,
  status,
  showBoxes,
  showPose,
  showLabels,
  onOverlayChange,
  openRequest,
  previewHost,
}: {
  active: boolean;
  status: SmartCampusStatus | null;
  showBoxes: boolean;
  showPose: boolean;
  showLabels: boolean;
  onOverlayChange?: (name: "boxes" | "pose" | "labels", enabled: boolean) => void;
  openRequest?: RecordingOpenRequest | null;
  previewHost?: HTMLElement | null;
}) {
  const [date, setDate] = useState(localDayValue);
  const [mode, setMode] = useState<RecordingMode>("events");
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("crossings");
  const [cameraFilter, setCameraFilter] = useState<CameraFilter>("all");
  const [personFilter, setPersonFilter] = useState("known");
  const [payload, setPayload] = useState<RecordingsPayload | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [selectedEventId, setSelectedEventId] = useState("");
  const [expandedEventId, setExpandedEventId] = useState<string | null>(null);
  const [frameA, setFrameA] = useState<string | null>(null);
  const [frameB, setFrameB] = useState<string | null>(null);
  const [positionMs, setPositionMs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [seeking, setSeeking] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [gapNotice, setGapNotice] = useState<{ durationMs: number; availableAtMs: number; reason?: string | null } | null>(null);
  const [identityDraft, setIdentityDraft] = useState("");
  const [identitySaving, setIdentitySaving] = useState(false);
  const [identityError, setIdentityError] = useState<string | null>(null);

  const catalogRequest = useRef(0);
  const frameRequest = useRef(0);
  const focusRequest = useRef(0);
  const positionRef = useRef(0);
  const autoDaySelected = useRef(false);
  const initializedDate = useRef("");
  const seekingRef = useRef(false);
  const seekRequest = useRef(0);
  const handledOpenRequest = useRef(0);
  const eventJumpTimer = useRef<number | null>(null);
  const optionsRef = useRef<HTMLDetailsElement>(null);
  const overlayState = useRef(`${showBoxes}:${showPose}:${showLabels}`);
  const frameCache = useRef(new Map<string, RecordingFramePairPacket>());
  const catalogCache = useRef(new Map<string, RecordingsPayload>());

  const recordings = useMemo(
    () => (payload?.date === date && Array.isArray(payload.recordings) ? payload.recordings : []),
    [date, payload?.date, payload?.recordings],
  );
  const segments = useMemo(() => buildTimelineSegments(recordings), [recordings]);
  const segmentsRef = useRef<TimelineSegment[]>(segments);
  segmentsRef.current = segments;
  const coveragePeriods = useMemo(() => buildCoveragePeriods(segments), [segments]);
  const events = useMemo(() => buildTimelineEvents(recordings), [recordings]);
  const passageEvents = useMemo(() => buildPassageTimelineEvents(recordings), [recordings]);
  const knownMoments = useMemo(() => buildKnownTimelineEvents(recordings), [recordings]);
  const timelineStartMs = segments[0]?.startMs ?? 0;
  const timelineEndMs = segments.length ? segments[segments.length - 1].endMs : 0;
  const timelineDurationSeconds = Math.max(0, (timelineEndMs - timelineStartMs) / 1000);

  const knownPeople = useMemo(
    () => Array.from(new Set(recordings.flatMap(allKnownLabels).filter(Boolean))).sort(),
    [recordings],
  );
  const enrolledPeople = useMemo(() => {
    const enrollment = record(status?.enrollment);
    const states = Array.isArray(enrollment.identity_states) ? enrollment.identity_states : [];
    const labels = states.length
      ? states.map((item) => text(record(item).label).trim())
      : (Array.isArray(enrollment.identities) ? enrollment.identities.map((item) => text(item).trim()) : []);
    return Array.from(new Set(labels.filter(Boolean))).sort((a, b) => a.localeCompare(b));
  }, [status]);

  const eventResults = useMemo(() => {
    const source = passageFilter === "activity"
      ? events.filter((event) => event.passageEvents.length === 0)
      : passageEvents;
    return source.filter((event) => {
      const hasConfirmedCrossing = event.entries > 0 || event.exits > 0;
      if (passageFilter === "crossings" && !hasConfirmedCrossing) return false;
      if (passageFilter === "entry" && event.entries <= 0) return false;
      if (passageFilter === "exit" && event.exits <= 0) return false;
      if (passageFilter === "unconfirmed" && event.unconfirmedPassages <= 0) return false;
      if (cameraFilter === "A" && !event.cameraA) return false;
      if (cameraFilter === "B" && !event.cameraB) return false;
      return true;
    });
  }, [cameraFilter, events, passageEvents, passageFilter]);

  const knownResults = useMemo(() => knownMoments.filter((event) => {
    if (personFilter.startsWith("label:") && !event.knownLabels.includes(personFilter.slice(6))) return false;
    if (cameraFilter === "A" && !event.cameraA) return false;
    if (cameraFilter === "B" && !event.cameraB) return false;
    return true;
  }), [cameraFilter, knownMoments, personFilter]);

  const visibleEvents = mode === "known" ? knownResults : mode === "events" ? eventResults : events;
  const confirmedMovementEvents = useMemo(
    () => passageEvents.filter((event) => event.entries > 0 || event.exits > 0),
    [passageEvents],
  );
  const markerEvents = mode === "all" ? confirmedMovementEvents : visibleEvents;
  const groupedVisibleEvents = useMemo(() => {
    const groups: Array<{ label: string; events: TimelineEvent[] }> = [];
    for (const event of visibleEvents) {
      const label = eventPeriodLabel(event.markerMs);
      const current = groups[groups.length - 1];
      if (current?.label === label) current.events.push(event);
      else groups.push({ label, events: [event] });
    }
    return groups;
  }, [visibleEvents]);

  const currentSegment = useMemo(
    () => containingTimelineSegment(segments, positionMs),
    [positionMs, segments],
  );
  const coverageSeconds = useMemo(() => mergedCoverageSeconds(segments), [segments]);
  const doorStats = useMemo(() => passageEvents.reduce((totals, event) => {
    totals.entries += event.entries;
    totals.exits += event.exits;
    totals.needsReview += event.unconfirmedPassages;
    return totals;
  }, { entries: 0, exits: 0, needsReview: 0 }), [passageEvents]);

  const loadCatalog = useCallback(async (force = false, silent = false) => {
    const today = localDayValue();
    const cached = cachedCatalog(catalogCache.current, date);
    if (!force && cached) {
      setPayload(cached);
      setCatalogError(null);
      setCatalogLoading(false);
      if (date !== today) return;
      silent = true;
    }
    const requestId = ++catalogRequest.current;
    if (!silent) setCatalogLoading(true);
    try {
      const revision = cached?.revision ? `&revision=${encodeURIComponent(cached.revision)}` : "";
      const next = await apiGet<RecordingsPayload>(`/api/v1/recordings?date=${encodeURIComponent(date)}${revision}`);
      if (catalogRequest.current !== requestId) return;
      if (next.unchanged && cached) {
        const merged: RecordingsPayload = {
          ...cached,
          revision: next.revision ?? cached.revision,
          recorder: next.recorder ?? null,
        };
        rememberCatalog(catalogCache.current, date, merged);
        setPayload(merged);
        setCatalogError(null);
        if (!silent) setCatalogLoading(false);
        return;
      }
      const nextRecordings = Array.isArray(next.recordings) ? next.recordings : [];
      if (
        !autoDaySelected.current
        && nextRecordings.length === 0
        && !(date === localDayValue() && next.recorder?.recording)
        && Array.isArray(next.days)
        && next.days.length
        && next.days[0] !== date
      ) {
        autoDaySelected.current = true;
        setDate(next.days[0]);
        return;
      }
      autoDaySelected.current = true;
      rememberCatalog(catalogCache.current, date, next);
      setPayload(next);
      setCatalogError(null);
      if (!silent) setCatalogLoading(false);
    } catch (error) {
      if (catalogRequest.current !== requestId) return;
      setCatalogError(recordingError(error));
      if (!silent) setCatalogLoading(false);
    }
  }, [date]);

  useEffect(() => {
    if (!active) return;
    void loadCatalog();
  }, [active, loadCatalog]);

  useEffect(() => {
    if (active) return;
    const today = localDayValue();
    if (catalogCache.current.has(today)) return;
    const timer = window.setTimeout(() => {
      void apiGet<RecordingsPayload>(`/api/v1/recordings?date=${encodeURIComponent(today)}`)
      .then((next) => {
        if (!next.unchanged && Array.isArray(next.recordings)) {
          rememberCatalog(catalogCache.current, today, next);
        }
      })
      .catch(() => undefined);
    }, 4500);
    return () => window.clearTimeout(timer);
  }, [active]);

  useEffect(() => {
    if (!active) return;
    if (playing || date !== localDayValue()) return;
    const stop = startSerialPoll(
      async () => { await loadCatalog(true, true); },
      5000,
    );
    return () => {
      stop();
      catalogRequest.current += 1;
    };
  }, [active, date, loadCatalog, playing]);

  useEffect(() => {
    if (!gapNotice) return;
    const timer = window.setTimeout(() => setGapNotice(null), 4500);
    return () => window.clearTimeout(timer);
  }, [gapNotice]);

  const showAt = useCallback(async (
    requestedMs: number,
    direction: "nearest" | "forward" = "nearest",
    stopPlaybackOnError = true,
  ): Promise<{ segment: TimelineSegment; timeMs: number } | null> => {
    const currentSegments = segmentsRef.current;
    const gap = timelineGapAt(currentSegments, requestedMs);
    const resolved = resolveTimelineTime(currentSegments, requestedMs, direction);
    if (!resolved) return null;
    if (gap) {
      const previous = [...currentSegments].reverse().find((segment) => segment.endMs <= gap.startMs + 1);
      setGapNotice({
        durationMs: gap.durationMs,
        availableAtMs: resolved.timeMs,
        reason: previous ? recorderPauseReason(previous.item) : null,
      });
    }
    const { segment } = resolved;
    const mediaStartSeconds = Math.max(0, Number(segment.mediaStartSeconds ?? 0));
    const mediaEndSeconds = Math.max(
      mediaStartSeconds,
      Number(segment.mediaEndSeconds ?? segment.item.duration_seconds ?? 0),
    );
    const localSeconds = Math.max(0, Math.min(
      mediaStartSeconds + (resolved.timeMs - segment.startMs) / 1000,
      mediaEndSeconds,
    ));
    const includeA = segment.item.videos?.A !== false;
    const includeB = segment.item.videos?.B !== false;
    if (!includeA && !includeB) return null;

    const requestId = ++frameRequest.current;
    const cacheKey = recordingFrameCacheKey(
      segment.item,
      localSeconds,
      includeA,
      includeB,
      showBoxes,
      showPose,
      showLabels,
    );
    try {
      let packet = cachedFrame(frameCache.current, cacheKey);
      if (!packet) {
        packet = await recordingFramePair(
          segment.item.session_id,
          localSeconds,
          includeA,
          includeB,
          { boxes: showBoxes, pose: showPose, labels: showLabels },
        );
        rememberFrame(frameCache.current, cacheKey, packet);
      }
      if (frameRequest.current !== requestId) return null;
      setFrameA(includeA ? packet.cameraA?.dataUrl ?? null : null);
      setFrameB(includeB ? packet.cameraB?.dataUrl ?? null : null);
      const actualLocal = Number.isFinite(packet.atSeconds) ? packet.atSeconds : localSeconds;
      const recordingStart = recordingStartMs(segment.item) ?? segment.startMs - mediaStartSeconds * 1000;
      const actualMs = recordingStart + Math.max(0, actualLocal) * 1000;
      positionRef.current = actualMs;
      setPositionMs(actualMs);
      setViewerError(null);
      return { segment, timeMs: actualMs };
    } catch (error) {
      if (frameRequest.current !== requestId) return null;
      if (isSupersededRecordingRequest(error)) return null;
      setViewerError(recordingError(error));
      if (stopPlaybackOnError) setPlaying(false);
      return null;
    }
  }, [showBoxes, showLabels, showPose]);

  useEffect(() => {
    if (!active || !viewerError || playing || seeking) return;
    const timer = window.setTimeout(() => {
      void showAt(positionRef.current, "nearest", false);
    }, 1200);
    return () => window.clearTimeout(timer);
  }, [active, playing, seeking, showAt, viewerError]);

  const jumpToEvent = useCallback(async (event: TimelineEvent) => {
    setSelectedEventId(event.id);
    const requestId = ++focusRequest.current;
    let targetMs = event.markerMs;
    if (event.focusEventId) {
      try {
        const focus = await apiGet<RecordingFocus>(
          `/api/v1/recordings/${encodeURIComponent(event.focusItem.session_id)}/focus?event_id=${encodeURIComponent(event.focusEventId)}`,
        );
        if (focusRequest.current !== requestId) return;
        const atSeconds = Number(focus.at_seconds);
        const itemStart = recordingStartMs(event.focusItem);
        if (itemStart !== null && Number.isFinite(atSeconds)) {
          targetMs = itemStart + atSeconds * 1000;
        }
      } catch {
        // The metadata marker remains a valid jump target on an older bridge.
      }
    }
    if (focusRequest.current !== requestId) return;
    await showAt(eventReviewStartMs(segmentsRef.current, targetMs), "nearest");
  }, [showAt]);

  const queueEventJump = useCallback((event: TimelineEvent) => {
    const seekId = ++seekRequest.current;
    seekingRef.current = true;
    setSeeking(true);
    setSelectedEventId(event.id);
    // Make the newest click win immediately. A short coalesce window avoids
    // doing saved-video work for every row a user passes through quickly.
    frameRequest.current += 1;
    focusRequest.current += 1;
    if (eventJumpTimer.current !== null) window.clearTimeout(eventJumpTimer.current);
    eventJumpTimer.current = window.setTimeout(() => {
      eventJumpTimer.current = null;
      void jumpToEvent(event).finally(() => {
        if (seekRequest.current !== seekId) return;
        seekingRef.current = false;
        setSeeking(false);
      });
    }, 90);
  }, [jumpToEvent]);

  const queuePassageMomentJump = useCallback((event: TimelineEvent, markerMs: number) => {
    const seekId = ++seekRequest.current;
    seekingRef.current = true;
    setSeeking(true);
    setSelectedEventId(event.id);
    frameRequest.current += 1;
    focusRequest.current += 1;
    if (eventJumpTimer.current !== null) window.clearTimeout(eventJumpTimer.current);
    eventJumpTimer.current = window.setTimeout(() => {
      eventJumpTimer.current = null;
      void showAt(eventReviewStartMs(segmentsRef.current, markerMs), "nearest").finally(() => {
        if (seekRequest.current !== seekId) return;
        seekingRef.current = false;
        setSeeking(false);
      });
    }, 90);
  }, [showAt]);

  useEffect(() => {
    setExpandedEventId(null);
  }, [date, mode]);

  const cyclePlaybackSpeed = useCallback(() => {
    setPlaybackSpeed((current) => {
      const index = PLAYBACK_SPEEDS.indexOf(current);
      return PLAYBACK_SPEEDS[(index + 1) % PLAYBACK_SPEEDS.length];
    });
  }, []);

  useEffect(() => {
    const next = `${showBoxes}:${showPose}:${showLabels}`;
    if (overlayState.current === next) return;
    overlayState.current = next;
    if (!active || playing || seeking || !segmentsRef.current.length || !positionRef.current) return;
    // Overlay controls are part of the current view, not playback state. When
    // paused, redraw the same frame immediately instead of making the user hit
    // Play just to see a box/pose/label toggle take effect.
    frameRequest.current += 1;
    void showAt(positionRef.current, "nearest");
  }, [active, playing, seeking, showAt, showBoxes, showLabels, showPose]);

  useEffect(() => {
    if (!active || !segments.length) return;
    if (initializedDate.current === date) return;
    initializedDate.current = date;
    const firstEvent = mode === "all" ? null : visibleEvents[0] ?? null;
    if (firstEvent) {
      void jumpToEvent(firstEvent);
      return;
    }
    const target = Math.max(segments[0].startMs, timelineEndMs - 1000);
    positionRef.current = target;
    setPositionMs(target);
    void showAt(target);
  }, [active, date, jumpToEvent, mode, segments, showAt, timelineEndMs, visibleEvents]);

  useEffect(() => {
    if (!active || !openRequest || handledOpenRequest.current === openRequest.id) return;
    const requestDate = localDayValue(new Date(openRequest.atMs));
    setMode("events");
    setPersonFilter(openRequest.person ? `label:${openRequest.person}` : "known");
    setPassageFilter("crossings");
    setCameraFilter("all");
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    initializedDate.current = requestDate;
    if (date !== requestDate) {
      autoDaySelected.current = true;
      setDate(requestDate);
      setSelectedEventId("");
      return;
    }
    if (payload?.date !== requestDate || !segments.length) return;

    handledOpenRequest.current = openRequest.id;
    const matchingPassages = openRequest.person
      ? passageEvents.filter((event) => passageIdentityLabel(focusedPassageEvent(event)) === openRequest.person)
      : passageEvents;
    const nearestPassage = matchingPassages.length
      ? [...matchingPassages].sort((a, b) => Math.abs(a.markerMs - openRequest.atMs) - Math.abs(b.markerMs - openRequest.atMs))[0]
      : null;
    const matchingKnown = openRequest.person
      ? knownMoments.filter((event) => event.knownLabels.includes(openRequest.person as string))
      : knownMoments;
    const nearestKnown = matchingKnown.length
      ? [...matchingKnown].sort((a, b) => Math.abs(a.markerMs - openRequest.atMs) - Math.abs(b.markerMs - openRequest.atMs))[0]
      : null;
    const nearest = [nearestPassage, nearestKnown]
      .filter((event): event is TimelineEvent => event !== null)
      .sort((a, b) => Math.abs(a.markerMs - openRequest.atMs) - Math.abs(b.markerMs - openRequest.atMs))[0] ?? null;
    if (nearestKnown && nearest === nearestKnown) setMode("known");
    setSelectedEventId(nearest?.id ?? "");
    const targetMs = nearest?.markerMs ?? openRequest.atMs;
    const reviewStartMs = eventReviewStartMs(segmentsRef.current, targetMs);
    positionRef.current = reviewStartMs;
    setPositionMs(reviewStartMs);
    void showAt(reviewStartMs, "nearest");
  }, [active, date, knownMoments, openRequest, passageEvents, payload?.date, segments, showAt]);

  useEffect(() => {
    if (!selectedEventId) return;
    if (visibleEvents.some((event) => event.id === selectedEventId)) return;
    if (markerEvents.some((event) => event.id === selectedEventId)) return;
    setSelectedEventId("");
  }, [markerEvents, mode, selectedEventId, visibleEvents]);

  useEffect(() => {
    if (active) return;
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    frameRequest.current += 1;
    focusRequest.current += 1;
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
  }, [active]);

  useEffect(() => {
    if (!active || !playing || seeking || !segmentsRef.current.length) return;
    let cancelled = false;
    let timer = 0;
    let consecutiveFailures = 0;
    let anchorMediaMs = positionRef.current;
    let anchorWallMs = performance.now();

    const tick = async () => {
      if (cancelled) return;
      const tickStarted = performance.now();
      const currentSegments = segmentsRef.current;
      const desiredMs = playbackTargetMs(anchorMediaMs, anchorWallMs, tickStarted, playbackSpeed);
      const resolved = resolveTimelineTime(currentSegments, desiredMs, "forward");
      if (!resolved) {
        setPlaying(false);
        return;
      }
      const skippedGap = resolved.timeMs !== desiredMs;
      const shown = await showAt(desiredMs, "forward", false);
      if (cancelled) return;
      if (!shown) {
        consecutiveFailures += 1;
        if (consecutiveFailures >= 3) {
          setPlaying(false);
          return;
        }
        timer = window.setTimeout(() => void tick(), 150 * consecutiveFailures);
        return;
      }
      consecutiveFailures = 0;

      if (skippedGap) {
        // Missing footage is not playback time. Re-anchor at the first source
        // sample after the gap so the presentation clock resumes from there.
        anchorMediaMs = resolved.timeMs;
        anchorWallMs = performance.now();
      }
      const sourceFps = Math.max(1, shown.segment.item.target_fps ?? 1);
      const reviewFps = Math.min(REVIEW_FPS_CAP, sourceFps);
      const frameIntervalMs = 1000 / reviewFps;
      // Keep at most one request in flight. If decode/network is slow, the next
      // desired media time still comes from the monotonic presentation clock,
      // so playback skips obsolete frames instead of drifting below its speed.
      const remainingMs = Math.max(0, frameIntervalMs - (performance.now() - tickStarted));
      timer = window.setTimeout(() => void tick(), remainingMs);
    };

    void tick();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      frameRequest.current += 1;
    };
  }, [active, playbackSpeed, playing, seeking, showAt, showBoxes, showLabels, showPose]);

  const changeDate = (nextDate: string) => {
    if (!nextDate || nextDate === date) return;
    autoDaySelected.current = true;
    initializedDate.current = "";
    frameRequest.current += 1;
    focusRequest.current += 1;
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    setSelectedEventId("");
    const cached = cachedCatalog(catalogCache.current, nextDate);
    if (cached) {
      setPayload(cached);
      setCatalogLoading(false);
      setCatalogError(null);
    } else {
      setPayload(null);
      setCatalogLoading(true);
    }
    setDate(nextDate);
  };

  const changeMode = (nextMode: RecordingMode) => {
    optionsRef.current?.removeAttribute("open");
    setMode(nextMode);
    if (nextMode === "known" && personFilter === "") setPersonFilter("known");
  };

  const beginSeek = () => {
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    seekRequest.current += 1;
    frameRequest.current += 1;
    focusRequest.current += 1;
    seekingRef.current = true;
    setSeeking(true);
  };

  const commitSeek = async () => {
    if (!seekingRef.current) return;
    const seekId = seekRequest.current;
    seekingRef.current = false;
    setSelectedEventId("");
    await showAt(positionRef.current, "nearest");
    if (seekRequest.current !== seekId) return;
    setSeeking(false);
  };

  const jumpBy = async (seconds: number) => {
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    const seekId = ++seekRequest.current;
    seekingRef.current = true;
    setSeeking(true);
    frameRequest.current += 1;
    focusRequest.current += 1;
    const nextMs = Math.max(timelineStartMs, Math.min(timelineEndMs, positionRef.current + seconds * 1000));
    setSelectedEventId("");
    positionRef.current = nextMs;
    setPositionMs(nextMs);
    await showAt(nextMs, "nearest");
    if (seekRequest.current !== seekId) return;
    seekingRef.current = false;
    setSeeking(false);
  };

  const jumpToCoverage = async (atMs: number) => {
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    const seekId = ++seekRequest.current;
    seekingRef.current = true;
    setSeeking(true);
    frameRequest.current += 1;
    focusRequest.current += 1;
    setSelectedEventId("");
    positionRef.current = atMs;
    setPositionMs(atMs);
    await showAt(atMs, "forward");
    if (seekRequest.current !== seekId) return;
    seekingRef.current = false;
    setSeeking(false);
  };

  const sliderValue = timelineStartMs && positionMs
    ? Math.max(0, Math.min(timelineDurationSeconds, (positionMs - timelineStartMs) / 1000))
    : 0;
  const selectedKnownLabel = personFilter.startsWith("label:") ? personFilter.slice(6) : "All known people";
  const currentRecorder = date === localDayValue() && payload?.date === date ? payload.recorder ?? null : null;
  const recorderReason = recorderHealthReason(currentRecorder?.health_reasons?.[0]);
  const recorderStatus = currentRecorder?.recording
    ? currentRecorder.mode === "event" ? "Recording event now" : "Recording now"
    : currentRecorder?.last_error
      ? "Recorder problem"
      : currentRecorder?.health_allowed === false
        ? recorderReason ? `Recording paused: ${recorderReason}` : "Recording paused"
        : null;
  const recorderTone = currentRecorder?.recording ? "live" : currentRecorder?.last_error || currentRecorder?.health_allowed === false ? "warning" : "";
  const selectedEvent = selectedEventId
    ? visibleEvents.find((event) => event.id === selectedEventId)
      ?? markerEvents.find((event) => event.id === selectedEventId)
      ?? null
    : null;
  const selectedPassage = selectedEvent ? focusedPassageEvent(selectedEvent) : undefined;
  const selectedPassageIdentity = passageIdentityLabel(selectedPassage);
  const selectedPassageManual = String(selectedPassage?.identity_source || "").toLowerCase() === "manual";
  const selectedPassageConfidence = passageConfidenceLabel(selectedPassage);
  const selectedPassageConfirmed = String(selectedPassage?.status || "").toLowerCase() === "confirmed";
  const selectedPassageReason = String(selectedPassage?.reason || "").trim();
  const reviewTitle = selectedEvent ? eventPrimaryLabel(selectedEvent) : "Saved footage";
  const reviewContext = selectedEvent
    ? `${formatClockPrecise(selectedEvent.markerMs)} · ${eventLocationLabel(selectedEvent)}`
    : `${formatDayValue(date)} · ${formatClockPrecise(positionMs || timelineStartMs)}`;
  const currentCameras = currentSegment
    ? (["A", "B"] as const).filter((camera) => currentSegment.item.videos?.[camera] !== false)
    : [];
  const overlayDescription = [showBoxes ? "boxes" : null, showPose ? "pose" : null, showLabels ? "names" : null]
    .filter(Boolean)
    .join(", ") || "off";
  const selectedSignal = selectedEvent ? eventSignalLabel(selectedEvent) : null;
  const selectedPassageIndex = selectedEvent
    ? passageEvents.findIndex((event) => event.id === selectedEvent.id)
    : -1;
  const previousCrossing = selectedPassageIndex >= 0 ? passageEvents[selectedPassageIndex + 1] ?? null : null;
  const nextCrossing = selectedPassageIndex > 0 ? passageEvents[selectedPassageIndex - 1] ?? null : null;
  const relatedPassages = selectedPassageIdentity
    ? passageEvents
        .filter((event) => event.id !== selectedEvent?.id && passageIdentityLabel(focusedPassageEvent(event)) === selectedPassageIdentity)
        .slice(0, 4)
    : [];

  useEffect(() => {
    setIdentityDraft(selectedPassageIdentity ?? "");
    setIdentityError(null);
  }, [selectedEventId, selectedPassageIdentity]);

  const saveSelectedIdentity = async (identityLabel: string | null) => {
    if (!selectedEvent || !selectedPassage) return;
    const eventId = String(selectedPassage.event_id || "").trim();
    if (!eventId) return;
    setIdentitySaving(true);
    setIdentityError(null);
    try {
      await setRecordingPassageIdentity(
        selectedEvent.focusItem.session_id,
        eventId,
        identityLabel,
      );
      await loadCatalog(true, true);
    } catch (error) {
      setIdentityError(recordingError(error));
    } finally {
      setIdentitySaving(false);
    }
  };

  const recordingRailPreview = (
    <div className="recording-rail-preview">
      {segments.length ? (
        <>
          <div className="camera-stack">
            <CameraPreview
              slot="A"
              active
              role="Inside"
              statusLabel="Inside"
              src={frameA}
              emptyLabel={currentSegment?.item.videos?.A === false ? "No footage from this camera here." : "Loading recording..."}
              className="rail-camera"
            />
            <CameraPreview
              slot="B"
              active
              role="Outside"
              statusLabel="Outside"
              src={frameB}
              emptyLabel={currentSegment?.item.videos?.B === false ? "No footage from this camera here." : "Loading recording..."}
              className="rail-camera"
            />
          </div>

          {viewerError ? <div className="recording-viewer-error" role="alert">{viewerError}</div> : null}
          {gapNotice ? <div className="recording-gap-notice" role="status"><strong>{(gapNotice.durationMs / 1000).toFixed(gapNotice.durationMs < 10_000 ? 1 : 0)}s recording gap</strong><span>{gapNotice.reason ? `${gapNotice.reason}. ` : ""}Showing the next available frame.</span></div> : null}

          <div className="recording-rail-playback">
            <div className="recording-rail-context" aria-live="polite">
              <span><strong>{reviewTitle}</strong><small>{reviewContext}</small></span>
              <button type="button" disabled={!selectedEvent} onClick={() => selectedEvent && queueEventJump(selectedEvent)}>500 ms before</button>
            </div>
            <div className="recording-playback-bar">
              <div className="recording-transport" aria-label="Playback controls">
                <button type="button" onClick={() => void jumpBy(-10)} aria-label="Back 10 seconds">-10</button>
                <button className="recording-play-button" type="button" aria-label={playing ? "Pause" : "Play"} onClick={() => { if (positionRef.current >= timelineEndMs - 1) { positionRef.current = timelineStartMs; setPositionMs(timelineStartMs); } setPlaying((value) => !value); }}>{playing ? "\u2016" : "\u25B6"}</button>
                <button type="button" onClick={() => void jumpBy(10)} aria-label="Forward 10 seconds">+10</button>
              </div>
              <span className="recording-current-time">{formatClockPrecise(positionMs || timelineStartMs)}</span>
              <button type="button" className="recording-speed-toggle" onClick={cyclePlaybackSpeed}>{playbackSpeed}x</button>
            </div>
            <div className="recording-timeline-panel">
              <div className="recording-timeline-bounds" aria-hidden="true"><span>{formatClockMinute(timelineStartMs)}</span><span>{formatClockMinute(timelineEndMs)}</span></div>
              <div className="recording-timeline-stack">
                <div className="recording-marker-rail" aria-label="Recording event markers">{markerEvents.map((event) => { const left = timelineDurationSeconds > 0 ? ((event.markerMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100 : 0; const signal = eventSignalLabel(event) ?? "Seen"; return <button key={`marker-${event.id}`} type="button" className={`recording-timeline-marker signal-${signal.toLowerCase()} ${selectedEventId === event.id ? "selected" : ""}`} style={{ left: `${Math.max(0, Math.min(100, left))}%` }} title={`${eventPrimaryLabel(event)} at ${formatClockPrecise(event.markerMs)}`} aria-label={`${eventPrimaryLabel(event)}, ${formatClockPrecise(event.markerMs)}`} onClick={() => queueEventJump(event)} />; })}</div>
                <div className="recording-day-timeline"><div className="recording-day-coverage" aria-hidden="true">{coveragePeriods.map((period) => { const left = timelineDurationSeconds > 0 ? ((period.startMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100 : 0; const width = timelineDurationSeconds > 0 ? ((period.endMs - period.startMs) / 1000 / timelineDurationSeconds) * 100 : 0; return <span key={`${period.startMs}-${period.endMs}`} style={{ left: `${left}%`, width: `${Math.max(width, 0.08)}%` }} />; })}</div><input aria-label="Recording time" type="range" min={0} max={Math.max(0.01, timelineDurationSeconds)} step={0.1} value={sliderValue} onChange={(event) => { const nextMs = timelineStartMs + Number(event.target.value) * 1000; positionRef.current = nextMs; setPositionMs(nextMs); }} onPointerDown={beginSeek} onPointerUp={() => void commitSeek()} onPointerCancel={() => void commitSeek()} onKeyDown={beginSeek} onKeyUp={() => void commitSeek()} onBlur={() => void commitSeek()} /></div>
              </div>
              <div className="recording-timeline-legend" aria-hidden="true"><span className="entry">Entry</span><span className="exit">Exit</span><span className="review">Needs review</span><span className="coverage">Saved footage</span></div>
            </div>
          </div>
        </>
      ) : (
        <div className="recording-rail-empty"><strong>{catalogLoading ? "Loading recordings" : currentRecorder?.recording ? "Recording now" : "No recorded footage"}</strong><span>{catalogLoading ? `Checking ${formatDayValue(date)}.` : currentRecorder?.recording ? "The current segment will appear after it closes." : "Choose another date to review saved footage."}</span></div>
      )}
    </div>
  );

  return (
    <>
      {active && previewHost ? createPortal(recordingRailPreview, previewHost) : null}
      <div className="page recordings-page recordings-dashboard">
      <header className="recordings-dashboard-head">
        <div className="recordings-title-block">
          <span className="workspace-kicker">Room recordings</span>
          <div className="recordings-date-row">
            <input type="date" max={localDayValue()} value={date} aria-label="Recording date" onChange={(event) => changeDate(event.target.value)} />
            {recorderStatus ? <span className={`recordings-recorder-state ${recorderTone}`} title={currentRecorder?.last_error ?? undefined}><i aria-hidden="true" />{recorderStatus}</span> : null}
          </div>
        </div>

        <div className="recordings-primary-controls">
          <Segmented<RecordingMode>
            value={mode}
            onChange={changeMode}
            options={[
              { value: "events", label: "Door events" },
              { value: "known", label: "People" },
              { value: "all", label: "All footage" },
            ]}
          />
          <div className="recordings-mode-filter">
            {mode === "events" ? (
              <select className="recordings-inline-select" value={passageFilter} onChange={(event) => setPassageFilter(event.target.value as PassageFilter)} aria-label="Door event type">
                <option value="crossings">Entries + exits</option>
                <option value="entry">Entries</option>
                <option value="exit">Exits</option>
                <option value="unconfirmed">Needs review</option>
                <option value="activity">Other activity</option>
              </select>
            ) : mode === "known" ? (
              <select className="recordings-inline-select recordings-person-filter" value={personFilter} onChange={(event) => setPersonFilter(event.target.value)} aria-label="Person">
                <option value="known">All known people</option>
                {knownPeople.map((name) => <option key={name} value={`label:${name}`}>{name}</option>)}
              </select>
            ) : (
              <span className="recordings-filter-placeholder">Entire saved day</span>
            )}
          </div>
          <details className="recordings-options" ref={optionsRef}>
            <summary>View</summary>
            <div className="recordings-options-panel">
              {mode !== "all" ? (
                <label><span>Camera</span><select value={cameraFilter} onChange={(event) => setCameraFilter(event.target.value as CameraFilter)}><option value="all">Inside + outside</option><option value="A">Inside only</option><option value="B">Outside only</option></select></label>
              ) : null}
              <div className="recordings-overlay-options">
                <strong>Saved footage overlays</strong>
                <label><input type="checkbox" checked={showBoxes} onChange={(event) => onOverlayChange?.("boxes", event.target.checked)} />Boxes</label>
                <label><input type="checkbox" checked={showPose} onChange={(event) => onOverlayChange?.("pose", event.target.checked)} />Pose</label>
                <label><input type="checkbox" checked={showLabels} onChange={(event) => onOverlayChange?.("labels", event.target.checked)} />Names</label>
              </div>
            </div>
          </details>
        </div>

        <div className="recordings-day-summary" aria-label="Recording day summary">
          <span><strong>{doorStats.entries}</strong> entries</span><span><strong>{doorStats.exits}</strong> exits</span><span className={doorStats.needsReview ? "needs-review" : ""}><strong>{doorStats.needsReview}</strong> review</span><span><strong>{formatSavedDuration(coverageSeconds)}</strong> saved</span>
        </div>
      </header>

      {catalogError && <div className="recordings-error" role="alert">{catalogError}</div>}

      <div className="recordings-workspace recordings-workspace-2col">
        <aside className="recordings-browser" aria-label={mode === "all" ? "Saved footage" : mode === "known" ? "Known person moments" : "Door events"}>
          <div className="recordings-list-head"><div><strong>{mode === "all" ? "Saved footage" : mode === "known" ? "People seen" : "Door events"}</strong><span>{formatDayValue(date)}</span></div><span>{mode === "all" ? coveragePeriods.length : visibleEvents.length}</span></div>
          <div className="recordings-list">
            {catalogLoading ? <div className="recordings-loading" role="status"><i />Loading footage…</div> : mode === "all" ? (
              coveragePeriods.length ? coveragePeriods.map((period) => (
                <button key={`${period.startMs}-${period.endMs}`} type="button" className={`recording-coverage-row ${positionMs >= period.startMs && positionMs <= period.endMs ? "selected" : ""}`} onClick={() => jumpToCoverage(period.startMs)}><span className="recording-coverage-main"><strong>{formatClockMinute(period.startMs)} – {formatClockMinute(period.endMs)}</strong><small>{formatSavedDuration(period.durationMs / 1000)} saved</small></span></button>
              )) : <div className="recordings-empty">{currentRecorder?.recording ? "The current segment is still being saved." : "No saved footage on this day."}</div>
            ) : (
              <>
                {groupedVisibleEvents.map((group) => (
                  <div className="recordings-event-group" key={group.label}>
                    <div className="recordings-event-group-label">{group.label}</div>
                    {group.events.map((event) => {
                      const primary = eventPrimaryLabel(event);
                      const signal = eventSignalLabel(event);
                      const passage = focusedPassageEvent(event);
                      const confidence = passageConfidenceLabel(passage);
                      const passageChildren = event.passageMoments.length > 1 ? event.passageMoments : [];
                      const expanded = expandedEventId === event.id;
                      return (
                        <div className={`recording-event-node ${expanded ? "expanded" : ""}`} key={event.id}>
                          <button type="button" className={`recording-row ${selectedEventId === event.id ? "selected" : ""} ${signal ? `signal-${signal.toLowerCase()}` : ""}`} onClick={() => queueEventJump(event)}>
                            <span className="recording-row-time">{formatClockPrecise(event.markerMs)}</span>
                            <span className="recording-row-main"><strong>{primary}</strong><small>{eventLocationLabel(event)}{confidence ? ` · ${confidence}` : ""}</small></span>
                            {signal ? <span className={`recording-signal signal-${signal.toLowerCase()}`}>{signal}</span> : null}
                          </button>
                          {passageChildren.length ? <button type="button" className="recording-branch-toggle" aria-expanded={expanded} onClick={() => setExpandedEventId(expanded ? null : event.id)}>+{passageChildren.length}</button> : null}
                          {expanded ? <div className="recording-event-branch">{passageChildren.map((moment) => <button type="button" className="recording-event-branch-row" key={`${event.id}:${String(moment.event.event_id || moment.markerMs)}`} onClick={() => queuePassageMomentJump(event, moment.markerMs)}><time>{formatClockPrecise(moment.markerMs)}</time><span>{passageMomentLabel(moment.event)}</span></button>)}</div> : null}
                        </div>
                      );
                    })}
                  </div>
                ))}
                {!visibleEvents.length && !catalogError ? <div className="recordings-empty">{mode === "known" ? `No saved moments for ${selectedKnownLabel.toLowerCase() === "all known people" ? "known people" : selectedKnownLabel} on this day.` : passageFilter === "crossings" ? "No confirmed entries or exits on this day." : "No activity matches this view."}</div> : null}
              </>
            )}
          </div>
        </aside>

        <aside className="recording-event-details">
          <div className="recording-event-details-head"><strong>Event details</strong>{selectedSignal ? <span className={`recording-signal signal-${selectedSignal.toLowerCase()}`}>{selectedSignal}</span> : null}</div>
          {selectedEvent ? (
            <>
              <div className="recording-event-summary"><time>{formatClockPrecise(selectedEvent.markerMs)}</time><strong>{reviewTitle}</strong><span>{formatDayValue(date)}</span></div>
              <dl className="recording-event-data">
                <div><dt>Movement</dt><dd>{eventLocationLabel(selectedEvent)}</dd></div>
                {selectedPassage ? (
                  <div>
                    <dt>Person</dt>
                    <dd className="recording-person-value">
                      <span>{selectedPassageIdentity ?? "Unknown"}</span>
                      {selectedPassageManual ? <small>Manual</small> : null}
                    </dd>
                  </div>
                ) : null}
                {selectedPassage ? <div><dt>Status</dt><dd>{selectedPassageConfirmed ? "Confirmed" : "Needs review"}</dd></div> : null}
                {selectedPassageConfidence ? <div><dt>Confidence</dt><dd>{selectedPassageConfidence}</dd></div> : null}
                {!selectedPassageConfirmed && selectedPassageReason ? <div><dt>Why</dt><dd>{selectedPassageReason}</dd></div> : null}
                <div><dt>Cameras</dt><dd>{currentCameras.length ? currentCameras.map((camera) => camera === "A" ? "Inside" : "Outside").join(" + ") : "None"}</dd></div>
                {selectedEvent.knownLabels.length ? <div><dt>People seen</dt><dd>{selectedEvent.knownLabels.join(", ")}</dd></div> : null}
                <div><dt>Overlays</dt><dd>{overlayDescription}</dd></div>
              </dl>
              {selectedPassage ? (
                <section className="recording-identity-editor">
                  <div className="recording-detail-section-head">
                    <strong>{selectedPassageIdentity ? "Correct identity" : "Identify person"}</strong>
                    <span>{selectedPassageManual ? "Manually labeled" : "Enrolled people"}</span>
                  </div>
                  <div className="recording-identity-controls">
                    <select
                      value={identityDraft}
                      onChange={(event) => setIdentityDraft(event.target.value)}
                      disabled={identitySaving || !enrolledPeople.length}
                      aria-label="Identify this passage"
                    >
                      <option value="">Choose a person</option>
                      {enrolledPeople.map((label) => <option value={label} key={label}>{label}</option>)}
                    </select>
                    <button
                      type="button"
                      disabled={identitySaving || !identityDraft || identityDraft === selectedPassageIdentity}
                      onClick={() => void saveSelectedIdentity(identityDraft)}
                    >
                      {identitySaving ? "Saving..." : "Save"}
                    </button>
                  </div>
                  {!enrolledPeople.length ? <small>No enrolled identities are available.</small> : null}
                  {identityError ? <small className="recording-identity-error">{identityError}</small> : null}
                  {selectedPassageManual ? (
                    <button
                      type="button"
                      className="recording-identity-reset"
                      disabled={identitySaving}
                      onClick={() => void saveSelectedIdentity(null)}
                    >
                      Remove manual label
                    </button>
                  ) : null}
                </section>
              ) : null}
              {relatedPassages.length ? <section className="recording-related-moments"><div className="recording-detail-section-head"><strong>Related moments</strong><span>{selectedPassageIdentity}</span></div>{relatedPassages.map((event) => <button type="button" key={event.id} onClick={() => queueEventJump(event)}><span className={`recording-related-dot signal-${(eventSignalLabel(event) ?? "seen").toLowerCase()}`} /><span><strong>{eventPrimaryLabel(event)}</strong><small>{formatClockPrecise(event.markerMs)}</small></span></button>)}</section> : null}
              <section className="recording-quick-actions"><strong>Quick actions</strong><button type="button" onClick={() => queueEventJump(selectedEvent)}>Show 500 ms before</button><div><button type="button" disabled={!previousCrossing} onClick={() => previousCrossing && queueEventJump(previousCrossing)}>Previous crossing</button><button type="button" disabled={!nextCrossing} onClick={() => nextCrossing && queueEventJump(nextCrossing)}>Next crossing</button></div></section>
            </>
          ) : <div className="recording-event-details-empty"><strong>{mode === "all" ? "Browsing saved footage" : "Select an event"}</strong><span>{mode === "all" ? `${formatSavedDuration(coverageSeconds)} of footage is available on this day.` : "Movement, identity confidence and related moments will appear here."}</span></div>}
        </aside>
      </div>
      </div>
    </>
  );
}
