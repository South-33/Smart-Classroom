import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";
import {
  apiGet,
  recordingFramePair,
  setRecordingPassageIdentity,
  type RecordingFramePairPacket,
} from "../api";
import { CameraPreview } from "../components/CameraPreview";
import { Picker, Segmented } from "../components/Controls";
import { formatDayValue } from "../components/MonthNavigator";
import { SiteCalendar } from "../components/SiteCalendar";
import { SITE_TIME_ZONE, siteDayStartMs, siteDayValue } from "../lib/siteTime";
import {
  buildCoveragePeriods,
  buildPassageTimelineEvents,
  buildTimelineSegments,
  containingTimelineSegment,
  focusedPassageEvent,
  mergedCoverageSeconds,
  playbackTargetMs,
  recordingStartMs,
  resolveTimelineTime,
  type TimelineEvent,
  type TimelineSegment,
} from "../lib/recordingTimeline";
import { duration, record, text } from "../lib/data";
import { startSerialPoll } from "../lib/serialPoll";
import { useRemoteQuery } from "../lib/useRemoteQuery";
import type {
  RecordingCalendarPayload,
  RecordingOpenRequest,
  RecordingsPayload,
  SmartCampusStatus,
} from "../types";

type PassageFilter = "crossings" | "entry" | "exit" | "unconfirmed";
type PlaybackSpeed = 1 | 2 | 4;
type RecordingMode = "all" | "events";

const REVIEW_FPS_CAP = 8;
const FRAME_CACHE_SIZE = 24;
const CATALOG_CACHE_SIZE = 4;
const PLAYBACK_SPEEDS: PlaybackSpeed[] = [1, 2, 4];
const ATTENDANCE_FOOTAGE_UNAVAILABLE = "Footage for this attendance event is no longer retained.";
const FOOTAGE_GAP = "No retained footage at this time.";
const DAY_MS = 24 * 60 * 60 * 1000;
const LIVE_EDGE_SNAP_MS = 1500;

function formatTimelineHour(value?: string | number): string {
  if (value === undefined || value === null || value === "") return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return new Intl.DateTimeFormat(undefined, { timeZone: SITE_TIME_ZONE, hour: "numeric" }).format(date);
}

function formatClockPrecise(value?: string | number): string {
  if (value === undefined || value === null || value === "") return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "--";
  return new Intl.DateTimeFormat(undefined, {
    timeZone: SITE_TIME_ZONE,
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

function formatBytes(value: unknown): string {
  const amount = typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
  if (amount == null) return "--";
  if (amount >= 1024 ** 3) return `${(amount / 1024 ** 3).toFixed(1)} GiB`;
  return `${(amount / 1024 ** 2).toFixed(0)} MiB`;
}

function formatCoverageGap(milliseconds: number): string {
  if (milliseconds <= 0) return "Recording interrupted";
  return `${milliseconds < 1000 ? `${Math.round(milliseconds)}ms` : duration(milliseconds / 1000)} gap`;
}

function recordingError(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  const lower = raw.toLowerCase();
  if (lower.includes("404") || lower.includes("route unavailable")) {
    return "The connected Jetson does not expose this recording API yet. Restart the remote service after deployment and this page will recover automatically.";
  }
  if (lower.includes("unauthorized") || lower.includes("forbidden")) {
    return "The Jetson rejected this dashboard connection. Check the remote access token.";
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
  return new Intl.DateTimeFormat(undefined, { timeZone: SITE_TIME_ZONE, hour: "numeric" }).format(new Date(valueMs));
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
  return event.entries > 0 ? "Entry" : event.exits > 0 ? "Exit" : "Crossing";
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
  return "Crossing not confirmed";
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
  sessionId: string,
  localSeconds: number,
  includeA: boolean,
  includeB: boolean,
  showBoxes: boolean,
  showPose: boolean,
  showLabels: boolean,
): string {
  // Saved samples have source timestamps; nominal writer FPS is not a seek index.
  const frameIndex = Math.max(0, Math.round(localSeconds * 1000));
  return `${sessionId}:${frameIndex}:${includeA ? 1 : 0}${includeB ? 1 : 0}:${showBoxes ? 1 : 0}${showPose ? 1 : 0}${showLabels ? 1 : 0}`;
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
  pageActive,
  status,
  showBoxes,
  showPose,
  showLabels,
  live = false,
  openRequest,
  previewHost,
  onRequestReview,
  onReviewDay,
  onReturnLive,
  canEditIdentity = true,
  showStorageDetails = true,
}: {
  active: boolean;
  pageActive?: boolean;
  status: SmartCampusStatus | null;
  showBoxes: boolean;
  showPose: boolean;
  showLabels: boolean;
  live?: boolean;
  openRequest?: RecordingOpenRequest | null;
  previewHost?: HTMLElement | null;
  onRequestReview?: (atMs: number, autoplay: boolean) => void;
  onReviewDay?: () => void;
  onReturnLive?: () => void;
  canEditIdentity?: boolean;
  showStorageDetails?: boolean;
}) {
  const catalogActive = live || (pageActive ?? active);
  const [date, setDate] = useState(siteDayValue);
  const [mode, setMode] = useState<RecordingMode>("all");
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("crossings");
  const [payload, setPayload] = useState<RecordingsPayload | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [selectedEventId, setSelectedEventId] = useState("");
  const [frameA, setFrameA] = useState<string | null>(null);
  const [frameB, setFrameB] = useState<string | null>(null);
  const [positionMs, setPositionMs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [seeking, setSeeking] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [frameLoading, setFrameLoading] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [timelineTip, setTimelineTip] = useState<{ left: number; text: string } | null>(null);
  const [identityDraft, setIdentityDraft] = useState("");
  const [identitySaving, setIdentitySaving] = useState(false);
  const [identityError, setIdentityError] = useState<string | null>(null);

  const catalogRequest = useRef(0);
  const frameRequest = useRef(0);
  const positionRef = useRef(0);
  const initializedDate = useRef("");
  const seekingRef = useRef(false);
  const seekRequest = useRef(0);
  const handledOpenRequest = useRef(0);
  const eventJumpTimer = useRef<number | null>(null);
  const dayNavigationPending = useRef(false);
  const overlayState = useRef(`${showBoxes}:${showPose}:${showLabels}`);
  const frameCache = useRef(new Map<string, RecordingFramePairPacket>());
  const catalogCache = useRef(new Map<string, RecordingsPayload>());
  const calendarCache = useRef<RecordingCalendarPayload | null>(null);
  const fetchCalendar = useCallback(async (path: string) => {
    const cached = calendarCache.current;
    const query = cached?.revision
      ? `${path}?revision=${encodeURIComponent(cached.revision)}`
      : path;
    const next = await apiGet<RecordingCalendarPayload>(query);
    if (next.error) throw new Error(next.error);
    if (next.unchanged && cached) {
      const merged = { ...cached, ...next, unchanged: false };
      calendarCache.current = merged;
      return merged;
    }
    calendarCache.current = next;
    return next;
  }, []);
  const recordingCalendar = useRemoteQuery(
    "/api/v1/recordings/calendar",
    fetchCalendar,
    { active: catalogActive, intervalMs: 30000, cacheSize: 1 },
  );

  const recordings = useMemo(
    () => (payload?.date === date && Array.isArray(payload.recordings) ? payload.recordings : []),
    [date, payload?.date, payload?.recordings],
  );
  const segments = useMemo(() => buildTimelineSegments(recordings, siteDayStartMs(date) ?? undefined), [date, recordings]);
  const segmentsRef = useRef<TimelineSegment[]>(segments);
  segmentsRef.current = segments;
  const coveragePeriods = useMemo(() => buildCoveragePeriods(segments), [segments]);
  const passageEvents = useMemo(() => buildPassageTimelineEvents(recordings, siteDayStartMs(date) ?? undefined), [date, recordings]);
  const today = siteDayValue();
  const playerDate = live ? today : date;
  const playerDayStartMs = siteDayStartMs(playerDate) ?? segments[0]?.startMs ?? Date.now();
  const timelineStartMs = playerDayStartMs;
  const timelineEndMs = playerDate === today ? Date.now() : playerDayStartMs + DAY_MS;
  const timelineDurationSeconds = Math.max(0.01, (timelineEndMs - timelineStartMs) / 1000);
  const timelineCoveragePeriods = live && date !== today ? [] : coveragePeriods;

  const enrolledPeople = useMemo(() => {
    const enrollment = record(status?.enrollment);
    const states = Array.isArray(enrollment.identity_states) ? enrollment.identity_states : [];
    const labels = states.length
      ? states.map((item) => text(record(item).label).trim())
      : (Array.isArray(enrollment.identities) ? enrollment.identities.map((item) => text(item).trim()) : []);
    return Array.from(new Set(labels.filter(Boolean))).sort((a, b) => a.localeCompare(b));
  }, [status]);

  const eventResults = useMemo(() => {
    return passageEvents.filter((event) => {
      const hasConfirmedCrossing = event.entries > 0 || event.exits > 0;
      if (passageFilter === "crossings" && !hasConfirmedCrossing) return false;
      if (passageFilter === "entry" && event.entries <= 0) return false;
      if (passageFilter === "exit" && event.exits <= 0) return false;
      if (passageFilter === "unconfirmed" && event.unconfirmedPassages <= 0) return false;
      return true;
    });
  }, [passageEvents, passageFilter]);

  const visibleEvents = mode === "events" ? eventResults : [];
  const confirmedMovementEvents = useMemo(
    () => passageEvents.filter((event) => event.entries > 0 || event.exits > 0),
    [passageEvents],
  );
  const markerEvents = mode === "all" ? confirmedMovementEvents : visibleEvents;
  const timelineMarkerEvents = live && date !== today ? [] : markerEvents;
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

  const focusedSession = openRequest?.sessionId
    && siteDayValue(new Date(openRequest.atMs)) === date
    ? openRequest.sessionId
    : "";

  const loadCatalog = useCallback(async (force = false, silent = false): Promise<boolean> => {
    const cached = cachedCatalog(catalogCache.current, date);
    if (!force && cached) {
      setPayload(cached);
      setCatalogError(null);
      setCatalogLoading(false);
      silent = true;
    }
    const requestId = ++catalogRequest.current;
    if (!silent) setCatalogLoading(true);
    try {
      const revision = cached?.revision ? `&revision=${encodeURIComponent(cached.revision)}` : "";
      const focus = focusedSession ? `&focus=${encodeURIComponent(focusedSession)}` : "";
      const next = await apiGet<RecordingsPayload>(`/api/v1/recordings?date=${encodeURIComponent(date)}&include_days=false&view=review${focus}${revision}`);
      if (catalogRequest.current !== requestId) return false;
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
        return true;
      }
      const incoming = next.recordings ?? [];
      const previous = cached?.recordings ?? [];
      // Older pages are valid only for the inventory revision that loaded them.
      // Retention can delete footage while the viewer is open; never resurrect
      // those sessions from an older cache after the server revision changes.
      const merged = cached?.revision === next.revision && previous.length > incoming.length
        ? {
            ...next,
            recordings: [
              ...incoming,
              ...previous.filter((oldItem) => !incoming.some((newItem) => newItem.session_id === oldItem.session_id)),
            ],
            next_before: cached?.next_before ?? next.next_before,
          }
        : next;
      rememberCatalog(catalogCache.current, date, merged);
      setPayload(merged);
      setCatalogError(null);
      if (!silent) setCatalogLoading(false);
      return true;
    } catch (error) {
      if (catalogRequest.current !== requestId) return false;
      setCatalogError(recordingError(error));
      if (!silent) setCatalogLoading(false);
      return false;
    }
  }, [date, focusedSession]);

  const loadOlder = useCallback(async () => {
    const before = payload?.next_before;
    if (!before) return;
    const requestId = ++catalogRequest.current;
    setCatalogLoading(true);
    try {
      const older = await apiGet<RecordingsPayload>(
        `/api/v1/recordings?date=${encodeURIComponent(date)}&include_days=false&view=review&before=${encodeURIComponent(before)}`,
      );
      if (catalogRequest.current !== requestId) return;
      if (older.date !== date) throw new Error("Recording catalog returned a different day");
      const current = cachedCatalog(catalogCache.current, date) ?? payload;
      const currentItems = current?.recordings ?? [];
      const olderItems = older.recordings ?? [];
      const merged: RecordingsPayload = {
        ...(current ?? {}),
        ...older,
        // The older-page revision includes its cursor. Keep the first-page
        // revision so regular refresh can use its unchanged response.
        revision: current?.revision,
        recordings: [
          ...currentItems,
          ...olderItems.filter((item) => !currentItems.some((existing) => existing.session_id === item.session_id)),
        ],
      };
      rememberCatalog(catalogCache.current, date, merged);
      setPayload(merged);
      setCatalogError(null);
    } catch (error) {
      if (catalogRequest.current !== requestId) return;
      setCatalogError(recordingError(error));
    } finally {
      if (catalogRequest.current === requestId) setCatalogLoading(false);
    }
  }, [date, payload]);

  useEffect(() => {
    const pendingOpenRequest = Boolean(openRequest && handledOpenRequest.current !== openRequest.id);
    const needsCurrentCatalog = payload?.date !== date;
    if (!active || (playing && !pendingOpenRequest && !needsCurrentCatalog) || (!catalogActive && !pendingOpenRequest)) return;
    let initial = true;
    let failed = false;
    const stop = startSerialPoll(async () => {
      failed = !(await loadCatalog(false, !initial));
      initial = false;
    }, () => failed ? 2000 : date === siteDayValue() ? 5000 : 30000);
    return () => {
      stop();
      catalogRequest.current += 1;
    };
  }, [active, catalogActive, date, loadCatalog, openRequest, payload?.date, playing]);

  useEffect(() => {
    // A date switch must never leave yesterday's image under today's caption.
    frameRequest.current += 1;
    setFrameA(null);
    setFrameB(null);
    setViewerError(null);
    setFrameLoading(false);
    positionRef.current = 0;
    setPositionMs(0);
  }, [date]);

  useEffect(() => {
    if (!live) return;
    const currentDay = siteDayValue();
    if (date === currentDay) return;
    initializedDate.current = "";
    frameRequest.current += 1;
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    setSelectedEventId("");
    const cached = cachedCatalog(catalogCache.current, currentDay);
    if (cached) {
      setPayload(cached);
      setCatalogLoading(false);
      setCatalogError(null);
    } else {
      setPayload(null);
      setCatalogLoading(true);
    }
    setDate(currentDay);
  }, [date, live]);

  useEffect(() => {
    if (!active || !openRequest || handledOpenRequest.current === openRequest.id) return;
    if (!openRequest.sessionId || !Number.isFinite(openRequest.atSeconds)) return;
    const requestDate = siteDayValue(new Date(openRequest.atMs));
    setMode("all");
    setPlaying(openRequest.autoplay === true);
    seekingRef.current = true;
    setSeeking(true);
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    if (date !== requestDate) {
      setSelectedEventId("");
      setDate(requestDate);
      return;
    }

    handledOpenRequest.current = openRequest.id;
    initializedDate.current = requestDate;
    setSelectedEventId("");
    const seekId = ++seekRequest.current;
    const requestId = ++frameRequest.current;
    const requestedLocal = Math.max(0, Number(openRequest.atSeconds));
    positionRef.current = openRequest.atMs;
    setPositionMs(openRequest.atMs);
    setFrameA(null);
    setFrameB(null);
    setFrameLoading(true);
    const cacheKey = recordingFrameCacheKey(
      openRequest.sessionId,
      requestedLocal,
      true,
      true,
      showBoxes,
      showPose,
      showLabels,
    );
    const cached = cachedFrame(frameCache.current, cacheKey);
    const request = cached
      ? Promise.resolve(cached)
      : recordingFramePair(
          openRequest.sessionId,
          requestedLocal,
          true,
          true,
          { boxes: showBoxes, pose: showPose, labels: showLabels },
          (slot, frame) => {
            if (frameRequest.current !== requestId || !frame) return;
            if (slot === "A") setFrameA(frame.dataUrl);
            else setFrameB(frame.dataUrl);
          },
        ).then((packet) => {
          rememberFrame(frameCache.current, cacheKey, packet);
          return packet;
        });
    void request.then((packet) => {
      if (frameRequest.current !== requestId) return;
      setFrameA(packet.cameraA?.dataUrl ?? null);
      setFrameB(packet.cameraB?.dataUrl ?? null);
      const actualLocal = Number.isFinite(packet.atSeconds) ? packet.atSeconds : requestedLocal;
      const actualMs = openRequest.atMs + (actualLocal - requestedLocal) * 1000;
      positionRef.current = actualMs;
      setPositionMs(actualMs);
      setViewerError(null);
    }).catch((error) => {
      if (frameRequest.current !== requestId || isSupersededRecordingRequest(error)) return;
      setViewerError(recordingError(error));
      setPlaying(false);
    }).finally(() => {
      if (frameRequest.current === requestId) setFrameLoading(false);
      if (seekRequest.current === seekId) {
        seekingRef.current = false;
        setSeeking(false);
      }
    });
  }, [active, date, openRequest, showBoxes, showLabels, showPose]);

  const showAt = useCallback(async (
    requestedMs: number,
    direction: "nearest" | "forward" | "exact" = "nearest",
    stopPlaybackOnError = true,
    preferredSessionId?: string,
  ): Promise<{ segment: TimelineSegment; timeMs: number } | null> => {
    const requestId = ++frameRequest.current;
    let currentSegments = segmentsRef.current;
    const containsRequestedTime = currentSegments.some((segment) => (
      requestedMs >= segment.startMs && requestedMs <= segment.endMs
      && (!preferredSessionId || segment.item.session_id === preferredSessionId)
    ));
    if (!containsRequestedTime) {
      // Catalog pages are navigation data, not the complete footage index.
      // Resolve the requested time before treating an unloaded file as a gap.
      setFrameLoading(true);
      try {
        const located = await apiGet<{ available: boolean; session_id?: string }>(
          `/api/v1/recordings/locate?at=${encodeURIComponent(String(requestedMs / 1000))}`,
        );
        if (frameRequest.current !== requestId) return null;
        if (!located.available || !located.session_id) {
          setViewerError(FOOTAGE_GAP);
          setPlaying(false);
          return null;
        }
        const requestedDay = siteDayValue(new Date(requestedMs));
        const next = await apiGet<RecordingsPayload>(
          `/api/v1/recordings?date=${encodeURIComponent(requestedDay)}&include_days=false&view=review&focus=${encodeURIComponent(located.session_id)}`,
        );
        if (frameRequest.current !== requestId) return null;
        if (next.date !== requestedDay) throw new Error("Recording catalog returned a different day");
        const previous = cachedCatalog(catalogCache.current, requestedDay);
        const incoming = next.recordings ?? [];
        const merged = {
          ...next,
          recordings: [
            ...incoming,
            ...(previous?.recordings ?? []).filter((item) => !incoming.some((value) => value.session_id === item.session_id)),
          ],
        };
        rememberCatalog(catalogCache.current, requestedDay, merged);
        currentSegments = buildTimelineSegments(merged.recordings, siteDayStartMs(requestedDay) ?? undefined);
        segmentsRef.current = currentSegments;
        setPayload(merged);
        preferredSessionId = located.session_id;
      } catch (error) {
        if (frameRequest.current !== requestId || isSupersededRecordingRequest(error)) return null;
        setViewerError(recordingError(error));
        if (stopPlaybackOnError) setPlaying(false);
        return null;
      } finally {
        if (frameRequest.current === requestId) setFrameLoading(false);
      }
    }
    const exactSegment = direction === "exact"
      ? currentSegments.find((segment) => (
        (!preferredSessionId || segment.item.session_id === preferredSessionId)
        && requestedMs >= segment.startMs
        && requestedMs <= segment.endMs
      ))
      : null;
    const resolved = direction === "exact"
      ? (exactSegment ? { segment: exactSegment, timeMs: requestedMs } : null)
      : resolveTimelineTime(currentSegments, requestedMs, direction);
    if (!resolved) {
      if (direction === "exact") {
        setViewerError(ATTENDANCE_FOOTAGE_UNAVAILABLE);
        setPlaying(false);
      }
      return null;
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

    const cacheKey = recordingFrameCacheKey(
      segment.item.session_id,
      localSeconds,
      includeA,
      includeB,
      showBoxes,
      showPose,
      showLabels,
    );
    setFrameLoading(true);
    try {
      let packet = cachedFrame(frameCache.current, cacheKey);
      if (!packet) {
        packet = await recordingFramePair(
          segment.item.session_id,
          localSeconds,
          includeA,
          includeB,
          { boxes: showBoxes, pose: showPose, labels: showLabels },
          (slot, frame) => {
            if (frameRequest.current !== requestId || !frame) return;
            if (slot === "A") setFrameA(frame.dataUrl);
            else setFrameB(frame.dataUrl);
          },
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
    } finally {
      if (frameRequest.current === requestId) setFrameLoading(false);
    }
  }, [showBoxes, showLabels, showPose]);

  useEffect(() => {
    if (!active || !viewerError || viewerError === ATTENDANCE_FOOTAGE_UNAVAILABLE || viewerError === FOOTAGE_GAP || playing || seeking) return;
    const stop = startSerialPoll(async () => {
      await showAt(positionRef.current || segmentsRef.current[0]?.startMs || 0, "nearest", false);
    }, 1500);
    return stop;
  }, [active, playing, seeking, showAt, viewerError]);

  const jumpToEvent = useCallback(async (event: TimelineEvent) => {
    setSelectedEventId(event.id);
    if (live) {
      onRequestReview?.(event.markerMs, true);
      return;
    }
    await showAt(event.markerMs, "nearest");
  }, [live, onRequestReview, showAt]);

  const queueEventJump = useCallback((event: TimelineEvent) => {
    const seekId = ++seekRequest.current;
    seekingRef.current = true;
    setSeeking(true);
    setSelectedEventId(event.id);
    // Make the newest click win immediately. A short coalesce window avoids
    // doing saved-video work for every row a user passes through quickly.
    frameRequest.current += 1;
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
    if (!active || live || playing || seeking || !segmentsRef.current.length || !positionRef.current) return;
    // Overlay controls are part of the current view, not playback state. When
    // paused, redraw the same frame immediately instead of making the user hit
    // Play just to see a box/pose/label toggle take effect.
    frameRequest.current += 1;
    void showAt(positionRef.current, "nearest");
  }, [active, live, playing, seeking, showAt, showBoxes, showLabels, showPose]);

  useEffect(() => {
    if (!active || live || !segments.length) return;
    if (!catalogActive && !(openRequest && handledOpenRequest.current !== openRequest.id)) return;
    if (initializedDate.current === date || (openRequest && handledOpenRequest.current !== openRequest.id)) return;
    initializedDate.current = date;
    const firstEvent = mode === "all" ? null : visibleEvents[0] ?? null;
    const finishDayNavigation = () => {
      if (!dayNavigationPending.current) return;
      dayNavigationPending.current = false;
      seekingRef.current = false;
      setSeeking(false);
    };
    if (firstEvent) {
      void jumpToEvent(firstEvent).finally(finishDayNavigation);
      return;
    }
    const target = Math.max(segments[0].startMs, segments[segments.length - 1].endMs - 1000);
    positionRef.current = target;
    setPositionMs(target);
    void showAt(target).finally(finishDayNavigation);
  }, [active, catalogActive, date, jumpToEvent, live, mode, openRequest, segments, showAt, timelineEndMs, visibleEvents]);

  useEffect(() => {
    if (!dayNavigationPending.current || catalogLoading) return;
    if (payload?.date !== date && !catalogError) return;
    if (segments.length) return;
    dayNavigationPending.current = false;
    seekingRef.current = false;
    setSeeking(false);
    // There is nothing to play on this day (or its catalog failed), so this is
    // a real playback stop rather than a navigation side effect.
    if (playing) setPlaying(false);
  }, [catalogError, catalogLoading, date, payload?.date, playing, segments.length]);

  useEffect(() => {
    if (!active || !openRequest || handledOpenRequest.current === openRequest.id) return;
    if (openRequest.sessionId && Number.isFinite(openRequest.atSeconds)) return;
    const exactRequest = openRequest.exact !== false;
    const requestedPlaying = openRequest.autoplay === true;
    const requestDate = siteDayValue(new Date(openRequest.atMs));
    setMode("all");
    setPlaying(requestedPlaying);
    seekingRef.current = true;
    setSeeking(true);
    seekRequest.current += 1;
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    initializedDate.current = requestDate;
    if (date !== requestDate) {
      setDate(requestDate);
      setSelectedEventId("");
      return;
    }
    if (payload?.date !== requestDate) return;

    handledOpenRequest.current = openRequest.id;
    if (!segments.length) {
      setViewerError(exactRequest ? ATTENDANCE_FOOTAGE_UNAVAILABLE : "No retained footage near this time.");
      seekingRef.current = false;
      setSeeking(false);
      if (requestedPlaying) setPlaying(false);
      return;
    }
    setSelectedEventId("");
    let targetMs = openRequest.atMs;
    let preferredSessionId: string | undefined;
    if (openRequest.sessionId && Number.isFinite(openRequest.atSeconds)) {
      const item = recordings.find((recording) => recording.session_id === openRequest.sessionId);
      if (!item) {
        setViewerError(ATTENDANCE_FOOTAGE_UNAVAILABLE);
        return;
      }
      const startMs = recordingStartMs(item);
      if (startMs === null) {
        setViewerError(ATTENDANCE_FOOTAGE_UNAVAILABLE);
        return;
      }
      targetMs = startMs + Math.max(0, Number(openRequest.atSeconds)) * 1000;
      preferredSessionId = item.session_id;
    }
    positionRef.current = targetMs;
    setPositionMs(targetMs);
    // Attendance links are proof of exact retained coverage. Timeline/DVR
    // scrubbing may resolve to the nearest retained frame instead.
    void showAt(targetMs, exactRequest ? "exact" : "nearest", true, preferredSessionId).finally(() => {
      if (handledOpenRequest.current !== openRequest.id) return;
      seekingRef.current = false;
      setSeeking(false);
    });
  }, [active, date, openRequest, payload?.date, recordings, segments, showAt]);

  useEffect(() => {
    if (!live) return;
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    frameRequest.current += 1;
    setViewerError(null);
    setTimelineTip(null);
    const now = Date.now();
    positionRef.current = now;
    setPositionMs(now);
  }, [live]);

  useEffect(() => {
    if (!selectedEventId) return;
    if (visibleEvents.some((event) => event.id === selectedEventId)) return;
    if (markerEvents.some((event) => event.id === selectedEventId)) return;
    setSelectedEventId("");
  }, [markerEvents, mode, selectedEventId, visibleEvents]);

  useEffect(() => {
    if (active) return;
    if (!frameA && !frameB) initializedDate.current = "";
    setFrameLoading(false);
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    frameRequest.current += 1;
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
    const anchorMediaMs = positionRef.current;
    const anchorWallMs = performance.now();

    const tick = async () => {
      if (cancelled) return;
      const tickStarted = performance.now();
      const desiredMs = playbackTargetMs(anchorMediaMs, anchorWallMs, tickStarted, playbackSpeed);
      const dayStart = siteDayStartMs(date);
      if (dayStart !== null && desiredMs >= dayStart + DAY_MS) {
        setPlaying(false);
        return;
      }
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
  }, [active, date, playbackSpeed, playing, seeking, showAt, showBoxes, showLabels, showPose]);

  const changeDate = (nextDate: string) => {
    if (!nextDate || nextDate === date) return;
    if (live) onReviewDay?.();
    initializedDate.current = "";
    catalogRequest.current += 1;
    frameRequest.current += 1;
    if (playing) {
      dayNavigationPending.current = true;
      seekingRef.current = true;
      setSeeking(true);
    } else {
      dayNavigationPending.current = false;
      seekingRef.current = false;
      setSeeking(false);
    }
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

  const shiftPlayerDay = (offsetDays: number) => {
    const startMs = siteDayStartMs(playerDate);
    if (startMs == null || !Number.isFinite(offsetDays) || offsetDays === 0) return;
    const nextDate = siteDayValue(new Date(startMs + offsetDays * DAY_MS));
    if (!nextDate || nextDate > today || nextDate === playerDate) return;
    changeDate(nextDate);
  };

  const changeMode = (nextMode: RecordingMode) => {
    setMode(nextMode);
  };

  const beginSeek = (event?: { currentTarget?: HTMLElement | null }) => {
    event?.currentTarget?.closest(".tl")?.classList.add("is-drag");
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    seekRequest.current += 1;
    frameRequest.current += 1;
    seekingRef.current = true;
    setSeeking(true);
  };

  const commitSeek = async (event?: { currentTarget?: HTMLElement | null }) => {
    event?.currentTarget?.closest(".tl")?.classList.remove("is-drag");
    if (!seekingRef.current) return;
    const seekId = seekRequest.current;
    seekingRef.current = false;
    setSelectedEventId("");
    const targetMs = positionRef.current;
    if (playing && playerDate === today && targetMs >= timelineEndMs - LIVE_EDGE_SNAP_MS) {
      setSeeking(false);
      setTimelineTip(null);
      onReturnLive?.();
      return;
    }
    if (live) {
      setSeeking(false);
      setTimelineTip(null);
      onRequestReview?.(targetMs, true);
      return;
    }
    await showAt(positionRef.current, "nearest");
    if (seekRequest.current !== seekId) return;
    setSeeking(false);
  };

  const cancelSeek = (event?: { currentTarget?: HTMLElement | null }) => {
    event?.currentTarget?.closest(".tl")?.classList.remove("is-drag");
    seekingRef.current = false;
    setSeeking(false);
    setTimelineTip(null);
    if (!live) return;
    const now = Date.now();
    positionRef.current = now;
    setPositionMs(now);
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
    const baseMs = live ? timelineEndMs : positionRef.current;
    const nextMs = Math.max(timelineStartMs, Math.min(timelineEndMs, baseMs + seconds * 1000));
    if (playing && playerDate === today && nextMs >= timelineEndMs - LIVE_EDGE_SNAP_MS) {
      seekingRef.current = false;
      setSeeking(false);
      onReturnLive?.();
      return;
    }
    if (live) {
      seekingRef.current = false;
      setSeeking(false);
      onRequestReview?.(nextMs, true);
      return;
    }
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
    setSelectedEventId("");
    if (live) {
      seekingRef.current = false;
      setSeeking(false);
      onRequestReview?.(atMs, true);
      return;
    }
    positionRef.current = atMs;
    setPositionMs(atMs);
    await showAt(atMs, "forward");
    if (seekRequest.current !== seekId) return;
    seekingRef.current = false;
    setSeeking(false);
  };

  const sliderValue = live
    ? timelineDurationSeconds
    : timelineStartMs && positionMs
      ? Math.max(0, Math.min(timelineDurationSeconds, (positionMs - timelineStartMs) / 1000))
      : 0;
  const railPositionMs = live ? timelineEndMs : (positionMs || timelineStartMs);
  const railPositionPct = Math.max(
    0,
    Math.min(100, ((railPositionMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100),
  );
  const timelineGuides = Array.from({ length: 7 }, (_, index) => playerDayStartMs + index * 4 * 60 * 60 * 1000)
    .filter((value) => value <= timelineEndMs);
  const currentRecorder = date === siteDayValue() && payload?.date === date ? payload.recorder ?? null : null;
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
  const currentCameras = currentSegment
    ? (["A", "B"] as const).filter((camera) => currentSegment.item.videos?.[camera] !== false)
    : [];
  const selectedMonth = date.slice(0, 7);
  const knownDays = new Set((recordingCalendar.data?.days ?? []).map((summary) => summary.date));
  const dayCoverage = new Map(
    (recordingCalendar.data?.days ?? []).map((summary) => [summary.date, summary.coverage_seconds]),
  );
  const totalCoverageSeconds = dayCoverage.get(date);
  const hasMoreSessions = Boolean(payload?.next_before);
  const shownCoverageSeconds = totalCoverageSeconds ?? coverageSeconds;
  const recorderRetention = record(record(status?.recorder).retention);
  const retentionBytes = record(recorderRetention.bytes);
  const diskFree = typeof recorderRetention.disk_free_bytes === "number" ? recorderRetention.disk_free_bytes : null;
  const diskReserve = typeof recorderRetention.reserve_bytes === "number" ? recorderRetention.reserve_bytes : null;
  const storageHeadroom = diskFree != null && diskReserve != null ? Math.max(0, diskFree - diskReserve) : null;
  const storageClasses = [
    ["Background", typeof recorderRetention.background_bytes === "number" ? recorderRetention.background_bytes : retentionBytes.background, "var(--accent)"],
    ["Events", retentionBytes.event, "var(--accent-2)"],
    ["Context", retentionBytes.context, "var(--ink)"],
  ] as const;
  const storageTotal = storageClasses.reduce((sum, [, value]) => sum + (typeof value === "number" ? value : 0), 0);
  const hourBuckets = Array.from({ length: 10 }, (_, index) => {
    const hour = 8 + index;
    const events = passageEvents.filter((event) => {
      const parts = new Intl.DateTimeFormat("en-GB", {
        timeZone: SITE_TIME_ZONE,
        hour: "2-digit",
        hourCycle: "h23",
      }).formatToParts(new Date(event.markerMs));
      return Number(parts.find((part) => part.type === "hour")?.value) === hour;
    });
    return { hour, events };
  });
  const maxHourEvents = Math.max(1, ...hourBuckets.map((bucket) => bucket.events.length));

  const changeMonth = (month: string) => {
    if (date.startsWith(month)) return;
    const available = [...knownDays].filter((day) => day.startsWith(month)).sort().reverse();
    const target = available[0] ?? `${month}-01`;
    changeDate(target > siteDayValue() ? siteDayValue() : target);
  };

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
    <div className={`recording-rail-preview ${live ? "is-live" : ""}`}>
      {!live && segments.length ? (
        <div className="cams">
          {(["A", "B"] as const).map((slot) => {
            const source = slot === "A" ? frameA : frameB;
            const missing = currentSegment?.item.videos?.[slot] === false;
            return (
              <div className="cam-wrap" data-cam={slot} key={slot}>
                <div className="cam-frame">
                  <CameraPreview
                    slot={slot}
                    active
                    role={slot === "A" ? "Inside" : "Outside"}
                    showCaption={false}
                    statusLabel={frameLoading && !playing ? "Loading selected moment…" : viewerError ? "Preview unavailable" : slot === "A" ? "Inside" : "Outside"}
                    src={source}
                    notice={viewerError ?? undefined}
                    emptyLabel={missing ? "No footage from this camera here." : viewerError ? "Preview unavailable. Retrying…" : "Loading recording..."}
                    className="design-camera"
                  />
                </div>
                <div className="cam-label"><b>Camera {slot}</b><span>{slot === "A" ? "Inside" : "Outside"}</span></div>
              </div>
            );
          })}
        </div>
      ) : null}

      {!live && !segments.length ? (
        <div className="recording-rail-empty">
          <strong>{catalogLoading ? "Loading recordings" : catalogError ? "Recordings unavailable" : currentRecorder?.recording ? "Recording now" : "No recorded footage"}</strong>
          <span>{catalogLoading ? `Checking ${formatDayValue(date)}.` : catalogError ? "The library is unavailable. Retrying automatically." : currentRecorder?.recording ? "The current segment will appear after it closes." : "Choose another date to review saved footage."}</span>
        </div>
      ) : null}

      <div className={`tl ${seeking ? "is-drag" : ""}`} aria-label="Camera timeline">
        <div className="tl-hours" aria-hidden="true">
          {timelineGuides.map((atMs, index) => {
            const left = ((atMs - timelineStartMs) / (timelineEndMs - timelineStartMs)) * 100;
            const edgeStyle = index === 0 ? "translateX(0)" : index === timelineGuides.length - 1 && left > 96 ? "translateX(-100%)" : undefined;
            return <span key={atMs} style={{ left: `${left}%`, transform: edgeStyle }}>{formatTimelineHour(atMs)}</span>;
          })}
        </div>
        <div
          className="tl-track"
          role="slider"
          tabIndex={0}
          aria-label="Timeline"
          aria-valuemin={timelineStartMs}
          aria-valuemax={timelineEndMs}
          aria-valuenow={Math.round(railPositionMs)}
          aria-valuetext={live ? "Live" : formatClockPrecise(railPositionMs)}
          onKeyDown={(event) => {
            if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
              event.preventDefault();
              const seconds = (event.shiftKey ? 300 : 30) * (event.key === "ArrowRight" ? 1 : -1);
              void jumpBy(seconds);
              return;
            }
            if (event.key === " ") {
              event.preventDefault();
              if (live) onRequestReview?.(Math.max(timelineStartMs, timelineEndMs - 1000), false);
              else setPlaying((value) => !value);
            }
          }}
          onPointerMove={(event) => {
            if (seekingRef.current) return;
            const rect = event.currentTarget.getBoundingClientRect();
            if (!rect.width) return;
            const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
            const atMs = timelineStartMs + ratio * (timelineEndMs - timelineStartMs);
            const near = timelineMarkerEvents.reduce<TimelineEvent | null>((best, item) => (
              !best || Math.abs(item.markerMs - atMs) < Math.abs(best.markerMs - atMs) ? item : best
            ), null);
            const thresholdMs = (timelineEndMs - timelineStartMs) / rect.width * 6;
            setTimelineTip({
              left: event.currentTarget.offsetLeft + ratio * rect.width,
              text: formatClockPrecise(atMs) + (near && Math.abs(near.markerMs - atMs) <= thresholdMs ? ` · ${eventPrimaryLabel(near)}` : ""),
            });
          }}
          onPointerLeave={() => { if (!seekingRef.current) setTimelineTip(null); }}
        >
          {timelineGuides.map((atMs) => {
            const left = ((atMs - timelineStartMs) / (timelineEndMs - timelineStartMs)) * 100;
            return <i className="tl-hour" key={atMs} style={{ left: `${left}%` }} />;
          })}
          {timelineCoveragePeriods.map((period) => {
            const left = ((period.startMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100;
            const width = ((period.endMs - period.startMs) / 1000 / timelineDurationSeconds) * 100;
            return <i className="tl-cov" key={`cov-${period.startMs}-${period.endMs}`} style={{ left: `${left}%`, width: `${Math.max(width, 0.08)}%` }} />;
          })}
          {timelineMarkerEvents.map((event, index) => {
            const left = ((event.markerMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100;
            return <i className={`tl-tick ${selectedEventId === event.id ? "is-hot" : ""}`} key={event.id} style={{ left: `${Math.max(0, Math.min(100, left))}%`, "--j": index } as CSSProperties} />;
          })}
          <i className={`tl-head ${live ? "is-live" : ""}`} style={{ left: `${railPositionPct}%` }}>
            {!live ? <b className="tl-flag" style={{ transform: `translateX(${railPositionPct > 88 ? -100 : railPositionPct < 12 ? 0 : -50}%)` }}>{formatClockPrecise(railPositionMs)}</b> : null}
          </i>
          <input
            className="tl-range"
            aria-label="Timeline time"
            type="range"
            tabIndex={-1}
            min={0}
            max={timelineDurationSeconds}
            step={0.1}
            value={sliderValue}
            onChange={(event) => {
              const nextMs = timelineStartMs + Number(event.target.value) * 1000;
              positionRef.current = nextMs;
              setPositionMs(nextMs);
            }}
            onPointerDown={beginSeek}
            onPointerUp={(event) => void commitSeek(event)}
            onPointerCancel={cancelSeek}
          />
        </div>
        <div className="tl-bar">
          <button className="tl-btn" type="button" onClick={() => void jumpBy(-10)} aria-label="Back 10 seconds">{"\u2212"}10</button>
          <button
            className="tl-btn tl-btn--play"
            type="button"
            aria-label={live || playing ? "Pause" : "Play"}
            onClick={() => {
              if (live) {
                onRequestReview?.(Math.max(timelineStartMs, timelineEndMs - 1000), false);
                return;
              }
              if (positionRef.current >= timelineEndMs - 1) {
                positionRef.current = timelineStartMs;
                setPositionMs(timelineStartMs);
              }
              setPlaying((value) => !value);
            }}
          >
            {live || playing ? "\u2161" : "\u25B6"}
          </button>
          <button className="tl-btn" type="button" onClick={() => void jumpBy(10)} aria-label="Forward 10 seconds">+10</button>
          <button className="tl-speed mono" type="button" onClick={cyclePlaybackSpeed}>{playbackSpeed}x</button>
          <span className="tl-day">
            <button type="button" onClick={() => shiftPlayerDay(-1)} aria-label="Previous day" title="Previous day">‹</button>
            <b>{formatDayValue(playerDate)}</b>
            <button type="button" onClick={() => shiftPlayerDay(1)} disabled={playerDate >= today} aria-label="Next day" title="Next day">›</button>
          </span>
          <button className="tl-live" type="button" aria-pressed={live} onClick={() => { setPlaying(false); onReturnLive?.(); }}><i className="dot" />Live</button>
        </div>
        {timelineTip ? <div className="tl-tip" style={{ left: timelineTip.left }}>{timelineTip.text}</div> : null}
      </div>
    </div>
  );

  return (
    <>
      {active && previewHost ? createPortal(recordingRailPreview, previewHost) : null}
      <div className="att recordings-view">
        <SiteCalendar
          month={selectedMonth}
          selectedDay={date}
          onMonthChange={changeMonth}
          onDayChange={changeDate}
          loading={recordingCalendar.loading}
          ariaLabel="Recording calendar"
          meta={<span>{formatDayValue(date)} Â· {catalogLoading ? "checkingâ€¦" : catalogError && !payload ? "unavailable" : `${formatSavedDuration(shownCoverageSeconds)} ${totalCoverageSeconds === undefined && hasMoreSessions ? "shown" : "saved"}`}</span>}
          cell={(dayValue) => {
            const known = knownDays.has(dayValue);
            const hours = (dayCoverage.get(dayValue) ?? (dayValue === date ? coverageSeconds : 0)) / 3600;
            return {
              tone: known ? (hours >= 5 ? "tone-2" : "tone-1") : "",
              aria: known ? "recordings saved" : "no saved recordings",
              content: <em className={hours ? "" : "is-zero"}>{hours ? hours.toFixed(1) : "0"}<small>h</small></em>,
            };
          }}
        />

        <div className="grid-2" style={{ marginTop: 0 }}>
          <section className="card">
            <header className="card-h">
              <b>{formatDayValue(date)}</b>
              <span className="card-m">{recorderStatus ? <span className={recorderTone === "warning" ? "is-warn" : ""}>{recorderStatus}</span> : "Saved evidence"}</span>
            </header>
            <div className="hl-body">
              <div className="stats">
                <div className="stat"><b>{catalogLoading ? "â€¦" : recordings.length}</b><span>{hasMoreSessions ? "sessions shown" : "sessions"}</span></div>
                <div className="stat"><b>{catalogLoading ? "â€¦" : (shownCoverageSeconds / 3600).toFixed(1) + " h"}</b><span>{totalCoverageSeconds === undefined && hasMoreSessions ? "shown" : "covered"}</span></div>
                <div className="stat"><b>{catalogLoading ? "â€¦" : passageEvents.length}</b><span>{hasMoreSessions ? "events shown" : "events"}</span></div>
                <div className="stat"><b>{catalogLoading ? "â€¦" : doorStats.needsReview}</b><span>{hasMoreSessions ? "review shown" : "review"}</span></div>
              </div>
              <div className="legend" style={{ marginTop: 6 }}>Passage events by hour Â· click to review</div>
              <div className="hist">
                {hourBuckets.map((bucket) => (
                  <button
                    type="button"
                    key={bucket.hour}
                    disabled={!bucket.events.length}
                    aria-label={`${bucket.hour}:00, ${bucket.events.length} events`}
                    title={`${bucket.hour}:00 Â· ${bucket.events.length} events`}
                    onClick={() => bucket.events[0] && queueEventJump(bucket.events[0])}
                  >
                    <i style={{ height: `${Math.round(bucket.events.length / maxHourEvents * 100)}%` }} />
                  </button>
                ))}
              </div>
              <div className="hist-hours" aria-hidden="true">{hourBuckets.map((bucket) => <span key={bucket.hour}>{bucket.hour > 12 ? bucket.hour - 12 : bucket.hour}</span>)}</div>
            </div>
            <footer className="card-f">
              <span className="muted" style={{ marginRight: "auto" }}>{catalogError ?? (coveragePeriods.length ? `${coveragePeriods.length} ${hasMoreSessions ? "shown " : ""}coverage period${coveragePeriods.length === 1 ? "" : "s"}` : "No saved footage")}</span>
              {coveragePeriods.length ? <button className="btn" type="button" onClick={() => { void jumpToCoverage(coveragePeriods[0].startMs); setPlaying(true); }}>{hasMoreSessions ? "Play shown footage" : "Play day"}</button> : null}
            </footer>
          </section>

          {showStorageDetails && <section className="card">
            <header className="card-h"><b>Storage</b><span className="card-m">{recorderRetention.storage_pressure === true ? "pressure" : storageHeadroom == null ? "recorder" : `${formatBytes(storageHeadroom)} headroom`}</span></header>
            <div className="hl-body">
              <div className="stack" role="img" aria-label="Footage by retention class">
                {storageClasses.map(([label, value, color]) => {
                  const amount = typeof value === "number" ? value : 0;
                  return <i key={label} style={{ width: `${storageTotal > 0 ? amount / storageTotal * 100 : 0}%`, background: color }} />;
                })}
              </div>
              {storageClasses.map(([label, value, color]) => (
                <div className="hl-line" key={label}><span><i className="swatch" style={{ background: color }} />{label}</span><b className="mono">{formatBytes(value)}</b></div>
              ))}
              <div className="hl-line"><span>Free</span><b className="mono">{formatBytes(diskFree)}</b></div>
              <div className="hl-line"><span>Protected reserve</span><b className="mono">{formatBytes(diskReserve)}</b></div>
            </div>
          </section>}
        </div>

        <section className="card recordings-review-card">
          <header className="card-h">
            <b>Review</b>
            <span className="card-m">
              <Segmented<RecordingMode>
                value={mode}
                onChange={changeMode}
                options={[{ value: "events", label: "Events" }, { value: "all", label: "Footage" }]}
              />
              {mode === "events" ? (
                <Picker<PassageFilter>
                  className="pick--field"
                  value={passageFilter}
                  ariaLabel="Event type"
                  options={[
                    { value: "crossings", label: "All events" },
                    { value: "entry", label: "Entries" },
                    { value: "exit", label: "Exits" },
                    { value: "unconfirmed", label: "Needs review" },
                  ]}
                  onChange={setPassageFilter}
                />
              ) : null}
            </span>
          </header>
          <div className="recordings-review-grid">
            <div className="list">
              {catalogLoading ? <div className="empty">Loading footageâ€¦</div> : catalogError && !payload ? <div className="empty">Recordings unavailable</div> : mode === "all" ? (
                coveragePeriods.length ? coveragePeriods.map((period, index) => (
                  <div key={period.startMs}>
                    {index > 0 ? <div className="row row--note"><span className="muted">{formatCoverageGap(period.startMs - coveragePeriods[index - 1].endMs)}</span></div> : null}
                    <button className="item" type="button" aria-pressed={positionMs >= period.startMs && positionMs < period.endMs} onClick={() => void jumpToCoverage(period.startMs)}>
                      <span className="mono">{formatClockPrecise(period.startMs)}</span>
                      <b>{formatSavedDuration(mergedCoverageSeconds(period.segments))} continuous footage</b>
                      <span className="muted">{formatClockPrecise(period.endMs)}</span>
                    </button>
                  </div>
                )) : <div className="empty">{currentRecorder?.recording ? "Current segment is still being saved." : "No saved footage on this day."}</div>
              ) : (
                <>
                  {groupedVisibleEvents.flatMap((group) => group.events.map((event) => {
                    const passage = focusedPassageEvent(event);
                    const confidence = passageConfidenceLabel(passage);
                    return (
                      <button className="item" type="button" key={event.id} aria-pressed={selectedEventId === event.id} onClick={() => queueEventJump(event)}>
                        <span className="mono">{formatClockPrecise(event.markerMs)}</span>
                        <b>{eventPrimaryLabel(event)}</b>
                        <span className="muted">{confidence ?? eventLocationLabel(event)}</span>
                      </button>
                    );
                  }))}
                  {!visibleEvents.length ? <div className="empty">{passageFilter === "unconfirmed" ? "Nothing needs review." : "No events match this view."}</div> : null}
                </>
              )}
              {payload?.next_before ? (
                <button className="item" type="button" disabled={catalogLoading} onClick={() => void loadOlder()}>
                  <span className="mono">Older</span>
                  <b>{catalogLoading ? "Loading..." : "Load older footage"}</b>
                  <span className="muted">24 at a time</span>
                </button>
              ) : null}
            </div>

            {mode === "events" && selectedEvent ? (
              <div className="recording-review-detail">
                <div className="row"><span className="label">Event</span><strong>{reviewTitle}</strong></div>
                <div className="row"><span className="label">Time</span><span className="mono">{formatClockPrecise(selectedEvent.markerMs)}</span></div>
                <div className="row"><span className="label">Movement</span><span>{eventLocationLabel(selectedEvent)}</span></div>
                {selectedPassage ? <div className="row"><span className="label">Person</span><span>{selectedPassageIdentity ?? "Unknown"}{selectedPassageManual ? " Â· manual" : ""}</span></div> : null}
                {selectedPassage ? <div className="row"><span className="label">Status</span><span className={!selectedPassageConfirmed ? "is-warn" : ""}>{selectedPassageConfirmed ? "Confirmed" : "Needs review"}</span></div> : null}
                {selectedPassageConfidence ? <div className="row"><span className="label">Confidence</span><span>{selectedPassageConfidence}</span></div> : null}
                {!selectedPassageConfirmed && selectedPassageReason ? <div className="row row--note"><span className="muted">{selectedPassageReason}</span></div> : null}
                <div className="row"><span className="label">Cameras</span><span>{currentCameras.length ? currentCameras.map((camera) => camera === "A" ? "Inside" : "Outside").join(" + ") : "None"}</span></div>
                {selectedPassage && canEditIdentity ? (
                  <div className="row">
                    <span className="label">{selectedPassageIdentity ? "Correct identity" : "Identify person"}</span>
                    <span style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      <Picker
                        className="pick--field"
                        value={identityDraft}
                        disabled={identitySaving || !enrolledPeople.length}
                        ariaLabel="Identify this passage"
                        options={[
                          { value: "", label: "Choose a person" },
                          ...enrolledPeople.map((label) => ({ value: label, label })),
                        ]}
                        onChange={setIdentityDraft}
                      />
                      <button className="btn" type="button" disabled={identitySaving || !identityDraft || identityDraft === selectedPassageIdentity} onClick={() => void saveSelectedIdentity(identityDraft)}>{identitySaving ? "Savingâ€¦" : "Save"}</button>
                      {selectedPassageManual ? <button className="btn btn--ghost" type="button" disabled={identitySaving} onClick={() => void saveSelectedIdentity(null)}>Remove label</button> : null}
                    </span>
                  </div>
                ) : null}
                {identityError ? <div className="row row--note is-warn"><span>{identityError}</span></div> : null}
              </div>
            ) : <div className="empty">Select an event to inspect or correct it.</div>}
          </div>
        </section>
      </div>
    </>
  );
}
