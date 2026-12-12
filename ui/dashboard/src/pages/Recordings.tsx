import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  apiGet,
  recordingFramePair,
  setRecordingPassageIdentity,
  type RecordingFramePairPacket,
} from "../api";
import { Timeline, type TimelineActions } from "../components/Timeline";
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
import { useSnapshot } from "../common";
import type {
  RecordingCalendarPayload,
  RecordingOpenRequest,
  RecordingsPayload,
  SmartCampusStatus,
} from "../types";

type PassageFilter = "crossings" | "entry" | "exit" | "unconfirmed";
type PlaybackSpeed = 0.5 | 1 | 2 | 4;
type RecordingLocation = {
  available: boolean;
  session_id?: string;
  at_seconds?: number;
  next_at?: number;
  previous_end?: number;
};
type RecordingMode = "all" | "events";

const REVIEW_FPS_CAP = 8;
const FRAME_CACHE_SIZE = 24;
const CATALOG_CACHE_SIZE = 4;
const PLAYBACK_SPEEDS: PlaybackSpeed[] = [1, 2, 4, 0.5];
const ATTENDANCE_FOOTAGE_UNAVAILABLE = "No exact recording for this attendance event.";
const FOOTAGE_GAP = "Recording gap at this time.";
const DAY_MS = 24 * 60 * 60 * 1000;
const LIVE_EDGE_SNAP_MS = 1500;

const recordingClock = new Intl.DateTimeFormat(undefined, {
  timeZone: SITE_TIME_ZONE, hour: "numeric", minute: "2-digit", second: "2-digit",
});

function formatClockPrecise(value?: string | number): string {
  if (value === undefined || value === null || value === "") return "--";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "--" : recordingClock.format(date);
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

function formatCoverageGap(milliseconds: number): string {
  if (milliseconds <= 0) return "Recording interrupted";
  return `${milliseconds < 1000 ? `${Math.round(milliseconds)}ms` : duration(milliseconds / 1000)} gap`;
}

function recordingError(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  const lower = raw.toLowerCase();
  if (lower.includes("no recording frame")) return FOOTAGE_GAP;
  if (lower.includes("404") || lower.includes("route unavailable")) {
    return "Recording service unavailable. Retrying.";
  }
  if (lower.includes("unauthorized") || lower.includes("forbidden")) {
    return "Recording access unavailable.";
  }
  if (
    lower.includes("timed out")
    || lower.includes("connection")
    || lower.includes("error sending request")
    || lower.includes("request failed")
  ) {
    return "Connection interrupted. Retrying.";
  }
  return raw;
}

function isSupersededRecordingRequest(error: unknown): boolean {
  const raw = error instanceof Error ? error.message : String(error);
  return raw.toLowerCase().includes("recording request superseded");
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

function cached<T>(cache: Map<string, T>, key: string) {
  const value = cache.get(key);
  if (value !== undefined) {
    cache.delete(key);
    cache.set(key, value);
  }
  return value;
}

function remember<T>(cache: Map<string, T>, key: string, value: T, limit: number) {
  cache.delete(key);
  cache.set(key, value);
  if (cache.size > limit) cache.delete(cache.keys().next().value!);
}

// Decode in parallel; publish one moment, never two different camera times.
async function decodeFrame(_: string, frame: RecordingFramePairPacket["cameraA"]) {
  if (!frame) return;
  const image = new Image();
  image.src = frame.dataUrl;
  await image.decode();
}

export function RecordingsPage({
  active,
  shared = false,
  pageActive,
  showArchive = true,
  status,
  showBoxes,
  showPose,
  showLabels,
  live = false,
  openRequest,
  previewHost,
  timeline,
  onRequestReview,
  onReviewDay,
  onReturnLive,
  canEditIdentity = !shared,
}: {
  active: boolean;
  shared?: boolean;
  pageActive?: boolean;
  showArchive?: boolean;
  status: SmartCampusStatus | null;
  showBoxes: boolean;
  showPose: boolean;
  showLabels: boolean;
  live?: boolean;
  openRequest?: RecordingOpenRequest | null;
  previewHost?: HTMLElement | null;
  timeline?: TimelineActions;
  onRequestReview?: (atMs: number, autoplay: boolean) => void;
  onReviewDay?: () => void;
  onReturnLive?: () => void;
  canEditIdentity?: boolean;
}) {
  const catalogActive = active && (live || (pageActive ?? true));
  const phone = !!timeline?.phoneTools;
  const browsing = phone && live && showArchive;
  const [date, setDate] = useState(() => phone && openRequest ? siteDayValue(new Date(openRequest.atMs)) : siteDayValue());
  const [mode, setMode] = useState<RecordingMode>("all");
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("crossings");
  const [payload, setPayload] = useState<RecordingsPayload | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [selectedEventId, setSelectedEventId] = useState("");
  const [frames, setFrames] = useState<RecordingFramePairPacket>();
  const [positionMs, setPositionMs] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [seeking, setSeeking] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [frameLoading, setFrameLoading] = useState(false);
  const [resume, setResume] = useState<{ atMs: number; gapMs?: number; paused: boolean } | null>(null);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [track, setTrack] = useState<HTMLDivElement | null>(null);
  const [identityDraft, setIdentityDraft] = useState("");
  const [identitySaving, setIdentitySaving] = useState(false);
  const [identityError, setIdentityError] = useState<string | null>(null);

  const catalogRequest = useRef(0);
  const frameRequest = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const cancelFrame = useCallback(() => {
    controller.current?.abort();
    controller.current = null;
    return ++frameRequest.current;
  }, []);
  useEffect(() => () => { cancelFrame(); }, [cancelFrame]);
  const positionRef = useRef(0);
  const initializedDate = useRef("");
  const seekingRef = useRef(false);
  const seekRequest = useRef(0);
  const handledOpenRequest = useRef(0);
  const eventJumpTimer = useRef<number | null>(null);
  const dayNavigationPending = useRef(false);
  const overlayState = useRef(`${showBoxes}:${showPose}:${showLabels}`);
  const frameCache = useRef(new Map<string, RecordingFramePairPacket>());
  const readPair = useCallback(async (session: string, seconds: number, a = true, b = true) => {
    const key = [session, Math.round(seconds * 1000), a, b, showBoxes, showPose, showLabels].join(":");
    const found = cached(frameCache.current, key);
    if (found) return found;
    if (!a && !b) throw new Error(FOOTAGE_GAP);
    const owner = new AbortController();
    controller.current = owner;
    const packet = await recordingFramePair(session, seconds, a, b,
      { boxes: showBoxes, pose: showPose, labels: showLabels }, decodeFrame, owner.signal);
    if (!owner.signal.aborted) {
      controller.current = null;
      remember(frameCache.current, key, packet, FRAME_CACHE_SIZE);
    }
    return packet;
  }, [showBoxes, showPose, showLabels]);
  const catalogCache = useRef(new Map<string, RecordingsPayload>());
  const recordingCalendar = useSnapshot<RecordingCalendarPayload>(
    "/api/v1/recordings/calendar", active && showArchive, 30000, shared,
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
    if (!canEditIdentity || !showArchive || mode !== "events") return [];
    const enrollment = record(status?.enrollment);
    const states = Array.isArray(enrollment.identity_states) ? enrollment.identity_states : [];
    const labels = states.length
      ? states.map((item) => text(record(item).label).trim())
      : (Array.isArray(enrollment.identities) ? enrollment.identities.map((item) => text(item).trim()) : []);
    return Array.from(new Set(labels.filter(Boolean))).sort((a, b) => a.localeCompare(b));
  }, [canEditIdentity, showArchive, mode, status]);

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
  const currentSegment = useMemo(
    () => containingTimelineSegment(segments, positionMs),
    [positionMs, segments],
  );
  const coverageSeconds = useMemo(() => mergedCoverageSeconds(segments), [segments]);
  const focusedSession = openRequest?.sessionId
    && siteDayValue(new Date(openRequest.atMs)) === date
    ? openRequest.sessionId
    : "";

  const loadCatalog = useCallback(async (force = false, silent = false): Promise<boolean> => {
    const saved = cached(catalogCache.current, date);
    if (!force && saved) {
      setPayload(saved);
      if (!shared) setCatalogError(null);
      setCatalogLoading(false);
      silent = true;
    }
    const requestId = ++catalogRequest.current;
    if (!silent) setCatalogLoading(true);
    try {
      const revision = saved?.revision ? `&revision=${encodeURIComponent(saved.revision)}` : "";
      const focus = focusedSession ? `&focus=${encodeURIComponent(focusedSession)}` : "";
      const next = await apiGet<RecordingsPayload>(`/api/v1/recordings?date=${encodeURIComponent(date)}&include_days=false&view=review${focus}${revision}`);
      if (catalogRequest.current !== requestId) return false;
      if (shared && (next.error || next.available === false)) throw new Error("Recordings unavailable");
      if (next.unchanged && saved) {
        const merged: RecordingsPayload = {
          ...saved,
          revision: next.revision ?? saved.revision,
          recorder: next.recorder ?? null,
        };
        remember(catalogCache.current, date, merged, CATALOG_CACHE_SIZE);
        setPayload(merged);
        setCatalogError(null);
        if (!silent) setCatalogLoading(false);
        return true;
      }
      const incoming = next.recordings ?? [];
      const previous = saved?.recordings ?? [];
      // Drop older cached pages when the server inventory revision changes.
      const merged = saved?.revision === next.revision && previous.length > incoming.length
        ? {
            ...next,
            recordings: [
              ...incoming,
              ...previous.filter((oldItem) => !incoming.some((newItem) => newItem.session_id === oldItem.session_id)),
            ],
            next_before: saved?.next_before ?? next.next_before,
          }
        : next;
      remember(catalogCache.current, date, merged, CATALOG_CACHE_SIZE);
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
  }, [date, focusedSession, shared]);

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
      const current = cached(catalogCache.current, date) ?? payload;
      const currentItems = current?.recordings ?? [];
      const olderItems = older.recordings ?? [];
      const merged: RecordingsPayload = {
        ...(current ?? {}),
        ...older,
        revision: current?.revision,
        recordings: [
          ...currentItems,
          ...olderItems.filter((item) => !currentItems.some((existing) => existing.session_id === item.session_id)),
        ],
      };
      remember(catalogCache.current, date, merged, CATALOG_CACHE_SIZE);
      setPayload(merged);
      setCatalogError(null);
    } catch (error) {
      if (catalogRequest.current !== requestId) return;
      setCatalogError(recordingError(error));
    } finally {
      if (catalogRequest.current === requestId) setCatalogLoading(false);
    }
  }, [date, payload]);

  const needsCatalogWhilePlaying = playing && payload?.date !== date;

  useEffect(() => {
    const pendingOpenRequest = openRequest && handledOpenRequest.current !== openRequest.id;
    if (pendingOpenRequest && siteDayValue(new Date(openRequest.atMs)) !== date) return;
    if (!active || (playing && !pendingOpenRequest && !needsCatalogWhilePlaying) || (!catalogActive && !pendingOpenRequest)) return;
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
  }, [active, catalogActive, date, loadCatalog, needsCatalogWhilePlaying, playing]);

  useEffect(() => {
    cancelFrame();
    setResume(null);
    setViewerError(null);
    setFrameLoading(false);
    positionRef.current = 0;
    setPositionMs(0);
  }, [date]);

  // The phone archive is a date picker, not the live timeline. Choosing a date
  // must leave the time finder visible; only a particular moment opens playback.
  const onDay = timeline?.onDay;
  useEffect(() => {
    if (browsing) onDay?.(date);
  }, [browsing, date, onDay]);
  useEffect(() => {
    if (!live || browsing) return;
    const currentDay = siteDayValue();
    if (date === currentDay) return;
    initializedDate.current = "";
    cancelFrame();
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    setSelectedEventId("");
    const saved = cached(catalogCache.current, currentDay);
    if (saved) {
      setPayload(saved);
      setCatalogLoading(false);
      setCatalogError(null);
    } else {
      setPayload(null);
      setCatalogLoading(true);
    }
    setDate(currentDay);
  }, [date, live, browsing]);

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
    const requestId = cancelFrame();
    const requestedLocal = Math.max(0, Number(openRequest.atSeconds));
    positionRef.current = openRequest.atMs;
    setResume(null);
    setPositionMs(openRequest.atMs);
    setViewerError(null);
    setFrameLoading(true);
    const cameras = segmentsRef.current.find((s) => s.item.session_id === openRequest.sessionId)?.item.videos;
    void readPair(openRequest.sessionId, requestedLocal, cameras?.A !== false, cameras?.B !== false).then((packet) => {
      if (frameRequest.current !== requestId) return;
      setFrames(packet);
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
  }, [active, date, openRequest, readPair, cancelFrame]);

  const showAt = useCallback(async (
    requestedMs: number,
    direction: "nearest" | "forward" | "exact" = "nearest",
    stopPlaybackOnError = true,
  ): Promise<{ segment: TimelineSegment; timeMs: number } | null> => {
    const requestId = cancelFrame();
    let currentSegments = segmentsRef.current;
    let preferredSessionId: string | undefined;
    let sourceOffset: number | undefined;
    // Unlinked attendance moments require source-indexed coverage even
    // when a legacy camera-clock range appears to contain the timestamp.
    if (direction === "exact" || !containingTimelineSegment(currentSegments, requestedMs)) {
      setFrameLoading(true);
      try {
        const located = await apiGet<RecordingLocation>(
          `/api/v1/recordings/locate?at=${encodeURIComponent(String(requestedMs / 1000))}&gap=1`,
        );
        if (frameRequest.current !== requestId) return null;
        if (!located.available || !located.session_id) {
          const next = Math.ceil((located.next_at ?? 0) * 1000);
          const previous = (located.previous_end ?? 0) * 1000;
          const sameDay = next > requestedMs && siteDayValue(new Date(next)) === siteDayValue(new Date(requestedMs));
          setResume(sameDay ? {
            atMs: next,
            gapMs: previous > 0 && previous <= requestedMs ? next - previous : undefined,
            paused: currentSegments.some((s) =>
              Math.abs(s.endMs - previous) < 2 && s.item.ended_reason === "health_suspension"),
          } : null);
          positionRef.current = requestedMs;
          setPositionMs(requestedMs);
          setViewerError(FOOTAGE_GAP);
          setPlaying(false);
          return null;
        }
        preferredSessionId = located.session_id;
        if (located.at_seconds != null && Number.isFinite(located.at_seconds) && located.at_seconds >= 0)
          sourceOffset = located.at_seconds;
        if (!currentSegments.some((s) => s.item.session_id === preferredSessionId)) {
          const requestedDay = siteDayValue(new Date(requestedMs));
          const next = await apiGet<RecordingsPayload>(
            `/api/v1/recordings?date=${encodeURIComponent(requestedDay)}&include_days=false&view=review&focus=${encodeURIComponent(located.session_id)}`,
          );
          if (frameRequest.current !== requestId) return null;
          if (next.date !== requestedDay) throw new Error("Recording catalog returned a different day");
          const previous = cached(catalogCache.current, requestedDay);
          const incoming = next.recordings ?? [];
          const merged = {
            ...next,
            recordings: [
              ...incoming,
              ...(previous?.recordings ?? []).filter((item) => !incoming.some((value) => value.session_id === item.session_id)),
            ],
          };
          remember(catalogCache.current, requestedDay, merged, CATALOG_CACHE_SIZE);
          currentSegments = buildTimelineSegments(merged.recordings, siteDayStartMs(requestedDay) ?? undefined);
          segmentsRef.current = currentSegments;
          setPayload(merged);
        }
      } catch (error) {
        if (frameRequest.current !== requestId || isSupersededRecordingRequest(error)) return null;
        setViewerError(recordingError(error));
        if (stopPlaybackOnError) setPlaying(false);
        return null;
      } finally {
        if (frameRequest.current === requestId) setFrameLoading(false);
      }
    }
    setResume(null);
    const exactSegment = preferredSessionId && currentSegments.find((segment) =>
      segment.item.session_id === preferredSessionId && requestedMs >= segment.startMs && requestedMs <= segment.endMs);
    const resolved = preferredSessionId
      ? (exactSegment ? { segment: exactSegment, timeMs: requestedMs } : null)
      : resolveTimelineTime(currentSegments, requestedMs, direction === "forward" ? "forward" : "nearest");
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
      sourceOffset ?? mediaStartSeconds + (resolved.timeMs - segment.startMs) / 1000,
      mediaEndSeconds,
    ));
    const includeA = segment.item.videos?.A !== false;
    const includeB = segment.item.videos?.B !== false;
    setFrameLoading(true);
    try {
      const packet = await readPair(segment.item.session_id, localSeconds, includeA, includeB);
      if (frameRequest.current !== requestId) return null;
      setFrames(packet);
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
  }, [readPair, cancelFrame]);

  useEffect(() => {
    if (!active || live || !viewerError || viewerError === ATTENDANCE_FOOTAGE_UNAVAILABLE || viewerError === FOOTAGE_GAP || playing || seeking) return;
    const stop = startSerialPoll(async () => {
      const target = positionRef.current || segmentsRef.current[0]?.startMs;
      if (target) await showAt(target, "exact", false);
    }, 1500);
    return stop;
  }, [active, live, playing, seeking, showAt, viewerError]);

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
    cancelFrame();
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
    cancelFrame();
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
    if (!segments.length && !exactRequest) {
      setViewerError("No recording near this time.");
      seekingRef.current = false;
      setSeeking(false);
      if (requestedPlaying) setPlaying(false);
      return;
    }
    setSelectedEventId("");
    const targetMs = openRequest.atMs;
    positionRef.current = targetMs;
    setPositionMs(targetMs);
    void showAt(targetMs, exactRequest ? "exact" : "nearest").finally(() => {
      if (handledOpenRequest.current !== openRequest.id) return;
      seekingRef.current = false;
      setSeeking(false);
    });
  }, [active, date, openRequest, payload?.date, segments, showAt]);

  useEffect(() => {
    if (!live) return;
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    cancelFrame();
    setViewerError(null);
    setFrames(undefined);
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
    if (frameLoading && openRequest?.sessionId && openRequest.atMs === positionRef.current)
      handledOpenRequest.current = 0;
    if (!frames) initializedDate.current = "";
    setFrameLoading(false);
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    cancelFrame();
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
      const reviewFps = Math.min(REVIEW_FPS_CAP, sourceFps * Math.min(1, playbackSpeed));
      const frameIntervalMs = 1000 / reviewFps;
      // Keep at most one decode request in flight; skip obsolete frames against the monotonic clock.
      const remainingMs = Math.max(0, frameIntervalMs - (performance.now() - tickStarted));
      timer = window.setTimeout(() => void tick(), remainingMs);
    };

    void tick();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      cancelFrame();
    };
  }, [active, date, playbackSpeed, playing, seeking, showAt, showBoxes, showLabels, showPose]);

  const changeDate = (nextDate: string) => {
    if (!nextDate || nextDate === date) return;
    if (live && !browsing) onReviewDay?.();
    initializedDate.current = "";
    catalogRequest.current += 1;
    cancelFrame();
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
    const saved = cached(catalogCache.current, nextDate);
    if (saved) {
      setPayload(saved);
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
    cancelFrame();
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
      onReturnLive?.();
      return;
    }
    if (live) {
      setSeeking(false);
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
    cancelFrame();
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

  const jumpToCoverage = async (atMs: number, autoplay = false) => {
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    const seekId = ++seekRequest.current;
    seekingRef.current = true;
    setSeeking(true);
    cancelFrame();
    setSelectedEventId("");
    if (live) {
      seekingRef.current = false;
      setSeeking(false);
      onRequestReview?.(atMs, true);
      return;
    }
    positionRef.current = atMs;
    setPositionMs(atMs);
    const shown = await showAt(atMs, "forward");
    if (seekRequest.current !== seekId) return;
    if (autoplay && shown) setPlaying(true);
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
  const currentRecorder = date === siteDayValue() && payload?.date === date ? payload.recorder ?? null : null;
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
  const dayCoverage = useMemo(() => new Map(
    (recordingCalendar.data?.days ?? []).map((summary) => [summary.date, summary.coverage_seconds]),
  ), [recordingCalendar.data]);
  const changeMonth = (month: string) => {
    if (date.startsWith(month)) return;
    const available = [...dayCoverage.keys()].filter((day) => day.startsWith(month)).sort().reverse();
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

  const exact = !!focusedSession;
  const switching = !!(openRequest && handledOpenRequest.current !== openRequest.id)
    || (frameLoading && (!playing || seeking)) || (seeking && !live)
    || (!segments.length && catalogLoading && !exact)
    || (!!segments.length && initializedDate.current !== date && !live);
  const showFrames = !live && !viewerError && (segments.length > 0 || (frames && switching) || (exact && (frameLoading || frames)));
  const gap = viewerError === FOOTAGE_GAP || viewerError === ATTENDANCE_FOOTAGE_UNAVAILABLE;
  const sourceItem = currentSegment?.item;
  const sourceKind = sourceItem?.retention_class === "event" ? "Event"
    : sourceItem?.retention_class === "background" ? "Background" : "Recording";
  const speed = <button className="tl-speed mono" title="Change playback speed: 1×, 2×, 4× or 0.5× for closer review" type="button" onClick={cyclePlaybackSpeed}>{playbackSpeed}x</button>;
  const dayControls = (
    <span className="tl-day">
      <button type="button" onClick={() => shiftPlayerDay(-1)} aria-label="Previous day" title="Previous day">‹</button>
      <b>{formatDayValue(playerDate)}</b>
      <button type="button" onClick={() => shiftPlayerDay(1)} disabled={playerDate >= today} aria-label="Next day" title="Next day">›</button>
    </span>
  );
  const recordingRailPreview = (
    <div className={`recording-rail-preview ${live ? "is-live" : ""}`}>
      {showFrames ? (
        <div className="cams">
          {(["A", "B"] as const).map((slot) => {
            const source = (slot === "A" ? frames?.cameraA : frames?.cameraB)?.dataUrl;
            const missing = currentSegment?.item.videos?.[slot] === false;
            return (
              <div className="cam-wrap" data-cam={slot} key={slot}>
                <div className="cam-frame">
                  <CameraPreview
                    slot={slot}
                    active
                    role={slot === "A" ? "Inside" : "Outside"}
                    showCaption={false}
                    src={source ?? null}
                    notice={source && switching ? "Previous moment · loading selection" : undefined}
                    emptyLabel={missing || (frames && !switching)
                      ? "No footage from this camera here." : "Loading recording…"}
                    className={switching ? "is-switching" : ""}
                  />
                  {!phone && slot === currentCameras[0] && !switching && sourceItem?.target_fps != null && sourceItem.target_fps > 0 && (
                    <span className="feed-notice">
                      {sourceKind} · {sourceItem.target_fps} FPS target
                      {sourceItem.target_fps > REVIEW_FPS_CAP && " · Preview up to " + REVIEW_FPS_CAP + " FPS"}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      ) : null}

      {!live && viewerError ? (
        <div className="recording-rail-empty" role="status">
          <strong>{gap ? viewerError : "Footage unavailable"}</strong>
          {gap && resume ? (
            <>
              {resume.gapMs != null && <span>
                {resume.paused && "Recorder paused · "}
                {resume.gapMs < 60000 ? (resume.gapMs / 1000).toFixed(2) + " seconds" : formatSavedDuration(resume.gapMs / 1000)}
                {" without indexed footage"}
              </span>}
              <button type="button" className="resume-recording" disabled={seeking}
                onClick={() => void jumpToCoverage(resume.atMs, true)}>
                Resume at {formatClockPrecise(resume.atMs)}
              </button>
            </>
          ) : <span>{gap ? "Choose another moment or return to Live." : viewerError}</span>}
        </div>
      ) : !live && !showFrames ? (
        <div className="recording-rail-empty" role="status">
          <strong>{catalogLoading ? "Loading recordings" : catalogError ? "Recordings unavailable" : currentRecorder?.recording ? "Recording now" : "No recorded footage"}</strong>
          <span>{catalogLoading ? `Checking ${formatDayValue(date)}.` : catalogError ? "The library is unavailable. Retrying automatically." : currentRecorder?.recording ? "The current segment will appear after it closes." : "Choose another date to review saved footage."}</span>
        </div>
      ) : null}

      <div className={`tl ${seeking ? "is-drag" : ""}`} aria-label="Camera timeline">
        <div
          ref={setTrack}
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
        >
          {timelineCoveragePeriods.map((period) => {
            const left = ((period.startMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100;
            const width = ((period.endMs - period.startMs) / 1000 / timelineDurationSeconds) * 100;
            return <i className="tl-cov" key={`cov-${period.startMs}-${period.endMs}`} style={{ left: `${left}%`, width: `${Math.max(width, 0.08)}%` }} />;
          })}
          {timelineMarkerEvents.map((event) => {
            const left = ((event.markerMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100;
            return <i className={`tl-tick ${selectedEventId === event.id ? "is-hot" : ""}`} key={event.id} style={{ left: `${Math.max(0, Math.min(100, left))}%` }} />;
          })}
          <i className={`tl-head ${live ? "is-live" : ""}`} style={{ left: `${railPositionPct}%` }} />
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
          <button className="tl-btn" type="button" onClick={() => void jumpBy(-10)} aria-label="Back 10 seconds" title="Back 10 seconds">{"\u2212"}10</button>
          <button
            className="tl-btn tl-btn--play"
            type="button"
            aria-label={live || playing ? "Pause" : "Play"}
            title={live || playing ? "Pause" : "Play"}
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
          <button className="tl-btn" type="button" onClick={() => void jumpBy(10)} disabled={live} aria-label="Forward 10 seconds" title="Forward 10 seconds">+10</button>
          {!timeline?.phoneTools && <>{speed}{dayControls}</>}
          <button className="tl-live" type="button" aria-pressed={live} onClick={() => { setPlaying(false); onReturnLive?.(); }}><i className="dot" />Live</button>
        </div>
        {timeline && track?.parentElement && (
          <Timeline {...timeline} slider={track} live={live} speed={speed} dayControls={dayControls}
            bounds={{ start: timelineStartMs, end: timelineEndMs, position: Math.round(railPositionMs) }} />
        )}
      </div>
    </div>
  );

  const player = previewHost && !browsing ? createPortal(recordingRailPreview, previewHost) : null;
  if (!showArchive) return player;

  return (
    <>
      {player}
      <div className="att recordings-view">
        <SiteCalendar
          month={selectedMonth}
          selectedDay={date}
          onMonthChange={changeMonth}
          onDayChange={changeDate}
          loading={recordingCalendar.loading}
          ariaLabel="Recording calendar"
          meta={shared && recordingCalendar.error ? <span role="status">Calendar unavailable</span> : null}
          cell={(dayValue) => {
            if (shared && (recordingCalendar.loading || recordingCalendar.error))
              return { aria: "Coverage unknown", content: null };
            const total = dayCoverage.get(dayValue);
            const seconds = total ?? (dayValue === date ? coverageSeconds : 0);
            const hours = seconds / 3600;
            const partial = dayValue === date && total == null && payload?.next_before;
            const known = dayCoverage.has(dayValue) || seconds > 0;
            return {
              tone: known ? (hours >= 5 ? "tone-2" : "tone-1") : "",
              aria: seconds > 0 ? formatSavedDuration(seconds) + (partial ? " shown" : " saved")
                : known ? "recordings saved" : "no saved recordings",
              content: <em className={hours ? "" : "is-zero"}>{hours ? hours.toFixed(1) : "0"}<small>h</small></em>,
            };
          }}
        />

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
              {shared && catalogError && !!recordings.length && <p role="status">Showing saved results. Retrying…</p>}
              {catalogLoading ? <div className="empty">Loading footage…</div> : catalogError && (!payload || (shared && !recordings.length)) ? <div className="empty">Recordings unavailable</div> : mode === "all" ? (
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
                  {visibleEvents.map((event) => {
                    const passage = focusedPassageEvent(event);
                    const confidence = passageConfidenceLabel(passage);
                    return (
                      <button className="item" type="button" key={event.id} aria-pressed={selectedEventId === event.id} onClick={() => queueEventJump(event)}>
                        <span className="mono">{formatClockPrecise(event.markerMs)}</span>
                        <b>{eventPrimaryLabel(event)}</b>
                        <span className="muted">{confidence ?? eventLocationLabel(event)}</span>
                      </button>
                    );
                  })}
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
                {selectedPassage ? <div className="row"><span className="label">Person</span><span>{selectedPassageIdentity ?? "Unknown"}{selectedPassageManual ? " · manual" : ""}</span></div> : null}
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
                      <button className="btn" type="button" disabled={identitySaving || !identityDraft || identityDraft === selectedPassageIdentity} onClick={() => void saveSelectedIdentity(identityDraft)}>{identitySaving ? "Saving…" : "Save"}</button>
                      {selectedPassageManual ? <button className="btn btn--ghost" type="button" disabled={identitySaving} onClick={() => void saveSelectedIdentity(null)}>Remove label</button> : null}
                    </span>
                  </div>
                ) : null}
                {identityError ? <div className="row row--note is-warn"><span>{identityError}</span></div> : null}
              </div>
            ) : <div className="empty">Select an event to inspect it.</div>}
          </div>
        </section>
      </div>
    </>
  );
}
