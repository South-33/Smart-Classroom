import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiGet, recordingFramePair } from "../api";
import { Segmented } from "../components/Controls";
import { MonthNavigator, formatDayValue, localDayValue, monthValue } from "../components/MonthNavigator";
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
  recordingStartMs,
  resolveTimelineTime,
  timelineGapAt,
  type TimelineEvent,
  type TimelineSegment,
} from "../lib/recordingTimeline";
import type {
  RecordingFocus,
  RecordingItem,
  RecordingOpenRequest,
  RecordingOverviewDay,
  RecordingOverviewPayload,
  RecordingsPayload,
} from "../types";

type PassageFilter = "crossings" | "entry" | "exit" | "unconfirmed" | "activity";
type CameraFilter = "all" | "A" | "B";
type PlaybackSpeed = 1 | 2 | 4;
type RecordingMode = "all" | "events" | "known";

const REVIEW_FPS_CAP = 8;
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

function monthDayValues(month: string): string[] {
  const [year, monthNumber] = month.split("-").map(Number);
  if (!year || !monthNumber) return [];
  const count = new Date(year, monthNumber, 0).getDate();
  return Array.from({ length: count }, (_, index) => `${month}-${String(index + 1).padStart(2, "0")}`);
}

function overviewKnownMoments(day: RecordingOverviewDay, personFilter: string, cameraFilter: CameraFilter): number {
  if (!personFilter.startsWith("label:")) {
    if (cameraFilter === "A") return Math.max(0, Number(day.known_inside_moments ?? day.known_moments ?? day.known_recordings ?? 0));
    if (cameraFilter === "B") return Math.max(0, Number(day.known_outside_moments ?? day.known_moments ?? day.known_recordings ?? 0));
    return Math.max(0, Number(day.known_moments ?? day.known_recordings ?? 0));
  }
  const label = personFilter.slice(6);
  const person = day.people?.find((item) => item.identity_label === label);
  const allMoments = Math.max(0, Number(person?.moments ?? person?.recordings ?? 0));
  if (cameraFilter === "A") return Math.max(0, Number(person?.inside_moments ?? (person?.inside_evidence ? allMoments : 0)));
  if (cameraFilter === "B") return Math.max(0, Number(person?.outside_moments ?? (person?.outside_evidence ? allMoments : 0)));
  return allMoments;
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
  const hour = new Date(valueMs).getHours();
  if (hour < 12) return "Morning";
  if (hour < 17) return "Afternoon";
  return "Evening";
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

const globalCatalogCache = new Map<string, RecordingsPayload>();
const globalOverviewCache = new Map<string, RecordingOverviewPayload>();

export function RecordingsPage({
  active,
  showBoxes,
  showPose,
  showLabels,
  openRequest,
}: {
  active: boolean;
  showBoxes: boolean;
  showPose: boolean;
  showLabels: boolean;
  openRequest?: RecordingOpenRequest | null;
}) {
  const [date, setDate] = useState(localDayValue);
  const [mode, setMode] = useState<RecordingMode>("events");
  const [passageFilter, setPassageFilter] = useState<PassageFilter>("crossings");
  const [cameraFilter, setCameraFilter] = useState<CameraFilter>("all");
  const [personFilter, setPersonFilter] = useState("known");
  const [payload, setPayload] = useState<RecordingsPayload | null>(() => globalCatalogCache.get(localDayValue()) ?? null);
  const [overview, setOverview] = useState<RecordingOverviewPayload | null>(() => globalOverviewCache.get(localDayValue().slice(0, 4)) ?? null);
  const [overviewLoading, setOverviewLoading] = useState(false);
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

  const catalogRequest = useRef(0);
  const overviewRequest = useRef(0);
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

  const recordings = useMemo(
    () => (payload?.date === date && Array.isArray(payload.recordings) ? payload.recordings : []),
    [date, payload],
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
  const selectedMonth = monthValue(date);
  const overviewYear = selectedMonth.slice(0, 4);
  const overviewDays = useMemo(
    () => overview?.year === overviewYear ? overview.days ?? [] : [],
    [overview, overviewYear],
  );

  const knownPeople = useMemo(
    () => Array.from(new Set([
      ...recordings.flatMap(allKnownLabels),
      ...overviewDays.flatMap((day) => (day.people ?? []).map((person) => person.identity_label)),
    ].filter(Boolean))).sort(),
    [overviewDays, recordings],
  );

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
  const monthOverviewDays = useMemo(
    () => overviewDays.filter((day) => day.date.startsWith(selectedMonth)),
    [overviewDays, selectedMonth],
  );
  const overviewByDay = useMemo(
    () => new Map(monthOverviewDays.map((day) => [day.date, day])),
    [monthOverviewDays],
  );
  const overviewMetric = useCallback((day: RecordingOverviewDay): number => {
    if (mode === "all") {
      return Math.max(0, Number(day.recording_count ?? day.event_count ?? 0));
    }
    if (mode === "events") {
      const count = passageFilter === "crossings"
        ? Number(day.event_counts?.entry ?? 0) + Number(day.event_counts?.exit ?? 0)
        : passageFilter === "activity"
          ? Number(day.event_counts?.inside ?? 0) + Number(day.event_counts?.outside ?? 0)
          : day.event_counts?.[passageFilter];
      return Math.max(0, Number(count ?? 0));
    }
    return overviewKnownMoments(day, personFilter, cameraFilter);
  }, [cameraFilter, mode, passageFilter, personFilter]);

  const doorStats = useMemo(() => passageEvents.reduce((totals, event) => {
    totals.entries += event.entries;
    totals.exits += event.exits;
    totals.needsReview += event.unconfirmedPassages;
    return totals;
  }, { entries: 0, exits: 0, needsReview: 0 }), [passageEvents]);

  const monthMaxOverviewMetric = useMemo(
    () => Math.max(0, ...monthOverviewDays.map(overviewMetric)),
    [monthOverviewDays, overviewMetric],
  );

  const loadCatalog = useCallback(async (force = false, silent = false) => {
    const today = localDayValue();
    const cached = globalCatalogCache.get(date);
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
      const next = await apiGet<RecordingsPayload>(`/api/v1/recordings?date=${encodeURIComponent(date)}`);
      if (catalogRequest.current !== requestId) return;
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
      globalCatalogCache.set(date, next);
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
    if (!active) return;
    const cached = globalOverviewCache.get(overviewYear);
    if (cached) {
      setOverview(cached);
      setOverviewLoading(false);
    } else {
      setOverviewLoading(true);
    }
    const requestId = ++overviewRequest.current;
    void apiGet<RecordingOverviewPayload>(`/api/v1/recordings/overview?year=${encodeURIComponent(overviewYear)}`)
      .then((next) => {
        if (overviewRequest.current !== requestId) return;
        globalOverviewCache.set(overviewYear, next);
        setOverview(next);
        setOverviewLoading(false);
      })
      .catch(() => {
        if (overviewRequest.current !== requestId) return;
        if (!cached) setOverview((current) => current?.year === overviewYear ? current : null);
        setOverviewLoading(false);
      });
  }, [active, overviewYear]);

  useEffect(() => {
    if (!active) return;
    if (playing || date !== localDayValue()) return;
    const timer = window.setInterval(() => void loadCatalog(true, true), 5000);
    return () => window.clearInterval(timer);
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
      const actualLocal = Number.isFinite(packet.atSeconds) ? packet.atSeconds : localSeconds;
      const actualMs = segment.startMs + Math.max(0, actualLocal) * 1000;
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
    setMode("known");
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
    const matchingEvents = openRequest.person
      ? knownMoments.filter((event) => event.knownLabels.includes(openRequest.person as string))
      : knownMoments;
    const nearest = matchingEvents.length
      ? [...matchingEvents].sort((a, b) => Math.abs(a.markerMs - openRequest.atMs) - Math.abs(b.markerMs - openRequest.atMs))[0]
      : null;
    setSelectedEventId(nearest?.id ?? "");
    positionRef.current = openRequest.atMs;
    setPositionMs(openRequest.atMs);
    void showAt(openRequest.atMs, "nearest");
  }, [active, date, knownMoments, openRequest, payload?.date, segments, showAt]);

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

    const tick = async () => {
      if (cancelled) return;
      const currentSegments = segmentsRef.current;
      const resolved = resolveTimelineTime(currentSegments, positionRef.current, "forward");
      if (!resolved) {
        setPlaying(false);
        return;
      }
      const shown = await showAt(resolved.timeMs, "forward", false);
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
      const stepMs = (1000 / reviewFps) * playbackSpeed;
      const nextRequested = shown.timeMs + stepMs;
      const next = resolveTimelineTime(segmentsRef.current, nextRequested, "forward");
      if (!next) {
        setPlaying(false);
        return;
      }
      if (next.segment.item.session_id !== shown.segment.item.session_id) {
        const missingMs = next.segment.startMs - shown.segment.endMs;
        if (missingMs >= 1000) {
          setGapNotice({
            durationMs: missingMs,
            availableAtMs: next.segment.startMs,
            reason: recorderPauseReason(shown.segment.item),
          });
        }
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
  }, [active, playbackSpeed, playing, seeking, showAt]);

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
    const cached = globalCatalogCache.get(nextDate);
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

  const changeRecordingMonth = (nextMonth: string) => {
    if (nextMonth === selectedMonth) return;
    const candidates = overviewDays
      .filter((day) => day.date.startsWith(nextMonth) && overviewMetric(day) > 0)
      .sort((a, b) => b.date.localeCompare(a.date));
    const anyRecorded = overviewDays
      .filter((day) => day.date.startsWith(nextMonth))
      .sort((a, b) => b.date.localeCompare(a.date));
    const today = localDayValue();
    const target = candidates[0]?.date
      ?? anyRecorded[0]?.date
      ?? (nextMonth === monthValue(today) ? today : `${nextMonth}-01`);
    changeDate(target);
  };

  const changeMode = (nextMode: RecordingMode) => {
    optionsRef.current?.removeAttribute("open");
    setMode(nextMode);
    setSelectedEventId("");
    setPlaying(false);
    seekingRef.current = false;
    setSeeking(false);
    seekRequest.current += 1;
    if (eventJumpTimer.current !== null) {
      window.clearTimeout(eventJumpTimer.current);
      eventJumpTimer.current = null;
    }
    setCameraFilter("all");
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

  return (
    <div className="page recordings-page compact-page">
      <div className="recordings-toolbar">
        <div className="recordings-toolbar-main">
          <MonthNavigator value={selectedMonth} onChange={changeRecordingMonth} ariaLabel="Recording month" />
          <Segmented<RecordingMode>
            value={mode}
            onChange={changeMode}
            options={[
              { value: "events", label: "Entry / exit" },
              { value: "known", label: "People" },
            ]}
          />
          {mode === "known" ? (
            <div className="recordings-context-filters">
              <label className="recordings-person-filter">
                <span>Person</span>
                <select value={personFilter} onChange={(event) => setPersonFilter(event.target.value)}>
                  <option value="known">All known people</option>
                  {knownPeople.map((name) => <option key={name} value={`label:${name}`}>{name}</option>)}
                </select>
              </label>
            </div>
          ) : null}
          <details className="recordings-options" ref={optionsRef}>
            <summary>{mode === "all" ? "All footage" : "More options"}</summary>
            <div className="recordings-options-panel">
              <div className="recordings-option-section">
                <strong>View</strong>
                <button type="button" className={mode === "all" ? "selected" : ""} onClick={() => changeMode("all")}>
                  All saved footage
                  <small>Browse every saved interval, including background context.</small>
                </button>
              </div>
              {mode === "events" ? (
                <label>
                  <span>Show</span>
                  <select value={passageFilter} onChange={(event) => setPassageFilter(event.target.value as PassageFilter)}>
                    <option value="crossings">Entries and exits</option>
                    <option value="entry">Entries</option>
                    <option value="exit">Exits</option>
                    <option value="unconfirmed">Needs review</option>
                    <option value="activity">Other activity</option>
                  </select>
                </label>
              ) : null}
              {mode !== "all" ? (
                <label>
                  <span>Camera</span>
                  <select value={cameraFilter} onChange={(event) => setCameraFilter(event.target.value as CameraFilter)}>
                    <option value="all">Inside and outside</option>
                    <option value="A">Inside only</option>
                    <option value="B">Outside only</option>
                  </select>
                </label>
              ) : null}
            </div>
          </details>
        </div>

        <div className="recordings-summary">
          {recorderStatus ? (
            <span className={`recordings-recorder-state ${recorderTone}`} title={currentRecorder?.last_error ?? undefined}>
              <i aria-hidden="true" />{recorderStatus}
            </span>
          ) : null}
          {mode === "all" ? (
            <>
              <strong>{formatSavedDuration(coverageSeconds)}</strong><span>saved</span>
              <span>{confirmedMovementEvents.length} {confirmedMovementEvents.length === 1 ? "movement" : "movements"}</span>
            </>
          ) : mode === "events" ? (
            <>
              <span><strong>{doorStats.entries}</strong> in</span>
              <span><strong>{doorStats.exits}</strong> out</span>
            </>
          ) : (
            <>
              <strong>{visibleEvents.length}</strong><span>{visibleEvents.length === 1 ? "moment" : "moments"}</span>
              <span>{selectedKnownLabel}</span>
            </>
          )}
        </div>
      </div>

      <div className="recordings-month-overview" aria-label="Recording activity by day">
        <div className={`recordings-day-strip ${overviewLoading || overview?.year !== overviewYear ? "loading" : ""}`}>
          {monthDayValues(selectedMonth).map((dayValue) => {
            const day = overviewByDay.get(dayValue);
            const metric = day ? overviewMetric(day) : 0;
            const level = monthMaxOverviewMetric > 0 && metric > 0
              ? Math.max(1, Math.min(4, Math.ceil((metric / monthMaxOverviewMetric) * 4)))
              : 0;
            const dayNumber = Number(dayValue.slice(-2));
            const filterLabel = mode === "events"
              ? passageFilter === "crossings"
                ? "entries and exits"
                : passageFilter === "activity"
                  ? "other activity"
                  : passageFilter
              : mode === "known" && personFilter.startsWith("label:")
                ? personFilter.slice(6)
                : mode === "all"
                  ? "saved footage"
                  : "events";
            const summary = metric === 0
              ? `No ${filterLabel}`
              : mode === "all"
                ? `${metric} saved segment${metric === 1 ? "" : "s"}`
                : `${Math.round(metric)} ${filterLabel}`;
            return (
              <button
                key={dayValue}
                type="button"
                className={`recordings-day-btn heat-${level} ${dayValue === date ? "selected" : ""}`}
                disabled={dayValue > localDayValue()}
                onClick={() => changeDate(dayValue)}
                title={`${formatDayValue(dayValue)}: ${summary}`}
                aria-label={`${formatDayValue(dayValue)}, ${summary}`}
              >
                <span className="recordings-day-num">{dayNumber}</span>
              </button>
            );
          })}
          {overviewLoading || overview?.year !== overviewYear ? <span className="recordings-heatmap-loading">Loading activity...</span> : null}
        </div>
      </div>

      {catalogError && <div className="recordings-error" role="alert">{catalogError}</div>}

      <div className="recordings-workspace">
        <aside className="recordings-browser" aria-label={mode === "all" ? "Saved footage" : mode === "known" ? "Known person moments" : "Entry and exit events"}>
          <div className="recordings-list-head">
            <strong>{mode === "all" ? "All footage" : mode === "known" ? "People seen" : "Door activity"}</strong>
            <div className="recordings-list-head-meta">
              <span>
                {mode === "all"
                  ? `${coveragePeriods.length} ${coveragePeriods.length === 1 ? "interval" : "intervals"}`
                  : `${visibleEvents.length} ${visibleEvents.length === 1 ? "result" : "results"}`}
              </span>
              {mode === "events" && passageFilter !== "unconfirmed" && doorStats.needsReview > 0 ? (
                <button type="button" className="recordings-review-link" onClick={() => setPassageFilter("unconfirmed")}>
                  {doorStats.needsReview} need review
                </button>
              ) : null}
            </div>
          </div>
          <div className="recordings-list">
            {catalogLoading ? (
              <div className="recordings-loading" role="status"><i />Loading {date}...</div>
            ) : mode === "all" ? (
              coveragePeriods.length ? (
                <>
                  {coveragePeriods.map((period) => (
                    <button
                      key={`${period.startMs}-${period.endMs}`}
                      type="button"
                      className={`recording-coverage-row ${positionMs >= period.startMs && positionMs <= period.endMs ? "selected" : ""}`}
                      onClick={() => jumpToCoverage(period.startMs)}
                    >
                      <span className="recording-coverage-main">
                        <strong>{formatClockMinute(period.startMs)} to {formatClockMinute(period.endMs)}</strong>
                        <small>{formatSavedDuration(period.durationMs / 1000)} saved</small>
                      </span>
                    </button>
                  ))}
                </>
              ) : <div className="recordings-empty">{currentRecorder?.recording ? "Current segment is saving now. Footage will appear once saved." : "No saved footage on this day."}</div>
            ) : (
              <>
                {groupedVisibleEvents.map((group) => (
                  <div className="recordings-event-group" key={group.label}>
                    <div className="recordings-event-group-label">{group.label}</div>
                    {group.events.map((event) => {
                      const primary = eventPrimaryLabel(event);
                      const signal = eventSignalLabel(event);
                      const passageChildren = event.passageMoments.length > 1 ? event.passageMoments : [];
                      const expanded = expandedEventId === event.id;
                      return (
                        <div className={`recording-event-node ${expanded ? "expanded" : ""}`} key={event.id}>
                          <button
                            className={`recording-row ${selectedEventId === event.id ? "selected" : ""} ${signal ? "has-signal" : ""} ${passageChildren.length ? "has-branch" : ""}`}
                            onClick={() => queueEventJump(event)}
                          >
                            <span className="recording-row-time">{formatClockMinute(event.markerMs)}</span>
                            <span className="recording-row-main">
                              <span className="recording-row-titleline">
                                <strong>{primary}</strong>
                                {signal && signal !== primary ? <span className={`recording-signal signal-${signal.toLowerCase()}`}>{signal}</span> : null}
                              </span>
                              <small><span>{eventLocationLabel(event)}</span></small>
                            </span>
                          </button>
                          {passageChildren.length ? (
                            <button
                              type="button"
                              className="recording-branch-toggle"
                              aria-expanded={expanded}
                              aria-label={`${expanded ? "Hide" : "Show"} ${passageChildren.length} passage events`}
                              onClick={() => setExpandedEventId(expanded ? null : event.id)}
                            >
                              {passageChildren.length}
                              <span aria-hidden="true">›</span>
                            </button>
                          ) : null}
                          {expanded ? (
                            <div className="recording-event-branch">
                              {passageChildren.map((moment) => (
                                <button
                                  type="button"
                                  className="recording-event-branch-row"
                                  key={`${event.id}:${String(moment.event.event_id || moment.markerMs)}`}
                                  onClick={() => queuePassageMomentJump(event, moment.markerMs)}
                                >
                                  <time>{formatClockMinute(moment.markerMs)}</time>
                                  <span>{passageMomentLabel(moment.event)}</span>
                                </button>
                              ))}
                            </div>
                          ) : null}
                        </div>
                      );
                    })}
                  </div>
                ))}
                {!visibleEvents.length && !catalogError ? (
                  <div className="recordings-empty">
                    {mode === "known"
                      ? "No recognized people match this view."
                      : passageFilter === "crossings"
                        ? "No confirmed entries or exits on this day. Other saved footage is still available in All footage."
                        : "No activity matches this view."}
                  </div>
                ) : null}
              </>
            )}
          </div>
        </aside>

        <section className="recording-viewer">
          {segments.length ? (
            <>
              <div className="recording-review-header">
                <div className="recording-review-heading" aria-live="polite">
                  <strong>{reviewTitle}</strong>
                  <span>{reviewContext}</span>
                </div>
                <details className="recording-review-details">
                  <summary>Details</summary>
                  <dl>
                    {selectedPassage && selectedEvent ? <div><dt>Movement</dt><dd>{eventLocationLabel(selectedEvent)}</dd></div> : null}
                    {selectedPassage ? <div><dt>Person</dt><dd>{selectedPassageIdentity ?? "Unknown"}</dd></div> : null}
                    {selectedPassage ? <div><dt>Status</dt><dd>{selectedPassageConfirmed ? "Confirmed" : "Needs review"}</dd></div> : null}
                    {selectedPassageConfidence ? <div><dt>Passage confidence</dt><dd>{selectedPassageConfidence}</dd></div> : null}
                    {!selectedPassageConfirmed && selectedPassageReason ? <div><dt>Why</dt><dd>{selectedPassageReason}</dd></div> : null}
                    <div><dt>Cameras here</dt><dd>{currentCameras.length ? currentCameras.map((camera) => camera === "A" ? "Inside" : "Outside").join(" + ") : "None"}</dd></div>
                    {selectedEvent?.knownLabels.length ? <div><dt>People seen</dt><dd>{selectedEvent.knownLabels.join(", ")}</dd></div> : null}
                    <div><dt>Overlays</dt><dd>{overlayDescription}</dd></div>
                  </dl>
                </details>
              </div>
              <div className="recording-synced-views">
                {(["A", "B"] as const).map((camera) => {
                  const src = camera === "A" ? frameA : frameB;
                  const available = currentSegment?.item.videos?.[camera] !== false;
                  return (
                    <div className="recording-camera-view" key={camera}>
                      <div className="recording-frame-wrap">
                        <span className="recording-camera-label">{camera === "A" ? "Inside" : "Outside"}</span>
                        {src ? (
                          <img src={src} alt={`Camera ${camera} recorded view`} />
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
              {gapNotice ? (
                <div className="recording-gap-notice" role="status">
                  <strong>{(gapNotice.durationMs / 1000).toFixed(gapNotice.durationMs < 10_000 ? 1 : 0)}s missing from saved footage</strong>
                  <span>{gapNotice.reason ? `${gapNotice.reason}. ` : ""}Showing available footage at {formatClockMinute(gapNotice.availableAtMs)}.</span>
                </div>
              ) : null}

              <div className="recording-controls recording-day-controls">
                <div className="recording-transport" aria-label="Playback controls">
                  <button
                    className="recording-play-button"
                    type="button"
                    title={playing ? "Pause" : "Play"}
                    aria-label={playing ? "Pause" : "Play"}
                    onClick={() => {
                      if (positionRef.current >= timelineEndMs - 1) {
                        positionRef.current = timelineStartMs;
                        setPositionMs(timelineStartMs);
                      }
                      setPlaying((value) => !value);
                    }}
                  >
                    {playing ? (
                      <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                        <rect x="5" y="4" width="4" height="16" />
                        <rect x="15" y="4" width="4" height="16" />
                      </svg>
                    ) : (
                      <svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                        <polygon points="6,4 20,12 6,20" />
                      </svg>
                    )}
                  </button>
                  <button type="button" onClick={() => void jumpBy(-10)} aria-label="Back 10 seconds" title="Back 10 seconds">
                    <svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                      <polygon points="11,18 2,12 11,6" />
                      <polygon points="21,18 12,12 21,6" />
                    </svg>
                  </button>
                  <button type="button" onClick={() => void jumpBy(10)} aria-label="Forward 10 seconds" title="Forward 10 seconds">
                    <svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                      <polygon points="3,6 12,12 3,18" />
                      <polygon points="13,6 22,12 13,18" />
                    </svg>
                  </button>
                </div>
                <span className="recording-current-time">{formatClockPrecise(positionMs || timelineStartMs)}</span>
                <div className="recording-timeline-stack">
                  <div className="recording-marker-rail" aria-label={mode === "known" ? "Known person markers" : mode === "events" ? "Entry and exit markers" : "Recording timeline"}>
                    {markerEvents.map((event) => {
                      const left = timelineDurationSeconds > 0
                        ? ((event.markerMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100
                        : 0;
                      const signal = eventSignalLabel(event) ?? "Seen";
                      return (
                        <button
                          key={`marker-${event.id}`}
                          type="button"
                          className={`recording-timeline-marker signal-${signal.toLowerCase()} ${selectedEventId === event.id ? "selected" : ""}`}
                          style={{ left: `${Math.max(0, Math.min(100, left))}%` }}
                          title={`${eventPrimaryLabel(event)} / ${signal} / ${formatClockMinute(event.markerMs)}`}
                          aria-label={`${eventPrimaryLabel(event)}, ${signal}, ${formatClockMinute(event.markerMs)}`}
                          onClick={() => queueEventJump(event)}
                        />
                      );
                    })}
                  </div>
                  <div className="recording-day-timeline">
                    <div className="recording-day-coverage" aria-hidden="true">
                      {coveragePeriods.map((period) => {
                        const left = timelineDurationSeconds > 0
                          ? ((period.startMs - timelineStartMs) / 1000 / timelineDurationSeconds) * 100
                          : 0;
                        const width = timelineDurationSeconds > 0
                          ? ((period.endMs - period.startMs) / 1000 / timelineDurationSeconds) * 100
                          : 0;
                        return <span key={`${period.startMs}-${period.endMs}`} style={{ left: `${left}%`, width: `${Math.max(width, 0.08)}%` }} />;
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
                  <div className="recording-timeline-bounds" aria-hidden="true">
                    <span>{formatClockMinute(timelineStartMs)}</span>
                    <span>{formatClockMinute(timelineEndMs)}</span>
                  </div>
                </div>
                <div className="recording-speed-controls" aria-label="Playback speed">
                  <button
                    type="button"
                    className="recording-speed-toggle"
                    onClick={cyclePlaybackSpeed}
                    title={`Speed: ${playbackSpeed}x (click to change)`}
                    aria-label={`Playback speed ${playbackSpeed}x`}
                  >
                    {playbackSpeed}x
                  </button>
                </div>
              </div>
            </>
          ) : (
            <div className="recording-detail-empty">
              <strong>{catalogLoading ? "Loading recordings" : currentRecorder?.recording ? "Recording now" : "No recorded footage"}</strong>
              <span>
                {catalogLoading
                  ? `Checking saved footage for ${date}.`
                  : currentRecorder?.recording
                  ? "The current segment will be available for review after it closes."
                  : "Choose another day to review saved footage."}
              </span>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
