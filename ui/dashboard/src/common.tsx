import { useCallback, type SyntheticEvent } from "react";
import { apiGet, prefetchGet } from "./api";
import { record, text } from "./lib/data";
import { SITE_TIME_ZONE, siteDayKey } from "./lib/siteTime";
import { formatDayValue } from "./components/MonthNavigator";
import { useRemoteQuery } from "./lib/useRemoteQuery";
import type { SmartCampusStatus } from "./types";

export const pages = {
  home: "Home",
  health: "Health",
  cameras: "Cameras",
  room: "Room",
  attendance: "Attendance",
  recordings: "Recordings",
  enrollment: "Enrollment",
  profiles: "Profiles",
};
export type Page = keyof typeof pages;
export type Status = SmartCampusStatus | null;
export const clock = new Intl.DateTimeFormat("en-GB", { timeZone: SITE_TIME_ZONE, timeStyle: "medium" });
export const captureTime = (seconds?: number) =>
  seconds && Number.isFinite(seconds) ? `${formatDayValue(siteDayKey(seconds))} · ${clock.format(seconds * 1000)}` : "Unknown time";
export const shortDate = new Intl.DateTimeFormat("en-GB", {
  timeZone: SITE_TIME_ZONE, day: "numeric", month: "short",
});
export const dateline = new Intl.DateTimeFormat("en-GB", {
  timeZone: SITE_TIME_ZONE,
  weekday: "long",
  day: "numeric",
  month: "long",
});
export const reading = (n: unknown, suffix = "") =>
  typeof n === "number" && Number.isFinite(n) ? Math.round(n).toLocaleString("en-US") + suffix : "—";
export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function roster(status: Status, includeInactive = false) {
  const states = status?.enrollment?.identity_states;
  if (!Array.isArray(states)) return [];
  return states
    .map(record)
    .filter((s) => (includeInactive || s.enabled !== false) && text(s.label).trim())
    .map((s) => ({
      label: text(s.label).trim(),
      enabled: s.enabled !== false,
      templates: reading(s.embedding_count),
      roles: (Array.isArray(s.roles) ? s.roles : [s.role]).filter(Boolean).map(String),
      enrolled: typeof s.embedding_count === "number" && s.embedding_count > 0,
    }));
}

interface Snapshot {
  revision?: string;
  unchanged?: boolean;
  available?: boolean;
  error?: string;
}
export function useSnapshot<T extends Snapshot>(
  path: string, active: boolean, intervalMs = 15000, requireAvailable = true,
) {
  const read = useCallback(async (key: string, previous?: T) => {
    const url = new URL(key, location.origin);
    if (previous?.revision) url.searchParams.set("revision", previous.revision);
    const next = await apiGet<T>(url.pathname + url.search);
    if (next.error || (requireAvailable && next.available === false))
      throw new Error(next.error || "Data unavailable");
    if (!next.unchanged || !previous) return next;
    return next.revision && next.revision !== previous.revision ? { ...previous, revision: next.revision } : previous;
  }, [requireAvailable]);
  const { hasCached, ...query } = useRemoteQuery(path, read, { active, intervalMs, cacheSize: 10 });
  const warm = (key: string) => {
    if (active && key !== path && !hasCached(key)) prefetchGet(key);
  };
  return { ...query, warm };
}

const paths = {
  home: "M3 10 12 3l9 7v11h-6v-7H9v7H3z",
  attendance: "M4 4h16v17H4zM8 3v3M16 3v3M8 13l3 3 5-6",
  history: "M3 10a9 9 0 1 1 1 7M3 4v6h6m3-3v6l4 2",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
  calendar: "M3 5h18v16H3zM3 10h18M8 3v4M16 3v4",
  screen: "M3 4h18v13H3z M8 21h8m-4 0v-4",
  bulb: "M9 18c0-4-4-4-4-9a7 7 0 1 1 14 0c0 5-4 5-4 9zM10 21h4",
  ac: "M12 2v20m-3-17 3 3 3-3m-6 14 3-3 3 3M3 7l18 10M4 11l4-1-1-4m10 12-1-4 4-1M3 17 21 7M4 13l4 1-1 4M17 6l-1 4 4 1",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 4v3",
  people:
    "M2 20v-2a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v2M5 6a4 4 0 1 0 8 0 4 4 0 1 0-8 0M17 3a4 4 0 0 1 0 7m1 3q4 1 4 6",
  box: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  names: "M3 5h18v14H3zM7 9h10M7 13h5",
  pose: "M10 4a2 2 0 1 0 4 0 2 2 0 1 0-4 0M4 7l8 3 8-3M12 10v4l-6 7M12 14l6 7",
  diagnostics: "M2 12h5l3-8 4 16 3-8h5",
  automation: "M13 2 4 14h7l-1 8 10-13h-8z",
  unlock: "M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0m-4 7v3",
  trash: "M4 6h16M6 6l1 15h10l1-15M9 6V3h6v3m-5 4v7m4-7v7",
  menu: "M2 6h20M2 12h20M2 18h20",
  close: "M5 5l14 14M5 19 19 5",
  down: "M5 9l7 7 7-7",
  camera: "M3 6h13v12H3zM16 10l6-3v10l-6-3",
  entry: "M3 12h13m-5-5 5 5-5 5M15 3h6v18h-6",
  exit: "M10 12h12m-5-5 5 5-5 5M9 3H3v18h6",
  previous: "M5 4v16 M19 5 9 12l10 7z",
  next: "M19 4v16 M5 5l10 7-10 7z",
  play: "M6 4v16l13-8z",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  maximize: "M14 4h6v6m0-6-7 7m-3 9H4v-6m0 6 7-7",
  adjust: "M3 7h5m4 0h9M3 17h9m4 0h5M8 4v6h4V4zM12 14v6h4v-6z",
};
export function Icon({ name, size = 17 }: { name: keyof typeof paths; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={paths[name]} />
    </svg>
  );
}

export function revealDetails({ currentTarget }: SyntheticEvent<HTMLDetailsElement>) {
  if (currentTarget.open) currentTarget.scrollIntoView({ block: "nearest" });
}

// Use one mark per enrolled student when the marks can be distinguished.
export function RollProgress({ count, total }: { count?: number; total: number }) {
  if (count == null || total < 1) return null;
  return (
    <span className="roll-progress" data-segmented={total <= 32} aria-hidden="true"
      style={{ maskSize: 100 / total + "% 100%" }}>
      <i style={{ width: Math.min(100, count / total * 100) + "%" }} />
    </span>
  );
}

export function cameraState(status: Status, slot: "A" | "B") {
  const stream = status?.streams?.[slot];
  const fps = stream?.processed?.current_2s;
  const signal = record(stream?.detector_signal);
  const dark =
    slot === "A"
      ? signal.enabled === true && signal.usable === false
      : stream?.exposure?.adaptive_exposure_firmware_low_light_active === true;
  const live = status?.state === "running" && typeof fps === "number" && fps > 0;
  return { fps, live, dark: live && dark, label: !live ? "No signal" : dark ? "Low light" : "Online" };
}
