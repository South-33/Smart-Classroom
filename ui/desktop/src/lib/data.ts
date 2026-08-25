import type { MetricWindow, SmartCampusStatus, UnknownRecord } from "../types";

export const record = (value: unknown): UnknownRecord =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as UnknownRecord) : {};

export const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

export const number = (value: unknown, fallback = 0): number =>
  typeof value === "number" && Number.isFinite(value) ? value : fallback;

export const maybeNumber = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

export const text = (value: unknown, fallback = ""): string =>
  typeof value === "string" ? value : fallback;

export function metric(status: SmartCampusStatus | null, name: string): MetricWindow {
  const health = record(status?.health);
  const stages = record(health.global_stages);
  return record(stages[name]) as MetricWindow;
}

export function metricCurrent(status: SmartCampusStatus | null, name: string): number | null {
  const value = metric(status, name);
  return maybeNumber(value.current_2s) ?? maybeNumber(value.p50_30s);
}

export function streamMetric(status: SmartCampusStatus | null, slot: "A" | "B", name: string): MetricWindow {
  const stream = record(record(status?.streams)[slot]);
  const stages = record(stream.stages);
  return record(stages[name]) as MetricWindow;
}

export function captureMetric(status: SmartCampusStatus | null, slot: "A" | "B", name: string): MetricWindow {
  const stream = record(record(status?.streams)[slot]);
  const capture = record(stream.capture_health);
  const stages = record(capture.capture_stages);
  return record(stages[name]) as MetricWindow;
}

export function fmt(value: unknown, digits = 1, suffix = ""): string {
  return typeof value === "number" && Number.isFinite(value) ? `${value.toFixed(digits)}${suffix}` : "--";
}

export function fmtMetric(value: MetricWindow | undefined, field: keyof MetricWindow = "current_2s", suffix = " ms"): string {
  return fmt(value?.[field], Math.abs(number(value?.[field])) < 10 ? 2 : 1, suffix);
}

export function duration(seconds: unknown): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "--";
  if (seconds < 60) return `${Math.floor(seconds)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  return `${hours}h ${minutes.toString().padStart(2, "0")}m`;
}

export function clock(epoch: unknown): string {
  if (typeof epoch !== "number" || !Number.isFinite(epoch) || epoch <= 0) return "--";
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", second: "2-digit" }).format(new Date(epoch * 1000));
}

export function shortDateTime(epoch: unknown): string {
  if (typeof epoch !== "number" || !Number.isFinite(epoch) || epoch <= 0) return "--";
  return new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(new Date(epoch * 1000));
}

export function elapsedBetween(start: number, end = Date.now() / 1000): string {
  const seconds = Math.max(0, end - start);
  if (seconds >= 3600) return `${Math.floor(seconds / 3600)}h ${Math.floor((seconds % 3600) / 60)}m`;
  if (seconds >= 60) return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
  return `${Math.floor(seconds)}s`;
}
