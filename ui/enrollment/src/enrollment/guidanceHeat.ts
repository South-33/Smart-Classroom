const MAX_LIVE_HEAT = .48;
const HEAT_TIME_CONSTANT_MS = 70;
const HUE_STEP_DEG = 5;
const HUE_PER_HEAT = 120;

export function smoothGuidanceHeat(current: number, target: number, elapsedMs: number): number {
  const clampedTarget = Math.max(0, Math.min(MAX_LIVE_HEAT, target));
  if (!Number.isFinite(current) || elapsedMs <= 0) return clampedTarget;
  const alpha = 1 - Math.exp(-elapsedMs / HEAT_TIME_CONSTANT_MS);
  return current + (clampedTarget - current) * alpha;
}

export function guidanceHue(heat: number): number {
  const clamped = Math.max(0, Math.min(MAX_LIVE_HEAT, heat));
  return Math.round((clamped * HUE_PER_HEAT) / HUE_STEP_DEG) * HUE_STEP_DEG;
}
