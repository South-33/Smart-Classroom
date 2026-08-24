export const MAX_TRUSTED_SWEEP_STABILITY = 0.05;

export function isSweepFrameStable(stability: number): boolean {
  return Number.isFinite(stability) && stability <= MAX_TRUSTED_SWEEP_STABILITY;
}
