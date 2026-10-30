const MAX_TRUSTED_SWEEP_STABILITY = 0.05;

// New student enrollment requires gentle turns, not deep side profiles or
// vertical head movement. The browser auto-selects the best frame per pose.
export const STUDENT_CAPTURE_POSES = ["frontal", "left_34", "right_34"] as const;

export function isSweepFrameStable(stability: number): boolean {
  return Number.isFinite(stability) && stability <= MAX_TRUSTED_SWEEP_STABILITY;
}
