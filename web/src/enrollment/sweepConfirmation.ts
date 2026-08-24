import type { PoseBucket } from "../faceGuidance";

export type SweepConfirmation = {
  bucket: PoseBucket | null;
  hits: number;
  firstSeenAt: number;
  lastSeenAt: number;
};

export const EMPTY_SWEEP_CONFIRMATION: SweepConfirmation = {
  bucket: null,
  hits: 0,
  firstSeenAt: 0,
  lastSeenAt: 0,
};

const REQUIRED_HITS = 3;
const REQUIRED_DURATION_MS = 140;
const MAX_FRAME_GAP_MS = 220;

export function advanceSweepConfirmation(
  previous: SweepConfirmation,
  bucket: PoseBucket | null,
  timestampMs: number,
  stable: boolean,
): { state: SweepConfirmation; confirmed: boolean } {
  if (!bucket || !stable) return { state: EMPTY_SWEEP_CONFIRMATION, confirmed: false };
  const continues = previous.bucket === bucket
    && timestampMs > previous.lastSeenAt
    && timestampMs - previous.lastSeenAt <= MAX_FRAME_GAP_MS;
  const state: SweepConfirmation = continues
    ? { ...previous, hits: previous.hits + 1, lastSeenAt: timestampMs }
    : { bucket, hits: 1, firstSeenAt: timestampMs, lastSeenAt: timestampMs };
  return {
    state,
    confirmed: state.hits >= REQUIRED_HITS
      && state.lastSeenAt - state.firstSeenAt >= REQUIRED_DURATION_MS,
  };
}
