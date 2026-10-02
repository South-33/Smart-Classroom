const TRACKER_TARGET_FPS = 30;
const FRAME_INTERVAL_SECONDS = 1 / TRACKER_TARGET_FPS;
const FRAME_TIME_JITTER_SECONDS = 0.002;

export function shouldAnalyzeMediaFrame(mediaTime: number, lastAnalyzedMediaTime: number): boolean {
  if (!Number.isFinite(mediaTime) || mediaTime <= lastAnalyzedMediaTime) return false;
  if (lastAnalyzedMediaTime < 0) return true;
  return mediaTime - lastAnalyzedMediaTime >= FRAME_INTERVAL_SECONDS - FRAME_TIME_JITTER_SECONDS;
}
