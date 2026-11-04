export interface RecordingDeepLink {
  sessionId: string;
  atSeconds: number;
  atMs: number;
}

export function recordingDeepLink(search: string): RecordingDeepLink | null {
  const params = new URLSearchParams(search);
  if (params.get("page") !== "recordings") return null;
  const sessionId = String(params.get("session") ?? "").trim();
  const atSeconds = Number(params.get("at"));
  const atMs = Number(params.get("wall"));
  if (!sessionId || !Number.isFinite(atSeconds) || atSeconds < 0) return null;
  if (!Number.isFinite(atMs) || atMs <= 0) return null;
  return { sessionId, atSeconds, atMs };
}
