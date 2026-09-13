import { invoke } from "@tauri-apps/api/core";

export type JsonObject = Record<string, unknown>;

export interface LaunchConfig {
  remoteUrl: string;
  token: string;
}

export interface PreviewPacket {
  dataUrl: string;
  generation: string;
  sequence: number;
  frameIndex: number;
  capturedAtNs: string;
  publishedAtNs: string;
  sourceAgeMs: number;
  requestMs: number;
}

interface RecordingFramePacket {
  dataUrl: string;
  atSeconds: number;
  durationSeconds: number;
  sourceFps: number;
  width: number;
  height: number;
  trackCount: number;
  sampleIndex: number;
  encodedAtSeconds: number;
  cameraAtSeconds: number | null;
  pairSkewMs: number | null;
  timingQuality: string;
}

export interface RecordingFramePairPacket {
  cameraA: RecordingFramePacket | null;
  cameraB: RecordingFramePacket | null;
  atSeconds: number;
  durationSeconds: number;
  sampleIndex: number | null;
}

export interface RecordingOverlayOptions {
  boxes: boolean;
  pose: boolean;
  labels: boolean;
}

export async function getLaunchConfig(): Promise<LaunchConfig> {
  return invoke<LaunchConfig>("launch_config");
}

export async function setConnection(remoteUrl: string, token: string): Promise<LaunchConfig> {
  pendingGets.clear();
  return invoke<LaunchConfig>("set_connection", { remoteUrl, token });
}

const pendingGets = new Map<string, Promise<unknown>>();

export async function apiGet<T = JsonObject>(path: string): Promise<T> {
  let request = pendingGets.get(path);
  if (!request) {
    request = invoke<T>("api_get", { path });
    pendingGets.set(path, request);
    const ownedRequest = request;
    void request.finally(() => {
      if (pendingGets.get(path) === ownedRequest) pendingGets.delete(path);
    }).catch(() => undefined);
  }
  return request as Promise<T>;
}

async function apiPost<T = JsonObject>(path: string, payload: unknown): Promise<T> {
  return invoke<T>("api_post", { path, payload });
}

export async function previewFrame(
  slot: "A" | "B",
  after?: number,
  afterGeneration?: string,
): Promise<PreviewPacket | null> {
  return invoke<PreviewPacket | null>("preview_frame", {
    slot,
    after: after ?? null,
    afterGeneration: afterGeneration ?? null,
  });
}

export async function recordingFramePair(
  sessionId: string,
  atSeconds: number,
  includeA: boolean,
  includeB: boolean,
  overlays: RecordingOverlayOptions,
): Promise<RecordingFramePairPacket> {
  return invoke<RecordingFramePairPacket>("recording_frame_pair", {
    sessionId,
    atSeconds,
    includeA,
    includeB,
    showBoxes: overlays.boxes,
    showPose: overlays.pose,
    showLabels: overlays.labels,
  });
}

function requestId(): string {
  return globalThis.crypto?.randomUUID?.().replaceAll("-", "") ?? `${Date.now()}${Math.random()}`.replace(".", "");
}

export async function sendControl<T = JsonObject>(action: string, params: JsonObject = {}): Promise<T> {
  const id = requestId();
  const response = await apiPost<{
    version: number;
    request_id: string;
    ok: boolean;
    result?: T;
    error?: string;
  }>("/api/v1/control", {
    version: 1,
    request_id: id,
    action,
    params,
  });
  if (response.request_id !== id) throw new Error("Control response did not match request");
  if (!response.ok) throw new Error(response.error || "Control request failed");
  return (response.result ?? ({} as T));
}

export const serviceAction = (action: "start" | "stop" | "restart") =>
  apiPost<JsonObject>("/api/v1/service", { action });

export const roomControl = (payload: unknown) =>
  apiPost<JsonObject>("/api/v1/room/control", payload);

export const setRoomAutomation = (payload: unknown) =>
  apiPost<JsonObject>("/api/v1/room/automation", payload);

export const setDoorAccess = (payload: unknown) =>
  apiPost<JsonObject>("/api/v1/room/door", payload);

export const setRecordingPassageIdentity = (
  sessionId: string,
  eventId: string,
  identityLabel: string | null,
) => apiPost<{
  session_id: string;
  event_id: string;
  identity_label?: string | null;
  identity_source?: string | null;
  identity_labeled_at?: string | null;
}>("/api/v1/recordings/identity", {
  session_id: sessionId,
  event_id: eventId,
  identity_label: identityLabel,
});

export async function openLcdWindow(): Promise<void> {
  try {
    await invoke("open_lcd_window");
  } catch {
    const url = new URL(window.location.href);
    url.searchParams.set("window", "lcd");
    window.open(url.toString(), "smartcampus_lcd", "width=600,height=1024,resizable=no,scrollbars=no");
  }
}
