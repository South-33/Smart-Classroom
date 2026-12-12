export type JsonObject = Record<string, unknown>;

export interface LaunchConfig {
  remoteUrl: string;
  token: string;
}

export interface DashboardBootstrap {
  profile: "operator" | "shared";
  authenticated?: boolean;
  initial_status?: JsonObject | null;
  pages: string[];
  capabilities: {
    live: boolean;
    live_overlays: boolean;
    recording_overlays: boolean;
    recording_identity_edit: boolean;
    storage_details: boolean;
    lcd: boolean;
    service_control: boolean;
  };
}

export interface PreviewPacket {
  jpeg: Uint8Array<ArrayBuffer>;
  generation: string;
  sequence: number;
  frameIndex: number;
  capturedAtNs: string;
  publishedAtNs: string;
  sourceAgeMs: number;
}

export interface VideoPacket {
  kind: "init" | "fragment";
  data: Uint8Array<ArrayBuffer>;
  generation: string;
  codec: string;
  sequence: number;
  frameIndex: number;
  capturedAtNs: string;
  sourceAgeMs: number;
  frameCount: number;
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

const TOKEN_KEY = "smartcampus.remoteToken";
const PREVIEW_HEADER_BYTES = 52;
const PREVIEW_MAGIC = [0x53, 0x43, 0x4a, 0x46];
const PREVIEW_VERSION = 2;
const MAX_PREVIEW_JPEG_BYTES = 4 * 1024 * 1024;
const VIDEO_HEADER_BYTES = 48;
const VIDEO_MAGIC = [0x53, 0x43, 0x56, 0x46];
const VIDEO_VERSION = 1;
const VIDEO_PACKET_INIT = 0;
const VIDEO_PACKET_FRAGMENT = 1;
const MAX_VIDEO_PACKET_BYTES = 4 * 1024 * 1024;

let token = window.sessionStorage.getItem(TOKEN_KEY) ?? "";
const pendingGets = new Map<string, Promise<unknown>>();
const prefetchedGets = new Map<string, { expiresAt: number; promise: Promise<unknown> }>();
const PREFETCH_TTL_MS = 4_000;
const MAX_PREFETCH_ENTRIES = 4;
const faceImageCache = new Map<string, string>();
const pendingFaceImages = new Map<string, Promise<string>>();
const MAX_FACE_IMAGE_CACHE = 128;

// A second sign-in must not adopt another viewer's pending or warmed requests.
let session = 0;
function clearSessionData() {
  session++;
  pendingGets.clear();
  prefetchedGets.clear();
  faceImageCache.clear();
  pendingFaceImages.clear();
}

export async function getLaunchConfig(): Promise<LaunchConfig> {
  return { remoteUrl: window.location.origin, token };
}

/** Unlock a read-only viewer session without putting the secret in browser URLs. */
export async function unlockSharedViewer(code: string): Promise<void> {
  const response = await fetch("/api/v1/share/unlock", {
    method: "POST",
    credentials: "same-origin",
    cache: "no-store",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code: code.trim() }),
  });
  if (!response.ok) {
    if (response.status === 401) throw new Error("Viewing code is invalid or has been replaced.");
    if (response.status === 429) throw new Error("Too many attempts. Try again in five minutes.");
    if (response.status === 403) throw new Error("Open this page directly from the SmartCampus website.");
    throw new Error("Could not connect. Please try again.");
  }
  clearSessionData();
}

export async function setConnection(remoteUrl: string, nextToken: string): Promise<LaunchConfig> {
  const requested = new URL(remoteUrl || window.location.origin, window.location.href);
  if (requested.origin !== window.location.origin) {
    throw new Error("Open the dashboard from the Jetson you want to control.");
  }
  const previousToken = token;
  const candidate = nextToken.trim();
  token = candidate;
  clearSessionData();
  try {
    await request("/api/v1/ping");
    if (candidate) window.sessionStorage.setItem(TOKEN_KEY, candidate);
    else window.sessionStorage.removeItem(TOKEN_KEY);
    return { remoteUrl: window.location.origin, token: candidate };
  } catch (error) {
    token = previousToken;
    clearSessionData();
    throw error;
  }
}

function authHeaders(headers?: HeadersInit): Headers {
  const result = new Headers(headers);
  result.set("Accept", result.get("Accept") || "application/json");
  if (token) result.set("Authorization", `Bearer ${token}`);
  return result;
}

class HttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function responseError(response: Response): Promise<HttpError> {
  let detail = "";
  try {
    const payload = await response.json() as { error?: unknown };
    detail = typeof payload.error === "string" ? payload.error : "";
  } catch {
    detail = "";
  }
  return new HttpError(response.status, detail || `Request failed (${response.status})`);
}

async function request(path: string, init: RequestInit = {}): Promise<Response> {
  if (!path.startsWith("/api/v1/")) throw new Error("Dashboard API paths must stay under /api/v1/");
  const current = session;
  const response = await fetch(path, {
    ...init,
    cache: "no-store",
    headers: authHeaders(init.headers),
  });
  if (current !== session) throw new DOMException("Session changed", "AbortError");
  if (response.status === 401) {
    clearSessionData();
    window.dispatchEvent(new Event("dashboard:expired"));
  }
  if (!response.ok) throw await responseError(response);
  return response;
}

export async function apiGet<T = JsonObject>(path: string, fresh = false): Promise<T> {
  if (fresh) {
    pendingGets.delete(path);
    prefetchedGets.delete(path);
  }
  const prefetched = prefetchedGets.get(path);
  if (prefetched) {
    prefetchedGets.delete(path);
    if (prefetched.expiresAt > Date.now()) {
      return prefetched.promise as Promise<T>;
    }
  }
  let current = pendingGets.get(path);
  if (!current) {
    current = request(path, { signal: AbortSignal.timeout(10_000) })
      .then((response) => response.json() as Promise<T>);
    pendingGets.set(path, current);
    const ownedRequest = current;
    void current.finally(() => {
      if (pendingGets.get(path) === ownedRequest) pendingGets.delete(path);
    }).catch(() => undefined);
  }
  return current as Promise<T>;
}

/** Warm a GET endpoint ahead of a component mount or tab click (consumed once by apiGet). */
export function prefetchGet(path: string): void {
  const existing = prefetchedGets.get(path);
  if (existing && existing.expiresAt > Date.now()) return;
  const promise = apiGet(path);
  const discard = () => {
    if (prefetchedGets.get(path)?.promise === promise) prefetchedGets.delete(path);
  };
  void promise.catch(discard);
  window.setTimeout(discard, PREFETCH_TTL_MS);
  prefetchedGets.set(path, { expiresAt: Date.now() + PREFETCH_TTL_MS, promise });
  while (prefetchedGets.size > MAX_PREFETCH_ENTRIES) {
    const oldest = prefetchedGets.keys().next().value;
    if (oldest !== undefined) prefetchedGets.delete(oldest);
  }
}

export async function getFaceGalleryCaptureImage(captureId: string): Promise<string> {
  const key = captureId.trim();
  if (!key) throw new Error("capture id is required");
  const cached = faceImageCache.get(key);
  if (cached) {
    faceImageCache.delete(key);
    faceImageCache.set(key, cached);
    return cached;
  }
  let pending = pendingFaceImages.get(key);
  if (!pending) {
    pending = request(`/api/v1/face-gallery/capture/${encodeURIComponent(key)}/image`)
      .then((response) => response.blob())
      .then((blob) => new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error("Could not read candidate face image"));
        reader.onload = () => resolve(String(reader.result ?? ""));
        reader.readAsDataURL(blob);
      }))
      .then((dataUrl) => {
        if (pendingFaceImages.get(key) !== pending) return dataUrl;
        faceImageCache.delete(key);
        faceImageCache.set(key, dataUrl);
        while (faceImageCache.size > MAX_FACE_IMAGE_CACHE) {
          const oldest = faceImageCache.keys().next().value;
          if (oldest !== undefined) faceImageCache.delete(oldest);
        }
        return dataUrl;
      });
    pendingFaceImages.set(key, pending);
    const owned = pending;
    void pending.finally(() => {
      if (pendingFaceImages.get(key) === owned) pendingFaceImages.delete(key);
    }).catch(() => undefined);
  }
  return pending;
}

async function apiPost<T = JsonObject>(path: string, payload: unknown): Promise<T> {
  const response = await request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return response.json() as Promise<T>;
}

class StreamBytes {
  private readonly reader: ReadableStreamDefaultReader<Uint8Array>;
  private chunks: Uint8Array[] = [];
  private headOffset = 0;
  private available = 0;

  constructor(body: ReadableStream<Uint8Array>) {
    this.reader = body.getReader();
  }

  async read(size: number): Promise<Uint8Array<ArrayBuffer>> {
    while (this.available < size) {
      const { done, value } = await this.reader.read();
      if (done) throw new Error("Preview stream ended");
      if (value?.byteLength) {
        this.chunks.push(value);
        this.available += value.byteLength;
      }
    }

    const output = new Uint8Array(size);
    let written = 0;
    while (written < size) {
      const chunk = this.chunks[0]!;
      const remaining = chunk.byteLength - this.headOffset;
      const take = Math.min(size - written, remaining);
      output.set(chunk.subarray(this.headOffset, this.headOffset + take), written);
      written += take;
      this.headOffset += take;
      this.available -= take;
      if (this.headOffset === chunk.byteLength) {
        this.chunks.shift();
        this.headOffset = 0;
      }
    }
    return output;
  }

  cancel(): void {
    void this.reader.cancel().catch(() => undefined);
  }
}

function u64(view: DataView, offset: number): number {
  return Number(view.getBigUint64(offset, false));
}

export async function streamPreview(
  slot: "TERMINAL",
  signal: AbortSignal,
  onFrame: (packet: PreviewPacket) => void,
): Promise<void> {
  const connection = new AbortController();
  let bytes: StreamBytes | undefined;
  let stalled = false;
  let deadline: ReturnType<typeof setTimeout> | undefined;
  const abort = () => {
    connection.abort();
    bytes?.cancel();
  };
  const armDeadline = () => {
    clearTimeout(deadline);
    deadline = setTimeout(() => {
      stalled = true;
      abort();
    }, 5_000);
  };
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) abort();
  armDeadline();
  try {
    const response = await request(`/api/v1/stream/${slot}`, {
      signal: connection.signal,
      headers: { Accept: "application/x-smartcampus-preview" },
    });
    const generation = response.headers.get("X-SmartCampus-Generation") ?? "";
    if (!generation || !/^[0-9a-f]+$/i.test(generation)) {
      throw new Error("Preview stream returned an invalid generation");
    }
    if (!response.body) throw new Error("Preview streaming is unavailable in this browser");

    bytes = new StreamBytes(response.body);
    while (!signal.aborted) {
      const header = await bytes.read(PREVIEW_HEADER_BYTES);
      if (
        PREVIEW_MAGIC.some((value, index) => header[index] !== value)
        || header[4] !== PREVIEW_VERSION
      ) {
        throw new Error("Preview stream returned an invalid frame header");
      }
      const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
      const sequence = u64(view, 8);
      const frameIndex = u64(view, 16);
      const capturedAtNs = view.getBigUint64(24, false);
      const publishedAtNs = view.getBigUint64(32, false);
      const sourceAgeNs = u64(view, 40);
      const jpegBytes = view.getUint32(48, false);
      if (!sequence || !capturedAtNs || !publishedAtNs || jpegBytes <= 0 || jpegBytes > MAX_PREVIEW_JPEG_BYTES) {
        throw new Error("Preview stream returned invalid frame metadata");
      }
      const jpeg = await bytes.read(jpegBytes);
      armDeadline();
      onFrame({
        jpeg,
        generation,
        sequence,
        frameIndex,
        capturedAtNs: String(capturedAtNs),
        publishedAtNs: String(publishedAtNs),
        sourceAgeMs: sourceAgeNs / 1_000_000,
      });
    }
  } catch (reason) {
    if (stalled) throw new Error("Preview stopped sending frames; reconnecting");
    if (!signal.aborted) throw reason;
  } finally {
    clearTimeout(deadline);
    signal.removeEventListener("abort", abort);
    connection.abort();
    bytes?.cancel();
  }
}

export async function streamCameraVideo(
  slot: "A" | "B",
  signal: AbortSignal,
  onPacket: (packet: VideoPacket) => void,
): Promise<void> {
  const connection = new AbortController();
  let bytes: StreamBytes | undefined;
  let stalled = false;
  let deadline: ReturnType<typeof setTimeout> | undefined;
  const abort = () => {
    connection.abort();
    bytes?.cancel();
  };
  const armDeadline = () => {
    clearTimeout(deadline);
    deadline = setTimeout(() => {
      stalled = true;
      abort();
    }, 5_000);
  };
  signal.addEventListener("abort", abort, { once: true });
  if (signal.aborted) abort();
  armDeadline();
  try {
    const response = await request(`/api/v1/stream/${slot}`, {
      signal: connection.signal,
      headers: { Accept: "application/x-smartcampus-video" },
    });
    const generation = response.headers.get("X-SmartCampus-Generation") ?? "";
    const codec = response.headers.get("X-SmartCampus-Codec") ?? "";
    if (!generation || !/^[0-9a-f]+$/i.test(generation)) {
      throw new Error("Camera stream returned an invalid generation");
    }
    if (!codec.startsWith("video/mp4")) {
      throw new Error("Camera stream returned an invalid codec");
    }
    if (!response.body) throw new Error("Camera streaming is unavailable in this browser");

    bytes = new StreamBytes(response.body);
    while (!signal.aborted) {
      const header = await bytes.read(VIDEO_HEADER_BYTES);
      if (
        VIDEO_MAGIC.some((value, index) => header[index] !== value)
        || header[4] !== VIDEO_VERSION
      ) {
        throw new Error("Camera stream returned an invalid packet header");
      }
      const kind = header[5];
      const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
      const sequence = u64(view, 8);
      const frameIndex = u64(view, 16);
      const capturedAtNs = view.getBigUint64(24, false);
      const sourceAgeNs = u64(view, 32);
      const frameCount = view.getUint32(40, false);
      const payloadBytes = view.getUint32(44, false);
      const validInit = kind === VIDEO_PACKET_INIT && sequence === 0 && frameCount === 0;
      const validFragment = (
        kind === VIDEO_PACKET_FRAGMENT
        && sequence > 0
        && capturedAtNs > 0n
        && frameCount > 0
      );
      if ((!validInit && !validFragment) || payloadBytes <= 0 || payloadBytes > MAX_VIDEO_PACKET_BYTES) {
        throw new Error("Camera stream returned invalid packet metadata");
      }
      const data = await bytes.read(payloadBytes);
      armDeadline();
      onPacket({
        kind: validInit ? "init" : "fragment",
        data,
        generation,
        codec,
        sequence,
        frameIndex,
        capturedAtNs: String(capturedAtNs),
        sourceAgeMs: sourceAgeNs / 1_000_000,
        frameCount,
      });
    }
  } catch (reason) {
    if (stalled) throw new Error("Camera stream stopped sending video; reconnecting");
    if (!signal.aborted) throw reason;
  } finally {
    clearTimeout(deadline);
    signal.removeEventListener("abort", abort);
    connection.abort();
    bytes?.cancel();
  }
}

function numberHeader(response: Response, name: string, fallback = 0): number {
  const value = Number(response.headers.get(name));
  return Number.isFinite(value) ? value : fallback;
}

async function blobDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error ?? new Error("Could not decode recording frame"));
    reader.onload = () => resolve(String(reader.result));
    reader.readAsDataURL(blob);
  });
}

async function recordingFrame(
  sessionId: string,
  slot: "A" | "B",
  atSeconds: number,
  overlays: RecordingOverlayOptions,
  signal: AbortSignal,
): Promise<RecordingFramePacket | null> {
  const query = new URLSearchParams({
    at: String(atSeconds),
    boxes: overlays.boxes ? "1" : "0",
    pose: overlays.pose ? "1" : "0",
    labels: overlays.labels ? "1" : "0",
  });
  try {
    const response = await request(
      `/api/v1/recordings/${encodeURIComponent(sessionId)}/frame/${slot}?${query}`,
      { headers: { Accept: "image/jpeg" }, signal },
    );
    return {
      dataUrl: await blobDataUrl(await response.blob()),
      atSeconds: numberHeader(response, "X-SmartCampus-At-Seconds", atSeconds),
      durationSeconds: numberHeader(response, "X-SmartCampus-Duration-Seconds"),
      sourceFps: numberHeader(response, "X-SmartCampus-Source-Fps"),
      width: numberHeader(response, "X-SmartCampus-Width"),
      height: numberHeader(response, "X-SmartCampus-Height"),
      trackCount: numberHeader(response, "X-SmartCampus-Track-Count"),
      sampleIndex: numberHeader(response, "X-SmartCampus-Sample-Index"),
      encodedAtSeconds: numberHeader(response, "X-SmartCampus-Encoded-At-Seconds"),
      cameraAtSeconds: response.headers.has("X-SmartCampus-Camera-At-Seconds")
        ? numberHeader(response, "X-SmartCampus-Camera-At-Seconds")
        : null,
      pairSkewMs: response.headers.has("X-SmartCampus-Pair-Skew-Ms")
        ? numberHeader(response, "X-SmartCampus-Pair-Skew-Ms")
        : null,
      timingQuality: response.headers.get("X-SmartCampus-Timing-Quality") ?? "",
    };
  } catch (error) {
    if (error instanceof HttpError && (error.status === 404 || error.status === 422)) return null;
    throw error;
  }
}

export async function recordingFramePair(
  sessionId: string,
  atSeconds: number,
  includeA: boolean,
  includeB: boolean,
  overlays: RecordingOverlayOptions,
  onFrame?: (slot: "A" | "B", frame: RecordingFramePacket | null) => void | Promise<void>,
  cancel?: AbortSignal,
): Promise<RecordingFramePairPacket> {
  const timeout = AbortSignal.timeout(10_000);
  const signal = cancel ? AbortSignal.any([timeout, cancel]) : timeout;
  const load = (slot: "A" | "B", included: boolean) => included
    ? recordingFrame(sessionId, slot, atSeconds, overlays, signal).then(async (frame) => {
        await onFrame?.(slot, frame);
        return frame;
      })
    : Promise.resolve(null);
  const [cameraA, cameraB] = await Promise.all([
    load("A", includeA),
    load("B", includeB),
  ]);
  const reference = cameraA ?? cameraB;
  if ((includeA || includeB) && !reference) {
    throw new Error("No recording frame is available at this moment");
  }
  return {
    cameraA,
    cameraB,
    atSeconds: reference?.atSeconds ?? atSeconds,
    durationSeconds: reference?.durationSeconds ?? 0,
    sampleIndex: reference?.sampleIndex ?? null,
  };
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
  return response.result ?? ({} as T);
}

export const serviceAction = (action: "start" | "stop" | "restart") =>
  apiPost<JsonObject>("/api/v1/service", { action });

export interface DisplayPowerState {
  mode: "auto" | "daytime" | "on" | "off";
  requested_on: boolean | null;
  on: boolean | null;
  idle_seconds: number;
  schedule?: { start: string; end: string; timezone: string };
}

export async function setDisplayPower(mode: DisplayPowerState["mode"]): Promise<DisplayPowerState> {
  const state = await apiPost<DisplayPowerState>("/api/v1/display", { mode });
  pendingGets.delete("/api/v1/display");
  return state;
}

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

export type FaceGalleryReviewAction =
  | "separate"
  | "link"
  | "split"
  | "cannot_link"
  | "allow_link"
  | "delete";

export const setFaceGalleryReviewAction = (
  action: FaceGalleryReviewAction,
  encounterId: string,
  otherEncounterId?: string,
  confirmedEncounterIds?: string[],
) => apiPost<JsonObject>("/api/v1/face-gallery/review/action", {
  action,
  encounter_id: encounterId,
  ...(otherEncounterId ? { other_encounter_id: otherEncounterId } : {}),
  ...(confirmedEncounterIds ? { confirmed_encounter_ids: confirmedEncounterIds } : {}),
});
