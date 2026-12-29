// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
  apiGet,
  getLaunchConfig,
  recordingFramePair,
  setConnection,
  unlockSharedViewer,
  streamCameraVideo,
  streamPreview,
  type VideoPacket,
} from "./api";

const jsonResponse = (payload: unknown, init: ResponseInit = {}) =>
  new Response(JSON.stringify(payload), {
    status: 200,
    headers: { "Content-Type": "application/json" },
    ...init,
  });

beforeEach(async () => {
  vi.restoreAllMocks();
  vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ ok: true }));
  window.sessionStorage.clear();
  await setConnection(window.location.origin, "");
  vi.restoreAllMocks();
});

afterEach(() => vi.useRealTimers());

it("uses the dashboard origin and keeps the access token only for this browser session", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ ok: true }));
  expect(await getLaunchConfig()).toEqual({
    remoteUrl: window.location.origin,
    token: "",
  });
  await setConnection(window.location.origin, " secret ");
  expect(window.sessionStorage.getItem("smartcampus.remoteToken")).toBe("secret");
  expect(window.localStorage.getItem("smartcampus.remoteToken")).toBeNull();
  expect((await getLaunchConfig()).token).toBe("secret");
  expect(fetchMock).toHaveBeenCalledWith("/api/v1/ping", expect.any(Object));
});

it("does not turn the browser dashboard into a cross-origin remote client", async () => {
  await expect(setConnection("http://other-jetson:8765", "")).rejects.toThrow(
    "Open the dashboard from the Jetson",
  );
});

it("does not persist a rejected access token", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    jsonResponse({ error: "unauthorized" }, { status: 401 }),
  );
  await expect(setConnection(window.location.origin, "wrong")).rejects.toThrow("unauthorized");
  expect(window.sessionStorage.getItem("smartcampus.remoteToken")).toBeNull();
});

it("exchanges a shared viewing code through a same-origin POST, not a URL or storage", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ ok: true }));
  await unlockSharedViewer("  high-entropy-viewer-code  ");
  expect(fetchMock).toHaveBeenCalledWith("/api/v1/share/unlock", {
    method: "POST",
    credentials: "same-origin",
    cache: "no-store",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code: "high-entropy-viewer-code" }),
  });
  expect(window.sessionStorage.getItem("smartcampus.remoteToken")).toBeNull();
  expect(window.localStorage.getItem("smartcampus.remoteToken")).toBeNull();
  fetchMock.mockResolvedValue(jsonResponse({ error: "invalid viewing code" }, { status: 401 }));
  await expect(unlockSharedViewer("6767")).rejects.toThrow("Viewing code is invalid");
});

it("shares concurrent reads but fetches fresh data after completion", async () => {
  let resolve!: (data: Response) => void;
  const fetchMock = vi.spyOn(globalThis, "fetch")
    .mockReturnValueOnce(new Promise((done) => { resolve = done; }))
    .mockResolvedValueOnce(jsonResponse({ revision: "two" }));

  const a = apiGet("/api/v1/catalog");
  const b = apiGet("/api/v1/catalog");
  expect(fetchMock).toHaveBeenCalledTimes(1);
  resolve(jsonResponse({ revision: "one" }));
  expect(await a).toEqual(await b);
  expect(await apiGet("/api/v1/catalog")).toEqual({ revision: "two" });
});

it("retries failed requests after the in-flight request is cleared", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch")
    .mockRejectedValueOnce(new Error("Offline"))
    .mockResolvedValueOnce(jsonResponse({ state: "running" }));

  await expect(apiGet("/api/v1/status")).rejects.toThrow("Offline");
  expect(await apiGet("/api/v1/status")).toEqual({ state: "running" });
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it("releases a stalled status request so polling can recover", async () => {
  vi.useFakeTimers();
  // Node's native timeout uses its own clock rather than Vitest's fake timers.
  vi.spyOn(AbortSignal, "timeout").mockImplementation((ms) => {
    const controller = new AbortController();
    setTimeout(() => controller.abort(new DOMException("Timed out", "TimeoutError")), ms);
    return controller.signal;
  });
  const fetchMock = vi.spyOn(globalThis, "fetch")
    .mockImplementationOnce((_url, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(init.signal!.reason));
    }))
    .mockResolvedValueOnce(jsonResponse({ state: "running" }));
  const assertion = expect(apiGet("/api/v1/status")).rejects.toThrow();
  await vi.advanceTimersByTimeAsync(10_000);
  await assertion;
  expect(await apiGet("/api/v1/status")).toEqual({ state: "running" });
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it("times out a stalled saved-frame request instead of blocking playback", async () => {
  vi.useFakeTimers();
  vi.spyOn(AbortSignal, "timeout").mockImplementation((ms) => {
    const controller = new AbortController();
    setTimeout(() => controller.abort(new DOMException("Timed out", "TimeoutError")), ms);
    return controller.signal;
  });
  const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => {
    if (!init?.signal) return Promise.reject(new Error("Saved-frame request has no deadline"));
    return new Promise((_resolve, reject) => {
      init.signal!.addEventListener("abort", () => reject(init.signal!.reason));
    });
  });

  const pending = recordingFramePair("session", 5, true, false, {
    boxes: false, pose: false, labels: false,
  });
  const result = expect(pending).rejects.toMatchObject({ name: "TimeoutError" });
  await vi.advanceTimersByTimeAsync(10_000);
  await result;
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("reports missing footage instead of treating an empty camera pair as played", async () => {
  vi.spyOn(globalThis, "fetch").mockResolvedValue(
    jsonResponse({ error: "recording not available" }, { status: 404 }),
  );
  await expect(recordingFramePair("removed-session", 3, true, true, {
    boxes: false, pose: false, labels: false,
  })).rejects.toThrow("No recording frame is available");
});

it("still displays retained footage when only one camera frame is missing", async () => {
  // A missing timing header should preserve the requested offset, not jump to zero.
  const available = new Response(null);
  vi.spyOn(available, "blob").mockResolvedValue(
    new Blob([new Uint8Array([0xff, 0xd8, 0xff])], { type: "image/jpeg" }),
  );
  vi.spyOn(globalThis, "fetch").mockImplementation((path) => Promise.resolve(
    String(path).includes("/frame/A?")
      ? jsonResponse({ error: "camera unavailable" }, { status: 404 })
      : available,
  ));
  const packet = await recordingFramePair("session", 3, true, true, {
    boxes: false, pose: false, labels: false,
  });
  expect(packet.cameraA).toBeNull();
  expect(packet.cameraB?.atSeconds).toBe(3);
  expect(packet.cameraB?.dataUrl).toMatch(/^data:image\/jpeg;base64,/);
});

it("reports the first saved camera frame before the pair finishes", async () => {
  const frameResponse = () => {
    const response = new Response(null, {
      headers: { "X-SmartCampus-At-Seconds": "3" },
    });
    vi.spyOn(response, "blob").mockResolvedValue(
      new Blob([new Uint8Array([0xff, 0xd8, 0xff])], { type: "image/jpeg" }),
    );
    return response;
  };
  let resolveB!: (response: Response) => void;
  vi.spyOn(globalThis, "fetch").mockImplementation((path) => (
    String(path).includes("/frame/A?")
      ? Promise.resolve(frameResponse())
      : new Promise((resolve) => { resolveB = resolve; })
  ));
  const seen: string[] = [];
  let settled = false;
  const pair = recordingFramePair(
    "session",
    3,
    true,
    true,
    { boxes: false, pose: false, labels: false },
    (slot, frame) => { if (frame) seen.push(slot); },
  ).finally(() => { settled = true; });

  await vi.waitFor(() => expect(seen).toEqual(["A"]));
  expect(settled).toBe(false);
  resolveB(frameResponse());
  await pair;
  expect(seen).toEqual(["A", "B"]);
});

it("parses fragmented binary preview frames from one streaming request", async () => {
  const bytes = new Uint8Array(55);
  bytes.set([0x53, 0x43, 0x4a, 0x46, 2], 0);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(8, 7n, false);
  view.setBigUint64(16, 42n, false);
  view.setBigUint64(24, 9_007_199_254_740_993n, false);
  view.setBigUint64(32, 9_007_199_255_240_993n, false);
  view.setBigUint64(40, 12_000_000n, false);
  view.setUint32(48, 3, false);
  bytes.set([0xff, 0xd8, 0xff], 52);

  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(bytes.subarray(0, 9));
      controller.enqueue(bytes.subarray(9, 53));
      controller.enqueue(bytes.subarray(53));
      controller.close();
    },
  });
  vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(body, {
    status: 200,
    headers: { "X-SmartCampus-Generation": "abcdef" },
  }));
  const controller = new AbortController();
  const frames: Array<{ sequence: number; frameIndex: number; sourceAgeMs: number; jpeg: Uint8Array }> = [];

  await streamPreview("TERMINAL", controller.signal, (packet) => {
    frames.push(packet);
    controller.abort();
  });

  expect(frames).toHaveLength(1);
  expect(frames[0]).toMatchObject({
    sequence: 7, frameIndex: 42, sourceAgeMs: 12,
    capturedAtNs: "9007199254740993", publishedAtNs: "9007199255240993",
  });
  expect(Array.from(frames[0]!.jpeg)).toEqual([0xff, 0xd8, 0xff]);
});

it("parses camera video init and fragment packets from one streaming request", async () => {
  const init = new Uint8Array(52);
  init.set([0x53, 0x43, 0x56, 0x46, 1, 0], 0);
  new DataView(init.buffer).setUint32(44, 4, false);
  init.set([0x66, 0x74, 0x79, 0x70], 48);

  const fragment = new Uint8Array(51);
  fragment.set([0x53, 0x43, 0x56, 0x46, 1, 1], 0);
  const view = new DataView(fragment.buffer);
  view.setBigUint64(8, 7n, false);
  view.setBigUint64(16, 42n, false);
  view.setBigUint64(24, 9_007_199_254_740_993n, false);
  view.setBigUint64(32, 12_000_000n, false);
  view.setUint32(40, 15, false);
  view.setUint32(44, 3, false);
  fragment.set([0x01, 0x02, 0x03], 48);

  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(init.subarray(0, 11));
      controller.enqueue(init.subarray(11));
      controller.enqueue(fragment.subarray(0, 47));
      controller.enqueue(fragment.subarray(47));
      controller.close();
    },
  });
  vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(body, {
    status: 200,
    headers: {
      "X-SmartCampus-Generation": "abcdef",
      "X-SmartCampus-Codec": 'video/mp4; codecs="avc1.42C01E"',
    },
  }));
  const controller = new AbortController();
  const packets: VideoPacket[] = [];

  await streamCameraVideo("A", controller.signal, (packet) => {
    packets.push(packet);
    if (packet.kind === "fragment") controller.abort();
  });

  expect(packets).toHaveLength(2);
  expect(packets[0]).toMatchObject({ kind: "init", sequence: 0, frameCount: 0 });
  expect(Array.from(packets[0]!.data)).toEqual([0x66, 0x74, 0x79, 0x70]);
  expect(packets[1]).toMatchObject({
    kind: "fragment",
    sequence: 7,
    frameIndex: 42,
    capturedAtNs: "9007199254740993",
    sourceAgeMs: 12,
    frameCount: 15,
  });
  expect(Array.from(packets[1]!.data)).toEqual([0x01, 0x02, 0x03]);
});

it("cancels a stalled partial frame without aborting the viewer", async () => {
  vi.useFakeTimers();
  const cancelled = vi.fn();
  const body = new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(new Uint8Array([0x53])); },
    cancel: cancelled,
  });
  vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(body, {
    headers: { "X-SmartCampus-Generation": "abcdef" },
  }));
  const viewer = new AbortController();
  const result = streamPreview("TERMINAL", viewer.signal, vi.fn());
  const assertion = expect(result).rejects.toThrow("Preview stopped sending frames");
  await vi.advanceTimersByTimeAsync(5_000);
  await assertion;
  expect(cancelled).toHaveBeenCalled();
  expect(viewer.signal.aborted).toBe(false);
});

it("bounds the initial connection without cancelling the viewer", async () => {
  vi.useFakeTimers();
  vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => new Promise((_resolve, reject) => {
    init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
  }));
  const viewer = new AbortController();
  const assertion = expect(streamPreview("TERMINAL", viewer.signal, vi.fn()))
    .rejects.toThrow("Preview stopped sending frames");
  await vi.advanceTimersByTimeAsync(5_000);
  await assertion;
  expect(viewer.signal.aborted).toBe(false);
});

it("keeps a healthy stream open beyond the inactivity deadline", async () => {
  vi.useFakeTimers();
  const bytes = new Uint8Array(55);
  bytes.set([0x53, 0x43, 0x4a, 0x46, 2]);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(8, 1n);
  view.setBigUint64(24, 1n);
  view.setBigUint64(32, 1n);
  view.setUint32(48, 3);
  let source!: ReadableStreamDefaultController<Uint8Array>;
  vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(new ReadableStream<Uint8Array>({
    start(controller) { source = controller; },
  }), { headers: { "X-SmartCampus-Generation": "abcdef" } }));
  const viewer = new AbortController();
  const frames = vi.fn();
  const result = streamPreview("TERMINAL", viewer.signal, frames);
  for (let i = 0; i < 3; i++) {
    await vi.advanceTimersByTimeAsync(4_000);
    source.enqueue(bytes);
    await vi.advanceTimersByTimeAsync(0);
  }
  expect(frames).toHaveBeenCalledTimes(3);
  viewer.abort();
  await result;
});
