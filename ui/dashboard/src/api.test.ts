// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from "vitest";
import { apiGet, getLaunchConfig, setConnection, streamPreview } from "./api";

const jsonResponse = (payload: unknown, init: ResponseInit = {}) =>
  new Response(JSON.stringify(payload), {
    status: 200,
    headers: { "Content-Type": "application/json" },
    ...init,
  });

beforeEach(async () => {
  vi.restoreAllMocks();
  vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ ok: true }));
  window.localStorage.clear();
  await setConnection(window.location.origin, "");
  vi.restoreAllMocks();
});

it("uses the dashboard origin and persists only the access token", async () => {
  const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ ok: true }));
  expect(await getLaunchConfig()).toEqual({
    remoteUrl: window.location.origin,
    token: "",
  });
  await setConnection(window.location.origin, " secret ");
  expect(window.localStorage.getItem("smartcampus.remoteToken")).toBe("secret");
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
  expect(window.localStorage.getItem("smartcampus.remoteToken")).toBeNull();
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

it("parses fragmented binary preview frames from one streaming request", async () => {
  const bytes = new Uint8Array(55);
  bytes.set([0x53, 0x43, 0x4a, 0x46, 2], 0);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(8, 7n, false);
  view.setBigUint64(16, 42n, false);
  view.setBigUint64(24, 1_000_000_000n, false);
  view.setBigUint64(32, 1_000_500_000n, false);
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
  const objectUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:preview");
  const controller = new AbortController();
  const frames: Array<{ sequence: number; frameIndex: number; sourceAgeMs: number }> = [];

  await streamPreview("A", controller.signal, (packet) => {
    frames.push(packet);
    controller.abort();
  });

  expect(frames).toHaveLength(1);
  expect(frames[0]).toMatchObject({ sequence: 7, frameIndex: 42, sourceAgeMs: 12 });
  expect(objectUrl).toHaveBeenCalledTimes(1);
});
