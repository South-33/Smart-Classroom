import { beforeEach, expect, it, vi } from "vitest";
vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
import { invoke } from "@tauri-apps/api/core";
import { apiGet, setConnection } from "./api";

beforeEach(() => vi.mocked(invoke).mockReset());

it("shares concurrent reads but fetches fresh data after completion", async () => {
  let resolve!: (data: unknown) => void;
  vi.mocked(invoke).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
  const a = apiGet("/catalog");
  const b = apiGet("/catalog");
  expect(invoke).toHaveBeenCalledTimes(1);
  resolve({ revision: "one" });
  expect(await a).toEqual(await b);
  vi.mocked(invoke).mockResolvedValueOnce({ revision: "two" });
  expect(await apiGet("/catalog")).toEqual({ revision: "two" });
});

it("retries failed requests and never shares a request across devices", async () => {
  vi.mocked(invoke).mockRejectedValueOnce(new Error("Offline"));
  await expect(apiGet("/status")).rejects.toThrow("Offline");
  let resolve!: (data: unknown) => void;
  vi.mocked(invoke).mockReturnValueOnce(new Promise((done) => { resolve = done; }));
  const oldDevice = apiGet("/status");
  vi.mocked(invoke).mockResolvedValueOnce({ remoteUrl: "new", token: "" });
  await setConnection("new", "");
  vi.mocked(invoke).mockResolvedValueOnce({ device: "new" });
  expect(await apiGet("/status")).toEqual({ device: "new" });
  resolve({ device: "old" });
  expect(await oldDevice).toEqual({ device: "old" });
});
