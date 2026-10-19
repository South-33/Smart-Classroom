// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

vi.mock("../api", () => ({ streamPreview: vi.fn() }));

import { streamPreview, type PreviewPacket } from "../api";
import { CameraPreview } from "./CameraPreview";

let host: HTMLDivElement;
let root: Root;
let pushFrame: ((packet: PreviewPacket) => void) | undefined;

function frame(sequence: number): PreviewPacket {
  return {
    jpeg: new Uint8Array(new ArrayBuffer(3)),
    generation: "abc",
    sequence,
    frameIndex: sequence,
    capturedAtNs: "1",
    publishedAtNs: "2",
    sourceAgeMs: 3,
  };
}

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  root = createRoot(host);
  pushFrame = undefined;
  let nextUrl = 0;
  vi.spyOn(URL, "createObjectURL").mockImplementation(() => `blob:preview-${++nextUrl}`);
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
  vi.mocked(streamPreview).mockReset().mockImplementation(async (_slot, signal, onFrame) => {
    pushFrame = onFrame;
    await new Promise<void>((resolve) => signal.addEventListener("abort", () => resolve(), { once: true }));
  });
});

afterEach(async () => {
  await act(async () => root.unmount());
  vi.restoreAllMocks();
});

it("presents live frames without putting every image URL into React state", async () => {
  await act(async () => root.render(<CameraPreview slot="A" active />));
  const image = host.querySelector("img")!;
  expect(image.hidden).toBe(true);

  await act(async () => pushFrame!(frame(1)));
  expect(image.hidden).toBe(false);
  expect(image.src).toContain("blob:preview-1");

  await act(async () => pushFrame!(frame(2)));
  expect(image.src).toContain("blob:preview-2");
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview-1");
});

it("releases the current object URL when the live preview stops", async () => {
  await act(async () => root.render(<CameraPreview slot="B" active />));
  await act(async () => pushFrame!(frame(1)));
  await act(async () => root.render(<CameraPreview slot="B" active={false} />));
  expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:preview-1");
  expect(host.querySelector("img")?.hidden).toBe(true);
});
