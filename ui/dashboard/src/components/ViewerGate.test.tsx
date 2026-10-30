// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ViewerGate } from "./ViewerGate";

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
});

it("shows only four hard-edged PIN boxes, without visible branding, buttons, or dashboard code", async () => {
  await act(async () => root.render(
    <ViewerGate loading={false} code="" error={null} working={false} onCodeChange={vi.fn()} onUnlock={vi.fn()} />,
  ));
  expect(host.querySelectorAll(".viewer-pin-cell")).toHaveLength(4);
  expect(host.querySelectorAll("video, .rail, .nav-tab, button, h1, h2, img")).toHaveLength(0);
  expect(host.querySelector(".viewer-visually-hidden")?.textContent).toBe("4-digit viewing code");
  expect(host.querySelector(".viewer-pin")?.textContent?.trim()).toBe("");
  const input = host.querySelector<HTMLInputElement>('input[type="password"]')!;
  expect(input.getAttribute("inputmode")).toBe("numeric");
  expect(input.getAttribute("maxlength")).toBe("4");
  expect(input.getAttribute("pattern")).toBe("[0-9]{4}");
  expect(document.activeElement).toBe(input);
});

it("submits once automatically at four digits, not on each subsequent render", async () => {
  const submit = vi.fn((event: { preventDefault: () => void }) => event.preventDefault());
  const render = (code: string, working = false, error: string | null = null) => (
    <ViewerGate loading={false} code={code} error={error} working={working} onCodeChange={vi.fn()} onUnlock={submit} />
  );
  await act(async () => root.render(render("676")));
  expect(submit).not.toHaveBeenCalled();
  await act(async () => root.render(render("6767")));
  expect(submit).toHaveBeenCalledOnce();
  await act(async () => root.render(render("6767", true)));
  await act(async () => root.render(render("6767")));
  expect(submit).toHaveBeenCalledOnce();
  await act(async () => root.render(render("", false, "Incorrect PIN")));
  expect(host.querySelector('[role="alert"]')?.textContent).toBe("Incorrect PIN");
  await act(async () => root.render(render("1234")));
  expect(submit).toHaveBeenCalledTimes(2);
});

it("keeps the PIN input accessible and disabled until the server profile is ready", async () => {
  await act(async () => root.render(
    <ViewerGate loading code="" error={null} working={false} onCodeChange={vi.fn()} onUnlock={vi.fn()} />,
  ));
  expect(host.querySelector('input')?.hasAttribute("disabled")).toBe(true);
  expect(host.querySelector('[role="status"]')?.textContent).toContain("Connecting");
  await act(async () => root.render(
    <ViewerGate loading={false} code="" error={null} working={false} onCodeChange={vi.fn()} onUnlock={vi.fn()} />,
  ));
  expect(document.activeElement).toBe(host.querySelector('input'));
});
