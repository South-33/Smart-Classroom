// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ViewerGate } from "./ViewerGate";

let element: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  element = document.createElement("div");
  document.body.append(element);
  root = createRoot(element);
});

afterEach(async () => {
  await act(async () => root.unmount());
  element.remove();
});

it("renders only a simple public code page before authentication", async () => {
  await act(async () => root.render(
    <ViewerGate loading={false} code="" error={null} working={false} onCodeChange={vi.fn()} onUnlock={vi.fn()} />,
  ));
  expect(element.querySelector("h1")?.textContent).toBe("Enter viewing code");
  expect(element.querySelector('input[type="password"]')?.getAttribute("inputmode")).toBe("numeric");
  expect(element.querySelector('input[type="password"]')?.getAttribute("maxlength")).toBe("4");
  expect(element.querySelector('button[type="submit"]')?.hasAttribute("disabled")).toBe(true);
  expect(element.querySelectorAll("video, .rail, .nav-tab")).toHaveLength(0);
});

it("enables entry after four digits and shows server errors", async () => {
  const submit = vi.fn((event: { preventDefault: () => void }) => event.preventDefault());
  await act(async () => root.render(
    <ViewerGate loading={false} code="6767" error="Too many attempts. Try again in five minutes." working={false} onCodeChange={vi.fn()} onUnlock={submit} />,
  ));
  const button = element.querySelector<HTMLButtonElement>('button[type="submit"]')!;
  expect(button.disabled).toBe(false);
  expect(element.querySelector('[role="alert"]')?.textContent).toContain("Too many attempts");
  await act(async () => button.click());
  expect(submit).toHaveBeenCalledOnce();
});

it("shows a safe connecting state before the server profile is known", async () => {
  await act(async () => root.render(
    <ViewerGate loading code="" error={null} working={false} onCodeChange={vi.fn()} onUnlock={vi.fn()} />,
  ));
  expect(element.querySelector('input[type="password"]')).toBeNull();
  expect(element.querySelector('[role="status"]')?.textContent).toContain("Checking");
});
