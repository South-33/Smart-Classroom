// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { Picker } from "./Controls";

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
});

it("opens the prototype popover and commits the selected value", async () => {
  const onChange = vi.fn();
  await act(async () => root.render(
    <Picker
      value="b"
      ariaLabel="Example"
      options={[
        { value: "a", label: "Alpha" },
        { value: "b", label: "Beta" },
      ]}
      onChange={onChange}
    />,
  ));

  const trigger = host.querySelector<HTMLButtonElement>(".pick")!;
  await act(async () => trigger.click());
  const popover = document.body.querySelector<HTMLDivElement>(".popover.is-open")!;
  expect(popover).not.toBeNull();
  expect(popover.querySelector('[aria-selected="true"]')?.textContent).toContain("Beta");

  await act(async () => popover.querySelectorAll<HTMLButtonElement>(".opt")[0].click());
  expect(onChange).toHaveBeenCalledWith("a");
  expect(trigger.getAttribute("aria-expanded")).toBe("false");
});

it("opens from the keyboard and returns focus on escape", async () => {
  await act(async () => root.render(
    <Picker
      value="a"
      ariaLabel="Example"
      options={[{ value: "a", label: "Alpha" }, { value: "b", label: "Beta" }]}
      onChange={() => undefined}
    />,
  ));
  const trigger = host.querySelector<HTMLButtonElement>(".pick")!;
  trigger.focus();
  await act(async () => trigger.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true })));
  const popover = document.body.querySelector<HTMLDivElement>(".popover.is-open")!;
  expect(popover).not.toBeNull();
  await act(async () => popover.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true })));
  expect(document.activeElement).toBe(trigger);
  expect(trigger.getAttribute("aria-expanded")).toBe("false");
});
