import { useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { siteDayValue } from "../src/lib/siteTime";
import type { Moment } from "./Attendance";
import { clock, Icon } from "./common";

const minute = 60000;
const spans = [
  ["Day", 0],
  ["1 hr", 60],
  ["10 min", 10],
] as const;
type Bounds = { start: number; end: number; position: number };

export function timeWindow({ start, end, position }: Bounds, minutes: number, live: boolean, previous?: number) {
  const width = Math.min(end - start, minutes * minute || Infinity);
  const anchored = previous != null && previous >= start && position >= previous && position < previous + width;
  const anchor = live ? end - width : anchored ? previous : position - width / 2;
  const left = Math.max(start, Math.min(end - width, anchor));
  return { left, width };
}

function tickTimes(left: number, width: number, pixels: number) {
  const maxLabels = Math.max(2, Math.floor(pixels / 145));
  const ticks = [1 / 60, 1 / 12, 1 / 6, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 180, 240, 360, 720];
  const step = (ticks.find((t) => t * minute * maxLabels >= width) ?? 720) * minute;
  const result = [];
  for (let ms = Math.ceil(left / step) * step; ms < left + width; ms += step) {
    const x = (ms - left) / width;
    if (Math.min(x, 1 - x) * pixels < 70) continue;
    result.push({ x, label: clock.format(ms).slice(0, step < minute ? 8 : 5) });
  }
  return result;
}

interface Player {
  live: boolean;
  browse: () => void;
  onDay: (date: string) => void;
  activity?: Moment[];
  open: (m: Moment) => void;
}

// Keep each target wide enough to hit. Dense groups open at their first crossing.
export function markers(activity: Moment[], left: number, width: number, pixels: number) {
  const groups: { x: number; first: Moment; count: number }[] = [];
  for (const event of activity) {
    const x = (event.at * 1000 - left) / width;
    if (!(x >= 0 && x <= 1)) continue;
    const last = groups.at(-1);
    if (last && (x - last.x) * pixels < 24) last.count++;
    else groups.push({ x, first: event, count: 1 });
  }
  return groups;
}

// Keep seeking, playback, coverage and event markers on the original player.
// Its accessible slider publishes the day bounds and the displayed frame time.
export function Timeline({ host, ...player }: { host: HTMLElement | null } & Player) {
  const [slider, attach] = useState<HTMLElement | null>(null);
  useLayoutEffect(() => {
    if (!host) return;
    const find = () => attach(host.querySelector('[role="slider"]'));
    find();
    const observer = new MutationObserver(find);
    observer.observe(host, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [host]);
  if (!slider?.parentElement) return null;
  return createPortal(<Scale slider={slider} {...player} />, slider.parentElement);
}

function Scale({ slider, live, activity, open, onDay, browse }: { slider: HTMLElement } & Player) {
  const read = () => ({
    start: Number(slider.getAttribute("aria-valuemin")),
    end: Number(slider.getAttribute("aria-valuemax")),
    position: Number(slider.getAttribute("aria-valuenow")),
  });
  const [bounds, set] = useState(read);
  const [pixels, measure] = useState(slider.parentElement!.clientWidth);
  const [minutes, zoom] = useState(0);
  const [pointer, hover] = useState<number>();
  const [drag, dragging] = useState(false);
  const previous = useRef<number | undefined>(undefined);
  const lastScale = useRef(minutes);
  const { left, width } = timeWindow(bounds, minutes, live, previous.current);
  const duration = bounds.end - bounds.start;
  const rail = slider.parentElement!;

  useLayoutEffect(() => {
    onDay(siteDayValue(new Date(bounds.start)));
  }, [bounds.start, onDay]);
  useLayoutEffect(() => {
    const buttons = rail.querySelectorAll<HTMLButtonElement>(".tl-btn");
    const speed = rail.querySelector<HTMLButtonElement>(".tl-speed");
    if (speed) speed.title = "Change playback speed";
    for (const button of buttons) button.title = button.getAttribute("aria-label") ?? "";
    if (buttons[2]) buttons[2].disabled = live;
  }, [rail, live, bounds.position]);
  useLayoutEffect(() => {
    const readPosition = new MutationObserver(() => set(read()));
    readPosition.observe(slider, {
      attributes: true,
      attributeFilter: ["aria-valuemin", "aria-valuemax", "aria-valuenow"],
    });
    const resize = new ResizeObserver(() => measure(rail.clientWidth));
    resize.observe(rail);
    const move = (e: PointerEvent) => {
      const rect = rail.getBoundingClientRect();
      hover(Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)));
    };
    const startDrag = (e: PointerEvent) => {
      move(e);
      dragging(true);
    };
    const stop = () => {
      hover(undefined);
      dragging(false);
    };
    const leave = (e: PointerEvent) => {
      if (!e.buttons) stop();
    };
    slider.addEventListener("pointermove", move);
    slider.addEventListener("pointerdown", startDrag);
    slider.addEventListener("pointerleave", leave);
    slider.addEventListener("pointercancel", stop);
    slider.addEventListener("pointerup", stop);
    return () => {
      readPosition.disconnect();
      resize.disconnect();
      slider.removeEventListener("pointermove", move);
      slider.removeEventListener("pointerdown", startDrag);
      slider.removeEventListener("pointerleave", leave);
      slider.removeEventListener("pointercancel", stop);
      slider.removeEventListener("pointerup", stop);
    };
  }, [rail, slider]);

  useLayoutEffect(() => {
    if (width <= 0) return;
    if (!drag) previous.current = left;
    const old = { width: slider.style.width, marginLeft: slider.style.marginLeft };
    const next = {
      width: (duration / width) * 100 + "%",
      marginLeft: ((bounds.start - left) / width) * 100 + "%",
    };
    Object.assign(slider.style, next);
    if (lastScale.current !== minutes && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      slider.animate([old, next], { duration: 320, easing: "cubic-bezier(.22,.82,.2,1)" });
    }
    lastScale.current = minutes;
  }, [slider, left, width, bounds.start, duration, drag, minutes]);

  useLayoutEffect(
    () => () => {
      slider.style.removeProperty("width");
      slider.style.removeProperty("margin-left");
    },
    [slider],
  );

  if (!(width > 0)) return null;
  const preview = pointer == null ? null : Math.min(bounds.end - 1, left + pointer * width);
  const x = (pointer ?? 0) * pixels;
  const offset = x - Math.max(0, Math.min(x - 42, pixels - 84));
  // Loaded recording pages only cover part of the day. Use the daily crossing index for the entire ruler.
  const clusters = markers(activity ?? [], left, width, pixels);
  const dateBar = rail.querySelector(".tl-day");
  const before = activity?.filter((m) => m.at * 1000 < bounds.position - 500).at(-1);
  const after = activity?.find((m) => m.at * 1000 > bounds.position + 500);
  return (
    <>
      <div className="crossings">
        {clusters.map(({ x, first, count }) => {
          const title =
            (count === 1 ? (first.direction === "exit" ? "Exit" : "Entry") : count + " crossings") +
            " · " +
            clock.format(first.at * 1000);
          return (
            <button
              key={first.at}
              aria-label={"Play " + title}
              onClick={() => open(first)}
              style={{ left: x * 100 + "%", height: Math.min(96, 50 + Math.log2(count) * 13) + "%" }}
            >
              <i data-direction={first.direction} />
              <span
                style={{
                  transform:
                    "translateX(-" + Math.min(pixels * x, Math.max(85, pixels * x - pixels + 170)) + "px)",
                }}
              >
                {title}
              </span>
            </button>
          );
        })}
      </div>
      <div className="span-picker" role="group" aria-label="Timeline scale">
        {spans.map(([name, value]) => (
          <button
            key={name}
            aria-pressed={minutes === value}
            onClick={() => {
              previous.current = undefined;
              zoom(value);
            }}
          >
            {name}
          </button>
        ))}
      </div>
      <div className="ruler" key={minutes} aria-hidden="true">
        <span>{clock.format(left).slice(0, 5)}</span>
        {tickTimes(left, width, pixels).map((t) => (
          <span key={t.label} style={{ left: t.x * 100 + "%" }}>
            {t.label}
          </span>
        ))}
        <span>{clock.format(left + width - 1).slice(0, 5)}</span>
      </div>
      {dateBar &&
        createPortal(
          <>
            <button
              className="archive-open"
              aria-label="Browse recordings"
              title="Browse recordings by date"
              onClick={browse}
            >
              <Icon name="calendar" size={18} />
            </button>
            {!live && <time>{clock.format(drag && preview != null ? preview : bounds.position)}</time>}
          </>,
          dateBar,
        )}
      <div className="play-clock">
        {activity?.length ? (
          <button
            disabled={!before}
            aria-label="Previous crossing"
            title="Previous crossing"
            onClick={() => before && open(before)}
          >
            <Icon name="previous" />
          </button>
        ) : null}
        <time hidden={live}>{clock.format(drag && preview != null ? preview : bounds.position)}</time>
        {activity?.length ? (
          <button
            disabled={!after}
            aria-label="Next crossing"
            title="Next crossing"
            onClick={() => after && open(after)}
          >
            <Icon name="next" />
          </button>
        ) : null}
      </div>
      {pointer != null && preview != null && (
        <div className="probe" style={{ left: pointer * 100 + "%" }}>
          <b style={{ transform: "translateX(-" + offset + "px)" }}>{clock.format(preview)}</b>
        </div>
      )}
    </>
  );
}
