import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import { MonthNavigator, formatDayValue } from "../components/MonthNavigator";
import { monthCells } from "../components/SiteCalendar";
import { siteDayValue } from "../lib/siteTime";

export type DateRange = { start: string; end: string };
const dayMs = 86400000;
const offset = (day: string, amount: number) => {
  const ms = Date.parse(day);
  return Number.isFinite(ms) ? new Date(ms + dayMs * amount).toISOString().slice(0, 10) : "";
};
const rangeDays = ({ start, end }: DateRange) => {
  const a = Date.parse(start), b = Date.parse(end);
  return Number.isFinite(a) && Number.isFinite(b) ? (b - a) / dayMs + 1 : 0;
};

function rangeError(range: DateRange, today: string) {
  if (!range.start || !range.end) return "Choose both dates.";
  if (range.start.length !== 10 || range.end.length !== 10) return "Enter a four-digit year.";
  if (range.end < range.start) return "End date precedes start date.";
  if (range.end > today) return "Choose today or earlier.";
  if (rangeDays(range) > 366) return "Choose up to 366 days.";
  return "";
}

export function CustomPeriod({ range, active, apply }: {
  range: DateRange; active: boolean; apply: (range: DateRange) => void;
}) {
  const [expanded, expand] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  function close() {
    expand(false);
    trigger.current?.focus({ preventScroll: true });
  }
  return <>
    <button className="custom-trigger" ref={trigger} aria-pressed={active} aria-expanded={expanded}
      aria-haspopup="dialog" onClick={() => expand(!expanded)}>
      Custom
    </button>
    {expanded && <RangeEditor initial={range} trigger={trigger} cancel={close}
      dismiss={() => expand(false)} apply={(dates) => { apply(dates); close(); }} />}
  </>;
}

const arrows = new Map([["ArrowLeft", -1], ["ArrowRight", 1], ["ArrowUp", -7], ["ArrowDown", 7]]);

function RangeEditor({ initial, trigger, apply, dismiss, cancel }: {
  initial: DateRange; trigger: RefObject<HTMLButtonElement | null>; apply: (range: DateRange) => void;
  dismiss: () => void; cancel: () => void;
}) {
  const [draft, setDraft] = useState(initial);
  const [field, setField] = useState<keyof DateRange>("start");
  const [month, setMonth] = useState(initial.start.slice(0, 7));
  const [cursor, setCursor] = useState(initial.start);
  const [preview, setPreview] = useState("");
  const panel = useRef<HTMLFormElement>(null);
  const grid = useRef<HTMLDivElement>(null);
  const moveFocus = useRef(false);
  const dismissRef = useRef(dismiss);
  dismissRef.current = dismiss;
  const today = siteDayValue();
  const error = rangeError(draft, today);
  const days = rangeDays(draft);
  const end = field === "end" && preview >= draft.start && draft.start ? preview : draft.end;
  const previewDays = rangeDays({ start: draft.start, end });
  const target = cursor.startsWith(month) ? cursor : month + "-01";

  useLayoutEffect(() => {
    panel.current?.focus({ preventScroll: true });
  }, []);
  useLayoutEffect(() => {
    function outside(event: Event) {
      const node = event.target as Node;
      if (!trigger.current?.contains(node) && !panel.current?.contains(node)) dismissRef.current();
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [trigger]);
  useLayoutEffect(() => {
    if (!moveFocus.current) return;
    moveFocus.current = false;
    grid.current?.querySelector<HTMLButtonElement>('[tabindex="0"]')?.focus({ preventScroll: true });
  }, [target]);

  function point(day: string) {
    if (day.length !== 10 || day < "0001-01-01" || day > today) return;
    setMonth(day.slice(0, 7));
    setCursor(day);
  }
  function choose(day: string) {
    setPreview("");
    point(day);
    if (field === "start" || !draft.start || day < draft.start) {
      setDraft({ start: day, end: day > draft.end ? day : draft.end });
      setField("end");
    } else {
      setDraft({ ...draft, end: day });
      setField("start");
    }
  }
  return (
    <form ref={panel} className="range-editor" role="dialog" aria-label="Custom date range" tabIndex={-1}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.stopPropagation();
          event.preventDefault();
          cancel();
        }
      }}
      onSubmit={(event) => {
        event.preventDefault();
        if (!error) apply(draft);
      }}>
      <div className="range-presets">
        {[7, 30, 90].map((n) => (
          <button key={n} type="button" aria-pressed={draft.end === today && days === n}
            onClick={() => {
              setDraft({ start: offset(today, 1 - n), end: today });
              point(today);
              setField("start");
            }}>Last {n} days</button>
        ))}
      </div>
      <div className="range-fields">
        {(["start", "end"] as const).map((part) => (
          <label key={part} data-active={field === part}>
            {part === "start" ? "From" : "To"}
            <input type="date" max={today} required value={draft[part]}
              onFocus={() => { setField(part); point(draft[part]); }}
              onChange={(event) => {
                const day = event.target.value;
                setDraft({ ...draft, [part]: day });
                point(day);
              }} />
          </label>
        ))}
      </div>
      <MonthNavigator value={month} onChange={setMonth} />
      <div className="range-grid" ref={grid} onPointerLeave={() => setPreview("")}
        onKeyDown={(event) => {
          const amount = arrows.get(event.key);
          if (!amount) return;
          event.preventDefault();
          const next = offset(target, amount);
          if (next > today || next < "0001-01-01") return;
          setPreview("");
          moveFocus.current = true;
          point(next);
        }}>
        {["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"].map((day) => <span key={day}>{day}</span>)}
        {monthCells(month).map(({ day, date }, i) => day ?
          <button key={day} type="button" aria-label={formatDayValue(day)} disabled={day > today}
            tabIndex={day === target ? 0 : -1} aria-current={day === today ? "date" : undefined}
            aria-pressed={!!draft.start && day >= draft.start && day <= draft.end}
            data-between={!!draft.start && day > draft.start && day < end}
            data-edge={day === draft.start || day === end}
            onPointerEnter={() => setPreview(day <= today ? day : "")}
            onClick={() => choose(day)}>{date}</button> : <i key={i} />)}
      </div>
      <div className="range-actions">
        {error ? <span role="alert">{error}</span> : <span aria-live="polite">{previewDays} {previewDays === 1 ? "day" : "days"}</span>}
        <button type="button" onClick={cancel}>Cancel</button>
        <button type="submit" disabled={!!error}>Apply</button>
      </div>
    </form>
  );
}
