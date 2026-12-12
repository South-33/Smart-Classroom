import { useState } from "react";
import { formatDayValue } from "../components/MonthNavigator";
import { siteDayStartMs, siteDayValue } from "../lib/siteTime";
import { clock, Icon } from "../common";
import type { Moment } from "./Attendance";

const pad = (n: number) => String(n).padStart(2, "0");
export function footageTime(date: string, value: string) {
  const start = siteDayStartMs(date);
  if (start == null || !/^([01]\d|2[0-3]):[0-5]\d:[0-5]\d$/.test(value)) return;
  const [h, m, s] = value.split(":").map(Number);
  return start / 1000 + h * 3600 + m * 60 + s;
}

export function FindFootage({
  date,
  shared = false,
  activity,
  open,
}: {
  date: string;
  shared?: boolean;
  activity?: Moment[];
  open: (m: Moment) => Promise<void>;
}) {
  const now = Date.now();
  const today = date === siteDayValue();
  const [time, setTime] = useState(() => (today ? clock.format(now - 60000) : "08:00:00"));
  const [busy, seek] = useState(false);
  const [hover, highlight] = useState<number>();
  const at = footageTime(date, time);
  const hours = Array.from({ length: 24 }, () => [] as Moment[]);
  const unknown = shared && activity == null;
  const start = siteDayStartMs(date)!;
  for (const m of activity ?? []) hours[Math.floor((m.at * 1000 - start) / 3600000)]?.push(m);
  const max = Math.max(1, ...hours.map((h) => h.length));
  async function jump(m: Moment) {
    if (busy) return;
    seek(true);
    try {
      await open(m);
    } finally {
      seek(false);
    }
  }
  return (
    <section className="finder">
      <header>
        <Icon name="calendar" />
        {formatDayValue(date)}
      </header>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (at && at * 1000 <= Date.now()) void jump({ at });
        }}
      >
        <input
          type="time"
          aria-label="Recording time"
          step="1"
          value={time}
          required
          onChange={(e) => setTime(e.target.value.length === 5 ? e.target.value + ":00" : e.target.value)}
        />
        <button
          aria-label="Open footage at selected time"
          title="Open footage at selected time"
          disabled={busy || !at || at * 1000 > now}
        >
          <Icon name="play" size={20} />
        </button>
      </form>
      <div className="hour-label">
        <span>{hover == null ? "Crossings" : pad(hover) + ":00 – " + pad(hover) + ":59"}</span>
        <b>{unknown ? "Unavailable" : hover == null ? (activity?.length ?? "—") : hours[hover].length}</b>
      </div>
      <div className="hour-scale">
        {hours.map((h, i) => (
          <button
            key={i}
            type="button"
            disabled={busy || start + i * 3600000 > now}
            aria-label={pad(i) + ":00, " + (unknown ? "crossings unavailable" : h.length + " crossings")}
            title={h.length ? "Open first crossing" : "Select hour"}
            onMouseEnter={() => highlight(i)}
            onMouseLeave={() => highlight(undefined)}
            onFocus={() => highlight(i)}
            onBlur={() => highlight(undefined)}
            onClick={() => {
              setTime(h[0] ? clock.format(h[0].at * 1000) : pad(i) + ":00:00");
              if (h[0]) void jump(h[0]);
            }}
          >
            <i style={{ height: (100 * h.length) / max + "%" }} />
          </button>
        ))}
      </div>
      <div className="axis">
        <span>00</span>
        <span>06</span>
        <span>12</span>
        <span>18</span>
        <span>24</span>
      </div>
    </section>
  );
}
