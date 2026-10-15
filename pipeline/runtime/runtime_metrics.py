from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import threading
import time


def _percentile_from_sorted(ordered: list[float], fraction: float) -> float | None:
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * fraction) - 1))
    return round(ordered[index], 3)


@dataclass(slots=True)
class RollingMetric:
    window_seconds: float = 30.0
    samples: deque[tuple[float, float]] = field(default_factory=deque)
    lifetime_count: int = 0
    lifetime_sum: float = 0.0
    lifetime_min: float | None = None
    lifetime_max: float | None = None
    _cached_p50: float | None = field(default=None, repr=False)
    _cached_p95: float | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, value: float, *, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else float(now)
        number = float(value)
        with self._lock:
            self.samples.append((timestamp, number))
            self.lifetime_count += 1
            self.lifetime_sum += number
            self.lifetime_min = number if self.lifetime_min is None else min(self.lifetime_min, number)
            self.lifetime_max = number if self.lifetime_max is None else max(self.lifetime_max, number)
            self._prune(timestamp)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

    def snapshot(
        self,
        *,
        now: float | None = None,
        include_percentiles: bool = True,
    ) -> dict[str, float | int | None]:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(timestamp)
            recent_two_sum = 0.0
            recent_two_count = 0
            recent_two_cutoff = timestamp - 2.0
            # Samples are chronological, so walk backward only through the
            # small 2-second tail instead of rescanning the full 30-second
            # window on every status refresh.
            for sample_at, value in reversed(self.samples):
                if sample_at < recent_two_cutoff:
                    break
                recent_two_sum += value
                recent_two_count += 1
            window_count = len(self.samples)
            recompute_percentiles = include_percentiles or self._cached_p50 is None or not window_count
            recent = (
                [value for _sample_at, value in self.samples]
                if recompute_percentiles
                else None
            )
            cached_p50 = self._cached_p50
            cached_p95 = self._cached_p95
            lifetime_count = self.lifetime_count
            lifetime_sum = self.lifetime_sum
            lifetime_min = self.lifetime_min
            lifetime_max = self.lifetime_max

        # Percentile sorting is telemetry work, not inference work. Keep it out
        # of the metric lock so hot-path ``add()`` calls never wait behind a
        # 30-second sample sort. Sort once and reuse the ordering for p50/p95.
        if recent is not None:
            ordered = sorted(recent)
            cached_p50 = _percentile_from_sorted(ordered, 0.50)
            cached_p95 = _percentile_from_sorted(ordered, 0.95)
            with self._lock:
                self._cached_p50 = cached_p50
                self._cached_p95 = cached_p95

        return {
            "count_2s": recent_two_count,
            "count_30s": window_count,
            "current_2s": (
                None
                if not recent_two_count
                else round(recent_two_sum / recent_two_count, 3)
            ),
            "p50_30s": cached_p50,
            "p95_30s": cached_p95,
            "lifetime_mean": (
                None
                if not lifetime_count
                else round(lifetime_sum / lifetime_count, 3)
            ),
            "lifetime_min": None if lifetime_min is None else round(lifetime_min, 3),
            "lifetime_max": None if lifetime_max is None else round(lifetime_max, 3),
            "lifetime_count": lifetime_count,
        }


class MetricSet:
    def __init__(self, names: tuple[str, ...]) -> None:
        self._metrics = {name: RollingMetric() for name in names}

    def add(self, name: str, value: float, *, now: float | None = None) -> None:
        self._metrics[name].add(value, now=now)

    def snapshot(
        self,
        *,
        now: float | None = None,
        include_percentiles: bool = True,
    ) -> dict[str, dict[str, float | int | None]]:
        return {
            name: metric.snapshot(now=now, include_percentiles=include_percentiles)
            for name, metric in self._metrics.items()
        }


@dataclass(slots=True)
class RollingRate:
    window_seconds: float = 30.0
    timestamps: deque[float] = field(default_factory=deque)
    started_at: float = field(default_factory=time.monotonic)
    lifetime_count: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark(self, *, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self.timestamps.append(timestamp)
            self.lifetime_count += 1
            self._prune(timestamp)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self.timestamps and self.timestamps[0] < cutoff:
            self.timestamps.popleft()

    def snapshot(self, *, now: float | None = None) -> dict[str, float | int]:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(timestamp)
            lifetime_seconds = max(0.001, timestamp - self.started_at)
            recent_seconds = min(2.0, lifetime_seconds)
            recent_cutoff = timestamp - recent_seconds
            recent_count = 0
            # The deque is chronological. The full-window rate already owns
            # every retained timestamp after _prune(), so only the 2-second
            # tail needs a scan instead of walking the same 30-second window
            # twice on every status snapshot.
            for marked_at in reversed(self.timestamps):
                if marked_at < recent_cutoff:
                    break
                recent_count += 1
            window_seconds = min(self.window_seconds, lifetime_seconds)
            return {
                "current_2s": round(recent_count / recent_seconds, 3),
                "current_30s": round(len(self.timestamps) / window_seconds, 3),
                "lifetime": round(self.lifetime_count / lifetime_seconds, 3),
                "lifetime_count": self.lifetime_count,
            }
