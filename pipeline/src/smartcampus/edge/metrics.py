from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import statistics
import threading
import time


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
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
            recent_two_seconds = [
                value
                for sample_at, value in self.samples
                if sample_at >= timestamp - 2.0
            ]
            if include_percentiles or self._cached_p50 is None:
                recent = [value for _sample_at, value in self.samples]
                self._cached_p50 = _percentile(recent, 0.50)
                self._cached_p95 = _percentile(recent, 0.95)
            return {
                "current_2s": None if not recent_two_seconds else round(statistics.mean(recent_two_seconds), 3),
                "p50_30s": self._cached_p50,
                "p95_30s": self._cached_p95,
                "lifetime_mean": (
                    None
                    if not self.lifetime_count
                    else round(self.lifetime_sum / self.lifetime_count, 3)
                ),
                "lifetime_min": (
                    None if self.lifetime_min is None else round(self.lifetime_min, 3)
                ),
                "lifetime_max": (
                    None if self.lifetime_max is None else round(self.lifetime_max, 3)
                ),
                "lifetime_count": self.lifetime_count,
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

    @staticmethod
    def _window_rate(timestamps: deque[float], now: float, seconds: float) -> float:
        count = sum(timestamp >= now - seconds for timestamp in timestamps)
        return round(count / seconds, 3)

    def snapshot(self, *, now: float | None = None) -> dict[str, float | int]:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(timestamp)
            lifetime_seconds = max(0.001, timestamp - self.started_at)
            return {
                "current_2s": self._window_rate(self.timestamps, timestamp, min(2.0, lifetime_seconds)),
                "current_30s": self._window_rate(
                    self.timestamps,
                    timestamp,
                    min(self.window_seconds, lifetime_seconds),
                ),
                "lifetime": round(self.lifetime_count / lifetime_seconds, 3),
                "lifetime_count": self.lifetime_count,
            }
