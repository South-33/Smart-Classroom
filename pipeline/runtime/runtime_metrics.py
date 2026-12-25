from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
import time

import numpy as np


_INITIAL_CAPACITY = 1024


def _percentiles_from_array(values: np.ndarray) -> tuple[float | None, float | None]:
    count = int(values.size)
    if count == 0:
        return None, None
    idx50 = min(count - 1, max(0, math.ceil(count * 0.50) - 1))
    idx95 = min(count - 1, max(0, math.ceil(count * 0.95) - 1))
    kth: tuple[int, ...] = (idx50,) if idx50 == idx95 else (idx50, idx95)
    partitioned = np.partition(values, kth)
    return round(float(partitioned[idx50]), 3), round(float(partitioned[idx95]), 3)


def _copy_ring(buf: np.ndarray, head: int, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.float64)
    capacity = int(buf.size)
    end = head + count
    if end <= capacity:
        return buf[head:end].copy()
    first = capacity - head
    out = np.empty(count, dtype=np.float64)
    out[:first] = buf[head:]
    out[first:] = buf[: count - first]
    return out


@dataclass(slots=True)
class RollingMetric:
    window_seconds: float = 30.0
    lifetime_count: int = 0
    lifetime_sum: float = 0.0
    lifetime_min: float | None = None
    lifetime_max: float | None = None
    _timestamps: np.ndarray = field(
        default_factory=lambda: np.empty(_INITIAL_CAPACITY, dtype=np.float64),
        repr=False,
    )
    _values: np.ndarray = field(
        default_factory=lambda: np.empty(_INITIAL_CAPACITY, dtype=np.float64),
        repr=False,
    )
    _head: int = field(default=0, repr=False)
    _count: int = field(default=0, repr=False)
    _cached_p50: float | None = field(default=None, repr=False)
    _cached_p95: float | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _grow(self) -> None:
        old_cap = int(self._timestamps.size)
        new_cap = old_cap * 2
        new_ts = np.empty(new_cap, dtype=np.float64)
        new_vals = np.empty(new_cap, dtype=np.float64)
        if self._count:
            end = self._head + self._count
            if end <= old_cap:
                new_ts[: self._count] = self._timestamps[self._head : end]
                new_vals[: self._count] = self._values[self._head : end]
            else:
                first = old_cap - self._head
                rest = self._count - first
                new_ts[:first] = self._timestamps[self._head :]
                new_ts[first : self._count] = self._timestamps[:rest]
                new_vals[:first] = self._values[self._head :]
                new_vals[first : self._count] = self._values[:rest]
        self._timestamps = new_ts
        self._values = new_vals
        self._head = 0

    def add(self, value: float, *, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else float(now)
        number = float(value)
        with self._lock:
            self._prune(timestamp)
            capacity = int(self._timestamps.size)
            if self._count == capacity:
                self._grow()
                capacity = int(self._timestamps.size)
            tail = (self._head + self._count) % capacity
            self._timestamps[tail] = timestamp
            self._values[tail] = number
            self._count += 1
            self.lifetime_count += 1
            self.lifetime_sum += number
            self.lifetime_min = number if self.lifetime_min is None else min(self.lifetime_min, number)
            self.lifetime_max = number if self.lifetime_max is None else max(self.lifetime_max, number)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        capacity = int(self._timestamps.size)
        head = self._head
        count = self._count
        ts = self._timestamps
        while count and ts[head] < cutoff:
            head += 1
            if head == capacity:
                head = 0
            count -= 1
        self._head = head
        self._count = count

    def snapshot(
        self,
        *,
        now: float | None = None,
        include_percentiles: bool = True,
    ) -> dict[str, float | int | None]:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(timestamp)
            window_count = self._count
            recompute_percentiles = include_percentiles or self._cached_p50 is None or not window_count
            ts_copy = _copy_ring(self._timestamps, self._head, window_count)
            val_copy = _copy_ring(self._values, self._head, window_count)
            cached_p50 = self._cached_p50
            cached_p95 = self._cached_p95
            lifetime_count = self.lifetime_count
            lifetime_sum = self.lifetime_sum
            lifetime_min = self.lifetime_min
            lifetime_max = self.lifetime_max

        # Compute 2s window and percentiles in C (GIL-released) outside the lock.
        if window_count == 0:
            recent_two_count = 0
            recent_two_sum = 0.0
        else:
            recent_two_cutoff = timestamp - 2.0
            start_idx = int(np.searchsorted(ts_copy, recent_two_cutoff, side="left"))
            recent_two_count = window_count - start_idx
            recent_two_sum = (
                float(val_copy[start_idx:].sum()) if recent_two_count else 0.0
            )

        if recompute_percentiles:
            if window_count == 0:
                cached_p50 = None
                cached_p95 = None
            else:
                cached_p50, cached_p95 = _percentiles_from_array(val_copy)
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
            "max_30s": (
                None
                if window_count == 0
                else round(float(val_copy.max()), 3)
            ),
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
    started_at: float = field(default_factory=time.monotonic)
    lifetime_count: int = 0
    _timestamps: np.ndarray = field(
        default_factory=lambda: np.empty(_INITIAL_CAPACITY, dtype=np.float64),
        repr=False,
    )
    _head: int = field(default=0, repr=False)
    _count: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _grow(self) -> None:
        old_cap = int(self._timestamps.size)
        new_ts = np.empty(old_cap * 2, dtype=np.float64)
        if self._count:
            end = self._head + self._count
            if end <= old_cap:
                new_ts[: self._count] = self._timestamps[self._head : end]
            else:
                first = old_cap - self._head
                new_ts[:first] = self._timestamps[self._head :]
                new_ts[first : self._count] = self._timestamps[: self._count - first]
        self._timestamps = new_ts
        self._head = 0

    def mark(self, *, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(timestamp)
            capacity = int(self._timestamps.size)
            if self._count == capacity:
                self._grow()
                capacity = int(self._timestamps.size)
            tail = (self._head + self._count) % capacity
            self._timestamps[tail] = timestamp
            self._count += 1
            self.lifetime_count += 1

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        capacity = int(self._timestamps.size)
        head = self._head
        count = self._count
        ts = self._timestamps
        while count and ts[head] < cutoff:
            head += 1
            if head == capacity:
                head = 0
            count -= 1
        self._head = head
        self._count = count

    def snapshot(self, *, now: float | None = None) -> dict[str, float | int]:
        timestamp = time.monotonic() if now is None else float(now)
        with self._lock:
            self._prune(timestamp)
            lifetime_seconds = max(0.001, timestamp - self.started_at)
            recent_seconds = min(2.0, lifetime_seconds)
            recent_cutoff = timestamp - recent_seconds
            window_count = self._count
            ts_copy = _copy_ring(self._timestamps, self._head, window_count)
            window_seconds = min(self.window_seconds, lifetime_seconds)
            lifetime_count = self.lifetime_count
        recent_count = (
            window_count - int(np.searchsorted(ts_copy, recent_cutoff, side="left"))
            if window_count
            else 0
        )
        return {
            "current_2s": round(recent_count / recent_seconds, 3),
            "current_30s": round(window_count / window_seconds, 3),
            "lifetime": round(lifetime_count / lifetime_seconds, 3),
            "lifetime_count": lifetime_count,
        }
