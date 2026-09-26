from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Mapping, Sequence

from ..types import PersonTrack
from .runtime_metrics import RollingMetric


@dataclass(frozen=True, slots=True)
class PassageStreamObservation:
    slot_id: str
    camera_role: str
    timestamp_ms: float
    frame_index: int
    frame_size: tuple[int, int]
    person_tracks: tuple[PersonTrack, ...]
    tracker_lifecycle: Mapping[str, Sequence[int]]


@dataclass(frozen=True, slots=True)
class PassageObservationBatch:
    streams: tuple[PassageStreamObservation, ...]
    advance_timestamp_ms: float
    submitted_at: float


class PassageQualificationWorker:
    """Bounded off-path owner for a qualification-only Passage runtime.

    Passage qualification is observational. It must preserve candidate evidence
    when the worker keeps up, but it must never turn a slow candidate decision
    into camera backlog. The queue is FIFO and intentionally small. Overflow is
    surfaced as qualification evidence degradation instead of blocking inference.
    """

    def __init__(self, runtime: Any, *, max_pending_batches: int = 8) -> None:
        if max_pending_batches < 1:
            raise ValueError("max_pending_batches must be at least 1")
        self.runtime = runtime
        self.max_pending_batches = int(max_pending_batches)
        self._pending: deque[PassageObservationBatch] = deque()
        self._condition = threading.Condition()
        self._snapshot_lock = threading.Lock()
        self._snapshot = runtime.snapshot()
        self._stop = False
        self._error: str | None = None
        self._submitted_batches = 0
        self._processed_batches = 0
        self._dropped_batches = 0
        self._max_queue_depth = 0
        self._last_processed_timestamp_ms: float | None = None
        self._last_completed_at: float | None = None
        self._last_drop_at: float | None = None
        self._compute_ms = RollingMetric()
        self._lag_ms = RollingMetric()
        self._thread = threading.Thread(
            target=self._run,
            name="passage-qualification",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, batch: PassageObservationBatch) -> None:
        with self._condition:
            if self._stop or self._error is not None:
                return
            self._submitted_batches += 1
            if len(self._pending) >= self.max_pending_batches:
                self._pending.popleft()
                self._dropped_batches += 1
                self._last_drop_at = time.monotonic()
            self._pending.append(batch)
            self._max_queue_depth = max(self._max_queue_depth, len(self._pending))
            self._condition.notify()

    def close(self, *, timeout: float = 2.0) -> None:
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=max(0.0, float(timeout)))

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._condition:
            queue_depth = len(self._pending)
            submitted = self._submitted_batches
            processed = self._processed_batches
            dropped = self._dropped_batches
            max_queue_depth = self._max_queue_depth
            error = self._error
            last_processed_timestamp_ms = self._last_processed_timestamp_ms
            last_completed_at = self._last_completed_at
            last_drop_at = self._last_drop_at
        with self._snapshot_lock:
            result = dict(self._snapshot)
        result["qualification_only"] = True
        result["qualification_worker"] = {
            "state": "failed" if error is not None else ("stopping" if self._stop else "running"),
            "queue_depth": queue_depth,
            "queue_capacity": self.max_pending_batches,
            "submitted_batches": submitted,
            "processed_batches": processed,
            "dropped_batches": dropped,
            "max_queue_depth": max_queue_depth,
            "last_processed_timestamp_ms": last_processed_timestamp_ms,
            "last_completed_age_seconds": (
                None if last_completed_at is None else round(max(0.0, now - last_completed_at), 3)
            ),
            "last_drop_age_seconds": (
                None if last_drop_at is None else round(max(0.0, now - last_drop_at), 3)
            ),
            "compute_ms": self._compute_ms.snapshot(now=now),
            "lag_ms": self._lag_ms.snapshot(now=now),
            "error": error,
        }
        return result

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop or bool(self._pending))
                if not self._pending:
                    if self._stop:
                        return
                    continue
                batch = self._pending.popleft()
            started = time.monotonic()
            try:
                for stream in batch.streams:
                    self.runtime.observe_stream(
                        slot_id=stream.slot_id,
                        camera_role=stream.camera_role,
                        timestamp_ms=stream.timestamp_ms,
                        frame_index=stream.frame_index,
                        frame_size=stream.frame_size,
                        person_tracks=stream.person_tracks,
                        tracker_lifecycle=stream.tracker_lifecycle,
                    )
                self.runtime.advance(batch.advance_timestamp_ms)
                latest_snapshot = self.runtime.snapshot()
            except Exception as exc:
                with self._condition:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self._pending.clear()
                return
            completed = time.monotonic()
            self._compute_ms.add((completed - started) * 1_000.0, now=completed)
            self._lag_ms.add((completed - batch.submitted_at) * 1_000.0, now=completed)
            with self._snapshot_lock:
                self._snapshot = latest_snapshot
            with self._condition:
                self._processed_batches += 1
                self._last_processed_timestamp_ms = batch.advance_timestamp_ms
                self._last_completed_at = completed
                should_stop = self._stop and not self._pending
            if should_stop:
                return
