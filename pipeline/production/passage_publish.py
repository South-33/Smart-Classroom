from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import multiprocessing
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from pipeline.production.types import PersonTrack
from pipeline.production.runtime_metrics import RollingMetric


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

    def apply(self, runtime: Any) -> dict[str, Any]:
        """Apply the complete camera pair before advancing Passage time."""
        for stream in self.streams:
            runtime.observe_stream(
                slot_id=stream.slot_id,
                camera_role=stream.camera_role,
                timestamp_ms=stream.timestamp_ms,
                frame_index=stream.frame_index,
                frame_size=stream.frame_size,
                person_tracks=stream.person_tracks,
                tracker_lifecycle=stream.tracker_lifecycle,
            )
        runtime.advance(self.advance_timestamp_ms)
        return runtime.snapshot()


class PassageWorker:
    """Run Passage without delaying fresh camera inference.

    It preserves observations when it can keep up without creating camera backlog. The
    queue is FIFO and intentionally small; overflow is surfaced as evidence loss.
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
            name="passage",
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
        result["worker"] = {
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
                latest_snapshot = batch.apply(self.runtime)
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


def _process_passage_main(
    connection: Any,
    runtime_factory: Callable[..., Any],
    runtime_args: tuple[Any, ...],
    runtime_kwargs: dict[str, Any],
) -> None:
    """Own Passage runtime state outside the inference process.

    Camera frames never cross this boundary: PassageObservationBatch contains
    only compact track/lifecycle metadata. The parent uses spawn so this child
    cannot inherit CUDA/runtime state from the engine.
    """
    try:
        runtime = runtime_factory(*runtime_args, **runtime_kwargs)
        connection.send(("ready", runtime.snapshot()))
        while True:
            batch = connection.recv()
            if batch is None:
                return
            started = time.monotonic()
            snapshot = batch.apply(runtime)
            compute_ms = (time.monotonic() - started) * 1_000.0
            connection.send(
                (
                    "result",
                    snapshot,
                    compute_ms,
                    float(batch.advance_timestamp_ms),
                )
            )
    except EOFError:
        return
    except BaseException as exc:
        try:
            connection.send(("error", f"{type(exc).__name__}: {exc}"))
        except BaseException:
            pass
    finally:
        connection.close()


class PassageProcessWorker:
    """Run Passage compute in a spawned process while preserving queue policy."""

    def __init__(
        self,
        runtime_factory: Callable[..., Any],
        *,
        runtime_args: tuple[Any, ...] = (),
        runtime_kwargs: Mapping[str, Any] | None = None,
        max_pending_batches: int = 8,
        startup_timeout: float = 10.0,
    ) -> None:
        if max_pending_batches < 1:
            raise ValueError("max_pending_batches must be at least 1")
        self.runtime_factory = runtime_factory
        self.runtime_args = tuple(runtime_args)
        self.runtime_kwargs = dict(runtime_kwargs or {})
        self.max_pending_batches = int(max_pending_batches)
        self.startup_timeout = max(0.1, float(startup_timeout))
        self._pending: deque[PassageObservationBatch] = deque()
        self._condition = threading.Condition()
        self._snapshot_lock = threading.Lock()
        self._snapshot: dict[str, Any] = {}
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
        self._context = multiprocessing.get_context("spawn")
        self._parent_connection, child_connection = self._context.Pipe(duplex=True)
        self._process = self._context.Process(
            target=_process_passage_main,
            args=(
                child_connection,
                self.runtime_factory,
                self.runtime_args,
                self.runtime_kwargs,
            ),
            name="SmartCampusPassage",
            daemon=True,
        )
        self._child_connection = child_connection
        self._thread = threading.Thread(
            target=self._relay,
            name="passage-relay",
            daemon=True,
        )

    def start(self) -> None:
        self._process.start()
        self._child_connection.close()
        if not self._parent_connection.poll(self.startup_timeout):
            self._process.terminate()
            self._process.join(timeout=1.0)
            raise RuntimeError("Passage process did not become ready")
        message = self._parent_connection.recv()
        if not message or message[0] != "ready":
            self._process.terminate()
            self._process.join(timeout=1.0)
            detail = message[1] if message and len(message) > 1 else "startup failed"
            raise RuntimeError(f"Passage process failed to start: {detail}")
        with self._snapshot_lock:
            self._snapshot = dict(message[1])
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
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self._process.is_alive():
            self._process.join(timeout=max(0.0, deadline - time.monotonic()))
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=1.0)
        self._parent_connection.close()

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
        result["worker"] = {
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

    def _fail(self, error: str) -> None:
        with self._condition:
            self._error = error
            self._pending.clear()

    def _relay(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop or bool(self._pending))
                if not self._pending:
                    if self._stop:
                        try:
                            self._parent_connection.send(None)
                        except (BrokenPipeError, EOFError, OSError):
                            pass
                        return
                    continue
                batch = self._pending.popleft()
            try:
                self._parent_connection.send(batch)
                message = self._parent_connection.recv()
            except (BrokenPipeError, EOFError, OSError) as exc:
                self._fail(f"{type(exc).__name__}: {exc}")
                return
            if not message or message[0] != "result":
                detail = message[1] if message and len(message) > 1 else "worker stopped"
                self._fail(str(detail))
                return
            _kind, snapshot, compute_ms, advance_timestamp_ms = message
            completed = time.monotonic()
            self._compute_ms.add(float(compute_ms), now=completed)
            self._lag_ms.add(
                (completed - batch.submitted_at) * 1_000.0,
                now=completed,
            )
            with self._snapshot_lock:
                self._snapshot = dict(snapshot)
            with self._condition:
                self._processed_batches += 1
                self._last_processed_timestamp_ms = float(advance_timestamp_ms)
                self._last_completed_at = completed
                should_stop = self._stop and not self._pending
            if should_stop:
                try:
                    self._parent_connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                return
