from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import multiprocessing
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from pipeline.runtime.types import PersonTrack
from pipeline.runtime.runtime_metrics import RollingMetric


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


class _PassageWorkerBase:
    """Shared bounded FIFO queue and telemetry state for Passage workers."""

    def __init__(self, *, max_pending_batches: int = 8, initial_snapshot: Mapping[str, Any] | None = None) -> None:
        if max_pending_batches < 1:
            raise ValueError("max_pending_batches must be at least 1")
        self.max_pending_batches = int(max_pending_batches)
        self._pending: deque[PassageObservationBatch] = deque()
        self._condition = threading.Condition()
        self._snapshot_lock = threading.Lock()
        self._snapshot: dict[str, Any] = dict(initial_snapshot or {})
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

    def _fail(self, error: str) -> None:
        with self._condition:
            self._error = error
            self._pending.clear()

    def _record_result(
        self,
        *,
        snapshot: Mapping[str, Any],
        compute_ms: float,
        submitted_at: float,
        advance_timestamp_ms: float,
    ) -> bool:
        completed = time.monotonic()
        self._compute_ms.add(float(compute_ms), now=completed)
        self._lag_ms.add((completed - submitted_at) * 1_000.0, now=completed)
        with self._snapshot_lock:
            self._snapshot = dict(snapshot)
        with self._condition:
            self._processed_batches += 1
            self._last_processed_timestamp_ms = float(advance_timestamp_ms)
            self._last_completed_at = completed
            return self._stop and not self._pending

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


class PassageWorker(_PassageWorkerBase):
    """Run Passage on a background thread without delaying camera inference."""

    def __init__(self, runtime: Any, *, max_pending_batches: int = 8) -> None:
        super().__init__(max_pending_batches=max_pending_batches, initial_snapshot=runtime.snapshot())
        self.runtime = runtime
        self._thread = threading.Thread(target=self._run, name="passage", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self, *, timeout: float = 2.0) -> None:
        with self._condition:
            self._stop = True
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=max(0.0, float(timeout)))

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
                self._fail(f"{type(exc).__name__}: {exc}")
                return
            compute_ms = (time.monotonic() - started) * 1_000.0
            if self._record_result(
                snapshot=latest_snapshot,
                compute_ms=compute_ms,
                submitted_at=batch.submitted_at,
                advance_timestamp_ms=batch.advance_timestamp_ms,
            ):
                return


def _events_signature(snapshot: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """Return a cheap fingerprint for whether snapshot['events'] changed."""
    events = snapshot.get("events")
    if not isinstance(events, list):
        return None
    last_id: Any = None
    if events:
        last = events[-1]
        if not isinstance(last, Mapping):
            return None
        last_id = last.get("event_id")
    return (snapshot.get("event_history_total"), len(events), last_id)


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
        try:
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        runtime = runtime_factory(*runtime_args, **runtime_kwargs)
        initial_snapshot = runtime.snapshot()
        last_events_sig = _events_signature(initial_snapshot)
        connection.send(("ready", initial_snapshot))
        while True:
            batch = connection.recv()
            if batch is None:
                return
            started = time.monotonic()
            snapshot = batch.apply(runtime)
            compute_ms = (time.monotonic() - started) * 1_000.0
            events_sig = _events_signature(snapshot)
            events_unchanged = (
                events_sig is not None and events_sig == last_events_sig
            )
            if events_unchanged:
                snapshot = dict(snapshot)
                snapshot.pop("events", None)
            else:
                last_events_sig = events_sig
            connection.send(
                (
                    "result",
                    snapshot,
                    compute_ms,
                    float(batch.advance_timestamp_ms),
                    events_unchanged,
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


class PassageProcessWorker(_PassageWorkerBase):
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
        super().__init__(max_pending_batches=max_pending_batches)
        self.runtime_factory = runtime_factory
        self.runtime_args = tuple(runtime_args)
        self.runtime_kwargs = dict(runtime_kwargs or {})
        self.startup_timeout = max(0.1, float(startup_timeout))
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
        try:
            if not self._parent_connection.poll(self.startup_timeout):
                raise RuntimeError("Passage process did not become ready")
            message = self._parent_connection.recv()
            if not message or message[0] != "ready":
                detail = message[1] if message and len(message) > 1 else "startup failed"
                raise RuntimeError(f"Passage process failed to start: {detail}")
        except BaseException:
            self._process.terminate()
            self._process.join(timeout=1.0)
            self._parent_connection.close()
            raise
        with self._snapshot_lock:
            self._snapshot = dict(message[1])
        self._thread.start()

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
            _kind, snapshot, compute_ms, advance_timestamp_ms, events_unchanged = message
            if events_unchanged and isinstance(snapshot, dict) and "events" not in snapshot:
                with self._snapshot_lock:
                    previous_events = self._snapshot.get("events")
                if previous_events is not None:
                    snapshot["events"] = previous_events
            if self._record_result(
                snapshot=snapshot,
                compute_ms=compute_ms,
                submitted_at=batch.submitted_at,
                advance_timestamp_ms=advance_timestamp_ms,
            ):
                try:
                    self._parent_connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                return
