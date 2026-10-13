from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable

from pipeline.production.config import DEFAULT_TOPDOWN_POSE_ENGINE_BATCH


@dataclass(slots=True)
class GpuRequest:
    method: str
    args: tuple[Any, ...]
    deadline: float
    completed: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None
    batch_offset: int = 0
    batch_outputs: list[Any] = field(default_factory=list)
    in_flight: bool = False
    last_progress_at: float = field(default_factory=time.monotonic)


class LowPriorityGpuQueue:
    """Single pending enrollment call serviced between live inference batches."""

    def __init__(self, observer: Callable[[str, GpuRequest, int], None] | None = None) -> None:
        self._condition = threading.Condition()
        self._pending: GpuRequest | None = None
        self._closed = False
        # None in production. A diagnostic observer must not change admission.
        self.observer = observer

    def _observe(self, action: str, request: GpuRequest, items: int = 0) -> None:
        if self.observer is not None:
            self.observer(action, request, items)

    def call(self, method: str, *args: Any, timeout: float = 120.0) -> Any:
        timeout_seconds = max(0.0, float(timeout))
        deadline = time.monotonic() + timeout_seconds
        request = GpuRequest(method=method, args=args, deadline=deadline)
        timeout_error = TimeoutError(f"Enrollment GPU call '{method}' timed out")

        with self._condition:
            while self._pending is not None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise timeout_error
                self._condition.wait(timeout=remaining)
            if self._closed:
                raise RuntimeError("GPU request queue is closed")
            if deadline <= time.monotonic():
                raise timeout_error
            self._pending = request
            self._observe("queued", request)
            self._condition.notify_all()

        remaining = max(0.0, deadline - time.monotonic())
        if not request.completed.wait(remaining):
            with self._condition:
                # A pending request is safe to retract. Once process_one has
                # claimed it, CUDA may already be running, so the caller times
                # out without trying to interrupt that in-flight operation.
                if self._pending is request and not request.in_flight:
                    self._pending = None
                    request.error = timeout_error
                    request.completed.set()
                    self._observe("timed_out", request)
                    self._condition.notify_all()
                elif request.completed.is_set():
                    pass
                else:
                    self._observe("caller_timed_out_in_flight", request)
                    raise timeout_error
        if request.error is not None:
            raise request.error
        return request.result

    def has_overdue_pending(self, max_defer_seconds: float) -> bool:
        """Return whether one queued request has gone too long without progress."""
        with self._condition:
            request = self._pending
            return bool(
                not self._closed
                and request is not None
                and not request.in_flight
                and time.monotonic() - request.last_progress_at
                >= max(0.0, float(max_defer_seconds))
            )

    def claim_batch(self, method: str, capacity: int, *, max_defer_seconds: float | None = None) -> tuple[GpuRequest, list[Any]] | None:
        """Claim only the ready portion that fits this camera deadline."""
        with self._condition:
            request = self._pending
            if request is None or request.method != method or request.in_flight:
                return None
            if capacity <= 0:
                if (capacity != 0 or max_defer_seconds is None
                        or time.monotonic()-request.last_progress_at < max_defer_seconds):
                    return None
                capacity = 1
            if request.deadline <= time.monotonic():
                request.error = TimeoutError(f"Enrollment GPU call '{method}' timed out")
                request.completed.set()
                self._pending = None
                self._observe("timed_out", request)
                self._condition.notify_all()
                return None
            request.in_flight = True
            frames = request.args[0]
            items = frames[request.batch_offset : request.batch_offset + capacity]
            self._observe("claimed", request, len(items))
            return request, items

    def finish_batch(self, request: GpuRequest, outputs: list[Any], error: BaseException | None = None) -> None:
        with self._condition:
            if self._pending is not request:
                return  # Queue closed while the engine was running.
            request.in_flight = False
            request.last_progress_at = time.monotonic()
            request.batch_outputs.extend(outputs)
            request.batch_offset += len(outputs)
            request.error = error
            self._observe("batch_finished", request, len(outputs))
            if error is not None or request.batch_offset == len(request.args[0]):
                request.result = request.batch_outputs
                request.completed.set()
                self._pending = None
                self._observe("finished", request)
                self._condition.notify_all()

    def process_one(self, target: Any, *, pose_runner: Any = None, pose_capacity: int = DEFAULT_TOPDOWN_POSE_ENGINE_BATCH, embedding_capacity: int = 4, max_defer_seconds: float | None = None) -> str | None:
        for method, capacity in (("pose", pose_capacity), ("embed_detections_batch", embedding_capacity)):
            claim = self.claim_batch(method, capacity, max_defer_seconds=max_defer_seconds)
            if claim is None:
                continue
            request, items = claim
            try:
                if method == "pose":
                    model_input = pose_runner.prepare_mixed_input(None, [], items)
                    outputs, *_timings = pose_runner.infer_frames(items, model_input=model_input)
                else:
                    started = time.monotonic()
                    outputs = target.embed_detections_batch(items)
                    if hasattr(target, "batch_seconds"):
                        previous = target.batch_seconds.get(len(items), 0.0)
                        target.batch_seconds[len(items)] = max(time.monotonic() - started, previous * .98)
            except BaseException as exc:
                self.finish_batch(request, [], exc)
            else:
                self.finish_batch(request, outputs)
            return method
        return None

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            request = self._pending
            self._pending = None
            if request is not None:
                request.error = RuntimeError("GPU request queue closed")
                request.completed.set()
                self._observe("closed", request)
            self._condition.notify_all()


class EnrollmentEmbedderProxy:
    def __init__(
        self,
        backend_id: str,
        gpu_queue: LowPriorityGpuQueue,
        *,
        max_embedding_batch_size: int | None = None,
        max_detection_batch_size: int = DEFAULT_TOPDOWN_POSE_ENGINE_BATCH,
        detection_preparer: Callable[[list[Any]], Any],
        detection_finisher: Callable[[list[Any], Any, list[Any]], list[Any]],
    ) -> None:
        self.backend_id = backend_id
        self.max_embedding_batch_size = max_embedding_batch_size
        self.max_detection_batch_size = max(1, int(max_detection_batch_size))
        self._detection_preparer = detection_preparer
        self._detection_finisher = detection_finisher
        self._gpu_queue = gpu_queue

    def detect_best(self, frame: Any) -> Any:
        return self.detect_best_batch([frame])[0]

    def detect_best_batch(self, frames: list[Any]) -> list[Any]:
        if not frames:
            return []
        if len(frames) > self.max_detection_batch_size:
            raise ValueError(
                f"Pose batch {len(frames)} exceeds maximum {self.max_detection_batch_size}"
            )
        # Resize/letterbox/blob work is CPU-only. Keep it on the enrollment
        # worker so the live scheduler is blocked only for the shared pose
        # accelerator forward and device-to-host output transfer. Alignment
        # and quality work resume on this worker afterward.
        prepared = self._detection_preparer(frames)
        outputs = self._gpu_queue.call("pose", prepared)
        return self._detection_finisher(frames, prepared, outputs)

    def embed_detection(self, detection: Any) -> Any:
        return self.embed_detections_batch([detection])[0]

    def embed_detections_batch(self, detections: list[Any]) -> list[Any]:
        return self._gpu_queue.call("embed_detections_batch", detections)
