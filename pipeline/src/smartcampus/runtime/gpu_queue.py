from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable

from ..face.scrfd_batched import prepare_scrfd_batch


@dataclass(slots=True)
class GpuRequest:
    method: str
    args: tuple[Any, ...]
    deadline: float
    completed: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None


class LowPriorityGpuQueue:
    """Single pending enrollment call serviced between live inference batches."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: GpuRequest | None = None
        self._closed = False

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
            self._condition.notify_all()

        remaining = max(0.0, deadline - time.monotonic())
        if not request.completed.wait(remaining):
            with self._condition:
                # A pending request is safe to retract. Once process_one has
                # claimed it, CUDA may already be running, so the caller times
                # out without trying to interrupt that in-flight operation.
                if self._pending is request:
                    self._pending = None
                    request.error = timeout_error
                    request.completed.set()
                    self._condition.notify_all()
                elif request.completed.is_set():
                    pass
                else:
                    raise timeout_error
        if request.error is not None:
            raise request.error
        return request.result

    def process_one(self, target: Any) -> str | None:
        with self._condition:
            request = self._pending
            if request is None:
                return None
            self._pending = None
            self._condition.notify_all()
        if request.deadline <= time.monotonic():
            request.error = TimeoutError(f"Enrollment GPU call '{request.method}' timed out")
            request.completed.set()
            return None
        try:
            if request.method not in {
                "detect_best",
                "forward_prepared_detection_batch",
                "embed_detection",
                "embed_detections_batch",
            }:
                raise ValueError(f"Unsupported enrollment GPU method: {request.method}")
            request.result = getattr(target, request.method)(*request.args)
        except BaseException as exc:
            request.error = exc
        finally:
            request.completed.set()
        return request.method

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
            self._condition.notify_all()


class EnrollmentEmbedderProxy:
    def __init__(
        self,
        backend_id: str,
        gpu_queue: LowPriorityGpuQueue,
        *,
        max_embedding_batch_size: int | None = None,
        max_detection_batch_size: int = 1,
        detection_preparer: Callable[[list[Any]], Any] | None = None,
        detection_finisher: Callable[[list[Any], Any, list[Any]], list[Any]] | None = None,
    ) -> None:
        self.backend_id = backend_id
        self.max_embedding_batch_size = max_embedding_batch_size
        self.max_detection_batch_size = max(1, int(max_detection_batch_size))
        self._detection_preparer = detection_preparer
        self._detection_finisher = detection_finisher
        self._gpu_queue = gpu_queue

    def detect_best(self, frame: Any) -> Any:
        return self._gpu_queue.call("detect_best", frame)

    def detect_best_batch(self, frames: list[Any]) -> list[Any]:
        if not frames:
            return []
        if self.max_detection_batch_size <= 1:
            return [self.detect_best(frame) for frame in frames]
        if len(frames) > self.max_detection_batch_size:
            raise ValueError(
                f"SCRFD batch {len(frames)} exceeds maximum {self.max_detection_batch_size}"
            )
        # Resize/letterbox/blob work is CPU-only. Keep it on the enrollment
        # worker so the live scheduler is blocked only for the actual SCRFD
        # accelerator forward and device-to-host output transfer. Decode/NMS,
        # alignment, pose, and quality work resume on this worker afterward.
        prepared = (
            self._detection_preparer(frames)
            if self._detection_preparer is not None
            else prepare_scrfd_batch(frames)
        )
        outputs = self._gpu_queue.call("forward_prepared_detection_batch", prepared)
        if self._detection_finisher is None:
            raise RuntimeError("SCRFD batch finisher is unavailable")
        return self._detection_finisher(frames, prepared, outputs)

    def embed_detection(self, detection: Any) -> Any:
        return self._gpu_queue.call("embed_detection", detection)

    def embed_detections_batch(self, detections: list[Any]) -> list[Any]:
        return self._gpu_queue.call("embed_detections_batch", detections)
