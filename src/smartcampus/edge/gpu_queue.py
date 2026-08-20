from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
from typing import Any


@dataclass(slots=True)
class GpuRequest:
    method: str
    args: tuple[Any, ...]
    completed: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None


class LowPriorityGpuQueue:
    """Single pending enrollment call serviced between live inference batches."""

    def __init__(self) -> None:
        self._queue: queue.Queue[GpuRequest] = queue.Queue(maxsize=1)
        self._closed = threading.Event()

    def call(self, method: str, *args: Any, timeout: float = 120.0) -> Any:
        if self._closed.is_set():
            raise RuntimeError("GPU request queue is closed")
        request = GpuRequest(method=method, args=args)
        self._queue.put(request, timeout=min(5.0, timeout))
        if not request.completed.wait(timeout):
            raise TimeoutError(f"Enrollment GPU call '{method}' timed out")
        if request.error is not None:
            raise request.error
        return request.result

    def process_one(self, target: Any) -> bool:
        try:
            request = self._queue.get_nowait()
        except queue.Empty:
            return False
        try:
            if request.method not in {
                "detect_best",
                "embed_detection",
                "embed_detections_batch",
            }:
                raise ValueError(f"Unsupported enrollment GPU method: {request.method}")
            request.result = getattr(target, request.method)(*request.args)
        except BaseException as exc:
            request.error = exc
        finally:
            request.completed.set()
        return True

    def close(self) -> None:
        self._closed.set()
        try:
            request = self._queue.get_nowait()
        except queue.Empty:
            return
        request.error = RuntimeError("GPU request queue closed")
        request.completed.set()


class EnrollmentEmbedderProxy:
    def __init__(self, backend_id: str, gpu_queue: LowPriorityGpuQueue) -> None:
        self.backend_id = backend_id
        self._gpu_queue = gpu_queue

    def detect_best(self, frame: Any) -> Any:
        return self._gpu_queue.call("detect_best", frame)

    def embed_detection(self, detection: Any) -> Any:
        return self._gpu_queue.call("embed_detection", detection)

    def embed_detections_batch(self, detections: list[Any]) -> list[Any]:
        return self._gpu_queue.call("embed_detections_batch", detections)
