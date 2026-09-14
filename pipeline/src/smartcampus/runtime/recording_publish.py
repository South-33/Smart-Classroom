from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Callable

import numpy as np

from ..cameras.frame_lease import FrameLease
from .preview_publish import resize_preview
from .recognition import RecognitionSnapshot
from .recording_ipc import RecordingStreamWriter, REQUEST_FILENAME


@dataclass(frozen=True, slots=True)
class RecordingPublishItem:
    slot_id: str
    frame_index: int
    captured_at: float
    frame: np.ndarray
    source_frame_size: tuple[int, int]
    snapshots: tuple[RecognitionSnapshot, ...]
    engine_run_id: str | None = None
    dispatch_id: str | None = None
    lease: FrameLease | None = None

    def release(self) -> None:
        if self.lease is not None:
            self.lease.release()


class RecordingPublisher:
    """Latest-only publisher for clean, higher-detail recorder frames.

    The engine gives this worker a borrowed clean camera frame while the same
    frame is already pinned for the active inference batch. Unrequested frames
    are released before resizing or serializing metadata. The 960x540 resize,
    shared-memory copy, and metadata serialization all happen here, so recorder
    quality stays unchanged without extending the normal inference hot path.
    """

    def __init__(
        self,
        slot_ids: tuple[str, ...],
        *,
        ipc_dir: Path,
        max_width: int = 960,
        max_height: int = 540,
        timing_callback: Callable[[float], None] | None = None,
        prepare_timing_callback: Callable[[float], None] | None = None,
    ) -> None:
        self.slot_ids = slot_ids
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self._request_path = Path(ipc_dir) / REQUEST_FILENAME
        self._last_request_token = 0
        self.timing_callback = timing_callback
        self.prepare_timing_callback = prepare_timing_callback
        self.writers = {
            slot_id: RecordingStreamWriter(
                slot_id,
                ipc_dir=ipc_dir,
                max_width=max_width,
                max_height=max_height,
            )
            for slot_id in slot_ids
        }
        self.last_frame_indices = {slot_id: -1 for slot_id in slot_ids}
        self._latest: dict[str, RecordingPublishItem] = {}
        self._condition = threading.Condition()
        self._stop = False
        self._error: str | None = None
        self._error_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name="recording-publisher",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    @property
    def error(self) -> str | None:
        with self._error_lock:
            return self._error

    def submit(self, item: RecordingPublishItem) -> None:
        self.submit_batch((item,))

    def submit_batch(self, items: tuple[RecordingPublishItem, ...] | list[RecordingPublishItem]) -> None:
        replaced: list[RecordingPublishItem] = []
        with self._condition:
            if self._stop:
                for item in items:
                    item.release()
                return
            for item in items:
                previous = self._latest.get(item.slot_id)
                if previous is not None:
                    replaced.append(previous)
                self._latest[item.slot_id] = item
            self._condition.notify()
        for item in replaced:
            item.release()

    def close(self) -> None:
        pending: list[RecordingPublishItem]
        with self._condition:
            self._stop = True
            pending = list(self._latest.values())
            self._latest = {}
            self._condition.notify_all()
        if self._thread.ident is not None:
            self._thread.join(timeout=2.0)
        for item in pending:
            item.release()
        for writer in self.writers.values():
            writer.close()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stop or bool(self._latest),
                    timeout=0.25,
                )
                if self._stop:
                    return
                items = self._latest
                self._latest = {}
            request_token = 0
            try:
                request_token = self._request_path.stat().st_mtime_ns
            except FileNotFoundError:
                pass
            except OSError as exc:
                with self._error_lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                for item in items.values():
                    item.release()
                continue
            if request_token == self._last_request_token:
                for item in items.values():
                    item.release()
                continue
            started = time.perf_counter()
            published_slots = set()
            for item in items.values():
                try:
                    prepare_started = time.perf_counter()
                    recording_frame, _scale = resize_preview(
                        item.frame,
                        max_width=self.max_width,
                        max_height=self.max_height,
                    )
                    if self.prepare_timing_callback is not None:
                        self.prepare_timing_callback(
                            (time.perf_counter() - prepare_started) * 1000.0
                        )
                    metadata = {
                        "source_frame_size": list(item.source_frame_size),
                        "tracks": [snapshot.payload() for snapshot in item.snapshots],
                        "request_token": request_token,
                    }
                    if item.engine_run_id:
                        metadata["engine_run_id"] = item.engine_run_id
                        metadata["frame_key"] = (
                            f"{item.engine_run_id}:{item.slot_id}:{item.frame_index}"
                        )
                    if item.dispatch_id:
                        metadata["dispatch_id"] = item.dispatch_id
                    self.writers[item.slot_id].publish(
                        recording_frame,
                        frame_index=item.frame_index,
                        captured_at_ns=int(item.captured_at * 1_000_000_000),
                        metadata=metadata,
                    )
                except Exception as exc:
                    with self._error_lock:
                        self._error = f"{type(exc).__name__}: {exc}"
                    continue
                finally:
                    item.release()
                self.last_frame_indices[item.slot_id] = item.frame_index
                published_slots.add(item.slot_id)
            if published_slots == set(self.slot_ids):
                self._last_request_token = request_token
            if self.timing_callback is not None:
                self.timing_callback((time.perf_counter() - started) * 1000.0)
