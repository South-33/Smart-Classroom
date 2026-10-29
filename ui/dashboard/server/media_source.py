from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

from ui.dashboard.server.media_ipc import (
    EncodedPreview,
    EncodedPreviewStreamReader,
    EncodedVideoFragment,
    EncodedVideoStreamReader,
    MediaDemand,
    read_media_status,
)


_VIDEO_READ_COALESCE_NS = 10_000_000


class SharedPreviewSource:
    """Read the media owner's canonical camera video and terminal JPEG."""

    def __init__(
        self,
        *,
        ipc_dir: Path,
        consumer: str,
        slot_ids: tuple[str, ...] = ("A", "B"),
    ) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.slot_ids = tuple(str(slot).upper() for slot in slot_ids)
        self._video_readers = {
            slot: EncodedVideoStreamReader(slot, ipc_dir=self.ipc_dir)
            for slot in self.slot_ids
        }
        self._video_read_locks = {slot: threading.Lock() for slot in self.slot_ids}
        self._video_checked_at_ns = {slot: 0 for slot in self.slot_ids}
        self._video_cached = {slot: None for slot in self.slot_ids}
        self._terminal_reader = EncodedPreviewStreamReader("TERMINAL", ipc_dir=self.ipc_dir)
        self._demand = MediaDemand(ipc_dir=self.ipc_dir, consumer=consumer)
        self._stop = threading.Event()

    def start(self) -> None:
        return

    def close(self) -> None:
        self._stop.set()
        for reader in self._video_readers.values():
            reader.close()
        self._terminal_reader.close()

    def request(self, slot_id: str) -> None:
        slot = str(slot_id).upper()
        self._demand.request("terminal" if slot == "TERMINAL" else f"camera-{slot.lower()}")

    @property
    def terminal_error(self) -> str | None:
        status = read_media_status(self.ipc_dir)
        terminal = status.get("terminal") if isinstance(status, dict) else None
        return str(terminal.get("error")) if isinstance(terminal, dict) and terminal.get("error") else None

    def snapshot(
        self,
        slot_id: str,
        *,
        after_sequence: int | None = None,
        after_generation: str | None = None,
        wait_seconds: float = 0.0,
        max_age_seconds: float = 1.0,
    ) -> EncodedPreview | None:
        slot = str(slot_id).upper()
        if slot != "TERMINAL":
            return None
        reader = self._terminal_reader
        self.request(slot)
        deadline = time.monotonic() + max(0.0, min(2.0, float(wait_seconds)))
        max_age_ns = int(max(0.0, float(max_age_seconds)) * 1_000_000_000)
        while not self._stop.is_set():
            item = reader.read()
            if item is not None:
                fresh = max_age_ns > 0 and time.monotonic_ns() - item.captured_at_ns <= max_age_ns
                changed = (
                    after_sequence is None
                    or item.sequence != after_sequence
                    or (
                        after_generation is not None
                        and item.generation_key != after_generation
                    )
                )
                if fresh and changed:
                    return item
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self.request(slot)
            self._stop.wait(min(0.01, remaining))
        return None

    def _read_video(self, slot: str, reader: EncodedVideoStreamReader, *, force: bool) -> EncodedVideoFragment | None:
        # Every viewer of a slot shares this source.  Keep the existing 10 ms
        # polling cadence, but let one reader check the fragment file for all
        # viewers instead of repeating the same stat/read work per connection.
        with self._video_read_locks[slot]:
            checked_at_ns = time.monotonic_ns()
            previous_check = self._video_checked_at_ns[slot]
            if not force and previous_check > 0 and checked_at_ns - previous_check < _VIDEO_READ_COALESCE_NS:
                return self._video_cached[slot]
            item = reader.read()
            self._video_checked_at_ns[slot] = checked_at_ns
            self._video_cached[slot] = item
            return item

    def video_snapshot(
        self,
        slot_id: str,
        *,
        after_sequence: int | None = None,
        after_generation: str | None = None,
        wait_seconds: float = 0.0,
        max_age_seconds: float = 2.0,
    ) -> EncodedVideoFragment | None:
        slot = str(slot_id).upper()
        reader = self._video_readers.get(slot)
        if reader is None:
            return None
        self.request(slot)
        deadline = time.monotonic() + max(0.0, min(2.0, float(wait_seconds)))
        max_age_ns = int(max(0.0, float(max_age_seconds)) * 1_000_000_000)
        while not self._stop.is_set():
            item = self._read_video(slot, reader, force=wait_seconds <= 0.0)
            if item is not None:
                fresh = max_age_ns > 0 and time.monotonic_ns() - item.captured_at_ns <= max_age_ns
                changed = (
                    after_sequence is None
                    or item.sequence != after_sequence
                    or (
                        after_generation is not None
                        and item.generation_key != after_generation
                    )
                )
                if fresh and changed:
                    return item
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self.request(slot)
            self._stop.wait(min(0.01, remaining))
        return None

    def metrics_snapshot(self) -> dict[str, Any]:
        return read_media_status(self.ipc_dir) or {
            "available": False,
            "active": False,
            "terminal": {"active": False, "error": "media owner unavailable"},
        }
