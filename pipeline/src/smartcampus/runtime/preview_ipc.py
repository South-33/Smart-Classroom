from __future__ import annotations

import json
import mmap
import os
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


MAGIC = b"SCPI"
VERSION = 1
HEADER_SIZE = 128
SLOT_COUNT = 2
DEFAULT_MAX_WIDTH = 960
DEFAULT_MAX_HEIGHT = 960
DEFAULT_CHANNELS = 3
STATUS_FILENAME = "status.json"
STREAM_FILENAME = "preview_{slot_id}.shm"

# magic, version, header size, sequence, active slot, width, height, channels,
# row bytes, frame index, captured ns, published ns, byte count
_HEADER = struct.Struct("<4sHHQIIIIIIQQQ")


def _previous_published_at_ns(path: Path) -> int:
    """Read the last complete publication cursor before a writer truncates the file."""
    try:
        with path.open("rb", buffering=0) as stream:
            payload = stream.read(HEADER_SIZE)
    except (FileNotFoundError, OSError, ValueError):
        return 0
    if len(payload) < _HEADER.size:
        return 0
    values = _HEADER.unpack(payload[: _HEADER.size])
    magic, version, header_size = values[:3]
    sequence = int(values[3])
    published_at_ns = int(values[11])
    if (
        magic != MAGIC
        or version != VERSION
        or header_size != HEADER_SIZE
        or sequence == 0
        or sequence % 2
        or published_at_ns <= 0
    ):
        return 0
    return published_at_ns


def default_ipc_dir() -> Path:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return shm / "smartcampus"
    return Path(tempfile.gettempdir()) / "smartcampus-ipc"


@dataclass(frozen=True)
class PreviewFrame:
    slot_id: str
    sequence: int
    frame_index: int
    captured_at_ns: int
    published_at_ns: int
    frame: np.ndarray

    @property
    def age_seconds(self) -> float:
        return max(0.0, (time.monotonic_ns() - self.published_at_ns) / 1_000_000_000.0)


class PreviewStreamWriter:
    """Latest-frame shared-memory writer with a bounded double buffer.

    The global sequence is made odd before an inactive slot is overwritten and
    even only after the new active slot is fully published. Readers accept a
    frame only when the same even header is observed before and after copying.
    """

    def __init__(
        self,
        slot_id: str,
        *,
        ipc_dir: Path | None = None,
        max_width: int = DEFAULT_MAX_WIDTH,
        max_height: int = DEFAULT_MAX_HEIGHT,
        channels: int = DEFAULT_CHANNELS,
    ) -> None:
        self.slot_id = str(slot_id).upper()
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.channels = int(channels)
        if min(self.max_width, self.max_height, self.channels) <= 0:
            raise ValueError("Preview shared-memory dimensions must be positive")
        self.slot_bytes = self.max_width * self.max_height * self.channels
        self.path = self.ipc_dir / STREAM_FILENAME.format(slot_id=self.slot_id)
        self._last_published_at_ns = _previous_published_at_ns(self.path)
        self._file = self.path.open("w+b", buffering=0)
        self._file.truncate(HEADER_SIZE + (SLOT_COUNT * self.slot_bytes))
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_WRITE)
        self._sequence = 0
        self._active_slot = 0
        self._write_header(
            sequence=0,
            active_slot=0,
            width=0,
            height=0,
            channels=self.channels,
            row_bytes=0,
            frame_index=0,
            captured_at_ns=0,
            published_at_ns=0,
            byte_count=0,
        )

    def _write_header(self, **values: int) -> None:
        payload = _HEADER.pack(
            MAGIC,
            VERSION,
            HEADER_SIZE,
            values["sequence"],
            values["active_slot"],
            values["width"],
            values["height"],
            values["channels"],
            values["row_bytes"],
            values["frame_index"],
            values["captured_at_ns"],
            values["published_at_ns"],
            values["byte_count"],
        )
        self._map[:HEADER_SIZE] = payload.ljust(HEADER_SIZE, b"\0")

    def publish(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        captured_at_ns: int | None = None,
    ) -> int:
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] != self.channels or array.dtype != np.uint8:
            raise ValueError(f"Preview frame must be HxWx{self.channels} uint8")
        height, width = array.shape[:2]
        if width > self.max_width or height > self.max_height:
            raise ValueError(
                f"Preview frame {width}x{height} exceeds shared-memory capacity "
                f"{self.max_width}x{self.max_height}"
            )
        contiguous = np.ascontiguousarray(array)
        byte_count = int(contiguous.nbytes)
        captured_ns = time.monotonic_ns() if captured_at_ns is None else int(captured_at_ns)
        next_slot = 1 - self._active_slot
        writing_sequence = self._sequence + 1
        self._write_header(
            sequence=writing_sequence,
            active_slot=self._active_slot,
            width=0,
            height=0,
            channels=self.channels,
            row_bytes=0,
            frame_index=int(frame_index),
            captured_at_ns=captured_ns,
            published_at_ns=0,
            byte_count=0,
        )
        offset = HEADER_SIZE + (next_slot * self.slot_bytes)
        # mmap accepts a byte-oriented buffer directly. Avoid materializing a
        # temporary bytes object before the shared-memory copy; preview frames
        # are already C-contiguous after the normalization above.
        self._map[offset : offset + byte_count] = memoryview(contiguous).cast("B")
        published_ns = max(time.monotonic_ns(), self._last_published_at_ns + 1)
        self._last_published_at_ns = published_ns
        self._sequence = writing_sequence + 1
        self._active_slot = next_slot
        self._write_header(
            sequence=self._sequence,
            active_slot=self._active_slot,
            width=width,
            height=height,
            channels=self.channels,
            row_bytes=int(contiguous.strides[0]),
            frame_index=int(frame_index),
            captured_at_ns=captured_ns,
            published_at_ns=published_ns,
            byte_count=byte_count,
        )
        return self._sequence

    def close(self, *, unlink: bool = False) -> None:
        self._map.close()
        self._file.close()
        if unlink:
            self.path.unlink(missing_ok=True)

    def __enter__(self) -> "PreviewStreamWriter":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


class PreviewStreamReader:
    def __init__(self, slot_id: str, *, ipc_dir: Path | None = None) -> None:
        self.slot_id = str(slot_id).upper()
        self.ipc_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.path = self.ipc_dir / STREAM_FILENAME.format(slot_id=self.slot_id)
        self._stream = None

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _get_stream(self):
        if self._stream is not None:
            try:
                if self.path.exists() and os.stat(self.path).st_ino == os.fstat(self._stream.fileno()).st_ino:
                    return self._stream
            except (OSError, ValueError):
                pass
            self.close()
        if self.path.exists():
            try:
                self._stream = self.path.open("rb", buffering=0)
                return self._stream
            except (OSError, ValueError):
                self._stream = None
        return None

    @staticmethod
    def _decode_header(payload: bytes) -> tuple[int, ...] | None:
        if len(payload) < _HEADER.size:
            return None
        values = _HEADER.unpack(payload[: _HEADER.size])
        magic, version, header_size = values[:3]
        if magic != MAGIC or version != VERSION or header_size != HEADER_SIZE:
            return None
        return values[3:]

    def read(
        self,
        *,
        retries: int = 2,
        after_sequence: int | None = None,
        after_published_at_ns: int | None = None,
    ) -> PreviewFrame | None:
        try:
            stream = self._get_stream()
            if stream is None:
                return None
            size = os.fstat(stream.fileno()).st_size
            if size <= HEADER_SIZE:
                return None
            for _ in range(max(1, retries + 1)):
                stream.seek(0)
                before_bytes = stream.read(HEADER_SIZE)
                before = self._decode_header(before_bytes)
                if before is None:
                    return None
                (
                    sequence,
                    active_slot,
                    width,
                    height,
                    channels,
                    row_bytes,
                    frame_index,
                    captured_at_ns,
                    published_at_ns,
                    byte_count,
                ) = before
                if sequence == 0 or sequence % 2 or active_slot >= SLOT_COUNT:
                    continue
                if (
                    after_sequence is not None
                    and sequence == after_sequence
                    and (
                        after_published_at_ns is None
                        or published_at_ns == after_published_at_ns
                    )
                ):
                    return None
                if min(width, height, channels, row_bytes, byte_count, published_at_ns) <= 0:
                    return None
                slot_bytes = (size - HEADER_SIZE) // SLOT_COUNT
                if byte_count > slot_bytes or byte_count != height * row_bytes:
                    return None
                offset = HEADER_SIZE + (active_slot * slot_bytes)
                stream.seek(offset)
                pixels = stream.read(byte_count)
                stream.seek(0)
                after_bytes = stream.read(HEADER_SIZE)
                if before_bytes != after_bytes or len(pixels) != byte_count:
                    continue
                packed_width = row_bytes // channels
                if packed_width < width:
                    return None
                array = np.frombuffer(pixels, dtype=np.uint8).reshape(height, packed_width, channels)
                frame = np.ascontiguousarray(array[:, :width, :])
                return PreviewFrame(
                    slot_id=self.slot_id,
                    sequence=sequence,
                    frame_index=frame_index,
                    captured_at_ns=captured_at_ns,
                    published_at_ns=published_at_ns,
                    frame=frame,
                )
        except (FileNotFoundError, OSError, ValueError):
            self.close()
            return None
        return None


def write_status(payload: dict[str, Any], *, ipc_dir: Path | None = None) -> Path:
    target_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / STATUS_FILENAME
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    document = {
        "schema_version": VERSION,
        "published_at_monotonic_ns": time.monotonic_ns(),
        **payload,
    }
    temporary.write_text(json.dumps(document, separators=(",", ":")), encoding="utf-8")
    temporary.replace(target)
    return target


def read_status(*, ipc_dir: Path | None = None, max_age_seconds: float | None = None) -> dict[str, Any] | None:
    target_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
    try:
        payload = json.loads((target_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    if payload.get("schema_version") != VERSION:
        return None
    published_at_ns = int(payload.get("published_at_monotonic_ns") or 0)
    if published_at_ns <= 0:
        return None
    if max_age_seconds is not None and max_age_seconds <= 0:
        return None
    age_seconds = max(0.0, (time.monotonic_ns() - published_at_ns) / 1_000_000_000.0)
    payload["age_seconds"] = age_seconds
    if max_age_seconds is not None and age_seconds > max_age_seconds:
        return None
    return payload


def remove_ipc_files(*, ipc_dir: Path | None = None) -> None:
    target_dir = default_ipc_dir() if ipc_dir is None else Path(ipc_dir)
    for slot_id in ("A", "B"):
        (target_dir / STREAM_FILENAME.format(slot_id=slot_id)).unlink(missing_ok=True)
    (target_dir / STATUS_FILENAME).unlink(missing_ok=True)
