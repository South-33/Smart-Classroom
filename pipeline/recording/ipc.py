from __future__ import annotations

import mmap
import os
import struct
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

import msgpack
import numpy as np

from pipeline.runtime.ipc_paths import default_ipc_dir


MAGIC = b"SCRI"
VERSION = 2
HEADER_SIZE = 160
SLOT_COUNT = 2
DEFAULT_MAX_WIDTH = 960
DEFAULT_MAX_HEIGHT = 540
DEFAULT_CHANNELS = 3
DEFAULT_MAX_METADATA_BYTES = 256 * 1024
STREAM_FILENAME = "recording_{slot_id}.shm"
REQUEST_FILENAME = "recording.request"


def _encode_metadata(metadata: Mapping[str, Any]) -> bytes:
    """Encode transient IPC metadata without changing Python scalar semantics."""
    return msgpack.packb(dict(metadata), use_bin_type=True)


def _decode_metadata(payload: bytes) -> dict[str, Any]:
    if not payload:
        return {}
    decoded = msgpack.unpackb(payload, raw=False)
    if not isinstance(decoded, dict):
        raise ValueError("Recording metadata payload must decode to an object")
    return decoded


def _pairing_metadata(payload: bytes) -> dict[str, Any]:
    """Inspect IPC v2 without building a Python object for every track and pose."""
    reader = msgpack.Unpacker(raw=False, read_size=len(payload), max_buffer_size=len(payload))
    reader.feed(payload)
    controls = {}
    for _ in range(reader.read_map_header()):
        key = reader.unpack()
        if not isinstance(key, (str, bytes)):
            raise ValueError("Invalid recording metadata key")
        if key in ("engine_run_id", "dispatch_id", "request_token", "recording_available"):
            controls[key] = reader.unpack()
        else:
            reader.skip()
    if reader.tell() != len(payload):
        raise ValueError("Trailing bytes in recording metadata")
    return controls


def request_recording_pair(ipc_dir: Path) -> int:
    """Coalesce client demand into one notification; never queue camera frames."""
    # The timestamp is an opaque change token, not a camera clock. Concurrent
    # clients may coalesce requests because the same fresh pair serves them.
    path = Path(ipc_dir) / REQUEST_FILENAME
    try:
        path.touch()
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return path.stat().st_mtime_ns


# magic, version, header size, sequence, active slot, width, height, channels,
# row bytes, frame index, captured ns, published ns, frame bytes, metadata bytes
_HEADER = struct.Struct("<4sHHQIIIIIIQQQI")


def default_recording_ipc_dir() -> Path:
    return default_ipc_dir()


@dataclass(frozen=True)
class RecordingFrame:
    slot_id: str
    sequence: int
    frame_index: int
    captured_at_ns: int
    published_at_ns: int
    frame: np.ndarray
    metadata: dict[str, Any]
    _packed_metadata: bytes | None = field(default=None, repr=False)

    def for_writer(self) -> RecordingFrame:
        """Expand selected evidence from owned bytes, never from a reused IPC slot."""
        if self._packed_metadata is None:
            return self
        try:
            metadata = _decode_metadata(self._packed_metadata)
        except (ValueError, msgpack.exceptions.UnpackException) as exc:
            raise ValueError("Invalid buffered recording metadata") from exc
        return replace(self, metadata=metadata, _packed_metadata=None)

    @property
    def age_seconds(self) -> float:
        return max(0.0, (time.monotonic_ns() - self.published_at_ns) / 1_000_000_000.0)


class RecordingStreamWriter:
    """Atomically publish one clean recording frame plus exact frame metadata."""

    def __init__(
        self,
        slot_id: str,
        *,
        ipc_dir: Path | None = None,
        max_width: int = DEFAULT_MAX_WIDTH,
        max_height: int = DEFAULT_MAX_HEIGHT,
        channels: int = DEFAULT_CHANNELS,
        max_metadata_bytes: int = DEFAULT_MAX_METADATA_BYTES,
    ) -> None:
        self.slot_id = str(slot_id).upper()
        self.ipc_dir = default_recording_ipc_dir() if ipc_dir is None else Path(ipc_dir)
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self.channels = int(channels)
        self.max_metadata_bytes = int(max_metadata_bytes)
        if min(self.max_width, self.max_height, self.channels, self.max_metadata_bytes) <= 0:
            raise ValueError("Recording shared-memory dimensions must be positive")
        self.frame_capacity = self.max_width * self.max_height * self.channels
        self.slot_bytes = self.frame_capacity + self.max_metadata_bytes
        self.path = self.ipc_dir / STREAM_FILENAME.format(slot_id=self.slot_id)
        self._file = self.path.open("w+b", buffering=0)
        self._file.truncate(HEADER_SIZE + SLOT_COUNT * self.slot_bytes)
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
            frame_bytes=0,
            metadata_bytes=0,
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
            values["frame_bytes"],
            values["metadata_bytes"],
        )
        self._map[:HEADER_SIZE] = payload.ljust(HEADER_SIZE, b"\0")

    def publish(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        captured_at_ns: int,
        metadata: Mapping[str, Any],
    ) -> int:
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] != self.channels or array.dtype != np.uint8:
            raise ValueError(f"Recording frame must be HxWx{self.channels} uint8")
        height, width = array.shape[:2]
        if width > self.max_width or height > self.max_height:
            raise ValueError(
                f"Recording frame {width}x{height} exceeds shared-memory capacity "
                f"{self.max_width}x{self.max_height}"
            )
        contiguous = np.ascontiguousarray(array)
        frame_bytes = int(contiguous.nbytes)
        encoded_metadata = _encode_metadata(metadata)
        metadata_bytes = len(encoded_metadata)
        if metadata_bytes > self.max_metadata_bytes:
            raise ValueError(
                f"Recording metadata is {metadata_bytes} bytes; limit is {self.max_metadata_bytes}"
            )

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
            captured_at_ns=int(captured_at_ns),
            published_at_ns=0,
            frame_bytes=0,
            metadata_bytes=0,
        )
        slot_offset = HEADER_SIZE + next_slot * self.slot_bytes
        self._map[slot_offset : slot_offset + frame_bytes] = memoryview(contiguous).cast("B")
        metadata_offset = slot_offset + self.frame_capacity
        self._map[metadata_offset : metadata_offset + metadata_bytes] = encoded_metadata
        published_at_ns = time.monotonic_ns()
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
            captured_at_ns=int(captured_at_ns),
            published_at_ns=published_at_ns,
            frame_bytes=frame_bytes,
            metadata_bytes=metadata_bytes,
        )
        return self._sequence

    def close(self, *, unlink: bool = False) -> None:
        self._map.close()
        self._file.close()
        if unlink:
            self.path.unlink(missing_ok=True)


class RecordingStreamReader:
    def __init__(self, slot_id: str, *, ipc_dir: Path | None = None) -> None:
        self.slot_id = str(slot_id).upper()
        self.ipc_dir = default_recording_ipc_dir() if ipc_dir is None else Path(ipc_dir)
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
                if os.stat(self.path).st_ino == os.fstat(self._stream.fileno()).st_ino:
                    return self._stream
            except (OSError, ValueError):
                pass
            self.close()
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
        buffer: bytearray | None = None,
        allocate_reusable: bool = False,
        for_lookback: bool = False,
    ) -> RecordingFrame | None:
        """A lookback read exposes pairing fields; call for_writer() before saving."""
        try:
            stream = self._get_stream()
            if stream is None:
                return None
            size = os.fstat(stream.fileno()).st_size
            if size <= HEADER_SIZE:
                return None
            slot_bytes = (size - HEADER_SIZE) // SLOT_COUNT
            for _ in range(max(1, retries + 1)):
                stream.seek(0)
                before = self._decode_header(stream.read(HEADER_SIZE))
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
                    frame_bytes,
                    metadata_bytes,
                ) = before
                if sequence == 0 or sequence % 2 or active_slot >= SLOT_COUNT:
                    continue
                if after_sequence is not None and sequence == after_sequence:
                    return None
                if min(width, height, channels, row_bytes, frame_bytes, published_at_ns) <= 0:
                    return None
                frame_capacity = width * height * channels
                if frame_bytes != height * row_bytes or frame_bytes != frame_capacity:
                    return None
                max_frame_capacity = slot_bytes - DEFAULT_MAX_METADATA_BYTES
                if frame_bytes > max_frame_capacity or metadata_bytes > DEFAULT_MAX_METADATA_BYTES:
                    return None
                slot_offset = HEADER_SIZE + active_slot * slot_bytes
                stream.seek(slot_offset)
                if buffer is not None and len(buffer) == frame_bytes:
                    if stream.readinto(buffer) != frame_bytes:
                        continue
                    frame_backing: bytearray | bytes = buffer
                elif allocate_reusable:
                    reusable = bytearray(frame_bytes)
                    if stream.readinto(reusable) != frame_bytes:
                        continue
                    frame_backing = reusable
                else:
                    frame_payload = stream.read(frame_bytes)
                    if len(frame_payload) != frame_bytes:
                        continue
                    frame_backing = frame_payload
                metadata_offset = slot_offset + max_frame_capacity
                stream.seek(metadata_offset)
                metadata_payload = stream.read(metadata_bytes)
                stream.seek(0)
                after = self._decode_header(stream.read(HEADER_SIZE))
                if after != before:
                    continue
                # Construct the HxWxC view directly on the backing buffer so
                # frame.base is the bytes/bytearray owner (no intermediate 1D view).
                frame = np.ndarray(
                    (height, width, channels),
                    dtype=np.uint8,
                    buffer=frame_backing,
                )
                if len(metadata_payload) != metadata_bytes:
                    continue
                # Empty scenes cost less to decode once than to parse in two stages.
                packed = metadata_payload if for_lookback and metadata_bytes >= 1024 else None
                metadata = _pairing_metadata(packed) if packed else _decode_metadata(metadata_payload)
                return RecordingFrame(
                    slot_id=self.slot_id,
                    sequence=int(sequence),
                    frame_index=int(frame_index),
                    captured_at_ns=int(captured_at_ns),
                    published_at_ns=int(published_at_ns),
                    frame=frame,
                    metadata=metadata,
                    _packed_metadata=packed,
                )
        except (OSError, ValueError, msgpack.exceptions.UnpackException):
            self.close()
        return None
