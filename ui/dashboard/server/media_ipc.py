from __future__ import annotations

import json
import mmap
import os
from dataclasses import dataclass
from pathlib import Path
import struct
import time
from typing import Any


MAGIC = b"SCJE"
VERSION = 1
HEADER_SIZE = 256
SLOT_COUNT = 2
MAX_JPEG_BYTES = 4 * 1024 * 1024
MEDIA_STATUS_FILENAME = "media-status.json"
STREAM_FILENAME = "encoded_preview_{slot_id}.shm"
DEMAND_PREFIX = "media-demand-"

# magic, version, header size, publication sequence, active slot,
# generation bytes, source sequence, frame index, captured ns, published ns,
# jpeg byte count
_HEADER = struct.Struct("<4sHHQI24sQQQQI")


@dataclass(frozen=True, slots=True)
class EncodedPreview:
    slot_id: str
    generation_key: str
    sequence: int
    frame_index: int
    captured_at_ns: int
    published_at_ns: int
    jpeg: bytes


class EncodedPreviewStreamWriter:
    """Publish one latest JPEG representation through a bounded double buffer."""

    def __init__(self, slot_id: str, *, ipc_dir: Path) -> None:
        self.slot_id = str(slot_id).upper()
        self.ipc_dir = Path(ipc_dir)
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.ipc_dir / STREAM_FILENAME.format(slot_id=self.slot_id)
        self.slot_bytes = MAX_JPEG_BYTES
        self._file = self.path.open("w+b", buffering=0)
        self._file.truncate(HEADER_SIZE + SLOT_COUNT * self.slot_bytes)
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_WRITE)
        self._publication_sequence = 0
        self._active_slot = 0
        self._write_header(
            publication_sequence=0,
            active_slot=0,
            generation=b"\0" * 24,
            source_sequence=0,
            frame_index=0,
            captured_at_ns=0,
            published_at_ns=0,
            byte_count=0,
        )

    def _write_header(self, **values: Any) -> None:
        payload = _HEADER.pack(
            MAGIC,
            VERSION,
            HEADER_SIZE,
            int(values["publication_sequence"]),
            int(values["active_slot"]),
            bytes(values["generation"]),
            int(values["source_sequence"]),
            int(values["frame_index"]),
            int(values["captured_at_ns"]),
            int(values["published_at_ns"]),
            int(values["byte_count"]),
        )
        self._map[:HEADER_SIZE] = payload.ljust(HEADER_SIZE, b"\0")

    def publish(self, item: EncodedPreview) -> None:
        jpeg = bytes(item.jpeg)
        if not jpeg or len(jpeg) > self.slot_bytes:
            raise ValueError("encoded preview JPEG size is invalid")
        try:
            generation = bytes.fromhex(item.generation_key)
        except ValueError as exc:
            raise ValueError("encoded preview generation must be hexadecimal") from exc
        if len(generation) != 24:
            raise ValueError("encoded preview generation must be 24 bytes")

        next_slot = 1 - self._active_slot
        writing_sequence = self._publication_sequence + 1
        self._write_header(
            publication_sequence=writing_sequence,
            active_slot=self._active_slot,
            generation=b"\0" * 24,
            source_sequence=0,
            frame_index=0,
            captured_at_ns=0,
            published_at_ns=0,
            byte_count=0,
        )
        offset = HEADER_SIZE + next_slot * self.slot_bytes
        self._map[offset : offset + len(jpeg)] = jpeg
        self._publication_sequence = writing_sequence + 1
        self._active_slot = next_slot
        self._write_header(
            publication_sequence=self._publication_sequence,
            active_slot=self._active_slot,
            generation=generation,
            source_sequence=item.sequence,
            frame_index=item.frame_index,
            captured_at_ns=item.captured_at_ns,
            published_at_ns=item.published_at_ns,
            byte_count=len(jpeg),
        )

    def close(self, *, unlink: bool = False) -> None:
        self._map.close()
        self._file.close()
        if unlink:
            self.path.unlink(missing_ok=True)


class EncodedPreviewStreamReader:
    """Read the current complete JPEG without queueing older publications."""

    def __init__(self, slot_id: str, *, ipc_dir: Path) -> None:
        self.slot_id = str(slot_id).upper()
        self.path = Path(ipc_dir) / STREAM_FILENAME.format(slot_id=self.slot_id)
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

    def read(self) -> EncodedPreview | None:
        try:
            stream = self._get_stream()
            if stream is None:
                return None
            size = os.fstat(stream.fileno()).st_size
            if size < HEADER_SIZE + SLOT_COUNT * MAX_JPEG_BYTES:
                return None
            for _ in range(3):
                stream.seek(0)
                before_bytes = stream.read(HEADER_SIZE)
                if len(before_bytes) < _HEADER.size:
                    return None
                values = _HEADER.unpack(before_bytes[: _HEADER.size])
                (
                    magic,
                    version,
                    header_size,
                    publication_sequence,
                    active_slot,
                    generation,
                    source_sequence,
                    frame_index,
                    captured_at_ns,
                    published_at_ns,
                    byte_count,
                ) = values
                if (
                    magic != MAGIC
                    or version != VERSION
                    or header_size != HEADER_SIZE
                    or publication_sequence == 0
                    or publication_sequence % 2
                    or active_slot >= SLOT_COUNT
                    or not 0 < byte_count <= MAX_JPEG_BYTES
                ):
                    continue
                offset = HEADER_SIZE + active_slot * MAX_JPEG_BYTES
                stream.seek(offset)
                jpeg = stream.read(byte_count)
                stream.seek(0)
                after_bytes = stream.read(HEADER_SIZE)
                if before_bytes != after_bytes or len(jpeg) != byte_count:
                    continue
                return EncodedPreview(
                    slot_id=self.slot_id,
                    generation_key=generation.hex(),
                    sequence=int(source_sequence),
                    frame_index=int(frame_index),
                    captured_at_ns=int(captured_at_ns),
                    published_at_ns=int(published_at_ns),
                    jpeg=jpeg,
                )
        except (FileNotFoundError, OSError, ValueError):
            self.close()
        return None


class MediaDemand:
    """Use tiny mtime leases so authority processes can wake one media owner."""

    def __init__(self, *, ipc_dir: Path, consumer: str) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.consumer = "".join(
            character for character in str(consumer).lower() if character.isalnum() or character in "-_"
        ) or "client"
        self._last_touch: dict[str, float] = {}

    def request(self, kind: str) -> None:
        normalized = str(kind).strip().lower()
        if normalized not in {"camera", "terminal"}:
            raise ValueError("media demand kind must be camera or terminal")
        now = time.monotonic()
        if now - self._last_touch.get(normalized, 0.0) < 0.5:
            return
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        path = self.ipc_dir / f"{DEMAND_PREFIX}{normalized}-{self.consumer}.signal"
        path.touch(exist_ok=True)
        self._last_touch[normalized] = now


def media_demand_active(
    ipc_dir: Path,
    kind: str,
    *,
    max_age_seconds: float = 2.5,
) -> bool:
    now_ns = time.time_ns()
    max_age_ns = int(max(0.1, float(max_age_seconds)) * 1_000_000_000)
    for path in Path(ipc_dir).glob(f"{DEMAND_PREFIX}{kind}-*.signal"):
        try:
            if now_ns - path.stat().st_mtime_ns <= max_age_ns:
                return True
        except OSError:
            continue
    return False


def media_consumer_active(
    ipc_dir: Path,
    kind: str,
    consumer: str,
    *,
    max_age_seconds: float = 2.5,
) -> bool:
    normalized = "".join(
        character
        for character in str(consumer).lower()
        if character.isalnum() or character in "-_"
    ) or "client"
    path = Path(ipc_dir) / f"{DEMAND_PREFIX}{kind}-{normalized}.signal"
    try:
        age_ns = time.time_ns() - path.stat().st_mtime_ns
    except OSError:
        return False
    return age_ns <= int(max(0.1, float(max_age_seconds)) * 1_000_000_000)


def write_media_status(ipc_dir: Path, payload: dict[str, Any]) -> None:
    target_dir = Path(ipc_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / MEDIA_STATUS_FILENAME
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    document = {
        "schema_version": VERSION,
        "published_at_monotonic_ns": time.monotonic_ns(),
        **payload,
    }
    serialized = json.dumps(document, separators=(",", ":"))
    temporary.write_text(serialized, encoding="utf-8")
    try:
        temporary.replace(target)
    except PermissionError:
        # Windows can briefly deny replacement while another thread has the
        # status file open for reading.  Status is advisory and readers already
        # tolerate a transient partial/invalid document, so fall back to an
        # in-place write instead of losing the update.  Linux keeps the atomic
        # replace path used in production.
        target.write_text(serialized, encoding="utf-8")
        temporary.unlink(missing_ok=True)


def read_media_status(
    ipc_dir: Path,
    *,
    max_age_seconds: float = 3.0,
) -> dict[str, Any] | None:
    try:
        payload = json.loads((Path(ipc_dir) / MEDIA_STATUS_FILENAME).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    if payload.get("schema_version") != VERSION:
        return None
    published_at_ns = int(payload.get("published_at_monotonic_ns") or 0)
    if published_at_ns <= 0:
        return None
    age_seconds = max(0.0, (time.monotonic_ns() - published_at_ns) / 1_000_000_000.0)
    if age_seconds > max_age_seconds:
        return None
    payload["age_seconds"] = age_seconds
    return payload
