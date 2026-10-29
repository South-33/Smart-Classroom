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
VIDEO_MAGIC = b"SCVM"
VIDEO_VERSION = 1
VIDEO_MAX_INIT_BYTES = 64 * 1024
VIDEO_MAX_FRAGMENT_BYTES = 512 * 1024
VIDEO_STREAM_FILENAME = "encoded_video_{slot_id}.bin"
DEMAND_PREFIX = "media-demand-"

# magic, version, header size, publication sequence, active slot,
# generation bytes, source sequence, frame index, captured ns, published ns,
# jpeg byte count
_HEADER = struct.Struct("<4sHHQI24sQQQQI")
# magic, version, header size, generation bytes, fragment sequence,
# last source frame index, last capture ns, publication ns, frame count,
# init bytes, fragment bytes. Atomic file replacement makes an additional
# publication sequence/double buffer unnecessary for these 0.5 s fragments.
_VIDEO_HEADER = struct.Struct("<4sHH24sQQQQIII")
VIDEO_HEADER_SIZE = _VIDEO_HEADER.size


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


@dataclass(frozen=True, slots=True)
class EncodedVideoFragment:
    slot_id: str
    generation_key: str
    sequence: int
    frame_index: int
    captured_at_ns: int
    published_at_ns: int
    frame_count: int
    init_segment: bytes
    fragment: bytes


class EncodedVideoStreamWriter:
    """Atomically publish the latest independently-decodable MP4 fragment."""

    def __init__(self, slot_id: str, *, ipc_dir: Path) -> None:
        self.slot_id = str(slot_id).upper()
        self.ipc_dir = Path(ipc_dir)
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.ipc_dir / VIDEO_STREAM_FILENAME.format(slot_id=self.slot_id)
        self._generation = b"\0" * 24
        self._init_segment = b""
        self._temporary = self.path.with_suffix(f".{os.getpid()}.tmp")
        self.path.unlink(missing_ok=True)
        self._temporary.unlink(missing_ok=True)

    @staticmethod
    def _generation_bytes(generation_key: str) -> bytes:
        try:
            generation = bytes.fromhex(generation_key)
        except ValueError as exc:
            raise ValueError("encoded video generation must be hexadecimal") from exc
        if len(generation) != 24:
            raise ValueError("encoded video generation must be 24 bytes")
        return generation

    def begin_generation(self, generation_key: str, init_segment: bytes) -> None:
        init = bytes(init_segment)
        if not init or len(init) > VIDEO_MAX_INIT_BYTES:
            raise ValueError("encoded video init segment size is invalid")
        self._generation = self._generation_bytes(generation_key)
        self._init_segment = init
        # Do not let a reader serve the previous encoder generation while the
        # first fragment of the new generation is still being produced.
        self.path.unlink(missing_ok=True)

    def publish(self, item: EncodedVideoFragment) -> None:
        fragment = bytes(item.fragment)
        if not fragment or len(fragment) > VIDEO_MAX_FRAGMENT_BYTES:
            raise ValueError("encoded video fragment size is invalid")
        if item.frame_count <= 0:
            raise ValueError("encoded video fragment frame count must be positive")
        generation = self._generation_bytes(item.generation_key)
        if generation != self._generation or not self._init_segment:
            raise ValueError("encoded video fragment generation is not initialized")
        header = _VIDEO_HEADER.pack(
            VIDEO_MAGIC,
            VIDEO_VERSION,
            VIDEO_HEADER_SIZE,
            self._generation,
            int(item.sequence),
            int(item.frame_index),
            int(item.captured_at_ns),
            int(item.published_at_ns),
            int(item.frame_count),
            len(self._init_segment),
            len(fragment),
        )
        self._temporary.write_bytes(header + self._init_segment + fragment)
        for attempt in range(5):
            try:
                self._temporary.replace(self.path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.002)

    def close(self, *, unlink: bool = False) -> None:
        self._temporary.unlink(missing_ok=True)
        if unlink:
            self.path.unlink(missing_ok=True)


class EncodedVideoStreamReader:
    """Read and cache the atomically-published latest video fragment."""

    def __init__(self, slot_id: str, *, ipc_dir: Path) -> None:
        self.slot_id = str(slot_id).upper()
        self.path = Path(ipc_dir) / VIDEO_STREAM_FILENAME.format(slot_id=self.slot_id)
        self._stamp: tuple[int, int, int] | None = None
        self._latest: EncodedVideoFragment | None = None

    def close(self) -> None:
        self._stamp = None
        self._latest = None

    def read(self) -> EncodedVideoFragment | None:
        try:
            stat = self.path.stat()
            path_stamp = (int(stat.st_ino), int(stat.st_mtime_ns), int(stat.st_size))
            if path_stamp == self._stamp:
                return self._latest
            with self.path.open("rb", buffering=0) as stream:
                opened = os.fstat(stream.fileno())
                stamp = (int(opened.st_ino), int(opened.st_mtime_ns), int(opened.st_size))
                payload = stream.read()
            if len(payload) < VIDEO_HEADER_SIZE:
                return None
            (
                magic,
                version,
                header_size,
                generation,
                fragment_sequence,
                frame_index,
                captured_at_ns,
                published_at_ns,
                frame_count,
                init_count,
                fragment_count,
            ) = _VIDEO_HEADER.unpack(payload[:VIDEO_HEADER_SIZE])
            if (
                magic != VIDEO_MAGIC
                or version != VIDEO_VERSION
                or header_size != VIDEO_HEADER_SIZE
                or fragment_sequence <= 0
                or frame_count <= 0
                or not 0 < init_count <= VIDEO_MAX_INIT_BYTES
                or not 0 < fragment_count <= VIDEO_MAX_FRAGMENT_BYTES
                or len(payload) != VIDEO_HEADER_SIZE + init_count + fragment_count
            ):
                return None
            init_end = VIDEO_HEADER_SIZE + init_count
            latest = EncodedVideoFragment(
                slot_id=self.slot_id,
                generation_key=generation.hex(),
                sequence=int(fragment_sequence),
                frame_index=int(frame_index),
                captured_at_ns=int(captured_at_ns),
                published_at_ns=int(published_at_ns),
                frame_count=int(frame_count),
                init_segment=payload[VIDEO_HEADER_SIZE:init_end],
                fragment=payload[init_end:],
            )
            self._stamp = stamp
            self._latest = latest
            return latest
        except (FileNotFoundError, OSError, ValueError):
            return None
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
        if normalized not in {"camera-a", "camera-b", "terminal"}:
            raise ValueError("media demand kind must be camera-a, camera-b or terminal")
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
