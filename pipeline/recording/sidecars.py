from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shutil
from typing import Any, BinaryIO, Mapping, TextIO


SAMPLES_JSONL = "samples.jsonl"
SAMPLES_JSONL_GZ = "samples.jsonl.gz"
TRACKS_30FPS_JSONL = "tracks_30fps.jsonl"
TRACKS_30FPS_JSONL_GZ = "tracks_30fps.jsonl.gz"
MIN_COMPRESS_SAMPLES_BYTES = 64 * 1024


def samples_path(session: Path) -> Path:
    plain = session / SAMPLES_JSONL
    return plain if plain.is_file() else session / SAMPLES_JSONL_GZ


def loads_person_sample(line: str) -> dict[str, Any]:
    """Read recorder evidence without the candidate Passage event history.

    Older sidecars can devote most of a row to tracks.passage, serialized
    last after both camera streams. Skip that tail on the recorder layout.
    Other layouts still discard it after decoding. Callers exporting tracks
    must separately whitelist anonymous fields.
    """
    text = line.rstrip()
    tracks_at = text.find('"tracks":')
    passage_at = text.find('"passage":', tracks_at + 9) if tracks_at >= 0 else -1
    if passage_at >= 0 and text.endswith("}}}"):
        comma = text.rfind(",", tracks_at, passage_at)
        if comma >= 0 and not text[comma + 1:passage_at].strip():
            try:
                prefix = json.loads(text[:comma] + "}}")
            except json.JSONDecodeError:
                pass  # Not the recorder-tail shape.
            else:
                streams = prefix.get("tracks")
                if (isinstance(streams, dict) and "A" in streams and "B" in streams
                        and "A" in prefix and "B" in prefix):
                    return prefix
    row = json.loads(line)
    if isinstance(row, dict) and isinstance(row.get("tracks"), dict):
        row["tracks"].pop("passage", None)
    return row


def recorded_passage_status(status: Any, passage: Any) -> str:
    """Older event-only models emitted confirmations without a status field."""
    if status is not None and str(status).strip():
        return str(status)
    if isinstance(passage, Mapping) and passage.get("shadow") is not True:
        if str(passage.get("mode") or "").casefold() in {"dual_passage", "track_pair", "doorway_flow"}:
            return "confirmed"
    return ""


def camera_evidence_unavailable(row: Mapping[str, Any], side: str) -> bool:
    """Treat explicit camera/model unavailability as unknown evidence, never absence."""

    camera = row.get(side)
    if not isinstance(camera, Mapping):
        return False
    if camera.get("recording_available") is False:
        return True
    signal = camera.get("detector_signal")
    return isinstance(signal, Mapping) and signal.get("usable") is False


def open_jsonl_text(path: Path) -> TextIO:
    """Open one recording JSONL sidecar, plain or gzip-compressed."""

    path = Path(path)
    if path.suffix.casefold() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def open_jsonl_binary(path: Path) -> BinaryIO:
    """Open one recording JSONL sidecar as a seekable binary stream."""

    path = Path(path)
    if path.suffix.casefold() == ".gz":
        return gzip.open(path, "rb")
    # Offset discovery walks many short JSONL rows. The default buffered reader
    # keeps those readline() calls in userspace while preserving exact tell/seek
    # byte offsets. An unbuffered stream turns random overlay seeks into hundreds
    # of tiny file reads on the Jetson.
    return path.open("rb")


def _compress_jsonl_sidecar(
    session: Path,
    *,
    plain_name: str,
    gz_name: str,
    manifest_key: str,
    compresslevel: int = 6,
    min_bytes: int = MIN_COMPRESS_SAMPLES_BYTES,
) -> int:
    session = Path(session)
    plain = session / plain_name
    compressed = session / gz_name
    if compressed.is_file() or not plain.is_file():
        return 0
    try:
        plain_size = plain.stat().st_size
    except OSError:
        return 0
    if plain_size < max(0, int(min_bytes)):
        return 0
    tmp = session / f"{gz_name}.{os.getpid()}.tmp"
    try:
        with plain.open("rb") as src, gzip.open(tmp, "wb", compresslevel=compresslevel) as dst:
            shutil.copyfileobj(src, dst, length=256 * 1024)
        gz_size = tmp.stat().st_size
        if gz_size >= plain_size:
            tmp.unlink(missing_ok=True)
            return 0
        tmp.replace(compressed)
    except OSError:
        tmp.unlink(missing_ok=True)
        return 0

    manifest_path = session / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict):
                manifest[manifest_key] = gz_name
                if isinstance(manifest.get("payload_bytes"), int):
                    manifest["payload_bytes"] = max(0, manifest["payload_bytes"] - (plain_size - gz_size))
                manifest_tmp = manifest_path.with_name(f"manifest.{os.getpid()}.tmp")
                manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                manifest_tmp.replace(manifest_path)
        except (OSError, ValueError, TypeError):
            pass
    plain.unlink(missing_ok=True)
    return max(0, plain_size - gz_size)


def compress_samples_sidecar(
    session: Path,
    *,
    compresslevel: int = 6,
    min_bytes: int = MIN_COMPRESS_SAMPLES_BYTES,
) -> int:
    """Atomically gzip-compress a closed session's samples.jsonl and tracks_30fps.jsonl."""
    reclaimed = _compress_jsonl_sidecar(
        session,
        plain_name=SAMPLES_JSONL,
        gz_name=SAMPLES_JSONL_GZ,
        manifest_key="samples_file",
        compresslevel=compresslevel,
        min_bytes=min_bytes,
    )
    reclaimed += _compress_jsonl_sidecar(
        session,
        plain_name=TRACKS_30FPS_JSONL,
        gz_name=TRACKS_30FPS_JSONL_GZ,
        manifest_key="tracks_30fps_file",
        compresslevel=compresslevel,
        min_bytes=min_bytes,
    )
    return reclaimed
