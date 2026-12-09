from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shutil
from typing import BinaryIO, TextIO


SAMPLES_JSONL = "samples.jsonl"
SAMPLES_JSONL_GZ = "samples.jsonl.gz"
TRACKS_30FPS_JSONL = "tracks_30fps.jsonl"
TRACKS_30FPS_JSONL_GZ = "tracks_30fps.jsonl.gz"
MIN_COMPRESS_SAMPLES_BYTES = 64 * 1024


def samples_path(session: Path) -> Path:
    plain = session / SAMPLES_JSONL
    return plain if plain.is_file() else session / SAMPLES_JSONL_GZ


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
