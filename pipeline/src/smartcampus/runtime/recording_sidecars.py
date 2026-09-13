from __future__ import annotations

import gzip
from pathlib import Path
import shutil
from typing import BinaryIO, TextIO


SAMPLES_JSONL = "samples.jsonl"
SAMPLES_JSONL_GZ = "samples.jsonl.gz"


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
    return path.open("rb", buffering=0)


def compress_closed_jsonl(path: Path, *, compresslevel: int = 3) -> dict[str, int | str]:
    """Losslessly gzip a closed JSONL file and atomically publish the result.

    The source is deleted only after the complete gzip member has been flushed
    and atomically moved into place. A failed compression therefore leaves the
    original capture untouched.
    """

    source = Path(path)
    if source.suffix.casefold() == ".gz":
        size = source.stat().st_size
        return {
            "codec": "gzip",
            "uncompressed_bytes": size,
            "compressed_bytes": size,
        }
    if not source.is_file():
        raise FileNotFoundError(source)
    target = source.with_name(source.name + ".gz")
    temporary = target.with_name(target.name + ".tmp")
    temporary.unlink(missing_ok=True)
    original_size = source.stat().st_size
    try:
        with source.open("rb") as input_stream, temporary.open("wb") as raw_output:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                compresslevel=int(compresslevel),
                fileobj=raw_output,
                mtime=0,
            ) as output_stream:
                shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
        temporary.replace(target)
        compressed_size = target.stat().st_size
        source.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "codec": "gzip",
        "uncompressed_bytes": original_size,
        "compressed_bytes": compressed_size,
    }
