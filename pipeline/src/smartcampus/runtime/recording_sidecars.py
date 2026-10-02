from __future__ import annotations

import gzip
from pathlib import Path
from typing import BinaryIO, TextIO


SAMPLES_JSONL = "samples.jsonl"
SAMPLES_JSONL_GZ = "samples.jsonl.gz"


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
