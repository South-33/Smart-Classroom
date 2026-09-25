from __future__ import annotations

import gzip
from pathlib import Path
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
