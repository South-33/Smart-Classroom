from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any


def default_recorder_status_path() -> Path:
    return Path.home() / ".local" / "state" / "smartcampus" / "recorder" / "status.json"


def read_recorder_status(
    *,
    path: Path | None = None,
    max_age_seconds: float | None = None,
) -> dict[str, Any] | None:
    target = default_recorder_status_path() if path is None else Path(path)
    try:
        stat = target.stat()
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    age_seconds = max(0.0, time.time() - stat.st_mtime)
    if max_age_seconds is not None and age_seconds > max_age_seconds:
        return None
    return {**payload, "age_seconds": age_seconds}
