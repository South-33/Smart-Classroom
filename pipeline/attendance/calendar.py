from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

from pipeline.recording.library import (
    CATALOG_SEMANTICS_VERSION,
    RecordingLibrary,
)
from pipeline.recording.writer import load_manifest
from pipeline.runtime.site_time import SITE_UTC_OFFSET_HOURS


class AttendanceCalendar:
    """Disposable compact index, owned by the remote bridge, never the engine.

    Keep only each manifest's fingerprint and inside-evidence labels. Reuse the
    recording browser's semantics, but don't rebuild coverage, moments and
    per-person statistics for unchanged footage on every calendar request.
    """

    def __init__(self, library: RecordingLibrary, journal_path: Path, cache_dir: Path | None = None):
        self.library = library
        self.journal_path = journal_path
        self.cache_dir = cache_dir or Path.home() / ".cache" / "smartcampus" / "attendance-calendar"
        self._lock = threading.Lock()
        self._month_cache: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()

    def _generation(self, root: Path) -> str:
        recording = self.library._store_generation(root)
        journal_parts: list[str] = []
        for path in (self.journal_path, Path(f"{self.journal_path}-wal")):
            try:
                stat = path.stat()
                journal_parts.append(f"{path.name}:{stat.st_mtime_ns}:{stat.st_size}")
            except OSError:
                journal_parts.append(f"{path.name}:missing")
        journal = "|".join(journal_parts)
        return f"{recording}:{journal}"

    def month(self, month: str) -> dict[str, Any]:
        month = self.library._validate_month(month)
        root = self.library.root()
        generation = self._generation(root)
        with self._lock:
            cached = self._month_cache.get(month)
            if cached is not None and cached[0] == generation:
                self._month_cache.move_to_end(month)
                return cached[1]

        year, month_number = map(int, month.split("-"))
        next_year = year + (month_number == 12)
        next_month = month_number % 12 + 1
        start, _unused = self.library.day_bounds(f"{year:04d}-{month_number:02d}-01")
        end, _unused = self.library.day_bounds(f"{next_year:04d}-{next_month:02d}-01")
        labels: dict[str, set[str]] = {}
        errors: list[str] = []
        # An indexed SQL projection replaces downloading an entire month's
        # event bodies. Keep the journal live; updates/deletions need no TTL.
        if self.journal_path.exists():
            try:
                with closing(sqlite3.connect(f"{self.journal_path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
                    rows = db.execute(
                        "SELECT DISTINCT date(occurred_at, 'unixepoch', ?), TRIM(identity_label) "
                        "FROM attendance_events WHERE occurred_at >= ? AND occurred_at < ? "
                        "AND kind IN ('entered', 'exited') AND TRIM(identity_label) != ''",
                        (f"{SITE_UTC_OFFSET_HOURS:+d} hours", start, end),
                    )
                    for day, label in rows:
                        labels.setdefault(day, set()).add(label)
            except (OSError, sqlite3.Error):
                errors.append("Attendance journal could not be read")
        if not root.is_dir():
            errors.append("Recording archive is unavailable")
        else:
            try:
                with self._lock:
                    saved = self._recording_labels(root, month)
                for day, people in saved.items():
                    labels.setdefault(day, set()).update(people)
            except (OSError, ValueError, TypeError, KeyError):
                errors.append("Recording calendar could not be read")
        payload = {
            "available": not errors,
            "month": month,
            "days": [{"date": day, "labels": sorted(people)} for day, people in sorted(labels.items())],
            **({"error": "; ".join(errors)} if errors else {}),
        }
        if payload["available"]:
            with self._lock:
                self._month_cache[month] = (generation, payload)
                self._month_cache.move_to_end(month)
                while len(self._month_cache) > 6:
                    self._month_cache.popitem(last=False)
        return payload

    def _recording_labels(self, root: Path, month: str) -> dict[str, set[str]]:
        root_key = hashlib.sha256(str(root).encode()).hexdigest()[:16]
        cache_file = self.cache_dir / f"{root_key}-{month}.json"
        corrections, correction_revision = self.library._manual_identity_state(
            self.journal_path
        )
        previous: dict[str, Any] = {}
        try:
            stored = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                stored.get("version") == CATALOG_SEMANTICS_VERSION
                and stored.get("correction_revision") == correction_revision
            ):
                previous = stored["manifests"]
                if not isinstance(previous, dict):
                    previous = {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        current = {}
        labels: dict[str, set[str]] = {}
        # A direct stat avoids opening every session directory just to glob its
        # one known manifest filename.
        prefix = month.replace("-", "")
        with os.scandir(root) as sessions:
            paths = [Path(session.path) / "manifest.json" for session in sessions
                     if session.name.startswith(prefix) and len(session.name) > 8
                     and session.name[8] == "_" and session.name[:8].isdigit()]
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue  # Retention may remove a file during discovery.
            signature = [stat.st_mtime_ns, stat.st_size]
            cached = previous.get(path.parent.name)
            if (
                not isinstance(cached, dict)
                or cached.get("signature") != signature
                or not isinstance(cached.get("date"), str)
                or not cached["date"].startswith(month)
                or not isinstance(cached.get("labels"), list)
                or not all(isinstance(label, str) for label in cached["labels"])
            ):
                try:
                    manifest = load_manifest(path.parent)
                except FileNotFoundError:
                    continue  # Retention may remove a file after stat().
                stamp = path.parent.name[:8]
                if len(stamp) != 8 or not stamp.isdigit():
                    raise ValueError("Recording session date is invalid")
                cached = {
                    "signature": signature,
                    "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}",
                    "labels": self.library.inside_identity_labels(
                        manifest,
                        manual_corrections=corrections,
                    ),
                }
            current[path.parent.name] = cached
            labels.setdefault(cached["date"], set()).update(cached["labels"])
        if current != previous:
            # Cache failure must not make otherwise readable attendance fail.
            temporary: Path | None = None
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                temporary = cache_file.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(
                    json.dumps(
                        {
                            "version": CATALOG_SEMANTICS_VERSION,
                            "correction_revision": correction_revision,
                            "manifests": current,
                        },
                        separators=(",", ":"),
                    ),
                    encoding="utf-8",
                )
                temporary.replace(cache_file)
                for old in sorted(self.cache_dir.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[24:]:
                    old.unlink(missing_ok=True)
            except OSError:
                pass
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return labels
