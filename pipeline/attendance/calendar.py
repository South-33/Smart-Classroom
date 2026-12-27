from __future__ import annotations

from calendar import monthrange
from collections import OrderedDict
from datetime import date, timedelta
import hashlib
from itertools import pairwise
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

from pipeline.attendance.store import named_passages
from pipeline.recording.library import (
    CATALOG_SEMANTICS_VERSION,
    RecordingLibrary,
)
from pipeline.recording.writer import load_manifest


# Campus date, then identity, then confirmed crossings.
Days = dict[str, dict[str, list[tuple[float, str]]]]

_KIND_ORDER = {"entered": 0, "seen_inside": 1, "exited": 2, "seen_outside": 3}
_ENTRY_SETTLE_GRACE_S = 30.0
_OUTSIDE_EXIT_MIN_STAY_S = 15.0


def _completed_visits(events: list[tuple[float, str]]) -> dict[float, float]:
    """Only an adjacent entry and exit on one campus day establish elapsed time."""
    return {
        end: end - start
        for (start, before), (end, after) in pairwise(sorted(events))
        if before == "entered" and after == "exited" and end > start
    }


def _stay(events: list[tuple[float, str]]) -> dict[str, Any]:
    ordered = sorted(events, key=lambda item: (item[0], _KIND_ORDER.get(item[1], 9)))
    open_start: float | None = None
    open_confirmed = False
    entries: list[float] = []
    exits: list[float] = []
    visits: list[float] = []
    unpaired = 0

    for at, kind in ordered:
        if kind == "entered":
            if open_start is not None:
                if not open_confirmed and at - open_start <= _ENTRY_SETTLE_GRACE_S:
                    open_confirmed = True
                else:
                    unpaired += 1
                    entries.append(at)
                    open_start = at
                    open_confirmed = True
            else:
                entries.append(at)
                open_start = at
                open_confirmed = True
        elif kind == "seen_inside":
            if open_start is None:
                entries.append(at)
                open_start = at
                open_confirmed = False
        elif kind == "exited":
            exits.append(at)
            if open_start is not None:
                if at > open_start:
                    visits.append(at - open_start)
                else:
                    unpaired += 1
                open_start = None
                open_confirmed = False
            else:
                unpaired += 1
        elif kind == "seen_outside":
            if open_start is not None and at - open_start >= _OUTSIDE_EXIT_MIN_STAY_S:
                exits.append(at)
                visits.append(at - open_start)
                open_start = None
                open_confirmed = False

    if open_start is not None:
        unpaired += 1

    return {
        "first_entry": min(entries, default=None),
        "last_exit": max(exits, default=None),
        "visits": len(visits),
        "seconds": round(sum(visits), 3) if visits else None,
        "unpaired": unpaired,
    }


def annotate_visits(events: list[dict[str, Any]]) -> None:
    """Attach each completed visit to its exit in the resolved day response."""
    people: dict[str, list[tuple[float, str]]] = {}
    exits: dict[tuple[str, float], dict[str, Any]] = {}
    for event in events:
        label, at, kind = event.get("identity_label"), event.get("occurred_at"), event.get("kind")
        if not label or not isinstance(at, (float, int)) or kind not in ("entered", "exited"):
            continue
        people.setdefault(label, []).append((at, kind))
        if kind == "exited":
            exits[label, at] = event
    for label, crossings in people.items():
        for at, seconds in _completed_visits(crossings).items():
            exits[label, at]["visit_seconds"] = round(seconds, 3)


class AttendanceCalendar:
    """Disposable compact index, owned by the remote bridge, never the engine.

    Keep only each manifest's fingerprint and named crossings. Reuse the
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

        first = date.fromisoformat(month + "-01")
        last = first.replace(day=monthrange(first.year, first.month)[1])
        days, errors = self._crossings(first, last, root)
        if root.is_dir():
            try:
                for row in self.library.list_day_summaries():
                    if row["date"].startswith(month):
                        days.setdefault(row["date"], {})
            except (OSError, ValueError, TypeError, KeyError):
                errors.append("Recording calendar could not be read")
        payload = {
            "available": not errors,
            "month": month,
            "days": [{"date": day, "labels": sorted(people)} for day, people in sorted(days.items())],
            **({"error": "; ".join(errors)} if errors else {}),
        }
        if payload["available"]:
            with self._lock:
                self._month_cache[month] = (generation, payload)
                self._month_cache.move_to_end(month)
                while len(self._month_cache) > 6:
                    self._month_cache.popitem(last=False)
        return payload

    def history(self, start: str, end: str, *, journal_only: bool = False) -> dict[str, Any]:
        try:
            first, last = date.fromisoformat(start), date.fromisoformat(end)
            if first.isoformat() != start or last.isoformat() != end:
                raise ValueError
        except ValueError as exc:
            raise ValueError("start and end must be YYYY-MM-DD") from exc
        if not 0 <= (last - first).days < 366:
            raise ValueError("Choose an ordered range of up to 366 days")
        days, errors = self._crossings(first, last, None if journal_only else self.library.root())
        if not self.journal_path.exists():
            errors.append("Attendance journal is unavailable")
        result = {
            "available": not errors or bool(days),
            "start": start, "end": end,
            "rows": [
                {"date": day, "label": label, **_stay(events)}
                for day, people in sorted(days.items(), reverse=True)
                for label, events in sorted(people.items())
            ],
        }
        if errors:
            result["warning" if days else "error"] = "; ".join(errors)
        return result

    def _crossings(self, first: date, last: date, root: Path | None) -> tuple[Days, list[str]]:
        if last == date.max:
            raise ValueError("Date is out of range")
        start, _ = self.library.day_bounds(first.isoformat())
        _, end = self.library.day_bounds(last.isoformat())
        days: Days = {}
        seen: set[str] = set()
        errors: list[str] = []
        corrections, revision = {}, "none"

        def add(key: str, label: str, at: float, kind: str) -> None:
            if key in seen or not start <= at < end or not label or label.casefold().startswith("unknown"):
                return
            if key:
                seen.add(key)
            day = self.library.site_day(at)
            days.setdefault(day, {}).setdefault(label, []).append((at, kind))

        if self.journal_path.exists():
            try:
                corrections, revision = self.library._manual_identity_state(self.journal_path)
                for at, key, label, kind in named_passages(
                    self.journal_path, start, end, corrections, include_observations=True
                ):
                    add(key, label, at, kind)
            except (OSError, sqlite3.Error):
                errors.append("Attendance journal could not be read")
        if root is not None and not root.is_dir():
            errors.append("Recording archive is unavailable")
        elif root is not None:
            cursor = first.replace(day=1)
            while cursor <= last:
                try:
                    with self._lock:
                        saved = self._recording_crossings(root, cursor.isoformat()[:7], corrections, revision)
                    for key, (label, at, kind) in saved.items():
                        add(key, label, at, kind)
                except (OSError, ValueError, TypeError, KeyError):
                    errors.append(f"Could not read recordings for {cursor.isoformat()[:7]}")
                if (cursor.year, cursor.month) == (last.year, last.month):
                    break
                cursor = (cursor + timedelta(days=32)).replace(day=1)

        # Only keep people who were actually inside or crossed the doorway that day
        # (ignore outside-only hallway sightings).
        attended: Days = {}
        for day, people in days.items():
            present = {
                label: events
                for label, events in people.items()
                if any(kind in ("entered", "exited", "seen_inside") for _, kind in events)
            }
            if present:
                attended[day] = present
        return attended, errors

    def _recording_crossings(
        self, root: Path, month: str, corrections: dict[str, dict[str, Any]], correction_revision: str,
    ) -> dict[str, tuple[str, float, str]]:
        root_key = hashlib.sha256(str(root).encode()).hexdigest()[:16]
        cache_file = self.cache_dir / f"{root_key}-{month}.json"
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
        crossings: dict[str, tuple[str, float, str]] = {}
        for path in self.library.attendance_manifest_paths(root, month):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue  # Retention may remove a file during discovery.
            signature = [stat.st_mtime_ns, stat.st_size]
            cached = previous.get(path.parent.name)
            if (
                not isinstance(cached, dict)
                or cached.get("signature") != signature
                or not isinstance(cached.get("days"), dict)
                or not all(
                    isinstance(day, str) and isinstance(values, dict)
                    and all(
                        isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
                        and isinstance(row[1], (float, int)) and math.isfinite(row[1])
                        and row[2] in ("entered", "exited") for row in values.values()
                    )
                    for day, values in cached["days"].items()
                )
            ):
                try:
                    manifest = load_manifest(path.parent)
                except FileNotFoundError:
                    continue
                cached = {
                    "signature": signature,
                    "days": self.library.named_crossings_by_day(
                        path.parent, manifest, manual_corrections=corrections,
                    ),
                }
            current[path.parent.name] = cached
            for day, values in cached["days"].items():
                if day.startswith(month):
                    crossings.update(values)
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
        return crossings
