from __future__ import annotations

import asyncio
from bisect import bisect_left
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timedelta
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping, Sequence, TYPE_CHECKING

from pipeline.runtime.site_time import SITE_TIME_ZONE

if TYPE_CHECKING:
    from pipeline.recording.library import RecordingLibrary


ATTENDANCE_SCHEMA_VERSION = 3
PRESENCE_HEARTBEAT_MS = 60_000.0
TRACK_CHANGE_MIN_INTERVAL_MS = 10_000.0
_MAX_SEEN_PASSAGE_IDS = 4096


def default_attendance_path() -> Path:
    """Persistent application data, deliberately separate from telemetry."""
    configured = os.environ.get("SMARTCAMPUS_ATTENDANCE_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "state" / "smartcampus" / "attendance.sqlite3"


def merge_attendance_evidence(
    journal_events: Sequence[Mapping[str, Any]],
    recording_events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build one attendance timeline with the journal as the primary truth.

    Recording evidence fills gaps. It never replaces a journal timestamp merely
    because the same fact was also recovered from retained footage. Coincident
    presence observations are collapsed because they describe the same accepted
    identity sighting from two persistence paths.
    """

    merged = [dict(event) for event in journal_events]
    passage_ids = {
        str(event["passage_event_id"]).strip()
        for event in merged if event.get("passage_event_id")
    }
    presence_times: dict[tuple[str, str], list[float]] = {}
    for event in merged:
        kind = str(event.get("kind") or "")
        if kind not in {"seen_inside", "seen_outside"}:
            continue
        occurred_at = _finite(event.get("occurred_at"))
        if occurred_at is None:
            continue
        key = (str(event.get("subject_id") or ""), kind)
        presence_times.setdefault(key, []).append(occurred_at)
    for times in presence_times.values():
        times.sort()

    for raw_event in recording_events:
        event = dict(raw_event)
        kind = str(event.get("kind") or "")
        passage_id = str(event.get("passage_event_id") or "").strip()
        if passage_id:
            if passage_id in passage_ids:
                continue
            passage_ids.add(passage_id)
        if kind in {"seen_inside", "seen_outside"}:
            subject_id = str(event.get("subject_id") or "")
            occurred_at = _finite(event.get("occurred_at"))
            if occurred_at is not None:
                key = (subject_id, kind)
                times = presence_times.setdefault(key, [])
                position = bisect_left(times, occurred_at)
                previous = times[position - 1] if position > 0 else None
                following = times[position] if position < len(times) else None
                if (
                    (previous is not None and occurred_at - previous <= 2.0)
                    or (following is not None and following - occurred_at <= 2.0)
                ):
                    continue
                times.insert(position, occurred_at)
        merged.append(event)
    merged.sort(key=_event_sort_key)
    return merged


def _finite(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _track_id(raw: Any) -> int | None:
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if -(1 << 63) <= value < (1 << 63) else None


def _event_sort_key(event: Mapping[str, Any]) -> tuple[float, str]:
    occurred_at = _finite(event.get("occurred_at"))
    if occurred_at is None:
        occurred_at = float("inf")
    return occurred_at, str(event.get("event_id") or "")


class AttendanceStore:
    """Low-volume attendance journal fed by semantic runtime events.

    Inference-facing methods only update small in-memory structures. SQLite I/O
    happens in :meth:`flush` on the engine's evidence writer, never in
    camera inference or status publication.
    """

    def __init__(self, path: Path | None = None, *, run_id: str | None = None) -> None:
        self.path = default_attendance_path() if path is None else Path(path)
        self.run_id = run_id or f"{int(time.time() * 1000)}-{os.getpid()}"
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self._pending_deletes: set[str] = set()
        self._seen_passage_ids: OrderedDict[str, None] = OrderedDict()
        self._last_presence: dict[str, tuple[str, int, float]] = {}
        self._next_presence = itertools.count()
        self._wall_clock_offset = time.time() - time.monotonic()
        self._ensure_database()

    def record_presence(
        self,
        *,
        label: str,
        camera_role: str,
        track_id: int,
        timestamp_ms: float,
        confidence: float | None,
    ) -> bool:
        normalized = str(label).strip()
        role = str(camera_role).strip().lower()
        if not normalized or role not in {"inside", "outside"}:
            return False
        timestamp = _finite(timestamp_ms)
        track = _track_id(track_id)
        if timestamp is None or track is None:
            return False
        with self._lock:
            previous = self._last_presence.get(normalized)
            if previous is not None:
                previous_role, previous_track, previous_timestamp = previous
                elapsed = max(0.0, timestamp - previous_timestamp)
                same_role = previous_role == role
                same_track = previous_track == track
                if same_role and same_track and elapsed < PRESENCE_HEARTBEAT_MS:
                    return False
                if same_role and not same_track and elapsed < TRACK_CHANGE_MIN_INTERVAL_MS:
                    self._last_presence[normalized] = (role, track, timestamp)
                    return False
            self._last_presence[normalized] = (role, track, timestamp)
            event_id = f"presence:{self.run_id}:{next(self._next_presence)}"
            payload = {
                "event_id": event_id,
                "occurred_at": self._epoch_seconds(timestamp),
                "monotonic_ms": timestamp,
                "kind": "seen_inside" if role == "inside" else "seen_outside",
                "subject_id": f"known:{normalized}",
                "identity_label": normalized,
                "camera_role": role,
                "track_id": track,
                "confidence": _finite(confidence),
                "certainty": "observed",
                "passage_event_id": None,
                "detail": "Accepted face identity on the current camera track",
            }
            self._queue_locked(payload)
        return True

    def record_passage(self, event: Mapping[str, Any]) -> bool:
        """Persist one confirmed Passage crossing when its identity is known."""

        event_id = str(event.get("event_id") or "").strip()
        label = str(event.get("identity_label") or "").strip()
        direction = str(event.get("direction") or "").strip().casefold()
        status = str(event.get("status") or "").strip().casefold()
        if (
            not event_id
            or not label
            or direction not in {"entry", "exit"}
            or status != "confirmed"
        ):
            return False
        timestamp_ms = _finite(event.get("timestamp_ms"))
        if timestamp_ms is None:
            return False
        confidence = event.get("identity_confidence")
        if confidence is None:
            confidence = event.get("confidence")
        source = event.get("source")
        source = source if isinstance(source, Mapping) else {}
        arrival = event.get("arrival")
        arrival = arrival if isinstance(arrival, Mapping) else {}
        endpoint = arrival if direction == "entry" else source
        camera_role = str(endpoint.get("camera_role") or "").strip().casefold() or None
        with self._lock:
            if event_id in self._seen_passage_ids:
                return False
            self._seen_passage_ids[event_id] = None
            while len(self._seen_passage_ids) > _MAX_SEEN_PASSAGE_IDS:
                self._seen_passage_ids.popitem(last=False)
            self._queue_locked(
                {
                    "event_id": event_id,
                    "occurred_at": self._epoch_seconds(timestamp_ms),
                    "monotonic_ms": timestamp_ms,
                    "kind": "entered" if direction == "entry" else "exited",
                    "subject_id": f"known:{label}",
                    "identity_label": label,
                    "camera_role": camera_role,
                    "track_id": _track_id(endpoint.get("track_id")),
                    "confidence": _finite(confidence),
                    "certainty": "confirmed",
                    "passage_event_id": event_id,
                    "detail": "Confirmed Passage crossing with accepted endpoint identity",
                }
            )
        return True

    def flush(self) -> int:
        wall_clock_offset = time.time() - time.monotonic()
        with self._io_lock:
            with self._lock:
                rebase_run = abs(wall_clock_offset - self._wall_clock_offset) >= 1.0
                if not self._pending and not self._pending_deletes and not rebase_run:
                    return 0
                if rebase_run:
                    for payload in self._pending.values():
                        monotonic_ms = payload.get("monotonic_ms")
                        if monotonic_ms is not None:
                            payload["occurred_at"] = wall_clock_offset + (float(monotonic_ms) / 1000.0)
                records = list(self._pending.values())
                deletions = list(self._pending_deletes)
                self._pending.clear()
                self._pending_deletes.clear()
            try:
                with closing(self._connect()) as database:
                    if rebase_run:
                        database.execute(
                            """
                            UPDATE attendance_events
                            SET occurred_at = ? + (monotonic_ms / 1000.0)
                            WHERE monotonic_ms IS NOT NULL
                              AND (event_id LIKE ? OR event_id LIKE ?)
                            """,
                            (
                                wall_clock_offset,
                                f"presence:{self.run_id}:%",
                                f"passage:{self.run_id}:%",
                            ),
                        )
                    database.executemany(
                        "DELETE FROM attendance_events WHERE event_id = ?",
                        ((event_id,) for event_id in deletions),
                    )
                    database.executemany(
                        """
                        INSERT INTO attendance_events (
                            event_id, occurred_at, monotonic_ms, kind, subject_id,
                            identity_label, camera_role, track_id, confidence, certainty,
                            passage_event_id, detail
                        ) VALUES (
                            :event_id, :occurred_at, :monotonic_ms, :kind, :subject_id,
                            :identity_label, :camera_role, :track_id, :confidence, :certainty,
                            :passage_event_id, :detail
                        )
                        ON CONFLICT(event_id) DO UPDATE SET
                            occurred_at=excluded.occurred_at,
                            monotonic_ms=excluded.monotonic_ms,
                            kind=excluded.kind,
                            subject_id=excluded.subject_id,
                            identity_label=excluded.identity_label,
                            camera_role=excluded.camera_role,
                            track_id=excluded.track_id,
                            confidence=excluded.confidence,
                            certainty=excluded.certainty,
                            passage_event_id=excluded.passage_event_id,
                            detail=excluded.detail
                        """,
                        records,
                    )
                    database.commit()
                if rebase_run:
                    with self._lock:
                        self._wall_clock_offset = wall_clock_offset
            except Exception:
                with self._lock:
                    self._pending_deletes.update(deletions)
                    for record in records:
                        self._pending_deletes.discard(str(record["event_id"]))
                        self._pending[record["event_id"]] = record
                raise
            return len(records) + len(deletions)

    def rename_identity(self, old_label: str, new_label: str) -> int:
        """Move a person's saved timeline when their enrollment label changes."""
        old = str(old_label).strip()
        new = str(new_label).strip()
        if not old or not new or old == new:
            return 0
        old_subject = f"known:{old}"
        new_subject = f"known:{new}"
        with self._io_lock:
            with self._lock:
                for event_id, payload in list(self._pending.items()):
                    if payload.get("subject_id") != old_subject:
                        continue
                    updated = dict(payload)
                    updated["subject_id"] = new_subject
                    updated["identity_label"] = new
                    self._pending[event_id] = updated
                previous_presence = self._last_presence.pop(old, None)
                if previous_presence is not None:
                    self._last_presence[new] = previous_presence
            with closing(self._connect()) as database:
                cursor = database.execute(
                    """
                    UPDATE attendance_events
                    SET subject_id = ?, identity_label = ?
                    WHERE subject_id = ?
                    """,
                    (new_subject, new, old_subject),
                )
                correction_cursor = database.execute(
                    """
                    UPDATE attendance_corrections
                    SET identity_label = ?
                    WHERE identity_label = ?
                    """,
                    (new, old),
                )
                database.commit()
                return max(0, int(cursor.rowcount or 0)) + max(
                    0, int(correction_cursor.rowcount or 0)
                )

    def _queue_locked(self, payload: dict[str, Any]) -> None:
        event_id = str(payload["event_id"])
        self._pending_deletes.discard(event_id)
        self._pending[event_id] = payload

    def _epoch_seconds(self, timestamp_ms: float) -> float:
        return (time.time() - time.monotonic()) + (timestamp_ms / 1000.0)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        database = sqlite3.connect(self.path, timeout=2.0)
        database.row_factory = sqlite3.Row
        # Keep FULL durability on every connection so sudden classroom power
        # cuts cannot drop already-committed attendance rows in WAL mode.
        database.execute("PRAGMA synchronous=FULL")
        return database

    def _ensure_database(self) -> None:
        with closing(self._connect()) as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_events (
                    event_id TEXT PRIMARY KEY,
                    occurred_at REAL NOT NULL,
                    monotonic_ms REAL,
                    kind TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    identity_label TEXT,
                    camera_role TEXT,
                    track_id INTEGER,
                    confidence REAL,
                    certainty TEXT NOT NULL,
                    passage_event_id TEXT,
                    detail TEXT NOT NULL DEFAULT ''
                )
                """
            )
            columns = {
                str(row[1])
                for row in database.execute("PRAGMA table_info(attendance_events)").fetchall()
            }
            if "track_id" not in columns:
                database.execute("ALTER TABLE attendance_events ADD COLUMN track_id INTEGER")
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_time "
                "ON attendance_events(occurred_at DESC)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_subject "
                "ON attendance_events(subject_id, occurred_at DESC)"
            )
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance_corrections (
                    passage_event_id TEXT PRIMARY KEY,
                    identity_label TEXT NOT NULL,
                    corrected_at REAL NOT NULL,
                    occurred_at REAL,
                    direction TEXT,
                    status TEXT,
                    camera_role TEXT,
                    confidence REAL
                )
                """
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_correction_time "
                "ON attendance_corrections(occurred_at)"
            )
            # Anonymous movement used to be stored as attendance. Attendance
            # now belongs only to accepted identities, so remove legacy rows
            # rather than carrying meaningless unknown visits forever.
            database.execute(
                "DELETE FROM attendance_events "
                "WHERE identity_label IS NULL OR TRIM(identity_label) = ''"
            )
            database.execute(f"PRAGMA user_version={ATTENDANCE_SCHEMA_VERSION}")
            database.commit()


def set_manual_passage_correction(
    *,
    path: Path,
    passage_event_id: str,
    identity_label: str | None,
    occurred_at: float | None,
    direction: str | None,
    status: str | None,
    camera_role: str | None,
    confidence: float | None,
) -> dict[str, Any] | None:
    """Store one operator identity correction for a passage event."""

    event_id = str(passage_event_id or "").strip()
    if not event_id:
        raise ValueError("passage event id is required")
    label = None if identity_label is None else str(identity_label).strip()
    if label == "":
        label = None
    target = Path(path)
    AttendanceStore(target)
    with closing(sqlite3.connect(target, timeout=2.0)) as database:
        if label is None:
            database.execute(
                "DELETE FROM attendance_corrections WHERE passage_event_id = ?",
                (event_id,),
            )
            database.commit()
            return None
        corrected_at = time.time()
        database.execute(
            """
            INSERT INTO attendance_corrections (
                passage_event_id, identity_label, corrected_at, occurred_at,
                direction, status, camera_role, confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(passage_event_id) DO UPDATE SET
                identity_label=excluded.identity_label,
                corrected_at=excluded.corrected_at,
                occurred_at=excluded.occurred_at,
                direction=excluded.direction,
                status=excluded.status,
                camera_role=excluded.camera_role,
                confidence=excluded.confidence
            """,
            (
                event_id,
                label,
                corrected_at,
                occurred_at,
                None if direction is None else str(direction),
                None if status is None else str(status),
                None if camera_role is None else str(camera_role),
                _finite(confidence),
            ),
        )
        database.commit()
    return {
        "passage_event_id": event_id,
        "identity_label": label,
        "corrected_at": corrected_at,
        "occurred_at": occurred_at,
        "direction": direction,
        "status": status,
        "camera_role": camera_role,
        "confidence": confidence,
    }


def read_manual_passage_corrections(
    *,
    path: Path,
) -> dict[str, dict[str, Any]]:
    """Read operator passage corrections keyed by the stable passage ID."""

    target = Path(path)
    if not target.exists():
        return {}
    try:
        with closing(sqlite3.connect(target, timeout=2.0)) as database:
            database.row_factory = sqlite3.Row
            rows = database.execute(
                """
                SELECT passage_event_id, identity_label, corrected_at, occurred_at,
                       direction, status, camera_role, confidence
                FROM attendance_corrections
                ORDER BY passage_event_id
                """
            ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).casefold():
            return {}
        raise
    return {
        str(row["passage_event_id"]): dict(row)
        for row in rows
        if str(row["passage_event_id"] or "").strip()
    }


def read_attendance_events(
    *,
    path: Path | None = None,
    since_epoch: float | None = None,
    start_epoch: float | None = None,
    end_epoch: float | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """Read a bounded attendance timeline for local UI or remote bridge use."""
    target = default_attendance_path() if path is None else Path(path)
    range_bounded = start_epoch is not None or end_epoch is not None
    if not target.exists():
        return {
            "available": True,
            "complete": True,
            "revision": hashlib.sha256(b"[]").hexdigest()[:20],
            "events": [],
            "generated_at": time.time(),
            "range_start": start_epoch,
            "range_end": end_epoch,
        }
    bounded_limit = max(1, min(20_000, int(limit)))
    query = (
        "SELECT event_id, occurred_at, monotonic_ms, kind, subject_id, "
        "identity_label, camera_role, track_id, confidence, certainty, passage_event_id, detail "
        "FROM attendance_events WHERE identity_label IS NOT NULL"
    )
    params: list[Any] = []
    if since_epoch is not None:
        query += " AND occurred_at >= ?"
        params.append(float(since_epoch))
    if start_epoch is not None:
        query += " AND occurred_at >= ?"
        params.append(float(start_epoch))
    if end_epoch is not None:
        query += " AND occurred_at < ?"
        params.append(float(end_epoch))
    if range_bounded:
        query += " ORDER BY occurred_at ASC, monotonic_ms ASC, event_id ASC LIMIT ?"
    else:
        query += " ORDER BY occurred_at DESC, monotonic_ms DESC, event_id DESC LIMIT ?"
    params.append(bounded_limit + 1)
    try:
        database = sqlite3.connect(target, timeout=2.0)
        database.row_factory = sqlite3.Row
        try:
            rows = database.execute(query, params).fetchall()
        finally:
            database.close()
    except (OSError, sqlite3.Error) as exc:
        return {
            "available": False,
            "events": [],
            "generated_at": time.time(),
            "error": str(exc),
        }
    complete = len(rows) <= bounded_limit
    rows = rows[:bounded_limit]
    if not range_bounded:
        rows = list(reversed(rows))
    events = [dict(row) for row in rows]
    revision_bytes = json.dumps(
        events,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return {
        "available": True,
        "complete": complete,
        "revision": hashlib.sha256(revision_bytes).hexdigest()[:20],
        "events": events,
        "generated_at": time.time(),
        "range_start": start_epoch,
        "range_end": end_epoch,
    }


def _apply_manual_correction(
    event: Mapping[str, Any],
    corrections: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    merged = dict(event)
    passage_id = str(merged.get("passage_event_id") or "").strip()
    raw = corrections.get(passage_id)
    correction = raw if isinstance(raw, Mapping) else {}
    label = str(correction.get("identity_label") or "").strip()
    if not label:
        return merged
    merged["identity_label"] = label
    merged["subject_id"] = f"known:{label}"
    merged["certainty"] = "manual"
    merged["identity_source"] = "manual"
    merged["historical_source"] = "recording_manual"
    merged["detail"] = "Operator-labeled passage identity"
    return merged


def _manual_correction_attendance_event(
    passage_id: str,
    correction: Mapping[str, Any],
    *,
    start_epoch: float,
    end_epoch: float,
) -> dict[str, Any] | None:
    if str(correction.get("status") or "").casefold() != "confirmed":
        return None
    direction = str(correction.get("direction") or "").casefold()
    if direction not in {"entry", "exit"}:
        return None
    occurred_at = _finite(correction.get("occurred_at"))
    if occurred_at is None or not (start_epoch <= occurred_at < end_epoch):
        return None
    label = str(correction.get("identity_label") or "").strip()
    if not label:
        return None
    return {
        "event_id": f"manual:{passage_id}",
        "occurred_at": occurred_at,
        "monotonic_ms": None,
        "kind": "entered" if direction == "entry" else "exited",
        "subject_id": f"known:{label}",
        "identity_label": label,
        "camera_role": correction.get("camera_role"),
        "track_id": None,
        "confidence": correction.get("confidence"),
        "certainty": "manual",
        "passage_event_id": passage_id,
        "detail": "Operator-labeled passage identity",
        "identity_source": "manual",
        "historical_source": "recording_manual",
    }


def named_passages(
    path: Path,
    start: float,
    end: float,
    corrections: Mapping[str, Mapping[str, Any]],
    *,
    include_observations: bool = False,
) -> list[tuple[float, str, str, str]]:
    """Compact journal projection for the calendar and anonymous-crossing filter."""
    remaining = dict(corrections)
    result = []
    kinds_sql = (
        "('entered', 'exited', 'seen_inside', 'seen_outside')"
        if include_observations
        else "('entered', 'exited')"
    )
    if path.exists():
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2)) as db:
            rows = db.execute(
                "SELECT occurred_at, passage_event_id, TRIM(identity_label), kind "
                "FROM attendance_events WHERE occurred_at >= ? AND occurred_at < ? "
                f"AND kind IN {kinds_sql} AND TRIM(identity_label) != ''",
                (start, end),
            )
            for timestamp, passage_id, label, kind in rows:
                remaining.pop(passage_id, None)
                override = corrections.get(passage_id, {}).get("identity_label")
                result.append((timestamp, passage_id or "", str(override or label).strip(), kind))
    for passage_id, correction in remaining.items():
        event = _manual_correction_attendance_event(
            passage_id, correction, start_epoch=start, end_epoch=end
        )
        if event is not None:
            result.append((event["occurred_at"], passage_id, event["identity_label"], event["kind"]))
    return result


def movement_summary(
    recorded: Mapping[str, str],
    journal: Sequence[Mapping[str, Any]],
    needs_review: int = 0,
) -> dict[str, int]:
    """Count each confirmed crossing once, even if only the journal survived."""
    movements = dict(recorded)
    for event in journal:
        key = event.get("passage_event_id") or event.get("event_id")
        if key and event.get("kind") in {"entered", "exited"}:
            movements[key] = "entry" if event["kind"] == "entered" else "exit"
    directions = list(movements.values())
    return {
        "entries": directions.count("entry"),
        "exits": directions.count("exit"),
        "needs_review": needs_review,
    }


def read_attendance_journal_day(day: str, *, path: Path) -> dict[str, Any]:
    """Read the indexed attendance journal without scanning saved recordings.

    This is the fast primary-evidence view used by read-only stakeholders.
    Recording recovery remains owned by :func:`read_attendance_day`; exact
    retained footage is resolved only when a viewer requests that moment.
    """

    value = str(day).strip()
    try:
        start = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=SITE_TIME_ZONE)
    except ValueError as exc:
        raise ValueError("date must be YYYY-MM-DD") from exc
    if start.date().isoformat() != value:
        raise ValueError("date must be YYYY-MM-DD")
    start_epoch = start.timestamp()
    end_epoch = (start + timedelta(days=1)).timestamp()
    journal = read_attendance_events(
        path=path,
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        limit=20_000,
    )
    journal_available = bool(journal.get("available", True))
    if not journal_available:
        return {
            "available": False,
            "date": value,
            "complete": False,
            "events": [],
            **({"error": str(journal.get("error"))} if journal.get("error") else {}),
        }

    corrections = read_manual_passage_corrections(path=path)
    journal_events = [
        _apply_manual_correction(event, corrections)
        for event in (journal.get("events") if isinstance(journal.get("events"), list) else [])
        if isinstance(event, dict)
    ]
    represented_passages = {
        str(event.get("passage_event_id") or "").strip()
        for event in journal_events
        if str(event.get("passage_event_id") or "").strip()
    }
    for passage_id, correction in corrections.items():
        if passage_id in represented_passages:
            continue
        event = _manual_correction_attendance_event(
            passage_id,
            correction,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
        )
        if event is not None:
            journal_events.append(event)
    events = merge_attendance_evidence(journal_events, [])
    return {
        "available": True,
        "date": value,
        "complete": bool(journal.get("complete", True)),
        "events": events,
    }


async def read_attendance_day(
    day: str, *, path: Path, recordings: RecordingLibrary,
) -> dict[str, Any]:
    """Resolve journal and recovered recording evidence for one site day."""
    day = recordings._validate_day(day)
    start_epoch, end_epoch = recordings.day_bounds(day)
    journal, recording = await asyncio.gather(
        asyncio.to_thread(
            read_attendance_events,
            path=path,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            limit=20_000,
        ),
        asyncio.to_thread(recordings.attendance_evidence, day),
    )
    journal_available = bool(journal.get("available", True))
    journal_complete = journal_available and bool(journal.get("complete", True))
    recording_available = bool(recording.get("available", False))
    corrections = (
        await asyncio.to_thread(read_manual_passage_corrections, path=path)
        if journal_available
        else {}
    )
    recording_events = [
        _apply_manual_correction(event, corrections)
        for key in ("events", "presence_events")
        for event in (recording.get(key) if isinstance(recording.get(key), list) else [])
        if isinstance(event, dict)
    ]
    journal_events = [
        _apply_manual_correction(event, corrections)
        for event in (journal.get("events") if isinstance(journal.get("events"), list) else [])
        if isinstance(event, dict)
    ]
    represented_passages = {
        str(event.get("passage_event_id") or "").strip()
        for event in (*journal_events, *recording_events)
        if str(event.get("passage_event_id") or "").strip()
    }
    for passage_id, correction in corrections.items():
        if passage_id in represented_passages:
            continue
        event = _manual_correction_attendance_event(
            passage_id,
            correction,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
        )
        if event is not None:
            journal_events.append(event)
    events = merge_attendance_evidence(journal_events, recording_events)
    available = journal_available or recording_available
    errors = [
        str(payload.get("error") or "").strip()
        for payload in (journal, recording)
        if payload.get("available") is False and str(payload.get("error") or "").strip()
    ]
    return {
        "available": available,
        "date": day,
        "journal_available": journal_available,
        "journal_complete": journal_complete,
        "recording_available": recording_available,
        "events": events,
        "movement_summary": movement_summary(
            recording.get("confirmed_directions", {}), events, len(recording.get("review_events") or []),
        ),
        "review_events": recording.get("review_events") or [],
        **({"error": "; ".join(errors)} if errors and not available else {}),
    }
