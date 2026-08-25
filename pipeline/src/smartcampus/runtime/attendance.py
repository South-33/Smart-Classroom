from __future__ import annotations

from collections import deque
import itertools
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from ..passage.logic import PassageEvent


ATTENDANCE_SCHEMA_VERSION = 1
PRESENCE_HEARTBEAT_MS = 60_000.0
TRACK_CHANGE_MIN_INTERVAL_MS = 10_000.0


def default_attendance_path() -> Path:
    """Persistent application data, deliberately separate from telemetry."""
    configured = os.environ.get("SMARTCAMPUS_ATTENDANCE_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".local" / "state" / "smartcampus" / "attendance.sqlite3"


class AttendanceStore:
    """Low-volume attendance journal fed by semantic runtime events.

    Inference-facing methods only update small in-memory structures. SQLite I/O
    happens in :meth:`flush`, which the engine calls from its status publisher
    thread. This keeps identity/passage history persistent without putting disk
    work on the camera/model hot path.
    """

    def __init__(self, path: Path | None = None, *, run_id: str | None = None) -> None:
        self.path = default_attendance_path() if path is None else Path(path)
        self.run_id = run_id or f"{int(time.time() * 1000)}-{os.getpid()}"
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._pending: dict[str, dict[str, Any]] = {}
        self._event_cache: dict[str, dict[str, Any]] = {}
        self._passage_subjects: dict[str, str] = {}
        self._unknown_open: deque[str] = deque()
        self._unknown_exit_by_subject: dict[str, str] = {}
        self._last_presence: dict[str, tuple[str, int, float]] = {}
        self._next_presence = itertools.count()
        # Capture timestamps use the same monotonic clock as the engine. Keep
        # one stable wall-clock offset for this run so sub-second ordering is
        # preserved even on platforms with coarse time.time() resolution.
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
        timestamp = float(timestamp_ms)
        with self._lock:
            previous = self._last_presence.get(normalized)
            if previous is not None:
                previous_role, previous_track, previous_timestamp = previous
                elapsed = max(0.0, timestamp - previous_timestamp)
                same_role = previous_role == role
                same_track = previous_track == int(track_id)
                if same_role and same_track and elapsed < PRESENCE_HEARTBEAT_MS:
                    return False
                if same_role and not same_track and elapsed < TRACK_CHANGE_MIN_INTERVAL_MS:
                    self._last_presence[normalized] = (role, int(track_id), timestamp)
                    return False
            self._last_presence[normalized] = (role, int(track_id), timestamp)
            event_id = f"presence:{self.run_id}:{next(self._next_presence)}"
            payload = {
                "event_id": event_id,
                "occurred_at": self._epoch_seconds(timestamp),
                "monotonic_ms": timestamp,
                "kind": "seen_inside" if role == "inside" else "seen_outside",
                "subject_id": f"known:{normalized}",
                "identity_label": normalized,
                "camera_role": role,
                "confidence": None if confidence is None else float(confidence),
                "certainty": "observed",
                "passage_event_id": None,
                "detail": "Accepted face identity on the current camera track",
            }
            self._queue_locked(payload)
        return True

    def record_passage(self, event: PassageEvent) -> bool:
        storage_id = f"passage:{self.run_id}:{event.event_id}"
        label = str(event.identity_label or "").strip() or None
        status = str(event.status)
        confirmed = status == "confirmed"
        kind = (
            "entered"
            if event.direction == "entry" and confirmed
            else "exited"
            if event.direction == "exit" and confirmed
            else "entry_unconfirmed"
            if event.direction == "entry"
            else "exit_unconfirmed"
        )

        with self._lock:
            previous_subject = self._passage_subjects.get(event.event_id)
            if label is not None:
                subject_id = f"known:{label}"
                if previous_subject and previous_subject.startswith("unknown:"):
                    try:
                        self._unknown_open.remove(previous_subject)
                    except ValueError:
                        pass
                    exit_event_id = self._unknown_exit_by_subject.pop(previous_subject, None)
                    if exit_event_id is not None:
                        exit_payload = self._event_cache.get(exit_event_id)
                        if exit_payload is not None:
                            updated_exit = dict(exit_payload)
                            updated_exit["subject_id"] = subject_id
                            updated_exit["identity_label"] = label
                            self._queue_locked(updated_exit)
            elif previous_subject is not None:
                subject_id = previous_subject
            elif confirmed and event.direction == "entry":
                subject_id = f"unknown:{storage_id}"
                self._unknown_open.append(subject_id)
            elif confirmed and event.direction == "exit" and self._unknown_open:
                subject_id = self._unknown_open.popleft()
                self._unknown_exit_by_subject[subject_id] = storage_id
            else:
                subject_id = f"unknown-signal:{storage_id}"

            self._passage_subjects[event.event_id] = subject_id
            payload = {
                "event_id": storage_id,
                "occurred_at": self._epoch_seconds(float(event.timestamp_ms)),
                "monotonic_ms": float(event.timestamp_ms),
                "kind": kind,
                "subject_id": subject_id,
                "identity_label": label,
                "camera_role": (
                    event.arrival.camera_role
                    if event.arrival is not None
                    else event.source.camera_role
                ),
                "confidence": float(event.confidence),
                "certainty": "confirmed" if confirmed else status,
                "passage_event_id": event.event_id,
                "detail": str(event.reason or ""),
            }
            changed = self._event_cache.get(storage_id) != payload
            if changed:
                self._queue_locked(payload)
            return changed

    def flush(self) -> int:
        with self._io_lock:
            with self._lock:
                if not self._pending:
                    return 0
                records = list(self._pending.values())
                self._pending.clear()
            try:
                with self._connect() as database:
                    database.executemany(
                        """
                        INSERT INTO attendance_events (
                            event_id, occurred_at, monotonic_ms, kind, subject_id,
                            identity_label, camera_role, confidence, certainty,
                            passage_event_id, detail
                        ) VALUES (
                            :event_id, :occurred_at, :monotonic_ms, :kind, :subject_id,
                            :identity_label, :camera_role, :confidence, :certainty,
                            :passage_event_id, :detail
                        )
                        ON CONFLICT(event_id) DO UPDATE SET
                            occurred_at=excluded.occurred_at,
                            monotonic_ms=excluded.monotonic_ms,
                            kind=excluded.kind,
                            subject_id=excluded.subject_id,
                            identity_label=excluded.identity_label,
                            camera_role=excluded.camera_role,
                            confidence=excluded.confidence,
                            certainty=excluded.certainty,
                            passage_event_id=excluded.passage_event_id,
                            detail=excluded.detail
                        """,
                        records,
                    )
                    database.commit()
            except Exception:
                with self._lock:
                    for record in records:
                        self._pending[record["event_id"]] = record
                raise
            return len(records)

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
                for event_id, payload in list(self._event_cache.items()):
                    if payload.get("subject_id") != old_subject:
                        continue
                    updated = dict(payload)
                    updated["subject_id"] = new_subject
                    updated["identity_label"] = new
                    self._event_cache[event_id] = updated
                    if event_id in self._pending:
                        self._pending[event_id] = updated
                self._passage_subjects = {
                    event_id: new_subject if subject == old_subject else subject
                    for event_id, subject in self._passage_subjects.items()
                }
                previous_presence = self._last_presence.pop(old, None)
                if previous_presence is not None:
                    self._last_presence[new] = previous_presence
            with self._connect() as database:
                cursor = database.execute(
                    """
                    UPDATE attendance_events
                    SET subject_id = ?, identity_label = ?
                    WHERE subject_id = ?
                    """,
                    (new_subject, new, old_subject),
                )
                database.commit()
                return max(0, int(cursor.rowcount or 0))

    def _queue_locked(self, payload: dict[str, Any]) -> None:
        event_id = str(payload["event_id"])
        self._event_cache[event_id] = payload
        self._pending[event_id] = payload

    def _epoch_seconds(self, timestamp_ms: float) -> float:
        return self._wall_clock_offset + (timestamp_ms / 1000.0)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        database = sqlite3.connect(self.path, timeout=2.0)
        database.row_factory = sqlite3.Row
        return database

    def _ensure_database(self) -> None:
        with self._connect() as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("PRAGMA synchronous=NORMAL")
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
                    confidence REAL,
                    certainty TEXT NOT NULL,
                    passage_event_id TEXT,
                    detail TEXT NOT NULL DEFAULT ''
                )
                """
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_time "
                "ON attendance_events(occurred_at DESC)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_attendance_subject "
                "ON attendance_events(subject_id, occurred_at DESC)"
            )
            database.execute(f"PRAGMA user_version={ATTENDANCE_SCHEMA_VERSION}")
            database.commit()


def read_attendance_events(
    *,
    path: Path | None = None,
    since_epoch: float | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """Read a bounded attendance timeline for local UI or remote bridge use."""
    target = default_attendance_path() if path is None else Path(path)
    if not target.exists():
        return {"available": True, "events": [], "generated_at": time.time()}
    bounded_limit = max(1, min(20_000, int(limit)))
    query = (
        "SELECT event_id, occurred_at, monotonic_ms, kind, subject_id, "
        "identity_label, camera_role, confidence, certainty, passage_event_id, detail "
        "FROM attendance_events"
    )
    params: list[Any] = []
    if since_epoch is not None:
        query += " WHERE occurred_at >= ?"
        params.append(float(since_epoch))
    query += " ORDER BY occurred_at DESC, monotonic_ms DESC, event_id DESC LIMIT ?"
    params.append(bounded_limit)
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
    events = [dict(row) for row in reversed(rows)]
    return {"available": True, "events": events, "generated_at": time.time()}
