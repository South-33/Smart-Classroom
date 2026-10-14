"""Bounded, passive persistence of live face evidence for gallery research.

The shadow store is deliberately not an identity owner. It cannot create,
merge, rename, or update enrollment profiles. The engine gives it copies of
already-computed AdaFace vectors after normal recognition; disk I/O happens on
the status thread via :meth:`flush`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping

import numpy as np


SHADOW_GALLERY_SCHEMA_VERSION = 3
_PRIVATE_LABEL_PREFIX = "sha256:"


def _private_label(backend_id: str, label: str | None) -> str | None:
    """Return a stable non-name token for local shadow diagnostics."""
    if label is None:
        return None
    raw = str(label).strip()
    if not raw:
        return None
    if raw.startswith(_PRIVATE_LABEL_PREFIX):
        return raw
    digest = hashlib.sha256(f"{backend_id}\0{raw}".encode("utf-8")).hexdigest()[:24]
    return _PRIVATE_LABEL_PREFIX + digest


@dataclass(frozen=True, slots=True)
class ShadowFaceObservation:
    observation_id: str
    created_at: float
    run_id: str
    slot_id: str
    camera_role: str | None
    track_id: int
    track_epoch_frame_index: int | None
    frame_index: int
    timestamp_ms: float
    backend_id: str
    embedding: bytes
    embedding_dim: int
    embedding_norm: float | None
    pad_status: str
    pad_live_score: float | None
    pad_spoof_score: float | None
    decision_status: str
    decision_label: str | None
    best_label: str | None
    best_score: float | None
    second_label: str | None
    second_score: float | None
    margin: float | None
    face_bbox_json: str
    track_bbox_json: str
    pose_direction: str | None
    quality_json: str
    association_ambiguous: int

    def sql_values(self) -> tuple[Any, ...]:
        return tuple(getattr(self, name) for name in self.__dataclass_fields__)


class ShadowFaceGalleryStore:
    """Collect a sparse sample of full-resolution face observations.

    ``record`` is hot-path safe: it validates/copies a 512-D vector and appends
    one small immutable row under a lock. SQLite is touched only by ``flush``.
    """

    _COLUMNS = tuple(ShadowFaceObservation.__dataclass_fields__)

    def __init__(
        self,
        path: Path,
        *,
        backend_id: str,
        min_interval_seconds: float,
        max_observations: int,
        require_live_pad: bool,
    ) -> None:
        self.path = Path(path)
        self.backend_id = str(backend_id)
        self.min_interval_ms = max(0.0, float(min_interval_seconds) * 1_000.0)
        self.max_observations = max(1, int(max_observations))
        self.require_live_pad = bool(require_live_pad)
        self._lock = threading.Lock()
        self._pending: list[ShadowFaceObservation] = []
        self._last_by_track: OrderedDict[
            tuple[str, str, int, int | None], float
        ] = OrderedDict()
        self._last_signature_by_track: dict[
            tuple[str, str, int, int | None], tuple[str, str | None]
        ] = {}
        self._recorded = 0
        self._skipped_pad = 0
        self._skipped_rate = 0
        self._dropped_pending = 0
        self._persisted = 0
        self._ensure_database()

    def _bound_pending_locked(self) -> None:
        """Keep failed/unflushed evidence within the configured retention cap."""
        overflow = len(self._pending) - self.max_observations
        if overflow <= 0:
            return
        del self._pending[:overflow]
        self._dropped_pending += overflow

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        database = sqlite3.connect(self.path, timeout=2.0)
        self._tighten_private_permissions()
        return database

    def _tighten_private_permissions(self) -> None:
        """Keep local biometric evidence owner-only on POSIX hosts."""
        if os.name == "nt":
            return
        for path in (
            self.path,
            Path(str(self.path) + "-wal"),
            Path(str(self.path) + "-shm"),
        ):
            try:
                path.chmod(0o600)
            except FileNotFoundError:
                continue

    def _ensure_database(self) -> None:
        with self._connect() as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("PRAGMA synchronous=NORMAL")
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    observation_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    run_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL,
                    camera_role TEXT,
                    track_id INTEGER NOT NULL,
                    track_epoch_frame_index INTEGER,
                    frame_index INTEGER NOT NULL,
                    timestamp_ms REAL NOT NULL,
                    backend_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_norm REAL,
                    pad_status TEXT NOT NULL,
                    pad_live_score REAL,
                    pad_spoof_score REAL,
                    decision_status TEXT NOT NULL,
                    decision_label TEXT,
                    best_label TEXT,
                    best_score REAL,
                    second_label TEXT,
                    second_score REAL,
                    margin REAL,
                    face_bbox_json TEXT NOT NULL,
                    track_bbox_json TEXT NOT NULL,
                    pose_direction TEXT,
                    quality_json TEXT NOT NULL,
                    association_ambiguous INTEGER NOT NULL
                )
                """
            )
            columns = {
                str(row[1])
                for row in database.execute("PRAGMA table_info(observations)").fetchall()
            }
            if "track_epoch_frame_index" not in columns:
                database.execute(
                    "ALTER TABLE observations ADD COLUMN track_epoch_frame_index INTEGER"
                )
            # Earlier shadow schema versions retained literal recognition
            # labels. They are unnecessary for offline gallery research: keep
            # stable fingerprints for distinct/change diagnostics and remove
            # raw names in-place when opening an older bounded store.
            label_updates = []
            for rowid, backend, decision, best, second in database.execute(
                "SELECT rowid,backend_id,decision_label,best_label,second_label "
                "FROM observations"
            ).fetchall():
                private = (
                    _private_label(str(backend), decision),
                    _private_label(str(backend), best),
                    _private_label(str(backend), second),
                )
                if private != (decision, best, second):
                    label_updates.append((*private, int(rowid)))
            if label_updates:
                database.executemany(
                    "UPDATE observations SET decision_label=?,best_label=?,second_label=? "
                    "WHERE rowid=?",
                    label_updates,
                )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_gallery_time ON observations(created_at DESC)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_gallery_track "
                "ON observations(run_id, slot_id, track_id, timestamp_ms)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_gallery_epoch "
                "ON observations(run_id, slot_id, track_id, track_epoch_frame_index, timestamp_ms)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_shadow_gallery_backend "
                "ON observations(backend_id)"
            )
            database.execute(f"PRAGMA user_version={SHADOW_GALLERY_SCHEMA_VERSION}")
            database.commit()
            self._persisted = int(
                database.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
            )
        # WAL/SHM may be created by PRAGMA journal_mode after _connect() has
        # already tightened the main DB. Close that initial permission window.
        self._tighten_private_permissions()

    def record(
        self,
        *,
        run_id: str,
        slot_id: str,
        camera_role: str | None,
        track_id: int,
        frame_index: int,
        timestamp_ms: float,
        embedding: np.ndarray,
        embedding_norm: float | None,
        pad_status: str,
        pad_live_score: float | None,
        pad_spoof_score: float | None,
        decision_status: str,
        decision_label: str | None,
        best_label: str | None,
        best_score: float | None,
        second_label: str | None,
        second_score: float | None,
        margin: float | None,
        face_bbox: tuple[int, int, int, int] | None,
        track_bbox: tuple[int, int, int, int],
        pose_direction: str | None,
        quality_metrics: Mapping[str, Any] | None,
        association_ambiguous: bool,
        track_epoch_frame_index: int | None = None,
    ) -> bool:
        pad = str(pad_status or "untested")
        if self.require_live_pad and pad != "live":
            with self._lock:
                self._skipped_pad += 1
            return False

        epoch_key = (
            None
            if track_epoch_frame_index is None
            else int(track_epoch_frame_index)
        )
        key = (str(run_id), str(slot_id), int(track_id), epoch_key)
        timestamp = float(timestamp_ms)
        private_decision_label = _private_label(self.backend_id, decision_label)
        private_best_label = _private_label(self.backend_id, best_label)
        private_second_label = _private_label(self.backend_id, second_label)
        signature = (
            str(decision_status or "unknown"),
            private_best_label,
        )
        with self._lock:
            previous = self._last_by_track.get(key)
            if (
                previous is not None
                and timestamp - previous < self.min_interval_ms
                and self._last_signature_by_track.get(key) == signature
            ):
                self._skipped_rate += 1
                return False

        vector = np.asarray(embedding, dtype="<f4").reshape(-1)
        if not len(vector) or not np.isfinite(vector).all():
            return False
        source_key = f"{run_id}:{slot_id}:{int(frame_index)}:{int(track_id)}:{self.backend_id}"
        observation_id = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:32]
        row = ShadowFaceObservation(
            observation_id=observation_id,
            created_at=time.time(),
            run_id=str(run_id),
            slot_id=str(slot_id),
            camera_role=None if camera_role is None else str(camera_role),
            track_id=int(track_id),
            track_epoch_frame_index=(
                None
                if track_epoch_frame_index is None
                else int(track_epoch_frame_index)
            ),
            frame_index=int(frame_index),
            timestamp_ms=timestamp,
            backend_id=self.backend_id,
            embedding=vector.tobytes(order="C"),
            embedding_dim=int(vector.size),
            embedding_norm=None if embedding_norm is None else float(embedding_norm),
            pad_status=pad,
            pad_live_score=None if pad_live_score is None else float(pad_live_score),
            pad_spoof_score=None if pad_spoof_score is None else float(pad_spoof_score),
            decision_status=str(decision_status or "unknown"),
            decision_label=private_decision_label,
            best_label=private_best_label,
            best_score=None if best_score is None else float(best_score),
            second_label=private_second_label,
            second_score=None if second_score is None else float(second_score),
            margin=None if margin is None else float(margin),
            face_bbox_json=json.dumps(None if face_bbox is None else list(face_bbox), separators=(",", ":")),
            track_bbox_json=json.dumps(list(track_bbox), separators=(",", ":")),
            pose_direction=None if pose_direction is None else str(pose_direction),
            quality_json=json.dumps(dict(quality_metrics or {}), separators=(",", ":"), sort_keys=True),
            association_ambiguous=int(bool(association_ambiguous)),
        )
        with self._lock:
            # Re-check after vector preparation in case another record call for
            # the same track won the interval while this one copied bytes.
            previous = self._last_by_track.get(key)
            if (
                previous is not None
                and timestamp - previous < self.min_interval_ms
                and self._last_signature_by_track.get(key) == signature
            ):
                self._skipped_rate += 1
                return False
            self._last_by_track[key] = timestamp
            self._last_by_track.move_to_end(key)
            self._last_signature_by_track[key] = signature
            while len(self._last_by_track) > self.max_observations:
                expired_key, _expired_timestamp = self._last_by_track.popitem(last=False)
                self._last_signature_by_track.pop(expired_key, None)
            self._pending.append(row)
            self._bound_pending_locked()
            self._recorded += 1
        return True

    def flush(self) -> int:
        with self._lock:
            if not self._pending:
                return 0
            batch = self._pending
            self._pending = []
        placeholders = ",".join("?" for _ in self._COLUMNS)
        columns = ",".join(self._COLUMNS)
        try:
            with self._connect() as database:
                database.executemany(
                    f"INSERT OR IGNORE INTO observations ({columns}) VALUES ({placeholders})",
                    [row.sql_values() for row in batch],
                )
                database.execute(
                    "DELETE FROM observations WHERE rowid < COALESCE("
                    "(SELECT rowid FROM observations "
                    "ORDER BY rowid DESC LIMIT 1 OFFSET ?), -1)",
                    (self.max_observations - 1,),
                )
                database.commit()
                self._persisted = int(
                    database.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
                )
            self._tighten_private_permissions()
        except Exception:
            with self._lock:
                self._pending = batch + self._pending
                self._bound_pending_locked()
            raise
        return len(batch)

    def status(self) -> dict[str, int | bool | float]:
        with self._lock:
            return {
                "enabled": True,
                "pending": len(self._pending),
                "persisted": self._persisted,
                "recorded": self._recorded,
                "skipped_pad": self._skipped_pad,
                "skipped_rate": self._skipped_rate,
                "dropped_pending": self._dropped_pending,
                "rate_limit_keys": len(self._last_by_track),
                "max_observations": self.max_observations,
                "min_interval_seconds": self.min_interval_ms / 1_000.0,
                "require_live_pad": self.require_live_pad,
            }

    def close(self) -> None:
        self.flush()
