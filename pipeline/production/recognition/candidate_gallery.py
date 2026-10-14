"""Bounded native face captures for agent-reviewed candidate enrollment.

The live engine already owns face alignment and AdaFace inference.  This store
keeps only a few exact aligned face images with the embeddings produced from
those same pixels.  Embedding similarity is used for retrieval only; review
actions are the sole authority for same/different candidate identity state.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Iterable, Mapping

import cv2
import numpy as np

from pipeline.production.recognition.gallery_ids import candidate_encounter_id


CANDIDATE_GALLERY_SCHEMA_VERSION = 1
_REVIEW_ACTIONS = {"link", "split", "cannot_link", "allow_link"}


@dataclass(frozen=True, slots=True)
class ReviewAction:
    sequence: int
    created_at: float
    action: str
    encounter_id: str
    other_encounter_id: str | None


@dataclass(frozen=True, slots=True)
class _PendingCapture:
    capture_id: str
    encounter_id: str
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
    aligned_face: np.ndarray
    pad_live_score: float | None
    face_bbox_json: str
    track_bbox_json: str
    quality_json: str


def _unit(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if not len(vector) or not np.isfinite(vector).all():
        raise ValueError("embedding must be finite and nonempty")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("embedding norm must be positive")
    return vector / norm


def _profile_id(members: Iterable[str]) -> str:
    ordered = sorted(str(member) for member in members)
    digest = hashlib.sha256(
        ("profile:" + ":".join(ordered)).encode("utf-8")
    ).hexdigest()[:12]
    return f"profile-{digest}"


def replay_review_topology(
    encounter_ids: Iterable[str],
    actions: Iterable[ReviewAction],
) -> dict[str, Any]:
    """Replay explicit same/different actions without reading biometric pixels."""
    saved_ids = {str(encounter_id) for encounter_id in encounter_ids}
    profiles: dict[str, set[str]] = {
        encounter_id: {encounter_id}
        for encounter_id in saved_ids
    }
    profile_of = {encounter_id: encounter_id for encounter_id in saved_ids}
    cannot_link: set[frozenset[str]] = set()
    replay = {"actions": 0, "applied": 0, "noop": 0, "stale": 0, "invalid": 0}

    def profiles_conflict(first_profile: str, second_profile: str) -> bool:
        return any(
            frozenset((first, second)) in cannot_link
            for first in profiles[first_profile]
            for second in profiles[second_profile]
        )

    for item in actions:
        replay["actions"] += 1
        first = str(item.encounter_id)
        second = (
            None
            if item.other_encounter_id is None
            else str(item.other_encounter_id)
        )
        required = [first] + ([] if second is None else [second])
        if any(encounter_id not in saved_ids for encounter_id in required):
            replay["stale"] += 1
            continue

        if item.action == "link":
            if second is None:
                replay["invalid"] += 1
                continue
            first_profile = profile_of[first]
            second_profile = profile_of[second]
            if first_profile == second_profile:
                replay["noop"] += 1
                replay["applied"] += 1
                continue
            if profiles_conflict(first_profile, second_profile):
                replay["invalid"] += 1
                continue
            merged = profiles[first_profile] | profiles[second_profile]
            target = min(first_profile, second_profile)
            source = second_profile if target == first_profile else first_profile
            profiles[target] = merged
            del profiles[source]
            for encounter_id in merged:
                profile_of[encounter_id] = target
        elif item.action == "split":
            source = profile_of[first]
            if len(profiles[source]) == 1:
                replay["noop"] += 1
                replay["applied"] += 1
                continue
            profiles[source].remove(first)
            target = f"split:{item.sequence}:{first}"
            profiles[target] = {first}
            profile_of[first] = target
        elif item.action == "cannot_link":
            if second is None or profile_of[first] == profile_of[second]:
                replay["invalid"] += 1
                continue
            cannot_link.add(frozenset((first, second)))
        elif item.action == "allow_link":
            if second is None:
                replay["invalid"] += 1
                continue
            cannot_link.discard(frozenset((first, second)))
        else:
            replay["invalid"] += 1
            continue
        replay["applied"] += 1

    ordered_profiles = sorted(
        (tuple(sorted(members)) for members in profiles.values()),
        key=lambda members: members,
    )
    ordered_cannot_link = sorted(
        (tuple(sorted(pair)) for pair in cannot_link),
        key=lambda pair: pair,
    )
    graph: dict[str, dict[str, Any]] = {}
    for members in ordered_profiles:
        pid = _profile_id(members)
        for encounter_id in members:
            graph[encounter_id] = {
                "profile_id": pid,
                "profile_size": len(members),
                "cannot_link_count": sum(
                    encounter_id in pair for pair in cannot_link
                ),
            }
    return {
        "profiles": ordered_profiles,
        "cannot_link_pairs": ordered_cannot_link,
        "encounter_graph": graph,
        "action_replay": replay,
    }


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt" and not path.exists():
        path.touch(mode=0o600)
    database = sqlite3.connect(path, timeout=2.0)
    database.row_factory = sqlite3.Row
    _tighten_private_permissions(path)
    return database


def _tighten_private_permissions(path: Path) -> None:
    if os.name == "nt":
        return
    for candidate in (
        path,
        Path(str(path) + "-wal"),
        Path(str(path) + "-shm"),
    ):
        try:
            candidate.chmod(0o600)
        except FileNotFoundError:
            continue


def _schema_tables(database: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in database.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }


def _read_actions(database: sqlite3.Connection) -> list[ReviewAction]:
    return [
        ReviewAction(
            sequence=int(row["sequence"]),
            created_at=float(row["created_at"]),
            action=str(row["action"]),
            encounter_id=str(row["encounter_id"]),
            other_encounter_id=(
                None
                if row["other_encounter_id"] is None
                else str(row["other_encounter_id"])
            ),
        )
        for row in database.execute(
            "SELECT sequence,created_at,action,encounter_id,other_encounter_id "
            "FROM review_actions ORDER BY sequence"
        ).fetchall()
    ]


def _existing_encounter_ids(database: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in database.execute(
            "SELECT DISTINCT encounter_id FROM captures"
        ).fetchall()
    }


def _delete_review_state(
    database: sqlite3.Connection,
    encounter_ids: Iterable[str],
) -> None:
    identifiers = tuple(sorted({str(value) for value in encounter_ids if str(value)}))
    if not identifiers:
        return
    placeholders = ",".join("?" for _ in identifiers)
    database.execute(
        f"DELETE FROM review_actions WHERE encounter_id IN ({placeholders}) "
        f"OR other_encounter_id IN ({placeholders})",
        identifiers + identifiers,
    )


def _prune_deleted_encounters(database: sqlite3.Connection) -> None:
    # Old run/epoch IDs cannot reappear after the engine that created them is
    # gone. Keep only a bounded recent tombstone set for the active pilot.
    database.execute(
        "DELETE FROM deleted_encounters WHERE rowid IN ("
        "SELECT rowid FROM deleted_encounters ORDER BY deleted_at DESC "
        "LIMIT -1 OFFSET 5000)"
    )


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (int(stat.st_mtime_ns), int(stat.st_size))


class CandidateFaceStore:
    """Persist a few exact model-input faces for each clear unknown encounter."""

    def __init__(
        self,
        path: Path,
        *,
        backend_id: str,
        enrolled_hold_threshold: float,
        min_interval_seconds: float = 1.5,
        max_captures: int = 1_500,
        max_captures_per_encounter: int = 3,
    ) -> None:
        self.path = Path(path)
        self.backend_id = str(backend_id)
        self.enrolled_hold_threshold = float(enrolled_hold_threshold)
        self.min_interval_ms = max(0.0, float(min_interval_seconds) * 1_000.0)
        self.max_captures = max(1, int(max_captures))
        self.max_captures_per_encounter = max(
            1,
            int(max_captures_per_encounter),
        )
        self._lock = threading.Lock()
        self._pending: list[_PendingCapture] = []
        self._encounter_counts: dict[str, int] = {}
        self._last_by_encounter: dict[str, float] = {}
        self._deleted_encounters: set[str] = set()
        self._protected_encounters: set[str] = set()
        self._storage_signature: tuple[
            tuple[int, int] | None,
            tuple[int, int] | None,
        ] | None = None
        self._persisted = 0
        self._captured = 0
        self._skipped_pad = 0
        self._skipped_not_unknown = 0
        self._skipped_near_enrolled = 0
        self._skipped_ambiguous = 0
        self._skipped_rate = 0
        self._skipped_encounter_full = 0
        self._skipped_capacity = 0
        self._dropped_pending = 0
        self._ensure_database()
        self._refresh_runtime_state()

    def _database_signature(
        self,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        return (
            _file_signature(self.path),
            _file_signature(Path(str(self.path) + "-wal")),
        )

    def _ensure_database(self) -> None:
        with _connect(self.path) as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("PRAGMA synchronous=NORMAL")
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS captures (
                    capture_id TEXT PRIMARY KEY,
                    encounter_id TEXT NOT NULL,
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
                    face_png BLOB NOT NULL,
                    face_sha256 TEXT NOT NULL,
                    face_width INTEGER NOT NULL,
                    face_height INTEGER NOT NULL,
                    pad_live_score REAL,
                    face_bbox_json TEXT NOT NULL,
                    track_bbox_json TEXT NOT NULL,
                    quality_json TEXT NOT NULL
                )
                """
            )
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS review_actions (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    action TEXT NOT NULL,
                    encounter_id TEXT NOT NULL,
                    other_encounter_id TEXT
                )
                """
            )
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS deleted_encounters (
                    encounter_id TEXT PRIMARY KEY,
                    deleted_at REAL NOT NULL
                )
                """
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_candidate_capture_encounter "
                "ON captures(encounter_id, timestamp_ms)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_candidate_capture_created "
                "ON captures(created_at)"
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_candidate_review_time "
                "ON review_actions(created_at, sequence)"
            )
            database.execute(
                f"PRAGMA user_version={CANDIDATE_GALLERY_SCHEMA_VERSION}"
            )
            database.commit()
        _tighten_private_permissions(self.path)

    def _refresh_runtime_state(self) -> None:
        signature = self._database_signature()
        for attempt in range(2):
            before = signature
            with _connect(self.path) as database:
                rows = database.execute(
                    "SELECT encounter_id,COUNT(*) AS capture_count,"
                    "MAX(timestamp_ms) AS last_timestamp "
                    "FROM captures GROUP BY encounter_id"
                ).fetchall()
                deleted = {
                    str(row[0])
                    for row in database.execute(
                        "SELECT encounter_id FROM deleted_encounters"
                    ).fetchall()
                }
                actions = _read_actions(database)
                topology = replay_review_topology(
                    (str(row["encounter_id"]) for row in rows),
                    actions,
                )
                protected = {
                    encounter_id
                    for members in topology["profiles"]
                    if len(members) > 1
                    for encounter_id in members
                }
                protected.update(
                    encounter_id
                    for action in actions
                    for encounter_id in (
                        action.encounter_id,
                        action.other_encounter_id,
                    )
                    if encounter_id is not None
                )
                persisted = int(
                    database.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
                )
            signature = self._database_signature()
            if before == signature or attempt == 1:
                break
        with self._lock:
            pending_counts: dict[str, int] = {}
            pending_last: dict[str, float] = {}
            for item in self._pending:
                pending_counts[item.encounter_id] = (
                    pending_counts.get(item.encounter_id, 0) + 1
                )
                pending_last[item.encounter_id] = max(
                    pending_last.get(item.encounter_id, float("-inf")),
                    item.timestamp_ms,
                )
            self._encounter_counts = {
                str(row["encounter_id"]): int(row["capture_count"])
                + pending_counts.get(str(row["encounter_id"]), 0)
                for row in rows
            }
            for encounter_id, count in pending_counts.items():
                self._encounter_counts.setdefault(encounter_id, count)
            self._last_by_encounter = {
                str(row["encounter_id"]): max(
                    float(row["last_timestamp"]),
                    pending_last.get(
                        str(row["encounter_id"]),
                        float("-inf"),
                    ),
                )
                for row in rows
            }
            for encounter_id, timestamp in pending_last.items():
                self._last_by_encounter.setdefault(encounter_id, timestamp)
            self._deleted_encounters = deleted
            self._protected_encounters = protected
            self._persisted = persisted
            self._storage_signature = signature

    def record(
        self,
        *,
        run_id: str,
        slot_id: str,
        camera_role: str | None,
        track_id: int,
        track_epoch_frame_index: int | None,
        frame_index: int,
        timestamp_ms: float,
        embedding: np.ndarray,
        embedding_norm: float | None,
        aligned_face: np.ndarray,
        pad_status: str,
        pad_live_score: float | None,
        decision_status: str,
        best_score: float | None,
        face_bbox: tuple[int, int, int, int] | None,
        track_bbox: tuple[int, int, int, int],
        quality_metrics: Mapping[str, Any] | None,
        association_ambiguous: bool,
    ) -> bool:
        """Queue one exact native AdaFace input when it is a clear unknown."""
        if str(pad_status or "") != "live":
            with self._lock:
                self._skipped_pad += 1
            return False
        if str(decision_status or "") != "unknown":
            with self._lock:
                self._skipped_not_unknown += 1
            return False
        if association_ambiguous:
            with self._lock:
                self._skipped_ambiguous += 1
            return False
        if (
            best_score is not None
            and float(best_score) >= self.enrolled_hold_threshold
        ):
            with self._lock:
                self._skipped_near_enrolled += 1
            return False

        vector = np.asarray(embedding, dtype="<f4").reshape(-1)
        if not len(vector) or not np.isfinite(vector).all():
            return False
        face = np.asarray(aligned_face)
        if (
            face.shape != (112, 112, 3)
            or face.dtype != np.uint8
            or not face.flags.c_contiguous
        ):
            face = np.ascontiguousarray(face, dtype=np.uint8)
        if face.shape != (112, 112, 3):
            return False

        encounter_id = candidate_encounter_id(
            str(run_id),
            str(slot_id),
            int(track_id),
            (
                None
                if track_epoch_frame_index is None
                else int(track_epoch_frame_index)
            ),
            self.backend_id,
        )
        timestamp = float(timestamp_ms)
        with self._lock:
            if encounter_id in self._deleted_encounters:
                return False
            count = self._encounter_counts.get(encounter_id, 0)
            if count >= self.max_captures_per_encounter:
                self._skipped_encounter_full += 1
                return False
            previous = self._last_by_encounter.get(encounter_id)
            if (
                previous is not None
                and timestamp - previous < self.min_interval_ms
            ):
                self._skipped_rate += 1
                return False
            if (
                self._persisted + len(self._pending) >= self.max_captures
                and len(self._protected_encounters)
                == len(self._encounter_counts)
            ):
                self._skipped_capacity += 1
                return False
            if len(self._pending) >= self.max_captures:
                self._dropped_pending += 1
                return False

            source_key = (
                f"{run_id}:{slot_id}:{int(frame_index)}:{int(track_id)}:"
                f"{track_epoch_frame_index}:{self.backend_id}"
            )
            capture_id = hashlib.sha256(
                source_key.encode("utf-8")
            ).hexdigest()[:32]
            self._pending.append(
                _PendingCapture(
                    capture_id=capture_id,
                    encounter_id=encounter_id,
                    created_at=time.time(),
                    run_id=str(run_id),
                    slot_id=str(slot_id),
                    camera_role=(
                        None if camera_role is None else str(camera_role)
                    ),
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
                    embedding_norm=(
                        None
                        if embedding_norm is None
                        else float(embedding_norm)
                    ),
                    aligned_face=face.copy(),
                    pad_live_score=(
                        None
                        if pad_live_score is None
                        else float(pad_live_score)
                    ),
                    face_bbox_json=json.dumps(
                        None if face_bbox is None else list(face_bbox),
                        separators=(",", ":"),
                    ),
                    track_bbox_json=json.dumps(
                        list(track_bbox),
                        separators=(",", ":"),
                    ),
                    quality_json=json.dumps(
                        dict(quality_metrics or {}),
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                )
            )
            self._encounter_counts[encounter_id] = count + 1
            self._last_by_encounter[encounter_id] = timestamp
            self._captured += 1
        return True

    @staticmethod
    def _encoded_row(item: _PendingCapture) -> tuple[Any, ...]:
        ok, encoded = cv2.imencode(
            ".png",
            item.aligned_face,
            [cv2.IMWRITE_PNG_COMPRESSION, 3],
        )
        if not ok:
            raise RuntimeError("could not encode candidate face PNG")
        face_png = encoded.tobytes()
        return (
            item.capture_id,
            item.encounter_id,
            item.created_at,
            item.run_id,
            item.slot_id,
            item.camera_role,
            item.track_id,
            item.track_epoch_frame_index,
            item.frame_index,
            item.timestamp_ms,
            item.backend_id,
            item.embedding,
            item.embedding_dim,
            item.embedding_norm,
            face_png,
            hashlib.sha256(face_png).hexdigest(),
            int(item.aligned_face.shape[1]),
            int(item.aligned_face.shape[0]),
            item.pad_live_score,
            item.face_bbox_json,
            item.track_bbox_json,
            item.quality_json,
        )

    def flush(self) -> int:
        with self._lock:
            if not self._pending:
                batch: list[_PendingCapture] = []
            else:
                batch = self._pending
                self._pending = []
        if not batch:
            if self._database_signature() != self._storage_signature:
                self._refresh_runtime_state()
            return 0
        try:
            rows = [self._encoded_row(item) for item in batch]
            with _connect(self.path) as database:
                database.executemany(
                    """
                    INSERT OR IGNORE INTO captures (
                        capture_id,encounter_id,created_at,run_id,slot_id,
                        camera_role,track_id,track_epoch_frame_index,frame_index,
                        timestamp_ms,backend_id,embedding,embedding_dim,
                        embedding_norm,face_png,face_sha256,face_width,
                        face_height,pad_live_score,face_bbox_json,
                        track_bbox_json,quality_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    rows,
                )
                encounter_ids = _existing_encounter_ids(database)
                actions = _read_actions(database)
                topology = replay_review_topology(
                    encounter_ids,
                    actions,
                )
                protected = {
                    encounter_id
                    for members in topology["profiles"]
                    if len(members) > 1
                    for encounter_id in members
                }
                protected.update(
                    encounter_id
                    for action in actions
                    for encounter_id in (
                        action.encounter_id,
                        action.other_encounter_id,
                    )
                    if encounter_id is not None
                )
                all_rows = database.execute(
                    "SELECT rowid,encounter_id FROM captures "
                    "ORDER BY created_at,rowid"
                ).fetchall()
                excess = len(all_rows) - self.max_captures
                if excess > 0:
                    deletable = [
                        int(row["rowid"])
                        for row in all_rows
                        if str(row["encounter_id"]) not in protected
                    ][:excess]
                    if deletable:
                        database.executemany(
                            "DELETE FROM captures WHERE rowid=?",
                            [(rowid,) for rowid in deletable],
                        )
                remaining_excess = int(
                    database.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
                ) - self.max_captures
                if remaining_excess > 0:
                    # Existing reviewed/profile evidence remains preferred.
                    # If every old row is protected, drop newest rows from this
                    # just-flushed batch rather than exceeding the privacy cap.
                    for item in reversed(batch):
                        if remaining_excess <= 0:
                            break
                        deleted = database.execute(
                            "DELETE FROM captures WHERE capture_id=?",
                            (item.capture_id,),
                        ).rowcount
                        remaining_excess -= max(0, int(deleted))
                if remaining_excess > 0:
                    raise RuntimeError("candidate face retention cap could not be restored")
                database.commit()
            _tighten_private_permissions(self.path)
        except Exception:
            with self._lock:
                self._pending = batch + self._pending
            raise
        self._refresh_runtime_state()
        return len(batch)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "pending": len(self._pending),
                "persisted": self._persisted,
                "encounters": len(self._encounter_counts),
                "captured": self._captured,
                "skipped_pad": self._skipped_pad,
                "skipped_not_unknown": self._skipped_not_unknown,
                "skipped_near_enrolled": self._skipped_near_enrolled,
                "skipped_ambiguous": self._skipped_ambiguous,
                "skipped_rate": self._skipped_rate,
                "skipped_encounter_full": self._skipped_encounter_full,
                "skipped_capacity": self._skipped_capacity,
                "dropped_pending": self._dropped_pending,
                "max_captures": self.max_captures,
                "max_captures_per_encounter": (
                    self.max_captures_per_encounter
                ),
                "min_interval_seconds": self.min_interval_ms / 1_000.0,
                "stores_exact_aligned_faces": True,
                "automatic_linking": False,
            }

    def close(self) -> None:
        self.flush()


def _require_candidate_schema(database: sqlite3.Connection) -> None:
    required = {"captures", "review_actions", "deleted_encounters"}
    if not required.issubset(_schema_tables(database)):
        raise ValueError("candidate face database does not match the expected schema")


def _capture_rows(database: sqlite3.Connection) -> list[sqlite3.Row]:
    return database.execute(
        "SELECT capture_id,encounter_id,created_at,run_id,slot_id,camera_role,"
        "track_id,track_epoch_frame_index,frame_index,timestamp_ms,backend_id,"
        "embedding,embedding_dim,embedding_norm,face_sha256,face_width,"
        "face_height,pad_live_score,face_bbox_json,track_bbox_json,quality_json "
        "FROM captures ORDER BY created_at,capture_id"
    ).fetchall()


def candidate_review_payload(path: Path) -> dict[str, Any]:
    """Return review metadata and retrieval ranking, never vectors or pixels."""
    source = Path(path)
    if not source.is_file():
        return {
            "available": False,
            "mode": "capture_review",
            "encounters": [],
            "reason": "No native candidate faces have been captured yet.",
        }
    with sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    ) as database:
        database.row_factory = sqlite3.Row
        _require_candidate_schema(database)
        rows = _capture_rows(database)
        actions = _read_actions(database)
        deleted_count = int(
            database.execute(
                "SELECT COUNT(*) FROM deleted_encounters"
            ).fetchone()[0]
        )
        action_count = int(
            database.execute(
                "SELECT COUNT(*) FROM review_actions"
            ).fetchone()[0]
        )

    by_encounter: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        by_encounter.setdefault(str(row["encounter_id"]), []).append(row)
    topology = replay_review_topology(by_encounter, actions)
    centroids: dict[str, tuple[str, np.ndarray]] = {}
    for encounter_id, captures in by_encounter.items():
        vectors: list[np.ndarray] = []
        backends = {str(row["backend_id"]) for row in captures}
        if len(backends) != 1:
            continue
        for row in captures:
            dimension = int(row["embedding_dim"])
            vector = np.frombuffer(row["embedding"], dtype="<f4")
            if vector.size != dimension:
                continue
            vectors.append(_unit(vector))
        if vectors:
            dimensions = {int(vector.size) for vector in vectors}
            if len(dimensions) != 1:
                continue
            centroids[encounter_id] = (
                next(iter(backends)),
                _unit(np.mean(np.stack(vectors), axis=0)),
            )

    profile_by_encounter = {
        encounter_id: str(
            topology["encounter_graph"].get(encounter_id, {}).get("profile_id")
            or _profile_id((encounter_id,))
        )
        for encounter_id in by_encounter
    }
    conflicting_profiles = {
        frozenset(
            (
                profile_by_encounter[first],
                profile_by_encounter[second],
            )
        )
        for first, second in topology["cannot_link_pairs"]
        if first in profile_by_encounter
        and second in profile_by_encounter
        and profile_by_encounter[first] != profile_by_encounter[second]
    }

    ranked_candidates: dict[str, list[str]] = {
        encounter_id: [] for encounter_id in by_encounter
    }
    compatible_groups: dict[tuple[str, int], list[str]] = {}
    for encounter_id, (backend_id, centroid) in centroids.items():
        compatible_groups.setdefault(
            (backend_id, int(centroid.size)),
            [],
        ).append(encounter_id)
    for group_ids in compatible_groups.values():
        if len(group_ids) < 2:
            continue
        group_ids.sort()
        matrix = np.stack([centroids[encounter_id][1] for encounter_id in group_ids])
        similarities = matrix @ matrix.T
        profile_positions: dict[str, list[int]] = {}
        for index, encounter_id in enumerate(group_ids):
            profile_positions.setdefault(
                profile_by_encounter[encounter_id],
                [],
            ).append(index)
        for positions in profile_positions.values():
            similarities[np.ix_(positions, positions)] = -np.inf
        for conflict in conflicting_profiles:
            first_profile, second_profile = tuple(conflict)
            first_positions = profile_positions.get(first_profile)
            second_positions = profile_positions.get(second_profile)
            if first_positions and second_positions:
                similarities[np.ix_(first_positions, second_positions)] = -np.inf
                similarities[np.ix_(second_positions, first_positions)] = -np.inf

        # The store is capped at 1,500 captures. Sorting each row in NumPy keeps
        # the bounded all-to-all retrieval work in native code instead of a
        # Python loop over every encounter pair. Stable sorting preserves the
        # prior deterministic encounter-id tie order.
        ranked_columns = np.argsort(
            -similarities,
            axis=1,
            kind="stable",
        )[:, :5]
        for row_index, encounter_id in enumerate(group_ids):
            ranked_candidates[encounter_id] = [
                group_ids[int(column_index)]
                for column_index in ranked_columns[row_index]
                if np.isfinite(similarities[row_index, int(column_index)])
            ]

    encounter_rows: list[dict[str, Any]] = []
    for encounter_id, captures in by_encounter.items():
        graph = topology["encounter_graph"].get(
            encounter_id,
            {
                "profile_id": _profile_id((encounter_id,)),
                "profile_size": 1,
                "cannot_link_count": 0,
            },
        )
        newest = max(float(row["created_at"]) for row in captures)
        first = captures[0]
        encounter_rows.append({
            "encounter_id": encounter_id,
            "created_at": newest,
            "run_id": str(first["run_id"]),
            "slot_id": str(first["slot_id"]),
            "camera_role": first["camera_role"],
            "track_id": int(first["track_id"]),
            "track_epoch_frame_index": first["track_epoch_frame_index"],
            "backend_id": str(first["backend_id"]),
            "capture_count": len(captures),
            **graph,
            "candidate_encounter_ids": ranked_candidates[encounter_id],
            "captures": [
                {
                    "capture_id": str(row["capture_id"]),
                    "created_at": float(row["created_at"]),
                    "frame_index": int(row["frame_index"]),
                    "timestamp_ms": float(row["timestamp_ms"]),
                    "face_sha256": str(row["face_sha256"]),
                    "face_width": int(row["face_width"]),
                    "face_height": int(row["face_height"]),
                    "pad_live_score": row["pad_live_score"],
                }
                for row in captures
            ],
        })
    encounter_rows.sort(
        key=lambda item: (float(item["created_at"]), str(item["encounter_id"])),
        reverse=True,
    )
    return {
        "available": bool(encounter_rows),
        "mode": "capture_review",
        "automatic_linking": False,
        "similarity_role": "retrieval_only",
        "reason": (
            "Similarity only ranks previous encounters to inspect. "
            "Same/different decisions come from the exact saved face images."
        ),
        "encounters": encounter_rows,
        "review_store": {
            "captures": len(rows),
            "encounters": len(encounter_rows),
            "review_actions": action_count,
            "deleted_encounters": deleted_count,
            "profiles": len(topology["profiles"]),
            "linked_profiles": sum(
                len(members) > 1 for members in topology["profiles"]
            ),
            "cannot_link_pairs": len(topology["cannot_link_pairs"]),
            "database_bytes": source.stat().st_size,
            "stores_face_pixels": True,
            "stores_identity_names": False,
        },
        "privacy": (
            "Exact 112x112 aligned face images and embeddings stay in the "
            "owner-only local candidate database. Identity names are not stored."
        ),
    }


def candidate_face_image(
    path: Path,
    capture_id: str,
) -> tuple[bytes, str] | None:
    source = Path(path)
    if not source.is_file():
        return None
    with sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    ) as database:
        row = database.execute(
            "SELECT face_png,face_sha256 FROM captures WHERE capture_id=?",
            (str(capture_id),),
        ).fetchone()
    if row is None:
        return None
    face_png = bytes(row[0])
    expected_sha256 = str(row[1])
    if hashlib.sha256(face_png).hexdigest() != expected_sha256:
        raise ValueError("candidate face image failed integrity verification")
    return face_png, expected_sha256


def _validate_review_action(
    topology: dict[str, Any],
    action: str,
    first: str,
    second: str | None,
) -> None:
    graph = topology["encounter_graph"]
    if first not in graph:
        raise ValueError("encounter is not available")
    if action in {"link", "cannot_link", "allow_link"}:
        if second is None or second not in graph:
            raise ValueError(f"{action} requires another available encounter")
        if first == second:
            raise ValueError("review actions require distinct encounters")
    if action == "cannot_link" and (
        graph[first]["profile_id"] == graph[second]["profile_id"]
    ):
        raise ValueError("split linked encounters before marking them different")
    if action == "link" and second is not None:
        first_members = next(
            set(members)
            for members in topology["profiles"]
            if first in members
        )
        second_members = next(
            set(members)
            for members in topology["profiles"]
            if second in members
        )
        cannot = {
            frozenset(pair)
            for pair in topology["cannot_link_pairs"]
        }
        if any(
            frozenset((a, b)) in cannot
            for a in first_members
            for b in second_members
        ):
            raise ValueError("different-person review evidence blocks this link")


def apply_candidate_review_action(
    path: Path,
    action: str,
    encounter_id: str,
    other_encounter_id: str | None = None,
) -> dict[str, Any]:
    """Persist one explicit review decision in the candidate database."""
    source = Path(path)
    normalized = str(action).strip().casefold()
    first = str(encounter_id).strip()
    second = (
        None
        if other_encounter_id is None
        else str(other_encounter_id).strip() or None
    )
    if normalized not in {*_REVIEW_ACTIONS, "delete"}:
        raise ValueError("unsupported face-gallery review action")
    if not first:
        raise ValueError("encounter_id is required")
    if not source.is_file():
        raise ValueError("candidate face database does not exist")

    with _connect(source) as database:
        _require_candidate_schema(database)
        encounter_ids = _existing_encounter_ids(database)
        topology = replay_review_topology(
            encounter_ids,
            _read_actions(database),
        )
        if normalized == "delete":
            if first not in encounter_ids:
                raise ValueError("encounter is not available")
            database.execute(
                "DELETE FROM captures WHERE encounter_id=?",
                (first,),
            )
            database.execute(
                "INSERT OR REPLACE INTO deleted_encounters "
                "(encounter_id,deleted_at) VALUES (?,?)",
                (first, time.time()),
            )
            _delete_review_state(database, (first,))
            _prune_deleted_encounters(database)
            database.commit()
            return {
                "ok": True,
                "action": normalized,
                "encounter_id": first,
            }

        _validate_review_action(
            topology,
            normalized,
            first,
            second,
        )
        database.execute(
            "INSERT INTO review_actions "
            "(created_at,action,encounter_id,other_encounter_id) "
            "VALUES (?,?,?,?)",
            (time.time(), normalized, first, second),
        )
        database.commit()
    return {
        "ok": True,
        "action": normalized,
        "encounter_id": first,
        "other_encounter_id": second,
    }


def candidate_profile_export(
    path: Path,
    encounter_id: str,
    *,
    max_samples: int = 12,
) -> dict[str, Any]:
    """Return one explicitly linked profile for source-backed enrollment."""
    source = Path(path)
    target = str(encounter_id).strip()
    if not target:
        raise ValueError("encounter_id is required")
    if not source.is_file():
        raise ValueError("candidate face database does not exist")
    with sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    ) as database:
        database.row_factory = sqlite3.Row
        _require_candidate_schema(database)
        encounter_ids = _existing_encounter_ids(database)
        topology = replay_review_topology(
            encounter_ids,
            _read_actions(database),
        )
        members = next(
            (tuple(group) for group in topology["profiles"] if target in group),
            None,
        )
        if members is None:
            raise ValueError("encounter is not available")
        if len(members) < 2:
            raise ValueError(
                "promotion requires at least two encounters explicitly reviewed as the same person"
            )
        placeholders = ",".join("?" for _ in members)
        rows = database.execute(
            "SELECT capture_id,encounter_id,created_at,track_id,frame_index,"
            "timestamp_ms,backend_id,embedding,embedding_dim,embedding_norm,"
            "face_png,face_sha256,quality_json "
            f"FROM captures WHERE encounter_id IN ({placeholders}) "
            "ORDER BY encounter_id,timestamp_ms,capture_id",
            members,
        ).fetchall()
    if not rows:
        raise ValueError("reviewed profile has no retained candidate faces")

    by_encounter: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        by_encounter.setdefault(str(row["encounter_id"]), []).append(row)
    selected: list[sqlite3.Row] = []
    depth = 0
    limit = max(1, min(int(max_samples), 64))
    ordered_members = sorted(by_encounter)
    while len(selected) < limit:
        added = False
        for member in ordered_members:
            captures = by_encounter[member]
            if depth < len(captures):
                selected.append(captures[depth])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        depth += 1

    backend_ids = {str(row["backend_id"]) for row in selected}
    dimensions = {int(row["embedding_dim"]) for row in selected}
    if len(backend_ids) != 1 or len(dimensions) != 1:
        raise ValueError("reviewed profile mixes incompatible embedding backends")
    samples = []
    for row in selected:
        dimension = int(row["embedding_dim"])
        vector = np.frombuffer(row["embedding"], dtype="<f4").copy()
        if vector.size != dimension:
            raise ValueError("candidate embedding payload is malformed")
        face_png = bytes(row["face_png"])
        face_sha256 = str(row["face_sha256"])
        if hashlib.sha256(face_png).hexdigest() != face_sha256:
            raise ValueError("candidate face image failed integrity verification")
        try:
            quality = json.loads(str(row["quality_json"] or "{}"))
        except (TypeError, ValueError, json.JSONDecodeError):
            quality = {}
        samples.append({
            "capture_id": str(row["capture_id"]),
            "encounter_id": str(row["encounter_id"]),
            "track_id": int(row["track_id"]),
            "frame_index": int(row["frame_index"]),
            "timestamp_ms": float(row["timestamp_ms"]),
            "embedding": vector,
            "embedding_norm": (
                None
                if row["embedding_norm"] is None
                else float(row["embedding_norm"])
            ),
            "face_png": face_png,
            "face_sha256": face_sha256,
            "quality": quality if isinstance(quality, dict) else {},
        })
    return {
        "profile_id": _profile_id(members),
        "encounter_ids": list(members),
        "backend_id": next(iter(backend_ids)),
        "embedding_dim": next(iter(dimensions)),
        "samples": samples,
    }


def delete_candidate_profile(path: Path, encounter_id: str) -> int:
    """Delete/tombstone every encounter in one reviewed linked profile."""
    source = Path(path)
    target = str(encounter_id).strip()
    if not target or not source.is_file():
        return 0
    with _connect(source) as database:
        _require_candidate_schema(database)
        encounter_ids = _existing_encounter_ids(database)
        topology = replay_review_topology(
            encounter_ids,
            _read_actions(database),
        )
        members = next(
            (tuple(group) for group in topology["profiles"] if target in group),
            None,
        )
        if not members:
            return 0
        placeholders = ",".join("?" for _ in members)
        removed = int(
            database.execute(
                f"SELECT COUNT(*) FROM captures WHERE encounter_id IN ({placeholders})",
                members,
            ).fetchone()[0]
        )
        database.execute(
            f"DELETE FROM captures WHERE encounter_id IN ({placeholders})",
            members,
        )
        now = time.time()
        database.executemany(
            "INSERT OR REPLACE INTO deleted_encounters "
            "(encounter_id,deleted_at) VALUES (?,?)",
            [(member, now) for member in members],
        )
        _delete_review_state(database, members)
        _prune_deleted_encounters(database)
        database.commit()
    return removed


__all__ = [
    "apply_candidate_review_action",
    "candidate_face_image",
    "candidate_profile_export",
    "candidate_review_payload",
    "CandidateFaceStore",
    "CANDIDATE_GALLERY_SCHEMA_VERSION",
    "delete_candidate_profile",
    "replay_review_topology",
    "ReviewAction",
]
