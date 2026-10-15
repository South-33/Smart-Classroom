"""Bounded native face captures for operator-confirmed candidate enrollment.

The live engine already owns face alignment and AdaFace inference.  This store
keeps only a few exact aligned face images with the embeddings produced from
those same pixels.  Embedding similarity is used for retrieval only; review
actions are the sole authority for same/different candidate identity state.
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from functools import lru_cache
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
from pipeline.production.recognition.candidate_profiles import (
    PROFILE_MATCH_THRESHOLD,
    CAPTURE_CONTRACT,
    SAMPLE_IMPROVEMENT,
    build_candidate_profiles,
    sample_quality,
    select_capture_ids,
)


CANDIDATE_GALLERY_SCHEMA_VERSION = 1
_REVIEW_ACTIONS = {"link", "split", "cannot_link", "allow_link"}
_REVIEW_CACHE_LOCK = threading.Lock()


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
    replaces_capture_id: str | None = None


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
        min_interval_seconds: float = 0.35,
        max_captures: int = 1_500,
        max_captures_per_encounter: int = 5,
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
        self._flush_lock = threading.Lock()
        self._pending: list[_PendingCapture] = []
        self._encounter_counts: dict[str, int] = {}
        self._last_by_encounter: dict[str, float] = {}
        self._deleted_encounters: set[str] = set()
        self._protected_encounters: set[str] = set()
        self._samples_by_encounter: dict[str, list[dict[str, Any]]] = {}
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
        self._replaced = 0
        self._skipped_inconsistent = 0
        self._skipped_no_improvement = 0
        self._skipped_complete = 0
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
                database.execute("BEGIN")
                rows = database.execute(
                    "SELECT encounter_id,COUNT(*) AS capture_count,"
                    "MAX(timestamp_ms) AS last_timestamp "
                    "FROM captures GROUP BY encounter_id"
                ).fetchall()
                saved_samples: dict[str, list[dict[str, Any]]] = {}
                for row in _capture_rows(database):
                    vector = np.frombuffer(row["embedding"], dtype="<f4").copy()
                    metrics = json.loads(str(row["quality_json"] or "{}"))
                    saved_samples.setdefault(str(row["encounter_id"]), []).append({
                        "capture_id": str(row["capture_id"]),
                        "embedding": _unit(vector),
                        "quality": sample_quality(
                            metrics,
                            json.loads(str(row["face_bbox_json"] or "null")),
                            float(metrics.get("face_confidence", 1.0)),
                        ),
                    })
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
            self._pending = [item for item in self._pending if item.encounter_id not in deleted]
            for item in self._pending:
                samples = saved_samples.setdefault(item.encounter_id, [])
                if item.replaces_capture_id:
                    samples[:] = [sample for sample in samples if sample["capture_id"] != item.replaces_capture_id]
                metrics = json.loads(item.quality_json)
                samples.append({
                    "capture_id": item.capture_id,
                    "embedding": _unit(np.frombuffer(item.embedding, dtype="<f4")),
                    "quality": sample_quality(metrics, json.loads(item.face_bbox_json), float(metrics.get("face_confidence", 1.0))),
                })
            self._samples_by_encounter = saved_samples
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
                encounter_id: len(samples)
                for encounter_id, samples in saved_samples.items()
            }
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
        normalized = _unit(vector)
        metrics = dict(quality_metrics or {})
        metrics["capture_contract"] = CAPTURE_CONTRACT
        quality = sample_quality(metrics, face_bbox, float(metrics.get("face_confidence", 1.0)))
        with self._lock:
            if encounter_id in self._deleted_encounters:
                return False
            count = self._encounter_counts.get(encounter_id, 0)
            saved = self._samples_by_encounter.get(encounter_id, [])
            # Track continuity is only a nomination. Each new face must also
            # agree with the first two immutable source faces in this epoch.
            if any(
                sample["embedding"].shape != normalized.shape
                or float(sample["embedding"] @ normalized) < PROFILE_MATCH_THRESHOLD
                for sample in saved[:2]
            ):
                self._skipped_inconsistent += 1
                return False
            if all(
                any(sample["quality"]["view"] == view and sample["quality"]["selection_score"] >= 0.7 for sample in saved)
                for view in ("center", "left", "right")
            ):
                self._skipped_complete += 1
                return False
            replacement = None
            replaceable = saved[2:]
            same_view = [sample for sample in replaceable if sample["quality"]["view"] == quality["view"]]
            if same_view or count >= self.max_captures_per_encounter:
                if encounter_id in self._protected_encounters:
                    self._skipped_encounter_full += 1
                    return False
                candidates = same_view or [sample for sample in replaceable if sample["quality"]["view"] == "unknown"]
                if not candidates:
                    self._skipped_encounter_full += 1
                    return False
                weakest = min(candidates, key=lambda sample: sample["quality"]["selection_score"])
                fills_view = not same_view and quality["view"] != "unknown"
                if not fills_view and quality["selection_score"] < weakest["quality"]["selection_score"] + SAMPLE_IMPROVEMENT:
                    self._skipped_no_improvement += 1
                    return False
                replacement = str(weakest["capture_id"])
            previous = self._last_by_encounter.get(encounter_id)
            if (
                previous is not None
                and timestamp - previous < self.min_interval_ms
            ):
                self._skipped_rate += 1
                return False
            if (
                self._persisted + len(self._pending) >= self.max_captures
                and replacement is None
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
            replacement_target = replacement
            if replacement:
                pending_original = next(
                    (item for item in self._pending if item.capture_id == replacement),
                    None,
                )
                if pending_original is not None:
                    self._pending.remove(pending_original)
                    replacement_target = pending_original.replaces_capture_id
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
                        metrics,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                    replaces_capture_id=replacement_target,
                )
            )
            if replacement:
                saved[:] = [sample for sample in saved if sample["capture_id"] != replacement]
                self._replaced += 1
            saved.append({"capture_id": capture_id, "embedding": normalized, "quality": quality})
            self._samples_by_encounter[encounter_id] = saved
            self._encounter_counts[encounter_id] = count + (0 if replacement else 1)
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
        # Encoding stays off the camera thread. Serialize flushes so a later
        # replacement cannot commit before the source it supersedes.
        with self._flush_lock:
            return self._flush_pending()

    def _flush_pending(self) -> int:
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
                database.execute("BEGIN IMMEDIATE")
                deleted = {str(row[0]) for row in database.execute("SELECT encounter_id FROM deleted_encounters")}
                retained = [(item, row) for item, row in zip(batch, rows, strict=True) if item.encounter_id not in deleted]
                # A replacement's original is released only in the same
                # transaction that durably inserts its better exact source.
                database.executemany(
                    "DELETE FROM captures WHERE capture_id=?",
                    [(item.replaces_capture_id,) for item, _row in retained if item.replaces_capture_id],
                )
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
                    [row for _item, row in retained],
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
                    # Remove whole encounters so a surviving profile never
                    # silently loses or changes its immutable seed faces.
                    removed = 0
                    for encounter_id in dict.fromkeys(
                        str(row["encounter_id"]) for row in all_rows
                        if str(row["encounter_id"]) not in protected
                    ):
                        removed += database.execute(
                            "DELETE FROM captures WHERE encounter_id=?",
                            (encounter_id,),
                        ).rowcount
                        if removed >= excess:
                            break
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
                "replaced": self._replaced,
                "skipped_inconsistent": self._skipped_inconsistent,
                "skipped_no_improvement": self._skipped_no_improvement,
                "skipped_complete": self._skipped_complete,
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
        "SELECT rowid AS capture_sequence,capture_id,encounter_id,created_at,run_id,slot_id,camera_role,"
        "track_id,track_epoch_frame_index,frame_index,timestamp_ms,backend_id,"
        "embedding,embedding_dim,embedding_norm,face_sha256,face_width,"
        "face_height,pad_live_score,face_bbox_json,track_bbox_json,quality_json "
        "FROM captures ORDER BY rowid"
    ).fetchall()


def candidate_review_payload(path: Path) -> dict[str, Any]:
    """Read one shared analysis per database revision; callers own their copy."""
    source = Path(path).resolve()
    signature = (_file_signature(source), _file_signature(Path(str(source) + "-wal")))
    with _REVIEW_CACHE_LOCK:
        report = _candidate_review_payload(source, signature)
    return deepcopy(report)


@lru_cache(maxsize=2)
def _candidate_review_payload(path: Path, signature: tuple[Any, ...]) -> dict[str, Any]:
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
        database.execute("BEGIN")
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
                    **sample_quality(
                        json.loads(str(row["quality_json"] or "{}")),
                        json.loads(str(row["face_bbox_json"] or "null")),
                        float(json.loads(str(row["quality_json"] or "{}")).get("face_confidence", 1.0)),
                    ),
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
        "profiles": build_candidate_profiles(rows, topology),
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
    *,
    confirmed_encounter_ids: list[str] | None = None,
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
    if normalized not in {*_REVIEW_ACTIONS, "delete", "separate"}:
        raise ValueError("unsupported face-gallery review action")
    if not first:
        raise ValueError("encounter_id is required")
    if not source.is_file():
        raise ValueError("candidate face database does not exist")

    with _connect(source) as database:
        database.execute("BEGIN IMMEDIATE")
        _require_candidate_schema(database)
        encounter_ids = _existing_encounter_ids(database)
        actions = _read_actions(database)
        topology = replay_review_topology(
            encounter_ids,
            actions,
        )
        if confirmed_encounter_ids is not None:
            if (
                normalized != "link"
                or not isinstance(confirmed_encounter_ids, list)
                or any(not isinstance(value, str) or not value.strip() for value in confirmed_encounter_ids)
            ):
                raise ValueError("confirmed encounters require a same-person review")
            members = set(confirmed_encounter_ids)
            if first == second or first not in members or second not in members or not members.issubset(encounter_ids):
                raise ValueError("confirmed profile encounters are no longer available")
            additions = []
            sequence = max((item.sequence for item in actions), default=0)
            for member in sorted(members - {first}):
                _validate_review_action(topology, "link", first, member)
                sequence += 1
                decision = ReviewAction(sequence, time.time(), "link", first, member)
                additions.append(decision)
                topology = replay_review_topology(encounter_ids, [*actions, *additions])
            database.executemany(
                "INSERT INTO review_actions (created_at,action,encounter_id,other_encounter_id) VALUES (?,?,?,?)",
                [(item.created_at, item.action, item.encounter_id, item.other_encounter_id) for item in additions],
            )
            return {"ok": True, "action": normalized, "confirmed_encounter_ids": sorted(members)}
        if normalized == "separate":
            if second is None or first == second or not {first, second}.issubset(encounter_ids):
                raise ValueError("separation requires two available distinct encounters")
            graph = topology["encounter_graph"]
            if graph[first]["profile_id"] == graph[second]["profile_id"]:
                database.execute(
                    "INSERT INTO review_actions (created_at,action,encounter_id) VALUES (?,?,?)",
                    (time.time(), "split", second),
                )
            database.execute(
                "INSERT INTO review_actions (created_at,action,encounter_id,other_encounter_id) VALUES (?,?,?,?)",
                (time.time(), "cannot_link", first, second),
            )
            database.commit()
            return {"ok": True, "action": normalized, "encounter_id": first, "other_encounter_id": second}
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
    max_samples: int = 5,
    confirmed_encounter_ids: list[str] | None = None,
    capture_ids: list[str] | None = None,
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
        if confirmed_encounter_ids is not None:
            members = tuple(sorted(set(confirmed_encounter_ids)))
            if target not in members or not set(members).issubset(encounter_ids):
                raise ValueError("confirmed profile encounters are no longer available")
            if any(set(pair).issubset(members) for pair in topology["cannot_link_pairs"]):
                raise ValueError("different-person review evidence blocks this promotion")
        elif len(members) < 2:
            raise ValueError(
                "promotion requires at least two encounters explicitly reviewed as the same person"
            )
        placeholders = ",".join("?" for _ in members)
        rows = database.execute(
            "SELECT capture_id,encounter_id,created_at,track_id,frame_index,"
            "timestamp_ms,backend_id,embedding,embedding_dim,embedding_norm,"
            "face_png,face_sha256,face_bbox_json,quality_json "
            f"FROM captures WHERE encounter_id IN ({placeholders}) "
            "ORDER BY encounter_id,timestamp_ms,capture_id",
            members,
        ).fetchall()
        if capture_ids is not None:
            selected_ids = set(capture_ids)
            rows = [row for row in rows if str(row["capture_id"]) in selected_ids]
            if not selected_ids or {str(row["capture_id"]) for row in rows} != selected_ids:
                raise ValueError("reviewed face samples changed; refresh the profile before naming it")
    if not rows:
        raise ValueError("reviewed profile has no retained candidate faces")
    if any(json.loads(str(row["quality_json"] or "{}")).get("capture_contract") != CAPTURE_CONTRACT for row in rows):
        raise ValueError("these captures predate full-source alignment; wait for new native face samples")
    if confirmed_encounter_ids is not None and len({str(row["face_sha256"]) for row in rows}) < 2:
        raise ValueError("naming requires at least two distinct exact source faces")

    chosen = select_capture_ids(rows, maximum=max(1, min(int(max_samples), 64)))
    by_capture = {str(row["capture_id"]): row for row in rows}
    selected = [by_capture[identifier] for identifier in chosen]

    backend_ids = {str(row["backend_id"]) for row in rows}
    dimensions = {int(row["embedding_dim"]) for row in rows}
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
        quality_details = sample_quality(
            quality,
            json.loads(str(row["face_bbox_json"] or "null")),
            float(quality.get("face_confidence", 1.0)),
        )
        quality["quality_score"] = quality_details["selection_score"]
        quality["min_face_side_px"] = quality_details["native_face_side_px"]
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


def delete_candidate_profile(
    path: Path,
    encounter_id: str,
    *,
    confirmed_encounter_ids: list[str] | None = None,
) -> int:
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
        if confirmed_encounter_ids is not None:
            members = tuple(sorted(set(confirmed_encounter_ids) & encounter_ids))
            if target not in members:
                raise ValueError("confirmed profile does not include its selected encounter")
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
