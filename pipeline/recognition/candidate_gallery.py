"""Bounded native face captures for operator-confirmed candidate enrollment.

The live engine already owns face alignment and AdaFace inference.  This store
keeps only a few exact aligned face images with the embeddings produced from
those same pixels. Similarity suggests provisional groups. Explicit review
actions are the sole authority for confirmed same/different candidate state.
"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import closing, contextmanager
from collections import Counter, defaultdict
from collections.abc import Iterator
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import TYPE_CHECKING, Any, Iterable, Mapping

import cv2
import msgpack
import numpy as np

from pipeline.runtime.tensorrt_manifest import file_sha256 as _sha256_file
from pipeline.recognition.gallery_ids import candidate_encounter_id
from pipeline.recognition.face_diagnostics import measure_aligned_face
from pipeline.recognition.half_lifecycle import (
    DEFAULT_CANDIDATE_PATH,
    RankCache,
    build_staged_encounters,
    gallery_embedding_namespace,
    load_full_registry_references,
    retention_evidence_encounters,
    route_half_lifecycle,
    rules_from_candidate,
    unit_vector,
)
from pipeline.recognition.candidate_profiles import (
    PROFILE_MATCH_THRESHOLD,
    CAPTURE_CONTRACT,
    SAMPLE_IMPROVEMENT,
    VIEWS,
    build_candidate_profiles,
    capture_quality,
    capture_view,
    face_on_track,
    sample_quality,
    select_capture_ids,
    stored_face_on_track,
)
from pipeline.runtime.types import track_association_is_ambiguous

if TYPE_CHECKING:
    from pipeline.recognition.live import CaptureScene, FaceCandidate
    from pipeline.runtime.types import FaceObservation


CANDIDATE_GALLERY_SCHEMA_VERSION = 1
LIFECYCLE_STATE_SCHEMA_VERSION = 1
_REVIEW_ACTIONS = {"link", "split", "cannot_link", "allow_link"}
_REVIEW_CACHE_LOCK = threading.Lock()
_COMPLETE_VIEW_SCORE = 0.7
_LIFECYCLE_REFRESH_SECONDS = 10.0
_ALL_CAPTURE_VIEWS = frozenset({"center", "left", "right"})


def _capture_views_complete(samples: list[dict[str, Any]]) -> bool:
    return all(
        any(
            sample["quality"]["eligible"]
            and sample["quality"]["view"] == view
            and sample["quality"]["selection_score"] >= _COMPLETE_VIEW_SCORE
            for sample in samples
        )
        for view in ("center", "left", "right")
    )


@dataclass(frozen=True, slots=True)
class CaptureDecision:
    """A source-bound collection result; true only when queued for saving."""

    status: str
    quality: dict[str, Any] | None = None

    def __bool__(self) -> bool:
        return self.status == "queued"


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
    scene: CaptureScene | None = None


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
    split_nonce = 0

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
            while target in profiles:
                split_nonce += 1
                target = f"split:{item.sequence}:{split_nonce}:{first}"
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


@contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt" and not path.exists():
        path.touch(mode=0o600)
    with closing(sqlite3.connect(path, timeout=2.0)) as database:
        database.row_factory = sqlite3.Row
        _tighten_private_permissions(path)
        with database:
            yield database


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


def _atomic_private_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            path.chmod(0o600)
    finally:
        temporary.unlink(missing_ok=True)


def _gallery_revision(rows: list[sqlite3.Row]) -> dict[str, Any]:
    # Count and tail ID cannot distinguish edits or restores under the same IDs.
    # _capture_rows supplies all routing fields and image digests, never pixels.
    digest = hashlib.sha256()
    pack = msgpack.Packer(use_bin_type=True).pack
    for row in rows:
        digest.update(pack(tuple(row)))
    return {"capture_count": len(rows), "sha256": digest.hexdigest()}


def _stable_lifecycle_projection(
    rows: list[Mapping[str, Any]],
    lifecycle: Mapping[str, Any],
) -> tuple[dict[str, Any], set[str]]:
    """Project replay-local half IDs to stable source-root identifiers."""
    capture_encounter = {
        str(row["capture_id"]): str(row["encounter_id"])
        for row in rows
    }
    route_to_stable: dict[str, str] = {}
    for state in lifecycle.get("half_profile_states") or []:
        encounters = [str(value) for value in state.get("encounter_ids") or []]
        if encounters:
            route_to_stable[str(state["profile_id"])] = f"half:{encounters[0]}"

    # A later upgrade can replace a view that affected intervening matches.
    # Retain its source for chronological replay, not as an active reference.
    changes_by_target: dict[str, set[str]] = defaultdict(set)
    for decision in lifecycle.get("trace") or []:
        target = decision.get("target")
        if decision.get("action") == "lock_half" or decision.get("updated_view"):
            changes_by_target[str(target)].add(str(decision["encounter_id"]))

    protected: set[str] = set()
    states: list[dict[str, Any]] = []
    for state in lifecycle.get("half_profile_states") or []:
        route_id = str(state["profile_id"])
        encounters = [str(value) for value in state.get("encounter_ids") or []]
        if not encounters:
            continue
        references = [
            str(value) for value in state.get("reference_capture_ids") or []
        ]
        defining = {encounters[0]}
        defining.update(
            capture_encounter[capture_id]
            for capture_id in references
            if capture_id in capture_encounter
        )
        defining.update(changes_by_target[route_id])
        protected.update(defining)
        states.append({
            **dict(state),
            "profile_id": route_to_stable[route_id],
            "root_encounter_id": encounters[0],
            "state_defining_encounter_ids": sorted(defining),
        })
    return (
        {
            "candidate_id": str(lifecycle["candidate_id"]),
            "full_profiles_loaded": int(lifecycle["full_profiles_loaded"]),
            "half_profiles": len(states),
            "locked_half_profiles": sum(
                str(state.get("state")) == "locked" for state in states
            ),
            "half_profile_states": states,
        },
        protected,
    )


def _derive_lifecycle_state(
    rows: list[Mapping[str, Any]],
    registry_path: Path,
    *,
    prepared: Mapping[str, Mapping[str, Any]] | None = None,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
    rank_cache: RankCache | None = None,
) -> tuple[dict[str, Any], set[str]]:
    if not rows:
        if rank_cache is not None:
            rank_cache.clear()
        candidate_id, _rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
        return ({
            "candidate_id": candidate_id,
            "full_profiles_loaded": 0,
            "half_profiles": 0,
            "locked_half_profiles": 0,
            "half_profile_states": [],
        }, set())
    backend_id, embedding_dim = gallery_embedding_namespace([rows])
    candidate_id, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    full_references = load_full_registry_references(
        registry_path,
        backend_id=backend_id,
        embedding_dim=embedding_dim,
        allow_missing=True,
    )
    routed = route_half_lifecycle(
        [rows],
        full_references,
        rules=rules,
        candidate_id=candidate_id,
        prepared=prepared,
        qualities=qualities,
        rank_cache=rank_cache,
    )
    return _stable_lifecycle_projection(rows, routed)


def _load_persisted_lifecycle_state(
    path: Path,
    rows: list[sqlite3.Row],
    registry_path: Path,
) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    if int(document.get("schema_version", -1)) != LIFECYCLE_STATE_SCHEMA_VERSION:
        return None
    source = document.get("source")
    lifecycle = document.get("lifecycle")
    if not isinstance(source, dict) or not isinstance(lifecycle, dict):
        return None
    try:
        if source.get("gallery_revision") != _gallery_revision(rows):
            return None
        if source.get("registry_sha256") != _sha256_file(registry_path):
            return None
        if source.get("candidate_sha256") != _sha256_file(DEFAULT_CANDIDATE_PATH):
            return None
    except OSError:
        return None
    candidate_id, _rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    if lifecycle.get("candidate_id") != candidate_id:
        return None
    return document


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


def _reviewed_encounters(actions: Iterable[ReviewAction]) -> set[str]:
    return {
        encounter_id
        for action in actions
        for encounter_id in (action.encounter_id, action.other_encounter_id)
        if encounter_id is not None
    }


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
    database.execute(
        "DELETE FROM deleted_encounters WHERE rowid IN ("
        "SELECT rowid FROM deleted_encounters ORDER BY deleted_at DESC "
        "LIMIT -1 OFFSET 5000)"
    )


_FileSignature = tuple[int, int] | None
_DatabaseSignature = tuple[_FileSignature, _FileSignature]
_LifecycleRevision = tuple[_DatabaseSignature, _FileSignature]


def _file_signature(path: Path) -> _FileSignature:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (int(stat.st_mtime_ns), int(stat.st_size))


def _database_signature(path: Path) -> _DatabaseSignature:
    # A reader can create an empty WAL. With no frames it cannot contain
    # newer evidence, so neither the writer nor review should recompute.
    wal = _file_signature(Path(str(path) + "-wal"))
    return _file_signature(path), wal if wal and wal[1] else None


class CandidateFaceStore:
    """Persist a bounded anonymous face set for every observed person."""

    def __init__(
        self,
        path: Path,
        *,
        backend_id: str,
        registry_path: Path | None = None,
        lifecycle_state_path: Path | None = None,
        lifecycle_refresh_seconds: float = _LIFECYCLE_REFRESH_SECONDS,
        min_interval_seconds: float = 0.35,
        burst_interval_seconds: float | None = None,
        max_captures: int = 1_500,
        max_captures_per_encounter: int = 5,
    ) -> None:
        self.path = Path(path)
        self.registry_path = (
            self.path.with_name("enrollment_registry.json")
            if registry_path is None
            else Path(registry_path)
        )
        self.lifecycle_state_path = (
            self.path.with_name("half_lifecycle_state.json")
            if lifecycle_state_path is None
            else Path(lifecycle_state_path)
        )
        self.lifecycle_refresh_seconds = max(
            0.0,
            float(lifecycle_refresh_seconds),
        )
        self.backend_id = str(backend_id)
        self.min_interval_ms = max(0.0, float(min_interval_seconds) * 1_000.0)
        self.burst_interval_ms = (
            self.min_interval_ms
            if burst_interval_seconds is None
            else min(self.min_interval_ms, max(0.0, float(burst_interval_seconds) * 1_000.0))
        )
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
        self._lifecycle_protected_encounters: set[str] = set()
        self._lifecycle_reclaimable_provisionals: set[str] = set()
        self._non_evictable_encounters: set[str] = set()
        self._lifecycle_last_refresh_at = 0.0
        self._rank_cache: RankCache = {}
        self._lifecycle_source_signature: _LifecycleRevision | None = None
        self._lifecycle_status: dict[str, Any] = {
            "enabled": True,
            "persisted": False,
            "candidate_id": None,
            "half_profiles": 0,
            "locked_half_profiles": 0,
            "error": None,
        }
        self._last_flush_ms: dict[str, Any] = {}
        self._last_evict_stats: tuple[int, float] = (0, 0.0)
        self._samples_by_encounter: dict[str, list[dict[str, Any]]] = {}
        self._storage_signature: _DatabaseSignature | None = None
        self._persisted = 0
        self._captured = 0
        self._skipped_pad = 0
        self._skipped_quality = 0
        self._quality_rejections: dict[str, Counter[str]] = {}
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
        self._refresh_state(force=True)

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
            database.executescript("""
                CREATE TABLE IF NOT EXISTS capture_scenes (
                    run_id TEXT NOT NULL, slot_id TEXT NOT NULL, frame_index INTEGER NOT NULL,
                    source_width INTEGER NOT NULL, source_height INTEGER NOT NULL,
                    jpeg BLOB NOT NULL, sha256 TEXT NOT NULL,
                    PRIMARY KEY (run_id,slot_id,frame_index)
                );
                CREATE TRIGGER IF NOT EXISTS release_capture_scene AFTER DELETE ON captures
                BEGIN
                    DELETE FROM capture_scenes
                    WHERE run_id=OLD.run_id AND slot_id=OLD.slot_id AND frame_index=OLD.frame_index
                    AND NOT EXISTS (SELECT 1 FROM captures
                        WHERE run_id=OLD.run_id AND slot_id=OLD.slot_id AND frame_index=OLD.frame_index);
                END;
                CREATE INDEX IF NOT EXISTS idx_capture_source_frame ON captures(run_id,slot_id,frame_index);
            """)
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
            for capture_id, raw in database.execute("SELECT capture_id,quality_json FROM captures").fetchall():
                metrics = json.loads(raw)
                if "aligned_chroma_noise_ratio" in metrics:
                    continue
                png, digest = database.execute(
                    "SELECT face_png,face_sha256 FROM captures WHERE capture_id=?", (capture_id,),
                ).fetchone()
                if hashlib.sha256(png).hexdigest() != digest:
                    raise ValueError("Candidate face image hash does not match")
                image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Candidate face image cannot be decoded")
                metrics.update(measure_aligned_face(image))
                database.execute("UPDATE captures SET quality_json=? WHERE capture_id=?",
                                 (json.dumps(metrics, sort_keys=True, separators=(",", ":")), capture_id))
            database.commit()
        _tighten_private_permissions(self.path)

    def _update_protections(self, reviewed: set[str]) -> None:
        """Rebuild under the store lock. A root can also be under human review."""
        self._protected_encounters = self._encounter_counts.keys() & (
            reviewed | self._lifecycle_protected_encounters
        )
        self._non_evictable_encounters = self._protected_encounters - (
            self._lifecycle_reclaimable_provisionals - reviewed
        )

    def _prepared_samples(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                sample["capture_id"]: sample
                for samples in self._samples_by_encounter.values()
                for sample in samples
            }

    def _refresh_runtime_state(
        self, *, for_lifecycle: bool,
    ) -> tuple[list[sqlite3.Row], set[str], dict[str, dict[str, Any]]]:
        prepared = self._prepared_samples()
        signature = _database_signature(self.path)
        for _ in range(2):
            before = signature
            with _connect(self.path) as database:
                database.execute("BEGIN")
                rows = _capture_rows(database) if for_lifecycle else []
                sources = rows if for_lifecycle else database.execute(
                    "SELECT capture_id, encounter_id, timestamp_ms, embedding, quality_json, face_bbox_json "
                    "FROM captures ORDER BY rowid"
                )
                saved_samples: dict[str, list[dict[str, Any]]] = {}
                last_by_encounter: dict[str, float] = {}
                persisted = 0
                for persisted, row in enumerate(sources, 1):
                    encounter_id = str(row["encounter_id"])
                    last_by_encounter[encounter_id] = max(
                        last_by_encounter.get(encounter_id, float("-inf")),
                        float(row["timestamp_ms"]),
                    )
                    capture_id = str(row["capture_id"])
                    source = (row["embedding"], row["quality_json"], row["face_bbox_json"])
                    sample = prepared.get(capture_id)
                    if sample is None or sample.get("source") != source:
                        sample = {"capture_id": capture_id, "source": source,
                                  "embedding": unit_vector(np.frombuffer(row["embedding"], dtype="<f4")),
                                  "quality": capture_quality(row)}
                        prepared[capture_id] = sample
                    saved_samples.setdefault(encounter_id, []).append(sample)
                deleted = {
                    str(row[0])
                    for row in database.execute(
                        "SELECT encounter_id FROM deleted_encounters"
                    ).fetchall()
                }
                reviewed = _reviewed_encounters(_read_actions(database))
            signature = _database_signature(self.path)
            if before == signature:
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
                    "embedding": unit_vector(np.frombuffer(item.embedding, dtype="<f4")),
                    "quality": sample_quality(metrics, json.loads(item.face_bbox_json), float(metrics.get("face_confidence", 1.0))),
                })
                last_by_encounter[item.encounter_id] = max(
                    last_by_encounter.get(item.encounter_id, float("-inf")),
                    item.timestamp_ms,
                )
            self._samples_by_encounter = saved_samples
            self._encounter_counts = {
                encounter_id: len(samples)
                for encounter_id, samples in saved_samples.items()
            }
            self._last_by_encounter = last_by_encounter
            self._deleted_encounters = deleted
            self._update_protections(reviewed)
            self._persisted = persisted
            # A second concurrent edit leaves this snapshot dirty for the next flush.
            self._storage_signature = signature if before == signature else None
        return rows, reviewed, prepared

    def _lifecycle_source_revision(self) -> _LifecycleRevision:
        return _database_signature(self.path), _file_signature(self.registry_path)

    def refresh_lifecycle_state(self, *, force: bool = False) -> bool:
        """Persist stable anonymous lifecycle state from exact retained evidence."""
        with self._flush_lock:
            return self._refresh_state(force=force, strict=True)

    def _refresh_state(self, *, force: bool, wrote: bool = False, strict: bool = False) -> bool:
        storage, registry = self._lifecycle_source_revision()
        now = time.monotonic()
        with self._lock:
            if registry is None:
                self._lifecycle_status.update(persisted=False, error="Enrollment registry is unavailable")
            due = (
                registry is not None
                and (storage, registry) != self._lifecycle_source_signature
                and (force or now - self._lifecycle_last_refresh_at >= self.lifecycle_refresh_seconds)
            )
        if not wrote and not due and storage == self._storage_signature:
            return False

        # A write always reconciles with SQLite. If replay is due, derive both
        # views from the same read transaction, never a second gallery scan.
        rows, reviewed, prepared = self._refresh_runtime_state(for_lifecycle=due)
        if not due:
            return False
        try:
            if self._storage_signature is None:
                raise RuntimeError("Candidate gallery changed during lifecycle refresh")
            self._publish_lifecycle(rows, reviewed, prepared, (self._storage_signature, registry), now)
        except Exception as exc:
            if strict:
                raise
            with self._lock:
                self._lifecycle_status.update(persisted=False, error=f"{type(exc).__name__}: {exc}")
            return False
        return True

    def _publish_lifecycle(
        self,
        rows: list[sqlite3.Row],
        reviewed: set[str],
        prepared: dict[str, dict[str, Any]],
        revision: _LifecycleRevision,
        now: float,
    ) -> None:
        # Bind the projection to the registry it actually read. An admin may
        # finish naming someone while the full-history replay is running.
        registry_sha256 = _sha256_file(self.registry_path)
        lifecycle, protected = _derive_lifecycle_state(
            rows, self.registry_path, prepared=prepared, rank_cache=self._rank_cache
        )
        payload = {
            "schema_version": LIFECYCLE_STATE_SCHEMA_VERSION,
            "generated_at": time.time(),
            "source": {
                "gallery_revision": _gallery_revision(rows),
                "registry_sha256": registry_sha256,
                "candidate_sha256": _sha256_file(DEFAULT_CANDIDATE_PATH),
            },
            "lifecycle": lifecycle,
        }
        if self._lifecycle_source_revision() != revision:
            raise RuntimeError("Candidate gallery or enrollment registry changed during lifecycle refresh")
        _atomic_private_json_write(self.lifecycle_state_path, payload)
        with self._lock:
            self._lifecycle_protected_encounters = set(protected)
            self._lifecycle_reclaimable_provisionals = {
                str(state["encounter_ids"][0])
                for state in lifecycle.get("half_profile_states") or []
                if str(state.get("state")) == "provisional"
                and len(state.get("encounter_ids") or []) == 1
            }
            self._update_protections(reviewed)
            self._lifecycle_source_signature = revision
            self._lifecycle_last_refresh_at = now
            self._lifecycle_status = {
                "enabled": True,
                "persisted": True,
                "candidate_id": lifecycle["candidate_id"],
                "half_profiles": lifecycle["half_profiles"],
                "locked_half_profiles": lifecycle["locked_half_profiles"],
                "last_refresh_at": round(time.time(), 3),
                "last_refresh_ms": round((time.monotonic() - now) * 1000, 3),
                "error": None,
            }
        _candidate_review_payload.cache_clear()

    @staticmethod
    def _unseen_view_eviction_candidates(
        samples: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        replaceable = samples[2:]
        unknown = [
            sample for sample in replaceable if sample["quality"]["view"] == "unknown"
        ]
        if unknown:
            return unknown
        view_counts = Counter(str(sample["quality"]["view"]) for sample in samples)
        return [
            sample
            for sample in replaceable
            if view_counts[str(sample["quality"]["view"])] > 1
        ]

    def initial_capture_interval(
        self,
        track_id: int,
        track_epoch_frame_index: int | None,
        *,
        run_id: str,
        slot_id: str,
    ) -> float | None:
        """Request initial samples only while this store can use them."""
        encounter_id = candidate_encounter_id(
            run_id, slot_id, track_id, track_epoch_frame_index, self.backend_id,
        )
        with self._lock:
            if encounter_id in self._deleted_encounters:
                return None
            samples = self._samples_by_encounter.get(encounter_id, [])
            if (
                len(samples) >= self.max_captures_per_encounter
                or _capture_views_complete(samples)
            ):
                return None
            if (
                self._persisted + len(self._pending) >= self.max_captures
                and len(self._non_evictable_encounters) >= len(self._encounter_counts)
            ):
                return None
            if len(samples) < 2:
                return self.burst_interval_ms / 1000.0
        return self.min_interval_ms / 1000.0

    def needed_capture_views(
        self,
        track_id: int,
        track_epoch_frame_index: int | None,
        *,
        run_id: str,
        slot_id: str,
    ) -> frozenset[str]:
        """Return views that still need a useful capture for this encounter."""
        encounter_id = candidate_encounter_id(
            run_id, slot_id, track_id, track_epoch_frame_index, self.backend_id,
        )
        with self._lock:
            if encounter_id in self._deleted_encounters:
                return frozenset()
            samples = self._samples_by_encounter.get(encounter_id, [])
            if not samples:
                return _ALL_CAPTURE_VIEWS
            if _capture_views_complete(samples):
                return frozenset()
            if len(samples) >= self.max_captures_per_encounter:
                if (
                    encounter_id in self._protected_encounters
                    or not self._unseen_view_eviction_candidates(samples)
                ):
                    return frozenset()
                existing_views = {
                    str(sample["quality"]["view"])
                    for sample in samples
                    if sample["quality"]["eligible"]
                }
                return _ALL_CAPTURE_VIEWS - existing_views
            covered = {
                str(sample["quality"]["view"])
                for sample in samples
                if sample["quality"]["eligible"]
                and float(sample["quality"]["selection_score"]) >= _COMPLETE_VIEW_SCORE
            }
            return _ALL_CAPTURE_VIEWS - covered

    def record_candidate(
        self,
        candidate: FaceCandidate,
        observation: FaceObservation,
        *,
        run_id: str,
        slot_id: str,
        camera_role: str | None,
        fallback_timestamp_ms: float,
    ) -> CaptureDecision:
        """Retain one resolved production candidate, shared by live and replay."""
        detection = candidate.detection
        if detection is None:
            return CaptureDecision("no_crop")
        state = candidate.evidence
        encounter_id = candidate_encounter_id(
            str(run_id),
            str(slot_id),
            int(candidate.track.track_id),
            (
                None
                if candidate.track_epoch_frame_index is None
                else int(candidate.track_epoch_frame_index)
            ),
            self.backend_id,
        )
        seed_reference_count, seed_similarity_min = (
            self._seed_identity_diagnostics(
                encounter_id,
                observation.embedding,
            )
        )
        source_timestamp = float(
            candidate.timestamp_ms if candidate.timestamp_ms is not None else fallback_timestamp_ms
        )
        decision = self.record(
            run_id=run_id,
            slot_id=slot_id,
            camera_role=camera_role,
            track_id=candidate.track.track_id,
            track_epoch_frame_index=candidate.track_epoch_frame_index,
            frame_index=int(candidate.frame_index or 0),
            timestamp_ms=source_timestamp,
            embedding=observation.embedding,
            embedding_norm=observation.embedding_norm,
            aligned_face=detection.aligned,
            pad_status=candidate.pad_status,
            pad_live_score=candidate.pad_live_score,
            decision_status=state.decision_status,
            best_score=state.last_match_score,
            face_bbox=detection.bbox,
            track_bbox=candidate.track.bbox,
            quality_metrics={
                **detection.metrics,
                "face_confidence": float(detection.confidence),
                "capture_view": capture_view(detection.source_landmarks),
                "source_face_landmarks": (
                    detection.source_landmarks.tolist() if detection.source_landmarks is not None else None
                ),
                "head_keypoints": (
                    [list(point) for point in candidate.track.pose_keypoints[:7]]
                    if candidate.track.pose_keypoints is not None else None
                ),
                "body_pose_direction": candidate.track.pose_direction,
            },
            association_ambiguous=track_association_is_ambiguous(candidate.track, minimum_margin=0.0),
            scene=candidate.scene,
        )
        capture = {
            "source_frame_index": candidate.frame_index,
            "source_timestamp_ms": source_timestamp if math.isfinite(source_timestamp) else None,
            "track_epoch_frame_index": candidate.track_epoch_frame_index,
            "status": decision.status,
            "pad_status": candidate.pad_status,
            "pad_live_score": candidate.pad_live_score,
            "quality": decision.quality,
            "seed_reference_count": seed_reference_count,
            "seed_similarity_min": seed_similarity_min,
        }
        if decision.status == "rate" and seed_reference_count == 1:
            # Distinguish a lost second identity-grade opportunity from an
            # image-only pass, without storing rejected pixels or vectors.
            norm = observation.embedding_norm
            capture["embedding_norm"] = None if norm is None else float(norm)
        state.record_capture(capture, burst_interval_ms=self.burst_interval_ms)
        return decision

    def _seed_identity_diagnostics(
        self,
        encounter_id: str,
        embedding: np.ndarray,
    ) -> tuple[int, float | None]:
        """Score one observation against existing immutable encounter seeds."""
        try:
            normalized = unit_vector(embedding)
        except ValueError:
            return 0, None
        with self._lock:
            seeds = tuple(
                sample["embedding"]
                for sample in self._samples_by_encounter.get(encounter_id, [])[:2]
                if sample["embedding"].shape == normalized.shape
            )
        if not seeds:
            return 0, None
        return len(seeds), min(float(seed @ normalized) for seed in seeds)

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
        scene: CaptureScene | None = None,
    ) -> CaptureDecision:
        """Reuse an exact live AdaFace input, independent of named recognition."""
        if str(pad_status or "") != "live":
            with self._lock:
                self._skipped_pad += 1
            return CaptureDecision("pad")
        if association_ambiguous or not face_on_track(face_bbox, track_bbox):
            with self._lock:
                self._skipped_ambiguous += 1
            return CaptureDecision("association")
        timestamp = float(timestamp_ms)
        if not math.isfinite(timestamp):
            return CaptureDecision("invalid_timestamp")
        vector = np.asarray(embedding, dtype="<f4").reshape(-1)
        try:
            normalized = unit_vector(vector)
        except ValueError:
            return CaptureDecision("invalid_embedding")
        if embedding_norm is not None and not np.isfinite(embedding_norm):
            return CaptureDecision("invalid_embedding")
        face = np.asarray(aligned_face)
        if (
            face.shape != (112, 112, 3)
            or face.dtype != np.uint8
            or not face.flags.c_contiguous
        ):
            face = np.ascontiguousarray(face, dtype=np.uint8)
        if face.shape != (112, 112, 3):
            return CaptureDecision("invalid_crop")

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
        metrics = dict(quality_metrics or {})
        metrics.update(measure_aligned_face(face))
        metrics["capture_contract"] = CAPTURE_CONTRACT
        metrics["runtime_decision_status"] = str(decision_status)
        metrics["runtime_best_score"] = None if best_score is None else float(best_score)
        quality = sample_quality(metrics, face_bbox, float(metrics.get("face_confidence", 1.0)))
        source_key = (
            f"{run_id}:{slot_id}:{int(frame_index)}:{int(track_id)}:"
            f"{track_epoch_frame_index}:{self.backend_id}"
        )
        capture_id = hashlib.sha256(
            source_key.encode("utf-8")
        ).hexdigest()[:32]
        with self._lock:
            if not quality["eligible"]:
                self._skipped_quality += 1
                self._quality_rejections.setdefault(str(slot_id), Counter()).update(quality["defects"])
                return CaptureDecision("quality", quality)
            if encounter_id in self._deleted_encounters:
                return CaptureDecision("deleted", quality)
            count = self._encounter_counts.get(encounter_id, 0)
            saved = self._samples_by_encounter.get(encounter_id, [])
            if any(sample["capture_id"] == capture_id for sample in saved):
                return CaptureDecision("duplicate", quality)
            if any(
                sample["embedding"].shape != normalized.shape
                or float(sample["embedding"] @ normalized) < PROFILE_MATCH_THRESHOLD
                for sample in saved[:2]
            ):
                self._skipped_inconsistent += 1
                return CaptureDecision("inconsistent", quality)
            if _capture_views_complete(saved):
                self._skipped_complete += 1
                return CaptureDecision("complete", quality)
            introduces_new_view = quality["view"] in _ALL_CAPTURE_VIEWS and not any(
                sample["quality"]["eligible"] and sample["quality"]["view"] == quality["view"]
                for sample in saved
            )
            replacement = None
            replaceable = saved[2:]
            same_view = [sample for sample in replaceable if sample["quality"]["view"] == quality["view"]]
            if same_view or count >= self.max_captures_per_encounter:
                if encounter_id in self._protected_encounters:
                    self._skipped_encounter_full += 1
                    return CaptureDecision("encounter_full", quality)
                candidates = same_view
                if not candidates:
                    candidates = [sample for sample in replaceable if sample["quality"]["view"] == "unknown"]
                if not candidates and quality["view"] in _ALL_CAPTURE_VIEWS:
                    candidates = self._unseen_view_eviction_candidates(saved)
                if not candidates:
                    self._skipped_encounter_full += 1
                    return CaptureDecision("encounter_full", quality)
                weakest = min(candidates, key=lambda sample: sample["quality"]["selection_score"])
                if (
                    not introduces_new_view
                    and quality["selection_score"] < weakest["quality"]["selection_score"] + SAMPLE_IMPROVEMENT
                ):
                    self._skipped_no_improvement += 1
                    return CaptureDecision("no_improvement", quality)
                replacement = str(weakest["capture_id"])
            previous = self._last_by_encounter.get(encounter_id)
            required_interval_ms = self.min_interval_ms
            if count < 2 or introduces_new_view:
                required_interval_ms = self.burst_interval_ms
            if (
                previous is not None
                and timestamp - previous < required_interval_ms
            ):
                self._skipped_rate += 1
                return CaptureDecision("rate", quality)
            if (
                self._persisted + len(self._pending) >= self.max_captures
                and replacement is None
                and len(self._non_evictable_encounters)
                >= len(self._encounter_counts)
            ):
                self._skipped_capacity += 1
                return CaptureDecision("capacity", quality)
            if len(self._pending) >= self.max_captures:
                self._dropped_pending += 1
                return CaptureDecision("pending_full", quality)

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
                    scene=scene,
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
        return CaptureDecision("queued", quality)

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

    def flush(self, *, force_lifecycle: bool = False) -> int:
        with self._flush_lock:
            started = time.perf_counter()
            self._last_evict_stats = (0, 0.0)
            flushed = self._flush_pending()
            after_write = time.perf_counter()
            evicted, evict_ms = self._last_evict_stats
            self._refresh_state(force=force_lifecycle, wrote=bool(flushed))
            finished = time.perf_counter()
            total_ms = (finished - started) * 1000.0
            write_total_ms = (after_write - started) * 1000.0
            refresh_ms = (finished - after_write) * 1000.0
            with self._lock:
                self._last_flush_ms = {
                    "total_ms": round(total_ms, 3),
                    "write_ms": round(max(0.0, write_total_ms - evict_ms), 3),
                    "evict_ms": round(evict_ms, 3),
                    "refresh_ms": round(refresh_ms, 3),
                    "flushed": int(flushed),
                    "evicted": int(evicted),
                }
            return flushed

    def _flush_pending(self) -> int:
        with self._lock:
            if not self._pending:
                return 0
            batch, self._pending = self._pending, []
        try:
            rows = [self._encoded_row(item) for item in batch]
            scenes = {}
            for item in batch:
                if item.scene is not None:
                    key = (item.run_id, item.slot_id, item.frame_index)
                    if key not in scenes:
                        jpeg = item.scene.jpeg()
                        height, width = item.scene.source_shape
                        scenes[key] = (*key, width, height, jpeg, hashlib.sha256(jpeg).hexdigest())
            with _connect(self.path) as database:
                database.execute("BEGIN IMMEDIATE")
                deleted = {str(row[0]) for row in database.execute("SELECT encounter_id FROM deleted_encounters")}
                retained = [(item, row) for item, row in zip(batch, rows, strict=True) if item.encounter_id not in deleted]
                database.executemany(
                    "DELETE FROM captures WHERE capture_id=?",
                    [(item.replaces_capture_id,) for item, _row in retained if item.replaces_capture_id],
                )
                scene_keys = {(item.run_id, item.slot_id, item.frame_index) for item, _row in retained if item.scene is not None}
                database.executemany(
                    "INSERT OR IGNORE INTO capture_scenes "
                    "(run_id,slot_id,frame_index,source_width,source_height,jpeg,sha256) VALUES (?,?,?,?,?,?,?)",
                    [scenes[key] for key in scene_keys],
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
                actions = _read_actions(database)
                protected = _reviewed_encounters(actions)
                excess = int(database.execute("SELECT COUNT(*) FROM captures").fetchone()[0]) - self.max_captures
                review_protected = set(protected)
                derived_lifecycle: dict[str, Any] | None = None
                rows: list[sqlite3.Row] = []
                removed = 0
                target = 0
                evict_started: float | None = None
                if excess > 0:
                    evict_started = time.perf_counter()
                    # Evict full groups and leave 10% headroom to avoid re-grouping at the cap.
                    target = excess + max(1, self.max_captures // 10)
                    topology = replay_review_topology(_existing_encounter_ids(database), actions)
                    rows = _capture_rows(database)
                    prepared = self._prepared_samples()
                    lifecycle_protected: set[str] | None = None
                    if self.registry_path.is_file():
                        try:
                            derived_lifecycle, lifecycle_protected = _derive_lifecycle_state(
                                rows,
                                self.registry_path,
                                prepared=prepared,
                                rank_cache=self._rank_cache,
                            )
                        except Exception:
                            derived_lifecycle = None
                            lifecycle_protected = None
                    if lifecycle_protected is not None:
                        protected.update(lifecycle_protected)
                    else:
                        protected.update(retention_evidence_encounters(rows))
                    profiles = build_candidate_profiles(rows, topology, prepared=prepared)
                    for profile in sorted(profiles, key=lambda item: (item["last_seen_at"], item["profile_id"])):
                        if protected.intersection(profile["encounter_ids"]):
                            continue
                        for encounter_id in profile["encounter_ids"]:
                            removed += database.execute(
                                "DELETE FROM captures WHERE encounter_id=?",
                                (encounter_id,),
                            ).rowcount
                        if removed >= target:
                            break
                remaining_excess = int(
                    database.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
                ) - self.max_captures
                if remaining_excess > 0 and derived_lifecycle is not None:
                    batch_encounters = {item.encounter_id for item in batch}
                    last_seen_by_encounter: dict[str, float] = {}
                    for row in rows:
                        eid = str(row["encounter_id"])
                        seen = float(row["created_at"])
                        if seen > last_seen_by_encounter.get(eid, float("-inf")):
                            last_seen_by_encounter[eid] = seen
                    stale_provisionals = [
                        (
                            last_seen_by_encounter.get(str(state["encounter_ids"][0]), 0.0),
                            str(state["encounter_ids"][0]),
                        )
                        for state in derived_lifecycle.get("half_profile_states") or []
                        if str(state.get("state")) == "provisional"
                        and len(state.get("encounter_ids") or []) == 1
                        and str(state["encounter_ids"][0]) not in review_protected
                        and str(state["encounter_ids"][0]) not in batch_encounters
                    ]
                    for _seen, encounter_id in sorted(stale_provisionals):
                        # Leave the same 10% headroom when retiring stale provisionals so
                        # the store does not re-run full eviction on every new capture.
                        if removed >= target and remaining_excess <= 0:
                            break
                        deleted_count = max(
                            0,
                            int(
                                database.execute(
                                    "DELETE FROM captures WHERE encounter_id=?",
                                    (encounter_id,),
                                ).rowcount
                            ),
                        )
                        removed += deleted_count
                        remaining_excess -= deleted_count
                if remaining_excess > 0:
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
                if evict_started is not None:
                    self._last_evict_stats = (removed, (time.perf_counter() - evict_started) * 1000.0)
                database.commit()
            _tighten_private_permissions(self.path)
        except Exception:
            with self._lock:
                self._pending = batch + self._pending
            raise
        return len(batch)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "pending": len(self._pending),
                "persisted": self._persisted,
                "encounters": len(self._encounter_counts),
                "protected_encounters": len(self._protected_encounters),
                "captured": self._captured,
                "skipped_pad": self._skipped_pad,
                "skipped_quality": self._skipped_quality,
                "quality_rejections": {slot: dict(counts) for slot, counts in self._quality_rejections.items()},
                "capture_scope": "all_people",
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
                "burst_interval_seconds": self.burst_interval_ms / 1_000.0,
                "stores_exact_aligned_faces": True,
                "automatic_linking": False,
                "lifecycle": dict(self._lifecycle_status),
                "last_flush": dict(self._last_flush_ms),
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


def _automatic_source_ids(
    rows: list[sqlite3.Row],
    *,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
) -> set[str]:
    """Apply the router's exact evidence gate, independent of operator grouping."""
    _, rules = rules_from_candidate(DEFAULT_CANDIDATE_PATH)
    # Legacy captures predate the writer's face-to-body check. Do not let
    # their mismatches through or promote a later rejected crop in their place.
    return {
        sample.capture_id
        for encounter in build_staged_encounters([rows], rules=rules, qualities=qualities)
        for sample in encounter["strong"]
        if stored_face_on_track(sample.row)
    }


def _lifecycle_review_profiles(
    rows: list[sqlite3.Row],
    lifecycle: Mapping[str, Any],
    source_ids: set[str],
    *,
    qualities: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Present derived half identities without persisting their routing state."""
    by_encounter: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        by_encounter.setdefault(str(row["encounter_id"]), []).append(row)
    row_qualities = (
        qualities
        if qualities is not None
        else {str(row["capture_id"]): capture_quality(row) for row in rows}
    )

    profiles: list[dict[str, Any]] = []
    for state in lifecycle.get("half_profile_states") or []:
        encounter_ids = [str(value) for value in state.get("encounter_ids") or []]
        captures = [
            row
            for encounter_id in encounter_ids
            for row in by_encounter.get(encounter_id, [])
        ]
        if not captures:
            continue
        usable = [row for row in captures if str(row["capture_id"]) in source_ids]
        selected = select_capture_ids(usable, maximum=5, qualities=row_qualities)
        slots = []
        for view, label in VIEWS:
            candidates = [
                row
                for row in usable
                if row_qualities[str(row["capture_id"])]["view"] == view
            ]
            best = (
                max(
                    candidates,
                    key=lambda row: row_qualities[str(row["capture_id"])][
                        "selection_score"
                    ],
                )
                if candidates
                else None
            )
            capture_id = None if best is None else str(best["capture_id"])
            slots.append({
                "view": view,
                "label": label,
                "capture_id": capture_id,
                "selection_score": (
                    None
                    if best is None
                    else row_qualities[capture_id]["selection_score"]
                ),
            })
        profile_id = str(state["profile_id"])
        first_encounter = encounter_ids[0]
        profiles.append({
            "profile_id": profile_id,
            "display_name": "Unnamed " + profile_id.split(":", 1)[-1],
            "encounter_id": first_encounter,
            "encounter_ids": encounter_ids,
            "capture_count": len(captures),
            "usable_capture_count": len(usable),
            "selected_capture_ids": selected,
            "created_at": min(float(row["created_at"]) for row in captures),
            "last_seen_at": max(float(row["created_at"]) for row in captures),
            "suggested_group": len(encounter_ids) > 1,
            "lifecycle_state": str(state["state"]),
            "current_crop_contract": all(
                "Old crop contract" not in row_qualities[str(row["capture_id"])]["defects"]
                for row in captures
            ),
            "slots": slots,
            "coverage_complete": all(
                slot["selection_score"] is not None
                and float(slot["selection_score"]) >= _COMPLETE_VIEW_SCORE
                for slot in slots
            ),
            "ready_to_review": len({str(row["face_sha256"]) for row in usable}) >= 2,
        })
    return sorted(
        profiles,
        key=lambda item: (float(item["last_seen_at"]), str(item["profile_id"])),
        reverse=True,
    )


def candidate_review_payload(
    path: Path,
    *,
    registry_path: Path | None = None,
    include_review_groups: bool = True,
) -> dict[str, Any]:
    """Read one shared analysis per database revision; callers own their copy."""
    source = Path(path).resolve()
    registry = (
        source.with_name("enrollment_registry.json")
        if registry_path is None
        else Path(registry_path).resolve()
    )
    lifecycle_state = source.with_name("half_lifecycle_state.json")
    signature = _database_signature(source)
    registry_signature = _file_signature(registry)
    lifecycle_signature = _file_signature(lifecycle_state)
    with _REVIEW_CACHE_LOCK:
        report = _candidate_review_payload(
            source,
            signature,
            registry,
            registry_signature,
            lifecycle_state,
            lifecycle_signature,
            bool(include_review_groups),
        )
    return deepcopy(report)


@lru_cache(maxsize=4)
def _candidate_review_payload(
    path: Path,
    signature: tuple[Any, ...],
    registry_path: Path,
    registry_signature: tuple[int, int] | None,
    lifecycle_state_path: Path,
    lifecycle_signature: tuple[int, int] | None,
    include_review_groups: bool = True,
) -> dict[str, Any]:
    """Return source metadata and provisional profiles, never vectors or pixels."""
    source = Path(path)
    if not source.is_file():
        return {
            "available": False,
            "mode": "capture_review",
            "encounters": [],
            "reason": "No native candidate faces have been captured yet.",
        }
    with closing(sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    )) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        _require_candidate_schema(database)
        rows = _capture_rows(database)
        actions = _read_actions(database) if include_review_groups else []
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
    qualities = {str(row["capture_id"]): capture_quality(row) for row in rows}
    registry = registry_path
    lifecycle = None
    lifecycle_profiles = None
    lifecycle_persisted = False
    lifecycle_generated_at = None
    if rows and registry.is_file():
        persisted = _load_persisted_lifecycle_state(
            lifecycle_state_path,
            rows,
            registry,
        )
        if persisted is not None:
            lifecycle = dict(persisted["lifecycle"])
            lifecycle_persisted = True
            lifecycle_generated_at = persisted.get("generated_at")
        else:
            lifecycle, _protected = _derive_lifecycle_state(
                rows, registry, qualities=qualities
            )
        lifecycle_rows = rows
        if not include_review_groups:
            lifecycle_encounters = {
                str(eid)
                for state in (lifecycle.get("half_profile_states") or [])
                for eid in (state.get("encounter_ids") or [])
            }
            lifecycle_rows = [
                row for row in rows if str(row["encounter_id"]) in lifecycle_encounters
            ]
        lifecycle_profiles = _lifecycle_review_profiles(
            lifecycle_rows,
            lifecycle,
            _automatic_source_ids(lifecycle_rows, qualities=qualities),
            qualities=qualities,
        )
    if include_review_groups:
        topology = replay_review_topology(by_encounter, actions)
        profiles = build_candidate_profiles(
            rows, topology, qualities_by_id=qualities
        )
        included_encounters = by_encounter
    else:
        topology = {"encounter_graph": {}, "profiles": [], "cannot_link_pairs": []}
        profiles = []
        referenced = {
            encounter_id
            for profile in (lifecycle_profiles or [])
            for encounter_id in profile["encounter_ids"]
        }
        included_encounters = {
            encounter_id: captures
            for encounter_id, captures in by_encounter.items()
            if encounter_id in referenced
        }

    encounter_rows: list[dict[str, Any]] = []
    for encounter_id, captures in included_encounters.items():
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
                    **qualities[str(row["capture_id"])],
                }
                for row in captures
            ],
        })
    encounter_rows.sort(
        key=lambda item: (float(item["created_at"]), str(item["encounter_id"])),
        reverse=True,
    )

    return {
        "available": bool(by_encounter),
        "mode": "capture_review",
        "automatic_linking": False,
        "grouping_role": "suggestion_only",
        "reason": (
            "Profile groups are suggestions. A separate qualified lifecycle "
            "routes full and half identities independently; review actions do "
            "not change that automatic result. Confirm the exact saved faces "
            "before naming or combining people."
            if lifecycle is not None
            else "Profile groups are suggestions. Confirm the exact saved faces "
            "before naming or combining people."
        ),
        "encounters": encounter_rows,
        "profiles": profiles,
        **(
            {
                "lifecycle": {
                    "candidate_id": lifecycle["candidate_id"],
                    "full_profiles_loaded": lifecycle["full_profiles_loaded"],
                    "half_profiles": lifecycle["half_profiles"],
                    "locked_half_profiles": lifecycle["locked_half_profiles"],
                    "persisted": lifecycle_persisted,
                    **(
                        {"generated_at": lifecycle_generated_at}
                        if lifecycle_generated_at is not None
                        else {}
                    ),
                },
                "lifecycle_profiles": lifecycle_profiles,
            }
            if lifecycle is not None
            else {}
        ),
        "review_store": {
            "captures": len(rows),
            "encounters": len(by_encounter),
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
    with closing(sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    )) as database:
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
                normalized not in {"link", "delete"}
                or not isinstance(confirmed_encounter_ids, list)
                or any(not isinstance(value, str) or not value.strip() for value in confirmed_encounter_ids)
            ):
                raise ValueError("confirmed encounters require a same-person link or delete action")
            members = set(confirmed_encounter_ids)
            if normalized == "delete":
                if not members or first not in members or not members.issubset(encounter_ids):
                    raise ValueError("confirmed profile encounters are no longer available")
                ordered = sorted(members)
                placeholders = ",".join("?" for _ in ordered)
                database.execute(
                    f"DELETE FROM captures WHERE encounter_id IN ({placeholders})",
                    ordered,
                )
                deleted_at = time.time()
                database.executemany(
                    "INSERT OR REPLACE INTO deleted_encounters "
                    "(encounter_id,deleted_at) VALUES (?,?)",
                    [(member, deleted_at) for member in ordered],
                )
                _delete_review_state(database, ordered)
                _prune_deleted_encounters(database)
                database.commit()
                return {
                    "ok": True,
                    "action": normalized,
                    "encounter_id": first,
                    "confirmed_encounter_ids": ordered,
                }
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
    lifecycle_profile_id: str | None = None,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    """Return one exact review or persisted-lifecycle source snapshot."""
    source = Path(path)
    target = str(encounter_id).strip()
    if not target:
        raise ValueError("encounter_id is required")
    if not source.is_file():
        raise ValueError("candidate face database does not exist")
    with closing(sqlite3.connect(
        f"{source.resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    )) as database:
        database.row_factory = sqlite3.Row
        database.execute("BEGIN")
        _require_candidate_schema(database)
        encounter_ids = _existing_encounter_ids(database)
        lifecycle_id = str(lifecycle_profile_id or "").strip()
        if lifecycle_id:
            if registry_path is None or confirmed_encounter_ids is None or capture_ids is None:
                raise ValueError("automatic lifecycle naming requires its exact source snapshot")
            persisted = _load_persisted_lifecycle_state(
                source.with_name("half_lifecycle_state.json"),
                _capture_rows(database),
                Path(registry_path),
            )
            if persisted is None:
                raise ValueError("automatic lifecycle state changed; refresh the profile before naming it")
            state = next(
                (
                    item
                    for item in persisted["lifecycle"].get("half_profile_states") or []
                    if str(item.get("profile_id") or "") == lifecycle_id
                ),
                None,
            )
            if state is None:
                raise ValueError("automatic lifecycle profile changed; refresh before naming it")
            members = tuple(str(value) for value in state.get("encounter_ids") or [])
            supplied_members = [str(value) for value in confirmed_encounter_ids]
            if (
                not members
                or target != members[0]
                or len(supplied_members) != len(set(supplied_members))
                or set(supplied_members) != set(members)
                or not set(members).issubset(encounter_ids)
            ):
                raise ValueError("automatic lifecycle encounters changed; refresh before naming it")
        else:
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
        member_rows = database.execute(
            "SELECT rowid AS capture_sequence,capture_id,encounter_id,created_at,track_id,frame_index,"
            "timestamp_ms,backend_id,embedding,embedding_dim,embedding_norm,"
            "face_png,face_sha256,face_bbox_json,track_bbox_json,quality_json "
            f"FROM captures WHERE encounter_id IN ({placeholders}) "
            "ORDER BY encounter_id,timestamp_ms,capture_id",
            members,
        ).fetchall()
        rows = member_rows
        if capture_ids is not None:
            selected_ids = {str(value) for value in capture_ids}
            rows = [row for row in member_rows if str(row["capture_id"]) in selected_ids]
            if not selected_ids or {str(row["capture_id"]) for row in rows} != selected_ids:
                raise ValueError("reviewed face samples changed; refresh the profile before naming it")
            if lifecycle_id:
                eligible_ids = {
                    str(row["capture_id"])
                    for row in member_rows
                    if capture_quality(row)["eligible"]
                }
                if (
                    len(capture_ids) != len(selected_ids)
                    or selected_ids != eligible_ids
                ):
                    raise ValueError("automatic lifecycle source faces changed; refresh before naming it")
    if not rows:
        raise ValueError("reviewed profile has no retained candidate faces")
    if any(json.loads(str(row["quality_json"] or "{}")).get("capture_contract") != CAPTURE_CONTRACT for row in rows):
        raise ValueError("these captures predate full-source alignment; wait for new native face samples")
    if any(not capture_quality(row)["eligible"] for row in rows):
        raise ValueError("these faces fail capture quality checks; wait for clearer samples before naming")
    # Confirm the exact snapshot the operator saw above. Image quality alone
    # cannot turn a rejected identity crop into an enrollment reference.
    candidates = rows
    if lifecycle_id:
        source_ids = _automatic_source_ids(member_rows)
        candidates = [row for row in rows if str(row["capture_id"]) in source_ids]
    chosen = select_capture_ids(candidates, maximum=max(1, min(int(max_samples), 64)))
    by_capture = {str(row["capture_id"]): row for row in rows}
    selected = [by_capture[identifier] for identifier in chosen]
    if len({str(row["face_sha256"]) for row in selected}) < 2:
        raise ValueError("naming requires at least two distinct usable source faces")

    backend_ids = {str(row["backend_id"]) for row in rows}
    dimensions = {int(row["embedding_dim"]) for row in rows}
    if len(backend_ids) != 1 or len(dimensions) != 1:
        raise ValueError("reviewed profile mixes incompatible embedding backends")
    reviewed_sources = []
    for row in rows if capture_ids is not None else selected:
        digest = str(row["face_sha256"])
        if hashlib.sha256(bytes(row["face_png"])).hexdigest() != digest:
            raise ValueError("candidate face image failed integrity verification")
        reviewed_sources.append(digest)
    samples = []
    for row in selected:
        dimension = int(row["embedding_dim"])
        vector = np.frombuffer(row["embedding"], dtype="<f4").copy()
        if vector.size != dimension:
            raise ValueError("candidate embedding payload is malformed")
        face_png = bytes(row["face_png"])
        face_sha256 = str(row["face_sha256"])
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
        "profile_id": lifecycle_id or _profile_id(members),
        "encounter_ids": list(members),
        "backend_id": next(iter(backend_ids)),
        "embedding_dim": next(iter(dimensions)),
        "reviewed_source_sha256s": sorted(set(reviewed_sources)),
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


def record_source_confirmations(path: Path, publication: Mapping[str, Any]) -> None:
    """Preserve the reviewed snapshot before publication can outlive its caller.

    The enrollment owner calls this after source-media verification. Evaluation
    must also find the canonical published session; an unsuccessful intent is
    not identity truth. No names, pixels or extra embeddings are copied here.
    """
    backend = str(publication["backend_id"])
    session = str(publication["source_session_id"])
    manifest = str(publication["source_media_manifest_hash"])
    digests = set(publication["reviewed_source_sha256s"])
    if (not backend or not session or len(digests) < 2
            or any(not isinstance(digest, str) or len(digest) != 64
                   or any(char not in "0123456789abcdef" for char in digest)
                   for digest in [manifest, *digests])):
        raise ValueError("publication requires verified session and distinct source hashes")
    with _connect(Path(path)) as database:
        _require_candidate_schema(database)
        database.execute("BEGIN IMMEDIATE")
        database.execute("""CREATE TABLE IF NOT EXISTS source_confirmations (
            backend_id TEXT NOT NULL, source_face_sha256 TEXT NOT NULL,
            source_session_id TEXT NOT NULL, source_media_manifest_hash TEXT NOT NULL,
            confirmed_at REAL NOT NULL,
            PRIMARY KEY (backend_id,source_face_sha256,source_session_id,source_media_manifest_hash)
        )""")
        now = time.time()
        database.executemany("INSERT OR IGNORE INTO source_confirmations VALUES (?,?,?,?,?)", [
            (backend, digest, session, manifest, now) for digest in sorted(digests)
        ])


def read_source_confirmations(database: sqlite3.Connection) -> list[dict[str, Any]]:
    """Read optional naming receipts, including from pre-receipt snapshots."""
    if "source_confirmations" not in _schema_tables(database):
        return []
    return [dict(zip(("backend_id", "source_face_sha256", "source_session_id",
                      "source_media_manifest_hash", "confirmed_at"), row)) for row in database.execute(
        "SELECT backend_id,source_face_sha256,source_session_id,source_media_manifest_hash,confirmed_at "
        "FROM source_confirmations ORDER BY backend_id,source_face_sha256,source_session_id,source_media_manifest_hash"
    )]


__all__ = [
    "apply_candidate_review_action",
    "candidate_face_image",
    "candidate_profile_export",
    "candidate_review_payload",
    "CandidateFaceStore",
    "CaptureDecision",
    "CANDIDATE_GALLERY_SCHEMA_VERSION",
    "delete_candidate_profile",
    "record_source_confirmations",
    "read_source_confirmations",
    "replay_review_topology",
    "ReviewAction",
]
