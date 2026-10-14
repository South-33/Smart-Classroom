"""Durable admin-reviewed state for provisional face profiles.

The passive shadow DB remains the bounded inbox.  This store persists only
explicitly saved encounter anchors plus an append-only action journal.  It
contains no face pixels and no identity names.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable
import uuid

import numpy as np

from pipeline.production.recognition.provisional_gallery import (
    AnchorProvenance,
    EncounterEvidence,
    GalleryPolicy,
    ProvisionalGallery,
    TrackEpoch,
)


REVIEW_STORE_SCHEMA_VERSION = 2
_ACTIONS = {"link", "split", "cannot_link", "allow_link", "trust"}


@dataclass(frozen=True, slots=True)
class ReviewAction:
    action_id: str
    sequence: int
    created_at: float
    action: str
    encounter_id: str
    other_encounter_id: str | None


def replay_review_topology(
    encounter_ids: Iterable[str],
    actions: Iterable[ReviewAction],
) -> dict[str, Any]:
    """Replay pseudonymous review topology without loading biometric anchors."""
    saved_ids = {str(encounter_id) for encounter_id in encounter_ids}
    profiles: dict[str, set[str]] = {
        encounter_id: {encounter_id}
        for encounter_id in saved_ids
    }
    profile_of = {encounter_id: encounter_id for encounter_id in saved_ids}
    cannot_link: set[frozenset[str]] = set()
    replay = {"actions": 0, "applied": 0, "noop": 0, "stale": 0, "invalid": 0}

    def conflicts(encounter_id: str, target_profile: str) -> bool:
        return any(
            frozenset((encounter_id, other)) in cannot_link
            for other in profiles[target_profile]
            if other != encounter_id
        )

    for action in actions:
        replay["actions"] += 1
        first = str(action.encounter_id)
        second = (
            None
            if action.other_encounter_id is None
            else str(action.other_encounter_id)
        )
        required = [first] + ([] if second is None else [second])
        if any(encounter_id not in saved_ids for encounter_id in required):
            replay["stale"] += 1
            continue
        if action.action == "link":
            if second is None:
                replay["invalid"] += 1
                continue
            source = profile_of[first]
            target = profile_of[second]
            if source == target:
                replay["noop"] += 1
                replay["applied"] += 1
                continue
            if conflicts(first, target):
                replay["invalid"] += 1
                continue
            profiles[source].remove(first)
            if not profiles[source]:
                del profiles[source]
            profiles[target].add(first)
            profile_of[first] = target
        elif action.action == "split":
            source = profile_of[first]
            if len(profiles[source]) == 1:
                replay["noop"] += 1
                replay["applied"] += 1
                continue
            profiles[source].remove(first)
            target = f"split:{action.sequence}:{first}"
            profiles[target] = {first}
            profile_of[first] = target
        elif action.action == "cannot_link":
            if second is None or profile_of[first] == profile_of[second]:
                replay["invalid"] += 1
                continue
            cannot_link.add(frozenset((first, second)))
        elif action.action == "allow_link":
            if second is None:
                replay["invalid"] += 1
                continue
            cannot_link.discard(frozenset((first, second)))
        elif action.action == "trust":
            if second is None:
                replay["invalid"] += 1
                continue
            # Trust changes reference selection, not same/different topology.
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
    return {
        "profiles": ordered_profiles,
        "cannot_link_pairs": ordered_cannot_link,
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


class ProvisionalReviewStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with _connect(self.path) as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("PRAGMA synchronous=NORMAL")
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_encounters (
                    encounter_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    epoch_frame_index INTEGER,
                    backend_id TEXT NOT NULL,
                    started_at_ms REAL NOT NULL,
                    ended_at_ms REAL NOT NULL,
                    observed_sample_count INTEGER NOT NULL,
                    trusted_sample_ids_json TEXT NOT NULL,
                    trusted_provenance_json TEXT NOT NULL DEFAULT '[]',
                    anchor_count INTEGER NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    anchors BLOB NOT NULL,
                    trusted_pairwise_min REAL,
                    trusted_pairwise_median REAL,
                    minimum_sample_median_similarity REAL,
                    sample_median_similarity_p25 REAL,
                    saved_at REAL NOT NULL
                )
                """
            )
            saved_columns = {
                str(row[1])
                for row in database.execute("PRAGMA table_info(saved_encounters)").fetchall()
            }
            if "trusted_provenance_json" not in saved_columns:
                database.execute(
                    "ALTER TABLE saved_encounters ADD COLUMN "
                    "trusted_provenance_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "minimum_sample_median_similarity" not in saved_columns:
                database.execute(
                    "ALTER TABLE saved_encounters ADD COLUMN minimum_sample_median_similarity REAL"
                )
            if "sample_median_similarity_p25" not in saved_columns:
                database.execute(
                    "ALTER TABLE saved_encounters ADD COLUMN sample_median_similarity_p25 REAL"
                )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_provisional_saved_backend "
                "ON saved_encounters(backend_id, saved_at)"
            )
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS review_actions (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    action_id TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL,
                    action TEXT NOT NULL,
                    encounter_id TEXT NOT NULL,
                    other_encounter_id TEXT
                )
                """
            )
            database.execute(
                "CREATE INDEX IF NOT EXISTS idx_provisional_action_time "
                "ON review_actions(created_at, sequence)"
            )
            database.execute(
                """
                CREATE TABLE IF NOT EXISTS deleted_encounters (
                    encounter_id TEXT PRIMARY KEY,
                    deleted_at REAL NOT NULL
                )
                """
            )
            database.execute(f"PRAGMA user_version={REVIEW_STORE_SCHEMA_VERSION}")
            database.commit()
        _tighten_private_permissions(self.path)

    @staticmethod
    def _anchor_payload(encounter: EncounterEvidence) -> tuple[int, bytes]:
        if not encounter.trusted_anchors:
            raise ValueError("reviewed encounter must have at least one trusted anchor")
        dimensions = {int(anchor.size) for anchor in encounter.trusted_anchors}
        if len(dimensions) != 1:
            raise ValueError("trusted anchors must share one embedding dimension")
        dimension = dimensions.pop()
        matrix = np.stack([
            np.asarray(anchor, dtype="<f4").reshape(-1)
            for anchor in encounter.trusted_anchors
        ])
        if not np.isfinite(matrix).all():
            raise ValueError("trusted anchors must be finite")
        return dimension, matrix.tobytes(order="C")

    @staticmethod
    def _provenance_payload(encounter: EncounterEvidence) -> str:
        if len(encounter.trusted_provenance) != encounter.anchor_count:
            raise ValueError("trusted anchor provenance must match anchor count")
        if tuple(item.observation_id for item in encounter.trusted_provenance) != encounter.trusted_sample_ids:
            raise ValueError("trusted anchor provenance does not match sample IDs")
        return json.dumps([
            {
                "observation_id": item.observation_id,
                "frame_index": item.frame_index,
                "timestamp_ms": item.timestamp_ms,
                "quality_score": item.quality_score,
                "pose_bucket": item.pose_bucket,
                "face_side_px": item.face_side_px,
                "embedding_norm": item.embedding_norm,
            }
            for item in encounter.trusted_provenance
        ], separators=(",", ":"), sort_keys=True)

    def save_encounter(self, encounter: EncounterEvidence) -> bool:
        """Freeze one explicitly reviewed encounter; never silently overwrite it."""
        dimension, blob = self._anchor_payload(encounter)
        provenance_json = self._provenance_payload(encounter)
        row = (
            encounter.encounter_id,
            encounter.epoch.run_id,
            encounter.epoch.slot_id,
            int(encounter.epoch.track_id),
            encounter.epoch.epoch_frame_index,
            encounter.epoch.backend_id,
            float(encounter.started_at_ms),
            float(encounter.ended_at_ms),
            int(encounter.observed_sample_count),
            json.dumps(list(encounter.trusted_sample_ids), separators=(",", ":")),
            provenance_json,
            int(encounter.anchor_count),
            dimension,
            blob,
            encounter.trusted_pairwise_min,
            encounter.trusted_pairwise_median,
            encounter.minimum_sample_median_similarity,
            encounter.sample_median_similarity_p25,
            time.time(),
        )
        with _connect(self.path) as database:
            if database.execute(
                "SELECT 1 FROM deleted_encounters WHERE encounter_id = ?",
                (encounter.encounter_id,),
            ).fetchone() is not None:
                raise ValueError("encounter is deleted/tombstoned and cannot be re-saved implicitly")
            existing = database.execute(
                "SELECT run_id,slot_id,track_id,epoch_frame_index,backend_id,"
                "started_at_ms,ended_at_ms,observed_sample_count,"
                "trusted_sample_ids_json,trusted_provenance_json,anchor_count,embedding_dim,anchors,"
                "trusted_pairwise_min,trusted_pairwise_median,"
                "minimum_sample_median_similarity,sample_median_similarity_p25 "
                "FROM saved_encounters WHERE encounter_id = ?",
                (encounter.encounter_id,),
            ).fetchone()
            if existing is not None:
                comparable = tuple(existing)
                candidate = row[1:-1]
                if comparable != candidate:
                    raise ValueError(
                        "saved encounter is immutable; delete it explicitly before replacing evidence"
                    )
                return False
            database.execute(
                """
                INSERT INTO saved_encounters (
                    encounter_id,run_id,slot_id,track_id,epoch_frame_index,
                    backend_id,started_at_ms,ended_at_ms,observed_sample_count,
                    trusted_sample_ids_json,trusted_provenance_json,anchor_count,embedding_dim,anchors,
                    trusted_pairwise_min,trusted_pairwise_median,
                    minimum_sample_median_similarity,sample_median_similarity_p25,saved_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                row,
            )
            database.commit()
        _tighten_private_permissions(self.path)
        return True

    def delete_saved_encounter(self, encounter_id: str) -> bool:
        """Delete durable anchors and tombstone the ID against shadow rehydration."""
        identifier = str(encounter_id)
        with _connect(self.path) as database:
            cursor = database.execute(
                "DELETE FROM saved_encounters WHERE encounter_id = ?",
                (identifier,),
            )
            database.execute(
                "INSERT INTO deleted_encounters(encounter_id,deleted_at) VALUES(?,?) "
                "ON CONFLICT(encounter_id) DO UPDATE SET deleted_at=excluded.deleted_at",
                (identifier, time.time()),
            )
            database.commit()
        _tighten_private_permissions(self.path)
        return bool(cursor.rowcount)

    def deleted_encounter_ids(self) -> set[str]:
        with _connect(self.path) as database:
            return {
                str(row[0])
                for row in database.execute(
                    "SELECT encounter_id FROM deleted_encounters ORDER BY encounter_id"
                ).fetchall()
            }

    def load_saved_encounters(
        self,
        *,
        backend_id: str | None = None,
    ) -> list[EncounterEvidence]:
        query = "SELECT * FROM saved_encounters"
        params: tuple[object, ...] = ()
        if backend_id is not None:
            query += " WHERE backend_id = ?"
            params = (str(backend_id),)
        query += " ORDER BY saved_at, encounter_id"
        with _connect(self.path) as database:
            rows = database.execute(query, params).fetchall()
        result: list[EncounterEvidence] = []
        for row in rows:
            count = int(row["anchor_count"])
            dimension = int(row["embedding_dim"])
            flat = np.frombuffer(row["anchors"], dtype="<f4").copy()
            if count < 1 or dimension < 1 or flat.size != count * dimension:
                raise ValueError("saved encounter anchor payload is malformed")
            matrix = flat.reshape(count, dimension)
            anchors: list[np.ndarray] = []
            for vector in matrix:
                copied = np.asarray(vector, dtype=np.float32).copy()
                copied.setflags(write=False)
                anchors.append(copied)
            trusted_ids = json.loads(str(row["trusted_sample_ids_json"]))
            if not isinstance(trusted_ids, list) or len(trusted_ids) != count:
                raise ValueError("saved encounter trusted-sample metadata is malformed")
            raw_provenance = json.loads(str(row["trusted_provenance_json"] or "[]"))
            if not isinstance(raw_provenance, list) or len(raw_provenance) != count:
                raise ValueError("saved encounter lacks complete trusted-anchor provenance; re-review required")
            provenance: list[AnchorProvenance] = []
            for item in raw_provenance:
                if not isinstance(item, dict):
                    raise ValueError("saved encounter trusted-anchor provenance is malformed")
                provenance.append(AnchorProvenance(
                    observation_id=str(item["observation_id"]),
                    frame_index=int(item["frame_index"]),
                    timestamp_ms=float(item["timestamp_ms"]),
                    quality_score=float(item["quality_score"]),
                    pose_bucket=str(item.get("pose_bucket") or "unknown"),
                    face_side_px=int(item.get("face_side_px") or 0),
                    embedding_norm=(
                        None
                        if item.get("embedding_norm") is None
                        else float(item["embedding_norm"])
                    ),
                ))
            if tuple(item.observation_id for item in provenance) != tuple(str(value) for value in trusted_ids):
                raise ValueError("saved encounter provenance/sample IDs disagree")
            result.append(
                EncounterEvidence(
                    encounter_id=str(row["encounter_id"]),
                    epoch=TrackEpoch(
                        run_id=str(row["run_id"]),
                        slot_id=str(row["slot_id"]),
                        track_id=int(row["track_id"]),
                        epoch_frame_index=(
                            None
                            if row["epoch_frame_index"] is None
                            else int(row["epoch_frame_index"])
                        ),
                        backend_id=str(row["backend_id"]),
                    ),
                    started_at_ms=float(row["started_at_ms"]),
                    ended_at_ms=float(row["ended_at_ms"]),
                    observed_sample_count=int(row["observed_sample_count"]),
                    samples=(),
                    trusted_sample_ids=tuple(str(value) for value in trusted_ids),
                    trusted_anchors=tuple(anchors),
                    trusted_provenance=tuple(provenance),
                    trusted_pairwise_min=(
                        None
                        if row["trusted_pairwise_min"] is None
                        else float(row["trusted_pairwise_min"])
                    ),
                    trusted_pairwise_median=(
                        None
                        if row["trusted_pairwise_median"] is None
                        else float(row["trusted_pairwise_median"])
                    ),
                    minimum_sample_median_similarity=(
                        None
                        if row["minimum_sample_median_similarity"] is None
                        else float(row["minimum_sample_median_similarity"])
                    ),
                    sample_median_similarity_p25=(
                        None
                        if row["sample_median_similarity_p25"] is None
                        else float(row["sample_median_similarity_p25"])
                    ),
                )
            )
        return result

    def append_action(
        self,
        action: str,
        encounter_id: str,
        *,
        other_encounter_id: str | None = None,
        action_id: str | None = None,
    ) -> ReviewAction:
        normalized = str(action).strip().casefold()
        if normalized not in _ACTIONS:
            raise ValueError(f"unsupported review action: {action}")
        if normalized in {"link", "cannot_link", "allow_link", "trust"}:
            if not other_encounter_id:
                raise ValueError(f"{normalized} requires other_encounter_id")
        identifier = action_id or uuid.uuid4().hex
        created_at = time.time()
        with _connect(self.path) as database:
            required = [str(encounter_id)] + (
                [] if other_encounter_id is None else [str(other_encounter_id)]
            )
            saved_ids = {
                str(row[0])
                for row in database.execute(
                    "SELECT encounter_id FROM saved_encounters WHERE encounter_id IN ("
                    + ",".join("?" for _ in required)
                    + ")",
                    tuple(required),
                ).fetchall()
            }
            if any(value not in saved_ids for value in required):
                raise ValueError("review actions require frozen durable encounters")
            cursor = database.execute(
                "INSERT INTO review_actions "
                "(action_id,created_at,action,encounter_id,other_encounter_id) "
                "VALUES (?,?,?,?,?)",
                (
                    identifier,
                    created_at,
                    normalized,
                    str(encounter_id),
                    None if other_encounter_id is None else str(other_encounter_id),
                ),
            )
            sequence = int(cursor.lastrowid)
            database.commit()
        _tighten_private_permissions(self.path)
        return ReviewAction(
            action_id=identifier,
            sequence=sequence,
            created_at=created_at,
            action=normalized,
            encounter_id=str(encounter_id),
            other_encounter_id=(
                None if other_encounter_id is None else str(other_encounter_id)
            ),
        )

    def actions(self) -> list[ReviewAction]:
        with _connect(self.path) as database:
            rows = database.execute(
                "SELECT sequence,action_id,created_at,action,encounter_id,"
                "other_encounter_id FROM review_actions ORDER BY sequence"
            ).fetchall()
        return [
            ReviewAction(
                action_id=str(row["action_id"]),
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
            for row in rows
        ]

    def apply_actions(self, gallery: ProvisionalGallery) -> dict[str, Any]:
        applied = 0
        noops = 0
        stale: list[str] = []
        invalid: list[dict[str, str]] = []
        for action in self.actions():
            first = action.encounter_id
            second = action.other_encounter_id
            required = [first] + ([] if second is None else [second])
            if any(encounter_id not in gallery.encounters for encounter_id in required):
                stale.append(action.action_id)
                continue
            try:
                if action.action == "link":
                    assert second is not None
                    target = gallery.encounter_profile[second]
                    before = gallery.encounter_profile[first]
                    gallery.link_encounter(first, target)
                    noops += int(before == target)
                elif action.action == "split":
                    before = gallery.encounter_profile[first]
                    new_profile = f"profile-{first}-split-{action.action_id[:8]}"
                    after = gallery.unlink_encounter(
                        first,
                        new_profile_id=new_profile,
                    )
                    noops += int(before == after)
                elif action.action == "cannot_link":
                    assert second is not None
                    if gallery.encounter_profile[first] == gallery.encounter_profile[second]:
                        raise ValueError("split encounters before marking cannot-link")
                    gallery.mark_cannot_link(first, second)
                elif action.action == "allow_link":
                    assert second is not None
                    gallery.clear_cannot_link(first, second)
                elif action.action == "trust":
                    assert second is not None
                    # first = new trusted encounter; second = any member used
                    # to resolve the current profile after earlier actions.
                    profile_id = gallery.encounter_profile[second]
                    gallery.set_trusted_encounter(profile_id, first)
                else:  # pragma: no cover - schema/action validation owns this
                    raise ValueError(f"unsupported action {action.action}")
            except (KeyError, ValueError) as exc:
                invalid.append({
                    "action_id": action.action_id,
                    "reason": str(exc),
                })
                continue
            applied += 1
        return {
            "actions": applied + len(stale) + len(invalid),
            "applied": applied,
            "noops": noops,
            "stale_action_ids": stale,
            "invalid_actions": invalid,
        }

    def status(self) -> dict[str, Any]:
        with _connect(self.path) as database:
            saved = int(
                database.execute("SELECT COUNT(*) FROM saved_encounters").fetchone()[0]
            )
            actions = int(
                database.execute("SELECT COUNT(*) FROM review_actions").fetchone()[0]
            )
            deleted = int(
                database.execute("SELECT COUNT(*) FROM deleted_encounters").fetchone()[0]
            )
            backends = {
                str(row[0]): int(row[1])
                for row in database.execute(
                    "SELECT backend_id,COUNT(*) FROM saved_encounters "
                    "GROUP BY backend_id ORDER BY backend_id"
                ).fetchall()
            }
        return {
            "saved_encounters": saved,
            "review_actions": actions,
            "deleted_encounters": deleted,
            "backend_counts": backends,
            "database_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "stores_face_pixels": False,
            "stores_identity_names": False,
        }


def build_review_gallery(
    current_encounters: Iterable[EncounterEvidence],
    *,
    policy: GalleryPolicy,
    store: ProvisionalReviewStore,
    backend_id: str,
) -> tuple[ProvisionalGallery, dict[str, Any]]:
    """Combine current shadow evidence with frozen reviewed evidence.

    Saved reviewed anchors win on ID collision so later policy changes cannot
    silently redefine a trusted reference.
    """
    combined = {
        encounter.encounter_id: encounter
        for encounter in current_encounters
        if encounter.epoch.backend_id == backend_id
    }
    deleted = store.deleted_encounter_ids()
    combined = {
        encounter_id: encounter
        for encounter_id, encounter in combined.items()
        if encounter_id not in deleted
    }
    saved = store.load_saved_encounters(backend_id=backend_id)
    for encounter in saved:
        combined[encounter.encounter_id] = encounter
    gallery = ProvisionalGallery(policy)
    for encounter_id in sorted(combined):
        gallery.add_encounter(
            combined[encounter_id],
            profile_id=f"profile-{encounter_id}",
        )
    replay = store.apply_actions(gallery)
    return gallery, {
        "current_encounters": sum(
            encounter.epoch.backend_id == backend_id
            for encounter in current_encounters
        ),
        "suppressed_deleted_encounters": sum(
            encounter.epoch.backend_id == backend_id
            and encounter.encounter_id in deleted
            for encounter in current_encounters
        ),
        "saved_encounters": len(saved),
        "combined_encounters": len(combined),
        "action_replay": replay,
    }
