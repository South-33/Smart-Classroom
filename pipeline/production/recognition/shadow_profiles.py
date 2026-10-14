"""Build review-only provisional encounters from the passive shadow store.

Embeddings are read locally and never included in the report.  The report is
advisory: it can surface similar epoch-scoped encounters for human review, but
cannot alter recognition, enrollment, attendance, or profile membership.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from pipeline.production.recognition.gallery_ids import shadow_encounter_id
from pipeline.production.recognition.provisional_gallery import (
    EncounterBuilder,
    EncounterEvidence,
    GalleryPolicy,
    ProvisionalGallery,
    ShadowObservation,
    TrackEpoch,
)


def _face_side(raw: object) -> int:
    try:
        bbox = json.loads(str(raw or "null"))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0
    if not isinstance(bbox, list) or len(bbox) != 4:
        return 0
    try:
        return max(
            0,
            min(int(bbox[2]) - int(bbox[0]), int(bbox[3]) - int(bbox[1])),
        )
    except (TypeError, ValueError):
        return 0


def _quality_rank(raw: object) -> float:
    """Use sharpness only as an intra-encounter ranking cue.

    Face size is kept separately in the core's rank tuple.  This is not a
    calibrated FIQA score and is never used as identity confidence.
    """
    try:
        metrics = json.loads(str(raw or "{}"))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0
    if not isinstance(metrics, dict):
        return 0.0
    try:
        blur = float(metrics.get("laplacian_var") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(blur):
        return 0.0
    return float(math.log1p(max(0.0, blur)))


def _open_readonly(path: Path) -> sqlite3.Connection:
    database = sqlite3.connect(
        f"{Path(path).resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=2.0,
    )
    database.row_factory = sqlite3.Row
    return database


def build_shadow_encounters(
    shadow_db: Path,
    *,
    policy: GalleryPolicy,
    backend_id: str | None = None,
) -> tuple[list[EncounterEvidence], dict[str, Any]]:
    """Return safe epoch-scoped encounters plus aggregate build diagnostics."""
    path = Path(shadow_db)
    if not path.is_file():
        return [], {
            "available": False,
            "observations": 0,
            "encounters": 0,
            "reason": "shadow database does not exist",
        }
    with _open_readonly(path) as database:
        columns = {
            str(row[1])
            for row in database.execute("PRAGMA table_info(observations)").fetchall()
        }
        required = {
            "observation_id",
            "run_id",
            "slot_id",
            "track_id",
            "track_epoch_frame_index",
            "frame_index",
            "timestamp_ms",
            "backend_id",
            "embedding",
            "embedding_dim",
            "embedding_norm",
            "pad_status",
            "decision_status",
            "best_score",
            "face_bbox_json",
            "pose_direction",
            "quality_json",
            "association_ambiguous",
        }
        if not required.issubset(columns):
            raise ValueError("shadow database is not epoch-aware/current enough for profiles")
        backends = [
            str(row[0])
            for row in database.execute(
                "SELECT DISTINCT backend_id FROM observations ORDER BY backend_id"
            ).fetchall()
        ]
        if backend_id is None:
            if len(backends) > 1:
                raise ValueError("shadow database contains multiple embedding backends")
            selected_backend = None if not backends else backends[0]
        else:
            selected_backend = str(backend_id)
        query = (
            "SELECT observation_id,run_id,slot_id,track_id,track_epoch_frame_index,"
            "frame_index,timestamp_ms,backend_id,embedding,embedding_dim,embedding_norm,"
            "pad_status,decision_status,best_score,face_bbox_json,pose_direction,"
            "quality_json,association_ambiguous "
            "FROM observations"
        )
        params: tuple[object, ...] = ()
        if selected_backend is not None:
            query += " WHERE backend_id = ?"
            params = (selected_backend,)
        query += " ORDER BY timestamp_ms, observation_id"
        rows = database.execute(query, params).fetchall()

    builders: dict[TrackEpoch, EncounterBuilder] = {}
    skipped = Counter()
    accepted_rows = 0
    malformed_rows = 0
    for row in rows:
        epoch_frame = row["track_epoch_frame_index"]
        if epoch_frame is None:
            skipped["legacy_without_epoch"] += 1
            continue
        try:
            dimension = int(row["embedding_dim"])
            vector = np.frombuffer(row["embedding"], dtype="<f4").astype(
                np.float32, copy=True
            )
            if dimension < 1 or len(vector) != dimension or not np.isfinite(vector).all():
                raise ValueError
        except (TypeError, ValueError):
            malformed_rows += 1
            continue
        epoch = TrackEpoch(
            run_id=str(row["run_id"]),
            slot_id=str(row["slot_id"]),
            track_id=int(row["track_id"]),
            epoch_frame_index=int(epoch_frame),
            backend_id=str(row["backend_id"]),
        )
        builder = builders.setdefault(epoch, EncounterBuilder(policy, epoch))
        before_rejections = dict(builder.rejections)
        observation = ShadowObservation(
            observation_id=str(row["observation_id"]),
            epoch=epoch,
            embedding=vector,
            frame_index=int(row["frame_index"]),
            timestamp_ms=float(row["timestamp_ms"]),
            pad_status=str(row["pad_status"] or "untested"),
            official_status=str(row["decision_status"] or "unknown"),
            official_best_score=(
                None if row["best_score"] is None else float(row["best_score"])
            ),
            association_ambiguous=bool(row["association_ambiguous"]),
            quality_score=_quality_rank(row["quality_json"]),
            pose_bucket=str(row["pose_direction"] or "unknown").casefold(),
            face_side_px=_face_side(row["face_bbox_json"]),
            embedding_norm=(
                None
                if row["embedding_norm"] is None
                else float(row["embedding_norm"])
            ),
        )
        if builder.add(observation):
            accepted_rows += 1
        else:
            for reason, count in builder.rejections.items():
                delta = int(count) - int(before_rejections.get(reason, 0))
                if delta > 0:
                    skipped[reason] += delta

    encounters: list[EncounterEvidence] = []
    empty_epochs = 0
    for epoch, builder in sorted(builders.items(), key=lambda item: item[0].stable_key):
        if not builder.samples:
            empty_epochs += 1
            continue
        encounters.append(
            builder.finalize(
                encounter_id=shadow_encounter_id(
                    epoch.run_id,
                    epoch.slot_id,
                    epoch.track_id,
                    epoch.epoch_frame_index,
                    str(selected_backend),
                )
            )
        )
    diagnostics = {
        "available": True,
        "backend_id": selected_backend,
        "observations": len(rows),
        "eligible_samples_retained": accepted_rows,
        "malformed_rows": malformed_rows,
        "epoch_groups": len(builders),
        "empty_epochs": empty_epochs,
        "encounters": len(encounters),
        "full_anchor_encounters": sum(
            encounter.anchor_count == policy.trusted_anchor_budget
            for encounter in encounters
        ),
        "internally_consistent_encounters": (
            None
            if policy.minimum_sample_median_similarity is None
            else sum(
                encounter.minimum_sample_median_similarity is not None
                and encounter.minimum_sample_median_similarity
                >= policy.minimum_sample_median_similarity
                for encounter in encounters
            )
        ),
        "skipped": dict(sorted(skipped.items())),
    }
    return encounters, diagnostics


def shadow_profile_report(
    shadow_db: Path,
    *,
    policy: GalleryPolicy,
    backend_id: str | None = None,
    suggestion_limit: int = 20,
) -> dict[str, Any]:
    encounters, diagnostics = build_shadow_encounters(
        shadow_db,
        policy=policy,
        backend_id=backend_id,
    )
    gallery = ProvisionalGallery(policy)
    for encounter in encounters:
        gallery.add_encounter(
            encounter,
            profile_id=f"profile-{encounter.encounter_id}",
        )

    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for encounter in encounters:
        for suggestion in gallery.suggestions(encounter.encounter_id, limit=3):
            other_id = suggestion.trusted_encounter_id
            pair = tuple(sorted((encounter.encounter_id, other_id)))
            candidate = {
                "encounter_a": pair[0],
                "encounter_b": pair[1],
                "score": round(float(suggestion.score), 6),
                "runner_up_margin": (
                    None
                    if suggestion.runner_up_margin is None
                    else round(float(suggestion.runner_up_margin), 6)
                ),
            }
            previous = pairs.get(pair)
            if previous is None:
                pairs[pair] = candidate
            else:
                # Suggestions already use the conservative bidirectional score.
                # Keep the more conservative score and competitor margin across
                # both query directions if the pair is surfaced twice.
                previous["score"] = min(float(previous["score"]), float(candidate["score"]))
                margins = [
                    float(value)
                    for value in (previous.get("runner_up_margin"), candidate.get("runner_up_margin"))
                    if value is not None
                ]
                previous["runner_up_margin"] = None if not margins else round(min(margins), 6)
    ranked = sorted(
        pairs.values(),
        key=lambda row: (-float(row["score"]), row["encounter_a"], row["encounter_b"]),
    )[: max(0, int(suggestion_limit))]
    encounter_rows = [
        {
            "encounter_id": encounter.encounter_id,
            "epoch": encounter.epoch.stable_key,
            "sample_count": encounter.observed_sample_count,
            "anchor_count": encounter.anchor_count,
            "trusted_pairwise_min": (
                None
                if encounter.trusted_pairwise_min is None
                else round(float(encounter.trusted_pairwise_min), 6)
            ),
            "trusted_pairwise_median": (
                None
                if encounter.trusted_pairwise_median is None
                else round(float(encounter.trusted_pairwise_median), 6)
            ),
            "minimum_sample_median_similarity": (
                None
                if encounter.minimum_sample_median_similarity is None
                else round(float(encounter.minimum_sample_median_similarity), 6)
            ),
            "sample_median_similarity_p25": (
                None
                if encounter.sample_median_similarity_p25 is None
                else round(float(encounter.sample_median_similarity_p25), 6)
            ),
            "started_at_ms": encounter.started_at_ms,
            "ended_at_ms": encounter.ended_at_ms,
        }
        for encounter in encounters
    ]
    return {
        "diagnostics": diagnostics,
        "encounters": encounter_rows,
        "suggestions": ranked,
        "policy": {
            "enrolled_hold_threshold": policy.enrolled_hold_threshold,
            "minimum_sample_median_similarity": policy.minimum_sample_median_similarity,
            "max_samples_per_encounter": policy.max_samples_per_encounter,
            "trusted_anchor_budget": policy.trusted_anchor_budget,
            "minimum_sample_gap_ms": policy.minimum_sample_gap_ms,
            "duplicate_similarity": policy.duplicate_similarity,
            "min_face_side_px": policy.min_face_side_px,
        },
        "safety": {
            "automatic_linking": False,
            "automatic_profile_merge": False,
            "legacy_track_rows_used": False,
            "association_ambiguous_rows_used": False,
            "identity_labels_returned": False,
            "embeddings_returned": False,
            "internal_consistency_gate_enabled": (
                policy.minimum_sample_median_similarity is not None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shadow_db", type=Path)
    parser.add_argument("--hold-threshold", type=float, required=True)
    parser.add_argument(
        "--internal-similarity-floor",
        type=float,
        help=(
            "Explicit experimental floor for each retained sample's median similarity "
            "to the rest of its encounter. If omitted, cross-profile suggestions stay disabled."
        ),
    )
    parser.add_argument("--backend")
    parser.add_argument("--suggestions", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = shadow_profile_report(
        args.shadow_db,
        policy=GalleryPolicy(
            enrolled_hold_threshold=args.hold_threshold,
            minimum_sample_median_similarity=args.internal_similarity_floor,
        ),
        backend_id=args.backend,
        suggestion_limit=args.suggestions,
    )
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output is None:
        print(encoded)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
