"""Offline encounter diagnostics for passive shadow face evidence.

The live engine only captures sparse native AdaFace observations. This module
groups those observations by the persisted gallery epoch and measures whether
an encounter is internally coherent enough to deserve human review. It never
writes identity state and never returns raw labels or embedding vectors.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from pipeline.production.recognition.gallery_ids import shadow_encounter_id


def _unit(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("embedding must be finite and nonempty")
    norm = float(np.linalg.norm(values))
    if norm <= 0.0:
        raise ValueError("embedding norm must be positive")
    return values / norm


def _quantiles(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "min": round(float(array.min()), 4),
        "median": round(float(np.median(array)), 4),
        "p95": round(float(np.quantile(array, 0.95)), 4),
        "max": round(float(array.max()), 4),
    }


def _pairwise_similarity(vectors: list[np.ndarray], *, limit: int = 32) -> dict[str, Any] | None:
    if len(vectors) < 2:
        return None
    # Keep the diagnostic bounded and deterministic for long encounters.
    if len(vectors) > limit:
        indexes = np.linspace(0, len(vectors) - 1, limit, dtype=int)
        selected = [vectors[int(index)] for index in indexes]
    else:
        selected = vectors
    matrix = np.stack([_unit(vector) for vector in selected])
    similarities = matrix @ matrix.T
    upper = similarities[np.triu_indices(len(matrix), k=1)]
    values = [float(value) for value in upper]
    result = _quantiles(values)
    assert result is not None
    result["vectors_used"] = len(selected)
    return result


def shadow_encounter_diagnostics(
    path: Path,
    *,
    min_observations_for_review: int = 3,
) -> dict[str, Any]:
    """Summarize epoch-scoped shadow encounters without identity disclosure."""
    if min_observations_for_review < 1:
        raise ValueError("min_observations_for_review must be positive")
    path = Path(path)
    if not path.is_file():
        return {
            "available": False,
            "observations": 0,
            "encounters": 0,
            "items": [],
        }

    with sqlite3.connect(path) as database:
        columns = {
            str(row[1])
            for row in database.execute("PRAGMA table_info(observations)").fetchall()
        }
        required = {
            "run_id", "slot_id", "camera_role", "track_id", "frame_index",
            "timestamp_ms", "backend_id", "embedding", "embedding_dim",
            "embedding_norm", "pad_status", "decision_status", "best_score",
            "face_bbox_json", "association_ambiguous",
        }
        if not required.issubset(columns):
            raise ValueError("shadow gallery database does not match the expected schema")
        epoch_aware = "track_epoch_frame_index" in columns
        epoch_column = "track_epoch_frame_index" if epoch_aware else "NULL"
        rows = database.execute(
            "SELECT run_id,slot_id,camera_role,track_id,"
            f"{epoch_column},frame_index,timestamp_ms,backend_id,embedding,"
            "embedding_dim,embedding_norm,pad_status,decision_status,best_score,"
            "face_bbox_json,association_ambiguous "
            "FROM observations ORDER BY created_at,rowid"
        ).fetchall()

    grouped: dict[tuple[str, str, int, int | None, str], list[tuple[Any, ...]]] = defaultdict(list)
    malformed_vectors = 0
    for row in rows:
        run_id = str(row[0])
        slot_id = str(row[1])
        track_id = int(row[3])
        epoch = None if row[4] is None else int(row[4])
        backend_id = str(row[7])
        grouped[(str(run_id), str(slot_id), int(track_id), None if epoch is None else int(epoch), str(backend_id))].append(row)

    items: list[dict[str, Any]] = []
    internal_medians: list[float] = []
    structurally_reviewable = 0
    ambiguous_encounters = 0
    singleton_encounters = 0

    for key, encounter_rows in grouped.items():
        run_id, slot_id, track_id, epoch, backend_id = key
        vectors: list[np.ndarray] = []
        norms: list[float] = []
        best_scores: list[float] = []
        face_sides: list[float] = []
        pad_counts: Counter[str] = Counter()
        decision_counts: Counter[str] = Counter()
        ambiguous = 0
        timestamps: list[float] = []
        frames: set[int] = set()
        camera_roles: set[str] = set()
        for row in encounter_rows:
            (
                _run, _slot, role, _track, _epoch, frame_index, timestamp_ms,
                _backend, blob, dimension, embedding_norm, pad_status,
                decision_status, best_score, face_bbox_json, association_ambiguous,
            ) = row
            frames.add(int(frame_index))
            timestamps.append(float(timestamp_ms))
            if role:
                camera_roles.add(str(role))
            pad_counts[str(pad_status or "untested")] += 1
            decision_counts[str(decision_status or "unknown")] += 1
            ambiguous += int(bool(association_ambiguous))
            if embedding_norm is not None:
                norms.append(float(embedding_norm))
            if best_score is not None:
                best_scores.append(float(best_score))
            try:
                bbox = json.loads(str(face_bbox_json or "null"))
            except (TypeError, ValueError, json.JSONDecodeError):
                bbox = None
            if isinstance(bbox, list) and len(bbox) == 4:
                face_sides.append(float(min(float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1]))))
            expected_bytes = int(dimension or 0) * 4
            if expected_bytes <= 0 or len(blob or b"") != expected_bytes:
                malformed_vectors += 1
                continue
            vector = np.frombuffer(blob, dtype="<f4", count=int(dimension)).copy()
            if not np.isfinite(vector).all() or float(np.linalg.norm(vector)) <= 0.0:
                malformed_vectors += 1
                continue
            vectors.append(vector)

        consistency = _pairwise_similarity(vectors)
        if consistency is not None:
            internal_medians.append(float(consistency["median"]))
        if len(encounter_rows) == 1:
            singleton_encounters += 1
        if ambiguous:
            ambiguous_encounters += 1
        review_reasons: list[str] = []
        if len(encounter_rows) < min_observations_for_review:
            review_reasons.append("too_few_observations")
        if ambiguous:
            review_reasons.append("association_ambiguous")
        if len(vectors) != len(encounter_rows):
            review_reasons.append("invalid_embedding")
        if len(camera_roles) > 1:
            review_reasons.append("mixed_camera_role")
        reviewable = not review_reasons
        structurally_reviewable += int(reviewable)
        items.append({
            "encounter_id": shadow_encounter_id(
                run_id, slot_id, track_id, epoch, backend_id
            ),
            "slot_id": slot_id,
            "camera_role": next(iter(camera_roles)) if len(camera_roles) == 1 else None,
            "track_id": track_id,
            "track_epoch_frame_index": epoch,
            "backend_id": backend_id,
            "observations": len(encounter_rows),
            "unique_source_frames": len(frames),
            "duration_seconds": 0.0 if not timestamps else round((max(timestamps) - min(timestamps)) / 1000.0, 3),
            "association_ambiguous_observations": ambiguous,
            "pad_status_counts": dict(sorted(pad_counts.items())),
            "decision_status_counts": dict(sorted(decision_counts.items())),
            "embedding_norm": _quantiles(norms),
            "best_score": _quantiles(best_scores),
            "face_side_px": _quantiles(face_sides),
            "internal_pairwise_similarity": consistency,
            "structurally_reviewable": reviewable,
            "review_blockers": review_reasons,
        })

    items.sort(key=lambda row: (-int(row["observations"]), str(row["encounter_id"])))
    return {
        "available": True,
        "observations": len(rows),
        "encounters": len(items),
        "track_epoch_aware": epoch_aware,
        "structurally_reviewable_encounters": structurally_reviewable,
        "ambiguous_encounters": ambiguous_encounters,
        "singleton_encounters": singleton_encounters,
        "malformed_vector_rows": malformed_vectors,
        "encounter_internal_similarity_median": _quantiles(internal_medians),
        "min_observations_for_review": min_observations_for_review,
        "items": items,
        "privacy": "Aggregate/pseudonymous only: no identity labels, face pixels, or embedding vectors are returned.",
        "caution": (
            "Structural reviewability is not an identity match. Similarity thresholds still require held-out human-reviewed evidence. "
            "Inspect full-encounter pairwise consistency before trusting any selected anchor subset; a dominant cluster can otherwise hide minority contamination."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shadow_db", type=Path)
    parser.add_argument("--min-observations", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(
        shadow_encounter_diagnostics(
            args.shadow_db,
            min_observations_for_review=args.min_observations,
        ),
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
