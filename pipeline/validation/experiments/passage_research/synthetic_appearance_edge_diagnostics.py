"""Diagnose causal per-edge appearance observability on spent synthetic data.

This module is intentionally not a passage candidate. It reads synthetic actor
identity only from labels so we can ask whether the runtime-safe camera-local
appearance galleries contain a useful *anonymous edge structure* that the
rejected pooled witness discarded.

Runtime candidate features remain limited to detector/tracker observations,
timestamps, geometry, and measured camera-derived PersonViT embeddings. Actor
identity is used only after the fact to label which anonymous edge belonged to
the truth actor and never enters an inference feature.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.v30_profile import V30_PROFILE

from .synthetic_appearance_sidecar import (
    AppearanceSidecar,
    CODE_TO_ROLE,
    _distinct_identity_assignment,
    load_appearance_sidecar,
)
from .synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    _GalleryState,
    _append_gallery,
    _gallery_score,
    _prune,
)
from .synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
    build_scene_features,
    load_cache,
)


def _percentile(values: Sequence[float], quantile: float) -> float | None:
    if not values:
        return None
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _appearance_actor_map(label_record: Mapping[str, Any]) -> dict[tuple[str, int, int], str]:
    rows = label_record.get("labels", {}).get("track_observations")
    if not isinstance(rows, list):
        raise RuntimeError("appearance edge diagnosis requires labels.track_observations")
    result: dict[tuple[str, int, int], str] = {}
    for row in rows:
        key = (
            str(row["camera_role"]),
            int(row["local_track_id"]),
            int(row["frame_index"]),
        )
        actor_id = str(row["actor_id"])
        previous = result.setdefault(key, actor_id)
        if previous != actor_id:
            raise RuntimeError(f"ambiguous actor label for appearance observation {key}")
    return result


def _appearance_updates(
    sidecar: AppearanceSidecar,
    sample_index: int,
    label_record: Mapping[str, Any],
) -> dict[str, list[tuple[float, int, int, np.ndarray, str]]]:
    actors = _appearance_actor_map(label_record)
    result: dict[str, list[tuple[float, int, int, np.ndarray, str]]] = {
        "inside": [],
        "outside": [],
    }
    subset = sidecar.sample_slice(sample_index)
    for index in range(subset.start, subset.stop):
        role = CODE_TO_ROLE[int(sidecar.slot_codes[index])]
        track_id = int(sidecar.local_track_ids[index])
        frame_index = int(sidecar.frame_indices[index])
        actor_id = actors.get((role, track_id, frame_index))
        if actor_id is None:
            raise RuntimeError(
                f"appearance sidecar update has no actor supervision: "
                f"{label_record.get('sample_id')} {role} track={track_id} frame={frame_index}"
            )
        result[role].append(
            (
                float(sidecar.timestamps_ms[index]),
                track_id,
                frame_index,
                sidecar.embeddings[index],
                actor_id,
            )
        )
    for rows in result.values():
        rows.sort(key=lambda row: (row[0], row[2], row[1]))
    return result


def _track_timestamps(runtime_record: Mapping[str, Any]) -> dict[str, dict[int, tuple[float, ...]]]:
    grouped: dict[str, dict[int, list[float]]] = {
        "inside": defaultdict(list),
        "outside": defaultdict(list),
    }
    for row in runtime_record["runtime"]["observations"]:
        role = str(row["camera_role"])
        if role not in grouped:
            continue
        grouped[role][int(row["local_track_id"])].append(float(row["timestamp_ms"]))
    return {
        role: {
            track_id: tuple(sorted(values))
            for track_id, values in tracks.items()
        }
        for role, tracks in grouped.items()
    }


def _active_tracks(
    tracks: Mapping[int, Sequence[float]],
    tick_ms: float,
    *,
    history_ms: float,
) -> tuple[int, ...]:
    active: list[int] = []
    lower = float(tick_ms) - float(history_ms)
    upper = float(tick_ms)
    for track_id, timestamps in tracks.items():
        start = bisect_left(timestamps, lower)
        stop = bisect_right(timestamps, upper)
        if start < stop:
            active.append(int(track_id))
    return tuple(sorted(active))


def _advance_galleries(
    rows: Sequence[tuple[float, int, int, np.ndarray, str]],
    cursor: int,
    galleries: dict[int, _GalleryState],
    latest_actor: dict[int, str],
    tick_ms: float,
    *,
    config: AppearanceWitnessConfig,
) -> int:
    while cursor < len(rows) and rows[cursor][0] <= float(tick_ms) + 1e-6:
        update_ms, track_id, _frame_index, embedding, actor_id = rows[cursor]
        galleries[track_id] = _append_gallery(
            galleries.get(track_id),
            embedding,
            update_ms,
            config=config,
        )
        latest_actor[track_id] = actor_id
        cursor += 1
    _prune(galleries, tick_ms, config=config)
    for track_id in list(latest_actor):
        if track_id not in galleries:
            latest_actor.pop(track_id, None)
    return cursor


def _edge_rows(
    inside_tracks: Sequence[int],
    outside_tracks: Sequence[int],
    inside_galleries: Mapping[int, _GalleryState],
    outside_galleries: Mapping[int, _GalleryState],
    inside_actor: Mapping[int, str],
    outside_actor: Mapping[int, str],
    *,
    config: AppearanceWitnessConfig,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for inside_track in inside_tracks:
        for outside_track in outside_tracks:
            left = inside_galleries.get(int(inside_track))
            right = outside_galleries.get(int(outside_track))
            score = None
            if left is not None and right is not None:
                score = _gallery_score(left, right, top_k=config.cross_gallery_top_k)
            result.append(
                {
                    "inside_track": int(inside_track),
                    "outside_track": int(outside_track),
                    "appearance_score": score,
                    "inside_actor": inside_actor.get(int(inside_track)),
                    "outside_actor": outside_actor.get(int(outside_track)),
                }
            )
    return result


def _event_windows(
    label_record: Mapping[str, Any],
    *,
    decision_delay_ms: float,
    transition_window_ms: float,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for index, event in enumerate(label_record["labels"]["events"]):
        decision_ms = float(event["timestamp_ms"]) + float(decision_delay_ms)
        windows.append(
            {
                "event_index": index,
                "actor_id": str(event["actor_id"]),
                "family": str(label_record.get("diagnostics", {}).get("family", "unknown")),
                "decision_ms": decision_ms,
                "window_start_ms": decision_ms - float(transition_window_ms),
                "saw_motion_pair": False,
                "saw_appearance_pair": False,
                "saw_same_actor_edge": False,
                "best_same_actor_rank": None,
                "best_same_actor_margin": None,
            }
        )
    return windows


def _update_event_window(window: dict[str, Any], edges: Sequence[Mapping[str, Any]]) -> None:
    if edges:
        window["saw_motion_pair"] = True
    scored = [row for row in edges if row["appearance_score"] is not None]
    if scored:
        window["saw_appearance_pair"] = True
    actor_id = str(window["actor_id"])
    true_edges = [
        row
        for row in scored
        if row["inside_actor"] == actor_id and row["outside_actor"] == actor_id
    ]
    if not true_edges:
        return
    window["saw_same_actor_edge"] = True
    scores = [float(row["appearance_score"]) for row in scored]
    false_scores = [
        float(row["appearance_score"])
        for row in scored
        if not (row["inside_actor"] == actor_id and row["outside_actor"] == actor_id)
    ]
    best_false = max(false_scores) if false_scores else None
    for row in true_edges:
        true_score = float(row["appearance_score"])
        rank = 1 + sum(score > true_score + 1e-12 for score in scores)
        current_rank = window["best_same_actor_rank"]
        if current_rank is None or rank < current_rank:
            window["best_same_actor_rank"] = int(rank)
        if best_false is not None:
            margin = true_score - best_false
            current_margin = window["best_same_actor_margin"]
            if current_margin is None or margin > current_margin:
                window["best_same_actor_margin"] = float(margin)


def _summarize_windows(windows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    truth = len(windows)
    observable = [row for row in windows if row["saw_same_actor_edge"]]
    ranks = [int(row["best_same_actor_rank"]) for row in observable]
    margins = [
        float(row["best_same_actor_margin"])
        for row in observable
        if row["best_same_actor_margin"] is not None
    ]
    return {
        "truth_events": truth,
        "motion_pair_present_in_causal_window": sum(bool(row["saw_motion_pair"]) for row in windows),
        "any_two_sided_appearance_edge_present_in_causal_window": sum(
            bool(row["saw_appearance_pair"]) for row in windows
        ),
        "same_actor_appearance_edge_present_in_causal_window": len(observable),
        "same_actor_appearance_edge_fraction": len(observable) / truth if truth else 1.0,
        "same_actor_edge_rank": {
            "rank_1": sum(rank <= 1 for rank in ranks),
            "rank_at_most_2": sum(rank <= 2 for rank in ranks),
            "rank_at_most_4": sum(rank <= 4 for rank in ranks),
            "observable_events": len(ranks),
            "rank_1_fraction_of_observable": (
                sum(rank <= 1 for rank in ranks) / len(ranks) if ranks else None
            ),
            "rank_at_most_2_fraction_of_observable": (
                sum(rank <= 2 for rank in ranks) / len(ranks) if ranks else None
            ),
            "maximum_rank": max(ranks) if ranks else None,
        },
        "same_actor_edge_margin_over_best_other": {
            "events_with_competing_scored_edge": len(margins),
            "p05": _percentile(margins, 0.05),
            "median": _percentile(margins, 0.5),
            "p95": _percentile(margins, 0.95),
            "minimum": min(margins) if margins else None,
        },
    }


def _appearance_actors_by_role(
    updates: Mapping[str, Sequence[tuple[float, int, int, np.ndarray, str]]]
) -> dict[str, set[str]]:
    return {
        role: {str(row[4]) for row in rows}
        for role, rows in updates.items()
    }


def analyze_appearance_edge_observability(
    cache: CacheData,
    sidecar: AppearanceSidecar,
    *,
    scene_config: FeatureConfig | None = None,
    witness_config: AppearanceWitnessConfig | None = None,
) -> dict[str, Any]:
    """Measure whether truth correspondence survives as a causal anonymous edge."""

    if int(cache.manifest.get("schema_version", 0)) != 3:
        raise RuntimeError("appearance edge diagnosis requires a schema-3 cache")
    if sidecar.sample_ids != tuple(str(row["sample_id"]) for row in cache.runtime_records):
        raise RuntimeError("appearance sidecar sample order does not match cache")
    scene_config = scene_config or FeatureConfig()
    witness_config = witness_config or AppearanceWitnessConfig()
    transition_window_ms = float(V30_PROFILE["passage_pairing"]["maximum_transition_ms"])
    identity_count = int(sidecar.manifest["measured_appearance_bank"]["identity_count"])

    all_windows: list[dict[str, Any]] = []
    windows_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    maximum_motion_pairs = 0
    maximum_scored_edges = 0
    world_appearance_actors: list[dict[str, set[str]]] = []
    identity_maps: list[dict[str, int]] = []

    for sample_index, (runtime_record, label_record) in enumerate(
        zip(cache.runtime_records, cache.label_records, strict=True)
    ):
        updates = _appearance_updates(sidecar, sample_index, label_record)
        world_appearance_actors.append(_appearance_actors_by_role(updates))
        actor_ids = sorted(
            {
                str(row["actor_id"])
                for row in label_record["labels"]["track_observations"]
            }
        )
        identity_maps.append(
            _distinct_identity_assignment(str(runtime_record["sample_id"]), actor_ids, identity_count)
        )

        tracks = _track_timestamps(runtime_record)
        _scene, timestamps_ms = build_scene_features(runtime_record, config=scene_config)
        windows = _event_windows(
            label_record,
            decision_delay_ms=scene_config.decision_delay_ms,
            transition_window_ms=transition_window_ms,
        )
        inside_galleries: dict[int, _GalleryState] = {}
        outside_galleries: dict[int, _GalleryState] = {}
        inside_actor: dict[int, str] = {}
        outside_actor: dict[int, str] = {}
        inside_cursor = 0
        outside_cursor = 0
        for tick_ms in timestamps_ms.tolist():
            inside_cursor = _advance_galleries(
                updates["inside"],
                inside_cursor,
                inside_galleries,
                inside_actor,
                float(tick_ms),
                config=witness_config,
            )
            outside_cursor = _advance_galleries(
                updates["outside"],
                outside_cursor,
                outside_galleries,
                outside_actor,
                float(tick_ms),
                config=witness_config,
            )
            inside_tracks = _active_tracks(
                tracks["inside"],
                float(tick_ms),
                history_ms=scene_config.history_ms,
            )
            outside_tracks = _active_tracks(
                tracks["outside"],
                float(tick_ms),
                history_ms=scene_config.history_ms,
            )
            edges = _edge_rows(
                inside_tracks,
                outside_tracks,
                inside_galleries,
                outside_galleries,
                inside_actor,
                outside_actor,
                config=witness_config,
            )
            maximum_motion_pairs = max(maximum_motion_pairs, len(edges))
            maximum_scored_edges = max(
                maximum_scored_edges,
                sum(row["appearance_score"] is not None for row in edges),
            )
            for window in windows:
                if float(window["window_start_ms"]) - 1e-6 <= float(tick_ms) <= float(
                    window["decision_ms"]
                ) + 1e-6:
                    _update_event_window(window, edges)

        all_windows.extend(windows)
        for window in windows:
            windows_by_family[str(window["family"])].append(window)

    mismatch_pairs = len(cache.runtime_records)
    mismatch_identity_collision_worlds = 0
    mismatch_identity_collisions = 0
    for index in range(mismatch_pairs):
        donor_index = (index + 1) % mismatch_pairs
        primary_inside = {
            identity_maps[index][actor_id]
            for actor_id in world_appearance_actors[index]["inside"]
        }
        donor_outside = {
            identity_maps[donor_index][actor_id]
            for actor_id in world_appearance_actors[donor_index]["outside"]
        }
        collisions = primary_inside.intersection(donor_outside)
        mismatch_identity_collisions += len(collisions)
        mismatch_identity_collision_worlds += int(bool(collisions))

    summary = _summarize_windows(all_windows)
    summary["by_family"] = {
        family: _summarize_windows(rows)
        for family, rows in sorted(windows_by_family.items())
    }
    summary["maximum_motion_active_cross_camera_edges_per_tick"] = maximum_motion_pairs
    summary["maximum_scored_appearance_edges_per_tick"] = maximum_scored_edges

    return {
        "schema_version": 1,
        "purpose": "spent-data causal per-edge appearance observability diagnostic",
        "cache": {
            "split": cache.manifest["split"],
            "worlds": len(cache.runtime_records),
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
        },
        "appearance_sidecar": {
            "sha256": sidecar.manifest["files"]["npz"]["sha256"],
            "identity_count": identity_count,
            "contains_actor_ids": bool(
                sidecar.manifest.get("runtime_boundary", {}).get("contains_actor_ids", False)
            ),
        },
        "configuration": {
            "scene_history_ms": scene_config.history_ms,
            "scene_decision_delay_ms": scene_config.decision_delay_ms,
            "appearance_history_ms": witness_config.history_ms,
            "physical_transition_window_ms": transition_window_ms,
            "appearance_gallery_size": witness_config.gallery_size,
            "appearance_gallery_top_k": witness_config.cross_gallery_top_k,
        },
        "truth_edge_observability": summary,
        "mismatch_measured_identity_reuse": {
            "world_pairs": mismatch_pairs,
            "world_pairs_with_exact_measured_identity_reuse": mismatch_identity_collision_worlds,
            "exact_reused_identity_count": mismatch_identity_collisions,
            "note": (
                "This is labels/simulator-only diagnosis. Reuse is never serialized into runtime sidecars. "
                "An exact measured-identity collision makes a hash-ordered unrelated-camera pair a valid "
                "hard negative that cannot be rejected by appearance alone."
            ),
        },
        "runtime_boundary": {
            "synthetic_actor_ids_are_runtime_inputs": False,
            "measured_identity_indices_are_runtime_inputs": False,
            "raw_personvit_coordinates_are_passage_model_inputs": False,
            "diagnostic_actor_labels_are_used_only_to_mark_truth_edges": True,
        },
        "interpretation": {
            "edge_rank": (
                "Rank asks whether the truth actor's currently appearance-labeled anonymous camera-local "
                "edge outranks distractor edges at any causal model tick before the decision."
            ),
            "occurrence_contract": (
                "Absence of a same-actor edge is not a passage veto; the scene state must still own occurrence."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--appearance-sidecar", type=Path, required=True)
    parser.add_argument("--appearance-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = analyze_appearance_edge_observability(
        load_cache(args.cache),
        load_appearance_sidecar(args.appearance_sidecar, args.appearance_manifest),
    )
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
