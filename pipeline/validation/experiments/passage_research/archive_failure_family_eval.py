"""Development evaluator for real-archive-inspired passage failure families.

The real clips define *mechanisms*, not literal synthetic truth.  This harness
varies geometry/timing and uses measured PersonViT embeddings so we can train
and falsify detector logic on broad families without tuning against untouched
archive transfer or controlled acceptance data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from smartcampus.passage.logic import PassagePolicy

from .candidate_transfer_eval import _direction_slice
from .candidate_v2_transfer_eval import _policy_from_candidate, _sha256, _transition_from_candidate
from .crowded_harness import (
    _tracker_args,
    _wilson_upper,
    generate_archive_failure_family_worlds,
    generate_crowded_detection_stream,
    geometry_calibration,
    installed_research_cameras,
    passage_policy,
    run_crowded_world,
    score_crowded_results,
)
from .physical_harness import Scene, calibrated_observation_stress_v2


_LEGACY_POLICY_FIELDS = (
    "minimum_transition_ms",
    "maximum_transition_ms",
    "maximum_lateral_delta",
    "minimum_confidence",
    "pending_ttl_ms",
)


def _normalized_embeddings(path: Path) -> np.ndarray:
    payload = np.load(path, allow_pickle=False)
    embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def _gallery_pair_score(source_inside: np.ndarray, arrival_outside: np.ndarray, *, top_k: int = 5) -> float:
    values = (source_inside @ arrival_outside.T).reshape(-1)
    count = min(int(top_k), len(values))
    if count <= 0:
        raise ValueError("top_k must be positive")
    return float(np.sort(values)[-count:].mean())


def _select_negative_pairs(
    appearance: np.ndarray,
    count: int,
    *,
    identity_indices: Sequence[int] | None = None,
) -> list[tuple[int, int, float]]:
    """Choose distinct identities across a broad near-threshold similarity band."""

    candidates: list[tuple[float, int, int]] = []
    indices = list(range(len(appearance))) if identity_indices is None else [int(value) for value in identity_indices]
    if identity_indices is None:
        # Preserve the original inexpensive development selection by default.
        indices = indices[:160]
    for inside_index in indices:
        for outside_index in indices:
            if inside_index == outside_index:
                continue
            score = _gallery_pair_score(
                appearance[inside_index, 1],
                appearance[outside_index, 0],
            )
            if 0.46 <= score <= 0.62:
                candidates.append((score, inside_index, outside_index))
    if len(candidates) < count:
        raise RuntimeError(f"only {len(candidates)} measured hard-negative pairs for {count} worlds")

    # Spread selections across the whole band rather than clustering at one
    # score.  This avoids training on the exact 5064 value (about 0.516) only.
    candidates.sort()
    positions = np.linspace(0, len(candidates) - 1, count)
    chosen: list[tuple[int, int, float]] = []
    used_pairs: set[tuple[int, int]] = set()
    for position in positions:
        center = int(round(float(position)))
        for radius in range(len(candidates)):
            for candidate_index in (center - radius, center + radius):
                if not 0 <= candidate_index < len(candidates):
                    continue
                score, inside_index, outside_index = candidates[candidate_index]
                pair = (inside_index, outside_index)
                if pair in used_pairs:
                    continue
                used_pairs.add(pair)
                chosen.append((inside_index, outside_index, score))
                break
            else:
                continue
            break
    if len(chosen) != count:
        raise RuntimeError("failed to select unique measured hard-negative pairs")
    return chosen


def _select_return_identities(
    appearance: np.ndarray,
    count: int,
    *,
    identity_indices: Sequence[int] | None = None,
) -> list[tuple[int, float]]:
    indices = range(len(appearance)) if identity_indices is None else [int(value) for value in identity_indices]
    scored = [
        (
            _gallery_pair_score(appearance[index, 1], appearance[index, 0]),
            index,
        )
        for index in indices
    ]
    # Logic-development worlds should be solvable by the inherited 0.50 gate.
    # ReID-below-threshold same-person cases are reported separately later.
    scored = [item for item in scored if item[0] >= 0.50]
    scored.sort()
    if len(scored) < count:
        raise RuntimeError("not enough same-person identities above passage appearance gate")
    positions = np.linspace(0, len(scored) - 1, count)
    return [(scored[int(round(float(pos)))][1], scored[int(round(float(pos)))][0]) for pos in positions]


def _base_policy_for_candidate(
    config: Mapping[str, Any], candidate: Mapping[str, Any]
) -> PassagePolicy:
    """Build the research policy without inventing removed production fields.

    Older experiment configs carried the five reconciler policy scalars in the
    root passage section. Current production config intentionally does not: the
    frozen research candidate owns those values. Preserve the old path when a
    complete legacy policy is present, but fail on a partial legacy policy so a
    mixed/stale config cannot silently influence an experiment.
    """

    passage = config.get("passage")
    if not isinstance(passage, Mapping):
        raise RuntimeError("config passage section is missing or is not an object")
    present = [field for field in _LEGACY_POLICY_FIELDS if field in passage]
    if present:
        missing = [field for field in _LEGACY_POLICY_FIELDS if field not in passage]
        if missing:
            raise RuntimeError(
                "legacy passage policy is partial; missing fields: " + ", ".join(missing)
            )
        return passage_policy(dict(config))

    pairing = candidate.get("passage_pairing")
    if not isinstance(pairing, Mapping):
        raise RuntimeError("candidate passage_pairing section is missing or is not an object")
    missing = [field for field in _LEGACY_POLICY_FIELDS if field not in pairing]
    if missing:
        raise RuntimeError(
            "candidate passage_pairing is missing policy fields: " + ", ".join(missing)
        )
    return PassagePolicy(
        enabled=True,
        shadow_only=True,
        minimum_transition_ms=float(pairing["minimum_transition_ms"]),
        maximum_transition_ms=float(pairing["maximum_transition_ms"]),
        maximum_lateral_delta=float(pairing["maximum_lateral_delta"]),
        minimum_confidence=float(pairing["minimum_confidence"]),
        pending_ttl_ms=float(pairing["pending_ttl_ms"]),
    )


def _candidate_runtime(candidate: dict[str, Any], config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cameras = installed_research_cameras()
    scene = Scene()
    calibration = geometry_calibration(cameras, scene)
    policy = _policy_from_candidate(_base_policy_for_candidate(config, candidate), candidate)
    tracker_args = _tracker_args(Path("pipeline/src/smartcampus/person/sfsort.yaml"))
    return {
        "cameras": cameras,
        "scene": scene,
        "calibration": calibration,
        "policy": policy,
        "tracker_args": tracker_args,
    }


def _run_world(
    world: Any,
    *,
    bank: dict[str, dict[str, np.ndarray]],
    candidate: dict[str, Any],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    cameras = runtime["cameras"]
    scene = runtime["scene"]
    calibration = runtime["calibration"]
    local = candidate["local_appearance"]
    pairing = candidate["passage_pairing"]
    appearance_cfg = candidate["appearance_gallery"]
    turnover = candidate["local_turnover_suppression"]
    source_continuity = candidate.get("source_continuity", {})
    physical_entry_gate = candidate.get("physical_entry_gate")
    physical_exit_gate = candidate.get("physical_exit_gate")
    raw_shadow_enabled = bool(source_continuity.get("enabled"))
    stream = generate_crowded_detection_stream(
        world,
        cameras=cameras,
        scene=scene,
        stress_profile=calibrated_observation_stress_v2(),
    )
    result = run_crowded_world(
        world,
        cameras=cameras,
        zones=calibration.zones,
        doorway_lines=None,
        policy=runtime["policy"],
        tracker_args=runtime["tracker_args"],
        detection_stream=stream,
        synthetic_appearance_bank=bank,
        stabilize_local_appearance=True,
        appearance_match_threshold=float(local["match_threshold"]),
        appearance_continuation_threshold=float(local["continuation_threshold"]),
        appearance_minimum_margin=float(local["minimum_margin"]),
        appearance_stitch_window_ms=float(local["stitch_window_ms"]),
        appearance_raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
        appearance_gallery_size=int(local["gallery_size"]),
        appearance_gallery_top_k=int(local["gallery_top_k"]),
        appearance_gallery_novelty_similarity=float(local["gallery_novelty_similarity"]),
        transition_detector=_transition_from_candidate(candidate, fallback_zones=calibration.zones),
        raw_source_transition_detector=(
            _transition_from_candidate(candidate, fallback_zones=calibration.zones)
            if raw_shadow_enabled
            else None
        ),
        raw_shadow_emit_approach=bool(source_continuity.get("emit_approach", True)),
        raw_shadow_emit_emergence=bool(source_continuity.get("emit_emergence")),
        raw_shadow_emergence_use_stable_id=bool(source_continuity.get("emergence_use_stable_id")),
        raw_timing_require_same_lineage_turnover_at_release=bool(
            source_continuity.get("timing_require_same_lineage_turnover_at_release")
        ),
        raw_timing_drop_if_stable_same_endpoint=bool(
            source_continuity.get("timing_drop_if_stable_same_endpoint")
        ),
        raw_source_require_single_active_lifetime=bool(
            source_continuity.get("require_single_active_source_lifetime")
        ),
        raw_source_isolation_history_ms=float(source_continuity.get("source_isolation_history_ms", 0.0)),
        raw_source_proxy_stable_fragments=bool(source_continuity.get("proxy_source_to_stable_fragments")),
        raw_source_proxy_first_fragment_only=bool(source_continuity.get("proxy_first_stable_fragment_only")),
        raw_source_fragment_history_ms=float(
            source_continuity.get(
                "source_fragment_history_ms",
                appearance_cfg.get("source_history_ms", 0.0),
            )
        ),
        raw_source_suppress_stable_while_active=bool(
            source_continuity.get("suppress_stable_source_while_raw_active", True)
        ),
        raw_source_suppress_stable_while_active_even_if_contested=bool(
            source_continuity.get("suppress_stable_source_while_raw_active_even_if_contested", False)
        ),
        passage_appearance_match_threshold=float(pairing["personvit_match_threshold"]),
        passage_appearance_top_k=int(pairing["personvit_top_k"]),
        passage_appearance_weight=float(pairing["appearance_weight"]),
        passage_appearance_gallery_size=1000,
        passage_appearance_novelty_similarity=float(appearance_cfg["novelty_similarity"]),
        passage_decision_delay_ms=float(pairing["decision_delay_ms"]),
        passage_reject_active_source=bool(pairing["reject_active_source"]),
        passage_defer_better_active_arrival=bool(pairing["defer_better_active_arrival"]),
        passage_ignore_same_lineage_active_arrival=bool(
            pairing.get("ignore_same_raw_lineage_active_arrival", False)
        ),
        passage_ignore_preexisting_active_arrival_for_entry=bool(
            pairing.get("ignore_preexisting_active_arrival_for_entry", False)
        ),
        passage_reject_preexisting_arrival_lineage=bool(
            pairing.get("reject_preexisting_arrival_lineage", False)
        ),
        passage_minimum_entry_transition_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("minimum_transition_ms", 0.0))
        ),
        passage_maximum_entry_transition_ms=(
            None
            if physical_entry_gate is None or physical_entry_gate.get("maximum_transition_ms") is None
            else float(physical_entry_gate["maximum_transition_ms"])
        ),
        passage_minimum_exit_transition_ms=float(pairing.get("minimum_exit_transition_ms", 0.0)),
        passage_entry_lineage_pair_dedup_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("lineage_pair_dedup_ms", 0.0))
        ),
        passage_entry_lineage_source_repeat_ms=(
            0.0
            if physical_entry_gate is None
            else float(physical_entry_gate.get("lineage_source_repeat_ms", 0.0))
        ),
        passage_entry_lineage_source_similarity_threshold=(
            None
            if physical_entry_gate is None
            or physical_entry_gate.get("lineage_source_similarity_threshold") is None
            else float(physical_entry_gate["lineage_source_similarity_threshold"])
        ),
        passage_physical_entry_gate_model=(
            None if physical_entry_gate is None else physical_entry_gate["model"]
        ),
        passage_physical_entry_gate_threshold=(
            None if physical_entry_gate is None else float(physical_entry_gate["threshold"])
        ),
        passage_physical_entry_gate_appearance_threshold=(
            None
            if physical_entry_gate is None or physical_entry_gate.get("appearance_threshold") is None
            else float(physical_entry_gate["appearance_threshold"])
        ),
        passage_physical_exit_gate_model=(
            None if physical_exit_gate is None else physical_exit_gate["model"]
        ),
        passage_physical_exit_gate_threshold=(
            None if physical_exit_gate is None else float(physical_exit_gate["threshold"])
        ),
        passage_exit_lineage_overlap_dedup_source_similarity_threshold=(
            None
            if physical_exit_gate is None
            or physical_exit_gate.get("lineage_overlap_dedup_source_similarity_threshold") is None
            else float(physical_exit_gate["lineage_overlap_dedup_source_similarity_threshold"])
        ),
        passage_suppress_recent_local_turnover=bool(turnover["enabled"]),
        passage_turnover_requires_resurrection=bool(turnover["resurrected_local_id_required"]),
        capture_pair_diagnostics=True,
    )
    result["failure_family_stream"] = {
        "digest_sha256": stream["digest_sha256"],
        "max_simultaneous_detections": stream["max_simultaneous_detections"],
        "occlusion_drops": stream["occlusion_drops"],
        "stress_drops": stream["stress_drops"],
    }
    return result



def _track_motion_features(
    observations: list[dict[str, Any]],
    *,
    slot_id: str,
    track_id: int | None,
    endpoint_ms: float,
    raw_track_id: int | None = None,
    before_ms: float,
    after_ms: float,
) -> dict[str, float | int | None]:
    rows = [
        item
        for item in observations
        if item["slot_id"] == slot_id
        and (
            (raw_track_id is not None and int(item.get("raw_track_id", -1)) == int(raw_track_id))
            or (raw_track_id is None and track_id is not None and int(item["track_id"]) == int(track_id))
        )
        and endpoint_ms - before_ms - 1e-9 <= float(item["timestamp_ms"])
        <= endpoint_ms + after_ms + 1e-9
    ]
    rows.sort(key=lambda item: float(item["timestamp_ms"]))
    if not rows:
        return {
            "observation_count": 0,
            "span_ms": None,
            "first_cx": None,
            "first_cy": None,
            "last_cx": None,
            "last_cy": None,
            "median_width": None,
            "median_height": None,
            "endpoint_width": None,
            "endpoint_height": None,
            "endpoint_aspect": None,
            "dx": None,
            "dy": None,
            "dx_over_median_width": None,
            "dy_over_median_height": None,
            "left_step_fraction": None,
            "right_step_fraction": None,
            "up_step_fraction": None,
            "down_step_fraction": None,
        }

    def box_values(item: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
        x1, y1, x2, y2 = (float(value) for value in item["bbox"])
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        return (
            (x1 + x2) / (2.0 * 1920.0),
            (y1 + y2) / (2.0 * 1080.0),
            width / 1920.0,
            height / 1080.0,
            width / height,
            float(item["timestamp_ms"]),
        )

    values = [box_values(item) for item in rows]
    widths = np.asarray([item[2] for item in values], dtype=np.float64)
    heights = np.asarray([item[3] for item in values], dtype=np.float64)
    dx_steps = np.diff(np.asarray([item[0] for item in values], dtype=np.float64))
    dy_steps = np.diff(np.asarray([item[1] for item in values], dtype=np.float64))
    first = values[0]
    last = values[-1]
    median_width = float(np.median(widths))
    median_height = float(np.median(heights))
    dx = float(last[0] - first[0])
    dy = float(last[1] - first[1])
    return {
        "observation_count": len(rows),
        "span_ms": float(last[5] - first[5]),
        "first_cx": first[0],
        "first_cy": first[1],
        "last_cx": last[0],
        "last_cy": last[1],
        "median_width": median_width,
        "median_height": median_height,
        "endpoint_width": last[2],
        "endpoint_height": last[3],
        "endpoint_aspect": last[4],
        "dx": dx,
        "dy": dy,
        "dx_over_median_width": dx / max(median_width, 1e-9),
        "dy_over_median_height": dy / max(median_height, 1e-9),
        "left_step_fraction": 0.0 if not len(dx_steps) else float(np.mean(dx_steps < 0.0)),
        "right_step_fraction": 0.0 if not len(dx_steps) else float(np.mean(dx_steps > 0.0)),
        "up_step_fraction": 0.0 if not len(dy_steps) else float(np.mean(dy_steps < 0.0)),
        "down_step_fraction": 0.0 if not len(dy_steps) else float(np.mean(dy_steps > 0.0)),
    }


def _pair_training_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn causal pair attempts into observable features plus scorer-only labels."""

    truth = list(result["truth"])
    observations = list(result["observations"])
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in result.get("pair_diagnostics", []):
        approach = item["approach"]
        emerge = item["emerge"]
        key = (
            item["direction"],
            approach["slot_id"],
            int(approach["track_id"]),
            round(float(approach["timestamp_ms"]), 3),
            emerge["slot_id"],
            int(emerge["track_id"]),
            round(float(emerge["timestamp_ms"]), 3),
        )
        if key in seen:
            continue
        seen.add(key)
        source_actor = item.get("scorer_approach_actor_id")
        arrival_actor = item.get("scorer_emerge_actor_id")
        same_actor = bool(source_actor is not None and source_actor == arrival_actor)
        corresponding_truth = [
            event
            for event in truth
            if same_actor
            and event["actor_id"] == source_actor
            and event["direction"] == item["direction"]
            and float(approach["timestamp_ms"]) - 1500.0
            <= float(event["timestamp_ms"])
            <= float(emerge["timestamp_ms"]) + 1500.0
        ]
        label = int(bool(corresponding_truth))
        source_motion = _track_motion_features(
            observations,
            slot_id=approach["slot_id"],
            track_id=int(approach["track_id"]),
            endpoint_ms=float(approach["timestamp_ms"]),
            before_ms=600.0,
            after_ms=0.0,
        )
        source_raw_motion = _track_motion_features(
            observations,
            slot_id=approach["slot_id"],
            track_id=None,
            raw_track_id=(
                None if item.get("approach_lineage") is None else int(item["approach_lineage"])
            ),
            endpoint_ms=float(approach["timestamp_ms"]),
            before_ms=600.0,
            after_ms=0.0,
        )
        arrival_motion = _track_motion_features(
            observations,
            slot_id=emerge["slot_id"],
            track_id=int(emerge["track_id"]),
            endpoint_ms=float(emerge["timestamp_ms"]),
            before_ms=0.0,
            after_ms=400.0,
        )
        competitors = list(item.get("competitors") or [])
        competitor_max = max(
            (float(candidate["appearance_score"]) for candidate in competitors),
            default=None,
        )
        appearance_score = item.get("appearance_score")
        rows.append(
            {
                "world_id": result["world"]["world_id"],
                "pattern": result["world"]["pattern"],
                "label": label,
                "scorer_source_actor_id": source_actor,
                "scorer_arrival_actor_id": arrival_actor,
                "scorer_truth_occurrences": [event["occurrence"] for event in corresponding_truth],
                "direction": item["direction"],
                "candidate_reason": item["reason"],
                "appearance_score": appearance_score,
                "gap_ms": float(item["gap_ms"]),
                "base_cost": item.get("base_cost"),
                "source_confidence": float(approach["confidence"]),
                "arrival_confidence": float(emerge["confidence"]),
                "source_gallery_size": int(item["approach_gallery_size"]),
                "arrival_gallery_size": int(item["emerge_gallery_size"]),
                "active_source": bool(item["active_source"]),
                "competitor_count": len(competitors),
                "competitor_max_appearance": competitor_max,
                "appearance_margin_to_competitor": (
                    None
                    if appearance_score is None or competitor_max is None
                    else float(appearance_score) - competitor_max
                ),
                **{f"source_{key}": value for key, value in source_motion.items()},
                **{f"source_raw_{key}": value for key, value in source_raw_motion.items()},
                **{f"arrival_{key}": value for key, value in arrival_motion.items()},
            }
        )
    return rows


def evaluate(
    *,
    candidate_path: Path,
    config_path: Path,
    appearance_path: Path,
    count_per_pattern: int,
    split: str,
    identity_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    candidate = json.loads(candidate_path.read_text(encoding="utf-8-sig"))
    if not candidate.get("do_not_tune_on_transfer"):
        raise RuntimeError("candidate must be frozen before failure-family scoring")
    appearance = _normalized_embeddings(appearance_path)
    worlds = generate_archive_failure_family_worlds(count_per_pattern, split=split)
    negative_pairs = _select_negative_pairs(
        appearance, count_per_pattern, identity_indices=identity_indices
    )
    return_ids = _select_return_identities(
        appearance, count_per_pattern, identity_indices=identity_indices
    )
    runtime = _candidate_runtime(candidate, config_path)

    assignments: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    negative_index = 0
    return_index = 0
    for world in worlds:
        if world.pattern == "edge_linger_pair_negative":
            inside_id, outside_id, score = negative_pairs[negative_index]
            negative_index += 1
            inside_actor, outside_actor = world.actors
            bank = {
                inside_actor.actor_id: {
                    "outside": appearance[inside_id, 0],
                    "inside": appearance[inside_id, 1],
                },
                outside_actor.actor_id: {
                    "outside": appearance[outside_id, 0],
                    "inside": appearance[outside_id, 1],
                },
            }
            assignments[world.world_id] = {
                "pattern": world.pattern,
                "inside_identity_index": inside_id,
                "outside_identity_index": outside_id,
                "source_inside_to_arrival_outside_top5_similarity": score,
                "same_physical_actor": False,
            }
        else:
            identity_id, score = return_ids[return_index]
            return_index += 1
            actor = world.actors[0]
            bank = {
                actor.actor_id: {
                    "outside": appearance[identity_id, 0],
                    "inside": appearance[identity_id, 1],
                }
            }
            assignments[world.world_id] = {
                "pattern": world.pattern,
                "identity_index": identity_id,
                "same_identity_cross_camera_top5_similarity": score,
                "same_physical_actor": True,
            }
        results.append(_run_world(world, bank=bank, candidate=candidate, runtime=runtime))

    training_rows = [row for result in results for row in _pair_training_rows(result)]
    score = score_crowded_results(results)
    predictions = int(score["matched_events"]) + int(score["false_events"])
    false_upper = None if predictions == 0 else _wilson_upper(int(score["false_events"]), predictions)
    compact = {key: value for key, value in score.items() if key != "world_scores"}
    compact["false_event_wilson_upper95"] = false_upper
    return {
        "schema_version": 1,
        "purpose": "development-only varied reconstruction of real archive passage failure mechanisms",
        "candidate": {
            "path": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "candidate_id": candidate["candidate_id"],
        },
        "appearance_source": {
            "path": str(appearance_path),
            "sha256": _sha256(appearance_path),
            "identity_count": int(len(appearance)),
            "kind": "measured PersonViT iLIDS sequences",
        },
        "split": split,
        "count_per_pattern": count_per_pattern,
        "identity_indices": None if identity_indices is None else [int(value) for value in identity_indices],
        "score": compact,
        "by_direction": {
            "entry": _direction_slice(score, "entry"),
            "exit": _direction_slice(score, "exit"),
        },
        "appearance_assignments": assignments,
        "pair_training_table": training_rows,
        "pair_training_summary": {
            "rows": len(training_rows),
            "positive_rows": sum(int(row["label"]) for row in training_rows),
            "negative_rows": sum(1 - int(row["label"]) for row in training_rows),
            "feature_contract": "all non-scorer fields are causal research-observable inputs; scorer_* fields and label are training truth only",
        },
        "world_scores": score["world_scores"],
        "world_results": results,
        "fidelity_limits": [
            "Development evidence only; archive clips define failure mechanisms, not synthetic truth labels.",
            "Boxes come from the articulated-body simulator plus calibrated observation stress, not YOLO replay.",
            "Distinct-person negative appearance pairs are deliberately selected near the passage PersonViT threshold.",
            "Out-and-back worlds use one physical actor with two occurrence-aware truth events.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--appearance",
        type=Path,
        default=Path("output/experiments/passage_research/personvit_ilids_5frame_embeddings.npz"),
    )
    parser.add_argument("--count-per-pattern", type=int, default=24)
    parser.add_argument("--split", default="archive_failure_family_dev_v1")
    parser.add_argument("--identity-start", type=int)
    parser.add_argument("--identity-stop-exclusive", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identity_indices = None
    if args.identity_start is not None or args.identity_stop_exclusive is not None:
        if args.identity_start is None or args.identity_stop_exclusive is None:
            parser.error("--identity-start and --identity-stop-exclusive must be provided together")
        identity_indices = range(args.identity_start, args.identity_stop_exclusive)
    report = evaluate(
        candidate_path=args.candidate,
        config_path=args.config,
        appearance_path=args.appearance,
        count_per_pattern=args.count_per_pattern,
        split=args.split,
        identity_indices=identity_indices,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"score": report["score"], "by_direction": report["by_direction"]}, indent=2))


if __name__ == "__main__":
    main()
