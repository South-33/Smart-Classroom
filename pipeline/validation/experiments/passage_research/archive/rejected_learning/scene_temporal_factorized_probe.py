"""Factorized pre-endpoint passage screen.

This probe reuses the frozen geometry-only V1 event checkpoints.  The learned
model decides only passage existence, direction, and approximate time.  It no
longer owns cross-camera identity.  Source/arrival tracklets are linked after
the event using the existing V30/V32 PersonViT gallery score (0.5, top-5) and
one-to-one assignment.

No model is retrained and no threshold is swept here.  The purpose is to test
whether the useful scene-history signal can be kept while removing the unsafe
learned pointer mechanism.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (
    SceneTemporalPassage,
    build_world_snapshots,
    collate_snapshots,
    decode_event_hypotheses_batch,
    decode_passage_hypotheses_batch,
    deduplicate_event_hypotheses,
    deduplicate_passage_hypotheses,
    deduplicate_predictions,
    move_batch,
    pair_event_hypotheses,
    pair_passage_hypotheses_directionless,
    score_world_predictions,
    summarize_world_scores,
    truth_observability,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage_probe import (
    HOLDOUT_APPEARANCE,
    HOLDOUT_SEED,
    HOLDOUT_SPLIT,
    HOLDOUT_WORLDS,
    _assert_paired_worlds,
    _compact_runtime_provenance,
    _recovered_reference_misses,
    _reference_summary,
    _runtime_report,
    _sha256,
)


ROOT = Path(__file__).resolve().parents[4]
V1_DIR = ROOT / "output/experiments/passage_research/scene_temporal_passage_v1"
OUTPUT_DIR = ROOT / "output/experiments/passage_research/scene_temporal_factorized_v1"
REPORT = OUTPUT_DIR / "paired_screen.json"
PAIRING_MATCH_THRESHOLD = 0.5
PAIRING_TOP_K = 5


def _load_v1(path: Path, device: torch.device) -> SceneTemporalPassage:
    payload = torch.load(path, map_location="cpu")
    model = SceneTemporalPassage(use_appearance=False)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device)
    model.eval()
    return model


def _predict_factorized(
    model: SceneTemporalPassage,
    report: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, int],
    list[list[dict[str, Any]]],
]:
    results = list(report["runtime_results"])
    world_scores: list[dict[str, Any]] = []
    predictions_by_world: list[list[dict[str, Any]]] = []
    observability = []
    counters = {
        "raw_event_hypotheses": 0,
        "event_hypotheses_after_query_refractory": 0,
        "appearance_paired_events": 0,
        "events_after_track_pair_refractory": 0,
    }

    for result in results:
        snapshots = build_world_snapshots(result, training=False)
        raw_events: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(snapshots), 128):
                items = snapshots[start : start + 128]
                batch = move_batch(collate_snapshots(items), device)
                prediction = model(
                    batch["features"],
                    batch["lengths"],
                    batch["roles"],
                    batch["meta"],
                    None,
                )
                decoded = decode_event_hypotheses_batch(prediction, items)
                for offset, hypotheses in enumerate(decoded):
                    snapshot_index = start + offset
                    for hypothesis in hypotheses:
                        raw_events.append({**hypothesis, "_snapshot_index": snapshot_index})

        counters["raw_event_hypotheses"] += len(raw_events)
        event_hypotheses = deduplicate_event_hypotheses(raw_events)
        counters["event_hypotheses_after_query_refractory"] += len(event_hypotheses)

        by_snapshot: dict[int, list[dict[str, Any]]] = {}
        for hypothesis in event_hypotheses:
            snapshot_index = int(hypothesis["_snapshot_index"])
            clean = {key: value for key, value in hypothesis.items() if key != "_snapshot_index"}
            by_snapshot.setdefault(snapshot_index, []).append(clean)

        paired: list[dict[str, Any]] = []
        for snapshot_index, hypotheses in sorted(by_snapshot.items()):
            paired.extend(
                pair_event_hypotheses(
                    snapshots[snapshot_index],
                    hypotheses,
                    match_threshold=PAIRING_MATCH_THRESHOLD,
                    top_k=PAIRING_TOP_K,
                )
            )
        counters["appearance_paired_events"] += len(paired)
        paired = deduplicate_predictions(paired)
        counters["events_after_track_pair_refractory"] += len(paired)

        world_scores.append(score_world_predictions(result, paired))
        predictions_by_world.append(paired)
        observability.extend(truth_observability(result))

    return (
        summarize_world_scores(world_scores, observability),
        world_scores,
        counters,
        predictions_by_world,
    )


def _predict_directionless(
    model: SceneTemporalPassage,
    report: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, int],
    list[list[dict[str, Any]]],
]:
    results = list(report["runtime_results"])
    world_scores: list[dict[str, Any]] = []
    predictions_by_world: list[list[dict[str, Any]]] = []
    observability = []
    counters = {
        "raw_passage_hypotheses": 0,
        "passage_hypotheses_after_query_refractory": 0,
        "appearance_paired_events": 0,
        "events_after_track_pair_refractory": 0,
    }

    for result in results:
        snapshots = build_world_snapshots(result, training=False)
        raw_events: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(snapshots), 128):
                items = snapshots[start : start + 128]
                batch = move_batch(collate_snapshots(items), device)
                prediction = model(
                    batch["features"],
                    batch["lengths"],
                    batch["roles"],
                    batch["meta"],
                    None,
                )
                decoded = decode_passage_hypotheses_batch(prediction, items)
                for offset, hypotheses in enumerate(decoded):
                    snapshot_index = start + offset
                    for hypothesis in hypotheses:
                        raw_events.append({**hypothesis, "_snapshot_index": snapshot_index})

        counters["raw_passage_hypotheses"] += len(raw_events)
        hypotheses = deduplicate_passage_hypotheses(raw_events)
        counters["passage_hypotheses_after_query_refractory"] += len(hypotheses)
        by_snapshot: dict[int, list[dict[str, Any]]] = {}
        for hypothesis in hypotheses:
            snapshot_index = int(hypothesis["_snapshot_index"])
            clean = {key: value for key, value in hypothesis.items() if key != "_snapshot_index"}
            by_snapshot.setdefault(snapshot_index, []).append(clean)

        paired: list[dict[str, Any]] = []
        for snapshot_index, snapshot_hypotheses in sorted(by_snapshot.items()):
            paired.extend(
                pair_passage_hypotheses_directionless(
                    snapshots[snapshot_index],
                    snapshot_hypotheses,
                    match_threshold=PAIRING_MATCH_THRESHOLD,
                    top_k=PAIRING_TOP_K,
                )
            )
        counters["appearance_paired_events"] += len(paired)
        paired = deduplicate_predictions(paired)
        counters["events_after_track_pair_refractory"] += len(paired)
        predictions_by_world.append(paired)
        world_scores.append(score_world_predictions(result, paired))
        observability.extend(truth_observability(result))

    return (
        summarize_world_scores(world_scores, observability),
        world_scores,
        counters,
        predictions_by_world,
    )


def _reference_prediction(event: Mapping[str, Any]) -> dict[str, Any]:
    context = event.get("research_observable_context") or {}
    return {
        "direction": str(event["direction"]),
        "timestamp_ms": float(event["timestamp_ms"]),
        "decision_timestamp_ms": float(
            context.get("confirmation_timestamp_ms", event["timestamp_ms"])
        ),
        "confidence": float(event.get("confidence", 1.0)),
        "source_track_key": (
            str(event["source"]["camera_role"]),
            int(event["source"]["track_id"]),
        ),
        "arrival_track_key": (
            str(event["arrival"]["camera_role"]),
            int(event["arrival"]["track_id"]),
        ),
        "scorer_source_actor_id": event.get("scorer_source_actor_id"),
        "scorer_arrival_actor_id": event.get("scorer_arrival_actor_id"),
        "scorer_actor_id": event.get("scorer_actor_id"),
        "scorer_wrong_actor_pair": bool(event.get("scorer_wrong_actor_pair")),
        "origin": "reference",
    }


def _hybrid_summary(
    report: Mapping[str, Any],
    learner_predictions: list[list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    world_scores: list[dict[str, Any]] = []
    observability = []
    added = 0
    exact_duplicates = 0
    for result, learner in zip(report["runtime_results"], learner_predictions, strict=True):
        reference = [_reference_prediction(event) for event in result.get("events") or ()]
        reference_keys = {
            (
                event["direction"],
                event["source_track_key"],
                event["arrival_track_key"],
            )
            for event in reference
        }
        rescues: list[dict[str, Any]] = []
        for event in learner:
            key = (
                event["direction"],
                event["source_track_key"],
                event["arrival_track_key"],
            )
            if key in reference_keys:
                exact_duplicates += 1
                continue
            rescues.append({**event, "origin": "scene_rescue"})
        added += len(rescues)
        combined = reference + rescues
        world_scores.append(score_world_predictions(result, combined))
        observability.extend(truth_observability(result))
    return (
        summarize_world_scores(world_scores, observability),
        world_scores,
        {"scene_rescues_added": added, "exact_reference_pair_duplicates_suppressed": exact_duplicates},
    )


def _rescue_diagnostics(
    report: Mapping[str, Any],
    world_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    by_world = {str(result["world"]["world_id"]): result for result in report["runtime_results"]}
    matched: list[dict[str, Any]] = []
    false: list[dict[str, Any]] = []
    for world_score in world_scores:
        world_id = str(world_score["world_id"])
        result = by_world[world_id]
        pattern = str(result["world"].get("pattern"))
        for match in world_score["matches"]:
            event = match["event"]
            if event.get("origin") != "scene_rescue":
                continue
            matched.append(
                {
                    "world_id": world_id,
                    "pattern": pattern,
                    "actor_id": event.get("scorer_actor_id"),
                    "direction": event["direction"],
                    "appearance_score": event.get("appearance_score"),
                    "truth_timestamp_ms": match["truth"]["timestamp_ms"],
                    "event_timestamp_ms": event["timestamp_ms"],
                }
            )
        for event in world_score["false_events"]:
            if event.get("origin") != "scene_rescue":
                continue
            actor_id = event.get("scorer_actor_id")
            actor_truths = [
                truth
                for truth in result.get("truth") or ()
                if actor_id is not None and truth.get("actor_id") == actor_id
            ]
            nearest = (
                None
                if not actor_truths
                else min(
                    actor_truths,
                    key=lambda truth: abs(
                        float(truth["timestamp_ms"]) - float(event["timestamp_ms"])
                    ),
                )
            )
            reference_same_actor = [
                reference
                for reference in result.get("events") or ()
                if actor_id is not None and reference.get("scorer_actor_id") == actor_id
            ]
            false.append(
                {
                    "world_id": world_id,
                    "pattern": pattern,
                    "actor_id": actor_id,
                    "direction": event["direction"],
                    "appearance_score": event.get("appearance_score"),
                    "event_timestamp_ms": event["timestamp_ms"],
                    "nearest_truth": (
                        None
                        if nearest is None
                        else {
                            "direction": nearest["direction"],
                            "timestamp_ms": nearest["timestamp_ms"],
                            "delta_ms": float(event["timestamp_ms"])
                            - float(nearest["timestamp_ms"]),
                        }
                    ),
                    "reference_same_actor": [
                        {
                            "direction": reference["direction"],
                            "timestamp_ms": reference["timestamp_ms"],
                            "source_track_id": reference["source"]["track_id"],
                            "arrival_track_id": reference["arrival"]["track_id"],
                        }
                        for reference in reference_same_actor
                    ],
                }
            )
    return {"matched_rescues": matched, "false_rescues": false}


def paired_screen(*, device: str = "cpu") -> dict[str, Any]:
    torch.set_num_threads(min(2, max(1, torch.get_num_threads())))
    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        resolved_device = torch.device("cpu")

    ideal = _runtime_report(
        split=HOLDOUT_SPLIT,
        count=HOLDOUT_WORLDS,
        base_seed=HOLDOUT_SEED,
        appearance=HOLDOUT_APPEARANCE,
        stress="ideal",
        ideal_local_continuity=True,
    )
    degraded = _runtime_report(
        split=HOLDOUT_SPLIT,
        count=HOLDOUT_WORLDS,
        base_seed=HOLDOUT_SEED,
        appearance=HOLDOUT_APPEARANCE,
        stress="calibrated_v2",
        ideal_local_continuity=False,
    )
    _assert_paired_worlds(ideal, degraded)

    ideal_checkpoint = V1_DIR / "ideal_model.pt"
    degraded_checkpoint = V1_DIR / "degraded_model.pt"
    ideal_model = _load_v1(ideal_checkpoint, resolved_device)
    degraded_model = _load_v1(degraded_checkpoint, resolved_device)

    ideal_score, ideal_world_scores, ideal_counts, ideal_predictions = _predict_factorized(
        ideal_model, ideal, device=resolved_device
    )
    degraded_score, degraded_world_scores, degraded_counts, degraded_predictions = _predict_factorized(
        degraded_model, degraded, device=resolved_device
    )
    degraded_recovery = _recovered_reference_misses(degraded, degraded_world_scores)
    ideal_hybrid_score, ideal_hybrid_world_scores, ideal_hybrid_flow = _hybrid_summary(
        ideal, ideal_predictions
    )
    degraded_hybrid_score, degraded_hybrid_world_scores, degraded_hybrid_flow = _hybrid_summary(
        degraded, degraded_predictions
    )
    degraded_hybrid_recovery = _recovered_reference_misses(
        degraded, degraded_hybrid_world_scores
    )

    (
        ideal_directionless_score,
        ideal_directionless_world_scores,
        ideal_directionless_counts,
        ideal_directionless_predictions,
    ) = _predict_directionless(ideal_model, ideal, device=resolved_device)
    (
        degraded_directionless_score,
        degraded_directionless_world_scores,
        degraded_directionless_counts,
        degraded_directionless_predictions,
    ) = _predict_directionless(degraded_model, degraded, device=resolved_device)
    ideal_directionless_hybrid_score, ideal_directionless_hybrid_world_scores, ideal_directionless_hybrid_flow = (
        _hybrid_summary(ideal, ideal_directionless_predictions)
    )
    (
        degraded_directionless_hybrid_score,
        degraded_directionless_hybrid_world_scores,
        degraded_directionless_hybrid_flow,
    ) = _hybrid_summary(degraded, degraded_directionless_predictions)
    degraded_directionless_recovery = _recovered_reference_misses(
        degraded, degraded_directionless_world_scores
    )
    degraded_directionless_hybrid_recovery = _recovered_reference_misses(
        degraded, degraded_directionless_hybrid_world_scores
    )

    criteria = {
        "minimum_degraded_precision": 0.98,
        "minimum_degraded_observable_recall": 0.90,
        "maximum_degraded_wrong_actor_pairs": 0,
        "minimum_recovered_well_observed_reference_misses": 1,
    }
    checks = {
        "degraded_precision": degraded_score["precision"] >= criteria["minimum_degraded_precision"],
        "degraded_observable_recall": degraded_score["observable_recall"]
        >= criteria["minimum_degraded_observable_recall"],
        "degraded_wrong_actor_pairs": degraded_score["wrong_actor_pair_events"]
        <= criteria["maximum_degraded_wrong_actor_pairs"],
        "recovered_well_observed_reference_misses": degraded_recovery["recovered_well_observed"]
        >= criteria["minimum_recovered_well_observed_reference_misses"],
    }
    directionless_hybrid_criteria = {
        "minimum_precision": 0.98,
        "minimum_observable_recall": 0.97,
        "maximum_wrong_actor_pairs": 0,
        "minimum_recovered_well_observed_reference_misses": 1,
    }
    directionless_hybrid_checks = {
        "precision": degraded_directionless_hybrid_score["precision"]
        >= directionless_hybrid_criteria["minimum_precision"],
        "observable_recall": degraded_directionless_hybrid_score["observable_recall"]
        >= directionless_hybrid_criteria["minimum_observable_recall"],
        "wrong_actor_pairs": degraded_directionless_hybrid_score["wrong_actor_pair_events"]
        <= directionless_hybrid_criteria["maximum_wrong_actor_pairs"],
        "recovered_well_observed_reference_misses": degraded_directionless_hybrid_recovery[
            "recovered_well_observed"
        ]
        >= directionless_hybrid_criteria[
            "minimum_recovered_well_observed_reference_misses"
        ],
    }
    report = {
        "schema_version": 1,
        "purpose": "factorized scene-history event detection plus frozen-style explicit tracklet association",
        "decision": "promising_for_scale" if all(checks.values()) else "do_not_scale",
        "criteria": criteria,
        "checks": checks,
        "directionless_hybrid_decision": (
            "promising_for_scale"
            if all(directionless_hybrid_checks.values())
            else "do_not_scale"
        ),
        "directionless_hybrid_criteria": directionless_hybrid_criteria,
        "directionless_hybrid_checks": directionless_hybrid_checks,
        "architecture": {
            "event_model": "unchanged saved scene-temporal V1 geometry-only checkpoint",
            "identity_pairing": {
                "kind": "one-to-one explicit PersonViT tracklet gallery cosine",
                "match_threshold": PAIRING_MATCH_THRESHOLD,
                "top_k": PAIRING_TOP_K,
                "threshold_source": "frozen V30/V32 passage_pairing profile",
            },
            "learned_identity_pointer_used": False,
            "new_tuned_thresholds": False,
        },
        "ideal": {
            "learner": ideal_score,
            "hybrid_reference_plus_rescue": ideal_hybrid_score,
            "hybrid_flow": ideal_hybrid_flow,
            "reference": _reference_summary(ideal),
            "event_flow": ideal_counts,
            "runtime_provenance": _compact_runtime_provenance(ideal),
            "directionless": {
                "learner": ideal_directionless_score,
                "hybrid_reference_plus_rescue": ideal_directionless_hybrid_score,
                "event_flow": ideal_directionless_counts,
                "hybrid_flow": ideal_directionless_hybrid_flow,
            },
        },
        "degraded": {
            "learner": degraded_score,
            "hybrid_reference_plus_rescue": degraded_hybrid_score,
            "hybrid_flow": degraded_hybrid_flow,
            "reference": _reference_summary(degraded),
            "event_flow": degraded_counts,
            "reference_miss_recovery": degraded_recovery,
            "hybrid_reference_miss_recovery": degraded_hybrid_recovery,
            "hybrid_rescue_diagnostics": _rescue_diagnostics(
                degraded, degraded_hybrid_world_scores
            ),
            "runtime_provenance": _compact_runtime_provenance(degraded),
            "directionless": {
                "learner": degraded_directionless_score,
                "hybrid_reference_plus_rescue": degraded_directionless_hybrid_score,
                "event_flow": degraded_directionless_counts,
                "hybrid_flow": degraded_directionless_hybrid_flow,
                "reference_miss_recovery": degraded_directionless_recovery,
                "hybrid_reference_miss_recovery": degraded_directionless_hybrid_recovery,
                "hybrid_rescue_diagnostics": _rescue_diagnostics(
                    degraded, degraded_directionless_hybrid_world_scores
                ),
            },
        },
        "checkpoints": {
            "ideal": {"path": str(ideal_checkpoint.relative_to(ROOT)), "sha256": _sha256(ideal_checkpoint)},
            "degraded": {
                "path": str(degraded_checkpoint.relative_to(ROOT)),
                "sha256": _sha256(degraded_checkpoint),
            },
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = paired_screen()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "checks": result["checks"],
                "ideal": result["ideal"]["learner"],
                "degraded": result["degraded"]["learner"],
                "degraded_hybrid": result["degraded"]["hybrid_reference_plus_rescue"],
                "directionless_hybrid_decision": result["directionless_hybrid_decision"],
                "degraded_directionless": result["degraded"]["directionless"]["learner"],
                "degraded_directionless_hybrid": result["degraded"]["directionless"][
                    "hybrid_reference_plus_rescue"
                ],
                "degraded_directionless_hybrid_recovery": result["degraded"]["directionless"][
                    "hybrid_reference_miss_recovery"
                ],
                "degraded_reference_miss_recovery": result["degraded"]["reference_miss_recovery"],
                "degraded_hybrid_reference_miss_recovery": result["degraded"]["hybrid_reference_miss_recovery"],
                "event_flow": result["degraded"]["event_flow"],
                "output": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        )
    )
