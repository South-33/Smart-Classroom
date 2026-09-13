"""Ask whether the learned scene proposer can be deleted entirely.

The candidate here has no learned passage model.  It emits a camera transfer
only when two appearance-matched camera-local tracklets form a completed,
non-overlapping handoff inside the already-frozen V30 2.6 second transition
window.  Direction is just temporal camera order.

The probe reuses the exact cached scaled holdouts from
``scene_passage_proposal_scale.py``.  No threshold is fitted here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_passage_proposal_scale import (
    HOLDOUT_SUITES,
    REPORT as NEURAL_SCALE_REPORT,
    _runtime,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_factorized_probe import (
    PAIRING_MATCH_THRESHOLD,
    PAIRING_TOP_K,
    _hybrid_summary,
    _recovered_reference_misses,
    _reference_summary,
    _rescue_diagnostics,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.scene_temporal_passage import (
    build_world_snapshots,
    explicit_tracklet_transfers,
    score_world_predictions,
    summarize_world_scores,
    truth_observability,
)


ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = ROOT / "output/experiments/passage_research/explicit_tracklet_transfer_v1"
REPORT = OUTPUT_DIR / "probe.json"
MAXIMUM_TRANSITION_MS = 2_600.0


def _predict(report: Mapping[str, Any]) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    world_scores: list[dict[str, Any]] = []
    predictions_by_world: list[list[dict[str, Any]]] = []
    observability = []
    for result in report["runtime_results"]:
        consumed: set[tuple[str, tuple[str, int], tuple[str, int]]] = set()
        emitted: list[dict[str, Any]] = []
        for snapshot in build_world_snapshots(result, training=False):
            for event in explicit_tracklet_transfers(
                snapshot,
                match_threshold=PAIRING_MATCH_THRESHOLD,
                top_k=PAIRING_TOP_K,
                maximum_transition_ms=MAXIMUM_TRANSITION_MS,
            ):
                key = (
                    str(event["direction"]),
                    tuple(event["source_track_key"]),
                    tuple(event["arrival_track_key"]),
                )
                if key in consumed:
                    continue
                consumed.add(key)
                emitted.append(event)
        predictions_by_world.append(emitted)
        world_scores.append(score_world_predictions(result, emitted))
        observability.extend(truth_observability(result))
    return summarize_world_scores(world_scores, observability), predictions_by_world


def main() -> None:
    neural = json.loads(NEURAL_SCALE_REPORT.read_text(encoding="utf-8"))
    neural_by_name = {item["name"]: item for item in neural["holdout_suites"]}
    suites: list[dict[str, Any]] = []
    for spec in HOLDOUT_SUITES:
        name = str(spec["name"])
        print(f"evaluating explicit transfer on {name}", flush=True)
        runtime = _runtime(spec, training=False)
        standalone, predictions = _predict(runtime)
        hybrid, hybrid_world_scores, flow = _hybrid_summary(runtime, predictions)
        recovery = _recovered_reference_misses(runtime, hybrid_world_scores)
        reference = _reference_summary(runtime)
        suites.append(
            {
                "name": name,
                "worlds": int(spec["count"]),
                "reference": reference,
                "standalone": standalone,
                "hybrid": hybrid,
                "hybrid_reference_miss_recovery": recovery,
                "incremental_false_events": int(hybrid["false_events"])
                - int(reference["false_events"]),
                "flow": flow,
                "rescue_diagnostics": _rescue_diagnostics(runtime, hybrid_world_scores),
                "neural_hybrid": neural_by_name[name]["hybrid"],
                "neural_recovery": neural_by_name[name]["hybrid_reference_miss_recovery"],
            }
        )

    by_name = {item["name"]: item for item in suites}
    crowded = by_name["fresh_crowded_geometry"]
    slow = by_name["fresh_slow_geometry"]
    negative = by_name["fresh_reverse_edge_negative"]
    neural_crowded_recovery = int(crowded["neural_recovery"]["recovered"])
    checks = {
        "no_incremental_false_crowded": crowded["incremental_false_events"] <= 0,
        "no_incremental_false_slow": slow["incremental_false_events"] <= 0,
        "no_incremental_false_negative": negative["incremental_false_events"] <= 0,
        "matches_neural_crowded_recovery": int(
            crowded["hybrid_reference_miss_recovery"]["recovered"]
        )
        >= neural_crowded_recovery,
        "zero_explicit_wrong_actor_pairs_crowded": int(crowded["standalone"]["wrong_actor_pair_events"])
        == 0,
    }
    decision = "delete_neural_rescue" if all(checks.values()) else "neural_gate_has_value"
    report = {
        "schema_version": 1,
        "purpose": "test whether explicit completed tracklet transfer makes the learned passage proposer unnecessary",
        "decision": decision,
        "checks": checks,
        "architecture": {
            "learned_components": 0,
            "identity": "frozen PersonViT top-5 gallery cosine",
            "appearance_threshold": PAIRING_MATCH_THRESHOLD,
            "maximum_transition_ms": MAXIMUM_TRANSITION_MS,
            "direction": "camera order of non-overlapping matched tracklets",
            "occurrence": "each source/arrival track pair is consumed after first causal emission",
            "new_numeric_thresholds": False,
        },
        "suites": suites,
        "neural_scale_report": str(NEURAL_SCALE_REPORT.relative_to(ROOT)),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": decision,
                "checks": checks,
                "suites": [
                    {
                        "name": item["name"],
                        "reference": item["reference"],
                        "explicit_hybrid": item["hybrid"],
                        "incremental_false_events": item["incremental_false_events"],
                        "recovery": item["hybrid_reference_miss_recovery"],
                        "neural_hybrid": item["neural_hybrid"],
                        "neural_recovery": item["neural_recovery"],
                    }
                    for item in suites
                ],
                "output": str(REPORT.relative_to(ROOT)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
