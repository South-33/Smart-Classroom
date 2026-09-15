"""Falsify destination border clearance on the exact spent V31 corpus.

This reuses the digest-verified historical V31 detection reconstruction from
the destination-continuity screen.  The historical detections are retracked by
the current SFSORT, stripped back to the production tracker boundary, and then
replayed through the raw endpoint baseline and the frozen border-clearance rule.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[4]
PIPELINE_SRC = ROOT / "pipeline" / "src"
for IMPORT_ROOT in (ROOT, PIPELINE_SRC):
    if str(IMPORT_ROOT) not in sys.path:
        sys.path.insert(0, str(IMPORT_ROOT))

from . import crowded_harness as crowded
from .crowded_harness import (
    _event_payload,
    _tracker_args,
    generate_crowded_detection_stream,
    generate_crowded_worlds,
    installed_research_cameras,
    run_crowded_world,
    score_crowded_results_anonymous_physical_interval,
)
from .destination_continuity_freshness_v31_safety import (
    DEFAULT_FROZEN_V31_RESULT,
    DEFAULT_TRACKER,
    DEFAULT_V31_REJECTION,
    HISTORICAL_PHYSICAL_HARNESS_BLOB,
    _install_historical_detection_projection,
    _read_json,
    _score_summary,
    tracker_observations_to_trace_rows,
)
from .physical_harness import Scene, calibrated_observation_stress_v2
from .spent_trace_passage_replay import _sha256
from .trace_harness import (
    _policy,
    _production_transition_detector,
    _zones,
    replay_trace,
    replay_trace_with_destination_border_clearance,
)


DEFAULT_PLAN = Path(
    "pipeline/validation/experiments/passage_research/frozen/"
    "destination_border_clearance_v1_spent_screen_plan.json"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/"
    "_destination_border_clearance_v31_spent_safety_v1.json"
)


def _anonymous_result(*, world: Any, truth: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "world": dataclasses.asdict(world),
        "truth": truth,
        "events": events,
    }


def _verify_plan(
    plan: Mapping[str, Any],
    *,
    frozen_result_path: Path,
    rejection_path: Path,
) -> None:
    evidence = plan.get("evidence_boundary") or {}
    if not isinstance(evidence, Mapping):
        raise ValueError("border-clearance plan has no evidence boundary")
    checks = (
        ("frozen_v31_result_sha256", frozen_result_path),
        ("v31_rejection_sha256", rejection_path),
    )
    for key, path in checks:
        expected = str(evidence.get(key) or "")
        actual = _sha256(path)
        if expected != actual:
            raise RuntimeError(f"frozen evidence changed after plan freeze: {path}: {actual} != {expected}")
    if str(evidence.get("historical_physical_harness_blob") or "") != HISTORICAL_PHYSICAL_HARNESS_BLOB:
        raise RuntimeError("historical physical-harness blob changed after plan freeze")
    if bool(evidence.get("prospective_evidence_allowed")):
        raise RuntimeError("frozen plan unexpectedly permits prospective evidence")


def run_screen(
    *,
    plan_path: Path,
    frozen_result_path: Path,
    rejection_path: Path,
    config_path: Path,
    tracker_path: Path,
) -> dict[str, Any]:
    plan = _read_json(plan_path)
    _verify_plan(plan, frozen_result_path=frozen_result_path, rejection_path=rejection_path)
    frozen = _read_json(frozen_result_path)
    rejection = _read_json(rejection_path)
    split = frozen.get("split") or {}
    if not isinstance(split, Mapping):
        raise ValueError("frozen V31 receipt has no split object")
    split_name = str(split.get("name") or "")
    count = int(split.get("count") or 0)
    base_seed = int(split.get("base_seed") or 0)
    if not split_name or count <= 0:
        raise ValueError("invalid frozen V31 split")
    if str(frozen.get("observation_stress") or "") != "calibrated_v2":
        raise ValueError("V31 receipt no longer names calibrated_v2 stress")

    _install_historical_detection_projection()
    config = dict(_read_json(config_path))
    zones = _zones(config)
    policy = _policy(config)
    cameras = installed_research_cameras()
    scene = Scene()
    tracker_args = _tracker_args(tracker_path)
    worlds = generate_crowded_worlds(count, split=split_name, base_seed=base_seed)
    frozen_streams = {
        str(row["world_id"]): row
        for row in frozen.get("streams") or ()
        if isinstance(row, Mapping)
    }
    if len(frozen_streams) != count:
        raise ValueError("frozen V31 receipt has incomplete stream census")

    baseline_results: list[dict[str, Any]] = []
    clearance_results: list[dict[str, Any]] = []
    world_rows: list[dict[str, Any]] = []
    digest_matches = 0
    for world in worlds:
        stream = generate_crowded_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=calibrated_observation_stress_v2(),
        )
        expected_stream = frozen_streams.get(world.world_id)
        if expected_stream is None:
            raise RuntimeError(f"missing frozen stream receipt for {world.world_id}")
        expected_digest = str(expected_stream.get("digest_sha256") or "")
        actual_digest = str(stream["digest_sha256"])
        if actual_digest != expected_digest:
            raise RuntimeError(
                f"historical V31 detection digest mismatch for {world.world_id}: "
                f"{actual_digest} != {expected_digest}"
            )
        digest_matches += 1

        tracker_result = run_crowded_world(
            world,
            cameras=cameras,
            zones=zones,
            doorway_lines=None,
            policy=policy,
            tracker_args=tracker_args,
            detection_stream=stream,
            stabilize_local_appearance=False,
            transition_detector=_production_transition_detector(zones),
        )
        trace_rows = tracker_observations_to_trace_rows(
            tracker_result["observations"],
            frame_count=len(stream["frames"]),
            fps=float(stream["fps"]),
            cameras=cameras,
        )
        frame_sizes = {
            role: (int(camera.width), int(camera.height))
            for role, camera in cameras.items()
        }
        _observations, baseline_evidence, baseline_events = replay_trace(
            trace_rows=trace_rows,
            frame_sizes=frame_sizes,
            zones=zones,
            policy=policy,
            transition_detector=_production_transition_detector(zones),
        )
        (
            _clearance_observations,
            clearance_evidence,
            clearance_events,
            clearance_rejections,
        ) = replay_trace_with_destination_border_clearance(
            trace_rows=trace_rows,
            frame_sizes=frame_sizes,
            zones=zones,
            policy=policy,
            transition_detector=_production_transition_detector(zones),
        )
        truth = [_event_payload(item) for item in crowded.truth_for_crowded_world(world)]
        baseline_results.append(_anonymous_result(world=world, truth=truth, events=baseline_events))
        clearance_results.append(_anonymous_result(world=world, truth=truth, events=clearance_events))
        world_rows.append(
            {
                "world_id": world.world_id,
                "pattern": world.pattern,
                "detection_digest_sha256": actual_digest,
                "truth_events": len(truth),
                "tracker_observations": len(tracker_result["observations"]),
                "baseline_evidence": len(baseline_evidence),
                "baseline_events": baseline_events,
                "clearance_evidence": len(clearance_evidence),
                "clearance_events": clearance_events,
                "clearance_rejections": list(clearance_rejections),
            }
        )

    baseline_score = score_crowded_results_anonymous_physical_interval(baseline_results)
    clearance_score = score_crowded_results_anonymous_physical_interval(clearance_results)
    baseline_world_scores = {
        str(row["world_id"]): row for row in baseline_score.get("world_scores") or ()
    }
    clearance_world_scores = {
        str(row["world_id"]): row for row in clearance_score.get("world_scores") or ()
    }
    diagnosed_indices = [
        int(value)
        for value in ((rejection.get("diagnosis") or {}).get("extra_miss_world_indices") or ())
    ]
    diagnosed_worlds: list[dict[str, Any]] = []
    for index in diagnosed_indices:
        world_id = f"{split_name}-{index:04d}"
        baseline_world = baseline_world_scores[world_id]
        clearance_world = clearance_world_scores[world_id]
        diagnosed_worlds.append(
            {
                "world_index": index,
                "world_id": world_id,
                "baseline_matched": len(baseline_world.get("matches") or ()),
                "baseline_missed": len(baseline_world.get("misses") or ()),
                "clearance_matched": len(clearance_world.get("matches") or ()),
                "clearance_missed": len(clearance_world.get("misses") or ()),
            }
        )

    matched_delta = int(clearance_score["matched_events"]) - int(baseline_score["matched_events"])
    false_delta = int(clearance_score["false_events"]) - int(baseline_score["false_events"])
    diagnosed_non_regression = all(
        int(row["clearance_matched"]) >= int(row["baseline_matched"])
        for row in diagnosed_worlds
    )
    passed = matched_delta >= 0 and false_delta <= 0 and diagnosed_non_regression
    return {
        "schema_version": 1,
        "mode": "destination_border_clearance_v31_spent_safety",
        "qualification_eligible": False,
        "passed_safety_screen": passed,
        "plan_path": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "decision_rule_frozen_before_screen": dict(plan.get("frozen_safety_screen") or {}),
        "historical_corpus": {
            "frozen_v31_result_path": str(frozen_result_path),
            "frozen_v31_result_sha256": _sha256(frozen_result_path),
            "v31_rejection_path": str(rejection_path),
            "v31_rejection_sha256": _sha256(rejection_path),
            "split": dict(split),
            "historical_physical_harness_blob": HISTORICAL_PHYSICAL_HARNESS_BLOB,
            "detection_stream_digests_verified": digest_matches,
            "detection_stream_digests_expected": count,
        },
        "aggregate": {
            "baseline": _score_summary(baseline_score),
            "destination_border_clearance": _score_summary(clearance_score),
            "matched_event_delta": matched_delta,
            "false_event_delta": false_delta,
            "diagnosed_v31_close_follower_non_regression": diagnosed_non_regression,
        },
        "v31_diagnosed_failure_worlds": diagnosed_worlds,
        "worlds": world_rows,
        "limitations": [
            "This is already-spent synthetic development evidence, not qualification.",
            "Detection streams are byte-contract equivalent to the frozen V31 corpus; tracking is rerun with current SFSORT because that is the successor boundary.",
            "The historical synthetic camera geometry is materially different from the installed cameras.",
            "The corpus does not model the border-only false observation seen in the strongest real raw-endpoint baseline.",
            "A passed screen is only a safety/non-regression result; it does not qualify border clearance on untouched real evidence.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--frozen-v31-result", type=Path, default=DEFAULT_FROZEN_V31_RESULT)
    parser.add_argument("--v31-rejection", type=Path, default=DEFAULT_V31_REJECTION)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--tracker", type=Path, default=DEFAULT_TRACKER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_screen(
        plan_path=args.plan,
        frozen_result_path=args.frozen_v31_result,
        rejection_path=args.v31_rejection,
        config_path=args.config,
        tracker_path=args.tracker,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "passed_safety_screen": result["passed_safety_screen"],
                "aggregate": result["aggregate"],
                "v31_diagnosed_failure_worlds": result["v31_diagnosed_failure_worlds"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
