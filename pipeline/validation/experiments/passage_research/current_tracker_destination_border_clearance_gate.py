"""Spent-real diagnostic for raw endpoint occurrence plus border clearance.

The six current-tracker sessions are already-spent development evidence and
helped motivate this rule.  This script therefore measures only whether the
causal implementation reproduces the observed diagnostic improvement.  It is
not qualification and never opens candidate-blind evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[4]
PIPELINE_SRC = ROOT / "pipeline" / "src"
if str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from .current_tracker_body_relation_gate import _read_json, _reviewed_case
from .current_tracker_destination_freshness_gate import (
    _aggregate,
    _frame_sizes_from_trace,
)
from .spent_trace_passage_replay import (
    _sha256,
    archival_truth_for_session,
    score_interval_events,
)
from .trace_harness import (
    _load_trace,
    _policy,
    _production_transition_detector,
    _zones,
    replay_trace,
    replay_trace_with_destination_border_clearance,
)


DEFAULT_CONTROL_RECEIPT = Path(
    "output/experiments/passage_research/_current_tracker_near_jamb_featurev2_spent_v1.json"
)
DEFAULT_BASELINE_RECEIPT = Path(
    "output/experiments/passage_research/_current_tracker_raw_endpoint_pairing_baseline_v1.json"
)
DEFAULT_PLAN = Path(
    "pipeline/validation/experiments/passage_research/frozen/"
    "destination_border_clearance_v1_spent_screen_plan.json"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/"
    "_current_tracker_destination_border_clearance_spent_v1.json"
)
OCCURRENCE_TOLERANCE_MS = 1_500.0


def _verify_plan(
    plan: Mapping[str, Any],
    *,
    baseline_receipt_path: Path,
) -> None:
    evidence = plan.get("evidence_boundary") or {}
    if not isinstance(evidence, Mapping):
        raise ValueError("border-clearance plan has no evidence boundary")
    expected = str(evidence.get("current_tracker_raw_endpoint_baseline_sha256") or "")
    actual = _sha256(baseline_receipt_path)
    if expected != actual:
        raise RuntimeError(
            f"raw endpoint baseline receipt changed after freeze: {actual} != {expected}"
        )
    if bool(evidence.get("prospective_evidence_allowed")):
        raise RuntimeError("frozen plan unexpectedly permits prospective evidence")


def run_gate(
    *,
    plan_path: Path,
    control_receipt_path: Path,
    baseline_receipt_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    plan = _read_json(plan_path)
    _verify_plan(plan, baseline_receipt_path=baseline_receipt_path)
    control = _read_json(control_receipt_path)
    control_cases = list(control.get("cases") or ())
    if not control_cases:
        raise ValueError("control receipt contains no cases")
    config = _read_json(config_path)
    zones = _zones(dict(config))
    policy = _policy(dict(config))

    rows: list[dict[str, Any]] = []
    for control_case in control_cases:
        if not isinstance(control_case, Mapping):
            raise ValueError("control case must be an object")
        case = _reviewed_case(control_case)
        trace_rows = _load_trace(case.trace_path)
        frame_sizes = _frame_sizes_from_trace(trace_rows)
        truth = archival_truth_for_session(case.truth, manifest=case.manifest)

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
        rows.append(
            {
                "session_id": case.session_id,
                "trace_path": str(case.trace_path),
                "trace_sha256": _sha256(case.trace_path),
                "manifest_path": str(case.manifest_path),
                "manifest_sha256": _sha256(case.manifest_path),
                "truth_path": str(case.truth_path),
                "truth_sha256": _sha256(case.truth_path),
                "baseline": {
                    "evidence_count": len(baseline_evidence),
                    "events": baseline_events,
                    "score": score_interval_events(
                        baseline_events,
                        truth,
                        tolerance_ms=OCCURRENCE_TOLERANCE_MS,
                    ),
                },
                "destination_border_clearance": {
                    "evidence_count": len(clearance_evidence),
                    "events": clearance_events,
                    "rejections": list(clearance_rejections),
                    "score": score_interval_events(
                        clearance_events,
                        truth,
                        tolerance_ms=OCCURRENCE_TOLERANCE_MS,
                    ),
                },
            }
        )

    baseline = _aggregate(rows, "baseline")
    clearance = _aggregate(rows, "destination_border_clearance")
    return {
        "schema_version": 1,
        "mode": "current_tracker_destination_border_clearance_spent_screen",
        "qualification_eligible": False,
        "plan_path": str(plan_path),
        "plan_sha256": _sha256(plan_path),
        "control_receipt_path": str(control_receipt_path),
        "control_receipt_sha256": _sha256(control_receipt_path),
        "baseline_receipt_path": str(baseline_receipt_path),
        "baseline_receipt_sha256": _sha256(baseline_receipt_path),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "occurrence_tolerance_ms": OCCURRENCE_TOLERANCE_MS,
        "aggregate": {
            "baseline": baseline,
            "destination_border_clearance": clearance,
            "matched_event_delta": clearance["matched_events"] - baseline["matched_events"],
            "false_event_delta": clearance["false_events"] - baseline["false_events"],
        },
        "cases": rows,
        "limitations": [
            "All six sessions are already-spent development evidence and helped motivate this rule.",
            "This receipt is diagnostic only and cannot qualify a successor.",
            "The screen cannot distinguish a detector false positive from an unmodeled optical cross-camera leak in the zero-truth false-event session.",
            "No PersonViT or cross-camera identity relation participates in the occurrence decision.",
            "No prospective or candidate-blind recording is opened by this script.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--control-receipt", type=Path, default=DEFAULT_CONTROL_RECEIPT)
    parser.add_argument("--baseline-receipt", type=Path, default=DEFAULT_BASELINE_RECEIPT)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_gate(
        plan_path=args.plan,
        control_receipt_path=args.control_receipt,
        baseline_receipt_path=args.baseline_receipt,
        config_path=args.config,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
