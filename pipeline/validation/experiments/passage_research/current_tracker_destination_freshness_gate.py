"""Spent-real screen for appearance-independent occurrence plus destination freshness.

The screen starts from the exact current-tracker traces already opened by the
feature-v2 control.  It compares the frozen production endpoint envelope plus
plain timestamp pairing against one parameter-free semantic guard: an arrival
is incompatible when its bounded ``ContinuityOwner`` token was already alive
before the source approach endpoint.

This is development evidence only.  The six sessions helped motivate the rule,
so a perfect result here cannot qualify a successor and must not open any
prospective/candidate-blind recording.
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
from .spent_trace_passage_replay import (
    _sha256,
    archival_truth_for_session,
    continuity_streams_from_trace_row,
    score_interval_events,
)
from .trace_harness import (
    _load_trace,
    _policy,
    _production_transition_detector,
    _zones,
    replay_trace,
    replay_trace_with_destination_continuity_freshness,
)


DEFAULT_CONTROL_RECEIPT = Path(
    "output/experiments/passage_research/_current_tracker_near_jamb_featurev2_spent_v1.json"
)
DEFAULT_OUTPUT = Path(
    "output/experiments/passage_research/"
    "_current_tracker_destination_continuity_freshness_spent_v1.json"
)
OCCURRENCE_TOLERANCE_MS = 1_500.0


def _frame_sizes_from_trace(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    if not rows:
        raise ValueError("tracker trace is empty")
    _decision_ms, streams = continuity_streams_from_trace_row(rows[0])
    result = {stream.camera_role: stream.frame_size for stream in streams}
    if set(result) != {"inside", "outside"}:
        raise ValueError("tracker trace does not contain inside/outside streams")
    return result


def _score_counts(score: Mapping[str, Any]) -> tuple[int, int, int]:
    return (
        int(score.get("expected_events") or 0),
        int(score.get("matched_events") or 0),
        len(score.get("false_events") or ()),
    )


def _aggregate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    expected = matched = false = 0
    negative_cases = negative_cases_with_zero_events = 0
    for row in rows:
        score = row[key]["score"]
        row_expected, row_matched, row_false = _score_counts(score)
        expected += row_expected
        matched += row_matched
        false += row_false
        if row_expected == 0:
            negative_cases += 1
            negative_cases_with_zero_events += int(row_false == 0)
    precision = matched / max(1, matched + false)
    recall = matched / max(1, expected)
    return {
        "expected_events": expected,
        "matched_events": matched,
        "false_events": false,
        "precision": precision,
        "recall": recall,
        "f1": 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall),
        "negative_cases": negative_cases,
        "negative_cases_with_zero_events": negative_cases_with_zero_events,
    }


def run_gate(
    *,
    control_receipt_path: Path,
    config_path: Path,
) -> dict[str, Any]:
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
            _freshness_observations,
            freshness_evidence,
            freshness_events,
            freshness_rejections,
        ) = replay_trace_with_destination_continuity_freshness(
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
                "destination_continuity_freshness": {
                    "evidence_count": len(freshness_evidence),
                    "events": freshness_events,
                    "rejected_pairs": list(freshness_rejections),
                    "score": score_interval_events(
                        freshness_events,
                        truth,
                        tolerance_ms=OCCURRENCE_TOLERANCE_MS,
                    ),
                },
            }
        )

    baseline = _aggregate(rows, "baseline")
    freshness = _aggregate(rows, "destination_continuity_freshness")
    return {
        "schema_version": 1,
        "mode": "current_tracker_destination_continuity_freshness_spent_screen",
        "qualification_eligible": False,
        "control_receipt_path": str(control_receipt_path),
        "control_receipt_sha256": _sha256(control_receipt_path),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "occurrence_tolerance_ms": OCCURRENCE_TOLERANCE_MS,
        "candidate_semantics": {
            "occurrence_path": (
                "current tracker -> frozen production endpoint envelope -> plain one-to-one "
                "timestamp pairing"
            ),
            "single_veto": (
                "reject an otherwise-compatible arrival only when its bounded destination "
                "ContinuityOwner token predates the source approach endpoint"
            ),
            "continuity_missing_retention_ms": 2_000.0,
            "personvit_occurrence_gate": False,
            "source_lineage_dedup": False,
        },
        "aggregate": {
            "baseline": baseline,
            "destination_continuity_freshness": freshness,
            "matched_event_delta": freshness["matched_events"] - baseline["matched_events"],
            "false_event_delta": freshness["false_events"] - baseline["false_events"],
        },
        "cases": rows,
        "limitations": [
            "All six sessions are already-spent development evidence and helped motivate this rule.",
            "This receipt is a regression/diagnostic screen, not candidate-blind qualification.",
            "The rule still inherits tracker association mistakes while one continuity token remains alive.",
            "Rejected V31 source-lineage dedup is not reintroduced here.",
            "PersonViT is absent from the occurrence decision in this screen.",
            "No prospective/candidate-blind recording is opened by this script.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-receipt", type=Path, default=DEFAULT_CONTROL_RECEIPT)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_gate(
        control_receipt_path=args.control_receipt,
        config_path=args.config,
    )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
