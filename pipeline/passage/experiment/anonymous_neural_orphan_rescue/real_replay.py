"""Evaluate one frozen synthetic-selected orphan rule on reviewed real traces.

This is diagnostic replay only. It uses the installed Passage scorer and its
source-bound capture clock, requires exact P065 baseline parity, and never
uses review labels to select a score threshold or event proposal.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.benchmark.installed_benchmark import (
    _aggregate_session_metrics,
    _read_suite,
    _validate_session,
)
from pipeline.passage.benchmark.installed_evaluation import evaluate_installed_scene_crossing
from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import (
    RESCUE_DELAY_MS,
    orphan_rescues,
)
from pipeline.passage.scene_crossing import (
    DecodedCrossing,
    SceneCrossingDecoder,
    SceneCrossingRuntime,
)
from pipeline.passage.training.runtime_tape import SettledEvent
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path("pipeline/passage")
MODEL = ROOT / "scene_crossing_p065_frozen_direction_heads.pt"
MANIFEST = ROOT / "review/labels/passage_current_real_benchmark.json"
CONTROL = ROOT / "benchmark/output/p065-current-real-benchmark-20261108-retriage.json"
OUT = ROOT / "experiment/anonymous_neural_orphan_rescue/output/v2-reviewed-real.json"
COUNT_FIELDS = ("tp", "fp", "fn", "duplicates", "wrong_direction", "truth_events",
                "emitted_events", "unlabelled_emitted_events", "ambiguous_emitted_events")


def peaks_from_recorded_scores(
    score_trace: Sequence[Mapping[str, Any]],
    *, thresholds: Sequence[Sequence[float]], prominence: float,
) -> tuple[tuple[int, DecodedCrossing], ...]:
    """Mirror the frozen P065 decoder using exactly the replayed score clock."""
    output: list[tuple[int, DecodedCrossing]] = []
    for lane, lane_thresholds in enumerate(thresholds):
        decoder = SceneCrossingDecoder(tuple(lane_thresholds), peak_prominence=prominence)
        suffix = "" if lane == 0 else "_overflow"
        for row in score_trace:
            timestamp = float(row["timestamp_ms"])
            scores = (float(row[f"entry{suffix}_probability"]),
                      float(row[f"exit{suffix}_probability"]))
            output.extend((lane, peak) for peak in decoder.observe_probabilities(timestamp, scores))
    return tuple(output)


def add_frozen_orphans(
    baseline: Sequence[SettledEvent],
    score_trace: Sequence[Mapping[str, Any]],
    runtime: SceneCrossingRuntime,
) -> tuple[SettledEvent, ...]:
    decoded = peaks_from_recorded_scores(
        score_trace, thresholds=runtime.thresholds, prominence=runtime.peak_prominence,
    )
    rescued = orphan_rescues(baseline, decoded, stream_id=runtime.run_id)
    if any(event.emitted_at_ms < event.evidence_timestamps_ms[0] + RESCUE_DELAY_MS
           for event in rescued):
        raise AssertionError("orphan rescue omitted the required causal delay")
    return tuple(sorted((*baseline, *rescued), key=lambda event: (
        event.emitted_at_ms, event.direction, event.evidence_ids,
    )))


def _summary(counts: Counter[str]) -> dict[str, Any]:
    data = {key: counts[key] for key in COUNT_FIELDS}
    tp, fp, fn = data["tp"], data["fp"], data["fn"]
    return {**data,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--control-report", type=Path, default=CONTROL)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--session", action="append", dest="sessions")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve previously evaluated real evidence")
    manifest_sha, rows = _read_suite(args.manifest, max_sessions=4096,
                                    session_ids=args.sessions)
    control = json.loads(args.control_report.read_text(encoding="utf-8"))
    if control["manifest"]["sha256"] != manifest_sha:
        raise ValueError("the reviewed real manifest differs from the frozen P065 control")
    if control["model"]["sha256"] != sha256_file(MODEL):
        raise ValueError("the frozen P065 model differs from the control")
    controls = {row["session_id"]: row for row in control["sessions"]}
    baseline = Counter()
    candidate = Counter()
    outcome_counts = Counter()
    sessions: list[dict[str, Any]] = []
    for row in rows:
        session_id, split, trace_dir, truth_path = _validate_session(
            row, manifest_path=args.manifest, materialize_trace=False,
        )
        control_row = controls.get(session_id)
        if control_row is None:
            raise ValueError(f"session missing from frozen control: {session_id}")
        if sha256_file(truth_path) != control_row["ground_truth_sha256"]:
            raise ValueError(f"reviewed truth bytes changed: {session_id}")
        if control_row["source_tags"] != list(row.get("source_tags") or ()):
            raise ValueError(f"session review selection changed: {session_id}")
        aggregate = _aggregate_session_metrics(row, session_id=session_id)
        if aggregate != control_row["aggregate_metrics"]:
            raise ValueError(f"session aggregation eligibility changed: {session_id}")
        result = evaluate_installed_scene_crossing(
            trace_dir=trace_dir, ground_truth_path=truth_path,
            model_path=MODEL, event_transform=add_frozen_orphans,
        )
        old = result["baseline_metrics"]
        new = result["metrics"]
        if (old["events"] != control_row["event_outcomes"]
                or old["missed_truth_event_ids"] != control_row["missed_truth_event_ids"]):
            raise ValueError(f"P065 baseline event parity failed: {session_id}")
        added = [entry for entry in new["events"]
                 if any(":neural-orphan:" in key for key in entry["evidence_ids"])]
        for entry in added:
            outcome_counts[entry["outcome"]] += 1
        if aggregate:
            for key in COUNT_FIELDS:
                baseline[key] += int(old[key])
                candidate[key] += int(new[key])
        sessions.append({
            "session_id": session_id, "split": split,
            "aggregate_metrics": aggregate,
            "baseline": {key: old[key] for key in COUNT_FIELDS},
            "candidate": {key: new[key] for key in COUNT_FIELDS},
            "added_outcomes": added,
            "trace_report_sha256": result["bindings"]["replay_report"]["sha256"],
            "truth_sha256": result["bindings"]["ground_truth"]["sha256"],
            "evidence_scope": result["evidence_scope"],
        })
        if len(sessions) % 20 == 0 or len(sessions) == len(rows):
            print(json.dumps({"phase": "real_replay_progress", "completed": len(sessions),
                              "total": len(rows), "baseline": _summary(baseline),
                              "candidate": _summary(candidate),
                              "added_outcomes": dict(outcome_counts)}), flush=True)
    report = {
        "schema_version": 1,
        "kind": "passage_anonymous_orphan_v2_reviewed_real_diagnostic",
        "purpose": "Previously reviewed real sessions; not fresh prediction-blind headline evidence",
        "data_origin": "source_bound_reviewed_real_diagnostic_only",
        "selection": "Frozen on independent synthetic worlds before opening any reviewed real replay",
        "manifest": {"path": str(args.manifest), "sha256": manifest_sha},
        "p065_control": {"path": str(args.control_report),
                         "sha256": sha256_file(args.control_report)},
        "model_sha256": sha256_file(MODEL),
        "candidate_source_sha256": sha256_file(
            ROOT / "experiment/anonymous_neural_orphan_rescue/run.py"),
        "adapter_source_sha256": sha256_file(Path(__file__)),
        "baseline_parity_pass": True,
        "aggregate_sessions": sum(s["aggregate_metrics"] for s in sessions),
        "baseline": _summary(baseline), "candidate": _summary(candidate),
        "added_event_outcomes": dict(outcome_counts),
        "sessions": sessions,
        "production_action": "none_P065_retained",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "real_replay_result", "report": str(args.output),
                      "aggregate_sessions": report["aggregate_sessions"],
                      "baseline": report["baseline"], "candidate": report["candidate"],
                      "added_event_outcomes": report["added_event_outcomes"]}), flush=True)


if __name__ == "__main__":
    main()
