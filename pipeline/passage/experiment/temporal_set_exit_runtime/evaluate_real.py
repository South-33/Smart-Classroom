"""One-shot reviewed-real comparison for the frozen V57 history-set candidate.

The candidate, manifest, thresholds, runtime semantics, and decision rule are
all frozen before this helper may score reviewed-real labels.  A passing result
authorizes only fresh candidate-blind review confirmation; it never changes the
production P065 checkpoint by itself.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.installed_benchmark import (
    benchmark_installed_scene_crossing_suite,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
RUNTIME_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-runtime-freeze-20261106.json"
REAL_PROTOCOL = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-real-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-real-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-real-run-state-20261106.json"

REAL_ACCEPTANCE = {
    "tp_gain_min": 2,
    "fn_reduction_min": 2,
    "fp_increase_max": 0,
    "duplicate_increase_max": 0,
    "wrong_direction_increase_max": 0,
    "precision_regression_max": 0.0,
    "recall_gain_min": 1e-9,
}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _runtime_freeze() -> dict[str, Any]:
    if not RUNTIME_FREEZE.is_file():
        raise FileNotFoundError(RUNTIME_FREEZE)
    frozen = json.loads(RUNTIME_FREEZE.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen_before_first_reviewed_real_replay":
        raise RuntimeError("runtime candidate was not frozen before reviewed real")
    if frozen.get("reviewed_real_used") is not False:
        raise RuntimeError("runtime freeze says reviewed real was already used")
    candidate = ROOT / frozen["candidate"]["path"]
    source = ROOT / frozen["source_p065"]["path"]
    manifest = ROOT / frozen["reviewed_real_manifest"]["path"]
    checks = (
        (candidate, frozen["candidate"]["sha256"], "candidate"),
        (source, frozen["source_p065"]["sha256"], "P065 source"),
        (manifest, frozen["reviewed_real_manifest"]["sha256"], "reviewed-real manifest"),
    )
    for path, expected, label in checks:
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"{label} changed after runtime freeze")
    if frozen.get("owner_sources") != source_bindings(scored_runtime_only=True):
        raise RuntimeError("scored runtime owners changed after V57 runtime freeze")
    return frozen


def freeze() -> dict[str, Any]:
    if REAL_PROTOCOL.exists() or RESULT.exists() or RUN_STATE.exists():
        raise FileExistsError("real protocol/result state already exists")
    frozen = _runtime_freeze()
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_real_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_first_reviewed_real_scoring",
        "runtime_freeze": {
            "path": str(RUNTIME_FREEZE.relative_to(ROOT)),
            "sha256": sha256_file(RUNTIME_FREEZE),
        },
        "candidate": frozen["candidate"],
        "source_p065": frozen["source_p065"],
        "reviewed_real_manifest": frozen["reviewed_real_manifest"],
        "real_acceptance": REAL_ACCEPTANCE,
        "real_acceptance_origin": (
            "Same one-shot gate used by the prior frozen dense exit challenger: "
            "+2 TP, -2 FN, no FP/duplicate/wrong-direction increase, no precision "
            "regression, and strictly positive recall gain."
        ),
        "selection_policy": (
            "No threshold, epoch, architecture, history lag, preservation weight, "
            "decoder or settlement tuning after reviewed-real scoring."
        ),
        "if_passes": (
            "Keep V57 only for fresh candidate-blind review confirmation; production "
            "remains P065 until that evidence also passes."
        ),
        "if_fails": "Reject V57 and retain production P065; do not retune this candidate on real labels.",
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(REAL_PROTOCOL, payload)
    return payload


def _require_real_protocol() -> tuple[dict[str, Any], dict[str, Any]]:
    frozen = _runtime_freeze()
    if not REAL_PROTOCOL.is_file():
        raise FileNotFoundError("freeze real decision protocol before scoring")
    protocol = json.loads(REAL_PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("real-evaluation helper changed after protocol freeze")
    if protocol.get("runtime_freeze", {}).get("sha256") != sha256_file(RUNTIME_FREEZE):
        raise RuntimeError("runtime freeze changed after real protocol freeze")
    if protocol.get("real_acceptance") != REAL_ACCEPTANCE:
        raise RuntimeError("real acceptance changed after protocol freeze")
    return protocol, frozen


def _acceptance(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = baseline["overall"]
    c = candidate["overall"]
    checks = {
        "tp_gain": int(c["tp"]) >= int(b["tp"]) + int(REAL_ACCEPTANCE["tp_gain_min"]),
        "fn_reduction": int(c["fn"]) <= int(b["fn"]) - int(REAL_ACCEPTANCE["fn_reduction_min"]),
        "fp": int(c["fp"]) <= int(b["fp"]) + int(REAL_ACCEPTANCE["fp_increase_max"]),
        "duplicates": int(c["duplicates"]) <= int(b["duplicates"]) + int(REAL_ACCEPTANCE["duplicate_increase_max"]),
        "wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + int(REAL_ACCEPTANCE["wrong_direction_increase_max"]),
        "precision": float(c["precision_on_reviewed_event_coverage"]) >= float(b["precision_on_reviewed_event_coverage"]) - float(REAL_ACCEPTANCE["precision_regression_max"]),
        "recall": float(c["recall"]) >= float(b["recall"]) + float(REAL_ACCEPTANCE["recall_gain_min"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _session_deltas(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> list[dict[str, Any]]:
    before = {row["session_id"]: row for row in baseline["sessions"]}
    after = {row["session_id"]: row for row in candidate["sessions"]}
    if before.keys() != after.keys():
        raise RuntimeError("baseline and candidate session sets differ")
    rows: list[dict[str, Any]] = []
    keys = ("tp", "fp", "fn", "duplicates", "wrong_direction")
    for session_id in sorted(before):
        b = before[session_id]
        c = after[session_id]
        delta = {
            key: int(c["metrics"][key]) - int(b["metrics"][key])
            for key in keys
        }
        if any(delta.values()):
            rows.append(
                {
                    "session_id": session_id,
                    "split": b["split"],
                    "aggregate_metrics": bool(b["aggregate_metrics"]),
                    "delta": delta,
                    "baseline_missed_truth_event_ids": b["missed_truth_event_ids"],
                    "candidate_missed_truth_event_ids": c["missed_truth_event_ids"],
                }
            )
    return rows


def _compact(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "manifest": report["manifest"],
        "model": report["model"],
        "session_count": int(report["session_count"]),
        "aggregate_session_count": int(report["aggregate_session_count"]),
        "overall": report["overall"],
        "by_split": report["by_split"],
    }


def run() -> dict[str, Any]:
    protocol, frozen = _require_real_protocol()
    if RESULT.exists() or RUN_STATE.exists():
        raise FileExistsError("reviewed-real V57 result/state already exists; one-shot only")
    source = ROOT / frozen["source_p065"]["path"]
    candidate_path = ROOT / frozen["candidate"]["path"]
    manifest = ROOT / frozen["reviewed_real_manifest"]["path"]

    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_temporal_set_exit_decoder_v2_real_run_state",
            "date": "2026-11-06",
            "stage": "reviewed_real_baseline",
            "protocol_sha256": sha256_file(REAL_PROTOCOL),
            "candidate_sha256": sha256_file(candidate_path),
        },
    )
    baseline = benchmark_installed_scene_crossing_suite(
        manifest_path=manifest,
        model_path=source,
        max_sessions=4096,
    )
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_temporal_set_exit_decoder_v2_real_run_state",
            "date": "2026-11-06",
            "stage": "reviewed_real_candidate",
            "protocol_sha256": sha256_file(REAL_PROTOCOL),
            "candidate_sha256": sha256_file(candidate_path),
            "baseline_overall": baseline["overall"],
        },
    )
    candidate = benchmark_installed_scene_crossing_suite(
        manifest_path=manifest,
        model_path=candidate_path,
        max_sessions=4096,
    )
    gate = _acceptance(baseline, candidate)
    decision = (
        "keep_for_fresh_review_confirmation"
        if gate["pass"]
        else "reject_after_one_shot_reviewed_real"
    )
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_real_result",
        "date": "2026-11-06",
        "decision": decision,
        "real_protocol": {
            "path": str(REAL_PROTOCOL.relative_to(ROOT)),
            "sha256": sha256_file(REAL_PROTOCOL),
        },
        "runtime_freeze": protocol["runtime_freeze"],
        "candidate": frozen["candidate"],
        "source_p065": frozen["source_p065"],
        "reviewed_real_baseline": _compact(baseline),
        "reviewed_real_candidate": _compact(candidate),
        "changed_sessions": _session_deltas(baseline, candidate),
        "real_acceptance": gate,
        "reviewed_real_used_once_after_freeze": True,
        "production_action": (
            "none_P065_retained_pending_fresh_review"
            if gate["pass"]
            else "none_P065_retained"
        ),
        "no_real_retuning": True,
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(RESULT, payload)
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_temporal_set_exit_decoder_v2_real_run_state",
            "date": "2026-11-06",
            "stage": "completed",
            "decision": decision,
            "protocol_sha256": sha256_file(REAL_PROTOCOL),
            "candidate_sha256": sha256_file(candidate_path),
        },
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "baseline": result["reviewed_real_baseline"]["overall"],
                "candidate": result["reviewed_real_candidate"]["overall"],
                "real_acceptance": result["real_acceptance"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
