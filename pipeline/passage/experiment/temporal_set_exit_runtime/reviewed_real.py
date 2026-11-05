"""One-shot reviewed-real gate for the frozen V57 history-set candidate.

Freeze candidate, manifest, owner sources and acceptance before scoring. The
first completed baseline/candidate comparison is final for this candidate; no
real labels may tune thresholds, weights, architecture or settlement behavior.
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
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
RUNTIME_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-runtime-freeze-20261106.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-reviewed-real-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v2-reviewed-real-result-20261106.json"

ACCEPTANCE = {
    "tp_gain_min": 2,
    "fn_reduction_min": 2,
    "fp_increase_max": 0,
    "duplicate_increase_max": 0,
    "wrong_direction_increase_max": 0,
    "precision_regression_max": 0.0,
    "recall_gain_min": 1e-9,
}

EXPECTED_P065 = {
    "tp": 229,
    "fp": 23,
    "fn": 33,
    "duplicates": 10,
    "wrong_direction": 6,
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
    payload = json.loads(RUNTIME_FREEZE.read_text(encoding="utf-8"))
    if payload.get("status") != "frozen_before_first_reviewed_real_replay":
        raise RuntimeError("V57 runtime candidate is not frozen before reviewed real")
    if payload.get("reviewed_real_used") is not False:
        raise RuntimeError("V57 runtime freeze already reports reviewed-real use")
    return payload


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("reviewed-real freeze/result already exists")
    runtime = _runtime_freeze()
    candidate = ROOT / runtime["candidate"]["path"]
    manifest = ROOT / runtime["reviewed_real_manifest"]["path"]
    if sha256_file(candidate) != runtime["candidate"]["sha256"]:
        raise RuntimeError("V57 candidate bytes changed before reviewed-real freeze")
    if sha256_file(manifest) != runtime["reviewed_real_manifest"]["sha256"]:
        raise RuntimeError("reviewed-real manifest changed before freeze")
    if sha256_file(SOURCE) != runtime["source_p065"]["sha256"]:
        raise RuntimeError("P065 changed before reviewed-real freeze")
    owners = source_bindings(scored_runtime_only=True)
    if owners != runtime["owner_sources"]:
        raise RuntimeError("scored runtime owners changed after V57 runtime freeze")

    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_reviewed_real_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_first_and_only_reviewed_real_comparison",
        "runtime_freeze": {
            "path": str(RUNTIME_FREEZE.relative_to(ROOT)),
            "sha256": sha256_file(RUNTIME_FREEZE),
        },
        "baseline": {"path": str(SOURCE.relative_to(ROOT)), "sha256": sha256_file(SOURCE)},
        "candidate": {"path": str(candidate.relative_to(ROOT)), "sha256": sha256_file(candidate)},
        "manifest": {"path": str(manifest.relative_to(ROOT)), "sha256": sha256_file(manifest)},
        "expected_p065_counts": EXPECTED_P065,
        "acceptance": ACCEPTANCE,
        "comparison_contract": (
            "Score P065 first and require the retained 229 TP / 23 FP / 33 FN / "
            "10 duplicate / 6 wrong-direction baseline. Only then score the frozen V57 "
            "candidate once on the same manifest. No threshold, model, settlement or "
            "manifest changes are allowed after seeing either score."
        ),
        "pass_action": (
            "Keep V57 frozen only for fresh candidate-blind reviewed-session confirmation; "
            "do not promote to production yet."
        ),
        "fail_action": "Reject V57; retain production P065 and do not retune V57 on this result.",
        "owner_sources": owners,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze reviewed-real gate before scoring")
    if RESULT.exists():
        raise RuntimeError("reviewed-real result already exists; comparison is one-shot")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("reviewed-real helper changed after freeze")
    if payload.get("owner_sources") != source_bindings(scored_runtime_only=True):
        raise RuntimeError("scored runtime owners changed after reviewed-real freeze")
    for key in ("baseline", "candidate", "manifest"):
        spec = payload[key]
        if sha256_file(ROOT / spec["path"]) != spec["sha256"]:
            raise RuntimeError(f"reviewed-real frozen {key} changed")
    if sha256_file(RUNTIME_FREEZE) != payload["runtime_freeze"]["sha256"]:
        raise RuntimeError("runtime freeze changed after reviewed-real freeze")
    return payload


def _summary(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "manifest": report["manifest"],
        "model": report["model"],
        "session_count": int(report["session_count"]),
        "aggregate_session_count": int(report["aggregate_session_count"]),
        "overall": dict(report["overall"]),
        "by_split": dict(report["by_split"]),
        "sessions": [
            {
                "session_id": row["session_id"],
                "split": row["split"],
                "aggregate_metrics": bool(row["aggregate_metrics"]),
                "metrics": dict(row["metrics"]),
                "missed_truth_event_ids": list(row.get("missed_truth_event_ids") or []),
            }
            for row in report["sessions"]
        ],
        "failures": list(report["failures"]),
    }


def _acceptance(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = baseline["overall"]
    c = candidate["overall"]
    checks = {
        "tp_gain": int(c["tp"]) >= int(b["tp"]) + int(ACCEPTANCE["tp_gain_min"]),
        "fn_reduction": int(c["fn"]) <= int(b["fn"]) - int(ACCEPTANCE["fn_reduction_min"]),
        "fp_nonincrease": int(c["fp"]) <= int(b["fp"]) + int(ACCEPTANCE["fp_increase_max"]),
        "duplicates_nonincrease": int(c["duplicates"]) <= int(b["duplicates"]) + int(ACCEPTANCE["duplicate_increase_max"]),
        "wrong_direction_nonincrease": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + int(ACCEPTANCE["wrong_direction_increase_max"]),
        "precision_nonregression": float(c["precision_on_reviewed_event_coverage"]) >= float(b["precision_on_reviewed_event_coverage"]) - float(ACCEPTANCE["precision_regression_max"]),
        "recall_gain": float(c["recall"]) >= float(b["recall"]) + float(ACCEPTANCE["recall_gain_min"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    baseline_path = ROOT / frozen["baseline"]["path"]
    candidate_path = ROOT / frozen["candidate"]["path"]
    manifest_path = ROOT / frozen["manifest"]["path"]

    baseline = benchmark_installed_scene_crossing_suite(
        manifest_path=manifest_path,
        model_path=baseline_path,
        max_sessions=4096,
    )
    for key, expected in EXPECTED_P065.items():
        actual = int(baseline["overall"][key])
        if actual != int(expected):
            raise RuntimeError(
                f"P065 reviewed-real baseline drifted at {key}: {actual} != {expected}; "
                "candidate remains unscored"
            )

    candidate = benchmark_installed_scene_crossing_suite(
        manifest_path=manifest_path,
        model_path=candidate_path,
        max_sessions=4096,
    )
    gate = _acceptance(baseline, candidate)
    decision = (
        "keep_for_fresh_candidate_blind_review_confirmation"
        if gate["pass"]
        else "reject_after_one_shot_reviewed_real"
    )
    result = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v2_reviewed_real_result",
        "date": "2026-11-06",
        "decision": decision,
        "freeze": {"path": str(FREEZE.relative_to(ROOT)), "sha256": sha256_file(FREEZE)},
        "baseline": _summary(baseline),
        "candidate": _summary(candidate),
        "acceptance": gate,
        "reviewed_real_used_once": True,
        "no_real_tuning_permitted": True,
        "production_action": (
            "none_P065_retained_pending_fresh_review"
            if gate["pass"]
            else "none_P065_retained"
        ),
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(RESULT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
