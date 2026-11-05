"""Paired synthetic diagnosis of V57 duplicate echo under stronger detector churn.

The same freshly solved dense sequential physical worlds are observed twice: once
with the installed dense merge/split profile and once with a stronger fixed,
label-independent merge/split profile.  Frozen P065 and rejected V57 are scored
with their exact shared decoder.  This diagnostic selects no model parameter.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, CurriculumWorld, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, initialize_cpu_worker
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
V57 = ROOT / "pipeline/passage/output/tmp/scene-crossing-history-set-v57-20261106.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/history-duplicate-churn-reproduction-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-duplicate-churn-reproduction-v1-result-20261106.json"
P065_SHA = "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3"
V57_SHA = "fac0334fbb154e1d7b0a72fd33151889bd99908ab483c9ec7cca4f0d0e886967"
SEQUENTIAL = frozenset({"dense_sequential_exit", "dense_sequential_turnback", "dense_sequential_no_crossing"})
PROTOCOL = {
    "seed": 2026123011,
    "split": "history-duplicate-churn-v1",
    "dense_crowd": 96,
    "device": "cuda",
    "observer_arms": {
        "current": "curriculum synthetic_dense_merge_split_v1 unchanged",
        "churn": {
            "name": "synthetic_dense_merge_split_echo_stress_v1",
            "duplicate_probability": 0.0,
            "merge_probability": 0.35,
            "duplicate_jitter_fraction": 0.0,
            "merge_min_iou": 0.025,
            "merge_burst_min_frames": 18,
            "merge_burst_max_frames": 72,
        },
    },
}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0, crowded=0, mirrored_crowded=0, reverse_edge_negative=0,
        slow_out_and_back=0, archive_failure_per_pattern=0, dense_crowd=int(PROTOCOL["dense_crowd"]),
    )


def _items() -> tuple[CurriculumWorld, ...]:
    rows = build_curriculum(split=str(PROTOCOL["split"]), counts=_counts(), base_seed=int(PROTOCOL["seed"]))
    selected = tuple(item for item in rows if str(getattr(item.world, "pattern", "")) in SEQUENTIAL)
    by_pattern = {pattern: sum(str(getattr(item.world, "pattern", "")) == pattern for item in selected) for pattern in SEQUENTIAL}
    if by_pattern != {"dense_sequential_exit": 16, "dense_sequential_turnback": 8, "dense_sequential_no_crossing": 8}:
        raise RuntimeError(f"unexpected sequential population: {by_pattern}")
    return selected


def _arm_item(arm: str, item: CurriculumWorld) -> CurriculumWorld:
    if arm == "current":
        return item
    if arm != "churn":
        raise ValueError(arm)
    options = dict(item.observation_options or {})
    options["detector_artifacts"] = dict(PROTOCOL["observer_arms"]["churn"])
    return replace(item, observation_options=options)


def _generate(job):
    arm, item = job
    torch.set_num_threads(1)
    observed = _arm_item(arm, item)
    example = training._example_for_item(observed, supervision_policy=training.DEFAULT_SUPERVISION_POLICY)
    return arm, str(getattr(item.world, "pattern", "")), example


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    c = metrics["confusion"]
    return {
        "tp": int(c["tp"]), "fp": int(c["fp"]), "fn": int(c["fn"]),
        "duplicates": int(metrics["duplicates"]), "wrong_direction": int(metrics["wrong_direction"]),
        "precision": float(metrics["precision"]), "recall": float(metrics["recall"]), "f1": float(metrics["f1"]),
    }


def _evaluate(model, examples: Sequence[training.SceneCrossingExample], patterns: Mapping[str, str], *, thresholds, prominence, device):
    overall = _compact(training.evaluate(model, examples, thresholds=thresholds, peak_prominence=prominence, device=device))
    by_pattern = {}
    for pattern in sorted(SEQUENTIAL):
        selected = [e for e in examples if patterns[e.world_id] == pattern]
        by_pattern[pattern] = {"worlds": len(selected), **_compact(training.evaluate(model, selected, thresholds=thresholds, peak_prominence=prominence, device=device))}
    return {"overall": overall, "by_pattern": by_pattern}


def _delta(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, int]:
    return {key: int(candidate[key]) - int(base[key]) for key in ("tp", "fp", "fn", "duplicates", "wrong_direction")}


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise FileExistsError("duplicate churn reproduction already frozen/run")
    if sha256_file(P065) != P065_SHA or not V57.is_file() or sha256_file(V57) != V57_SHA:
        raise RuntimeError("diagnostic model bytes changed")
    payload = {
        "schema_version": 1,
        "kind": "passage_history_duplicate_churn_reproduction_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": "Does stronger label-independent merge/split churn on the same fresh dense sequential physical worlds amplify V57 duplicate echo relative to P065 without inventing a matched-control shortcut?",
        "protocol": PROTOCOL,
        "models": {"p065": {"path": str(P065.relative_to(ROOT)), "sha256": P065_SHA}, "v57_rejected_probe_only": {"path": str(V57.relative_to(ROOT)), "sha256": V57_SHA}},
        "comparison_contract": "Same physical world/seed and physical truth in both observer arms. Only detector_artifacts changes. Stronger churn is a fixed stress envelope, not a real-frequency estimate.",
        "interpretation_rule": "Useful causal reproduction requires the V57-minus-P065 duplicate burden to increase more under churn on dense_sequential_exit than under the current observer, while turnback/no-crossing controls are reported independently. No numerical cutoff authorizes model selection.",
        "owner_sources": source_bindings(scored_runtime_only=True),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze():
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("helper changed after freeze")
    if frozen.get("owner_sources") != source_bindings(scored_runtime_only=True):
        raise RuntimeError("owner sources changed after freeze")
    if sha256_file(P065) != P065_SHA or sha256_file(V57) != V57_SHA:
        raise RuntimeError("diagnostic model bytes changed after freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise FileExistsError("duplicate churn result already exists")
    if not torch.cuda.is_available():
        raise RuntimeError("frozen diagnostic requires CUDA")
    with exclusive_heavy_job(ROOT, action="history-duplicate-churn-reproduction-v1"):
        items = _items()
        jobs = [(arm, item) for arm in ("current", "churn") for item in items]
        grouped: dict[str, list[training.SceneCrossingExample]] = {"current": [], "churn": []}
        patterns: dict[str, str] = {}
        with ProcessPoolExecutor(max_workers=2, initializer=initialize_cpu_worker) as pool:
            for completed, (arm, pattern, example) in enumerate(pool.map(_generate, jobs, chunksize=1), 1):
                grouped[arm].append(example)
                patterns[example.world_id] = pattern
                if completed % 16 == 0 or completed == len(jobs):
                    print(json.dumps({"phase": "paired_observer_generation", "completed": completed, "total": len(jobs)}), flush=True)
        device = torch.device("cuda")
        p065, meta, psha = live.load_scene_crossing_checkpoint(P065)
        v57, vmeta, vsha = live.load_scene_crossing_checkpoint(V57)
        if psha != P065_SHA or vsha != V57_SHA or meta["thresholds"] != vmeta["thresholds"]:
            raise RuntimeError("frozen model/decoder binding changed")
        thresholds = tuple(tuple(float(v) for v in row) for row in meta["thresholds"])
        prominence = float(meta["architecture"]["peak_prominence"])
        if float(vmeta["architecture"]["peak_prominence"]) != prominence:
            raise RuntimeError("decoder prominence differs")
        arms = {}
        for arm in ("current", "churn"):
            base = _evaluate(p065.to(device), grouped[arm], patterns, thresholds=thresholds, prominence=prominence, device=device)
            cand = _evaluate(v57.to(device), grouped[arm], patterns, thresholds=thresholds, prominence=prominence, device=device)
            arms[arm] = {
                "p065": base,
                "v57": cand,
                "delta_v57_minus_p065": _delta(base["overall"], cand["overall"]),
                "by_pattern_delta": {pattern: _delta(base["by_pattern"][pattern], cand["by_pattern"][pattern]) for pattern in sorted(SEQUENTIAL)},
            }
        cur = arms["current"]["by_pattern_delta"]["dense_sequential_exit"]
        churn = arms["churn"]["by_pattern_delta"]["dense_sequential_exit"]
        controls = ("dense_sequential_turnback", "dense_sequential_no_crossing")
        payload = {
            "schema_version": 1,
            "kind": "passage_history_duplicate_churn_reproduction_v1_result",
            "date": "2026-11-06",
            "decision": "diagnosis_complete_no_model_selection",
            "freeze": {"path": str(FREEZE.relative_to(ROOT)), "sha256": sha256_file(FREEZE)},
            "worlds_per_arm": len(items),
            "arms": arms,
            "causal_summary": {
                "current_sequential_exit_v57_minus_p065": cur,
                "churn_sequential_exit_v57_minus_p065": churn,
                "duplicate_delta_amplification": int(churn["duplicates"]) - int(cur["duplicates"]),
                "churn_control_fp_delta_v57_minus_p065": sum(int(arms["churn"]["by_pattern_delta"][p]["fp"]) for p in controls),
                "churn_control_duplicate_delta_v57_minus_p065": sum(int(arms["churn"]["by_pattern_delta"][p]["duplicates"]) for p in controls),
            },
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, payload)
        return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = freeze() if args.freeze else run()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
