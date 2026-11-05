"""Reproduce V57 duplicate re-arming on fresh synthetic Passage worlds.

This is a diagnostic only.  It compares frozen P065 with the already-rejected
V57 candidate on fresh synthetic worlds generated through the standard Passage
curriculum, production TrackTrack observation replay, decoder, and settlement.
No model, threshold, decoder, or settlement parameter is selected here.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import (
    DEFAULT_COUNTS,
    build_curriculum,
)
from pipeline.passage.training.resource_policy import recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
P065 = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
V57 = ROOT / "pipeline/passage/output/tmp/scene-crossing-history-set-v57-20261106.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/history-duplicate-rearm-reproduction-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-duplicate-rearm-reproduction-v1-result-20261106.json"

P065_SHA256 = "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3"
V57_SHA256 = "fac0334fbb154e1d7b0a72fd33151889bd99908ab483c9ec7cca4f0d0e886967"

PROTOCOL = {
    "seed": 2026123001,
    "split": "history-duplicate-rearm-v1",
    "scale": 0.001,
    "dense_crowd": 96,
    "local_multiplicity": 48,
    "continuous_stream": 24,
    "source_fps": [15.0, 20.0, 30.0],
    "device": "cuda",
}

TARGET_PATTERNS = (
    "dense_sequential_exit",
    "dense_sequential_turnback",
    "dense_sequential_no_crossing",
    "local_double_exit",
    "local_exit_single_confuser",
    "local_dual_passby",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _counts():
    counts = DEFAULT_COUNTS.scaled(float(PROTOCOL["scale"]))
    return replace(
        counts,
        dense_crowd=int(PROTOCOL["dense_crowd"]),
        local_multiplicity=int(PROTOCOL["local_multiplicity"]),
        continuous_stream=int(PROTOCOL["continuous_stream"]),
    )


def _pattern_map() -> dict[str, str]:
    items = build_curriculum(
        split=str(PROTOCOL["split"]),
        counts=_counts(),
        base_seed=int(PROTOCOL["seed"]),
    )
    return {
        str(item.world.world_id): str(getattr(item.world, "pattern", item.family))
        for item in items
    }


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise FileExistsError("history duplicate reproduction already frozen/run")
    if sha256_file(P065) != P065_SHA256:
        raise RuntimeError("P065 checkpoint changed")
    if not V57.is_file() or sha256_file(V57) != V57_SHA256:
        raise RuntimeError("frozen rejected V57 diagnostic checkpoint changed")
    payload = {
        "schema_version": 1,
        "kind": "passage_history_duplicate_rearm_reproduction_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Does the corrected synthetic dense/sequential curriculum reproduce V57's "
            "reviewed-real duplicate-echo failure while preserving a distinction between "
            "one crossing plus a confuser and genuinely distinct sequential crossings?"
        ),
        "protocol": PROTOCOL,
        "target_patterns": list(TARGET_PATTERNS),
        "models": {
            "p065": {"path": str(P065.relative_to(ROOT)), "sha256": P065_SHA256},
            "v57_rejected_probe_only": {"path": str(V57.relative_to(ROOT)), "sha256": V57_SHA256},
        },
        "diagnostic_contract": {
            "model_selection": "none",
            "threshold_selection": "none_exact_P065_decoder",
            "training": "none",
            "reviewed_real_scoring": "none",
            "settlement": "production synthetic evaluation",
            "actor_identity": "offline pattern/truth diagnosis only; never a model input",
        },
        "interpretation_rule": (
            "A useful reproduction shows a larger V57 duplicate burden than P065 on positive "
            "single/sequential crossing patterns, with matched no-crossing/turnback controls "
            "reported separately. No numerical cutoff authorizes a model change."
        ),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze duplicate reproduction before generation")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("duplicate reproduction helper changed after freeze")
    if sha256_file(P065) != P065_SHA256 or sha256_file(V57) != V57_SHA256:
        raise RuntimeError("frozen diagnostic model bytes changed")
    return payload


def _evaluate_groups(
    model: torch.nn.Module,
    examples: Sequence[training.SceneCrossingExample],
    pattern_by_world: Mapping[str, str],
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
    device: torch.device,
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "overall": _compact(
            training.evaluate(
                model,
                examples,
                thresholds=thresholds,
                peak_prominence=prominence,
                device=device,
            )
        ),
        "by_pattern": {},
    }
    for pattern in sorted(set(pattern_by_world.values())):
        selected = [
            example
            for example in examples
            if pattern_by_world.get(example.world_id) == pattern
        ]
        if not selected:
            continue
        output["by_pattern"][pattern] = {
            "worlds": len(selected),
            **_compact(
                training.evaluate(
                    model,
                    selected,
                    thresholds=thresholds,
                    peak_prominence=prominence,
                    device=device,
                )
            ),
        }
    return output


def _delta(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, int]:
    return {
        key: int(candidate[key]) - int(base[key])
        for key in ("tp", "fp", "fn", "duplicates", "wrong_direction")
    }


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise FileExistsError("duplicate reproduction result already exists")
    if not torch.cuda.is_available():
        raise RuntimeError("frozen diagnostic requires CUDA")
    device = torch.device("cuda")
    examples = training.build_examples(
        split=str(PROTOCOL["split"]),
        scale=float(PROTOCOL["scale"]),
        seed=int(PROTOCOL["seed"]),
        multi_crossing=0,
        continuous_stream=int(PROTOCOL["continuous_stream"]),
        local_multiplicity=int(PROTOCOL["local_multiplicity"]),
        handoff_robustness=0,
        dense_crowd=int(PROTOCOL["dense_crowd"]),
        tangential_edge_transfer=0,
        source_fps_values=tuple(float(value) for value in PROTOCOL["source_fps"]),
        dataset_workers=recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    pattern_by_world = _pattern_map()
    missing = sorted(example.world_id for example in examples if example.world_id not in pattern_by_world)
    if missing:
        raise RuntimeError(f"pattern map missed generated examples: {missing[:5]}")

    p065, metadata, source_sha = live.load_scene_crossing_checkpoint(P065)
    v57, v57_metadata, v57_sha = live.load_scene_crossing_checkpoint(V57)
    if source_sha != P065_SHA256 or v57_sha != V57_SHA256:
        raise RuntimeError("loaded diagnostic model hash differs from freeze")
    if metadata["thresholds"] != v57_metadata["thresholds"]:
        raise RuntimeError("P065 and V57 decoder thresholds differ")
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    if float(v57_metadata["architecture"]["peak_prominence"]) != prominence:
        raise RuntimeError("P065 and V57 peak prominence differ")

    baseline = _evaluate_groups(
        p065.to(device),
        examples,
        pattern_by_world,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )
    candidate = _evaluate_groups(
        v57.to(device),
        examples,
        pattern_by_world,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )
    pattern_rows = {}
    for pattern in sorted(set(baseline["by_pattern"]) | set(candidate["by_pattern"])):
        b = baseline["by_pattern"].get(pattern)
        c = candidate["by_pattern"].get(pattern)
        if b is None or c is None:
            raise RuntimeError(f"model pattern coverage differs: {pattern}")
        pattern_rows[pattern] = {
            "baseline": b,
            "v57": c,
            "delta_v57_minus_p065": _delta(b, c),
        }

    focus = {
        pattern: pattern_rows[pattern]
        for pattern in TARGET_PATTERNS
        if pattern in pattern_rows
    }
    result = {
        "schema_version": 1,
        "kind": "passage_history_duplicate_rearm_reproduction_v1_result",
        "date": "2026-11-06",
        "decision": "diagnosis_complete_no_model_selection",
        "freeze": {"path": str(FREEZE.relative_to(ROOT)), "sha256": sha256_file(FREEZE)},
        "worlds": len(examples),
        "models": frozen["models"],
        "baseline": baseline,
        "v57": candidate,
        "delta_v57_minus_p065": _delta(baseline["overall"], candidate["overall"]),
        "focus_patterns": focus,
        "reproduction_summary": {
            "single_confuser_duplicate_delta": int(
                focus.get("local_exit_single_confuser", {}).get("delta_v57_minus_p065", {}).get("duplicates", 0)
            ),
            "sequential_exit_duplicate_delta": int(
                focus.get("dense_sequential_exit", {}).get("delta_v57_minus_p065", {}).get("duplicates", 0)
            ),
            "sequential_exit_tp_delta": int(
                focus.get("dense_sequential_exit", {}).get("delta_v57_minus_p065", {}).get("tp", 0)
            ),
            "sequential_control_fp_delta": sum(
                int(focus.get(pattern, {}).get("delta_v57_minus_p065", {}).get("fp", 0))
                for pattern in ("dense_sequential_turnback", "dense_sequential_no_crossing")
            ),
        },
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(RESULT, result)
    return result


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
                "worlds": result["worlds"],
                "delta_v57_minus_p065": result["delta_v57_minus_p065"],
                "reproduction_summary": result["reproduction_summary"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
