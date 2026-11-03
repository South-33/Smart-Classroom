"""Synthetic-only P065 exit temporal/readout adaptation smoke.

Freeze P048 entry and P065 exit spatial/person encoding. Train only the exit
expert causal temporal stack and event head from the installed P065 weights.
The installed decoder is reused unchanged. Reviewed real data is never read.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "pipeline/passage/output/tmp"
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"

SMOKE = {
    "train_seed": 2026111001,
    "dev_seed": 2026111002,
    "train_scale": 0.02,
    "dev_scale": 0.01,
    "train_multi_crossing": 96,
    "dev_multi_crossing": 36,
    "train_continuous_stream": 24,
    "dev_continuous_stream": 12,
    "train_local_multiplicity": 48,
    "dev_local_multiplicity": 24,
    "train_handoff_robustness": 16,
    "dev_handoff_robustness": 8,
    "train_dense_crowd": 96,
    "dev_dense_crowd": 48,
    "train_tangential_edge_transfer": 48,
    "dev_tangential_edge_transfer": 24,
    "epochs": 8,
    "batch_size": 16,
    "learning_rate": 0.00015,
    "source_preservation_weight": 4.0,
}


def _summary(metrics: dict[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "f1": float(metrics["f1"]),
        "by_family": metrics.get("by_family", {}),
    }


def _family_error(row: dict[str, Any], family: str) -> int:
    item = (row.get("by_family") or {}).get(family) or {}
    return int(item.get("fp", 0)) + int(item.get("fn", 0))


def _smoke_acceptance(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "aggregate_fp_nonincrease": candidate["fp"] <= baseline["fp"],
        "duplicates_nonincrease": candidate["duplicates"] <= baseline["duplicates"],
        "wrong_direction_nonincrease": candidate["wrong_direction"] <= baseline["wrong_direction"],
        "multi_crossing_tp_strict_gain": (
            candidate["by_family"].get("multi_crossing", {}).get("tp", 0)
            > baseline["by_family"].get("multi_crossing", {}).get("tp", 0)
        ),
        "multi_crossing_error_nonincrease": (
            _family_error(candidate, "multi_crossing")
            <= _family_error(baseline, "multi_crossing")
        ),
        "local_multiplicity_error_nonincrease": (
            _family_error(candidate, "local_multiplicity")
            <= _family_error(baseline, "local_multiplicity")
        ),
        "dense_crowd_error_nonincrease": (
            _family_error(candidate, "dense_crowd")
            <= _family_error(baseline, "dense_crowd")
        ),
        "continuous_stream_error_nonincrease": (
            _family_error(candidate, "continuous_stream")
            <= _family_error(baseline, "continuous_stream")
        ),
        "tangential_error_nonincrease": (
            _family_error(candidate, "tangential_edge_transfer")
            <= _family_error(baseline, "tangential_edge_transfer")
        ),
    }
    return {"checks": checks, "pass": all(checks.values())}


def _verify_frozen_contract(source: Path, candidate: Path) -> dict[str, Any]:
    source_model, source_meta, source_sha = live.load_scene_crossing_checkpoint(source)
    candidate_model, candidate_meta, candidate_sha = live.load_scene_crossing_checkpoint(candidate)
    if not isinstance(source_model, live.SceneCrossingDirectionalModel):
        raise AssertionError("source must be a directional P065 model")
    if not isinstance(candidate_model, live.SceneCrossingDirectionalModel):
        raise AssertionError("candidate must remain directional")
    source_state = source_model.state_dict()
    candidate_state = candidate_model.state_dict()
    if source_state.keys() != candidate_state.keys():
        raise AssertionError("candidate state contract changed")
    allowed = ("exit_expert.temporal.", "exit_expert.head.")
    changed: list[str] = []
    for name in source_state:
        equal = torch.equal(source_state[name], candidate_state[name])
        if equal:
            continue
        changed.append(name)
        if not name.startswith(allowed):
            raise AssertionError(f"frozen parameter changed: {name}")
    if not changed:
        raise AssertionError("smoke candidate changed no trainable parameters")
    source_thresholds = source_meta["thresholds"]
    candidate_thresholds = candidate_meta["thresholds"]
    if candidate_thresholds != source_thresholds:
        raise AssertionError("installed decoder thresholds changed")
    if candidate_meta["peak_prominence"] != source_meta["peak_prominence"]:
        raise AssertionError("installed peak prominence changed")
    return {
        "source_sha256": source_sha,
        "candidate_sha256": candidate_sha,
        "changed_parameter_tensors": changed,
        "changed_parameter_tensor_count": len(changed),
        "frozen_parameter_tensors_unchanged": True,
        "decoder_thresholds_unchanged": True,
        "peak_prominence_unchanged": True,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="smoke")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)

    configure_development_environment()
    lower_current_process_priority()
    torch.set_num_threads(1)
    checkpoint = OUT / f"multiplicity-temporal-{args.tag}.pt"
    train_report = OUT / f"multiplicity-temporal-{args.tag}-train.json"
    result_report = OUT / f"multiplicity-temporal-{args.tag}-result.json"
    if args.prepare_only:
        print(json.dumps({"source": str(SOURCE), "protocol": SMOKE}, indent=2, sort_keys=True))
        return
    for path in (checkpoint, train_report, result_report):
        if path.exists():
            raise RuntimeError(f"refusing to overwrite experiment artifact: {path}")

    captured: dict[str, Any] = {}
    original_build = training.build_examples
    original_train_model = training.train_model

    def build_examples_capture(**kwargs):
        examples = original_build(**kwargs)
        captured[str(kwargs["split"])] = examples
        return examples

    def train_temporal_only(*args_, initial_model=None, **kwargs_):
        if not isinstance(initial_model, live.SceneCrossingDirectionalModel):
            raise AssertionError("temporal adaptation requires P065 directional initialization")
        initial_model.requires_grad_(False)
        initial_model.exit_expert.temporal.requires_grad_(True)
        initial_model.exit_expert.head.requires_grad_(True)
        trainable = [
            name for name, parameter in initial_model.named_parameters() if parameter.requires_grad
        ]
        if not trainable or any(
            not name.startswith(("exit_expert.temporal.", "exit_expert.head."))
            for name in trainable
        ):
            raise AssertionError(f"unexpected trainable parameters: {trainable}")
        captured["trainable_parameter_names"] = trainable
        captured["trainable_parameter_count"] = sum(
            parameter.numel() for parameter in initial_model.parameters() if parameter.requires_grad
        )
        return original_train_model(*args_, initial_model=initial_model, **kwargs_)

    command = [
        "--train-scale", str(SMOKE["train_scale"]),
        "--dev-scale", str(SMOKE["dev_scale"]),
        "--train-seed", str(SMOKE["train_seed"]),
        "--dev-seed", str(SMOKE["dev_seed"]),
        "--train-multi-crossing", str(SMOKE["train_multi_crossing"]),
        "--dev-multi-crossing", str(SMOKE["dev_multi_crossing"]),
        "--train-continuous-stream", str(SMOKE["train_continuous_stream"]),
        "--dev-continuous-stream", str(SMOKE["dev_continuous_stream"]),
        "--train-local-multiplicity", str(SMOKE["train_local_multiplicity"]),
        "--dev-local-multiplicity", str(SMOKE["dev_local_multiplicity"]),
        "--train-handoff-robustness", str(SMOKE["train_handoff_robustness"]),
        "--dev-handoff-robustness", str(SMOKE["dev_handoff_robustness"]),
        "--train-dense-crowd", str(SMOKE["train_dense_crowd"]),
        "--dev-dense-crowd", str(SMOKE["dev_dense_crowd"]),
        "--train-tangential-edge-transfer", str(SMOKE["train_tangential_edge_transfer"]),
        "--dev-tangential-edge-transfer", str(SMOKE["dev_tangential_edge_transfer"]),
        "--source-fps", "15", "20", "30",
        "--epochs", str(SMOKE["epochs"]),
        "--batch-size", str(SMOKE["batch_size"]),
        "--learning-rate", str(SMOKE["learning_rate"]),
        "--source-preservation-weight", str(SMOKE["source_preservation_weight"]),
        "--dataset-workers", "1",
        "--device", "cuda",
        "--init-model", str(SOURCE),
        "--reuse-decoder-from", str(SOURCE),
        "--checkpoint", str(checkpoint),
        "--report", str(train_report),
    ]

    started = time.perf_counter()
    training.build_examples = build_examples_capture
    training.train_model = train_temporal_only
    try:
        with exclusive_heavy_job(ROOT, action="multiplicity-temporal-smoke"):
            training.main(command)
    finally:
        training.build_examples = original_build
        training.train_model = original_train_model

    dev_examples = captured.get("scene-crossing-dev")
    if not dev_examples:
        raise AssertionError("dev examples were not captured")
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    baseline_model, _, _ = live.load_scene_crossing_checkpoint(SOURCE)
    candidate_model, _, _ = live.load_scene_crossing_checkpoint(checkpoint)
    device = torch.device("cuda")
    baseline_metrics = training.evaluate(
        baseline_model.to(device), dev_examples,
        thresholds=thresholds, peak_prominence=peak_prominence, device=device,
    )
    candidate_metrics = training.evaluate(
        candidate_model.to(device), dev_examples,
        thresholds=thresholds, peak_prominence=peak_prominence, device=device,
    )
    baseline = _summary(baseline_metrics)
    candidate = _summary(candidate_metrics)
    contract = _verify_frozen_contract(SOURCE, checkpoint)
    acceptance = _smoke_acceptance(baseline, candidate)
    result = {
        "schema_version": 1,
        "kind": "passage_multiplicity_temporal_adaptation_smoke",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "protocol": SMOKE,
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256_file(SOURCE),
        "helper_sha256": sha256_file(Path(__file__)),
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256_file(checkpoint),
        "train_report": str(train_report.relative_to(ROOT)),
        "train_report_sha256": sha256_file(train_report),
        "seconds": time.perf_counter() - started,
        "trainable_parameter_count": captured["trainable_parameter_count"],
        "trainable_parameter_names": captured["trainable_parameter_names"],
        "contract": contract,
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "acceptance": acceptance,
        "decision": "eligible_for_full_freeze" if acceptance["pass"] else "reject_before_full_training",
    }
    result_report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(result_report),
        "decision": result["decision"],
        "baseline": baseline,
        "candidate": candidate,
        "acceptance": acceptance,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
