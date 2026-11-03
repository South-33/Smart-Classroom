from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch import nn

from pipeline.passage.scene_crossing import SceneCrossingSettlement, load_scene_crossing_checkpoint
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.scene_crossing import (
    _evaluate_logits,
    _events_for_logits,
    _example_for_item,
    _logits_for_examples,
)
from pipeline.passage.training.source_binding import source_bindings


ROOT = Path(r"D:\Project\SmartCampus2")
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/lifecycle-event-gate-freeze-amendment-20261103.json"
SOURCE = ROOT / "pipeline/passage/experiment/lifecycle_event_gate/train.py"
BASE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_train_module():
    spec = importlib.util.spec_from_file_location("lifecycle_event_gate_train", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load frozen lifecycle event-gate source")
    module = importlib.util.module_from_spec(spec)
    # Python 3.12 dataclasses inspect the defining module through sys.modules
    # while the module body executes. Register this explicit file import before
    # exec_module; this changes loading only, not candidate features or scores.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FrozenClassifier(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("std", torch.ones(feature_dim))
        self.linear = nn.Linear(feature_dim, 1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear((value - self.mean) / self.std).squeeze(-1)


def compact(metrics: dict) -> dict:
    confusion = metrics["confusion"]
    tp, fp, fn = (int(confusion[key]) for key in ("tp", "fp", "fn"))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "truth_events": int(metrics["truth_events"]),
        "observable_truth_events": int(metrics["observable_truth_events"]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(1e-12, precision + recall),
        "by_family": metrics["by_family"],
    }


def _items(gate: str, seed: int):
    zero = replace(
        DEFAULT_COUNTS,
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
    )
    if gate == "tangential":
        counts = replace(zero, tangential_edge_transfer=48)
    elif gate == "close":
        counts = replace(zero, local_multiplicity=180, multi_crossing=120)
    elif gate == "broad":
        counts = replace(
            DEFAULT_COUNTS.scaled(0.03),
            multi_crossing=48,
            continuous_stream=48,
            local_multiplicity=72,
            handoff_robustness=24,
            dense_crowd=96,
            tangential_edge_transfer=48,
        )
    else:
        raise ValueError(f"unsupported event-gate holdout: {gate}")
    return build_curriculum(
        split=f"lifecycle-event-gate-{gate}-{seed}",
        counts=counts,
        base_seed=seed,
    )


def _examples(gate: str, seed: int):
    items = _items(gate, seed)
    output = []
    for index, item in enumerate(items, 1):
        output.append(_example_for_item(item))
        if index % 32 == 0 or index == len(items):
            print(
                json.dumps(
                    {"phase": "build_progress", "completed": index, "total": len(items)}
                ),
                flush=True,
            )
    return output


def _family_gate(baseline: dict, candidate: dict) -> bool:
    families = set(baseline["by_family"]) | set(candidate["by_family"])
    for family in families:
        before = baseline["by_family"].get(family, {"tp": 0, "fp": 0, "fn": 0})
        after = candidate["by_family"].get(family, {"tp": 0, "fp": 0, "fn": 0})
        if (
            int(after["tp"]) < int(before["tp"])
            or int(after["fp"]) > int(before["fp"])
            or int(after["fn"]) > int(before["fn"])
        ):
            return False
    return True


def _aggregate_gate(baseline: dict, candidate: dict) -> bool:
    return (
        int(candidate["fp"]) + int(candidate["fn"])
        <= int(baseline["fp"]) + int(baseline["fn"])
        and int(candidate["duplicates"]) <= int(baseline["duplicates"])
        and int(candidate["wrong_direction"]) <= int(baseline["wrong_direction"])
        and float(candidate["f1"]) + 1e-12 >= float(baseline["f1"])
        and _family_gate(baseline, candidate)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", choices=("tangential", "close", "broad"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)

    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if sha256(Path(__file__).resolve()) != freeze["evaluator"]["sha256"]:
        raise RuntimeError("event-gate qualification evaluator changed after amendment freeze")
    expected_seed = {
        "close": int(freeze["fresh_holdout_protocol"]["close_seed"]),
        "broad": int(freeze["fresh_holdout_protocol"]["broad_seed"]),
    }
    if args.gate == "tangential":
        allowed = set(int(value) for value in freeze["fresh_holdout_protocol"]["tangential_seeds"])
        if args.seed not in allowed:
            raise ValueError(f"tangential seed {args.seed} is outside the frozen protocol")
    elif args.seed != expected_seed[args.gate]:
        raise ValueError(f"{args.gate} seed {args.seed} is outside the frozen protocol")

    candidate_meta = freeze["candidate"]
    checkpoint = ROOT / candidate_meta["checkpoint"]
    if sha256(BASE) != freeze["baseline"]["sha256"]:
        raise RuntimeError("P065 changed after event-gate freeze")
    if sha256(SOURCE) != candidate_meta["source_sha256"]:
        raise RuntimeError("event-gate training source changed after freeze")
    if sha256(checkpoint) != candidate_meta["checkpoint_sha256"]:
        raise RuntimeError("event-gate checkpoint changed after freeze")

    train_module = _load_train_module()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classifier = FrozenClassifier(int(payload["feature_dim"]))
    classifier.load_state_dict(payload["state_dict"])
    classifier.eval()

    before_sources = source_bindings(scored_runtime_only=True)
    examples = _examples(args.gate, args.seed)
    base_model, metadata, model_sha = load_scene_crossing_checkpoint(BASE)
    logits_rows = _logits_for_examples(base_model, examples, device=torch.device("cpu"))
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    peak_prominence = float(metadata["architecture"]["peak_prominence"])
    baseline = compact(
        _evaluate_logits(
            examples,
            logits_rows,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    )
    probability_rows, rescue_count = train_module.probability_rows(
        classifier,
        examples,
        logits_rows,
        classifier_threshold=float(payload["selected_classifier_threshold"]),
        exit_primary_threshold=thresholds[0][1],
        exit_overflow_threshold=thresholds[1][1],
    )
    candidate = compact(
        _evaluate_logits(
            examples,
            logits_rows,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
            probability_rows=probability_rows,
        )
    )

    baseline_turnback_events = 0
    candidate_turnback_events = 0
    if args.gate == "tangential":
        for example, logits, probabilities in zip(
            examples, logits_rows, probability_rows, strict=True
        ):
            if example.truth_events:
                continue
            baseline_turnback_events += len(
                _events_for_logits(
                    example,
                    logits,
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                )
            )
            candidate_turnback_events += len(
                _events_for_logits(
                    example,
                    logits,
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                    probabilities=probabilities,
                )
            )

    if source_bindings(scored_runtime_only=True) != before_sources:
        raise RuntimeError("Passage sources changed during frozen event-gate holdout")

    if args.gate == "tangential":
        gate_pass = (
            candidate["tp"] >= baseline["tp"]
            and candidate["fp"] <= baseline["fp"]
            and candidate["fn"] <= baseline["fn"]
            and candidate["duplicates"] <= baseline["duplicates"]
            and candidate["wrong_direction"] <= baseline["wrong_direction"]
            and candidate_turnback_events == 0
        )
    else:
        gate_pass = _aggregate_gate(baseline, candidate)

    result = {
        "schema_version": 1,
        "policy": "frozen synthetic-only holdout; no tuning after scoring",
        "gate": args.gate,
        "seed": args.seed,
        "worlds": len(examples),
        "family_worlds": dict(Counter(example.family for example in examples)),
        "freeze_receipt_sha256": sha256(FREEZE),
        "training_source_sha256": sha256(SOURCE),
        "candidate_checkpoint_sha256": sha256(checkpoint),
        "baseline_sha256": model_sha,
        "runtime_sources": before_sources,
        "classifier_threshold": float(payload["selected_classifier_threshold"]),
        "rescue_score": float(payload["rescue_score"]),
        "pair_window_ms": float(payload["pair_window_ms"]),
        "rescue_count": int(rescue_count),
        "baseline_turnback_events": int(baseline_turnback_events),
        "candidate_turnback_events": int(candidate_turnback_events),
        "baseline": baseline,
        "candidate": candidate,
        "gate_pass": bool(gate_pass),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
