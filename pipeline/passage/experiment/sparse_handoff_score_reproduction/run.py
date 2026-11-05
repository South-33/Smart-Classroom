"""Fresh synthetic reproduction of P065 sparse-handoff low-score exit misses.

This is diagnosis only. It evaluates frozen P065 on matched handoff positives and
inside-churn negatives, using the production decoder/settlement. Reviewed-real
labels are not read and no model or operating parameter is selected.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum, DEFAULT_COUNTS
from pipeline.passage.training.resource_policy import exclusive_heavy_job, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/sparse-handoff-score-reproduction-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/sparse-handoff-score-reproduction-v1-result-20261106.json"

PROTOCOL = {
    "seed": 2026123701,
    "split": "sparse-handoff-score-reproduction-v1",
    "handoff_robustness": 96,
    "scale": 0.0001,
    "source_fps": [15.0, 20.0, 30.0],
    "device": "cuda",
}
POSITIVE_PATTERNS = (
    "sparse_exit_handoff",
    "sparse_exit_reacquisition",
    "sparse_exit_extreme_edge_churn",
    "fragmented_exit_handoff",
)
NEGATIVE_PATTERNS = (
    "inside_fragmentation_negative",
    "inside_reacquisition_negative",
    "inside_extreme_edge_churn_negative",
    "inside_fragmented_retreat_negative",
)
SOURCE_PATHS = (
    "pipeline/passage/features.py",
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/tracking/tracktrack.yaml",
)


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _source_hashes() -> dict[str, str]:
    return {p: sha256_file(ROOT / p) for p in SOURCE_PATHS}


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("sparse handoff reproduction requires directional P065")
    return model, metadata, digest


def _pattern_map() -> dict[str, str]:
    counts = DEFAULT_COUNTS.scaled(float(PROTOCOL["scale"]))
    counts = counts.__class__(**{
        **{name: getattr(counts, name) for name in counts.__dataclass_fields__},
        "handoff_robustness": int(PROTOCOL["handoff_robustness"]),
    })
    items = build_curriculum(
        split=str(PROTOCOL["split"]), counts=counts, base_seed=int(PROTOCOL["seed"])
    )
    return {
        str(item.world.world_id): str(getattr(item.world, "pattern", item.family))
        for item in items if item.family == "handoff_robustness"
    }


def _build_examples():
    rows = training.build_examples(
        split=str(PROTOCOL["split"]),
        scale=float(PROTOCOL["scale"]),
        seed=int(PROTOCOL["seed"]),
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=int(PROTOCOL["handoff_robustness"]),
        dense_crowd=0,
        tangential_edge_transfer=0,
        source_fps_values=tuple(float(v) for v in PROTOCOL["source_fps"]),
        dataset_workers=recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    return [row for row in rows if row.family == "handoff_robustness"]


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(metrics["confusion"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
    }


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None}
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "min": float(tensor.min().item()),
        "p50": float(torch.quantile(tensor, .50).item()),
        "p95": float(torch.quantile(tensor, .95).item()),
        "max": float(tensor.max().item()),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("sparse-handoff reproduction artifacts already exist")
    _model, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_sparse_handoff_score_reproduction_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": "Does the existing matched sparse-handoff family reproduce frozen-P065 observable exit misses caused by below-threshold neural evidence, while matched inside-churn controls remain safe?",
        "protocol": PROTOCOL,
        "positive_patterns": list(POSITIVE_PATTERNS),
        "negative_patterns": list(NEGATIVE_PATTERNS),
        "measurement": "For each observable exit truth, match full settled P065 events first. Around truth+P065 decision delay within the ordinary event-association radius, report the maximum primary/overflow exit probability and whether every exit lane stayed below its loaded threshold. Negative controls report full settled false events and maximum exit score margins.",
        "interpretation_rule": "The mechanism is reproduced only if fresh positives contain multiple observable settled misses whose exit logits stay below all loaded exit-lane thresholds, while matched negative controls do not acquire a material false-exit burden. This receipt diagnoses representation need only and cannot select a model, threshold, prominence or settlement change.",
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "owner_sources": _source_hashes(),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("sparse-handoff helper changed after freeze")
    if frozen.get("owner_sources") != _source_hashes():
        raise RuntimeError("Passage owner sources changed after sparse-handoff freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after sparse-handoff freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("sparse-handoff result already exists; fresh seed is consumed")
    if not torch.cuda.is_available():
        raise RuntimeError("sparse-handoff reproduction requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="sparse-handoff-score-reproduction-v1"):
        examples = _build_examples()
        pattern_by_world = _pattern_map()
        if len(examples) != int(PROTOCOL["handoff_robustness"]):
            raise RuntimeError(f"expected {PROTOCOL['handoff_robustness']} handoff worlds, got {len(examples)}")
        counts: dict[str, int] = defaultdict(int)
        for example in examples:
            counts[pattern_by_world[example.world_id]] += 1
        expected = set(POSITIVE_PATTERNS) | set(NEGATIVE_PATTERNS)
        if set(counts) != expected or len(set(counts.values())) != 1:
            raise RuntimeError(f"handoff population is not balanced: {dict(counts)}")

        model, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during sparse-handoff reproduction")
        model = model.to(device).eval()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        logits_rows = training._logits_for_examples(model, examples, device=device)
        exit_index = live.DIRECTIONS.index("exit")
        # Checkpoint thresholds are stored lane x direction, while logits here
        # are sliced to time x lane for one direction.  Select the exit value
        # from every lane instead of treating the exit direction index as a
        # threshold-row index.
        exit_thresholds = torch.tensor(
            [row[exit_index] for row in thresholds], dtype=torch.float32
        )

        pattern_rows: dict[str, list[training.SceneCrossingExample]] = defaultdict(list)
        for example in examples:
            pattern_rows[pattern_by_world[example.world_id]].append(example)
        by_pattern_runtime = {
            pattern: _compact(training.evaluate(model, rows, thresholds=thresholds, peak_prominence=prominence, device=device))
            for pattern, rows in sorted(pattern_rows.items())
        }

        positive_truth_rows: list[dict[str, Any]] = []
        negative_world_rows: list[dict[str, Any]] = []
        for example, logits in zip(examples, logits_rows, strict=True):
            pattern = pattern_by_world[example.world_id]
            probs = torch.sigmoid(logits[:, exit_index, :])
            events = training._events_for_logits(
                example, logits, thresholds=thresholds, peak_prominence=prominence
            )
            _pairs, _matched_events, matched_truth = _match_events_to_truth(
                events, example.truth_events, event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS
            )
            if pattern in POSITIVE_PATTERNS:
                for truth_index, truth in enumerate(example.truth_events):
                    if truth.direction != "exit" or truth.key not in example.observable_event_keys:
                        continue
                    center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
                    near = (example.timestamps_ms - center).abs() <= float(training.DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                    if not bool(near.any()):
                        continue
                    maxima = probs[near].amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    positive_truth_rows.append({
                        "world_id": example.world_id,
                        "pattern": pattern,
                        "truth_timestamp_ms": float(truth.timestamp_ms),
                        "matched_settled_event": truth_index in matched_truth,
                        "primary_max_probability": float(maxima[0].item()),
                        "overflow_max_probability": float(maxima[1].item()),
                        "max_threshold_margin": float(margins.max().item()),
                        "below_all_exit_lane_thresholds": bool((margins < 0).all().item()),
                    })
            elif pattern in NEGATIVE_PATTERNS:
                maxima = probs.amax(dim=0).cpu()
                margins = maxima - exit_thresholds
                negative_world_rows.append({
                    "world_id": example.world_id,
                    "pattern": pattern,
                    "primary_max_probability": float(maxima[0].item()),
                    "overflow_max_probability": float(maxima[1].item()),
                    "max_threshold_margin": float(margins.max().item()),
                    "settled_exit_events": sum(1 for event in events if event.direction == "exit"),
                })

        misses = [row for row in positive_truth_rows if not row["matched_settled_event"]]
        low_score_misses = [row for row in misses if row["below_all_exit_lane_thresholds"]]
        above_threshold_misses = [row for row in misses if not row["below_all_exit_lane_thresholds"]]
        negative_false_exits = sum(int(row["settled_exit_events"]) for row in negative_world_rows)

        by_positive_pattern: dict[str, Any] = {}
        for pattern in POSITIVE_PATTERNS:
            rows = [row for row in positive_truth_rows if row["pattern"] == pattern]
            pattern_misses = [row for row in rows if not row["matched_settled_event"]]
            pattern_low = [row for row in pattern_misses if row["below_all_exit_lane_thresholds"]]
            by_positive_pattern[pattern] = {
                "observable_exit_truths": len(rows),
                "settled_matches": len(rows) - len(pattern_misses),
                "settled_misses": len(pattern_misses),
                "below_all_lane_threshold_misses": len(pattern_low),
                "miss_max_threshold_margin": _quantiles([float(row["max_threshold_margin"]) for row in pattern_misses]),
            }
        by_negative_pattern: dict[str, Any] = {}
        for pattern in NEGATIVE_PATTERNS:
            rows = [row for row in negative_world_rows if row["pattern"] == pattern]
            by_negative_pattern[pattern] = {
                "worlds": len(rows),
                "settled_exit_events": sum(int(row["settled_exit_events"]) for row in rows),
                "max_threshold_margin": _quantiles([float(row["max_threshold_margin"]) for row in rows]),
            }

        reproduced = len(low_score_misses) >= 4 and negative_false_exits <= 1
        result = {
            "schema_version": 1,
            "kind": "passage_sparse_handoff_score_reproduction_v1_result",
            "date": "2026-11-06",
            "decision": "mechanism_reproduced_model_input_diagnosis_next" if reproduced else "mechanism_not_cleanly_reproduced_fix_synthetic_observation_before_model",
            "population": {"worlds": len(examples), "by_pattern": dict(sorted(counts.items()))},
            "positive_summary": {
                "observable_exit_truths": len(positive_truth_rows),
                "settled_matches": len(positive_truth_rows) - len(misses),
                "settled_misses": len(misses),
                "below_all_lane_threshold_misses": len(low_score_misses),
                "above_or_equal_lane_threshold_misses": len(above_threshold_misses),
                "miss_max_threshold_margin": _quantiles([float(row["max_threshold_margin"]) for row in misses]),
            },
            "negative_summary": {
                "worlds": len(negative_world_rows),
                "settled_exit_events": negative_false_exits,
                "max_threshold_margin": _quantiles([float(row["max_threshold_margin"]) for row in negative_world_rows]),
            },
            "by_positive_pattern": by_positive_pattern,
            "by_negative_pattern": by_negative_pattern,
            "by_pattern_runtime": by_pattern_runtime,
            "positive_truth_rows": positive_truth_rows,
            "negative_world_rows": negative_world_rows,
            "mechanism_reproduced": reproduced,
            "interpretation": "A reproduced result authorizes only a new synthetic information diagnostic or focused representation experiment. It does not authorize threshold, prominence, settlement or reviewed-real tuning.",
            "freeze": {"path": str(FREEZE.relative_to(ROOT)), "sha256": sha256_file(FREEZE)},
            "helper_sha256": sha256_file(Path(__file__)),
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "diagnostic seed consumed; do not reuse",
        }
        _write(RESULT, result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "positive_summary": result["positive_summary"],
        "negative_summary": result["negative_summary"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
