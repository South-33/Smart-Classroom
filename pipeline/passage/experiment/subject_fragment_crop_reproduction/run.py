"""Paired synthetic diagnosis of bottom-clipped respawned source fragments."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import curriculum, scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    recommended_dataset_workers,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth
from pipeline.passage.training.worlds import Actor, CrowdedWorld, truth_for_crowded_world

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/subject-fragment-crop-reproduction-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/subject-fragment-crop-reproduction-v1-result-20261106.json"
PROTOCOL = {
    "seed": 2026124301,
    "debug_seed": 2026124390,
    "split": "subject-fragment-crop-reproduction-v1",
    "pair_count": 24,
    "visible_fragment_ms": 1500.0,
    "bottom_crop_arms": {
        "bottom_crop_0": 0.0,
        "bottom_crop_25": 0.25,
        "bottom_crop_45": 0.45,
        "bottom_crop_65": 0.65,
    },
    "source_fps": 30.0,
    "anchor_truth_tolerance_ms": 1.0,
    "device": "cuda",
}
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
    "pipeline/passage/training/worlds.py",
    "pipeline/tracking/tracktrack.yaml",
)


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("directional P065 required")
    return model, metadata, digest


def _pair_seed(index: int, *, debug: bool = False) -> int:
    base = int(PROTOCOL["debug_seed"] if debug else PROTOCOL["seed"])
    digest = hashlib.sha256(f"{base}|{PROTOCOL['split']}|pair|{int(index)}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _base_items(*, debug: bool = False, pair_count: int | None = None):
    count = int(PROTOCOL["pair_count"] if pair_count is None else pair_count)
    output = []
    for pair_index in range(count):
        seed = _pair_seed(pair_index, debug=debug)
        rng = random.Random(seed)
        start_ms = rng.uniform(300.0, 700.0)
        duration_ms = rng.uniform(8_500.0, 9_500.0)
        x = rng.uniform(2.15, 2.55)
        height = rng.uniform(1.62, 1.99)
        actor_id = f"subject-crop-{pair_index:04d}"
        for role, pattern, scenario in (
            ("positive", "fragmented_exit_handoff", "fragmented_jamb_exit"),
            ("negative", "inside_fragmented_retreat_negative", "inside_retreat"),
        ):
            actor = Actor(
                actor_id=actor_id,
                scenario=scenario,
                x=x,
                height=height,
                start_ms=start_ms,
                end_ms=start_ms + duration_ms,
            )
            world = CrowdedWorld(
                world_id=f"{PROTOCOL['split']}-pair-{pair_index:04d}-{role}",
                split=str(PROTOCOL["split"]),
                seed=seed,
                pattern=pattern,
                actors=(actor,),
            )
            output.append((pair_index, role, curriculum.CurriculumWorld(
                family="subject_fragment_crop",
                world=world,
                observation_options=None,
            )))
    return output


def _pairing_proof(*, debug: bool = False, pair_count: int | None = None) -> dict[str, Any]:
    grouped: dict[int, dict[str, Any]] = defaultdict(dict)
    for pair_index, role, item in _base_items(debug=debug, pair_count=pair_count):
        actor = item.world.actors[0]
        grouped[pair_index][role] = {
            "seed": int(item.world.seed),
            "actor_id": str(actor.actor_id),
            "x": float(actor.x),
            "height": float(actor.height),
            "start_ms": float(actor.start_ms),
            "end_ms": float(actor.end_ms),
        }
    mismatches = [
        pair_index
        for pair_index, rows in grouped.items()
        if set(rows) != {"positive", "negative"} or rows["positive"] != rows["negative"]
    ]
    return {
        "pairs": len(grouped),
        "attribute_mismatches": mismatches,
        "paired_fields": ["seed", "actor_id", "x", "height", "start_ms", "end_ms"],
    }


def _custom_item(item, bottom_crop: float):
    world = item.world
    actor = world.actors[0]
    duration_ms = float(actor.end_ms - actor.start_ms)
    anchor_ms = float(actor.start_ms) + 0.5 * duration_ms
    if world.pattern == "fragmented_exit_handoff":
        truth = truth_for_crowded_world(world)
        if len(truth) != 1 or str(truth[0].direction) != "exit":
            raise RuntimeError("fragmented positive truth changed")
        if abs(float(truth[0].timestamp_ms) - anchor_ms) > float(PROTOCOL["anchor_truth_tolerance_ms"]):
            raise RuntimeError("fragmented positive crossing moved off paired midpoint anchor")
    rng = random.Random(int(world.seed) ^ 0xB815A)
    retirement_blackout_ms = rng.uniform(1750.0, 1900.0)
    blackout_end_ms = anchor_ms - float(PROTOCOL["visible_fragment_ms"])
    blackout_start_ms = blackout_end_ms - retirement_blackout_ms
    start = (blackout_start_ms - float(actor.start_ms)) / duration_ms
    end = (blackout_end_ms - float(actor.start_ms)) / duration_ms
    anchor = (anchor_ms - float(actor.start_ms)) / duration_ms
    if not (0.0 < start < end < anchor < 1.0):
        raise RuntimeError(f"fragment/crop interval escaped pre-handoff window: {world.world_id}")
    visibility: dict[str, Any] = {
        "forced_actor_blackout_progress": (("inside", actor.actor_id, start, end),),
    }
    if float(bottom_crop) > 0.0:
        visibility["forced_actor_box_crop_progress"] = (
            ("inside", actor.actor_id, end, anchor, 0.0, 0.0, 0.0, float(bottom_crop)),
        )
    options = {
        "fps": float(PROTOCOL["source_fps"]),
        "camera": {"randomize_geometry": 0.0},
        "detector": dict(curriculum._ISOLATED_FRAGMENTATION_DETECTOR),
        "visibility": visibility,
    }
    return replace(item, observation_options=options)


def _tagged_items(*, debug: bool = False, pair_count: int | None = None):
    base = _base_items(debug=debug, pair_count=pair_count)
    proof = _pairing_proof(debug=debug, pair_count=pair_count)
    if proof["attribute_mismatches"]:
        raise RuntimeError(f"subject crop pairing drifted: {proof}")
    output = []
    for arm, crop in PROTOCOL["bottom_crop_arms"].items():
        for pair_index, role, item in base:
            output.append((arm, pair_index, role, _custom_item(item, float(crop))))
    return output


def _build(*, debug: bool = False, pair_count: int | None = None):
    tagged = _tagged_items(debug=debug, pair_count=pair_count)
    fn = partial(
        training._example_for_item,
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
        retain_retired_tracklets=False,
    )
    items = [item for _arm, _pair, _role, item in tagged]
    workers = 1 if debug else recommended_dataset_workers()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as executor:
            examples = list(executor.map(fn, items, chunksize=1))
    else:
        examples = list(map(fn, items))
    return [
        (tagged[index][0], tagged[index][1], tagged[index][2], tagged[index][3], examples[index])
        for index in range(len(tagged))
    ]


def _quant(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None}
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "min": float(tensor.min()),
        "p50": float(torch.quantile(tensor, 0.50)),
        "p95": float(torch.quantile(tensor, 0.95)),
        "max": float(tensor.max()),
    }


def smoke() -> dict[str, Any]:
    proof = _pairing_proof(debug=True, pair_count=1)
    if proof["attribute_mismatches"]:
        raise RuntimeError(f"debug pair mismatch: {proof}")
    no_crop = _custom_item(_base_items(debug=True, pair_count=1)[0][2], 0.0)
    cropped = _custom_item(_base_items(debug=True, pair_count=1)[0][2], 0.45)
    no_crop_example = training._example_for_item(no_crop)
    cropped_example = training._example_for_item(cropped)
    if no_crop_example.truth_events != cropped_example.truth_events:
        raise RuntimeError("crop changed physical truth")
    if not torch.equal(no_crop_example.timestamps_ms, cropped_example.timestamps_ms):
        raise RuntimeError("crop changed feature clock")
    feature_delta = float((no_crop_example.people - cropped_example.people).abs().max())
    if feature_delta <= 0.0:
        raise RuntimeError("box crop did not reach Passage people features")
    return {
        "pairing_proof": proof,
        "feature_max_abs_delta": feature_delta,
        "truth_equal": True,
        "timestamps_equal": True,
        "crop_hook_source_sha256": sha256_file(ROOT / "pipeline/passage/training/synthetic.py"),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("subject-fragment crop artifacts already exist")
    _model, metadata, digest = _source_model()
    technical = smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_subject_fragment_crop_reproduction_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "protocol": PROTOCOL,
        "question": "Does bottom-clipping only the respawned inside-camera source box reproduce P065 below-threshold fragmented exits while an exactly paired fragmented-retreat control stays safe?",
        "comparison_contract": "Each positive/negative pair shares seed, actor ID, x, height, start/end time, 30 FPS source cadence, camera settings, detector settings, retirement blackout and crop envelope. Only physical scenario differs. Across arms only bottom crop fraction changes; the respawned source fragment remains 1500 ms.",
        "pairing_proof": _pairing_proof(),
        "technical_smoke": technical,
        "interpretation_rule": "An arm qualifies only if all 24 positive truths remain observable, at least four settled positive misses occur, every miss stays below both installed P065 exit-lane thresholds, and matched negatives emit at most one settled exit. A passing arm is only nominated for one fresh-seed confirmation; no model, threshold, prominence, settlement or reviewed-real change is authorized by this census.",
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "owner_sources": _source_hashes(),
        "helper_sha256": sha256_file(Path(__file__)),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("subject-fragment crop helper changed after freeze")
    if frozen["owner_sources"] != _source_hashes():
        raise RuntimeError("Passage owner sources changed after subject-fragment crop freeze")
    if frozen["source_p065"]["sha256"] != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after subject-fragment crop freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("subject-fragment crop seed already consumed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device(str(PROTOCOL["device"]))
    with exclusive_heavy_job(ROOT, action="subject-fragment-crop-reproduction-v1"):
        rows = _build()
        model, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during subject-fragment crop run")
        model = model.to(device).eval()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        exit_index = live.DIRECTIONS.index("exit")
        exit_thresholds = torch.tensor(
            [lane_thresholds[exit_index] for lane_thresholds in thresholds],
            dtype=torch.float32,
        )
        summaries: dict[str, Any] = {}
        detail: list[dict[str, Any]] = []
        runtime_metrics: dict[str, Any] = {}
        for arm in PROTOCOL["bottom_crop_arms"]:
            arm_rows = [
                (pair_index, role, item, example)
                for current_arm, pair_index, role, item, example in rows
                if current_arm == arm
            ]
            examples = [example for _pair, _role, _item, example in arm_rows]
            logits_rows = training._logits_for_examples(model, examples, device=device)
            metrics = training.evaluate(
                model,
                examples,
                thresholds=thresholds,
                peak_prominence=prominence,
                device=device,
            )
            runtime_metrics[arm] = {
                "tp": int(metrics["confusion"]["tp"]),
                "fp": int(metrics["confusion"]["fp"]),
                "fn": int(metrics["confusion"]["fn"]),
                "duplicates": int(metrics["duplicates"]),
                "wrong_direction": int(metrics["wrong_direction"]),
            }
            positives: list[dict[str, Any]] = []
            negatives: list[dict[str, Any]] = []
            for (pair_index, role, item, example), logits in zip(arm_rows, logits_rows, strict=True):
                pattern = str(item.world.pattern)
                probabilities = torch.sigmoid(logits[:, exit_index, :])
                events = training._events_for_logits(
                    example,
                    logits,
                    thresholds=thresholds,
                    peak_prominence=prominence,
                )
                _pairs, _matched_events, matched_truth = _match_events_to_truth(
                    events,
                    example.truth_events,
                    event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
                )
                if pattern == "fragmented_exit_handoff":
                    for truth_index, truth in enumerate(example.truth_events):
                        if truth.direction != "exit" or truth.key not in example.observable_event_keys:
                            continue
                        center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
                        near = (
                            (example.timestamps_ms - center).abs()
                            <= float(training.DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                        )
                        maxima = probabilities[near].amax(dim=0).cpu()
                        margins = maxima - exit_thresholds
                        row = {
                            "arm": arm,
                            "pair_index": int(pair_index),
                            "world_id": example.world_id,
                            "matched": truth_index in matched_truth,
                            "primary": float(maxima[0]),
                            "overflow": float(maxima[1]),
                            "max_threshold_margin": float(margins.max()),
                            "below_all": bool((margins < 0).all()),
                        }
                        positives.append(row)
                        detail.append(row)
                else:
                    maxima = probabilities.amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    row = {
                        "arm": arm,
                        "pair_index": int(pair_index),
                        "world_id": example.world_id,
                        "settled_exit_events": sum(1 for event in events if event.direction == "exit"),
                        "max_threshold_margin": float(margins.max()),
                    }
                    negatives.append(row)
                    detail.append(row)
            misses = [row for row in positives if not row["matched"]]
            low = [row for row in misses if row["below_all"]]
            negative_false_exits = sum(int(row["settled_exit_events"]) for row in negatives)
            expected = int(PROTOCOL["pair_count"])
            clean = (
                len(positives) == expected
                and len(misses) >= 4
                and len(low) == len(misses)
                and negative_false_exits <= 1
            )
            summaries[arm] = {
                "bottom_crop_fraction": float(PROTOCOL["bottom_crop_arms"][arm]),
                "positive_observable_truths": len(positives),
                "positive_settled_misses": len(misses),
                "positive_below_all_lane_threshold_misses": len(low),
                "positive_above_or_equal_lane_threshold_misses": len(misses) - len(low),
                "positive_miss_threshold_margin": _quant([float(row["max_threshold_margin"]) for row in misses]),
                "negative_worlds": len(negatives),
                "negative_settled_exit_events": int(negative_false_exits),
                "negative_threshold_margin": _quant([float(row["max_threshold_margin"]) for row in negatives]),
                "clean_reproduction_candidate": clean,
            }
        clean_arms = [arm for arm, row in summaries.items() if row["clean_reproduction_candidate"]]
        clean_arms.sort(key=lambda arm: float(PROTOCOL["bottom_crop_arms"][arm]))
        result = {
            "schema_version": 1,
            "kind": "passage_subject_fragment_crop_reproduction_v1_result",
            "date": "2026-11-06",
            "decision": (
                "candidate_crop_arm_found_confirm_fresh_seed_before_model"
                if clean_arms
                else "mechanism_not_reproduced_change_observer_or_input_hypothesis"
            ),
            "arm_summary": summaries,
            "runtime_metrics": runtime_metrics,
            "candidate_reproduction_arms": clean_arms,
            "nominee_for_fresh_confirmation": clean_arms[0] if clean_arms else None,
            "pairing_proof": _pairing_proof(),
            "detail": detail,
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
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(smoke(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "arm_summary": result["arm_summary"],
        "nominee_for_fresh_confirmation": result["nominee_for_fresh_confirmation"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
