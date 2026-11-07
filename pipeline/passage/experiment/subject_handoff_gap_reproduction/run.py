"""Paired synthetic diagnosis of subject-level cross-camera handoff gaps.

The reviewed low-score exit weakness is not reproduced by long source-track
fragmentation or simple bottom cropping. This experiment tests a different
observer hypothesis: the crossing subject can disappear from the source camera
before the doorway and appear in the destination camera only after a short
handoff gap. Matched retreat controls receive the same source-camera gap but
never appear in the destination camera.

This is diagnosis only. Frozen P065 is scored with its installed thresholds and
settlement. No model, threshold, prominence, or reviewed-real value is tuned.
"""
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/subject-handoff-gap-reproduction-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/subject-handoff-gap-reproduction-v1-result-20261106.json"

PROTOCOL = {
    "seed": 2026126001,
    "split": "subject-handoff-gap-reproduction-v1",
    "pair_count": 24,
    "total_gap_ms_arms": [300.0, 600.0, 900.0, 1200.0],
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
        raise TypeError("subject handoff-gap reproduction requires directional P065")
    return model, metadata, digest


def _pair_seed(index: int) -> int:
    digest = hashlib.sha256(
        f"{PROTOCOL['seed']}|{PROTOCOL['split']}|pair|{int(index)}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _base_items():
    rows = []
    for pair_index in range(int(PROTOCOL["pair_count"])):
        seed = _pair_seed(pair_index)
        rng = random.Random(seed)
        start_ms = rng.uniform(300.0, 700.0)
        duration_ms = rng.uniform(8_500.0, 9_500.0)
        x = rng.uniform(2.15, 2.55)
        height = rng.uniform(1.62, 1.99)
        actor_id = f"subject-handoff-gap-{pair_index:04d}"
        for role, pattern, scenario in (
            ("positive", "subject_handoff_gap_exit", "fragmented_jamb_exit"),
            ("negative", "subject_handoff_gap_retreat", "inside_retreat"),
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
            rows.append((pair_index, role, curriculum.CurriculumWorld(
                family="subject_handoff_gap",
                world=world,
                observation_options=None,
            )))
    return rows


def _pairing_proof() -> dict[str, Any]:
    grouped: dict[int, dict[str, Any]] = defaultdict(dict)
    for pair_index, role, item in _base_items():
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
        for pair_index, roles in grouped.items()
        if set(roles) != {"positive", "negative"}
        or roles["positive"] != roles["negative"]
    ]
    return {
        "pairs": len(grouped),
        "attribute_mismatches": mismatches,
        "paired_fields": ["seed", "actor_id", "x", "height", "start_ms", "end_ms"],
    }


def _item_with_gap(item, total_gap_ms: float):
    world = replace(
        item.world,
        world_id=f"{item.world.world_id}-gap-{int(total_gap_ms)}ms",
    )
    actor = world.actors[0]
    duration_ms = float(actor.end_ms - actor.start_ms)
    anchor_ms = float(actor.start_ms) + 0.5 * duration_ms
    if world.pattern == "subject_handoff_gap_exit":
        truth = truth_for_crowded_world(world)
        if len(truth) != 1 or str(truth[0].direction) != "exit":
            raise RuntimeError("handoff-gap positive truth changed")
        if abs(float(truth[0].timestamp_ms) - anchor_ms) > float(
            PROTOCOL["anchor_truth_tolerance_ms"]
        ):
            raise RuntimeError("handoff-gap positive crossing moved off paired anchor")

    half_gap_ms = 0.5 * float(total_gap_ms)
    gap_start_ms = anchor_ms - half_gap_ms
    gap_end_ms = anchor_ms + half_gap_ms
    gap_start = (gap_start_ms - float(actor.start_ms)) / duration_ms
    gap_end = (gap_end_ms - float(actor.start_ms)) / duration_ms
    if not 0.0 < gap_start < 0.5 < gap_end < 1.0:
        raise RuntimeError("subject handoff gap escaped actor lifetime")

    # Both arms lose the subject from the inside camera over the exact same
    # interval. The positive becomes visible outside only after the gap; the
    # matched retreat control never appears outside. This removes the shortcut
    # where background churn is corrupted but the crossing subject stays clean.
    blackouts = [
        ("inside", actor.actor_id, gap_start, gap_end),
    ]
    if world.pattern == "subject_handoff_gap_exit":
        blackouts.append(("outside", actor.actor_id, 0.0, gap_end))
    else:
        blackouts.append(("outside", actor.actor_id, 0.0, 1.0))

    options = {
        "fps": float(PROTOCOL["source_fps"]),
        "camera": {"randomize_geometry": 0.0},
        "detector": dict(curriculum._ISOLATED_FRAGMENTATION_DETECTOR),
        "visibility": {"forced_actor_blackout_progress": tuple(blackouts)},
    }
    return replace(item, world=world, observation_options=options)


def _tagged_items():
    base = _base_items()
    proof = _pairing_proof()
    if proof["attribute_mismatches"]:
        raise RuntimeError(f"subject handoff-gap pairing drifted: {proof}")
    rows = []
    for total_gap_ms in PROTOCOL["total_gap_ms_arms"]:
        arm = f"gap_{int(total_gap_ms)}ms"
        for pair_index, role, item in base:
            rows.append((arm, pair_index, role, _item_with_gap(item, float(total_gap_ms))))
    return rows


def _build():
    tagged = _tagged_items()
    fn = partial(
        training._example_for_item,
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
        retain_retired_tracklets=False,
    )
    items = [item for _arm, _pair, _role, item in tagged]
    workers = recommended_dataset_workers()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as executor:
            examples = list(executor.map(fn, items, chunksize=1))
    else:
        examples = list(map(fn, items))
    return [
        (tagged[index][0], tagged[index][1], tagged[index][2], tagged[index][3], examples[index])
        for index in range(len(tagged))
    ]


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None}
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "min": float(tensor.min().item()),
        "p50": float(torch.quantile(tensor, 0.5).item()),
        "p95": float(torch.quantile(tensor, 0.95).item()),
        "max": float(tensor.max().item()),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("subject handoff-gap artifacts already exist")
    _model, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_subject_handoff_gap_reproduction_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Does a subject-level source-to-destination visibility gap reproduce multiple "
            "observable frozen-P065 below-threshold exit misses while an exactly paired "
            "inside-retreat/reacquisition control remains safe?"
        ),
        "protocol": PROTOCOL,
        "comparison_contract": (
            "Each positive/negative pair shares seed, actor ID, x, height, start/end time, "
            "camera, detector, source cadence, and the same inside-camera blackout centered "
            "on the physical/pseudo handoff. Positive exits suppress outside visibility "
            "until the gap ends; negatives suppress outside visibility for the whole world."
        ),
        "pairing_proof": _pairing_proof(),
        "interpretation_rule": (
            "An arm is a clean reconstruction only when all positive truths remain observable, "
            "at least four positives become settled misses, every such miss remains below all "
            "loaded exit-lane thresholds, and matched negatives emit at most one settled exit. "
            "A passing arm authorizes only fresh-seed confirmation before model work."
        ),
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
    if frozen["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("subject handoff-gap helper changed after freeze")
    if frozen["owner_sources"] != _source_hashes():
        raise RuntimeError("Passage owner sources changed after subject handoff-gap freeze")
    if frozen["source_p065"]["sha256"] != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after subject handoff-gap freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("subject handoff-gap diagnostic seed already consumed")
    if not torch.cuda.is_available():
        raise RuntimeError("subject handoff-gap reproduction requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="subject-handoff-gap-reproduction-v1"):
        rows = _build()
        model, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during subject handoff-gap reproduction")
        model = model.to(device).eval()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        exit_index = live.DIRECTIONS.index("exit")
        exit_thresholds = torch.tensor(
            [row[exit_index] for row in thresholds], dtype=torch.float32
        )

        summaries: dict[str, Any] = {}
        detail: list[dict[str, Any]] = []
        for total_gap_ms in PROTOCOL["total_gap_ms_arms"]:
            arm = f"gap_{int(total_gap_ms)}ms"
            arm_rows = [row for row in rows if row[0] == arm]
            examples = [row[4] for row in arm_rows]
            logits_rows = training._logits_for_examples(model, examples, device=device)
            positives: list[dict[str, Any]] = []
            negatives: list[dict[str, Any]] = []
            for (_arm, pair_index, role, _item, example), logits in zip(
                arm_rows, logits_rows, strict=True
            ):
                probs = torch.sigmoid(logits[:, exit_index, :])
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
                if role == "positive":
                    exit_truths = [
                        (index, truth)
                        for index, truth in enumerate(example.truth_events)
                        if truth.direction == "exit" and truth.key in example.observable_event_keys
                    ]
                    if len(exit_truths) > 1:
                        raise RuntimeError("subject handoff-gap positive has multiple observable exits")
                    if not exit_truths:
                        positives.append({
                            "arm": arm,
                            "pair_index": int(pair_index),
                            "world_id": example.world_id,
                            "observable": False,
                            "matched": False,
                            "below_all": False,
                            "max_threshold_margin": None,
                        })
                        continue
                    truth_index, truth = exit_truths[0]
                    center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
                    near = (
                        (example.timestamps_ms - center).abs()
                        <= float(training.DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                    )
                    maxima = probs[near].amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    row = {
                        "arm": arm,
                        "pair_index": int(pair_index),
                        "world_id": example.world_id,
                        "observable": True,
                        "matched": truth_index in matched_truth,
                        "primary": float(maxima[0]),
                        "overflow": float(maxima[1]),
                        "max_threshold_margin": float(margins.max()),
                        "below_all": bool((margins < 0).all()),
                    }
                    positives.append(row)
                    detail.append(row)
                else:
                    maxima = probs.amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    row = {
                        "arm": arm,
                        "pair_index": int(pair_index),
                        "world_id": example.world_id,
                        "settled_exit_events": sum(
                            1 for event in events if event.direction == "exit"
                        ),
                        "max_threshold_margin": float(margins.max()),
                    }
                    negatives.append(row)
                    detail.append(row)

            observable = [row for row in positives if row["observable"]]
            misses = [row for row in observable if not row["matched"]]
            low = [row for row in misses if row["below_all"]]
            negative_events = sum(int(row["settled_exit_events"]) for row in negatives)
            expected = int(PROTOCOL["pair_count"])
            clean = (
                len(observable) == expected
                and len(low) >= 4
                and len(low) == len(misses)
                and negative_events <= 1
            )
            summaries[arm] = {
                "positive_worlds": len(positives),
                "positive_observable_truths": len(observable),
                "positive_settled_misses": len(misses),
                "positive_below_all_lane_threshold_misses": len(low),
                "positive_above_or_equal_lane_threshold_misses": len(misses) - len(low),
                "positive_miss_threshold_margin": _quantiles([
                    float(row["max_threshold_margin"]) for row in misses
                ]),
                "negative_worlds": len(negatives),
                "negative_settled_exit_events": int(negative_events),
                "negative_threshold_margin": _quantiles([
                    float(row["max_threshold_margin"]) for row in negatives
                ]),
                "clean_reproduction_candidate": clean,
            }

        clean_arms = [
            arm for arm, summary in summaries.items()
            if summary["clean_reproduction_candidate"]
        ]
        result = {
            "schema_version": 1,
            "kind": "passage_subject_handoff_gap_reproduction_v1_result",
            "date": "2026-11-06",
            "decision": (
                "candidate_reconstruction_arm_found_confirm_fresh_seed_before_model"
                if clean_arms
                else "mechanism_not_reproduced_change_observer_hypothesis"
            ),
            "arm_summary": summaries,
            "candidate_reproduction_arms": clean_arms,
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
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = freeze() if args.freeze else run()
    print(json.dumps(
        result if args.freeze else {
            "decision": result["decision"],
            "arm_summary": result["arm_summary"],
            "result": str(RESULT),
        },
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
