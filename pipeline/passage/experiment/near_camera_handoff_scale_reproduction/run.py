"""Fresh synthetic diagnosis for the near-camera full-frame handoff regime.

The reviewed-real P065 miss showed a supported exit whose source and destination
boxes were nearly full-frame.  Existing near-jamb and subject-handoff-gap
synthetic populations intentionally stop short of that projection regime.

This diagnostic changes only physical lateral route position.  It keeps the
already-confirmed 600 ms subject handoff gap, baseline recording-constrained
camera geometry, normal actor-height range, production tracker, and frozen P065.
Matched retreat controls share seed, actor attributes, route x, and blackout.
No model, threshold, optical parameter, or production rule is selected here.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.subject_handoff_gap_reproduction import run as handoff
from pipeline.passage.training import curriculum
from pipeline.passage.training import scene_crossing as training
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
FRESH_DIAGNOSIS = ROOT / (
    "pipeline/passage/benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json"
)
HANDOFF_CONFIRMATION = ROOT / (
    "pipeline/passage/benchmark/receipts/subject-handoff-gap-confirmation-v2-result-20261106.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "near-camera-handoff-scale-reproduction-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "near-camera-handoff-scale-reproduction-v1-result-20261108.json"
)

PROTOCOL = {
    "seed": 2026131201,
    "split": "near-camera-handoff-scale-reproduction-v1",
    "pair_count": 24,
    "source_fps": 15.0,
    "handoff_gap_ms": 600.0,
    "actor_height_m": [1.55, 1.94],
    "start_ms": [300.0, 700.0],
    "duration_ms": [8500.0, 9500.0],
    "x_arms_m": {
        "near_jamb_control": [2.80, 2.86],
        "near_camera_mid": [2.92, 2.98],
        "near_camera_close": [3.04, 3.10],
    },
    "camera": {"randomize_geometry": 0.0},
    "detector_profile": "_ISOLATED_FRAGMENTATION_DETECTOR",
    "training_or_selection": False,
}

DECISION_RULE = {
    "all_positive_truths_observable": True,
    "low_score_misses_min": 4,
    "low_score_miss_gain_vs_control_min": 2,
    "matched_negative_exit_events_max": 1,
    "all_positive_misses_below_all_exit_lane_thresholds": True,
}

SOURCE_PATHS = (
    "pipeline/passage/features.py",
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/geometry.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/passage/training/worlds.py",
    "pipeline/tracking/tracktrack.yaml",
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


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _pair_seed(index: int) -> int:
    digest = hashlib.sha256(
        f"{PROTOCOL['seed']}|{PROTOCOL['split']}|pair|{index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _pair_attributes(index: int) -> dict[str, float]:
    rng = random.Random(_pair_seed(index))
    return {
        "x_fraction": rng.random(),
        "height": rng.uniform(*PROTOCOL["actor_height_m"]),
        "start_ms": rng.uniform(*PROTOCOL["start_ms"]),
        "duration_ms": rng.uniform(*PROTOCOL["duration_ms"]),
    }


def _item(
    arm: str,
    pair_index: int,
    role: str,
) -> curriculum.CurriculumWorld:
    values = _pair_attributes(pair_index)
    low, high = (float(value) for value in PROTOCOL["x_arms_m"][arm])
    x = low + float(values["x_fraction"]) * (high - low)
    actor_id = f"near-camera-handoff-{pair_index:04d}"
    scenario = "fragmented_jamb_exit" if role == "positive" else "inside_retreat"
    pattern = (
        "near_camera_handoff_exit"
        if role == "positive"
        else "near_camera_handoff_retreat"
    )
    actor = Actor(
        actor_id=actor_id,
        scenario=scenario,
        x=x,
        height=float(values["height"]),
        start_ms=float(values["start_ms"]),
        end_ms=float(values["start_ms"] + values["duration_ms"]),
    )
    world = CrowdedWorld(
        world_id=f"{PROTOCOL['split']}-{arm}-{pair_index:04d}-{role}",
        split=str(PROTOCOL["split"]),
        seed=_pair_seed(pair_index),
        pattern=pattern,
        actors=(actor,),
    )
    base_item = curriculum.CurriculumWorld(
        family="near_camera_handoff_scale",
        world=world,
        observation_options=None,
    )

    duration_ms = float(actor.end_ms - actor.start_ms)
    anchor_ms = float(actor.start_ms) + 0.5 * duration_ms
    if role == "positive":
        truth = truth_for_crowded_world(world)
        if len(truth) != 1 or truth[0].direction != "exit":
            raise RuntimeError("near-camera positive truth changed")
        if abs(float(truth[0].timestamp_ms) - anchor_ms) > 1.0:
            raise RuntimeError("near-camera positive truth moved off paired anchor")

    half_gap = 0.5 * float(PROTOCOL["handoff_gap_ms"])
    gap_start = (anchor_ms - half_gap - float(actor.start_ms)) / duration_ms
    gap_end = (anchor_ms + half_gap - float(actor.start_ms)) / duration_ms
    blackouts: list[tuple[str, str, float, float]] = [
        ("inside", actor_id, gap_start, gap_end),
    ]
    if role == "positive":
        blackouts.append(("outside", actor_id, 0.0, gap_end))
    else:
        blackouts.append(("outside", actor_id, 0.0, 1.0))
    options = {
        "fps": float(PROTOCOL["source_fps"]),
        "camera": dict(PROTOCOL["camera"]),
        "detector": dict(curriculum._ISOLATED_FRAGMENTATION_DETECTOR),
        "visibility": {"forced_actor_blackout_progress": tuple(blackouts)},
    }
    return replace(base_item, observation_options=options)


def _tagged_items() -> list[tuple[str, int, str, curriculum.CurriculumWorld]]:
    rows = []
    for arm in PROTOCOL["x_arms_m"]:
        for pair_index in range(int(PROTOCOL["pair_count"])):
            for role in ("positive", "negative"):
                rows.append((arm, pair_index, role, _item(arm, pair_index, role)))
    return rows


def _build() -> list[tuple[str, int, str, curriculum.CurriculumWorld, Any]]:
    tagged = _tagged_items()
    fn = partial(
        training._example_for_item,
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
        retain_retired_tracklets=False,
    )
    items = [row[3] for row in tagged]
    workers = recommended_dataset_workers()
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize_cpu_worker,
        ) as executor:
            examples = list(executor.map(fn, items, chunksize=1))
    else:
        examples = list(map(fn, items))
    return [(*tagged[index], examples[index]) for index in range(len(tagged))]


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


def _endpoint_summary(example: Any) -> dict[str, float | None]:
    inside_losses = []
    outside_births = []
    for tick in example.endpoint_edges:
        for edge in tick:
            if edge.camera_role == "inside" and edge.kind == "loss":
                inside_losses.append(edge.snapshot)
            elif edge.camera_role == "outside" and edge.kind == "birth":
                outside_births.append(edge.snapshot)
    source = inside_losses[-1] if inside_losses else None
    destination = outside_births[0] if outside_births else None
    return {
        "source_cx": None if source is None else float(source.cx),
        "source_cy": None if source is None else float(source.cy),
        "source_height": None if source is None else float(source.height),
        "source_observed_span_ms": (
            None if source is None else float(source.observed_span_ms)
        ),
        "destination_cx": None if destination is None else float(destination.cx),
        "destination_cy": None if destination is None else float(destination.cy),
        "destination_height": (
            None if destination is None else float(destination.height)
        ),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("near-camera handoff scale artifacts already exist")
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("near-camera handoff scale requires directional P065")
    confirmation = json.loads(HANDOFF_CONFIRMATION.read_text(encoding="utf-8"))
    if confirmation.get("decision") != (
        "mechanism_confirmed_authorize_focused_representation_challenger"
    ):
        raise RuntimeError("handoff-gap confirmation decision changed")
    payload = {
        "schema_version": 1,
        "kind": "passage_near_camera_handoff_scale_reproduction_v1_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Does extending the existing near-jamb route toward the installed camera, "
            "without changing camera optics, reproduce supported below-threshold P065 "
            "exit misses under the already-confirmed 600 ms handoff gap while matched "
            "retreat controls remain safe?"
        ),
        "protocol": PROTOCOL,
        "decision_rule": DECISION_RULE,
        "band_derivation": (
            "The control is the checked-in near-jamb 2.80..2.86 m range. The two "
            "near-camera bands are fixed +0.12 m and +0.24 m translations of that "
            "range in 0.06 m-wide bands; both remain below the installed inside-camera "
            "x=3.1537 m. No band boundary or optical setting was selected from a real score."
        ),
        "interpretation": (
            "This is reconstruction diagnosis only. A passing near-camera arm may be "
            "confirmed on a fresh seed before representation work; it does not select "
            "a model, threshold, camera calibration, runtime gate, or production value."
        ),
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "antecedents": {
            "fresh_field_diagnosis": {
                "path": str(FRESH_DIAGNOSIS.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FRESH_DIAGNOSIS),
                "role": "trial selection and simulator-gap diagnosis only",
            },
            "synthetic_handoff_confirmation": {
                "path": str(HANDOFF_CONFIRMATION.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(HANDOFF_CONFIRMATION),
                "selected_gap_ms": 600.0,
            },
        },
        "owner_sources": _source_hashes(),
        "reviewed_real_used_for_parameter_or_gate_selection": False,
        "reviewed_real_used_for_trial_selection": True,
        "model_selection": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("near-camera reproduction helper changed after freeze")
    if frozen.get("owner_sources") != _source_hashes():
        raise RuntimeError("near-camera reproduction owner sources changed")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after near-camera reproduction freeze")
    return frozen


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("near-camera reproduction seed already consumed")
    if not torch.cuda.is_available():
        raise RuntimeError("near-camera reproduction requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="near-camera-handoff-scale-reproduction-v1"):
        rows = _build()
        model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during near-camera reproduction")
        model = model.to(device).eval()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        exit_index = live.DIRECTIONS.index("exit")
        exit_thresholds = torch.tensor(
            [row[exit_index] for row in thresholds], dtype=torch.float32
        )
        examples = [row[4] for row in rows]
        logits_rows = training._logits_for_examples(model, examples, device=device)

        detail: list[dict[str, Any]] = []
        by_arm: dict[str, dict[str, Any]] = {}
        for arm in PROTOCOL["x_arms_m"]:
            positives = []
            negatives = []
            endpoints: dict[str, list[float]] = defaultdict(list)
            for tagged, logits in zip(rows, logits_rows, strict=True):
                row_arm, pair_index, role, item, example = tagged
                if row_arm != arm:
                    continue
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
                endpoint = _endpoint_summary(example)
                for key, value in endpoint.items():
                    if value is not None:
                        endpoints[key].append(float(value))
                item_row: dict[str, Any] = {
                    "arm": arm,
                    "pair_index": int(pair_index),
                    "role": role,
                    "x_m": float(item.world.actors[0].x),
                    "height_m": float(item.world.actors[0].height),
                    "endpoint": endpoint,
                }
                if role == "positive":
                    exit_truths = [
                        (index, truth)
                        for index, truth in enumerate(example.truth_events)
                        if truth.direction == "exit"
                        and truth.key in example.observable_event_keys
                    ]
                    if len(exit_truths) != 1:
                        item_row.update({"observable": False})
                        positives.append(item_row)
                        detail.append(item_row)
                        continue
                    truth_index, truth = exit_truths[0]
                    center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
                    near = (
                        (example.timestamps_ms - center).abs()
                        <= float(training.DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                    )
                    maxima = probabilities[near].amax(dim=0).cpu()
                    margins = maxima - exit_thresholds
                    item_row.update(
                        {
                            "observable": True,
                            "matched": truth_index in matched_truth,
                            "below_all_exit_lane_thresholds": bool((margins < 0).all()),
                            "max_threshold_margin": float(margins.max().item()),
                            "primary_max_probability": float(maxima[0].item()),
                            "overflow_max_probability": float(maxima[1].item()),
                        }
                    )
                    positives.append(item_row)
                else:
                    item_row["settled_exit_events"] = sum(
                        event.direction == "exit" for event in events
                    )
                    negatives.append(item_row)
                detail.append(item_row)

            observable = [row for row in positives if row.get("observable")]
            misses = [row for row in observable if not row.get("matched")]
            low = [
                row for row in misses if row.get("below_all_exit_lane_thresholds")
            ]
            by_arm[arm] = {
                "positive_worlds": len(positives),
                "observable_positive_truths": len(observable),
                "settled_positive_misses": len(misses),
                "below_all_lane_threshold_misses": len(low),
                "positive_above_or_equal_lane_threshold_misses": len(misses) - len(low),
                "matched_negative_worlds": len(negatives),
                "matched_negative_exit_events": sum(
                    int(row.get("settled_exit_events", 0)) for row in negatives
                ),
                "endpoint_geometry": {
                    key: _quantiles(values) for key, values in sorted(endpoints.items())
                },
            }

        control = by_arm["near_jamb_control"]
        passing_arms = []
        for arm in ("near_camera_mid", "near_camera_close"):
            row = by_arm[arm]
            checks = {
                "all_positive_truths_observable": (
                    int(row["observable_positive_truths"])
                    == int(row["positive_worlds"])
                ),
                "low_score_misses_min": (
                    int(row["below_all_lane_threshold_misses"])
                    >= int(DECISION_RULE["low_score_misses_min"])
                ),
                "low_score_miss_gain_vs_control_min": (
                    int(row["below_all_lane_threshold_misses"])
                    >= int(control["below_all_lane_threshold_misses"])
                    + int(DECISION_RULE["low_score_miss_gain_vs_control_min"])
                ),
                "matched_negative_exit_events_max": (
                    int(row["matched_negative_exit_events"])
                    <= int(DECISION_RULE["matched_negative_exit_events_max"])
                ),
                "all_positive_misses_below_all_exit_lane_thresholds": (
                    int(row["positive_above_or_equal_lane_threshold_misses"]) == 0
                ),
            }
            row["reconstruction_checks"] = checks
            if all(checks.values()):
                passing_arms.append(arm)

        decision = (
            "candidate_reconstruction_arm_found_confirm_fresh_seed_before_model"
            if passing_arms
            else "near_camera_scale_does_not_cleanly_reproduce_low_score_exit_mechanism"
        )
        payload = {
            "schema_version": 1,
            "kind": "passage_near_camera_handoff_scale_reproduction_v1_result",
            "date": "2026-11-08",
            "decision": decision,
            "freeze": {
                "path": str(FREEZE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FREEZE),
            },
            "population": {
                "pair_count": int(PROTOCOL["pair_count"]),
                "arms": list(PROTOCOL["x_arms_m"]),
                "examples": len(rows),
            },
            "arm_summary": by_arm,
            "candidate_reproduction_arms": passing_arms,
            "detail": detail,
            "reviewed_real_used": False,
            "synthetic_only": True,
            "model_selection": False,
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze a fresh-seed confirmation of only the passing predeclared arm(s) before any model work."
                if passing_arms
                else "Do not tune route x, optics, threshold, or model on this consumed diagnostic."
            ),
            "helper_sha256": frozen["helper_sha256"],
        }
        _write_json(RESULT, payload)
        return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
