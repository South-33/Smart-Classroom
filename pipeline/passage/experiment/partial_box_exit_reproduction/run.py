"""Synthetic-only reproduction of supported low-score exits under partial visibility.

The fresh field census contains an exit with both source departure and
destination arrival evidence but neural scores below P065 thresholds.  The
existing sparse-handoff synthetic family did not reproduce that mechanism
cleanly: almost every positive settled, while some matched churn negatives
already emitted false exits.

This diagnostic changes the observation, not the model.  A vertical-jamb
proxy crops one side of the inside-camera detector box before production
TrackTrack.  Matched crossing/retreat pairs share geometry, cadence and crop.
The outside camera is untouched, so a genuine crossing can retain destination
support even when the source view is partial.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import (
    CurriculumWorld,
    _ISOLATED_FRAGMENTATION_DETECTOR,
)
from pipeline.passage.training.physical_worlds import Actor, World
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    recommended_dataset_workers,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "partial-box-exit-reproduction-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "partial-box-exit-reproduction-v1-result-20261108.json"
)

PROTOCOL = {
    "seed": 2026130801,
    "pair_count": 72,
    "route_arms": ["ordinary_exit", "near_jamb_exit"],
    "crop_severities": [0.25, 0.40, 0.55],
    "crop_sides": ["left", "right"],
    "source_fps": [15.0, 20.0, 30.0],
    # Crop spans the generic approach/doorway interval around progress 0.5.
    # These values are synthetic task geometry, not fitted recording values.
    "crop_progress": [0.30, 0.55],
    "device": "cuda",
}

GATE = {
    "observable_positive_exits_min": 48,
    "supported_low_score_misses_min": 8,
    "supported_low_score_misses_per_route_min": 2,
    "severity_arms_with_two_supported_low_score_misses_min": 2,
    "negative_settled_exit_events_max": 1,
    "negative_threshold_crossing_worlds_max": 4,
}

SOURCE_PATHS = (
    "pipeline/passage/features.py",
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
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


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("partial-box reproduction requires directional P065")
    return model, metadata, digest


def _pair_seed(index: int) -> int:
    digest = hashlib.sha256(
        f"{PROTOCOL['seed']}:partial-box-pair:{index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _pair_spec(index: int) -> dict[str, Any]:
    rng = random.Random(_pair_seed(index))
    route = PROTOCOL["route_arms"][index % len(PROTOCOL["route_arms"])]
    severity = float(
        PROTOCOL["crop_severities"][(index // 2) % len(PROTOCOL["crop_severities"])]
    )
    side = str(
        PROTOCOL["crop_sides"][(index // 6) % len(PROTOCOL["crop_sides"])]
    )
    fps = float(PROTOCOL["source_fps"][(index // 12) % len(PROTOCOL["source_fps"])])
    if route == "near_jamb_exit":
        # Reuse the existing synthetic near-jamb domain, not a reviewed value.
        x = rng.uniform(2.80, 2.86)
    else:
        # Broad ordinary doorway placement from the pre-existing synthetic domain.
        x = rng.uniform(1.65, 2.75)
    return {
        "route": route,
        "severity": severity,
        "side": side,
        "fps": fps,
        "x": x,
        "height": rng.uniform(1.55, 1.94),
        "start_ms": rng.uniform(250.0, 500.0),
        "duration_ms": rng.uniform(3_700.0, 5_100.0),
    }


def _item(index: int, *, positive: bool) -> tuple[CurriculumWorld, dict[str, Any]]:
    spec = _pair_spec(index)
    actor_id = f"partial-box-{index:03d}-{'exit' if positive else 'retreat'}"
    scenario = (
        ("near_jamb_exit" if spec["route"] == "near_jamb_exit" else "exit")
        if positive
        else "inside_retreat"
    )
    actor = Actor(
        actor_id=actor_id,
        scenario=scenario,  # type: ignore[arg-type]
        x=float(spec["x"]),
        height=float(spec["height"]),
        start_ms=float(spec["start_ms"]),
        end_ms=float(spec["start_ms"] + spec["duration_ms"]),
    )
    crop = float(spec["severity"])
    left = crop if spec["side"] == "left" else 0.0
    right = crop if spec["side"] == "right" else 0.0
    options = {
        "fps": float(spec["fps"]),
        "camera": {"randomize_geometry": 0.0},
        # Isolate partial visibility instead of stacking unrelated detector noise.
        "detector": dict(_ISOLATED_FRAGMENTATION_DETECTOR, confidence_scale=1.0),
        "visibility": {
            "forced_actor_box_crop_progress": (
                (
                    "inside",
                    actor_id,
                    float(PROTOCOL["crop_progress"][0]),
                    float(PROTOCOL["crop_progress"][1]),
                    left,
                    0.0,
                    right,
                    0.0,
                ),
            )
        },
    }
    world = World(
        world_id=f"partial-box-{'positive' if positive else 'negative'}-{index:03d}",
        split="partial-box-exit-reproduction-v1",
        seed=_pair_seed(index) ^ (0x1A2B if positive else 0x3C4D),
        actor=actor,
    )
    item = CurriculumWorld(
        family="partial_box_exit" if positive else "partial_box_retreat",
        world=world,
        observation_options=options,
    )
    return item, spec


def _build_one(item: CurriculumWorld) -> training.SceneCrossingExample:
    return training._example_for_item(item)


def _build_population():
    items: list[CurriculumWorld] = []
    specs: dict[str, dict[str, Any]] = {}
    for index in range(int(PROTOCOL["pair_count"])):
        for positive in (True, False):
            item, spec = _item(index, positive=positive)
            items.append(item)
            specs[str(item.world.world_id)] = {
                **spec,
                "positive": positive,
                "pair_index": index,
            }
    workers = recommended_dataset_workers()
    if workers <= 1:
        examples = [_build_one(item) for item in items]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize_cpu_worker,
        ) as executor:
            examples = list(executor.map(_build_one, items, chunksize=1))
    return examples, specs


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None}
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "min": float(tensor.min().item()),
        "p50": float(torch.quantile(tensor, 0.50).item()),
        "p95": float(torch.quantile(tensor, 0.95).item()),
        "max": float(tensor.max().item()),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError("partial-box reproduction artifacts already exist")
    _model, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_partial_box_exit_reproduction_v1_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can physically partial inside-camera visibility produce supported P065 "
            "low-score exit misses while matched same-side retreats remain safe?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "population_design": (
            "Matched crossing/retreat pairs share x, height, duration, FPS, crop side "
            "and severity. Crop is applied to one side of the inside detector box before "
            "production tracking; outside observations are unchanged. All route/severity "
            "arms are evaluated; no arm is selected after seeing P065."
        ),
        "parameter_provenance": (
            "Crop severities and progress window are generic synthetic occlusion stress "
            "levels, not fitted to reviewed box sizes, confidence, timestamps or scores. "
            "Actor ranges reuse pre-existing synthetic task domains."
        ),
        "interpretation_rule": (
            "A pass only establishes a synthetic observation reconstruction. It may "
            "justify a fresh-seed representation trial; it cannot tune real thresholds, "
            "settlement, crop parameters or production behavior."
        ),
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
            "thresholds": metadata["thresholds"],
            "peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        },
        "owner_sources": _source_hashes(),
        "helper_sha256": sha256_file(Path(__file__)),
        "reviewed_real_used_for_parameter_selection": False,
        "production_action": "none_P065_retained",
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["helper_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("partial-box helper changed after freeze")
    if frozen["protocol"] != PROTOCOL or frozen["gate"] != GATE:
        raise RuntimeError("partial-box protocol changed after freeze")
    if frozen["owner_sources"] != _source_hashes():
        raise RuntimeError("Passage owner sources changed after partial-box freeze")
    if frozen["source_p065"]["sha256"] != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after partial-box freeze")
    return frozen


def _support_flags(example: training.SceneCrossingExample, truth_ms: float) -> tuple[bool, bool]:
    source = False
    destination = False
    radius = float(live.EVENT_SUPPORT_MAX_DELAY_MS)
    for edges in example.endpoint_edges:
        for edge in edges:
            timestamp_ms = float(edge.snapshot.timestamp_ms)
            if abs(timestamp_ms - truth_ms) > radius + 1e-9:
                continue
            if str(edge.camera_role) == "inside" and str(edge.kind) == "loss":
                source = True
            if str(edge.camera_role) == "outside" and str(edge.kind) == "birth":
                destination = True
    return source, destination


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError("partial-box result already exists; diagnostic seed is consumed")
    if not torch.cuda.is_available():
        raise RuntimeError("partial-box reproduction requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="partial-box-exit-reproduction-v1"):
        examples, specs = _build_population()
        expected = 2 * int(PROTOCOL["pair_count"])
        if len(examples) != expected:
            raise RuntimeError(f"partial-box population changed: {len(examples)} != {expected}")

        model, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during partial-box reproduction")
        model = model.to(device).eval()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        logits_rows = training._batched_logits_for_examples(
            model,
            examples,
            batch_size=32,
            device=device,
        )
        exit_index = live.DIRECTIONS.index("exit")
        exit_thresholds = torch.tensor(
            [thresholds[lane][exit_index] for lane in range(len(live.EVENT_LANES))],
            dtype=torch.float32,
        )

        positive_rows: list[dict[str, Any]] = []
        negative_rows: list[dict[str, Any]] = []
        for example, logits in zip(examples, logits_rows, strict=True):
            spec = specs[example.world_id]
            probabilities = torch.sigmoid(logits[:, exit_index, :])
            events = training._events_for_logits(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            if spec["positive"]:
                pairs, _matched_events, matched_truth = _match_events_to_truth(
                    events,
                    example.truth_events,
                    event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
                )
                del pairs
                exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
                if len(exit_truths) != 1:
                    raise RuntimeError(f"positive world lacks one exit truth: {example.world_id}")
                truth = exit_truths[0]
                observable = truth.key in example.observable_event_keys
                center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
                near = (
                    (example.timestamps_ms - center).abs()
                    <= float(training.DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                )
                maxima = (
                    probabilities[near].amax(dim=0).cpu()
                    if bool(near.any())
                    else torch.zeros(len(live.EVENT_LANES))
                )
                margins = maxima - exit_thresholds
                source_support, destination_support = _support_flags(
                    example, float(truth.timestamp_ms)
                )
                positive_rows.append(
                    {
                        "world_id": example.world_id,
                        "pair_index": int(spec["pair_index"]),
                        "route": spec["route"],
                        "severity": float(spec["severity"]),
                        "side": spec["side"],
                        "fps": float(spec["fps"]),
                        "observable": bool(observable),
                        "matched_settled_event": 0 in matched_truth,
                        "source_loss_support": source_support,
                        "destination_birth_support": destination_support,
                        "support_complete": source_support and destination_support,
                        "primary_max_probability": float(maxima[0].item()),
                        "overflow_max_probability": float(maxima[1].item()),
                        "max_threshold_margin": float(margins.max().item()),
                        "below_all_exit_lane_thresholds": bool((margins < 0).all().item()),
                    }
                )
            else:
                maxima = probabilities.amax(dim=0).cpu()
                margins = maxima - exit_thresholds
                exit_events = [event for event in events if event.direction == "exit"]
                negative_rows.append(
                    {
                        "world_id": example.world_id,
                        "pair_index": int(spec["pair_index"]),
                        "route": spec["route"],
                        "severity": float(spec["severity"]),
                        "side": spec["side"],
                        "fps": float(spec["fps"]),
                        "settled_exit_events": len(exit_events),
                        "max_threshold_margin": float(margins.max().item()),
                        "crossed_any_exit_lane_threshold": bool((margins >= 0).any().item()),
                    }
                )

        observable_positive = [row for row in positive_rows if row["observable"]]
        supported_low = [
            row
            for row in observable_positive
            if row["support_complete"]
            and not row["matched_settled_event"]
            and row["below_all_exit_lane_thresholds"]
        ]
        by_route = Counter(str(row["route"]) for row in supported_low)
        by_severity = Counter(str(row["severity"]) for row in supported_low)
        severity_arms_with_two = sum(value >= 2 for value in by_severity.values())
        negative_exit_events = sum(int(row["settled_exit_events"]) for row in negative_rows)
        negative_threshold_crossing = sum(
            bool(row["crossed_any_exit_lane_threshold"]) for row in negative_rows
        )
        checks = {
            "observable_positive_exits": len(observable_positive)
            >= int(GATE["observable_positive_exits_min"]),
            "supported_low_score_misses": len(supported_low)
            >= int(GATE["supported_low_score_misses_min"]),
            "both_routes": all(
                by_route.get(route, 0)
                >= int(GATE["supported_low_score_misses_per_route_min"])
                for route in PROTOCOL["route_arms"]
            ),
            "multiple_severity_arms": severity_arms_with_two
            >= int(GATE["severity_arms_with_two_supported_low_score_misses_min"]),
            "negative_settled_events": negative_exit_events
            <= int(GATE["negative_settled_exit_events_max"]),
            "negative_threshold_crossing_worlds": negative_threshold_crossing
            <= int(GATE["negative_threshold_crossing_worlds_max"]),
        }
        passed = all(checks.values())
        result = {
            "schema_version": 1,
            "kind": "passage_partial_box_exit_reproduction_v1_result",
            "date": "2026-11-08",
            "decision": (
                "mechanism_reproduced_representation_trial_justified"
                if passed
                else "mechanism_not_cleanly_reproduced"
            ),
            "gate": {"pass": passed, "checks": checks, "contract": GATE},
            "population": {
                "pairs": int(PROTOCOL["pair_count"]),
                "positive_worlds": len(positive_rows),
                "negative_worlds": len(negative_rows),
                "observable_positive_exits": len(observable_positive),
            },
            "supported_low_score_misses": {
                "count": len(supported_low),
                "by_route": dict(sorted(by_route.items())),
                "by_severity": dict(sorted(by_severity.items())),
                "max_threshold_margin": _quantiles(
                    [float(row["max_threshold_margin"]) for row in supported_low]
                ),
            },
            "negative_summary": {
                "settled_exit_events": negative_exit_events,
                "threshold_crossing_worlds": negative_threshold_crossing,
                "max_threshold_margin": _quantiles(
                    [float(row["max_threshold_margin"]) for row in negative_rows]
                ),
            },
            "positive_rows": positive_rows,
            "negative_rows": negative_rows,
            "interpretation": (
                "This result has diagnostic authority only. A pass can justify a fresh-seed "
                "synthetic representation trial; no real-derived parameter, threshold or "
                "settlement choice is authorized."
            ),
            "freeze": {
                "path": str(FREEZE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FREEZE),
            },
            "helper_sha256": sha256_file(Path(__file__)),
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "diagnostic seed consumed; do not reuse",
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
                "gate": result["gate"],
                "supported_low_score_misses": result["supported_low_score_misses"],
                "negative_summary": result["negative_summary"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
