"""Test frozen P065 on naturally close, destination-projectable exits.

Fresh local-multiplicity and multi-crossing worlds are generated once. Each
world yields the normal production-shaped Passage example and a scorer-only
geometry sidecar from the same phased world, camera-domain draw, cadence, and
camera source skew. Exit truths are classified by physical inside/source and
outside/destination body projection and natural same-direction spacing. P065
never receives those support labels.

No model weights, decoder thresholds, tracker settings, camera settings, or
reviewed-real values are changed or selected here.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training import train as train_owner
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.geometry import project_visible_body, recording_constrained_cameras
from pipeline.passage.training.motion import articulated_actor_frame, style_for_actor
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.synthetic import camera_domain_variants, passage_detection_frame_count
from pipeline.passage.training.timing import (
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/close-family-projectable-p065-census-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/close-family-projectable-p065-census-20261104.json"

SEED = 2026116490
LOCAL_MULTIPLICITY_WORLDS = 64
MULTI_CROSSING_WORLDS = 64
SOURCE_FPS = (15.0, 20.0, 30.0)
SOURCE_WINDOW_MS = 1500.0
DESTINATION_WINDOW_MS = 1500.0
CLOSE_SAME_DIRECTION_MS = 750.0
DATASET_WORKERS = 2
POPULATION_GATE = {
    "source_destination_projectable_exits_min": 60,
    "close_source_destination_projectable_exits_min": 24,
    "local_close_source_destination_projectable_exits_min": 8,
    "multi_close_source_destination_projectable_exits_min": 8,
}
REPRODUCTION_GATE = {"close_source_destination_projectable_misses_min": 4}


def _counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=MULTI_CROSSING_WORLDS,
        local_multiplicity=LOCAL_MULTIPLICITY_WORLDS,
    )


def _items():
    items = build_curriculum(
        split="close-family-projectable-p065-census",
        counts=_counts(),
        base_seed=SEED,
    )
    return tuple(
        scene_training._apply_source_fps_domain_randomization(item, SOURCE_FPS)
        for item in items
    )


def _role_timestamps(world, *, fps: float, role: str) -> list[float]:
    frame_count = passage_detection_frame_count(world, fps=fps)
    skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=frame_count,
        fps=fps,
        profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    period_ms = 1000.0 / fps
    sign = 0.5 if role == "inside" else -0.5
    return [
        index * period_ms + sign * float(skew[index])
        for index in range(frame_count)
    ]


def _has_projection(
    *,
    actor,
    style,
    timestamps: Sequence[float],
    truth_ms: float,
    before: bool,
    horizon_ms: float,
    camera,
    scene,
) -> bool:
    for timestamp_ms in timestamps:
        delta = float(timestamp_ms) - float(truth_ms)
        if before:
            if not -float(horizon_ms) - 1e-9 <= delta <= 1e-9:
                continue
        elif not -1e-9 <= delta <= float(horizon_ms) + 1e-9:
            continue
        body = articulated_actor_frame(
            actor,
            timestamp_ms=float(timestamp_ms),
            style=style,
        )
        if body is None:
            continue
        if project_visible_body(camera, body.surface_points, scene) is not None:
            return True
    return False


def _support_sidecar(item) -> dict[str, Any]:
    prepared = apply_temporal_phase(
        item,
        profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE,
    )
    world = train_owner._as_crowded_world(prepared)
    options = item.observation_options or {}
    cameras = recording_constrained_cameras(scene=world.scene)
    cameras = camera_domain_variants(
        cameras,
        options.get("camera", {}),
        world_seed=world.seed,
        scene=world.scene,
    )
    fps = float(options.get("fps", 30.0))
    inside_times = _role_timestamps(world, fps=fps, role="inside")
    outside_times = _role_timestamps(world, fps=fps, role="outside")
    actors = {str(actor.actor_id): actor for actor in world.actors}
    truths = [truth for truth in train_owner._truth_events(item) if str(truth.direction) == "exit"]
    rows = []
    for truth in truths:
        actor = actors[str(truth.actor_id)]
        style = style_for_actor(world_seed=world.seed, actor_id=str(actor.actor_id))
        source = _has_projection(
            actor=actor,
            style=style,
            timestamps=inside_times,
            truth_ms=float(truth.timestamp_ms),
            before=True,
            horizon_ms=SOURCE_WINDOW_MS,
            camera=cameras["inside"],
            scene=world.scene,
        )
        destination = _has_projection(
            actor=actor,
            style=style,
            timestamps=outside_times,
            truth_ms=float(truth.timestamp_ms),
            before=False,
            horizon_ms=DESTINATION_WINDOW_MS,
            camera=cameras["outside"],
            scene=world.scene,
        )
        nearest_same_direction_ms = min(
            (
                abs(float(other.timestamp_ms) - float(truth.timestamp_ms))
                for other in truths
                if other.key != truth.key
            ),
            default=None,
        )
        rows.append(
            {
                "key": list(truth.key),
                "actor_id": str(truth.actor_id),
                "timestamp_ms": float(truth.timestamp_ms),
                "source_projectable": bool(source),
                "destination_projectable": bool(destination),
                "nearest_exit_ms": nearest_same_direction_ms,
                "close_same_direction": bool(
                    nearest_same_direction_ms is not None
                    and nearest_same_direction_ms <= CLOSE_SAME_DIRECTION_MS + 1e-9
                ),
            }
        )
    return {
        "world_id": str(world.world_id),
        "pattern": str(world.pattern),
        "fps": fps,
        "truths": rows,
    }


def _build_one(item):
    return scene_training._example_for_item(item), _support_sidecar(item)


def _truth_stratum(row: Mapping[str, Any]) -> str:
    source = bool(row["source_projectable"])
    destination = bool(row["destination_projectable"])
    close = bool(row["close_same_direction"])
    if not source:
        base = "no_source_projection"
    elif destination:
        base = "source_destination_projectable"
    else:
        base = "source_only"
    return f"{base}__{'close' if close else 'not_close'}"


def _world_support_class(rows: Sequence[Mapping[str, Any]]) -> str:
    if any(
        bool(row["source_projectable"])
        and bool(row["destination_projectable"])
        and bool(row["close_same_direction"])
        for row in rows
    ):
        return "has_close_source_destination_projectable_exit"
    if any(
        bool(row["source_projectable"])
        and bool(row["destination_projectable"])
        for row in rows
    ):
        return "has_source_destination_projectable_exit"
    if any(bool(row["source_projectable"]) for row in rows):
        return "source_only_exit_support"
    if rows:
        return "exit_without_source_projection"
    return "no_exit_truth"


def _score_subset(examples, events_by_world: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    events = []
    truth = []
    observable = set()
    family_by_stream = {}
    for example in examples:
        events.extend(events_by_world.get(example.world_id, ()))
        truth.extend(example.truth_events)
        observable.update(example.observable_event_keys)
        family_by_stream[example.world_id] = example.family
    return train_owner._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=train_owner.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _require_freeze() -> Mapping[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = {
        "helper_sha256": sha256_file(Path(__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "seed": SEED,
        "local_multiplicity_worlds": LOCAL_MULTIPLICITY_WORLDS,
        "multi_crossing_worlds": MULTI_CROSSING_WORLDS,
        "source_fps": list(SOURCE_FPS),
        "source_window_ms": SOURCE_WINDOW_MS,
        "destination_window_ms": DESTINATION_WINDOW_MS,
        "close_same_direction_ms": CLOSE_SAME_DIRECTION_MS,
        "population_gate": POPULATION_GATE,
        "reproduction_gate": REPRODUCTION_GATE,
    }
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"close family P065 freeze mismatch: {key}")
    return freeze


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    freeze = _require_freeze()
    binding_before = source_bindings()
    with exclusive_heavy_job(ROOT, action="close-family-projectable-p065-census"):
        items = _items()
        with ProcessPoolExecutor(
            max_workers=DATASET_WORKERS,
            initializer=initialize_cpu_worker,
        ) as pool:
            built = list(pool.map(_build_one, items, chunksize=1))
        examples = [row[0] for row in built]
        sidecars = [row[1] for row in built]
        model, _payload = scene_training._load_weights_for_decoder_recalibration(SOURCE)
        thresholds, peak_prominence = scene_training._decoder_settings_from_checkpoint(SOURCE)
        logits_rows = scene_training._logits_for_examples(
            model,
            examples,
            device=torch.device("cpu"),
        )
        events_by_world = {
            example.world_id: scene_training._events_for_logits(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
            )
            for example, logits in zip(examples, logits_rows, strict=True)
        }
    require_stable_source_binding(binding_before)

    if {example.world_id for example in examples} != {row["world_id"] for row in sidecars}:
        raise RuntimeError("Passage examples and support sidecars have different world sets")
    sidecar_by_world = {row["world_id"]: row for row in sidecars}

    truth_rows = []
    for example in examples:
        exit_truths = [truth for truth in example.truth_events if str(truth.direction) == "exit"]
        support_by_key = {
            tuple(row["key"]): row
            for row in sidecar_by_world[example.world_id]["truths"]
        }
        events = events_by_world[example.world_id]
        _pairs, _matched_events, matched_truth = train_owner._match_events_to_truth(
            events,
            example.truth_events,
            event_association_ms=train_owner.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        truth_index_by_key = {truth.key: index for index, truth in enumerate(example.truth_events)}
        for truth in exit_truths:
            support = support_by_key.get(tuple(truth.key))
            if support is None:
                raise RuntimeError(f"missing support row for {truth.key}")
            truth_index = truth_index_by_key[truth.key]
            truth_rows.append(
                {
                    **support,
                    "world_id": example.world_id,
                    "family": example.family,
                    "pattern": sidecar_by_world[example.world_id]["pattern"],
                    "fps": sidecar_by_world[example.world_id]["fps"],
                    "observable": truth.key in example.observable_event_keys,
                    "matched": truth_index in matched_truth,
                    "stratum": _truth_stratum(support),
                }
            )

    strata = {}
    for stratum in sorted({row["stratum"] for row in truth_rows}):
        rows = [row for row in truth_rows if row["stratum"] == stratum]
        tp = sum(bool(row["matched"]) for row in rows)
        observable_rows = [row for row in rows if row["observable"]]
        strata[stratum] = {
            "truths": len(rows),
            "tp": tp,
            "fn": len(rows) - tp,
            "recall": None if not rows else tp / len(rows),
            "observable_truths": len(observable_rows),
            "observable_tp": sum(bool(row["matched"]) for row in observable_rows),
            "observable_recall": (
                None
                if not observable_rows
                else sum(bool(row["matched"]) for row in observable_rows) / len(observable_rows)
            ),
        }

    example_by_world = {example.world_id: example for example in examples}
    worlds_by_class: dict[str, list[Any]] = defaultdict(list)
    for sidecar in sidecars:
        worlds_by_class[_world_support_class(sidecar["truths"])].append(
            example_by_world[sidecar["world_id"]]
        )
    world_class_metrics = {
        name: _score_subset(rows, events_by_world)
        for name, rows in sorted(worlds_by_class.items())
    }
    overall = _score_subset(examples, events_by_world)

    source_destination = [
        row
        for row in truth_rows
        if row["source_projectable"] and row["destination_projectable"]
    ]
    source_only = [
        row
        for row in truth_rows
        if row["source_projectable"] and not row["destination_projectable"]
    ]
    close_source_destination = [
        row for row in source_destination if row["close_same_direction"]
    ]
    local_close_source_destination = [
        row
        for row in close_source_destination
        if row["family"] == "local_multiplicity"
    ]
    multi_close_source_destination = [
        row
        for row in close_source_destination
        if row["family"] == "multi_crossing"
    ]
    checks = {
        "source_destination_projectable_exits": len(source_destination)
        >= int(POPULATION_GATE["source_destination_projectable_exits_min"]),
        "close_source_destination_projectable_exits": len(close_source_destination)
        >= int(POPULATION_GATE["close_source_destination_projectable_exits_min"]),
        "local_close_source_destination_projectable_exits": len(local_close_source_destination)
        >= int(POPULATION_GATE["local_close_source_destination_projectable_exits_min"]),
        "multi_close_source_destination_projectable_exits": len(multi_close_source_destination)
        >= int(POPULATION_GATE["multi_close_source_destination_projectable_exits_min"]),
    }
    close_projectable_misses = sum(not row["matched"] for row in close_source_destination)
    reproduction_checks = {
        "close_source_destination_projectable_misses": close_projectable_misses
        >= int(REPRODUCTION_GATE["close_source_destination_projectable_misses_min"]),
    }
    if not all(checks.values()):
        decision = "insufficient_population_stop_without_retuning"
    elif all(reproduction_checks.values()):
        decision = "close_projectable_failure_reproduced"
    else:
        decision = "close_projectable_failure_not_reproduced"
    family_metrics = {
        family: _score_subset(
            [example for example in examples if example.family == family],
            events_by_world,
        )
        for family in ("local_multiplicity", "multi_crossing")
    }
    result = {
        "schema_version": 1,
        "kind": "passage_close_family_projectable_p065_census",
        "date": "2026-11-04",
        "decision": decision,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "local_multiplicity_worlds": LOCAL_MULTIPLICITY_WORLDS,
        "multi_crossing_worlds": MULTI_CROSSING_WORLDS,
        "source_fps": SOURCE_FPS,
        "source_window_ms": SOURCE_WINDOW_MS,
        "destination_window_ms": DESTINATION_WINDOW_MS,
        "close_same_direction_ms": CLOSE_SAME_DIRECTION_MS,
        "population_gate": POPULATION_GATE,
        "population_checks": checks,
        "reproduction_gate": REPRODUCTION_GATE,
        "reproduction_checks": reproduction_checks,
        "population": {
            "exit_truths": len(truth_rows),
            "source_destination_projectable_exits": len(source_destination),
            "source_only_exits": len(source_only),
            "no_source_projection_exits": sum(not row["source_projectable"] for row in truth_rows),
            "close_source_destination_projectable_exits": len(close_source_destination),
            "local_close_source_destination_projectable_exits": len(local_close_source_destination),
            "multi_close_source_destination_projectable_exits": len(multi_close_source_destination),
            "close_source_destination_projectable_misses": close_projectable_misses,
        },
        "p065_decoder": {
            "thresholds": thresholds,
            "peak_prominence": peak_prominence,
        },
        "overall": overall,
        "truth_strata": strata,
        "family_metrics": family_metrics,
        "world_support_class_metrics": world_class_metrics,
        "truth_rows": truth_rows,
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "freeze_helper_sha256": freeze["helper_sha256"],
            "source_p065_sha256": sha256_file(SOURCE),
            "owner_sources": binding_before,
        },
        "policy": (
            "Diagnosis only. Physical support labels and close-spacing labels are scorer-only and "
            "never enter P065 inputs, thresholds, or settlement. The 750 ms close boundary is fixed "
            "from existing sub-second close synthetic families and the reproduced 688 ms dense pair; "
            "it is not a runtime threshold. Existing local-multiplicity and multi-crossing generators "
            "are unchanged. Seed 6490 is consumed regardless of outcome and no "
            "population, decoder, or support boundary may be tuned from this result."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "decision": result["decision"],
                "population_checks": result["population_checks"],
                "reproduction_checks": result["reproduction_checks"],
                "population": result["population"],
                "overall": {
                    "confusion": result["overall"]["confusion"],
                    "duplicates": result["overall"]["duplicates"],
                    "wrong_direction": result["overall"]["wrong_direction"],
                    "f1": result["overall"]["f1"],
                },
                "truth_strata": result["truth_strata"],
                "world_support_class_metrics": {
                    key: {
                        "confusion": value["confusion"],
                        "duplicates": value["duplicates"],
                        "wrong_direction": value["wrong_direction"],
                        "f1": value["f1"],
                    }
                    for key, value in result["world_support_class_metrics"].items()
                },
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
