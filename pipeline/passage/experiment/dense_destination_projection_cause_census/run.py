"""Diagnose why dense synthetic exits lack destination-camera projection.

This deterministic, synthetic-only census uses fresh dense-crowd worlds and the
same temporal phase, camera-domain variation, source cadence, articulated body,
and projection owner as active Passage generation. It keeps only physical exit
truths that have normal inside/source projection shortly before the crossing.
For the destination side it compares the normal scene with counterfactual scene
copies that remove furniture, widen the partition opening, or remove both.

No detector, tracker, Passage score, threshold, decoder, learned feature, or
reviewed-real value is read. Synthetic actor IDs are scorer-only lookup keys.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training import train as train_owner
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.geometry import project_visible_body, recording_constrained_cameras
from pipeline.passage.training.motion import articulated_actor_frame, style_for_actor
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/dense-destination-projection-cause-census-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/dense-destination-projection-cause-census-20261104.json"
PRODUCTION = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"

SEED = 2026116190
DENSE_WORLDS = 96
SOURCE_FPS = (15.0, 20.0, 30.0)
SOURCE_WINDOW_MS = 1500.0
DESTINATION_HORIZONS_MS = (1500.0, 3000.0)
POPULATION_GATE = {
    "exit_truths_min": 36,
    "source_supported_exits_min": 30,
    "destination_projection_failures_1500_min": 8,
}


def _counts() -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        dense_crowd=DENSE_WORLDS,
    )


def _items():
    items = build_curriculum(
        split="dense-destination-projection-cause-census",
        counts=_counts(),
        base_seed=SEED,
    )
    return tuple(
        scene_training._apply_source_fps_domain_randomization(item, SOURCE_FPS)
        for item in items
    )


def _transparent_scene(scene):
    return replace(
        scene,
        doorway_min_x=-1000.0,
        doorway_max_x=1000.0,
        doorway_height=1000.0,
        furniture=(),
        obstacles=(),
    )


def _no_furniture_scene(scene):
    if scene.obstacles:
        raise RuntimeError("dense projection census expects the implicit partition scene")
    return replace(scene, furniture=())


def _wide_door_scene(scene):
    if scene.obstacles:
        raise RuntimeError("dense projection census expects the implicit partition scene")
    return replace(
        scene,
        doorway_min_x=-1000.0,
        doorway_max_x=1000.0,
        doorway_height=1000.0,
    )


def _projection(camera, body, scene) -> bool:
    return project_visible_body(camera, body.surface_points, scene) is not None


def _raw_surface_support(camera, body) -> dict[str, bool]:
    projected = [camera.project(point) for point in body.surface_points]
    front = [value for value in projected if value is not None]
    in_frame = [
        value
        for value in front
        if 0.0 <= float(value[0]) < float(camera.width)
        and 0.0 <= float(value[1]) < float(camera.height)
    ]
    return {
        "any_surface_in_front": bool(front),
        "any_surface_in_frame": bool(in_frame),
    }


def _timestamps(world, *, fps: float, role: str) -> list[float]:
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


def _window_rows(
    *,
    actor,
    style,
    timestamps: Sequence[float],
    truth_ms: float,
    before: bool,
    horizon_ms: float,
    camera,
    normal_scene,
    no_furniture_scene,
    wide_door_scene,
    transparent_scene,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
            rows.append(
                {
                    "relative_ms": delta,
                    "actor_frame": False,
                    "normal_projection": False,
                    "no_furniture_projection": False,
                    "wide_door_projection": False,
                    "transparent_projection": False,
                    "any_surface_in_front": False,
                    "any_surface_in_frame": False,
                    "center_x": None,
                    "center_y": None,
                }
            )
            continue
        raw_support = _raw_surface_support(camera, body)
        rows.append(
            {
                "relative_ms": delta,
                "actor_frame": True,
                "normal_projection": _projection(camera, body, normal_scene),
                "no_furniture_projection": _projection(camera, body, no_furniture_scene),
                "wide_door_projection": _projection(camera, body, wide_door_scene),
                "transparent_projection": _projection(camera, body, transparent_scene),
                **raw_support,
                "center_x": float(body.center[0]),
                "center_y": float(body.center[1]),
            }
        )
    return rows


def _any(rows: Sequence[Mapping[str, Any]], key: str) -> bool:
    return any(bool(row[key]) for row in rows)


def _loss_cause(rows: Sequence[Mapping[str, Any]]) -> str:
    if not _any(rows, "actor_frame"):
        return "actor_lifetime_or_state_absent"
    if _any(rows, "normal_projection"):
        return "destination_visible"
    if not _any(rows, "transparent_projection"):
        if not _any(rows, "any_surface_in_front"):
            return "behind_camera"
        if not _any(rows, "any_surface_in_frame"):
            return "outside_image_frustum"
        return "insufficient_image_support"
    furniture_restores = _any(rows, "no_furniture_projection")
    door_restores = _any(rows, "wide_door_projection")
    if furniture_restores and not door_restores:
        return "furniture_occlusion"
    if door_restores and not furniture_restores:
        return "partition_or_doorway_occlusion"
    if furniture_restores and door_restores:
        return "scene_occlusion_either_removal_restores"
    return "combined_scene_occlusion"


def _range(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, float | None]:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return {
        "min": None if not values else min(values),
        "max": None if not values else max(values),
    }


def _require_freeze() -> Mapping[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = {
        "helper_sha256": sha256_file(Path(__file__)),
        "seed": SEED,
        "dense_worlds": DENSE_WORLDS,
        "source_fps": list(SOURCE_FPS),
        "source_window_ms": SOURCE_WINDOW_MS,
        "destination_horizons_ms": list(DESTINATION_HORIZONS_MS),
        "population_gate": POPULATION_GATE,
    }
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"dense destination projection freeze mismatch: {key}")
    return freeze


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    freeze = _require_freeze()
    binding_before = source_bindings()
    records: list[dict[str, Any]] = []
    exit_truths = 0
    with exclusive_heavy_job(ROOT, action="dense-destination-projection-cause-census"):
        for item in _items():
            prepared = apply_temporal_phase(
                item,
                profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE,
            )
            world = train_owner._as_crowded_world(prepared)
            if world.scene.obstacles:
                raise RuntimeError("dense projection census found explicit scene obstacles")
            options = item.observation_options or {}
            cameras = recording_constrained_cameras(scene=world.scene)
            cameras = camera_domain_variants(
                cameras,
                options.get("camera", {}),
                world_seed=world.seed,
                scene=world.scene,
            )
            fps = float(options.get("fps", 30.0))
            inside_times = _timestamps(world, fps=fps, role="inside")
            outside_times = _timestamps(world, fps=fps, role="outside")
            actors = {str(actor.actor_id): actor for actor in world.actors}
            no_furniture = _no_furniture_scene(world.scene)
            wide_door = _wide_door_scene(world.scene)
            transparent = _transparent_scene(world.scene)
            for truth in train_owner._truth_events(item):
                if str(truth.direction) != "exit":
                    continue
                exit_truths += 1
                actor = actors[str(truth.actor_id)]
                style = style_for_actor(world_seed=world.seed, actor_id=str(actor.actor_id))
                source_rows = _window_rows(
                    actor=actor,
                    style=style,
                    timestamps=inside_times,
                    truth_ms=float(truth.timestamp_ms),
                    before=True,
                    horizon_ms=SOURCE_WINDOW_MS,
                    camera=cameras["inside"],
                    normal_scene=world.scene,
                    no_furniture_scene=no_furniture,
                    wide_door_scene=wide_door,
                    transparent_scene=transparent,
                )
                if not _any(source_rows, "normal_projection"):
                    continue
                horizon_rows: dict[str, Any] = {}
                for horizon in DESTINATION_HORIZONS_MS:
                    rows = _window_rows(
                        actor=actor,
                        style=style,
                        timestamps=outside_times,
                        truth_ms=float(truth.timestamp_ms),
                        before=False,
                        horizon_ms=horizon,
                        camera=cameras["outside"],
                        normal_scene=world.scene,
                        no_furniture_scene=no_furniture,
                        wide_door_scene=wide_door,
                        transparent_scene=transparent,
                    )
                    horizon_rows[str(int(horizon))] = {
                        "cause": _loss_cause(rows),
                        "actor_frame": _any(rows, "actor_frame"),
                        "normal_projection": _any(rows, "normal_projection"),
                        "transparent_projection": _any(rows, "transparent_projection"),
                        "any_surface_in_front": _any(rows, "any_surface_in_front"),
                        "any_surface_in_frame": _any(rows, "any_surface_in_frame"),
                        "center_x": _range(rows, "center_x"),
                        "center_y": _range(rows, "center_y"),
                    }
                records.append(
                    {
                        "world_id": str(world.world_id),
                        "pattern": str(world.pattern),
                        "actor_id": str(actor.actor_id),
                        "truth_timestamp_ms": float(truth.timestamp_ms),
                        "fps": fps,
                        "source_normal_projection": True,
                        "destination": horizon_rows,
                    }
                )
    require_stable_source_binding(binding_before)

    by_horizon: dict[str, Any] = {}
    for horizon in DESTINATION_HORIZONS_MS:
        key = str(int(horizon))
        causes = Counter(str(row["destination"][key]["cause"]) for row in records)
        failures = sum(
            count for cause, count in causes.items() if cause != "destination_visible"
        )
        by_horizon[key] = {
            "causes": dict(sorted(causes.items())),
            "projection_failures": failures,
            "projection_failure_fraction": (
                None if not records else failures / len(records)
            ),
        }
    checks = {
        "exit_truths": exit_truths >= int(POPULATION_GATE["exit_truths_min"]),
        "source_supported_exits": len(records)
        >= int(POPULATION_GATE["source_supported_exits_min"]),
        "destination_projection_failures_1500": by_horizon["1500"]["projection_failures"]
        >= int(POPULATION_GATE["destination_projection_failures_1500_min"]),
    }
    result = {
        "schema_version": 1,
        "kind": "passage_dense_destination_projection_cause_census",
        "date": "2026-11-04",
        "decision": (
            "diagnosis_complete"
            if all(checks.values())
            else "insufficient_population_stop_without_retuning"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "dense_worlds": DENSE_WORLDS,
        "source_fps": SOURCE_FPS,
        "source_window_ms": SOURCE_WINDOW_MS,
        "destination_horizons_ms": DESTINATION_HORIZONS_MS,
        "population_gate": POPULATION_GATE,
        "population_checks": checks,
        "exit_truths": exit_truths,
        "source_supported_exit_truths": len(records),
        "by_horizon": by_horizon,
        "records": records,
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "freeze_helper_sha256": freeze["helper_sha256"],
            "production_p065_sha256": sha256_file(PRODUCTION),
            "owner_sources": binding_before,
        },
        "policy": (
            "Diagnosis only. Uses source-supported physical exit truth and exact active "
            "camera/body projection with counterfactual scene occlusion removal. No detector, "
            "tracker, Passage score, threshold, decoder, model selection, or reviewed-real "
            "value is read. A population failure consumes seed 6190 and stops without tuning."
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
                "exit_truths": result["exit_truths"],
                "source_supported_exit_truths": result["source_supported_exit_truths"],
                "by_horizon": result["by_horizon"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
