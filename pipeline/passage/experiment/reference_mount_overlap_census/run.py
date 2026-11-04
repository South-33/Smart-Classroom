"""Diagnose cross-view support under the recovered classroom mount geometry.

This synthetic-only census keeps one fresh dense physical population fixed and
reprojects each exit under three camera/visibility owners:

1. the active implicit-partition scene and centered lens placement;
2. the recovered STEP/LiDAR lens origins with the same implicit scene; and
3. the recovered lens origins plus the authored opaque walls / transparent glass.

The horizontal FOVs, reported yaw, source cadence, actor motion, and truth are
unchanged. Camera-domain randomization is disabled in every variant so the
nominal mount/scene geometry is the only camera-side change. No detector,
tracker, Passage score, reviewed-real value, threshold, or model-selection
signal is read.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training import train as train_owner
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.geometry import project_visible_body, recording_constrained_cameras
from pipeline.passage.training.motion import articulated_actor_frame, style_for_actor
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.synthetic import passage_detection_frame_count
from pipeline.passage.training.timing import (
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
)
from pipeline.passage.training.worlds import truth_for_crowded_world


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/reference-mount-overlap-census-v1-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/reference-mount-overlap-census-v1-20261104.json"
PRODUCTION = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"

SEED = 2026119490
DENSE_WORLDS = 96
SOURCE_FPS = (15.0, 20.0, 30.0)
WINDOW_MS = 1500.0
MATERIAL_DELTA = 0.10
POPULATION_GATE = {
    "exit_truths_min": 36,
    "current_source_supported_min": 30,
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
        split="reference-mount-overlap-census",
        counts=_counts(),
        base_seed=SEED,
    )
    return tuple(
        scene_training._apply_source_fps_domain_randomization(item, SOURCE_FPS)
        for item in items
    )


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


def _projection_times(
    *,
    actor,
    style,
    timestamps: Sequence[float],
    truth_ms: float,
    camera,
    scene,
) -> list[float]:
    result: list[float] = []
    for timestamp_ms in timestamps:
        relative_ms = float(timestamp_ms) - float(truth_ms)
        if not -WINDOW_MS - 1e-9 <= relative_ms <= WINDOW_MS + 1e-9:
            continue
        body = articulated_actor_frame(
            actor,
            timestamp_ms=float(timestamp_ms),
            style=style,
        )
        if body is None:
            continue
        if project_visible_body(camera, body.surface_points, scene) is not None:
            result.append(relative_ms)
    return result


def _variant_summary(
    *,
    actor,
    style,
    truth_ms: float,
    inside_times: Sequence[float],
    outside_times: Sequence[float],
    cameras: Mapping[str, Any],
    scene,
) -> dict[str, Any]:
    inside = _projection_times(
        actor=actor,
        style=style,
        timestamps=inside_times,
        truth_ms=truth_ms,
        camera=cameras["inside"],
        scene=scene,
    )
    outside = _projection_times(
        actor=actor,
        style=style,
        timestamps=outside_times,
        truth_ms=truth_ms,
        camera=cameras["outside"],
        scene=scene,
    )
    source_pre = [value for value in inside if value <= 1e-9]
    destination_post = [value for value in outside if value >= -1e-9]
    source_last = max(inside) if inside else None
    destination_first = min(outside) if outside else None
    handoff_gap_ms = (
        None
        if source_last is None or destination_first is None
        else float(destination_first) - float(source_last)
    )
    return {
        "source_pretruth_supported": bool(source_pre),
        "destination_posttruth_supported": bool(destination_post),
        "inside_projection_count": len(inside),
        "outside_projection_count": len(outside),
        "source_last_relative_ms": source_last,
        "destination_first_relative_ms": destination_first,
        "handoff_gap_ms": handoff_gap_ms,
        "dual_view_overlap": handoff_gap_ms is not None and handoff_gap_ms < 0.0,
        "dual_view_overlap_ge_500ms": handoff_gap_ms is not None and handoff_gap_ms <= -500.0,
    }


def _variant_cameras(*, world, reference_scene):
    current = recording_constrained_cameras(scene=world.scene)
    reference = recording_constrained_cameras(scene=reference_scene)
    return current, reference


def _aggregate(
    records: Sequence[Mapping[str, Any]],
    variant: str,
    *,
    current_source_supported_only: bool = False,
) -> dict[str, Any]:
    eligible = [
        record
        for record in records
        if (
            not current_source_supported_only
            or bool(record["variants"]["current_owner"]["source_pretruth_supported"])
        )
    ]
    rows = [record["variants"][variant] for record in eligible]
    source = [row for row in rows if row["source_pretruth_supported"]]
    destination = [row for row in rows if row["destination_posttruth_supported"]]
    destination_given_source = [
        row for row in source if row["destination_posttruth_supported"]
    ]
    gaps = [
        float(row["handoff_gap_ms"])
        for row in source
        if row["handoff_gap_ms"] is not None
    ]
    return {
        "records": len(rows),
        "cohort": (
            "current_owner_source_pretruth_supported"
            if current_source_supported_only
            else "all_exit_truths"
        ),
        "source_pretruth_supported": len(source),
        "source_pretruth_support_fraction": len(source) / len(rows) if rows else 0.0,
        "destination_posttruth_supported": len(destination),
        "destination_posttruth_support_fraction_on_cohort": (
            len(destination) / len(rows) if rows else 0.0
        ),
        "destination_posttruth_supported_given_source": len(destination_given_source),
        "destination_posttruth_support_fraction_given_source": (
            len(destination_given_source) / len(source) if source else 0.0
        ),
        "handoff_gap_supported": len(gaps),
        "handoff_gap_ms_median": None if not gaps else float(median(gaps)),
        "dual_view_overlap": sum(
            bool(row["dual_view_overlap"]) for row in source
        ),
        "dual_view_overlap_fraction_given_source": (
            sum(bool(row["dual_view_overlap"]) for row in source) / len(source)
            if source
            else 0.0
        ),
        "dual_view_overlap_fraction_on_cohort": (
            sum(bool(row["dual_view_overlap"]) for row in rows) / len(rows)
            if rows
            else 0.0
        ),
        "dual_view_overlap_ge_500ms": sum(
            bool(row["dual_view_overlap_ge_500ms"]) for row in source
        ),
        "dual_view_overlap_ge_500ms_fraction_given_source": (
            sum(bool(row["dual_view_overlap_ge_500ms"]) for row in source) / len(source)
            if source
            else 0.0
        ),
        "dual_view_overlap_ge_500ms_fraction_on_cohort": (
            sum(bool(row["dual_view_overlap_ge_500ms"]) for row in rows) / len(rows)
            if rows
            else 0.0
        ),
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "classroom_scene_sha256": sha256_file(ROOT / "pipeline/passage/training/classroom_scene.py"),
        "scene_json_sha256": sha256_file(ROOT / "pipeline/passage/training/scenes/classroom/scene.json"),
        "geometry_sha256": sha256_file(ROOT / "pipeline/passage/training/geometry.py"),
        "motion_sha256": sha256_file(ROOT / "pipeline/passage/training/motion.py"),
        "crowded_worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/crowded_worlds.py"),
        "train_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
        "production_p065_sha256": sha256_file(PRODUCTION),
    }


def _freeze_payload() -> dict[str, Any]:
    scene, cameras = reference_classroom()
    current = recording_constrained_cameras()
    return {
        "schema_version": 1,
        "kind": "passage_reference_mount_overlap_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_dense_projection_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "On the same fresh dense physical exits and unchanged optics, does the recovered "
            "STEP/LiDAR lens placement and explicit glass/wall sight geometry materially change "
            "destination projection support or ideal dual-view overlap versus the active centered-lens owner?"
        ),
        "protocol": {
            "seed": SEED,
            "dense_worlds": DENSE_WORLDS,
            "source_fps": list(SOURCE_FPS),
            "window_ms": WINDOW_MS,
            "material_delta": MATERIAL_DELTA,
            "camera_domain_randomization": "disabled for every variant to isolate nominal mount/scene geometry",
            "variants": {
                "current_owner": "active world scene + active centered lens placement",
                "recovered_origins_implicit_scene": (
                    "recovered lens origins + active implicit world scene; isolates mount placement"
                ),
                "recovered_owner": (
                    "recovered lens origins + authored opaque walls / transparent glass; synthetic furniture retained"
                ),
            },
            "current_nominal_origins": {
                role: list(camera.origin) for role, camera in current.items()
            },
            "recovered_nominal_origins": {
                role: list(camera.origin) for role, camera in cameras.items()
            },
            "hfov_deg_unchanged": {
                role: float(camera.hfov_deg) for role, camera in cameras.items()
            },
            "reference_scene_camera_origins": [
                [role, list(origin)] for role, origin in scene.camera_origins
            ],
            "population_gate": POPULATION_GATE,
            "effect_cohort": "exact records with current_owner source pre-truth projection support",
            "trajectory_physics_owner": (
                "active dense generator. Recovered variants are sight-only counterfactuals on the exact same trajectories; "
                "they are not a claim that those trajectories are collision-valid in the authored scene."
            ),
        },
        "bindings": _bindings(),
        "owner_sources": source_bindings(),
        "interpretation": (
            "Diagnosis only. A material effect is an absolute >=10 percentage-point change "
            "in destination support or dual-view overlap versus current_owner. This threshold "
            "is an engineering effect-size rule, not a reviewed-real target. A material result "
            "may justify a separately frozen training-owner qualification; it does not authorize "
            "camera calibration, model training, threshold changes, or reviewed-real selection."
        ),
    }


def _require_freeze() -> Mapping[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"reference mount freeze mismatch: {key}")
    return freeze


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    _require_freeze()
    source_before = source_bindings()
    reference_scene_base, _reference_cameras = reference_classroom()
    records: list[dict[str, Any]] = []
    exit_truths = 0

    with exclusive_heavy_job(ROOT, action="reference-mount-overlap-census"):
        for item in _items():
            prepared = apply_temporal_phase(
                item,
                profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE,
            )
            world = train_owner._as_crowded_world(prepared)
            options = item.observation_options or {}
            fps = float(options.get("fps", 30.0))
            inside_times = _timestamps(world, fps=fps, role="inside")
            outside_times = _timestamps(world, fps=fps, role="outside")
            reference_scene = replace(
                reference_scene_base,
                furniture=tuple(world.scene.furniture),
            )
            current_cameras, recovered_cameras = _variant_cameras(
                world=world,
                reference_scene=reference_scene,
            )
            actors = {str(actor.actor_id): actor for actor in world.actors}

            # Use truth from the same temporally phased physical world that is
            # projected below.  The pre-phase curriculum item's timestamps do
            # not share this clock.
            for truth in truth_for_crowded_world(world):
                if str(truth.direction) != "exit":
                    continue
                exit_truths += 1
                actor = actors[str(truth.actor_id)]
                style = style_for_actor(
                    world_seed=world.seed,
                    actor_id=str(actor.actor_id),
                )
                variants = {
                    "current_owner": _variant_summary(
                        actor=actor,
                        style=style,
                        truth_ms=float(truth.timestamp_ms),
                        inside_times=inside_times,
                        outside_times=outside_times,
                        cameras=current_cameras,
                        scene=world.scene,
                    ),
                    "recovered_origins_implicit_scene": _variant_summary(
                        actor=actor,
                        style=style,
                        truth_ms=float(truth.timestamp_ms),
                        inside_times=inside_times,
                        outside_times=outside_times,
                        cameras=recovered_cameras,
                        scene=world.scene,
                    ),
                    "recovered_owner": _variant_summary(
                        actor=actor,
                        style=style,
                        truth_ms=float(truth.timestamp_ms),
                        inside_times=inside_times,
                        outside_times=outside_times,
                        cameras=recovered_cameras,
                        scene=reference_scene,
                    ),
                }
                records.append(
                    {
                        "world_id": str(world.world_id),
                        "pattern": str(world.pattern),
                        "actor_id": str(actor.actor_id),
                        "truth_timestamp_ms": float(truth.timestamp_ms),
                        "fps": fps,
                        "variants": variants,
                    }
                )

    require_stable_source_binding(source_before)
    summaries = {
        variant: _aggregate(records, variant)
        for variant in (
            "current_owner",
            "recovered_origins_implicit_scene",
            "recovered_owner",
        )
    }
    paired_summaries = {
        variant: _aggregate(
            records,
            variant,
            current_source_supported_only=True,
        )
        for variant in (
            "current_owner",
            "recovered_origins_implicit_scene",
            "recovered_owner",
        )
    }
    current = paired_summaries["current_owner"]
    effects: dict[str, Any] = {}
    material = False
    for variant in ("recovered_origins_implicit_scene", "recovered_owner"):
        summary = paired_summaries[variant]
        destination_delta = (
            float(summary["destination_posttruth_support_fraction_on_cohort"])
            - float(current["destination_posttruth_support_fraction_on_cohort"])
        )
        overlap_delta = (
            float(summary["dual_view_overlap_fraction_on_cohort"])
            - float(current["dual_view_overlap_fraction_on_cohort"])
        )
        long_overlap_delta = (
            float(summary["dual_view_overlap_ge_500ms_fraction_on_cohort"])
            - float(current["dual_view_overlap_ge_500ms_fraction_on_cohort"])
        )
        local_material = max(
            abs(destination_delta),
            abs(overlap_delta),
            abs(long_overlap_delta),
        ) >= MATERIAL_DELTA
        material = material or local_material
        effects[variant] = {
            "destination_support_fraction_delta": destination_delta,
            "dual_view_overlap_fraction_delta": overlap_delta,
            "dual_view_overlap_ge_500ms_fraction_delta": long_overlap_delta,
            "material_effect": local_material,
        }

    checks = {
        "exit_truths": exit_truths >= POPULATION_GATE["exit_truths_min"],
        "current_source_supported": (
            summaries["current_owner"]["source_pretruth_supported"]
            >= POPULATION_GATE["current_source_supported_min"]
        ),
    }
    result = {
        "schema_version": 1,
        "kind": "passage_reference_mount_overlap_census",
        "date": "2026-11-04",
        "decision": (
            "material_camera_geometry_effect"
            if all(checks.values()) and material
            else "no_material_camera_geometry_effect"
            if all(checks.values())
            else "insufficient_population_stop_without_retuning"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "seed_disposition": "consumed_diagnosis_do_not_reuse",
        "dense_worlds": DENSE_WORLDS,
        "exit_truths": exit_truths,
        "population_gate": POPULATION_GATE,
        "population_checks": checks,
        "summaries": summaries,
        "paired_current_source_supported_summaries": paired_summaries,
        "effects_vs_current": effects,
        "records": records,
        "bindings": _bindings(),
        "policy": (
            "Synthetic geometry-only diagnosis. Physical trajectories, truth, FOVs, reported yaw, "
            "and cadence are shared across variants; camera-domain randomization is disabled. "
            "Recovered-scene variants are sight-only counterfactuals, not physically resimulated worlds. No detector, tracker, "
            "Passage score, reviewed-real value, threshold, decoder or learned feature is read."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True, allow_nan=False))
        return
    result = _run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "population_checks": result["population_checks"],
                "summaries": result["summaries"],
                "effects_vs_current": result["effects_vs_current"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
