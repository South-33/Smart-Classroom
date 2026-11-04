"""Diagnose source-width evolution under current versus recovered mount geometry.

This reuses the already-consumed dense population from the reference-mount
support census.  It has no new selection authority: the purpose is only to ask
whether recovered lens-front placement / authored sight geometry changes the
source-width shape that motivated the observation-fidelity branch.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training import train as train_owner
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.geometry import project_visible_body, recording_constrained_cameras
from pipeline.passage.training.motion import articulated_actor_frame, style_for_actor
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.timing import DEFAULT_TEMPORAL_PHASE_PROFILE, apply_temporal_phase
from pipeline.passage.training.worlds import truth_for_crowded_world


ROOT = Path(__file__).resolve().parents[4]
ANTECEDENT = ROOT / "pipeline/passage/benchmark/receipts/reference-mount-overlap-census-v1-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/reference-mount-source-width-diagnosis-v1-20261104.json"

SEED = 2026119490
DENSE_WORLDS = 96
SOURCE_FPS = (15.0, 20.0, 30.0)
CHECKPOINT_OFFSETS_MS = (-1500.0, -500.0, 0.0)
MATERIAL_MONOTONE_GAIN = 0.10


def _antecedent() -> Mapping[str, Any]:
    payload = json.loads(ANTECEDENT.read_text(encoding="utf-8"))
    if (
        payload.get("decision") != "no_material_camera_geometry_effect"
        or int(payload.get("seed", -1)) != SEED
        or int(payload.get("dense_worlds", -1)) != DENSE_WORLDS
        or not all((payload.get("population_checks") or {}).values())
    ):
        raise RuntimeError("reference-mount support antecedent changed")
    return payload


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


def _width_profile(*, actor, style, truth_ms: float, camera, scene) -> dict[str, Any]:
    widths: list[float | None] = []
    for offset_ms in CHECKPOINT_OFFSETS_MS:
        body = articulated_actor_frame(
            actor,
            timestamp_ms=float(truth_ms) + float(offset_ms),
            style=style,
        )
        if body is None:
            widths.append(None)
            continue
        projected = project_visible_body(camera, body.surface_points, scene)
        if projected is None:
            widths.append(None)
            continue
        widths.append(
            max(0.0, float(projected.bbox[2]) - float(projected.bbox[0]))
            / float(camera.width)
        )
    complete = all(value is not None and value > 1e-12 for value in widths)
    baseline, mid, center = widths
    return {
        "widths": widths,
        "complete": complete,
        "mid_ratio": None if not complete else float(mid) / float(baseline),
        "center_ratio": None if not complete else float(center) / float(baseline),
        "narrow_by_minus500": bool(complete and float(mid) < float(baseline)),
        "monotone_narrow": bool(
            complete and float(baseline) > float(mid) > float(center)
        ),
    }


def _aggregate(records: Sequence[Mapping[str, Any]], variant: str) -> dict[str, Any]:
    cohort = [row for row in records if row["variants"]["current_owner"]["complete"]]
    rows = [row["variants"][variant] for row in cohort]
    complete = [row for row in rows if row["complete"]]
    mid_ratios = [float(row["mid_ratio"]) for row in complete]
    center_ratios = [float(row["center_ratio"]) for row in complete]
    return {
        "cohort": "current_owner_complete_three_checkpoint_profile",
        "cohort_records": len(cohort),
        "complete_profiles": len(complete),
        "complete_fraction_on_cohort": len(complete) / len(cohort) if cohort else 0.0,
        "narrow_by_minus500": sum(bool(row["narrow_by_minus500"]) for row in rows),
        "narrow_by_minus500_fraction_on_cohort": (
            sum(bool(row["narrow_by_minus500"]) for row in rows) / len(cohort)
            if cohort
            else 0.0
        ),
        "monotone_narrow": sum(bool(row["monotone_narrow"]) for row in rows),
        "monotone_narrow_fraction_on_cohort": (
            sum(bool(row["monotone_narrow"]) for row in rows) / len(cohort)
            if cohort
            else 0.0
        ),
        "mid_ratio_median_complete": None if not mid_ratios else float(median(mid_ratios)),
        "center_ratio_median_complete": None if not center_ratios else float(median(center_ratios)),
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "antecedent_sha256": sha256_file(ANTECEDENT),
        "classroom_scene_sha256": sha256_file(ROOT / "pipeline/passage/training/classroom_scene.py"),
        "geometry_sha256": sha256_file(ROOT / "pipeline/passage/training/geometry.py"),
        "motion_sha256": sha256_file(ROOT / "pipeline/passage/training/motion.py"),
        "crowded_worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/crowded_worlds.py"),
        "train_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    antecedent = _antecedent()
    expected_keys = {
        (str(row["world_id"]), str(row["actor_id"]), round(float(row["truth_timestamp_ms"]), 6))
        for row in antecedent["records"]
    }
    reference_scene_base, recovered_cameras = reference_classroom()
    records: list[dict[str, Any]] = []

    for item in _items():
        prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
        world = train_owner._as_crowded_world(prepared)
        current_cameras = recording_constrained_cameras(scene=world.scene)
        reference_scene = replace(
            reference_scene_base,
            furniture=tuple(world.scene.furniture),
        )
        actors = {str(actor.actor_id): actor for actor in world.actors}
        for truth in truth_for_crowded_world(world):
            if str(truth.direction) != "exit":
                continue
            key = (
                str(world.world_id),
                str(truth.actor_id),
                round(float(truth.timestamp_ms), 6),
            )
            if key not in expected_keys:
                raise RuntimeError(f"consumed population key drifted: {key}")
            actor = actors[str(truth.actor_id)]
            style = style_for_actor(world_seed=world.seed, actor_id=str(actor.actor_id))
            records.append(
                {
                    "world_id": str(world.world_id),
                    "actor_id": str(actor.actor_id),
                    "truth_timestamp_ms": float(truth.timestamp_ms),
                    "variants": {
                        "current_owner": _width_profile(
                            actor=actor,
                            style=style,
                            truth_ms=float(truth.timestamp_ms),
                            camera=current_cameras["inside"],
                            scene=world.scene,
                        ),
                        "recovered_origins_implicit_scene": _width_profile(
                            actor=actor,
                            style=style,
                            truth_ms=float(truth.timestamp_ms),
                            camera=recovered_cameras["inside"],
                            scene=world.scene,
                        ),
                        "recovered_owner": _width_profile(
                            actor=actor,
                            style=style,
                            truth_ms=float(truth.timestamp_ms),
                            camera=recovered_cameras["inside"],
                            scene=reference_scene,
                        ),
                    },
                }
            )

    actual_keys = {
        (str(row["world_id"]), str(row["actor_id"]), round(float(row["truth_timestamp_ms"]), 6))
        for row in records
    }
    if actual_keys != expected_keys:
        raise RuntimeError("consumed population record set changed")

    summaries = {
        variant: _aggregate(records, variant)
        for variant in (
            "current_owner",
            "recovered_origins_implicit_scene",
            "recovered_owner",
        )
    }
    current = summaries["current_owner"]
    recovered = summaries["recovered_owner"]
    monotone_gain = (
        float(recovered["monotone_narrow_fraction_on_cohort"])
        - float(current["monotone_narrow_fraction_on_cohort"])
    )
    recovered_mid = recovered["mid_ratio_median_complete"]
    mechanism_supported = bool(
        recovered_mid is not None
        and float(recovered_mid) < 1.0
        and monotone_gain >= MATERIAL_MONOTONE_GAIN
    )
    result = {
        "schema_version": 1,
        "kind": "passage_reference_mount_source_width_diagnosis",
        "date": "2026-11-04",
        "decision": (
            "recovered_mount_source_width_mechanism_supported_diagnosis_only"
            if mechanism_supported
            else "recovered_mount_source_width_mechanism_not_supported"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "seed_disposition": "already_consumed_antecedent_diagnosis_only",
        "checkpoint_offsets_ms": list(CHECKPOINT_OFFSETS_MS),
        "criterion": {
            "recovered_mid_ratio_median_complete_lt": 1.0,
            "monotone_narrow_fraction_gain_min": MATERIAL_MONOTONE_GAIN,
            "selection_authority": "none_consumed_population_diagnosis_only",
        },
        "summaries": summaries,
        "effects_vs_current": {
            variant: {
                "monotone_narrow_fraction_delta": (
                    float(summaries[variant]["monotone_narrow_fraction_on_cohort"])
                    - float(current["monotone_narrow_fraction_on_cohort"])
                ),
                "narrow_by_minus500_fraction_delta": (
                    float(summaries[variant]["narrow_by_minus500_fraction_on_cohort"])
                    - float(current["narrow_by_minus500_fraction_on_cohort"])
                ),
            }
            for variant in ("recovered_origins_implicit_scene", "recovered_owner")
        },
        "records": records,
        "bindings": _bindings(),
        "policy": (
            "Diagnosis only on the exact already-consumed reference-mount population. "
            "No detector, tracker, Passage score, reviewed-real value, fitted camera value, "
            "or new seed is used. A positive result could justify only a separately frozen "
            "fresh confirmation."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    result = _run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "summaries": result["summaries"],
                "effects_vs_current": result["effects_vs_current"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
