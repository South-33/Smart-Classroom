"""Localize destination observation loss for frozen-P065 residual exits.

For a fresh synthetic population, select physical exit truths missed by P065
that still have tracked source-camera support but no tracked destination-camera
support. At the same destination timestamps, compare four nested stages:

1. the articulated body has a physically visible in-frame projection,
2. the configured synthetic visibility gate still allows that projection, and
3. the ideal detector eligibility rule still yields a candidate, and
4. the stressed/crowd production-shaped detector stream retains a raw candidate.

This is diagnosis only. Synthetic actor identity is used after observations are
generated to score stage coverage. It never enters Passage, detector, tracker,
or learned features. No threshold, model weight, decoder, or runtime behavior
is changed.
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
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.geometry import (
    project_visible_body,
    recording_constrained_cameras,
)
from pipeline.passage.training.motion import (
    MOTION_STRESS_STYLES,
    NORMAL_MOTION_STYLES,
    articulated_actor_frame,
)
from pipeline.passage.training.physical_worlds import ideal_detection
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.source_binding import require_stable_source_binding
from pipeline.passage.training.synthetic import (
    SyntheticCadenceProfile,
    SyntheticDetectorArtifactProfile,
    SyntheticPoseProfile,
    SyntheticVisibilityProfile,
    _actor_progress,
    _motion_styles_from_stream,
    camera_domain_variants,
    generate_passage_detection_stream,
    passage_detection_frame_count,
    runtime_track_replay,
)
from pipeline.passage.training.timing import (
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
)
from pipeline.passage.training.worlds import synthetic_observation_stress

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/destination-observation-stage-census-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/destination-observation-stage-census-20261104.json"

SEED = 2026116090
SCALE = 0.001
SOURCE_FPS = (15.0, 20.0, 30.0)
COUNTS = {
    "multi_crossing": 32,
    "continuous_stream": 16,
    "local_multiplicity": 64,
    "handoff_robustness": 0,
    "dense_crowd": 80,
    "tangential_edge_transfer": 96,
}
DATASET_WORKERS = 2
HORIZONS_MS = (500.0, 1000.0, 1500.0, 3000.0)
TRACK_CONTEXT_MS = 3000.0
HIGH_TIER_CONFIDENCE = 0.25
NEW_TRACK_CONFIDENCE = 0.30

POPULATION_GATE = {
    "target_trackerless_residual_exits_min": 12,
    "dense_targets_min": 4,
    "failure": "Insufficient fresh residual population for stage localization; consume the seed and stop without retuning counts.",
}


def _resolved_counts():
    counts = scene_training.DEFAULT_COUNTS.scaled(SCALE)
    return replace(counts, **{key: int(value) for key, value in COUNTS.items()})


def _items():
    items = build_curriculum(
        split="destination-observation-stage-census",
        counts=_resolved_counts(),
        base_seed=SEED,
    )
    return tuple(
        scene_training._apply_source_fps_domain_randomization(item, SOURCE_FPS)
        for item in items
    )


def _longest_high_run(frames: Sequence[dict[str, Any]]) -> int:
    best = 0
    current = 0
    previous_frame: int | None = None
    for row in frames:
        frame = int(row["frame_index"])
        confidence = float(row["confidence"])
        if confidence >= HIGH_TIER_CONFIDENCE and (
            previous_frame is None or frame == previous_frame + 1
        ):
            current += 1
        elif confidence >= HIGH_TIER_CONFIDENCE:
            current = 1
        else:
            current = 0
        best = max(best, current)
        previous_frame = frame
    return best


def _actor_raw_rows(
    stream: Mapping[str, Any],
    *,
    actor_id: str,
    center_ms: float,
    horizon_ms: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for frame_index, frame in enumerate(stream["frames"]):
        payload = frame["outside"]
        timestamp_ms = float(payload.get("source_timestamp_ms", 0.0))
        if abs(timestamp_ms - center_ms) > horizon_ms + 1e-9:
            continue
        for index, candidate_actor in enumerate(payload["actors"]):
            if str(candidate_actor) != str(actor_id):
                continue
            row = payload["rows"][index]
            output.append(
                {
                    "frame_index": frame_index,
                    "timestamp_ms": timestamp_ms,
                    "relative_ms": timestamp_ms - center_ms,
                    "confidence": float(row[4]),
                }
            )
    return output


def _tracked_actor_times(
    labels: Sequence[Mapping[str, Any]],
    *,
    actor_id: str,
    role: str,
    center_ms: float,
    horizon_ms: float,
) -> list[float]:
    output = []
    for label in labels:
        if str(label.get("camera_role")) != role:
            continue
        if str(actor_id) not in train_owner._scorer_sources(label):
            continue
        timestamp_ms = float(label["timestamp_ms"])
        if abs(timestamp_ms - center_ms) <= horizon_ms + 1e-9:
            output.append(timestamp_ms)
    return sorted(output)


def _competition(
    stream: Mapping[str, Any],
    *,
    actor_id: str,
    center_ms: float,
    horizon_ms: float,
) -> dict[str, Any]:
    maxima: dict[str, float] = {}
    for frame in stream["frames"]:
        payload = frame["outside"]
        timestamp_ms = float(payload.get("source_timestamp_ms", 0.0))
        if abs(timestamp_ms - center_ms) > horizon_ms + 1e-9:
            continue
        for index, candidate_actor in enumerate(payload["actors"]):
            key = str(candidate_actor)
            confidence = float(payload["rows"][index, 4])
            maxima[key] = max(maxima.get(key, 0.0), confidence)
    truth_score = maxima.get(str(actor_id))
    ordered = sorted(maxima.items(), key=lambda item: (-item[1], item[0]))
    rank = next(
        (index + 1 for index, (key, _score) in enumerate(ordered) if key == str(actor_id)),
        None,
    )
    return {
        "distinct_raw_actors": len(maxima),
        "confuser_actors": max(0, len(maxima) - int(str(actor_id) in maxima)),
        "truth_actor_max_confidence": truth_score,
        "truth_actor_rank_by_max_confidence": rank,
        "truth_actor_top1": rank == 1,
        "highest_confuser_confidence": max(
            (score for key, score in maxima.items() if key != str(actor_id)),
            default=None,
        ),
    }


def _destination_stage_rows(
    world,
    stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Any],
    visibility: SyntheticVisibilityProfile,
    actor_id: str,
    center_ms: float,
    horizon_ms: float,
) -> list[dict[str, Any]]:
    """Measure nested destination observation stages at the generated timestamps."""

    actors = {str(actor.actor_id): actor for actor in world.actors}
    actor = actors.get(str(actor_id))
    if actor is None:
        raise KeyError(f"unknown synthetic actor: {actor_id}")
    motion_styles = _motion_styles_from_stream(world, stream)
    style = motion_styles[str(actor_id)]
    camera = cameras["outside"]
    output: list[dict[str, Any]] = []
    for frame_index, frame in enumerate(stream["frames"]):
        payload = frame["outside"]
        timestamp_ms = float(payload.get("source_timestamp_ms", 0.0))
        if abs(timestamp_ms - float(center_ms)) > float(horizon_ms) + 1e-9:
            continue
        body = articulated_actor_frame(
            actor,
            timestamp_ms=timestamp_ms,
            style=style,
        )
        if body is None:
            continue
        projected = project_visible_body(camera, body.surface_points, world.scene)
        physical_projection = projected is not None
        visibility_allowed = visibility.allows(
            "outside",
            float(body.center[1]),
            actor_id=str(actor_id),
            actor_progress=_actor_progress(actor, timestamp_ms),
        )
        visibility_allowed_projection = bool(
            physical_projection and visibility_allowed
        )
        ideal_detector_candidate = bool(
            visibility_allowed_projection and len(ideal_detection(projected, camera))
        )
        raw_present = str(actor_id) in {
            str(value) for value in payload.get("actors", ())
        }
        output.append(
            {
                "frame_index": int(frame_index),
                "relative_ms": timestamp_ms - float(center_ms),
                "physical_projection": physical_projection,
                "visibility_allowed_projection": visibility_allowed_projection,
                "ideal_detector_candidate": ideal_detector_candidate,
                "raw_detector_candidate": bool(raw_present),
                "visible_fraction": (
                    None if projected is None else float(projected.visible_fraction)
                ),
                "clipped_height_fraction": (
                    None
                    if projected is None
                    else float(projected.clipped_height_fraction)
                ),
            }
        )
    return output


def _stage_coverage(
    rows: Sequence[Mapping[str, Any]],
    *,
    horizon_ms: float,
) -> dict[str, bool]:
    selected = [
        row
        for row in rows
        if abs(float(row["relative_ms"])) <= float(horizon_ms) + 1e-9
    ]
    return {
        "physical_projection": any(bool(row["physical_projection"]) for row in selected),
        "visibility_allowed_projection": any(
            bool(row["visibility_allowed_projection"]) for row in selected
        ),
        "ideal_detector_candidate": any(
            bool(row["ideal_detector_candidate"]) for row in selected
        ),
        "raw_detector_candidate": any(
            bool(row["raw_detector_candidate"]) for row in selected
        ),
    }


def _sidecar_for_item(item) -> dict[str, Any]:
    prepared = apply_temporal_phase(
        item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE
    )
    world = train_owner._as_crowded_world(prepared)
    options = item.observation_options or {}
    styles = {
        style.name: style
        for style in (*MOTION_STRESS_STYLES, *NORMAL_MOTION_STYLES)
    }
    cameras = recording_constrained_cameras(scene=world.scene)
    cameras = camera_domain_variants(
        cameras,
        options.get("camera", {}),
        world_seed=world.seed,
        scene=world.scene,
    )
    fps = float(options.get("fps", 30.0))
    pair_skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=passage_detection_frame_count(world, fps=fps),
        fps=fps,
        profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    visibility = SyntheticVisibilityProfile(**options.get("visibility", {}))
    artifact_profile = SyntheticDetectorArtifactProfile(
        **options.get("detector_artifacts", {})
    )
    if (
        artifact_profile.duplicate_probability != 0.0
        or artifact_profile.merge_probability != 0.0
    ):
        raise RuntimeError(
            "raw detector census requires an artifact-free tracker input"
        )
    stream = generate_passage_detection_stream(
        world,
        cameras=dict(cameras),
        scene=world.scene,
        fps=fps,
        stress_profile=replace(
            synthetic_observation_stress(world.seed),
            **options.get("detector", {}),
        ),
        pair_source_skew_ms=pair_skew,
        motion_styles={
            actor_id: styles[name]
            for actor_id, name in options.get("motion_styles", {}).items()
        }
        or None,
        visibility_profile=visibility,
    )
    _tape, labels = runtime_track_replay(
        world,
        stream,
        cameras=cameras,
        tracker_args=train_owner._tracker_args(train_owner.DEFAULT_TRACKER),
        scene=world.scene,
        pose_profile=SyntheticPoseProfile(**options.get("pose", {})),
        cadence_profile=SyntheticCadenceProfile(**options.get("cadence", {})),
        detector_artifact_profile=artifact_profile,
        visibility_profile=visibility,
        retire_tracks=True,
        include_pose=False,
    )
    truth_rows = []
    for truth in train_owner._truth_events(item):
        if truth.direction != "exit":
            continue
        stage_rows = _destination_stage_rows(
            world,
            stream,
            cameras=cameras,
            visibility=visibility,
            actor_id=str(truth.actor_id),
            center_ms=float(truth.timestamp_ms),
            horizon_ms=max(HORIZONS_MS),
        )
        raw_3000 = _actor_raw_rows(
            stream,
            actor_id=truth.actor_id,
            center_ms=float(truth.timestamp_ms),
            horizon_ms=3000.0,
        )
        source_tracked = _tracked_actor_times(
            labels,
            actor_id=truth.actor_id,
            role="inside",
            center_ms=float(truth.timestamp_ms),
            horizon_ms=TRACK_CONTEXT_MS,
        )
        destination_tracked = _tracked_actor_times(
            labels,
            actor_id=truth.actor_id,
            role="outside",
            center_ms=float(truth.timestamp_ms),
            horizon_ms=TRACK_CONTEXT_MS,
        )
        stage_coverage = {
            str(int(horizon)): _stage_coverage(stage_rows, horizon_ms=horizon)
            for horizon in HORIZONS_MS
        }
        physical_rows_1500 = [
            row
            for row in stage_rows
            if abs(float(row["relative_ms"])) <= 1500.0 + 1e-9
            and bool(row["physical_projection"])
        ]
        truth_rows.append(
            {
                "key": list(truth.key),
                "actor_id": str(truth.actor_id),
                "timestamp_ms": float(truth.timestamp_ms),
                "source_tracked": bool(source_tracked),
                "destination_tracked": bool(destination_tracked),
                "source_first_relative_ms": (
                    None if not source_tracked else source_tracked[0] - float(truth.timestamp_ms)
                ),
                "destination_first_relative_ms": (
                    None if not destination_tracked else destination_tracked[0] - float(truth.timestamp_ms)
                ),
                "stage_coverage": stage_coverage,
                "stage_frames_1500": {
                    "physical_projection": sum(
                        bool(row["physical_projection"])
                        for row in stage_rows
                        if abs(float(row["relative_ms"])) <= 1500.0 + 1e-9
                    ),
                    "visibility_allowed_projection": sum(
                        bool(row["visibility_allowed_projection"])
                        for row in stage_rows
                        if abs(float(row["relative_ms"])) <= 1500.0 + 1e-9
                    ),
                    "ideal_detector_candidate": sum(
                        bool(row["ideal_detector_candidate"])
                        for row in stage_rows
                        if abs(float(row["relative_ms"])) <= 1500.0 + 1e-9
                    ),
                    "raw_detector_candidate": sum(
                        bool(row["raw_detector_candidate"])
                        for row in stage_rows
                        if abs(float(row["relative_ms"])) <= 1500.0 + 1e-9
                    ),
                },
                "physical_projection_visible_fraction_1500": {
                    "min": (
                        None
                        if not physical_rows_1500
                        else min(float(row["visible_fraction"]) for row in physical_rows_1500)
                    ),
                    "median": (
                        None
                        if not physical_rows_1500
                        else sorted(float(row["visible_fraction"]) for row in physical_rows_1500)[
                            len(physical_rows_1500) // 2
                        ]
                    ),
                    "max": (
                        None
                        if not physical_rows_1500
                        else max(float(row["visible_fraction"]) for row in physical_rows_1500)
                    ),
                },
                "raw_frame_count_3000": len(raw_3000),
                "raw_first_relative_ms": (
                    None if not raw_3000 else float(raw_3000[0]["relative_ms"])
                ),
                "raw_max_confidence_3000": max(
                    (float(row["confidence"]) for row in raw_3000),
                    default=None,
                ),
                "raw_new_track_eligible_frames_3000": sum(
                    float(row["confidence"]) > NEW_TRACK_CONFIDENCE
                    for row in raw_3000
                ),
                "raw_longest_high_tier_run_3000": _longest_high_run(raw_3000),
                "competition_1500": _competition(
                    stream,
                    actor_id=truth.actor_id,
                    center_ms=float(truth.timestamp_ms),
                    horizon_ms=1500.0,
                ),
            }
        )
    return {
        "world_id": str(item.world.world_id),
        "family": str(item.family),
        "fps": fps,
        "truth_rows": truth_rows,
    }


def _metric(rows: Sequence[Mapping[str, Any]], predicate) -> float | None:
    if not rows:
        return None
    return sum(bool(predicate(row)) for row in rows) / len(rows)


def _loss_stage(row: Mapping[str, Any], *, horizon: str = "1500") -> str:
    coverage = row["stage_coverage"][horizon]
    if not bool(coverage["physical_projection"]):
        return "no_physical_projection"
    if not bool(coverage["visibility_allowed_projection"]):
        return "visibility_gate_removed"
    if not bool(coverage["ideal_detector_candidate"]):
        return "ideal_detector_eligibility_removed"
    if not bool(coverage["raw_detector_candidate"]):
        return "detector_stress_or_crowd_removed"
    return "raw_present_tracker_absent"


def _stage_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "targets": len(rows),
        "current_observable": sum(bool(row["current_observable"]) for row in rows),
        "coverage": {},
        "loss_stage_1500": dict(sorted(Counter(_loss_stage(row) for row in rows).items())),
    }
    for horizon in HORIZONS_MS:
        key = str(int(horizon))
        output["coverage"][key] = {
            stage: _metric(rows, lambda row, s=stage, k=key: row["stage_coverage"][k][s])
            for stage in (
                "physical_projection",
                "visibility_allowed_projection",
                "ideal_detector_candidate",
                "raw_detector_candidate",
            )
        }
    raw_present = [
        row
        for row in rows
        if row["stage_coverage"]["1500"]["raw_detector_candidate"]
    ]
    output["raw_truth_actor_top1_max_confidence_1500"] = _metric(
        raw_present,
        lambda row: row["competition_1500"]["truth_actor_top1"],
    )
    return output


def _require_freeze() -> Mapping[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = {
        "helper_sha256": sha256_file(Path(__file__)),
        "p065_sha256": sha256_file(SOURCE),
        "seed": SEED,
        "counts": COUNTS,
        "source_fps": list(SOURCE_FPS),
        "horizons_ms": list(HORIZONS_MS),
        "track_context_ms": TRACK_CONTEXT_MS,
        "population_gate": POPULATION_GATE,
    }
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"destination observation stage freeze mismatch: {key}")
    return freeze


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    freeze = _require_freeze()
    binding_before = source_bindings()
    counts = _resolved_counts()
    with exclusive_heavy_job(ROOT, action="destination-observation-stage-census"):
        examples = scene_training.build_examples(
            split="destination-observation-stage-census",
            scale=SCALE,
            seed=SEED,
            multi_crossing=COUNTS["multi_crossing"],
            continuous_stream=COUNTS["continuous_stream"],
            local_multiplicity=COUNTS["local_multiplicity"],
            handoff_robustness=COUNTS["handoff_robustness"],
            dense_crowd=COUNTS["dense_crowd"],
            tangential_edge_transfer=COUNTS["tangential_edge_transfer"],
            dataset_workers=DATASET_WORKERS,
            source_fps_values=SOURCE_FPS,
        )
        items = _items()
        with ProcessPoolExecutor(
            max_workers=DATASET_WORKERS,
            initializer=initialize_cpu_worker,
        ) as pool:
            sidecars = list(pool.map(_sidecar_for_item, items, chunksize=1))

        if {example.world_id for example in examples} != {
            row["world_id"] for row in sidecars
        }:
            raise RuntimeError("P065 example and detector sidecar world sets differ")
        sidecar_by_world = {row["world_id"]: row for row in sidecars}
        model, _payload = scene_training._load_weights_for_decoder_recalibration(SOURCE)
        thresholds, peak_prominence = scene_training._decoder_settings_from_checkpoint(SOURCE)
        logits_rows = scene_training._logits_for_examples(
            model,
            examples,
            device=torch.device("cpu"),
        )

    residual_rows = []
    for example, logits in zip(examples, logits_rows, strict=True):
        events = scene_training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        _pairs, _matched_events, matched_truth = train_owner._match_events_to_truth(
            events,
            example.truth_events,
            event_association_ms=train_owner.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        sidecar = sidecar_by_world[example.world_id]
        truth_sidecar = {
            tuple(row["key"]): row for row in sidecar["truth_rows"]
        }
        for truth_index, truth in enumerate(example.truth_events):
            if truth.direction != "exit" or truth_index in matched_truth:
                continue
            row = truth_sidecar.get(tuple(truth.key))
            if row is None:
                raise RuntimeError(f"missing detector sidecar truth: {truth.key}")
            residual_rows.append(
                {
                    **row,
                    "world_id": example.world_id,
                    "family": example.family,
                    "fps": sidecar["fps"],
                    "current_observable": truth.key in example.observable_event_keys,
                }
            )

    targets = [
        row
        for row in residual_rows
        if row["source_tracked"] and not row["destination_tracked"]
    ]
    by_family = {
        family: _stage_summary([row for row in targets if row["family"] == family])
        for family in sorted({row["family"] for row in targets})
    }
    overall = _stage_summary(targets)
    overall["p065_missed_exit_truths"] = len(residual_rows)
    overall["target_source_tracked_destination_untracked"] = len(targets)
    dense = by_family.get("dense_crowd", {"targets": 0})
    population_checks = {
        "target_population": len(targets)
        >= int(POPULATION_GATE["target_trackerless_residual_exits_min"]),
        "dense_population": int(dense.get("targets", 0))
        >= int(POPULATION_GATE["dense_targets_min"]),
    }
    stage_counts = Counter(_loss_stage(row) for row in targets)
    dominant_stage = (
        None
        if not stage_counts
        else max(stage_counts.items(), key=lambda item: (item[1], item[0]))[0]
    )
    result = {
        "schema_version": 1,
        "kind": "passage_destination_observation_stage_census",
        "date": "2026-11-04",
        "decision": (
            "diagnosis_complete"
            if all(population_checks.values())
            else "insufficient_population_stop_without_retuning"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "seed": SEED,
        "checkpoint_sha256": sha256_file(SOURCE),
        "source_fps": SOURCE_FPS,
        "counts": {key: int(getattr(counts, key)) for key in counts.__dataclass_fields__},
        "horizons_ms": HORIZONS_MS,
        "track_context_ms": TRACK_CONTEXT_MS,
        "tracker_confidence_reference": {
            "high_tier": HIGH_TIER_CONFIDENCE,
            "new_track": NEW_TRACK_CONFIDENCE,
            "note": "Descriptive only. These values are not tuned and do not define any stage coverage.",
        },
        "population_gate": POPULATION_GATE,
        "population_checks": population_checks,
        "dominant_loss_stage_1500": dominant_stage,
        "overall": overall,
        "by_family": by_family,
        "targets": targets,
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "freeze_helper_sha256": freeze["helper_sha256"],
            "owner_sources": binding_before,
        },
        "policy": (
            "Diagnosis only. Synthetic actor identity is scorer-only after observations exist. "
            "Physical projection is measured before the configured visibility gate; raw candidate "
            "presence is the unchanged production-shaped detector stream. The census changes no "
            "runtime tensor, tracker threshold, detector setting, Passage weight, decoder, or "
            "settlement rule and does not authorize a learned side channel."
        ),
    }
    require_stable_source_binding(binding_before)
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
                "dominant_loss_stage_1500": result["dominant_loss_stage_1500"],
                "overall": result["overall"],
                "by_family": result["by_family"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
