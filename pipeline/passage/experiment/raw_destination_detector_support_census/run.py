"""Synthetic-only census of raw destination detector support for residual exits.

Target population: physical exit truths missed by frozen P065 that retain tracked
source-camera support but have no tracked destination-camera support inside the
canonical 3 s event-association window. For those truths, measure whether the
production-shaped raw destination detector stream still sees the scorer truth
actor, its confidence/run structure, and anonymous candidate competition.

Synthetic actor identity is attached only after detector/tracker outputs exist
and is used only for census labels. No identity enters Passage or learned
features. This probe does not change Passage, detector, tracker, thresholds, or
decoder settings.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training import train as train_owner
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.motion import MOTION_STRESS_STYLES, NORMAL_MOTION_STYLES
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
RESULT = ROOT / "pipeline/passage/benchmark/receipts/raw-destination-detector-support-census-20261104.json"

SEED = 2026115990
SCALE = 0.001
SOURCE_FPS = (15.0, 20.0, 30.0)
COUNTS = {
    "multi_crossing": 32,
    "continuous_stream": 16,
    "local_multiplicity": 64,
    "handoff_robustness": 0,
    "dense_crowd": 64,
    "tangential_edge_transfer": 48,
}
DATASET_WORKERS = 2
HORIZONS_MS = (500.0, 1000.0, 1500.0, 3000.0)
TRACK_CONTEXT_MS = 3000.0
HIGH_TIER_CONFIDENCE = 0.25
NEW_TRACK_CONFIDENCE = 0.30

GATE = {
    "target_trackerless_residual_exits_min": 12,
    "tangential_targets_min": 4,
    "dense_targets_min": 4,
    "raw_truth_actor_coverage_1500_min": 0.70,
    "tangential_raw_coverage_1500_min": 0.75,
    "dense_raw_coverage_1500_min": 0.50,
    "truth_actor_top1_max_confidence_1500_min": 0.70,
    "dense_truth_actor_top1_max_confidence_1500_min": 0.50,
    "failure": (
        "Reject before any raw-detector Passage side channel. Do not tune detector, "
        "tracker, support horizons, family counts, confidence tiers, or consumed seed."
    ),
}


def _resolved_counts():
    counts = scene_training.DEFAULT_COUNTS.scaled(SCALE)
    return replace(counts, **{key: int(value) for key, value in COUNTS.items()})


def _items():
    items = build_curriculum(
        split="raw-destination-detector-support-census",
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
        coverage = {
            str(int(horizon)): any(
                abs(float(row["relative_ms"])) <= horizon + 1e-9
                for row in raw_3000
            )
            for horizon in HORIZONS_MS
        }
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
                "raw_coverage": coverage,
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


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    binding_before = source_bindings()
    counts = _resolved_counts()
    with exclusive_heavy_job(ROOT, action="raw-destination-detector-support-census"):
        examples = scene_training.build_examples(
            split="raw-destination-detector-support-census",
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
    by_family = {}
    for family in sorted({row["family"] for row in targets}):
        family_rows = [row for row in targets if row["family"] == family]
        covered = [row for row in family_rows if row["raw_coverage"]["1500"]]
        by_family[family] = {
            "targets": len(family_rows),
            "raw_coverage_500": _metric(family_rows, lambda row: row["raw_coverage"]["500"]),
            "raw_coverage_1000": _metric(family_rows, lambda row: row["raw_coverage"]["1000"]),
            "raw_coverage_1500": _metric(family_rows, lambda row: row["raw_coverage"]["1500"]),
            "raw_coverage_3000": _metric(family_rows, lambda row: row["raw_coverage"]["3000"]),
            "truth_actor_top1_max_confidence_1500": _metric(
                covered,
                lambda row: row["competition_1500"]["truth_actor_top1"],
            ),
            "current_observable": sum(bool(row["current_observable"]) for row in family_rows),
        }

    covered_targets = [row for row in targets if row["raw_coverage"]["1500"]]
    overall = {
        "p065_missed_exit_truths": len(residual_rows),
        "target_source_tracked_destination_untracked": len(targets),
        "raw_coverage_500": _metric(targets, lambda row: row["raw_coverage"]["500"]),
        "raw_coverage_1000": _metric(targets, lambda row: row["raw_coverage"]["1000"]),
        "raw_coverage_1500": _metric(targets, lambda row: row["raw_coverage"]["1500"]),
        "raw_coverage_3000": _metric(targets, lambda row: row["raw_coverage"]["3000"]),
        "truth_actor_top1_max_confidence_1500": _metric(
            covered_targets,
            lambda row: row["competition_1500"]["truth_actor_top1"],
        ),
        "current_observable_targets": sum(bool(row["current_observable"]) for row in targets),
    }
    dense = by_family.get("dense_crowd", {"targets": 0})
    tangential = by_family.get("tangential_edge_transfer", {"targets": 0})

    checks = {
        "target_population": len(targets) >= int(GATE["target_trackerless_residual_exits_min"]),
        "tangential_population": int(tangential.get("targets", 0)) >= int(GATE["tangential_targets_min"]),
        "dense_population": int(dense.get("targets", 0)) >= int(GATE["dense_targets_min"]),
        "overall_raw_coverage_1500": overall["raw_coverage_1500"] is not None
        and float(overall["raw_coverage_1500"]) >= float(GATE["raw_truth_actor_coverage_1500_min"]),
        "tangential_raw_coverage_1500": tangential.get("raw_coverage_1500") is not None
        and float(tangential["raw_coverage_1500"]) >= float(GATE["tangential_raw_coverage_1500_min"]),
        "dense_raw_coverage_1500": dense.get("raw_coverage_1500") is not None
        and float(dense["raw_coverage_1500"]) >= float(GATE["dense_raw_coverage_1500_min"]),
        "overall_truth_actor_top1": overall["truth_actor_top1_max_confidence_1500"] is not None
        and float(overall["truth_actor_top1_max_confidence_1500"]) >= float(GATE["truth_actor_top1_max_confidence_1500_min"]),
        "dense_truth_actor_top1": dense.get("truth_actor_top1_max_confidence_1500") is not None
        and float(dense["truth_actor_top1_max_confidence_1500"]) >= float(GATE["dense_truth_actor_top1_max_confidence_1500_min"]),
    }
    result = {
        "schema_version": 1,
        "kind": "passage_raw_destination_detector_support_census",
        "date": "2026-11-04",
        "decision": (
            "eligible_for_separate_raw_detector_information_gate"
            if all(checks.values())
            else "reject_before_raw_detector_side_channel"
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
        "confidence_reference": {
            "high_tier": HIGH_TIER_CONFIDENCE,
            "new_track": NEW_TRACK_CONFIDENCE,
            "note": "References current tracker tiers for descriptive run metrics only; they are not tuned or used to define raw coverage.",
        },
        "gate": GATE,
        "acceptance": {"checks": checks, "pass": all(checks.values())},
        "overall": overall,
        "by_family": by_family,
        "targets": targets,
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "owner_sources": binding_before,
        },
        "policy": (
            "Synthetic actor identity is scorer-only after raw detector and tracker outputs exist. "
            "The census changes no runtime tensor, tracker threshold, detector setting, Passage "
            "weight, decoder, or settlement rule. A pass only permits a separately frozen "
            "information gate with real negative controls before any runtime side channel."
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
                "acceptance": result["acceptance"],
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
