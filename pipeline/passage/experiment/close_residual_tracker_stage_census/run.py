"""Fresh tracker-stage census for close P065 residual exits.

This information gate asks where close, observable exits missed by frozen P065
are lost between raw destination detections and published TrackTrack tracks.
Synthetic actor identity is attached only after detector and tracker outputs
exist. No identity enters Passage, the detector, or the tracker. This probe does
not change production settings or train a model.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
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
TRAINING_SOURCE = ROOT / "pipeline/passage/training/train.py"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-residual-tracker-stage-census-v1-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-residual-tracker-stage-census-v1-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-residual-tracker-stage-census-v1-20261104.json"
)

TECHNICAL_SEED = 2026119002
SCIENTIFIC_SEED = 2026119010
SCALE = 0.001
SOURCE_FPS = (15.0, 20.0, 30.0)
COUNTS = {
    "multi_crossing": 96,
    "continuous_stream": 0,
    "local_multiplicity": 96,
    "handoff_robustness": 8,
    "dense_crowd": 32,
    "tangential_edge_transfer": 32,
}
DATASET_WORKERS = 2
HORIZONS_MS = (500.0, 1000.0, 1500.0, 3000.0)
TRACK_CONTEXT_MS = 1500.0
CLOSE_EXIT_GAP_MS = 750.0
HIGH_TIER_CONFIDENCE = 0.25
NEW_TRACK_CONFIDENCE = 0.30
MIN_TRACK_LEN = 3

CLOSE_PATTERNS = {
    "local_multiplicity": {"local_double_exit"},
    "multi_crossing": {"triple_exit_close"},
}

GATE = {
    "close_residual_exits_min": 16,
    "local_close_residual_exits_min": 5,
    "multi_close_residual_exits_min": 8,
    "raw_destination_coverage_1500_min": 0.70,
    "tracker_stage_fraction_of_raw_supported_min": 0.50,
    "new_track_eligible_fraction_of_tracker_stage_min": 0.60,
    "tracker_addressable_fraction_of_close_residual_min": 0.35,
    "local_tracker_addressable_fraction_min": 0.25,
    "multi_tracker_addressable_fraction_min": 0.30,
    "failure": (
        "Do not tune tracker thresholds, confirmation length, support horizon, family "
        "counts, confidence tiers, close-gap labeling, or the consumed seed."
    ),
}


def _helper_sha256() -> str:
    """Bind helper text while ignoring checkout-only newline conversion."""
    text = Path(__file__).read_text(encoding="utf-8")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _resolved_counts(values: Mapping[str, int] = COUNTS):
    counts = scene_training.DEFAULT_COUNTS.scaled(SCALE)
    return replace(counts, **{key: int(value) for key, value in values.items()})


def _items(seed: int, values: Mapping[str, int] = COUNTS):
    items = build_curriculum(
        split="close-residual-tracker-stage-census",
        counts=_resolved_counts(values),
        base_seed=int(seed),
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
        raw_1500 = [
            row
            for row in raw_3000
            if abs(float(row["relative_ms"])) <= TRACK_CONTEXT_MS + 1e-9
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
                "raw_frame_count_1500": len(raw_1500),
                "raw_max_confidence_1500": max(
                    (float(row["confidence"]) for row in raw_1500),
                    default=None,
                ),
                "raw_new_track_eligible_frames_1500": sum(
                    float(row["confidence"]) > NEW_TRACK_CONFIDENCE
                    for row in raw_1500
                ),
                "raw_longest_high_tier_run_1500": _longest_high_run(raw_1500),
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
        "pattern": str(getattr(item.world, "pattern", "unknown")),
        "fps": fps,
        "truth_rows": truth_rows,
    }


def _metric(rows: Sequence[Mapping[str, Any]], predicate) -> float | None:
    if not rows:
        return None
    return sum(bool(predicate(row)) for row in rows) / len(rows)


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _population(
    *,
    seed: int,
    values: Mapping[str, int],
    workers: int,
    action: str,
) -> tuple[list[Any], list[dict[str, Any]], list[torch.Tensor], dict[str, Any]]:
    binding_before = source_bindings()
    with exclusive_heavy_job(ROOT, action=action):
        examples = scene_training.build_examples(
            split="close-residual-tracker-stage-census",
            scale=SCALE,
            seed=int(seed),
            multi_crossing=int(values["multi_crossing"]),
            continuous_stream=int(values["continuous_stream"]),
            local_multiplicity=int(values["local_multiplicity"]),
            handoff_robustness=int(values["handoff_robustness"]),
            dense_crowd=int(values["dense_crowd"]),
            tangential_edge_transfer=int(values["tangential_edge_transfer"]),
            dataset_workers=int(workers),
            source_fps_values=SOURCE_FPS,
        )
        items = _items(seed, values)
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=initialize_cpu_worker,
        ) as pool:
            sidecars = list(pool.map(_sidecar_for_item, items, chunksize=1))
        if {example.world_id for example in examples} != {
            row["world_id"] for row in sidecars
        }:
            raise RuntimeError("P065 example and detector sidecar world sets differ")
        model, _payload = scene_training._load_weights_for_decoder_recalibration(SOURCE)
        thresholds, peak_prominence = scene_training._decoder_settings_from_checkpoint(SOURCE)
        logits_rows = scene_training._logits_for_examples(
            model,
            examples,
            device=torch.device("cpu"),
        )
    require_stable_source_binding(binding_before)
    return examples, sidecars, logits_rows, {
        "thresholds": thresholds,
        "peak_prominence": peak_prominence,
        "owner_sources": binding_before,
    }


def _is_close_exit(truth: Any, exits: Sequence[Any]) -> bool:
    return any(
        other.key != truth.key
        and abs(float(other.timestamp_ms) - float(truth.timestamp_ms))
        <= CLOSE_EXIT_GAP_MS + 1e-9
        for other in exits
    )


def _residual_rows(
    examples: Sequence[Any],
    sidecars: Sequence[Mapping[str, Any]],
    logits_rows: Sequence[torch.Tensor],
    *,
    thresholds: Any,
    peak_prominence: float,
) -> list[dict[str, Any]]:
    sidecar_by_world = {str(row["world_id"]): row for row in sidecars}
    output: list[dict[str, Any]] = []
    for example, logits in zip(examples, logits_rows, strict=True):
        events = [
            event
            for event in scene_training._events_for_logits(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
            )
            if event.direction == "exit"
        ]
        observable_exits = [
            truth
            for truth in example.truth_events
            if truth.direction == "exit" and truth.key in example.observable_event_keys
        ]
        _pairs, _matched_events, matched_truth = train_owner._match_events_to_truth(
            events,
            observable_exits,
            event_association_ms=train_owner.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        matched_keys = {
            observable_exits[index].key for index in matched_truth
        }
        sidecar = sidecar_by_world[str(example.world_id)]
        truth_sidecar = {
            tuple(row["key"]): row for row in sidecar["truth_rows"]
        }
        pattern = str(sidecar["pattern"])
        family = str(example.family)
        for truth in observable_exits:
            if truth.key in matched_keys:
                continue
            row = truth_sidecar.get(tuple(truth.key))
            if row is None:
                raise RuntimeError(f"missing detector sidecar truth: {truth.key}")
            close_target = bool(
                family in CLOSE_PATTERNS
                and pattern in CLOSE_PATTERNS[family]
                and _is_close_exit(truth, observable_exits)
            )
            tangential_target = bool(
                family == "tangential_edge_transfer"
                and pattern == "tangential_edge_exit"
            )
            raw_seen = bool(row["raw_coverage"]["1500"])
            source_tracked = bool(row["source_tracked"])
            destination_tracked = bool(row["destination_tracked"])
            tracker_stage = bool(
                source_tracked and raw_seen and not destination_tracked
            )
            new_track_eligible = bool(
                int(row["raw_new_track_eligible_frames_1500"]) > 0
            )
            tracker_addressable = bool(tracker_stage and new_track_eligible)
            output.append(
                {
                    **row,
                    "world_id": str(example.world_id),
                    "family": family,
                    "pattern": pattern,
                    "fps": float(sidecar["fps"]),
                    "close_target": close_target,
                    "tangential_target": tangential_target,
                    "tracker_stage_loss": tracker_stage,
                    "new_track_eligible": new_track_eligible,
                    "tracker_addressable": tracker_addressable,
                    "confirmation_interrupted": bool(
                        tracker_addressable
                        and int(row["raw_longest_high_tier_run_1500"])
                        < MIN_TRACK_LEN
                    ),
                    "association_or_reassociation_loss": bool(
                        tracker_addressable
                        and int(row["raw_longest_high_tier_run_1500"])
                        >= MIN_TRACK_LEN
                    ),
                }
            )
    return output


def _stage_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    raw_supported = [
        row for row in rows if row["source_tracked"] and row["raw_coverage"]["1500"]
    ]
    tracker_stage = [row for row in rows if row["tracker_stage_loss"]]
    addressable = [row for row in rows if row["tracker_addressable"]]
    return {
        "residual_exits": len(rows),
        "source_tracked": sum(bool(row["source_tracked"]) for row in rows),
        "raw_destination_coverage_1500": _metric(
            rows, lambda row: row["raw_coverage"]["1500"]
        ),
        "destination_tracked_1500": _metric(
            rows, lambda row: row["destination_tracked"]
        ),
        "raw_supported_source_tracked": len(raw_supported),
        "tracker_stage_losses": len(tracker_stage),
        "tracker_stage_fraction_of_raw_supported": (
            len(tracker_stage) / len(raw_supported) if raw_supported else None
        ),
        "new_track_eligible_tracker_stage_losses": sum(
            bool(row["new_track_eligible"]) for row in tracker_stage
        ),
        "new_track_eligible_fraction_of_tracker_stage": _metric(
            tracker_stage, lambda row: row["new_track_eligible"]
        ),
        "tracker_addressable": len(addressable),
        "tracker_addressable_fraction": (
            len(addressable) / len(rows) if rows else None
        ),
        "confirmation_interrupted": sum(
            bool(row["confirmation_interrupted"]) for row in addressable
        ),
        "association_or_reassociation_loss": sum(
            bool(row["association_or_reassociation_loss"]) for row in addressable
        ),
        "raw_max_confidence_1500": {
            "median": _median(
                [
                    float(row["raw_max_confidence_1500"])
                    for row in rows
                    if row["raw_max_confidence_1500"] is not None
                ]
            )
        },
    }


def _summaries(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    close = [row for row in rows if row["close_target"]]
    tangential = [row for row in rows if row["tangential_target"]]
    return {
        "all_observable_residual_exits": _stage_summary(rows),
        "close": _stage_summary(close),
        "close_by_family": {
            family: _stage_summary([row for row in close if row["family"] == family])
            for family in ("local_multiplicity", "multi_crossing")
        },
        "tangential": _stage_summary(tangential),
    }


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    close = summary["close"]
    local = summary["close_by_family"]["local_multiplicity"]
    multi = summary["close_by_family"]["multi_crossing"]

    def at_least(row: Mapping[str, Any], name: str, minimum: float) -> bool:
        value = row.get(name)
        return value is not None and float(value) >= float(minimum)

    checks = {
        "close_population": int(close["residual_exits"])
        >= int(GATE["close_residual_exits_min"]),
        "local_population": int(local["residual_exits"])
        >= int(GATE["local_close_residual_exits_min"]),
        "multi_population": int(multi["residual_exits"])
        >= int(GATE["multi_close_residual_exits_min"]),
        "raw_destination_coverage": at_least(
            close,
            "raw_destination_coverage_1500",
            GATE["raw_destination_coverage_1500_min"],
        ),
        "tracker_stage_fraction": at_least(
            close,
            "tracker_stage_fraction_of_raw_supported",
            GATE["tracker_stage_fraction_of_raw_supported_min"],
        ),
        "new_track_eligible_fraction": at_least(
            close,
            "new_track_eligible_fraction_of_tracker_stage",
            GATE["new_track_eligible_fraction_of_tracker_stage_min"],
        ),
        "tracker_addressable_fraction": at_least(
            close,
            "tracker_addressable_fraction",
            GATE["tracker_addressable_fraction_of_close_residual_min"],
        ),
        "local_tracker_addressable_fraction": at_least(
            local,
            "tracker_addressable_fraction",
            GATE["local_tracker_addressable_fraction_min"],
        ),
        "multi_tracker_addressable_fraction": at_least(
            multi,
            "tracker_addressable_fraction",
            GATE["multi_tracker_addressable_fraction_min"],
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


SMOKE_COUNTS = {
    "multi_crossing": 12,
    "continuous_stream": 0,
    "local_multiplicity": 12,
    "handoff_robustness": 4,
    "dense_crowd": 4,
    "tangential_edge_transfer": 4,
}


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    examples, sidecars, logits_rows, runtime = _population(
        seed=TECHNICAL_SEED,
        values=SMOKE_COUNTS,
        workers=1,
        action="close-residual-tracker-stage-smoke",
    )
    rows = _residual_rows(
        examples,
        sidecars,
        logits_rows,
        thresholds=runtime["thresholds"],
        peak_prominence=runtime["peak_prominence"],
    )
    result = {
        "schema_version": 1,
        "kind": "passage_close_residual_tracker_stage_census_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(examples),
        "helper_sha256": _helper_sha256(),
        "helper_binding_policy": "utf8_text_newlines_normalized_to_lf",
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "checkpoint_sha256": sha256_file(SOURCE),
        "summary": _summaries(rows),
        "policy": (
            "Technical-only plumbing smoke. Its rates are not scientific evidence and "
            "must not tune the frozen stage definitions, gates, or family counts."
        ),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def _freeze_payload() -> dict[str, Any]:
    if not SMOKE.is_file():
        raise FileNotFoundError("technical smoke must exist before freeze")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = _helper_sha256()
    training_sha = sha256_file(TRAINING_SOURCE)
    if smoke.get("seed") != TECHNICAL_SEED:
        raise RuntimeError("technical smoke seed changed")
    if (
        smoke.get("helper_sha256") != helper_sha
        or smoke.get("training_source_sha256") != training_sha
    ):
        raise RuntimeError("technical smoke bindings changed")
    return {
        "schema_version": 1,
        "kind": "passage_close_residual_tracker_stage_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_scientific_generation",
        "question": (
            "Among fresh observable close exits missed by P065, how often does the "
            "truth actor reach raw destination detections but fail TrackTrack "
            "publication despite at least one production-new-track-eligible frame?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_and_TrackTrack_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "protocol": {
            "seed": SCIENTIFIC_SEED,
            "counts": COUNTS,
            "source_fps": list(SOURCE_FPS),
            "track_context_ms": TRACK_CONTEXT_MS,
            "close_exit_gap_ms": CLOSE_EXIT_GAP_MS,
            "close_patterns": {
                key: sorted(value) for key, value in CLOSE_PATTERNS.items()
            },
            "high_tier_confidence": HIGH_TIER_CONFIDENCE,
            "new_track_confidence": NEW_TRACK_CONFIDENCE,
            "min_track_len": MIN_TRACK_LEN,
        },
        "gate": GATE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "helper_sha256": helper_sha,
        "helper_binding_policy": "utf8_text_newlines_normalized_to_lf",
        "training_source": {
            "path": str(TRAINING_SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": training_sha,
        },
        "owner_sources": source_bindings(),
        "prior_evidence": {
            "close_family_projectability": (
                "pipeline/passage/benchmark/receipts/"
                "close-family-projectable-p065-census-20261104.json"
            ),
            "scene_assignment_closure": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-scene-proposal-census-v1-20261104.json"
            ),
            "rendered_tracker_admission": (
                "pipeline/passage/benchmark/receipts/"
                "rendered-body-clear-tangential-tracker-admission-diagnosis-20261104.json"
            ),
        },
        "technical_provenance": {
            "retired_seed": 2026119000,
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "close-residual-tracker-stage-census-v1-smoke-binding-rejection-"
                "20261104.json"
            ),
            "reason": (
                "The first technical smoke used raw helper-byte hashing. Windows "
                "checkout newline conversion made that hash differ from the committed "
                "helper blob. It was rejected before scientific generation."
            ),
        },
        "identity_policy": (
            "Synthetic actor identity is scorer-only after raw detector and tracker "
            "outputs exist. Numeric tracker IDs are not model inputs or learned "
            "features. This census adds no recognition or cross-camera re-ID."
        ),
        "if_passes": (
            "Authorize one separately frozen tracker confirmation/reassociation "
            "candidate on fresh synthetic development data. P065 must remain exact, "
            "and dense crowd, handoff, duplicates, direction and multiplicity remain "
            "hard vetoes before any holdout or reviewed-real replay."
        ),
        "if_fails": (
            "Do not tune this census or add another Passage residual assignment head. "
            "Tracker confirmation is not a large enough owner of the close residual "
            "population under this protocol."
        ),
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "gate",
        "helper_sha256",
        "training_source",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"tracker-stage census freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != freeze["helper_sha256"]
        or smoke.get("training_source_sha256")
        != freeze["training_source"]["sha256"]
    ):
        raise RuntimeError("tracker-stage smoke does not match freeze")

    examples, sidecars, logits_rows, runtime = _population(
        seed=SCIENTIFIC_SEED,
        values=COUNTS,
        workers=DATASET_WORKERS,
        action="close-residual-tracker-stage-census",
    )
    rows = _residual_rows(
        examples,
        sidecars,
        logits_rows,
        thresholds=runtime["thresholds"],
        peak_prominence=runtime["peak_prominence"],
    )
    summary = _summaries(rows)
    gate = _gate(summary)
    counts = _resolved_counts()
    result = {
        "schema_version": 1,
        "kind": "passage_close_residual_tracker_stage_census",
        "date": "2026-11-04",
        "decision": (
            "tracker_stage_mechanism_pass"
            if gate["pass"]
            else "tracker_stage_mechanism_fail"
        ),
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_and_TrackTrack_retained",
        "checkpoint_sha256": sha256_file(SOURCE),
        "helper_sha256": _helper_sha256(),
        "helper_binding_policy": freeze["helper_binding_policy"],
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "counts": {
            key: int(getattr(counts, key)) for key in counts.__dataclass_fields__
        },
        "protocol": freeze["protocol"],
        "gate": gate,
        "summary": summary,
        "residual_rows": rows,
        "policy": freeze["identity_policy"],
        "owner_sources": runtime["owner_sources"],
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "decision": result["decision"],
                "gate": result["gate"],
                "summary": result["summary"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
