"""Evaluate the actual production Passage runtime on synthetic tracked tapes.

Unlike ``evaluate-synthetic``, which scores one local lifecycle checkpoint, this
command replays each generated world through the live Passage state machine.
Synthetic truth is attached only after the runtime has emitted its events.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from smartcampus.passage.pilot_runtime import PassagePilotRuntime, load_track_checkpoint
from smartcampus.passage.retirement_residual_runtime import (
    PassageRetirementResidualRuntime,
)
from smartcampus.passage.scene_crossing import SceneCrossingRuntime

from .curriculum import DEFAULT_COUNTS, _truth, build_curriculum
from .failure_reconstruction import load_family_specs
from .runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from .resource_policy import initialize_cpu_worker, recommended_dataset_workers
from .source_binding import (
    artifact_bindings,
    require_stable_source_binding,
    require_stable_artifact_bindings,
    source_bindings,
)
from .timing import DEFAULT_TEMPORAL_PHASE_PROFILE, apply_temporal_phase
from .train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    DEFAULT_START_OBSERVE_SECONDS,
    TruthEvent,
    _match_events_to_truth,
    _score_settled_events,
    _zero_curriculum_counts,
    samples_for_world,
)


def _confidence_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return {"count": 0, "min": None, "p50": None, "max": None}
    middle = ordered[len(ordered) // 2]
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": middle,
        "max": ordered[-1],
    }


def _event_signature(payload: Mapping[str, Any]) -> str:
    parts = [str(payload.get("settlement") or "unknown")]
    for endpoint in ("source", "arrival"):
        row = payload.get(endpoint)
        if isinstance(row, Mapping):
            parts.append(f"{row.get('camera_role')}:{row.get('boundary')}")
    return "|".join(parts)


def _event_outcome_diagnostics(
    events,
    payloads: Sequence[Mapping[str, Any]],
    truth_events: Sequence[TruthEvent],
) -> dict[str, Any]:
    if len(events) != len(payloads):
        raise RuntimeError("runtime event payload count diverged from settled event count")
    _pairs, matched_events, _matched_truth = _match_events_to_truth(
        events,
        truth_events,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    grouped: dict[str, dict[str, list[float]]] = {}
    for index, payload in enumerate(payloads):
        signature = _event_signature(payload)
        outcome = "tp" if index in matched_events else "fp"
        grouped.setdefault(signature, {"tp": [], "fp": []})[outcome].append(
            float(payload.get("confidence") or 0.0)
        )
    return {
        signature: {
            "tp": _confidence_summary(rows["tp"]),
            "fp": _confidence_summary(rows["fp"]),
        }
        for signature, rows in sorted(grouped.items())
    }


def _runtime_kind(
    *,
    retirement_start_model: Path | None,
    scene_crossing_model: Path | None = None,
) -> str:
    if scene_crossing_model is not None:
        return "scene_crossing"
    return "retirement_residual" if retirement_start_model is not None else "pilot"


def _runtime_for_world(
    *,
    kind: str,
    parent_model: Path | None,
    world_id: str,
    retirement_start_model: Path | None,
    scene_boundary_model: Path | None = None,
    scene_cardinality_model: Path | None = None,
    scene_crossing_model: Path | None = None,
):
    if kind == "scene_crossing":
        if scene_crossing_model is None:
            raise RuntimeError("scene crossing model artifact was not resolved")
        return SceneCrossingRuntime(checkpoint_path=scene_crossing_model, run_id=world_id)
    if parent_model is None:
        raise RuntimeError(f"{kind} runtime requires a parent lifecycle model")
    if kind == "retirement_residual":
        if retirement_start_model is None:
            raise RuntimeError("retirement residual model artifact was not resolved")
        return PassageRetirementResidualRuntime(
            parent_model_path=parent_model,
            retirement_start_model_path=retirement_start_model,
            scene_boundary_model_path=scene_boundary_model,
            scene_cardinality_model_path=scene_cardinality_model,
            run_id=world_id,
            candidate_id="synthetic-runtime-evaluation",
        )
    if kind == "pilot":
        return PassagePilotRuntime(model_path=parent_model, run_id=world_id)
    raise RuntimeError(f"unsupported Passage runtime kind: {kind!r}")


def _truth_events(item) -> tuple[TruthEvent, ...]:
    prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
    return tuple(
        TruthEvent(
            world_id=str(item.world.world_id),
            family=str(item.family),
            actor_id=str(event.actor_id),
            direction=str(event.direction),
            timestamp_ms=float(event.timestamp_ms),
        )
        for event in _truth(prepared.world)
    )


FRAGMENTED_HANDOFF_MAX_SOURCE_GAP_MS = 700.0
FRAGMENTED_HANDOFF_MAX_DESTINATION_DELAY_MS = 1_500.0


def _event_payload(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "direction": event.get("direction"),
        "timestamp_ms": event.get("timestamp_ms"),
        "emitted_at_ms": event.get("emitted_at_ms"),
        "settlement": event.get("settlement"),
        "confidence": event.get("confidence"),
        "source": event.get("source"),
        "arrival": event.get("arrival"),
    }


def _prepare_worlds(
    items,
    *,
    start_observe_seconds: float,
    dataset_workers: int = 1,
    executor: ProcessPoolExecutor | None = None,
):
    """Build tracker/pose runtime tapes once so runtime comparisons reuse identical input."""

    if dataset_workers < 1:
        raise ValueError("dataset_workers must be positive")
    worker = partial(samples_for_world, start_observe_seconds=start_observe_seconds)
    owned_executor: ProcessPoolExecutor | None = None
    active_executor = executor
    if active_executor is None and dataset_workers > 1 and len(items) > 1:
        owned_executor = ProcessPoolExecutor(
            max_workers=dataset_workers,
            initializer=initialize_cpu_worker,
        )
        active_executor = owned_executor
    if active_executor is not None and len(items) > 1:
        builds = active_executor.map(worker, items, chunksize=1)
    else:
        builds = map(worker, items)
    try:
        prepared = []
        for item, build in zip(items, builds, strict=True):
            if build.tape is None:
                raise RuntimeError("synthetic world did not retain its runtime tape")
            world = getattr(item, "world", None)
            pattern = getattr(world, "pattern", None)
            if pattern in {
                "inside_fragmented_retreat_negative",
                "fragmented_exit_handoff",
            }:
                if world is None or len(world.actors) != 1:
                    raise RuntimeError(
                        "subject-fragmentation benchmark must contain one actor"
                    )
                actor_id = str(world.actors[0].actor_id)
                if ("inside", actor_id) not in build.fragmented_actor_camera_roles:
                    raise RuntimeError(
                        "subject-fragmentation benchmark did not split the actor "
                        "across multiple production SFSORT inside-camera IDs: "
                        f"world={world.world_id} pattern={pattern}"
                    )
            if pattern == "fragmented_exit_handoff":
                truth = _truth_events(item)
                if len(truth) != 1 or truth[0].direction != "exit":
                    raise RuntimeError(
                        "fragmented_exit_handoff must contain exactly one exit truth"
                    )
                truth_ms = float(truth[0].timestamp_ms)
                inside_ids_before_truth = {
                    int(row["local_track_id"])
                    for row in build.tape.observations
                    if str(row["camera_role"]) == "inside"
                    and float(row["timestamp_ms"]) <= truth_ms + 1e-9
                }
                if len(inside_ids_before_truth) < 2:
                    raise RuntimeError(
                        "fragmented_exit_handoff did not respawn the inside actor "
                        "before truth: "
                        f"world={world.world_id} ids={sorted(inside_ids_before_truth)}"
                    )
                inside_times_before_truth = [
                    float(row["timestamp_ms"])
                    for row in build.tape.observations
                    if str(row["camera_role"]) == "inside"
                    and float(row["timestamp_ms"]) <= truth_ms + 1e-9
                ]
                if not inside_times_before_truth:
                    raise RuntimeError(
                        "fragmented_exit_handoff produced no inside-camera evidence "
                        f"before truth: world={world.world_id}"
                    )
                source_gap_ms = truth_ms - max(inside_times_before_truth)
                if source_gap_ms > FRAGMENTED_HANDOFF_MAX_SOURCE_GAP_MS + 1e-9:
                    raise RuntimeError(
                        "fragmented_exit_handoff source fragment ended too early: "
                        f"world={world.world_id} gap_ms={source_gap_ms:.1f} "
                        f"max_ms={FRAGMENTED_HANDOFF_MAX_SOURCE_GAP_MS:.1f}"
                    )
                outside_times = [
                    float(row["timestamp_ms"])
                    for row in build.tape.observations
                    if str(row["camera_role"]) == "outside"
                    and float(row["timestamp_ms"]) >= truth_ms - 300.0
                ]
                if not outside_times:
                    raise RuntimeError(
                        "fragmented_exit_handoff produced no outside-camera evidence: "
                        f"world={world.world_id}"
                    )
                outside_delay_ms = min(outside_times) - truth_ms
                if (
                    outside_delay_ms
                    > FRAGMENTED_HANDOFF_MAX_DESTINATION_DELAY_MS + 1e-9
                ):
                    raise RuntimeError(
                        "fragmented_exit_handoff outside evidence arrives too late: "
                        f"world={world.world_id} delay_ms={outside_delay_ms:.1f} "
                        f"max_ms={FRAGMENTED_HANDOFF_MAX_DESTINATION_DELAY_MS:.1f}"
                    )
            prepared.append((item, build))
        return prepared
    finally:
        if owned_executor is not None:
            owned_executor.shutdown(wait=True, cancel_futures=True)


def _evaluate_worlds(
    prepared_items,
    *,
    parent_model: Path | None,
    start_observe_seconds: float,
    retirement_start_model: Path | None = None,
    scene_boundary_model: Path | None = None,
    scene_cardinality_model: Path | None = None,
    scene_crossing_model: Path | None = None,
) -> tuple[
    dict[str, Any],
    dict[str, int],
    dict[str, float | int],
    list[dict[str, Any]],
    dict[str, Any],
]:
    kind = _runtime_kind(
        retirement_start_model=retirement_start_model,
        scene_crossing_model=scene_crossing_model,
    )
    all_events = []
    all_event_payloads: list[Mapping[str, Any]] = []
    all_truth: list[TruthEvent] = []
    observable_keys: set[tuple[str, str, str, float]] = set()
    family_by_stream: dict[str, str] = {}
    pattern_totals: dict[str, dict[str, Counter[str]]] = {}
    runtime_counters: Counter[str] = Counter()
    runtime_state_maxima: dict[str, float | int] = {
        "primary_pending_boundary_evidence": 0,
        "scene_pending_boundary_evidence": 0,
        "buffered_primary_single_events": 0,
        "buffered_scene_events": 0,
        "combined_pending_event_items": 0,
        "scene_lifecycle_age_ms": 0.0,
    }
    failures: list[dict[str, Any]] = []

    for item, build in prepared_items:
        world_id = str(item.world.world_id)
        runtime = _runtime_for_world(
            kind=kind,
            parent_model=parent_model,
            world_id=world_id,
            retirement_start_model=retirement_start_model,
            scene_boundary_model=scene_boundary_model,
            scene_cardinality_model=scene_cardinality_model,
            scene_crossing_model=scene_crossing_model,
        )

        def observe_runtime_state(timestamp_ms: float, state: Mapping[str, Any]) -> None:
            residual = state.get("retirement_residual_policy") or {}
            scene = residual.get("scene_boundary") if isinstance(residual, Mapping) else None
            scene = scene if isinstance(scene, Mapping) else {}
            primary_pending = int(state.get("pending_boundary_evidence", 0) or 0)
            scene_pending = int(scene.get("pending_boundary_evidence", 0) or 0)
            buffered_singles = int(scene.get("buffered_primary_single_events", 0) or 0)
            buffered_scene = int(scene.get("buffered_scene_events", 0) or 0)
            pending = primary_pending + scene_pending + buffered_singles + buffered_scene
            values = {
                "primary_pending_boundary_evidence": primary_pending,
                "scene_pending_boundary_evidence": scene_pending,
                "buffered_primary_single_events": buffered_singles,
                "buffered_scene_events": buffered_scene,
                "combined_pending_event_items": pending,
            }
            for key, value in values.items():
                runtime_state_maxima[key] = max(int(runtime_state_maxima[key]), int(value))
            lifecycle_start = scene.get("lifecycle_start_ms")
            if isinstance(lifecycle_start, (int, float)):
                runtime_state_maxima["scene_lifecycle_age_ms"] = max(
                    float(runtime_state_maxima["scene_lifecycle_age_ms"]),
                    max(0.0, float(timestamp_ms) - float(lifecycle_start)),
                )

        snapshot = replay_runtime_tape(
            runtime,
            build.tape,
            on_advance=observe_runtime_state,
        )
        events = settled_events_from_snapshot(snapshot, stream_id=world_id)
        event_payloads = list(snapshot.get("events") or ())
        if len(events) != len(event_payloads):
            raise RuntimeError("runtime snapshot event conversion changed event cardinality")
        truth = _truth_events(item)
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", family))
        family_by_stream[world_id] = family
        all_events.extend(events)
        all_event_payloads.extend(event_payloads)
        all_truth.extend(truth)
        observable_keys.update(build.observable_event_keys)
        for key in (
            "decision_history_total",
            "positive_decision_total",
            "retirement_total",
            "retirement_start_fallback_total",
            "retirement_start_specialist_total",
            "retirement_start_specialist_positive_total",
            "suppressed_unpaired_outside_start_total",
            "suppressed_unpaired_outside_end_total",
            "event_history_total",
            "support_deferred_total",
            "support_confirmed_total",
            "support_expired_total",
            "counterflow_confirmed_total",
            "inference_total",
            "sample_total",
        ):
            runtime_counters[key] += int(snapshot.get(key, 0) or 0)
        for key, value in (snapshot.get("residual_counters") or {}).items():
            runtime_counters[f"residual.{key}"] += int(value)
        residual_policy = snapshot.get("retirement_residual_policy") or {}
        scene_policy = (
            residual_policy.get("scene_boundary")
            if isinstance(residual_policy, Mapping)
            else None
        )
        cardinality_policy = None
        if isinstance(scene_policy, Mapping):
            for key in (
                "rescue_total",
                "duplicate_suppressed_total",
                "primary_owned_suppressed_total",
                "outside_lifecycle_suppressed_total",
                "cardinality_single_veto_total",
                "cardinality_single_release_total",
                "prediction_total",
                "paired_event_total",
                "inference_total",
            ):
                runtime_counters[f"scene.{key}"] += int(scene_policy.get(key, 0) or 0)
            cardinality_policy = scene_policy.get("cardinality")
            if isinstance(cardinality_policy, Mapping):
                for key in (
                    "rescue_total",
                    "evaluation_total",
                    "low_confidence_total",
                    "ambiguous_candidate_total",
                    "duplicate_override_total",
                    "zero_veto_total",
                    "outside_scope_total",
                    "inference_total",
                ):
                    runtime_counters[f"scene.cardinality.{key}"] += int(
                        cardinality_policy.get(key, 0) or 0
                    )

        world_metrics = _score_settled_events(
            events,
            truth_events=truth,
            observable_event_keys=build.observable_event_keys,
            family_by_stream={world_id: family},
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        confusion = world_metrics["confusion"]
        pattern_counter = pattern_totals.setdefault(family, {}).setdefault(
            pattern,
            Counter(),
        )
        for key in ("tp", "fp", "fn"):
            pattern_counter[key] += int(confusion[key])
        if int(confusion["fp"]) or int(confusion["fn"]):
            failures.append(
                {
                    "world_id": world_id,
                    "family": family,
                    "pattern": pattern,
                    "confusion": confusion,
                    "duplicates": int(world_metrics["duplicates"]),
                    "wrong_direction": int(world_metrics["wrong_direction"]),
                    "truth": [
                        {
                            "actor_id": row.actor_id,
                            "direction": row.direction,
                            "timestamp_ms": row.timestamp_ms,
                            "observable_by_parent_window": row.key in build.observable_event_keys,
                        }
                        for row in truth
                    ],
                    "events": [_event_payload(row) for row in snapshot.get("events") or ()],
                    "support_counters": {
                        key: int(snapshot.get(key, 0) or 0)
                        for key in (
                            "support_deferred_total",
                            "support_confirmed_total",
                            "support_expired_total",
                            "counterflow_confirmed_total",
                            "pending_boundary_evidence",
                        )
                    },
                    "recent_decisions": list(snapshot.get("recent_decisions") or ()),
                    "recent_support_decisions": list(
                        snapshot.get("recent_support_decisions") or ()
                    ),
                    "recent_support_edges": list(
                        snapshot.get("recent_support_edges") or ()
                    ),
                    "residual_counters": dict(snapshot.get("residual_counters") or {}),
                    "scene_lifecycle_episodes": (
                        list(scene_policy.get("recent_lifecycle_episodes") or ())
                        if isinstance(scene_policy, Mapping)
                        else []
                    ),
                    "scene_counters": (
                        {
                            key: scene_policy.get(key)
                            for key in (
                                "rescue_total",
                                "duplicate_suppressed_total",
                                "primary_owned_suppressed_total",
                                "outside_lifecycle_suppressed_total",
                                "prediction_total",
                                "paired_event_total",
                                "pending_boundary_evidence",
                            )
                        }
                        if isinstance(scene_policy, Mapping)
                        else {}
                    ),
                    "scene_cardinality_counters": (
                        {
                            key: cardinality_policy.get(key)
                            for key in (
                                "rescue_total",
                                "evaluation_total",
                                "low_confidence_total",
                                "ambiguous_candidate_total",
                                "outside_scope_total",
                                "inference_total",
                            )
                        }
                        if isinstance(cardinality_policy, Mapping)
                        else {}
                    ),
                }
            )

    metrics = _score_settled_events(
        all_events,
        truth_events=all_truth,
        observable_event_keys=observable_keys,
        family_by_stream=family_by_stream,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    metrics = dict(metrics)
    metrics["by_pattern"] = {
        family: {
            pattern: dict(sorted(values.items()))
            for pattern, values in sorted(patterns.items())
        }
        for family, patterns in sorted(pattern_totals.items())
    }
    diagnostics = _event_outcome_diagnostics(all_events, all_event_payloads, all_truth)
    return (
        metrics,
        dict(sorted(runtime_counters.items())),
        runtime_state_maxima,
        failures,
        diagnostics,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m smartcampus.passage.training.synthetic_runtime_evaluation",
        description=(
            "Replay independent generated synthetic worlds through the actual production "
            "Passage runtime. Supply --retirement-start-model to evaluate retirement_residual."
        ),
    )
    parser.add_argument(
        "--parent-model",
        type=Path,
        help="legacy lifecycle parent; not needed for --scene-crossing-model",
    )
    parser.add_argument(
        "--include-parent-baseline",
        action="store_true",
        help="also replay the parent-only pilot runtime on the exact same worlds",
    )
    parser.add_argument("--scale", type=float, default=0.02)
    parser.add_argument(
        "--multi-crossing",
        type=int,
        default=0,
        help="add this many continuous multi-crossing worlds to the runtime population",
    )
    parser.add_argument(
        "--continuous-stream",
        type=int,
        default=0,
        help=(
            "add this many long worlds with persistent background activity and repeated "
            "interactions without resetting runtime state"
        ),
    )
    parser.add_argument(
        "--local-multiplicity",
        type=int,
        default=0,
        help=(
            "add this many tight same-direction pair and matched two-person confuser worlds"
        ),
    )
    parser.add_argument(
        "--handoff-robustness",
        type=int,
        default=0,
        help=(
            "add this many matched fragmented/pass-through handoff worlds that stress "
            "camera-local track discontinuity without cross-camera identity"
        ),
    )
    parser.add_argument("--family-spec", type=Path, action="append", default=[])
    parser.add_argument("--family-count", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=20260917)
    parser.add_argument(
        "--world-id",
        action="append",
        default=[],
        help=(
            "replay only the named deterministic world id; repeat for a focused failure set"
        ),
    )
    parser.add_argument(
        "--dataset-workers",
        type=int,
        default=recommended_dataset_workers(),
        help="parallel workers for deterministic tracker/pose tape preparation",
    )
    parser.add_argument(
        "--retirement-start-model",
        type=Path,
        help=(
            "evaluate the fixed retirement-residual candidate using this shorter-horizon "
            "synthetic checkpoint only when a track retires before the parent start decision"
        ),
    )
    parser.add_argument(
        "--scene-boundary-model",
        type=Path,
        help=(
            "add the paired camera-local scene-boundary residual to the "
            "retirement-residual runtime"
        ),
    )
    parser.add_argument(
        "--scene-cardinality-model",
        type=Path,
        help=(
            "add the anonymous partial-lifecycle cardinality residual on top of the "
            "paired scene-boundary residual"
        ),
    )
    parser.add_argument(
        "--scene-crossing-model",
        type=Path,
        help=(
            "evaluate the continuous joint two-camera scene crossing runtime instead of "
            "the lifecycle owner"
        ),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)

    kind = _runtime_kind(
        retirement_start_model=args.retirement_start_model,
        scene_crossing_model=args.scene_crossing_model,
    )
    if kind != "scene_crossing" and args.parent_model is None:
        parser.error("--parent-model is required for pilot/retirement-residual evaluation")
    if args.include_parent_baseline and args.parent_model is None:
        parser.error("--include-parent-baseline requires --parent-model")
    if args.scene_crossing_model is not None and any(
        value is not None
        for value in (
            args.retirement_start_model,
            args.scene_boundary_model,
            args.scene_cardinality_model,
        )
    ):
        parser.error(
            "--scene-crossing-model is a complete runtime and cannot be combined with "
            "retirement/scene residual models"
        )
    if args.scene_boundary_model is not None and kind != "retirement_residual":
        parser.error("--scene-boundary-model requires --retirement-start-model")
    if args.scene_cardinality_model is not None and args.scene_boundary_model is None:
        parser.error("--scene-cardinality-model requires --scene-boundary-model")
    if not math.isfinite(args.scale) or args.scale < 0.0:
        parser.error("--scale must be finite and non-negative")
    if args.family_count < 1:
        parser.error("--family-count must be positive")
    if args.multi_crossing < 0:
        parser.error("--multi-crossing must be non-negative")
    if args.continuous_stream < 0:
        parser.error("--continuous-stream must be non-negative")
    if args.local_multiplicity < 0:
        parser.error("--local-multiplicity must be non-negative")
    if args.handoff_robustness < 0:
        parser.error("--handoff-robustness must be non-negative")
    if args.dataset_workers < 1:
        parser.error("--dataset-workers must be positive")
    family_specs = load_family_specs(args.family_spec)
    if (
        args.scale == 0.0
        and not family_specs
        and args.multi_crossing == 0
        and args.continuous_stream == 0
        and args.local_multiplicity == 0
        and args.handoff_robustness == 0
    ):
        parser.error(
            "--scale 0 requires --family-spec, --multi-crossing, --continuous-stream "
            "--local-multiplicity, or --handoff-robustness"
        )

    # Bind source and model artifacts before doing any expensive work. Re-check
    # them before report emission so mixed-source results fail closed.
    runtime_source_sha256 = source_bindings()
    artifact_sha256 = artifact_bindings(
        parent_model=args.parent_model,
        retirement_start_model=args.retirement_start_model,
        scene_boundary_model=args.scene_boundary_model,
        scene_cardinality_model=args.scene_cardinality_model,
        scene_crossing_model=args.scene_crossing_model,
    )

    # Scene crossing has always trained/replayed from the fixed one-second
    # observation boundary and does not depend on the legacy parent checkpoint.
    parent_sha: str | None = None
    if kind == "scene_crossing":
        start_observe_seconds = DEFAULT_START_OBSERVE_SECONDS
        if args.parent_model is not None:
            _parent, _parent_metadata, parent_sha = load_track_checkpoint(args.parent_model)
    else:
        assert args.parent_model is not None
        _parent, parent_metadata, parent_sha = load_track_checkpoint(args.parent_model)
        start_observe_seconds = float(
            parent_metadata.get("start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS)
        )
    counts = (
        _zero_curriculum_counts()
        if args.scale == 0.0
        else DEFAULT_COUNTS.scaled(args.scale)
    )
    if args.multi_crossing:
        counts = replace(counts, multi_crossing=int(args.multi_crossing))
    if args.continuous_stream:
        counts = replace(counts, continuous_stream=int(args.continuous_stream))
    if args.local_multiplicity:
        counts = replace(counts, local_multiplicity=int(args.local_multiplicity))
    if args.handoff_robustness:
        counts = replace(counts, handoff_robustness=int(args.handoff_robustness))
    items = build_curriculum(
        split="production-runtime-synthetic-eval",
        counts=counts,
        base_seed=args.base_seed,
        family_specs=family_specs,
        family_count=args.family_count,
    )
    if args.world_id:
        requested = set(args.world_id)
        selected = [item for item in items if str(item.world.world_id) in requested]
        found = {str(item.world.world_id) for item in selected}
        missing = sorted(requested - found)
        if missing:
            parser.error(f"unknown --world-id values for this dataset: {missing}")
        items = selected

    total_started = time.perf_counter()
    phase = time.perf_counter()
    prepared_items = _prepare_worlds(
        items,
        start_observe_seconds=start_observe_seconds,
        dataset_workers=args.dataset_workers,
    )
    preparation_seconds = time.perf_counter() - phase

    started = time.perf_counter()
    (
        event_metrics,
        runtime_counters,
        runtime_state_maxima,
        failures,
        event_outcomes,
    ) = _evaluate_worlds(
        prepared_items,
        parent_model=args.parent_model,
        start_observe_seconds=start_observe_seconds,
        retirement_start_model=args.retirement_start_model,
        scene_boundary_model=args.scene_boundary_model,
        scene_cardinality_model=args.scene_cardinality_model,
        scene_crossing_model=args.scene_crossing_model,
    )
    candidate_seconds = time.perf_counter() - started

    parent_baseline = None
    parent_baseline_seconds = 0.0
    if args.include_parent_baseline:
        phase = time.perf_counter()
        (
            baseline_metrics,
            baseline_counters,
            baseline_state_maxima,
            baseline_failures,
            baseline_outcomes,
        ) = _evaluate_worlds(
            prepared_items,
            parent_model=args.parent_model,
            start_observe_seconds=start_observe_seconds,
            retirement_start_model=None,
            scene_boundary_model=None,
        )
        parent_baseline_seconds = time.perf_counter() - phase
        parent_baseline = {
            "event": baseline_metrics,
            "event_outcomes": baseline_outcomes,
            "runtime_counters": baseline_counters,
            "runtime_state_maxima": baseline_state_maxima,
            "failure_worlds": baseline_failures,
        }

    report = {
        "schema_version": 1,
        "mode": "passage-production-runtime-synthetic-evaluation",
        "bindings": {
            "runtime_source_sha256": runtime_source_sha256,
            "artifacts": artifact_sha256,
        },
        "runtime": {
            "kind": kind,
            "retirement_start_model": (
                None if args.retirement_start_model is None else str(args.retirement_start_model)
            ),
            "scene_boundary_model": (
                None if args.scene_boundary_model is None else str(args.scene_boundary_model)
            ),
            "scene_cardinality_model": (
                None
                if args.scene_cardinality_model is None
                else str(args.scene_cardinality_model)
            ),
            "scene_crossing_model": (
                None if args.scene_crossing_model is None else str(args.scene_crossing_model)
            ),
            "parent_model": (
                None
                if args.parent_model is None
                else {"path": str(args.parent_model), "sha256": parent_sha}
            ),
        },
        "dataset": {
            "data_origin": "synthetic_only",
            "split": "production-runtime-synthetic-eval",
            "scale": args.scale,
            "counts": asdict(counts),
            "base_seed": args.base_seed,
            "family_specs": family_specs,
            "family_count": args.family_count if family_specs else 0,
            "multi_crossing": int(args.multi_crossing),
            "continuous_stream": int(args.continuous_stream),
            "local_multiplicity": int(args.local_multiplicity),
            "handoff_robustness": int(args.handoff_robustness),
            "start_observe_seconds": start_observe_seconds,
            "worlds": len(items),
            "world_filter": list(args.world_id),
            "dataset_workers": args.dataset_workers,
            "note": (
                "Each world is regenerated deterministically once, then its retained production-"
                "shaped runtime tape is replayed through fresh runtime instances. Truth is "
                "attached only after event emission."
            ),
        },
        "evaluation": {
            "event": event_metrics,
            "event_outcomes": event_outcomes,
            "runtime_counters": runtime_counters,
            "runtime_state_maxima": runtime_state_maxima,
            "failure_worlds": failures,
            "observable_recall_scope": (
                "Observable keys use the parent lifecycle window contract. Total recall remains "
                "the primary full-runtime measure for residual recovery."
            ),
        },
        "parent_baseline": parent_baseline,
        "timing_seconds": {
            "preparation": preparation_seconds,
            "candidate": candidate_seconds,
            "parent_baseline": parent_baseline_seconds,
            "total": time.perf_counter() - total_started,
        },
    }
    require_stable_source_binding(runtime_source_sha256)
    require_stable_artifact_bindings(artifact_sha256)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.report is None:
        print(rendered)
        return
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(rendered + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(args.report.resolve()),
                "runtime": kind,
                "worlds": len(items),
                "event": {
                    key: value
                    for key, value in event_metrics.items()
                    if key in {
                        "truth_events",
                        "observable_truth_events",
                        "predicted_events",
                        "duplicates",
                        "wrong_direction",
                        "confusion",
                        "precision",
                        "recall",
                        "observable_recall",
                        "f1",
                    }
                },
                "parent_baseline_event": (
                    None
                    if parent_baseline is None
                    else {
                        key: value
                        for key, value in parent_baseline["event"].items()
                        if key in {
                            "predicted_events",
                            "duplicates",
                            "wrong_direction",
                            "confusion",
                            "precision",
                            "recall",
                            "observable_recall",
                            "f1",
                        }
                    }
                ),
                "failure_worlds": len(failures),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
