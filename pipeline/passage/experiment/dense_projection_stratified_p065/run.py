"""Measure frozen P065 on dense exits by destination projection support.

This synthetic-only diagnostic keeps physical exit truth unchanged. It groups
fresh dense-crowd exits by whether the normal outside camera can physically
project the actor after crossing, then measures frozen P065 recall in each
support stratum. Close same-direction exits are reported separately.

The strata are diagnosis labels only. They do not remove truth from scoring,
change Passage, or authorize a support-aware production shortcut.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.training import scene_crossing as scene_training
from pipeline.passage.training import train as train_owner
from pipeline.passage.training.curriculum import build_curriculum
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/dense-projection-stratified-p065-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/dense-projection-stratified-p065-20261104.json"
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"

SEED = 2026116290
SCALE = 0.001
DENSE_WORLDS = 128
SOURCE_FPS = (15.0, 20.0, 30.0)
SOURCE_WINDOW_MS = 1500.0
DESTINATION_HORIZONS_MS = (1500.0, 3000.0)
CLOSE_SAME_DIRECTION_MS = 1500.0
DATASET_WORKERS = 2

POPULATION_GATE = {
    "source_projectable_exit_truths_min": 60,
    "destination_projectable_1500_min": 20,
    "destination_unprojectable_3000_min": 12,
    "close_exit_truths_min": 20,
}


def _resolved_counts():
    counts = scene_training.DEFAULT_COUNTS.scaled(SCALE)
    return replace(
        counts,
        multi_crossing=0,
        continuous_stream=0,
        local_multiplicity=0,
        handoff_robustness=0,
        dense_crowd=DENSE_WORLDS,
        tangential_edge_transfer=0,
    )


def _items():
    items = build_curriculum(
        split="dense-projection-stratified-p065",
        counts=_resolved_counts(),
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


def _projectable(
    *,
    actor,
    style,
    timestamps: Sequence[float],
    truth_ms: float,
    camera,
    scene,
    before: bool,
    horizon_ms: float,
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


def _projection_records(items) -> dict[tuple[str, str, str, float], dict[str, Any]]:
    records: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for item in items:
        if str(item.family) != "dense_crowd":
            continue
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
        inside_times = _timestamps(world, fps=fps, role="inside")
        outside_times = _timestamps(world, fps=fps, role="outside")
        actors = {str(actor.actor_id): actor for actor in world.actors}
        truths = [
            truth
            for truth in train_owner._truth_events(item)
            if str(truth.direction) == "exit"
        ]
        for truth in truths:
            actor = actors[str(truth.actor_id)]
            style = style_for_actor(
                world_seed=world.seed,
                actor_id=str(actor.actor_id),
            )
            source_projectable = _projectable(
                actor=actor,
                style=style,
                timestamps=inside_times,
                truth_ms=float(truth.timestamp_ms),
                camera=cameras["inside"],
                scene=world.scene,
                before=True,
                horizon_ms=SOURCE_WINDOW_MS,
            )
            destination = {
                str(int(horizon)): _projectable(
                    actor=actor,
                    style=style,
                    timestamps=outside_times,
                    truth_ms=float(truth.timestamp_ms),
                    camera=cameras["outside"],
                    scene=world.scene,
                    before=False,
                    horizon_ms=horizon,
                )
                for horizon in DESTINATION_HORIZONS_MS
            }
            nearest_same_direction_ms = min(
                (
                    abs(float(other.timestamp_ms) - float(truth.timestamp_ms))
                    for other in truths
                    if other.key != truth.key
                ),
                default=None,
            )
            records[truth.key] = {
                "world_id": str(world.world_id),
                "pattern": str(world.pattern),
                "actor_id": str(actor.actor_id),
                "truth_timestamp_ms": float(truth.timestamp_ms),
                "fps": fps,
                "source_projectable": bool(source_projectable),
                "destination_projectable_1500": bool(destination["1500"]),
                "destination_projectable_3000": bool(destination["3000"]),
                "nearest_same_direction_exit_ms": nearest_same_direction_ms,
                "close_same_direction": bool(
                    nearest_same_direction_ms is not None
                    and nearest_same_direction_ms <= CLOSE_SAME_DIRECTION_MS + 1e-9
                ),
            }
    return records


def _stratum(record: Mapping[str, Any]) -> str:
    if bool(record["destination_projectable_1500"]):
        return "destination_projectable_1500"
    if bool(record["destination_projectable_3000"]):
        return "late_destination_projection_1500_to_3000"
    return "no_destination_projection_3000"


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    truth = len(rows)
    tp = sum(bool(row["matched"]) for row in rows)
    observable = [row for row in rows if bool(row["current_observable"])]
    observable_tp = sum(bool(row["matched"]) for row in observable)
    close = [row for row in rows if bool(row["close_same_direction"])]
    close_tp = sum(bool(row["matched"]) for row in close)
    return {
        "truth": truth,
        "tp": tp,
        "fn": truth - tp,
        "recall": (None if not truth else tp / truth),
        "observable_truth": len(observable),
        "observable_tp": observable_tp,
        "observable_recall": (
            None if not observable else observable_tp / len(observable)
        ),
        "close_truth": len(close),
        "close_tp": close_tp,
        "close_fn": len(close) - close_tp,
        "close_recall": (None if not close else close_tp / len(close)),
        "matched_latency_ms_median": _median(
            [float(row["latency_ms"]) for row in rows if row["latency_ms"] is not None]
        ),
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
        "close_same_direction_ms": CLOSE_SAME_DIRECTION_MS,
        "population_gate": POPULATION_GATE,
    }
    for key, value in expected.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"dense projection P065 freeze mismatch: {key}")
    return freeze


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    freeze = _require_freeze()
    binding_before = source_bindings()
    counts = _resolved_counts()
    with exclusive_heavy_job(ROOT, action="dense-projection-stratified-p065"):
        examples = scene_training.build_examples(
            split="dense-projection-stratified-p065",
            scale=SCALE,
            seed=SEED,
            multi_crossing=0,
            continuous_stream=0,
            local_multiplicity=0,
            handoff_robustness=0,
            dense_crowd=DENSE_WORLDS,
            tangential_edge_transfer=0,
            dataset_workers=DATASET_WORKERS,
            source_fps_values=SOURCE_FPS,
        )
        items = _items()
        projection = _projection_records(items)
        model, _payload = scene_training._load_weights_for_decoder_recalibration(SOURCE)
        thresholds, peak_prominence = scene_training._decoder_settings_from_checkpoint(SOURCE)
        logits_rows = scene_training._logits_for_examples(
            model,
            examples,
            device=torch.device("cpu"),
        )
    require_stable_source_binding(binding_before)

    rows: list[dict[str, Any]] = []
    all_events = []
    all_truth = []
    all_observable = set()
    family_by_stream: dict[str, str] = {}
    for example, logits in zip(examples, logits_rows, strict=True):
        if str(example.family) != "dense_crowd":
            continue
        events = scene_training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        pairs, _matched_events, _matched_truth = train_owner._match_events_to_truth(
            events,
            example.truth_events,
            event_association_ms=train_owner.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        event_by_truth = {truth_index: event_index for event_index, truth_index in pairs}
        all_events.extend(events)
        all_truth.extend(example.truth_events)
        all_observable.update(example.observable_event_keys)
        family_by_stream[example.world_id] = example.family
        for truth_index, truth in enumerate(example.truth_events):
            if str(truth.direction) != "exit":
                continue
            record = projection.get(truth.key)
            if record is None:
                raise RuntimeError(f"missing projection stratum for truth: {truth.key}")
            if not bool(record["source_projectable"]):
                continue
            event_index = event_by_truth.get(truth_index)
            latency_ms = (
                None
                if event_index is None
                else float(events[event_index].emitted_at_ms) - float(truth.timestamp_ms)
            )
            rows.append(
                {
                    **record,
                    "key": list(truth.key),
                    "stratum": _stratum(record),
                    "current_observable": truth.key in example.observable_event_keys,
                    "matched": event_index is not None,
                    "latency_ms": latency_ms,
                }
            )

    by_stratum = {
        stratum: _summary([row for row in rows if row["stratum"] == stratum])
        for stratum in (
            "destination_projectable_1500",
            "late_destination_projection_1500_to_3000",
            "no_destination_projection_3000",
        )
    }
    by_pattern = {
        pattern: _summary([row for row in rows if row["pattern"] == pattern])
        for pattern in sorted({str(row["pattern"]) for row in rows})
    }
    canonical = train_owner._score_settled_events(
        all_events,
        truth_events=all_truth,
        observable_event_keys=all_observable,
        family_by_stream=family_by_stream,
        event_association_ms=train_owner.DEFAULT_EVENT_ASSOCIATION_MS,
    )
    checks = {
        "source_projectable_exit_truths": len(rows)
        >= int(POPULATION_GATE["source_projectable_exit_truths_min"]),
        "destination_projectable_1500": by_stratum["destination_projectable_1500"]["truth"]
        >= int(POPULATION_GATE["destination_projectable_1500_min"]),
        "destination_unprojectable_3000": by_stratum["no_destination_projection_3000"]["truth"]
        >= int(POPULATION_GATE["destination_unprojectable_3000_min"]),
        "close_exit_truths": sum(bool(row["close_same_direction"]) for row in rows)
        >= int(POPULATION_GATE["close_exit_truths_min"]),
    }
    result = {
        "schema_version": 1,
        "kind": "passage_dense_projection_stratified_p065",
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
        "close_same_direction_ms": CLOSE_SAME_DIRECTION_MS,
        "population_gate": POPULATION_GATE,
        "population_checks": checks,
        "counts": {key: int(getattr(counts, key)) for key in counts.__dataclass_fields__},
        "checkpoint_sha256": sha256_file(SOURCE),
        "decoder": {
            "thresholds": thresholds,
            "peak_prominence": peak_prominence,
        },
        "source_projectable_exit_truths": len(rows),
        "close_exit_truths": sum(bool(row["close_same_direction"]) for row in rows),
        "by_stratum": by_stratum,
        "by_pattern": by_pattern,
        "canonical_dense_metrics": canonical,
        "records": rows,
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "freeze_helper_sha256": freeze["helper_sha256"],
            "owner_sources": binding_before,
        },
        "policy": (
            "Diagnosis only. Physical exit truth stays in canonical scoring. Projection strata "
            "are offline synthetic labels used only to explain frozen P065 recall. No threshold, "
            "camera, generator, tracker, model, decoder, reviewed-real value, or production path "
            "is changed. A population failure consumes seed 6290 and stops without retuning."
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
                "source_projectable_exit_truths": result["source_projectable_exit_truths"],
                "close_exit_truths": result["close_exit_truths"],
                "by_stratum": result["by_stratum"],
                "canonical_dense_confusion": result["canonical_dense_metrics"]["confusion"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
