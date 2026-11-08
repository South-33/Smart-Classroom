"""Test short post-crossing detector ghosts as a P065 duplicate mechanism.

Changing tracker IDs alone did not reproduce the reviewed primary-lane
duplicate signature. Here a synthetic actor leaves a camera, then a short
false fragment of its last anonymized source box/pose is injected while the
destination camera is active. The physical trajectory and truth stay fixed.
This emulates one possible detector/tracker echo, not an assertion that a
particular real frame had such an echo. No synthetic actor label enters any
runtime tensor: scorer actor IDs are used only to choose the source sample.

This information probe is freeze-first. No model, thresholds, settlement or
decoder are trained or selected. Genuine double exits and a matched no-exit
world are veto controls. The first run's fixed parameters are never tuned on
its result.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as parent
from pipeline.passage.experiment.post_handoff_route_churn import run as first
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.runtime_tape import RuntimeTape, TrackBoundary
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world, _truth_events


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "post-crossing-detector-echo-information-v1-freeze-20261108.json"
RESULT = RECEIPTS / "post-crossing-detector-echo-information-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "post-crossing-detector-echo-information-v1-run-state-20261108.json"
PRIOR_REJECTION = first.RESULT
DATE = "2026-11-08"
PROTOCOL = {
    "seed": 2026133201,
    "split": "post-crossing-detector-echo-information-v1",
    "local_worlds": 48,
    "patterns": ["local_exit_single_confuser", "local_double_exit", "local_dual_passby"],
    "arms": ["clean", "short_source_echo", "long_source_echo", "short_echo_and_outside_rebirth"],
    "source_echo_short_frames": 2,
    "source_echo_long_frames": 6,
    "start_after_first_destination_ms": 180.0,
    "min_gap_after_source_last_ms": 150.0,
    # A false positive that creates a new tracker fragment must be strong
    # enough to survive detection/tracking; copying the fading edge confidence
    # of the last true observation would erase the mechanism under test.
    "echo_detection_confidence": 0.70,
    "ghost_retire_after_last_observation_ms": 1500.0,
    "min_eligible_single_exit_worlds": 4,
    "min_added_single_exit_duplicates": 2,
    "max_negative_added_fp": 1,
    "max_genuine_double_exit_tp_loss": 0,
}


def _sources() -> dict[str, Path]:
    return {
        "helper": Path(__file__),
        "route_churn_helper": Path(first.__file__),
        "route_churn_rejection": PRIOR_REJECTION,
        "p065": parent.SOURCE,
        "generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "train": ROOT / "pipeline/passage/training/train.py",
        "replay": ROOT / "pipeline/passage/training/runtime_replay.py",
        "observation": ROOT / "pipeline/passage/training/synthetic.py",
        "tracker": ROOT / "pipeline/tracking/tracktrack.yaml",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "scene": ROOT / "pipeline/passage/scene_crossing.py",
    }


def _write(path: Path, value: Mapping[str, Any]) -> None:
    parent._write_json(path, value)


def _require_freeze() -> dict:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload["protocol"] != PROTOCOL:
        raise RuntimeError("detector-echo protocol was modified after freeze")
    for key, path in _sources().items():
        if payload["sources"][key] != sha256_file(path):
            raise RuntimeError(f"detector-echo source changed after freeze: {key}")
    return payload


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("detector-echo experiment already frozen or started")
    prior = json.loads(PRIOR_REJECTION.read_text(encoding="utf-8"))
    if prior.get("decision") != "churn_counterfactual_did_not_reproduce_owned_duplicate_signature":
        raise RuntimeError("prior simple route-churn rejection is required")
    payload = {
        "schema_version": 1,
        "kind": "passage_post_crossing_detector_echo_information_v1_freeze",
        "date": DATE,
        "status": "frozen_before_synthetic_generation",
        "question": "Does a brief false detector/tracker source fragment after an actual exit re-trigger P065 when the destination is active, without inventing a second physical crossing?",
        "reason": "Simple route-ID fragmentation increased neither single-exit FP nor duplicates; real-error diagnosis includes a very short late inside source fragment and duplicate exit support.",
        "protocol": PROTOCOL,
        "method": "Copy a real synthetic person's last inside box and pose into 2- or 6-frame post-departure false detections on real camera ticks under a unique local track ID. Preserve original observations and physical truth; optional independent destination ID split uses the previously verified intervention.",
        "acceptance": "At least two new single-exit duplicate events with >=4 eligible single-exit worlds, at most one additional no-exit FP, and no genuine double-exit TP loss. Do not tune on the consumed samples if this fails.",
        "data_policy": "synthetic-only information; scorer actor IDs select injection targets but are absent from all runtime model features; no training or real footage",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _row_indices(
    tape: RuntimeTape,
    labels: Sequence[Mapping[str, Any]],
    *,
    actor: str,
    role: str,
) -> list[int]:
    return [
        i for i, (row, label) in enumerate(zip(tape.observations, labels, strict=True))
        if str(row["camera_role"]) == role
        and str(label.get("actor_id")) == actor
        and label.get("actor_ids") == [actor]
    ]


def _inject(
    tape: RuntimeTape,
    labels: Sequence[Mapping[str, Any]],
    *,
    actor: str,
    destination_actor: str,
    echo_frames: int,
    destination_rebirth: bool,
) -> tuple[RuntimeTape, dict[str, Any]]:
    # ID switches happen on the *unchanged* original tape, before ghost rows
    # are appended; original scorer labels still align to that tape.
    if destination_rebirth:
        tape, cuts = first._fragment(
            tape, labels, actor_id=actor, source=False, destination=True,
        )
    else:
        cuts = ()
    if echo_frames == 0:
        return tape, {"ghost_frames": 0, "destination_cuts": len(cuts)}

    source = _row_indices(tape, labels, actor=actor, role="inside")
    destinations = _row_indices(tape, labels, actor=destination_actor, role="outside")
    if not source or not destinations:
        return tape, {"ghost_frames": 0, "destination_cuts": len(cuts), "missing_role": True}
    last_source = max((tape.observations[i] for i in source), key=lambda row: float(row["timestamp_ms"]))
    first_destination = min((tape.observations[i] for i in destinations), key=lambda row: float(row["timestamp_ms"]))
    source_end = float(last_source["timestamp_ms"])
    destination_start = float(first_destination["timestamp_ms"])
    target_ms = max(
        source_end + PROTOCOL["min_gap_after_source_last_ms"],
        destination_start + PROTOCOL["start_after_first_destination_ms"],
    )
    slot = str(last_source["slot_id"])
    samples = [
        s for s in tape.camera_samples
        if s.camera_role == "inside" and s.slot_id == slot
        and float(s.timestamp_ms) >= target_ms
    ]
    if len(samples) < echo_frames:
        return tape, {"ghost_frames": 0, "destination_cuts": len(cuts), "insufficient_camera_ticks": True}
    samples = samples[:echo_frames]
    track_id = max(int(row["local_track_id"]) for row in tape.observations) + 1
    rows = [dict(row) for row in tape.observations]
    for sample in samples:
        ghost = dict(last_source)
        ghost["local_track_id"] = track_id
        ghost["frame_index"] = int(sample.frame_index)
        ghost["timestamp_ms"] = float(sample.timestamp_ms)
        ghost["detection_confidence"] = PROTOCOL["echo_detection_confidence"]
        rows.append(ghost)

    end_ms = float(samples[-1].timestamp_ms)
    retirement = next((
        sample for sample in tape.camera_samples
        if sample.camera_role == "inside" and sample.slot_id == slot
        and float(sample.timestamp_ms) >= end_ms + PROTOCOL["ghost_retire_after_last_observation_ms"]
    ), None)
    boundaries = list(tape.boundaries)
    if retirement is not None:
        boundaries.append(TrackBoundary(
            slot_id=slot, camera_role="inside", local_track_id=track_id,
            kind="retired", frame_index=int(retirement.frame_index),
            timestamp_ms=float(retirement.timestamp_ms),
        ))
    # A ghost too close to the recording boundary is censored, not retired.
    result = replace(
        tape,
        observations=tuple(sorted(rows, key=lambda row: (int(row["frame_index"]), str(row["slot_id"]), int(row["local_track_id"])))),
        boundaries=tuple(sorted(boundaries, key=lambda b: (b.frame_index, b.slot_id, b.local_track_id))),
    )
    return result, {
        "ghost_frames": echo_frames,
        "source_last_ms": source_end,
        "destination_first_ms": destination_start,
        "ghost_start_ms": float(samples[0].timestamp_ms),
        "ghost_last_ms": end_ms,
        "ghost_confidence": float(rows[-1]["detection_confidence"]),
        "retired": retirement is not None,
        "destination_cuts": len(cuts),
    }


def _score(
    model, examples: Mapping[str, list[training.SceneCrossingExample]],
    *,
    thresholds, prominence: float,
) -> tuple[dict, dict]:
    overall = {
        arm: training.evaluate(model, rows, thresholds=thresholds, peak_prominence=prominence, device=torch.device("cpu"))
        for arm, rows in examples.items()
    }
    patterns = tuple(PROTOCOL["patterns"])
    by_pattern = {
        arm: {
            pattern: training.evaluate(
                model, [example for example in rows if example.family == pattern],
                thresholds=thresholds, peak_prominence=prominence, device=torch.device("cpu"),
            )
            for pattern in patterns
        }
        for arm, rows in examples.items()
    }
    return overall, by_pattern


def run() -> dict:
    _require_freeze()
    if RUN_STATE.exists() or RESULT.exists():
        raise RuntimeError("detector-echo probe already started")
    from pipeline.passage.training.resource_policy import (
        configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
    )
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="post-crossing-detector-echo-information-v1"):
        _write(RUN_STATE, {"stage": "building_synthetic_counterfactuals", "date": DATE})
        worlds = generate_local_multiplicity_worlds(
            PROTOCOL["local_worlds"], split=PROTOCOL["split"],
            base_seed=PROTOCOL["seed"],
        )
        examples: dict[str, list[training.SceneCrossingExample]] = {
            arm: [] for arm in PROTOCOL["arms"]
        }
        case_rows: list[dict[str, Any]] = []
        for index, world in enumerate(worlds):
            if world.pattern not in PROTOCOL["patterns"]:
                continue
            item = CurriculumWorld(family=world.pattern, world=world)
            built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("synthetic world lost tape")
            truth = _truth_events(item)
            source_actor = next((t.actor_id for t in truth if t.direction == "exit"), None)
            if source_actor is None:
                source_actor = next((actor.actor_id for actor in world.actors if actor.scenario == "inside_passby"), None)
            if source_actor is None:
                raise AssertionError("missing no-exit source control")
            destination_actor = source_actor
            if not any(str(label.get("actor_id")) == source_actor and str(label.get("camera_role")) == "outside" for label in built.scorer_labels):
                # In no-crossing controls, a different hall passer supplies the
                # destination-side activity. Never label it the same actor.
                destination_actor = next((actor.actor_id for actor in world.actors if actor.scenario == "hall_passby"), "")
            row: dict[str, Any] = {
                "world_id": world.world_id, "pattern": world.pattern,
                "truth_exits": sum(t.direction == "exit" for t in truth), "arms": {},
            }
            for arm in PROTOCOL["arms"]:
                frames = (
                    0 if arm == "clean" else
                    PROTOCOL["source_echo_long_frames"] if arm == "long_source_echo" else
                    PROTOCOL["source_echo_short_frames"]
                )
                tape, metadata = _inject(
                    built.tape, built.scorer_labels,
                    actor=source_actor, destination_actor=destination_actor,
                    echo_frames=frames,
                    destination_rebirth=arm == "short_echo_and_outside_rebirth",
                )
                if tape.camera_samples != built.tape.camera_samples:
                    raise AssertionError("echo altered camera samples")
                # A ghost adds its own observations but leaves every original
                # non-track-routing observation unchanged, including its pose.
                def observable_contents(row: Mapping[str, Any]) -> str:
                    return json.dumps(
                        {key: value for key, value in row.items() if key != "local_track_id"},
                        sort_keys=True, separators=(",", ":"),
                    )
                original_contents = Counter(observable_contents(row) for row in built.tape.observations)
                changed_contents = Counter(observable_contents(row) for row in tape.observations)
                if any(changed_contents[key] < count for key, count in original_contents.items()):
                    raise AssertionError("detector echo changed an original camera observation")
                if len(tape.observations) - len(built.tape.observations) != int(metadata["ghost_frames"]):
                    raise AssertionError("unexpected detector echo observation population")
                examples[arm].append(first._example(item, tape, built.observable_event_keys))
                row["arms"][arm] = metadata
            case_rows.append(row)
            if (index + 1) % 12 == 0:
                print(json.dumps({"phase": "detector_echo_tapes", "completed_source_worlds": index + 1, "total": len(worlds)}), flush=True)

        _require_freeze()
        _write(RUN_STATE, {"stage": "scoring_p065", "date": DATE, "worlds": len(case_rows)})
        model, metadata, digest = parent._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        scores, pattern_scores = _score(model, examples, thresholds=thresholds, prominence=prominence)

        def delta(arm: str, pattern: str, metric: str) -> int:
            def value(m: Mapping[str, Any]) -> int:
                if metric in ("tp", "fp", "fn"):
                    return int(m["confusion"][metric])
                return int(m[metric])
            return value(pattern_scores[arm][pattern]) - value(pattern_scores["clean"][pattern])

        def per_arm(arm: str) -> dict:
            m = scores[arm]
            return {
                "metrics": first._compact(m),
                "delta_vs_clean": {
                    metric: int(m["confusion"][metric]) - int(scores["clean"]["confusion"][metric])
                    if metric in {"tp", "fp", "fn"} else int(m[metric]) - int(scores["clean"][metric])
                    for metric in ("tp", "fp", "fn", "duplicates", "wrong_direction")
                },
            }

        single_eligible = sum(1 for r in case_rows if r["pattern"] == "local_exit_single_confuser" and r["arms"]["short_echo_and_outside_rebirth"].get("ghost_frames", 0) == PROTOCOL["source_echo_short_frames"])
        duplicate_by_arm = {
            arm: delta(arm, "local_exit_single_confuser", "duplicates")
            for arm in PROTOCOL["arms"] if arm != "clean"
        }
        negative_added_fp = max(delta(arm, "local_dual_passby", "fp") for arm in PROTOCOL["arms"] if arm != "clean")
        double_tp_loss = min(delta(arm, "local_double_exit", "tp") for arm in PROTOCOL["arms"] if arm != "clean")
        checks = {
            "eligible_single_exit": single_eligible >= PROTOCOL["min_eligible_single_exit_worlds"],
            "single_exit_duplicates": max(duplicate_by_arm.values(), default=0) >= PROTOCOL["min_added_single_exit_duplicates"],
            "no_exit_fp": negative_added_fp <= PROTOCOL["max_negative_added_fp"],
            "double_exit_tp": double_tp_loss >= -PROTOCOL["max_genuine_double_exit_tp_loss"],
        }
        gate = {
            "pass": all(checks.values()), "checks": checks,
            "eligible_single_exit": single_eligible,
            "single_exit_duplicate_delta_by_arm": duplicate_by_arm,
            "worst_no_exit_fp_delta": negative_added_fp,
            "worst_genuine_double_exit_tp_delta": double_tp_loss,
        }
        result = {
            "schema_version": 1,
            "kind": "passage_post_crossing_detector_echo_information_v1_result",
            "date": DATE,
            "decision": "supports_detector_echo_failure_family" if gate["pass"] else "close_detector_echo_as_reproduction_mechanism",
            "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest,
            "data_policy": "synthetic-only information; no reviewed-real scoring or model tuning",
            "cases": case_rows,
            "arm_scores": {arm: per_arm(arm) for arm in PROTOCOL["arms"]},
            "pattern_scores": {
                arm: {key: first._compact(value) for key, value in rows.items()}
                for arm, rows in pattern_scores.items()
            },
            "mechanism_gate": gate,
            "production_action": "none_P065_retained",
            "next_action": "If supported, freeze fresh seeded supervision and direct event-ownership architecture; if rejected, do not tune echo duration or timing on this consumed cohort.",
        }
        _write(RESULT, result)
        _write(RUN_STATE, {"stage": "completed", "date": DATE, "decision": result["decision"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
