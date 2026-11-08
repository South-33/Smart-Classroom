"""Probe P065 against synthetic route fragmentation with unchanged pixels/truth.

The installed real precision error is dominated by duplicate primary events.
Prior synthetic source blackouts did not reproduce the mechanism. Rather than
train a new model without examples of the failure, split camera-local route IDs
*after* production TrackTrack's synthetic observation stream. The perturbation
only changes fragment lifecycle; boxes, pose, confidence, camera clock, actor
trajectory, and scorer truth remain fixed. This is a stress test, not an
assertion that production TrackTrack produces the same exact switches.

Run only after freezing this helper and its fixed synthetic sample/arm contract.
No model/threshold/decoder tuning, no real footage, no checkpoint promotion.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as parent
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.runtime_tape import RuntimeTape, TrackBoundary
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world, _truth_events


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "post-handoff-route-churn-information-v1-freeze-20261108.json"
RESULT = RECEIPTS / "post-handoff-route-churn-information-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "post-handoff-route-churn-information-v1-run-state-20261108.json"
DATE = "2026-11-08"
PROTOCOL = {
    "source_seed": 2026133101,
    "split": "post-handoff-route-churn-information-v1",
    "local_multiplicity_worlds": 48,
    "eligible_patterns": ["local_exit_single_confuser", "local_double_exit", "local_dual_passby"],
    "arms": ["clean", "source_tail_fragment", "destination_rebirth", "dual_churn"],
    "source_tail_frames": 6,
    "destination_original_frames": 8,
    "route_min_frames": 12,
    "retire_after_lost_ms": 1500.0,
    "model": "P065",
    "min_churned_single_exit_worlds": 4,
    "min_extra_duplicates_vs_clean": 2,
    "max_added_negative_fp": 1,
    "max_lost_double_exit_tp": 0,
}


def _write(path: Path, data: Mapping[str, Any]) -> None:
    parent._write_json(path, data)


def _sources() -> dict[str, Path]:
    return {
        "helper": Path(__file__),
        "p065": parent.SOURCE,
        "curriculum": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "synthetic_world_builder": ROOT / "pipeline/passage/training/train.py",
        "synthetic_observation": ROOT / "pipeline/passage/training/synthetic.py",
        "runtime_tape": ROOT / "pipeline/passage/training/runtime_tape.py",
        "runtime_replay": ROOT / "pipeline/passage/training/runtime_replay.py",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "feature_stream": ROOT / "pipeline/passage/scene_crossing.py",
        "tracker_config": ROOT / "pipeline/tracking/tracktrack.yaml",
    }


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("churn census already frozen or begun")
    payload = {
        "schema_version": 1,
        "kind": "passage_post_handoff_route_churn_information_v1_freeze",
        "date": DATE,
        "status": "frozen_before_generating_synthetic_tapes",
        "question": "Can fragmenting only camera-local synthetic tracker IDs near one real exit induce a duplicate settled P065 event while leaving true two-exit and no-exit controls distinct?",
        "protocol": PROTOCOL,
        "mechanism": "Matched copy of each physical synthetic tape; only route IDs and terminal boundaries are modified to simulate tracker resets. Original boxes/pose/confidence/timestamps/truth remain unchanged.",
        "interpretation_gate": "The churned one-exit arm must add >=2 duplicate false events across >=4 eligible cases relative to clean; no-exit controls may add <=1 FP; two-exit TP may not fall. A failure is diagnostic only, not a reason to tune the same seeds.",
        "no_model_change": True,
        "reviewed_real_used": False,
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("churn protocol changed after freeze")
    for name, path in _sources().items():
        if frozen["sources"][name] != sha256_file(path):
            raise RuntimeError(f"churn source changed after freeze: {name}")
    return frozen


@dataclass(frozen=True)
class RouteCut:
    role: str
    track_id: int
    new_track_id: int
    first_new_frame: int
    first_new_ms: float
    changed_rows: int


def _fragment(
    tape: RuntimeTape,
    scorer_labels: Sequence[Mapping[str, Any]],
    *,
    actor_id: str,
    source: bool,
    destination: bool,
) -> tuple[RuntimeTape, tuple[RouteCut, ...]]:
    """Split selected physical actor track IDs without altering detections.

    The scorer labels only determine *which observation* belongs to the actor;
    they are never part of the output tape. New IDs are unique within slots.
    The original source track is treated as lost until the production tracker
    retirement horizon, then retired at a real camera sample if one exists.
    """
    if len(tape.observations) != len(scorer_labels):
        raise RuntimeError("synthetic observation/label alignment mismatch")
    selected: list[tuple[int, RouteCut]] = []
    next_id = max((int(row["local_track_id"]) for row in tape.observations), default=0) + 1
    for role, enabled in (("inside", source), ("outside", destination)):
        if not enabled:
            continue
        by_route: dict[tuple[str, int], list[int]] = defaultdict(list)
        for i, (row, label) in enumerate(zip(tape.observations, scorer_labels, strict=True)):
            if (
                str(row["camera_role"]) == role
                and str(label.get("actor_id")) == actor_id
                and label.get("actor_ids") == [actor_id]
            ):
                by_route[(str(row["slot_id"]), int(row["local_track_id"]))].append(i)
        viable = [
            (key, indices) for key, indices in by_route.items()
            if len(indices) >= PROTOCOL["route_min_frames"]
        ]
        if not viable:
            continue
        # For source fragments choose the route closest to its last sighting;
        # for destination rebirth use the first arriving track.
        if role == "inside":
            (slot, track), indices = max(viable, key=lambda item: (float(tape.observations[item[1][-1]]["timestamp_ms"]), len(item[1])))
            cut_index = len(indices) - PROTOCOL["source_tail_frames"]
        else:
            (slot, track), indices = min(viable, key=lambda item: (float(tape.observations[item[1][0]]["timestamp_ms"]), -len(item[1])))
            cut_index = PROTOCOL["destination_original_frames"]
        if not 0 < cut_index < len(indices):
            continue
        cut_rows = indices[cut_index:]
        first = tape.observations[cut_rows[0]]
        selected.append((
            cut_rows[0],
            RouteCut(role, track, next_id, int(first["frame_index"]), float(first["timestamp_ms"]), len(cut_rows)),
        ))
        next_id += 1

    rows = [dict(row) for row in tape.observations]
    boundaries = list(tape.boundaries)
    for _first_index, cut in selected:
        route_rows = [
            (i, row) for i, row in enumerate(rows)
            if str(row["camera_role"]) == cut.role
            and int(row["local_track_id"]) == cut.track_id
            and int(row["frame_index"]) >= cut.first_new_frame
            # Limit by slot through original selected rows below if reused IDs.
        ]
        selected_slot = str(rows[_first_index]["slot_id"])
        changed = 0
        for _index, row in route_rows:
            if str(row["slot_id"]) != selected_slot:
                continue
            row["local_track_id"] = cut.new_track_id
            changed += 1
        if changed != cut.changed_rows:
            raise AssertionError("route split affected an unexpected number of observations")

        original_terminals = [
            boundary for boundary in boundaries
            if boundary.camera_role == cut.role
            and boundary.slot_id == selected_slot
            and int(boundary.local_track_id) == cut.track_id
        ]
        if len(original_terminals) != 1:
            raise AssertionError("split route must have exactly one terminal boundary")
        original = original_terminals[0]
        boundaries.remove(original)
        boundaries.append(replace(original, local_track_id=cut.new_track_id))
        if original.kind == "retired":
            old_retire_after = cut.first_new_ms + PROTOCOL["retire_after_lost_ms"]
            candidates = [
                sample for sample in tape.camera_samples
                if sample.slot_id == selected_slot
                and sample.camera_role == cut.role
                and sample.timestamp_ms >= old_retire_after
                and sample.frame_index <= original.frame_index
            ]
            if candidates:
                sample = candidates[0]
                boundaries.append(TrackBoundary(
                    slot_id=selected_slot, camera_role=cut.role,
                    local_track_id=cut.track_id, kind="retired",
                    timestamp_ms=float(sample.timestamp_ms),
                    frame_index=int(sample.frame_index),
                ))
        # Censored original ends remain censored. An absent old terminal remains
        # lost until recording end, just as a production track in flight would.

    # The original numeric tracker IDs are routing keys only and never enter
    # Passage person tokens; no scorer actor IDs enter the mutated tape.
    return replace(
        tape, observations=tuple(rows),
        boundaries=tuple(sorted(boundaries, key=lambda b: (b.frame_index, b.slot_id, b.local_track_id))),
    ), tuple(cut for _index, cut in selected)


def _example(
    item: CurriculumWorld,
    tape: RuntimeTape,
    observable: set[tuple[str, str, str, float]],
) -> training.SceneCrossingExample:
    collector = training._FeatureCollector()
    replay_runtime_tape(collector, tape, flush_ms=0.0)
    frames = collector.frames
    if not frames:
        raise RuntimeError("churn replay emitted no model frames")
    stamps = torch.tensor([float(f.timestamp_ms) for f in frames], dtype=torch.float64)
    people = torch.stack([f.people for f in frames])
    masks = torch.stack([f.people_mask for f in frames])
    cameras = torch.stack([f.camera_meta for f in frames])
    lifecycle = torch.stack([
        f.lifecycle_events if f.lifecycle_events is not None else torch.zeros(live.LIFECYCLE_EVENT_DIM)
        for f in frames
    ])
    truth = _truth_events(item)
    labels, supervise = training._supervision_for(stamps, cameras, truth, policy=training.DEFAULT_SUPERVISION_POLICY)
    return training.SceneCrossingExample(
        world_id=str(item.world.world_id), family=item.family,
        timestamps_ms=stamps, people=people, people_mask=masks,
        camera_meta=cameras, lifecycle_events=lifecycle,
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=labels, event_supervision_mask=supervise,
        truth_events=truth, observable_event_keys=frozenset(observable),
    )


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return parent._compact(metrics)


def run() -> dict:
    _verify()
    if RUN_STATE.exists() or RESULT.exists():
        raise RuntimeError("churn information experiment already started")
    from pipeline.passage.training.resource_policy import exclusive_heavy_job, configure_development_environment, lower_current_process_priority

    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="post-handoff-route-churn-information-v1"):
        _write(RUN_STATE, {"stage": "generating_frozen_synthetic_tapes", "date": DATE})
        worlds = generate_local_multiplicity_worlds(
            PROTOCOL["local_multiplicity_worlds"],
            split=PROTOCOL["split"], base_seed=PROTOCOL["source_seed"],
        )
        examples: dict[str, list[training.SceneCrossingExample]] = {arm: [] for arm in PROTOCOL["arms"]}
        cuts_by_arm: dict[str, dict[str, Any]] = {arm: {"worlds_changed": 0, "route_splits": 0, "rows_changed": 0} for arm in PROTOCOL["arms"]}
        cases: list[dict[str, Any]] = []
        for index, world in enumerate(worlds):
            if world.pattern not in PROTOCOL["eligible_patterns"]:
                continue
            item = CurriculumWorld(family=world.pattern, world=world)
            generated = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
            tape = generated.tape
            if tape is None:
                raise RuntimeError("world lost runtime tape")
            truth = _truth_events(item)
            target = next((row.actor_id for row in truth if row.direction == "exit"), None)
            if target is None:
                target = next((actor.actor_id for actor in world.actors if actor.scenario == "inside_passby"), None)
            if target is None:
                raise AssertionError("negative world lacks inside-passby target")
            row = {"world_id": world.world_id, "pattern": world.pattern, "truth_exits": sum(t.direction == "exit" for t in truth), "cuts": {}}
            for arm in PROTOCOL["arms"]:
                source = arm in {"source_tail_fragment", "dual_churn"}
                destination = arm in {"destination_rebirth", "dual_churn"}
                changed, cuts = _fragment(
                    tape, generated.scorer_labels, actor_id=target,
                    source=source, destination=destination,
                )
                if arm == "clean" and cuts:
                    raise AssertionError("clean arm altered tape")
                if len(changed.observations) != len(tape.observations) or changed.camera_samples != tape.camera_samples:
                    raise AssertionError("churn changed observation or camera frame population")
                # Explicitly verify that not a single observation tensor field
                # outside the numeric routing key was changed.
                for original, transformed in zip(tape.observations, changed.observations, strict=True):
                    if {key: value for key, value in original.items() if key != "local_track_id"} != {
                        key: value for key, value in transformed.items() if key != "local_track_id"
                    }:
                        raise AssertionError("churn changed non-route observation content")
                examples[arm].append(_example(item, changed, generated.observable_event_keys))
                changed_count = sum(c.changed_rows for c in cuts)
                cuts_by_arm[arm]["worlds_changed"] += bool(cuts)
                cuts_by_arm[arm]["route_splits"] += len(cuts)
                cuts_by_arm[arm]["rows_changed"] += changed_count
                row["cuts"][arm] = [{"role": cut.role, "changed_rows": cut.changed_rows, "cut_frame": cut.first_new_frame} for cut in cuts]
            cases.append(row)
            if (index + 1) % 12 == 0:
                print(json.dumps({"phase": "route_churn_tapes", "completed_source_worlds": index + 1, "total": len(worlds)}), flush=True)

        _verify()
        _write(RUN_STATE, {"stage": "scoring_frozen_p065", "date": DATE, "worlds": len(cases), "cuts": cuts_by_arm})
        source, metadata, digest = parent._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        scores = {
            arm: training.evaluate(source, examples[arm], thresholds=thresholds, peak_prominence=prominence, device=torch.device("cpu"))
            for arm in PROTOCOL["arms"]
        }
        patterns = tuple(PROTOCOL["eligible_patterns"])
        pattern_scores = {
            arm: {
                pattern: training.evaluate(
                    source,
                    [example for example in examples[arm] if example.family == pattern],
                    thresholds=thresholds, peak_prominence=prominence,
                    device=torch.device("cpu"),
                )
                for pattern in patterns
            }
            for arm in PROTOCOL["arms"]
        }
        clean = scores["clean"]
        arms = {}
        for arm in PROTOCOL["arms"]:
            metric = scores[arm]
            arms[arm] = {
                "metrics": _compact(metric),
                "compared_with_clean": {
                    key: int(metric["confusion"][key]) - int(clean["confusion"][key]) for key in ("tp", "fp", "fn")
                } | {
                    key: int(metric[key]) - int(clean[key]) for key in ("duplicates", "wrong_direction")
                },
            }
        eligible = sum(1 for case in cases if case["pattern"] == "local_exit_single_confuser" and len(case["cuts"]["dual_churn"]) == 2)
        def pattern_delta(arm: str, pattern: str, metric: str) -> int:
            changed = pattern_scores[arm][pattern]
            clean_pattern = pattern_scores["clean"][pattern]
            if metric in {"tp", "fp", "fn"}:
                return int(changed["confusion"][metric]) - int(clean_pattern["confusion"][metric])
            return int(changed[metric]) - int(clean_pattern[metric])

        negative_fp_added = pattern_delta("dual_churn", "local_dual_passby", "fp")
        double_tp_delta = pattern_delta("dual_churn", "local_double_exit", "tp")
        extra_duplicates = pattern_delta("dual_churn", "local_exit_single_confuser", "duplicates")
        gate = {
            "eligible_single_exit_worlds": eligible,
            "single_exit_dual_churn_extra_duplicates": extra_duplicates,
            "negative_added_fp": negative_fp_added,
            "double_exit_tp_delta": double_tp_delta,
            "checks": {
                "single_exit_population": eligible >= PROTOCOL["min_churned_single_exit_worlds"],
                "extra_duplicates": extra_duplicates >= PROTOCOL["min_extra_duplicates_vs_clean"],
                "negative_fp": negative_fp_added <= PROTOCOL["max_added_negative_fp"],
                "double_exit_tp": double_tp_delta >= -PROTOCOL["max_lost_double_exit_tp"],
            },
        }
        gate["pass"] = all(gate["checks"].values())
        result = {
            "kind": "passage_post_handoff_route_churn_information_v1_result", "schema_version": 1,
            "date": DATE, "decision": "supports_new_churn_counterfactual_training_family" if gate["pass"] else "churn_counterfactual_did_not_reproduce_owned_duplicate_signature",
            "source_p065_sha256": digest, "freeze_sha256": sha256_file(FREEZE),
            "data_policy": "synthetic information only; no reviewed real, no model tuning",
            "cases": cases, "cut_population": cuts_by_arm,
            "arm_scores": arms,
            "pattern_scores": {
                arm: {name: _compact(score) for name, score in rows.items()}
                for arm, rows in pattern_scores.items()
            },
            "mechanism_gate": gate,
            "production_action": "none_P065_retained",
            "next_action": "If accepted, freeze separate independently seeded train/dev and test a direct event-ownership representation; otherwise do not use this synthetic mutation as a training mechanism.",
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
