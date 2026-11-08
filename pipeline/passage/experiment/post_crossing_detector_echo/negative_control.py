"""Independent observation-eligible no-crossing control for detector-echo data.

The first independent echo replication reproduced duplicates in both positive
families but underfilled its negative-population gate: 7/32 generated no-exit
worlds had no observed actor on at least one camera. This test freezes a larger
new negative pool and selects the first 32 *observation-eligible* worlds before
opening any P065 scores. It never filters by model predictions or truth errors.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_crossing_detector_echo import replicate
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "post-crossing-detector-echo-negative-control-v1-freeze-20261108.json"
RESULT = RECEIPTS / "post-crossing-detector-echo-negative-control-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "post-crossing-detector-echo-negative-control-v1-run-state-20261108.json"
DATE = "2026-11-08"
PROTOCOL = {
    "seed": 2026133401,
    "split": "post-crossing-detector-echo-negative-control-v1",
    "candidate_worlds": 384,
    "pattern": "local_dual_passby",
    "required_observation_eligible_worlds": 32,
    "selection": "first 32 observation-eligible worlds in generator order, before model evaluation",
    "echo_frames": 2,
    "destination_rebirth": False,
    "max_clean_fp": 2,
    "max_added_fp": 2,
    "max_added_duplicates": 2,
    "p065_only": True,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "original_echo_helper": Path(echo.__file__),
        "original_echo_freeze": echo.FREEZE,
        "replication_freeze": replicate.FREEZE,
        "replication_result": replicate.RESULT,
        "route_helper": Path(route.__file__),
        "p065": source.SOURCE,
        "generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "trainer": ROOT / "pipeline/passage/training/train.py",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    source._write_json(path, payload)


def _verify() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("negative-control protocol changed after freeze")
    for name, path in _sources().items():
        if frozen["sources"][name] != sha256_file(path):
            raise RuntimeError(f"negative-control frozen source changed: {name}")
    return frozen


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("negative-control trial already frozen or started")
    previous = json.loads(replicate.RESULT.read_text(encoding="utf-8"))
    if previous.get("decision") != "close_detector_echo_as_reliable_independent_training_family":
        raise RuntimeError("missing original replication rejection")
    checks = previous["gate"]["checks"]
    if checks.get("negative_population") is not False or any(
        not checks.get(key) for key in checks if key != "negative_population"
    ):
        raise RuntimeError("negative coverage was not the sole failed gate")
    if echo.PROTOCOL["source_echo_short_frames"] != PROTOCOL["echo_frames"]:
        raise RuntimeError("negative-control ghost duration changed")
    payload = {
        "schema_version": 1,
        "kind": "passage_post_crossing_detector_echo_negative_control_v1_freeze",
        "date": DATE,
        "status": "frozen_before_new_negative_synthetic_generation",
        "question": "Are 32 observation-eligible paired no-exit controls still false-positive safe under the same two-frame detector echo that independently reproduced crossing duplicates?",
        "protocol": PROTOCOL,
        "eligibility_rule": "Both separately named synthetic source inside-passby and destination hall-passby must appear on the recorded runtime tape and the fixed two-frame ghost must fit real camera samples. Eligibility is measured before model inference, never by P065 scores.",
        "why_distinct": "The prior 32 generated controls had only 25 observation-eligible cases; the preregistered 28-case gate failed. Do not relax that gate or recycle the consumed result; independently collect and evaluate a complete 32-case negative-only cohort.",
        "no_model_change": True,
        "no_real_data_used": True,
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def run() -> dict:
    _verify()
    if RUN_STATE.exists() or RESULT.exists():
        raise RuntimeError("negative-control trial already started")
    from pipeline.passage.training.resource_policy import (
        configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
    )
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="post-crossing-detector-echo-negative-control-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_blind_observation_eligible_controls"})
        worlds = generate_local_multiplicity_worlds(
            PROTOCOL["candidate_worlds"], split=PROTOCOL["split"],
            base_seed=PROTOCOL["seed"],
        )
        examples: dict[str, list[training.SceneCrossingExample]] = {"clean": [], "source_echo": []}
        rejected = Counter()
        included: list[dict] = []
        eligible_candidates = 0
        for world in worlds:
            if world.pattern != PROTOCOL["pattern"]:
                continue
            item = CurriculumWorld(family=world.pattern, world=world)
            generated = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
            if generated.tape is None:
                raise RuntimeError("no-exit sample lost runtime tape")
            source_actor = next(actor.actor_id for actor in world.actors if actor.scenario == "inside_passby")
            destination_actor = next(actor.actor_id for actor in world.actors if actor.scenario == "hall_passby")
            altered, meta = echo._inject(
                generated.tape, generated.scorer_labels,
                actor=source_actor, destination_actor=destination_actor,
                echo_frames=PROTOCOL["echo_frames"],
                destination_rebirth=PROTOCOL["destination_rebirth"],
            )
            if meta.get("ghost_frames") != PROTOCOL["echo_frames"]:
                reason = "missing_role" if meta.get("missing_role") else "insufficient_camera_ticks"
                rejected[reason] += 1
                continue
            eligible_candidates += 1
            if len(included) >= PROTOCOL["required_observation_eligible_worlds"]:
                continue
            if len(altered.observations) - len(generated.tape.observations) != PROTOCOL["echo_frames"]:
                raise AssertionError("negative ghost changed unexpected observation population")
            original = route._example(item, generated.tape, generated.observable_event_keys)
            changed = route._example(item, altered, generated.observable_event_keys)
            if original.truth_events or changed.truth_events:
                raise AssertionError("negative control contains a physical crossing")
            examples["clean"].append(original)
            examples["source_echo"].append(changed)
            included.append({"world_id": world.world_id, "ghost_start_ms": meta["ghost_start_ms"], "confidence": meta["ghost_confidence"]})

        _verify()
        _write(RUN_STATE, {"date": DATE, "stage": "scoring_p065_negative_controls", "selected": len(included), "eligible_candidates": eligible_candidates})
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": "passage_post_crossing_detector_echo_negative_control_v1_result",
            "date": DATE,
            "freeze_sha256": sha256_file(FREEZE),
            "generated_no_exit_worlds": PROTOCOL["candidate_worlds"] // 6,
            "observation_eligible_no_exit_worlds": eligible_candidates,
            "ineligible_by_reason": dict(rejected),
            "selected_worlds": included,
            "data_policy": "prediction-blind synthetic observation eligibility; no training or reviewed-real use",
            "production_action": "none_P065_retained",
        }
        if len(included) < PROTOCOL["required_observation_eligible_worlds"]:
            result.update(decision="reject_insufficient_negative_control_observability", scored=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result

        model, metadata, digest = source._source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        scores = {
            arm: training.evaluate(model, rows, thresholds=thresholds, peak_prominence=prominence, device=torch.device("cpu"))
            for arm, rows in examples.items()
        }
        clean_fp = int(scores["clean"]["confusion"]["fp"])
        added_fp = int(scores["source_echo"]["confusion"]["fp"]) - clean_fp
        added_duplicates = int(scores["source_echo"]["duplicates"]) - int(scores["clean"]["duplicates"])
        checks = {
            "observation_population": len(included) >= PROTOCOL["required_observation_eligible_worlds"],
            "clean_false_events": clean_fp <= PROTOCOL["max_clean_fp"],
            "echo_added_false_events": added_fp <= PROTOCOL["max_added_fp"],
            "echo_added_duplicates": added_duplicates <= PROTOCOL["max_added_duplicates"],
        }
        result.update(
            decision="supports_qualified_synthetic_echo_ownership_training_family" if all(checks.values()) else "close_echo_negative_control_safety",
            source_p065_sha256=digest,
            scored=True,
            gate={"pass": all(checks.values()), "checks": checks, "clean_fp": clean_fp, "added_fp": added_fp, "added_duplicates": added_duplicates},
            metrics={arm: route._compact(score) for arm, score in scores.items()},
            next_action="If all guards pass, freeze a distinct direct event-ownership model with new synthetic train/dev/independent seeds; P065 remains production until reviewed-real comparison.",
        )
        _write(RESULT, result)
        _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
