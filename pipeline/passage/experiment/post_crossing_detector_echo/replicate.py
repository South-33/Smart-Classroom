"""Independent frozen replication of the brief synthetic detector echo.

The original 8-single-exit consumed probe observed one extra duplicate but
failed its >=2 gate. The new cohort tests the exact same two-frame echo with
new seeds and more worlds. Do not edit timing, confidence, assignment or any
other model/observation parameter after this freeze. This is an information
test, not model selection from either cohort.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world, _truth_events


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "post-crossing-detector-echo-replication-v1-freeze-20261108.json"
RESULT = RECEIPTS / "post-crossing-detector-echo-replication-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "post-crossing-detector-echo-replication-v1-run-state-20261108.json"
DATE = "2026-11-08"
PROTOCOL = {
    "seed": 2026133301,
    "split": "post-crossing-detector-echo-replication-v1",
    "local_worlds": 192,
    "patterns": ["local_exit_single_confuser", "local_double_exit", "local_dual_passby"],
    "arms": ["clean", "short_source_echo"],
    "echo_frames": 2,
    "destination_rebirth": False,
    "min_eligible_worlds_per_pattern": 28,
    "min_single_exit_extra_duplicates": 3,
    "min_single_exit_affected_worlds": 3,
    "min_double_exit_extra_duplicates": 3,
    "max_no_exit_extra_fp": 2,
    "min_double_exit_tp_delta": 0,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "original_echo_helper": Path(echo.__file__),
        "original_echo_freeze": echo.FREEZE,
        "original_echo_result": echo.RESULT,
        "route_helper": Path(route.__file__),
        "source_p065": source.SOURCE,
        "world_generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "training_generator": ROOT / "pipeline/passage/training/train.py",
        "training_evaluator": ROOT / "pipeline/passage/training/scene_crossing.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    source._write_json(path, payload)


def _require_freeze() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("replication protocol changed after freeze")
    for name, path in _sources().items():
        if frozen["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"replication source changed: {name}")
    return frozen


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("echo replication already frozen or started")
    prior = json.loads(echo.RESULT.read_text(encoding="utf-8"))
    if prior.get("decision") != "close_detector_echo_as_reproduction_mechanism":
        raise RuntimeError("the original echo gate did not fail as expected")
    effect = prior["mechanism_gate"]["single_exit_duplicate_delta_by_arm"]["short_source_echo"]
    if effect < 1:
        raise RuntimeError("the original echo has no provisional repeat signal")
    if echo.PROTOCOL["source_echo_short_frames"] != PROTOCOL["echo_frames"]:
        raise RuntimeError("replication echo duration differs from original")
    payload = {
        "schema_version": 1,
        "kind": "passage_post_crossing_detector_echo_replication_v1_freeze",
        "date": DATE,
        "status": "frozen_before_independent_synthetic_generation",
        "question": "Does the same two-frame source echo reliably produce duplicate P065 crossing events without adding no-crossing false positives on new synthetic worlds?",
        "protocol": PROTOCOL,
        "method": "Reuse the untouched original echo injection with new split and seed. Evaluate 32 one-exit, 32 genuine two-exit and 32 no-exit worlds, and count distinct worlds with added duplicates.",
        "statistical_limit": "This is a small independent synthetic replication, not a proof of real-world prevalence, precision or calibration.",
        "no_tuning_policy": "Do not adjust ghost timing, confidence, fraction or gating after independent results; open no real labels.",
        "data_policy": "synthetic-only information, no model fitting, no reviewed real data",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _score_from_logits(examples, logits, *, thresholds, prominence):
    return training._evaluate_logits(
        examples, logits, thresholds=thresholds, peak_prominence=prominence,
    )


def run() -> dict:
    _require_freeze()
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("replication already executed")
    from pipeline.passage.training.resource_policy import (
        configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
    )
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="post-crossing-detector-echo-replication-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_independent_synthetic_pairs"})
        worlds = generate_local_multiplicity_worlds(
            PROTOCOL["local_worlds"], split=PROTOCOL["split"],
            base_seed=PROTOCOL["seed"],
        )
        examples = {arm: [] for arm in PROTOCOL["arms"]}
        cases: list[dict[str, Any]] = []
        for index, world in enumerate(worlds):
            if world.pattern not in PROTOCOL["patterns"]:
                continue
            item = CurriculumWorld(family=world.pattern, world=world)
            built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("independent synthetic sample lost tape")
            truth = _truth_events(item)
            actor = next((t.actor_id for t in truth if t.direction == "exit"), None)
            if actor is None:
                actor = next((a.actor_id for a in world.actors if a.scenario == "inside_passby"), None)
            if actor is None:
                raise AssertionError("no-exit world lacked inside passby")
            destination_actor = actor
            if not any(row.get("actor_id") == actor and row.get("camera_role") == "outside" for row in built.scorer_labels):
                destination_actor = next((a.actor_id for a in world.actors if a.scenario == "hall_passby"), "")
            clean_tape, clean_meta = echo._inject(
                built.tape, built.scorer_labels,
                actor=actor, destination_actor=destination_actor,
                echo_frames=0, destination_rebirth=False,
            )
            altered_tape, altered_meta = echo._inject(
                built.tape, built.scorer_labels,
                actor=actor, destination_actor=destination_actor,
                echo_frames=PROTOCOL["echo_frames"], destination_rebirth=False,
            )
            if clean_tape != built.tape:
                raise AssertionError("independent clean tape was altered")
            if altered_tape.camera_samples != built.tape.camera_samples:
                raise AssertionError("independent echo changed the source clock")
            examples["clean"].append(route._example(item, clean_tape, built.observable_event_keys))
            examples["short_source_echo"].append(route._example(item, altered_tape, built.observable_event_keys))
            cases.append({
                "world_id": world.world_id,
                "pattern": world.pattern,
                "truth_exits": sum(t.direction == "exit" for t in truth),
                "echo": altered_meta,
                "clean": clean_meta,
            })
            if (index + 1) % 24 == 0:
                print(json.dumps({"phase": "independent_echo_tapes", "source_worlds_seen": index + 1, "total": len(worlds)}), flush=True)

        _require_freeze()
        _write(RUN_STATE, {"date": DATE, "stage": "scoring_independent_p065", "worlds": len(cases)})
        model, metadata, digest = source._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        logits = {
            arm: training._logits_for_examples(model, rows, device=torch.device("cpu"))
            for arm, rows in examples.items()
        }
        scores = {
            arm: _score_from_logits(examples[arm], logits[arm], thresholds=thresholds, prominence=prominence)
            for arm in PROTOCOL["arms"]
        }
        pattern_scores = {
            arm: {
                pattern: _score_from_logits(
                    [row for row in examples[arm] if row.family == pattern],
                    [value for row, value in zip(examples[arm], logits[arm], strict=True) if row.family == pattern],
                    thresholds=thresholds, prominence=prominence,
                )
                for pattern in PROTOCOL["patterns"]
            }
            for arm in PROTOCOL["arms"]
        }

        changed_worlds = defaultdict(int)
        world_previews: list[dict] = []
        for index, case in enumerate(cases):
            row = {"world_id": case["world_id"], "pattern": case["pattern"]}
            for arm in PROTOCOL["arms"]:
                score = _score_from_logits(
                    [examples[arm][index]], [logits[arm][index]],
                    thresholds=thresholds, prominence=prominence,
                )
                row[arm] = {
                    "tp": int(score["confusion"]["tp"]),
                    "fp": int(score["confusion"]["fp"]),
                    "duplicates": int(score["duplicates"]),
                }
            row["extra_duplicates"] = row["short_source_echo"]["duplicates"] - row["clean"]["duplicates"]
            if row["extra_duplicates"] > 0:
                changed_worlds[case["pattern"]] += 1
                world_previews.append(row)

        def delta(pattern: str, metric: str) -> int:
            def value(result) -> int:
                return int(result["confusion"][metric] if metric in {"tp", "fp", "fn"} else result[metric])
            return value(pattern_scores["short_source_echo"][pattern]) - value(pattern_scores["clean"][pattern])

        population = {
            pattern: {
                "worlds": sum(case["pattern"] == pattern for case in cases),
                "ghost_worlds": sum(case["pattern"] == pattern and case["echo"].get("ghost_frames") == PROTOCOL["echo_frames"] for case in cases),
                "worlds_with_new_duplicates": changed_worlds[pattern],
            }
            for pattern in PROTOCOL["patterns"]
        }
        checks = {
            "single_population": population["local_exit_single_confuser"]["ghost_worlds"] >= PROTOCOL["min_eligible_worlds_per_pattern"],
            "double_population": population["local_double_exit"]["ghost_worlds"] >= PROTOCOL["min_eligible_worlds_per_pattern"],
            "negative_population": population["local_dual_passby"]["ghost_worlds"] >= PROTOCOL["min_eligible_worlds_per_pattern"],
            "single_duplicate_count": delta("local_exit_single_confuser", "duplicates") >= PROTOCOL["min_single_exit_extra_duplicates"],
            "single_distinct_worlds": changed_worlds["local_exit_single_confuser"] >= PROTOCOL["min_single_exit_affected_worlds"],
            "double_duplicate_count": delta("local_double_exit", "duplicates") >= PROTOCOL["min_double_exit_extra_duplicates"],
            "negative_fp": delta("local_dual_passby", "fp") <= PROTOCOL["max_no_exit_extra_fp"],
            "double_tp": delta("local_double_exit", "tp") >= PROTOCOL["min_double_exit_tp_delta"],
        }
        gate = {
            "pass": all(checks.values()), "checks": checks,
            "single_extra_duplicates": delta("local_exit_single_confuser", "duplicates"),
            "single_worlds_with_extra_duplicates": changed_worlds["local_exit_single_confuser"],
            "double_extra_duplicates": delta("local_double_exit", "duplicates"),
            "negative_fp_delta": delta("local_dual_passby", "fp"),
            "double_tp_delta": delta("local_double_exit", "tp"),
        }
        result = {
            "schema_version": 1,
            "kind": "passage_post_crossing_detector_echo_replication_v1_result",
            "date": DATE,
            "decision": "supports_independently_reproduced_detector_echo_training_family" if gate["pass"] else "close_detector_echo_as_reliable_independent_training_family",
            "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest,
            "data_policy": "independently seeded synthetic information only; no trained or selected candidate, no reviewed real",
            "population": population,
            "gate": gate,
            "scores": {arm: route._compact(value) for arm, value in scores.items()},
            "pattern_scores": {arm: {pattern: route._compact(m) for pattern, m in groups.items()} for arm, groups in pattern_scores.items()},
            "cases": cases,
            "worlds_with_extra_duplicates": world_previews,
            "production_action": "none_P065_retained",
            "next_action": "If supported, add this mechanism as a controlled, independently seeded training family with matched real double-crossing/no-crossing controls; otherwise close it without tuning the consumed timing/score.",
        }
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
