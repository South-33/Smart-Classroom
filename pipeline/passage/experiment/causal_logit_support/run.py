"""Separate neural-score and count-support causes of source-echo duplicates."""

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
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "causal-logit-support-counterfactual-v1-freeze-20261108.json"
RESULT = RECEIPTS / "causal-logit-support-counterfactual-v1-result-20261108.json"
RUN_STATE = ROOT / "pipeline/passage/experiment/causal_logit_support/output/run-state.json"
DATE = "2026-11-08"
ARMS = ("clean", "ghost")
PATTERNS = ("local_exit_single_confuser", "local_double_exit", "local_dual_passby")
PROTOCOL = {
    "seed": 2026134501,
    "split": "causal-logit-support-counterfactual-v1",
    "worlds": 192,
    "patterns": list(PATTERNS),
    "echo_frames": 2,
    "destination_rebirth": False,
    "min_eligible_per_pattern": 20,
    "min_ghost_duplicate_increase": 3,
    "arms": ["clean_scores_clean_support", "ghost_scores_clean_support", "clean_scores_ghost_support", "ghost_scores_ghost_support"],
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": source.SOURCE,
        "echo": Path(echo.__file__), "route": Path(route.__file__),
        "generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "settlement": ROOT / "pipeline/passage/scene_crossing.py",
        "simulation": ROOT / "pipeline/passage/training/train.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, payload)


def freeze() -> dict[str, Any]:
    if any(p.exists() for p in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("already frozen or begun")
    payload = {
        "schema_version": 1, "kind": "passage_causal_logit_support_counterfactual_v1_freeze",
        "date": DATE, "status": "frozen_before_synthetic_generation",
        "question": "Is a P065 source echo duplicate caused by new neural pulses, new count support, or their interaction?",
        "protocol": PROTOCOL,
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "design": "Four paired cells exchange scores and causal support while preserving physical truth and source timestamps.",
        "use": "information only; no training or parameter selection on the new split",
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL or any(frozen["sources"].get(n) != sha256_file(p) for n, p in _sources().items()):
        raise RuntimeError("frozen counterfactual changed")
    return frozen


def _build_cases() -> tuple[dict[str, list[training.SceneCrossingExample]], dict[str, dict[str, int]]]:
    worlds = generate_local_multiplicity_worlds(
        PROTOCOL["worlds"], split=PROTOCOL["split"], base_seed=PROTOCOL["seed"],
    )
    examples: dict[str, list[training.SceneCrossingExample]] = {arm: [] for arm in ARMS}
    population = defaultdict(lambda: {"eligible": 0, "injected": 0, "unavailable": 0})
    for index, world in enumerate(worlds):
        if world.pattern not in PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError("synthetic sample lost replay tape")
        truth = _truth_events(item)
        actor = next((event.actor_id for event in truth if event.direction == "exit"), None)
        if actor is None:
            actor = next((person.actor_id for person in world.actors if person.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("no-exit world lacks an inside passby actor")
        destination_actor = actor
        if not any(
            label.get("actor_id") == actor and label.get("camera_role") == "outside"
            for label in built.scorer_labels
        ):
            destination_actor = next((person.actor_id for person in world.actors if person.scenario == "hall_passby"), "")
        clean, _ = echo._inject(
            built.tape, built.scorer_labels, actor=actor, destination_actor=destination_actor,
            echo_frames=0, destination_rebirth=False,
        )
        ghost, echo_meta = echo._inject(
            built.tape, built.scorer_labels, actor=actor, destination_actor=destination_actor,
            echo_frames=PROTOCOL["echo_frames"], destination_rebirth=False,
        )
        pop = population[world.pattern]
        pop["eligible"] += 1
        if echo_meta.get("ghost_frames") != PROTOCOL["echo_frames"]:
            pop["unavailable"] += 1
            continue
        pop["injected"] += 1
        originals = route._example(item, clean, built.observable_event_keys)
        injected = route._example(item, ghost, built.observable_event_keys)
        if (
            not torch.equal(originals.timestamps_ms, injected.timestamps_ms)
            or originals.truth_events != injected.truth_events
        ):
            raise RuntimeError("injection changed timestamps or physical truth")
        examples["clean"].append(originals)
        examples["ghost"].append(injected)
        if (index + 1) % 48 == 0:
            print(json.dumps({"phase": "build", "worlds_seen": index + 1}), flush=True)
    return examples, dict(population)


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("counterfactual already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="causal-logit-support-counterfactual-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_new_synthetic_cases"})
        examples, population = _build_cases()
        sufficient = all(
            population.get(pattern, {}).get("injected", 0) >= PROTOCOL["min_eligible_per_pattern"]
            for pattern in PATTERNS
        )
        _write(RUN_STATE, {"date": DATE, "stage": "inference", "population": population})
        model, metadata, model_hash = source._source_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        logits = {arm: training._logits_for_examples(model, examples[arm], device=device) for arm in ARMS}
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "counterfactual_scoring", "population": population})

        def score(score_arm: str, support_arm: str, pattern: str | None = None) -> dict[str, Any]:
            indices = [
                index for index, example in enumerate(examples[support_arm])
                if pattern is None or example.family == pattern
            ]
            if not indices:
                raise RuntimeError(f"no counterfactual cases for {pattern}")
            metrics = training._evaluate_logits(
                [examples[support_arm][index] for index in indices],
                [logits[score_arm][index] for index in indices],
                thresholds=thresholds, peak_prominence=prominence,
            )
            return route._compact(metrics)

        scores: dict[str, Any] = {}
        per_pattern: dict[str, Any] = {}
        for score_arm in ARMS:
            for support_arm in ARMS:
                name = f"{score_arm}_scores_{support_arm}_support"
                scores[name] = score(score_arm, support_arm)
                per_pattern[name] = {pattern: score(score_arm, support_arm, pattern) for pattern in PATTERNS}
                print(json.dumps({
                    "phase": "scored", "arm": name,
                    "fp": scores[name]["fp"], "duplicates": scores[name]["duplicates"],
                }), flush=True)
        control = scores["clean_scores_clean_support"]
        neural = scores["ghost_scores_clean_support"]
        support = scores["clean_scores_ghost_support"]
        matched = scores["ghost_scores_ghost_support"]
        shifts = {
            f"{name}_added_{field}": value[field] - control[field]
            for name, value in (("matched", matched), ("neural_only", neural), ("support_only", support))
            for field in ("fp", "duplicates", "tp")
        }
        reproduced = sufficient and shifts["matched_added_duplicates"] >= PROTOCOL["min_ghost_duplicate_increase"]
        cause = (
            "neural_score_sufficient" if shifts["neural_only_added_duplicates"] >= 2
            else "count_support_sufficient" if shifts["support_only_added_duplicates"] >= 2
            else "joint_interaction_or_weak_causal_signal"
        )
        result = {
            "schema_version": 1,
            "kind": "passage_causal_logit_support_counterfactual_v1_result",
            "date": DATE,
            "decision": "inform_architecture_with_causal_owner" if reproduced else "inconclusive_replication_for_architecture_choice",
            "causal_hypothesis": cause if reproduced else "unqualified",
            "freeze_sha256": sha256_file(FREEZE), "source_p065_sha256": model_hash,
            "population": population, "population_gate": sufficient,
            "counterfactual_grid": scores, "pattern_grid": per_pattern,
            "shifts": shifts,
            "data_policy": "independent frozen synthetic information; no reviewed real or model training",
            "production_action": "none_P065_retained",
            "next_action": (
                "If neural-only creates duplicates, focus representation at the model scorer. "
                "If support-only creates duplicates, model explicit event-support ownership. "
                "If the interaction dominates, design a joint event/support model with separate true-double controls."
            ),
        }
        _write(RESULT, result)
        RUN_STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--freeze", action="store_true")
    selection.add_argument("--run", action="store_true")
    options = parser.parse_args()
    print(json.dumps(freeze() if options.freeze else run(), indent=2), flush=True)
