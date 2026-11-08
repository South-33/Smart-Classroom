"""Second, independent trial of an event-impact birth model with rescue protection.

The first model removed 20 independent synthetic false positives but lost one
true close exit: a synthetic ghost had supplied helpful neural evidence. This
trial reuses its frozen selected checkpoint as an initialization and trains on
a NEW source-echo population. It strongly protects ghost interventions which
increase true exits, even when they also cause false positives. Future model
selection and independent cohorts are disjoint from the prior consumed splits.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.nn import functional as F

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.event_impact_birth import run as first
from pipeline.passage.experiment.causal_token_echo import run as birth
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.training.crowded_worlds import (
    generate_continuous_stream_worlds, generate_dense_crowd_worlds,
    generate_local_multiplicity_worlds, generate_multi_crossing_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "helpful-echo-guard-v2-freeze-20261108.json"
RESULT = RECEIPTS / "helpful-echo-guard-v2-result-20261108.json"
STATE = ROOT / "pipeline/passage/experiment/helpful_echo_guard/output/state-v2.json"
WINNER = ROOT / "pipeline/passage/experiment/helpful_echo_guard/output/winner-v2.pt"
PROTOCOL = {
    "initialization": "frozen_v1_selected_checkpoint_not_deployed",
    "train_seed": 2026135101,
    "validation_seed": 2026135102,
    "independent_seed": 2026135103,
    "train_worlds": 384,
    "validation_worlds": 192,
    "independent_worlds": 192,
    "train_broad_seed": 2026135111,
    "validation_broad_seed": 2026135112,
    "independent_broad_seed": 2026135113,
    "broad_each": 12,
    "model_seed": 2026135121,
    "epochs": 35,
    "batch_size": 128,
    "learning_rate": 0.0003,
    "harmful_weight": 25.0,
    "helpful_protection_weight": 40.0,
    "genuine_birth_protection_weight": 3.0,
    "benign_ghost_weight": 1.0,
    "minimum_helpful_train_births": 1,
    "minimum_harmful_train_births": 8,
    "min_validation_eligible_per_pattern": 20,
    "min_validation_fp_gain": 2,
    "min_independent_fp_gain": 2,
    "threshold": "one_shot_max_of_half_and_strictly_above_max_genuine_validation_birth",
    "rescue_label": "ghost_intervention_added_one_or_more_p065_true_positives_vs_clean_physical_truth",
    "no_threshold_or_epoch_reselection_after_validation": True,
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": source.SOURCE,
        "v1_runner": Path(first.__file__),
        "v1_selected_checkpoint": first.WINNER,
        "v1_independent_rejection": first.RESULT,
        "source_birth_features": Path(birth.__file__),
        "source_echo_injection": Path(echo.__file__),
        "source_simulator": ROOT / "pipeline/passage/training/train.py",
        "source_generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "tests": ROOT / "pipeline/passage/experiment/helpful_echo_guard/test/test_run.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, payload)


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, STATE, WINNER)):
        raise RuntimeError("v2 already frozen or started")
    prior = json.loads(first.RESULT.read_text(encoding="utf-8"))
    if prior.get("decision") != "reject_event_impact_birth_model_on_independent":
        raise RuntimeError("v1 independent result not the expected safety failure")
    if sha256_file(first.WINNER) != prior.get("winner_sha256"):
        raise RuntimeError("v1 selected checkpoint bytes do not match rejection receipt")
    payload = {
        "schema_version": 1, "kind": "passage_helpful_echo_guard_v2_freeze",
        "date": "2026-11-08", "status": "frozen_before_generating_new_train_and_validation",
        "hypothesis": "Explicit costly negative supervision for ghost routes that rescue a genuine crossing can retain v1's FP reduction without the observed independent recall loss.",
        "protocol": PROTOCOL,
        "training": "Use v1 selected weights as initialization; new synthetic training worlds only. Training truth labels require paired P065 clean and ghost settlement, but features see no actor identity or future frames.",
        "gates": "No genuine birth removal, no helpful ghost removal, no lost TP or new FP in any validated family; exact and jittered echo false events must improve. Independent data opens only after validation model is frozen.",
        "source_hashes": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> None:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL or any(frozen["source_hashes"].get(name) != sha256_file(path) for name, path in _sources().items()):
        raise RuntimeError("frozen v2 source mismatch")


def _cases(split: str) -> tuple[list[birth.Case], dict[str, Any]]:
    worlds = generate_local_multiplicity_worlds(
        PROTOCOL[f"{split}_worlds"], split=f"helpful-echo-guard-v2-{split}",
        base_seed=PROTOCOL[f"{split}_seed"],
    )
    cases: list[birth.Case] = []
    population = Counter()
    for world in worlds:
        if world.pattern not in birth.PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        generated = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if generated.tape is None:
            raise RuntimeError("missing paired source tape")
        actor = next((row.actor_id for row in _truth_events(item) if row.direction == "exit"), None)
        if actor is None:
            actor = next((p.actor_id for p in world.actors if p.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("no-exit control lacks inside source")
        destination = actor
        if not any(row.get("actor_id") == actor and row.get("camera_role") == "outside" for row in generated.scorer_labels):
            destination = next((p.actor_id for p in world.actors if p.scenario == "hall_passby"), "")
        changed, data = echo._inject(
            generated.tape, generated.scorer_labels,
            actor=actor, destination_actor=destination,
            echo_frames=2, destination_rebirth=False,
        )
        if data.get("ghost_frames") != 2:
            continue
        routes = {birth._key(row) for row in generated.tape.observations}
        ghost_keys = frozenset({birth._key(row) for row in changed.observations} - routes)
        if len(ghost_keys) != 1:
            raise RuntimeError("ghost intervention altered more than one local route")
        observable = frozenset(generated.observable_event_keys)
        cases.extend((
            birth.Case(item, generated.tape, observable, f"echo_{world.pattern}_clean"),
            birth.Case(item, changed, observable, f"echo_{world.pattern}_ghost", ghost_keys),
        ))
        if split != "train":
            cases.append(birth.Case(
                item, birth._jitter_ghost(changed, ghost_keys, world_id=world.world_id),
                observable, f"echo_{world.pattern}_jitter", ghost_keys,
            ))
        population[world.pattern] += 1
    for index, (family, generator) in enumerate((
        ("dense_crowd", generate_dense_crowd_worlds),
        ("multi_crossing", generate_multi_crossing_worlds),
        ("continuous_stream", generate_continuous_stream_worlds),
    )):
        for world in generator(
            PROTOCOL["broad_each"], split=f"helpful-echo-guard-v2-{split}-{family}",
            base_seed=PROTOCOL[f"{split}_broad_seed"] + index * 101,
        ):
            item = CurriculumWorld(family=family, world=world)
            generated = samples_for_world(item, retain_scorer_labels=False, start_observe_seconds=1.0)
            if generated.tape is None:
                raise RuntimeError("broad scene lacks observation tape")
            cases.append(birth.Case(item, generated.tape, frozenset(generated.observable_event_keys), family))
    return cases, {"cases": len(cases), "eligible_echo_worlds": dict(population)}


def _helpful_cases(cases, examples, logits, thresholds, prominence):
    """Diagnostic causal labels from paired P065 scoring on training data."""
    metrics = [first._score_one(row, scores, thresholds, prominence)
               for row, scores in zip(examples, logits, strict=True)]
    clean = {
        case.item.world.world_id: value
        for case, value in zip(cases, metrics, strict=True)
        if case.family.endswith("_clean")
    }
    helpful = [
        bool(case.ghost_keys and case.item.world.world_id in clean
             and value["tp"] > clean[case.item.world.world_id]["tp"])
        for case, value in zip(cases, metrics, strict=True)
    ]
    population = Counter(case.family for case, is_helpful in zip(cases, helpful, strict=True) if is_helpful)
    return helpful, {"helpful_ghost_cases": sum(helpful), "by_family": dict(population)}


def _fit(detector, cases, rows, helpful):
    if not (len(cases) == len(rows) == len(helpful)):
        raise RuntimeError("model input and causal labels misaligned")
    features, labels, weights = [], [], []
    counts = Counter()
    for case, births, useful in zip(cases, rows, helpful, strict=True):
        for row in births:
            rescue = useful and row.route in case.ghost_keys
            if row.harmful and rescue:
                raise RuntimeError("birth labelled both harmful and helpful")
            label_type = (
                "harmful" if row.harmful else
                "helpful" if rescue else
                "genuine" if not row.injected else "other_echo"
            )
            weight = {
                "harmful": PROTOCOL["harmful_weight"],
                "helpful": PROTOCOL["helpful_protection_weight"],
                "genuine": PROTOCOL["genuine_birth_protection_weight"],
                "other_echo": PROTOCOL["benign_ghost_weight"],
            }[label_type]
            counts[label_type] += 1
            features.append(row.feature)
            labels.append(float(row.harmful))
            weights.append(weight)
    if (
        counts["helpful"] < PROTOCOL["minimum_helpful_train_births"]
        or counts["harmful"] < PROTOCOL["minimum_harmful_train_births"]
    ):
        return {"pass": False, "counts": dict(counts), "reason": "insufficient_train_causal_labels"}
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=0.001)
    torch.manual_seed(PROTOCOL["model_seed"])
    generator = torch.Generator().manual_seed(PROTOCOL["model_seed"])
    history = []
    for epoch in range(1, PROTOCOL["epochs"] + 1):
        indices = torch.randperm(len(y), generator=generator)
        losses = []
        detector.train()
        for batch in indices.split(PROTOCOL["batch_size"]):
            output = detector(x[batch])
            loss = (F.binary_cross_entropy_with_logits(output, y[batch], reduction="none") * w[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(detector.parameters(), 3.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses)})
        if epoch % 10 == 0:
            print(json.dumps({"phase": "helpful_echo_fit", **history[-1]}), flush=True)
    detector.eval()
    return {"pass": True, "counts": dict(counts), "history": history}


def _gate(detector, cases, births, helpful, threshold, before, after, removals, *, min_gain):
    gate = first._gate(before, after, removals, minimum_reduction=min_gain)
    helpful_removed = sum(
        sum(row.route in case.ghost_keys and probability >= threshold
            for row, probability in zip(rows, first._probabilities(detector, rows), strict=True))
        for case, rows, rescue in zip(cases, births, helpful, strict=True) if rescue
    )
    gate["checks"]["preserve_all_helpful_echo_routes"] = helpful_removed == 0
    gate["pass"] = all(gate["checks"].values())
    gate["helpful_ghost_routes_removed"] = helpful_removed
    gate["helpful_ghost_cases"] = sum(helpful)
    return gate


def _evaluate_split(split, model, detector, thresholds, prominence, device):
    cases, population = _cases(split)
    examples, logits, births, effects = first._teacher_data(
        cases, model, device, thresholds, prominence, train_mode=False,
    )
    helpful, summary = _helpful_cases(cases, examples, logits, thresholds, prominence)
    return cases, population, examples, logits, births, effects, helpful, summary


def _score_split(detector, model, split_rows, cutoff, thresholds, prominence, device, *, min_gain):
    cases, population, examples, logits, births, effects, helpful, summary = split_rows
    before, after, removals = first._event_trial(
        model, detector, cases, examples, logits, births,
        cutoff, thresholds, prominence, device,
    )
    gate = _gate(detector, cases, births, helpful, cutoff, before, after, removals, min_gain=min_gain)
    return {
        "population": population, "event_effects": effects, "helpful": summary,
        "baseline": before, "candidate": after,
        "removals": removals, "gate": gate,
    }


def run() -> dict[str, Any]:
    _verify()
    if any(path.exists() for path in (RESULT, STATE, WINNER)):
        raise RuntimeError("helpful-echo trial already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="helpful-echo-guard-v2"):
        _write(STATE, {"stage": "build_new_train"})
        checkpoint = torch.load(first.WINNER, map_location="cpu", weights_only=True)
        if checkpoint.get("feature_contract") != (*birth.FEATURES, *first.CONTEXT_NAMES):
            raise RuntimeError("prior checkpoint uses a different feature contract")
        detector = first.ImpactModel().eval()
        detector.load_state_dict(checkpoint["state_dict"])
        model, metadata, p065_digest = source._source_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train, train_population = _cases("train")
        train_examples, train_logits, train_births, effects = first._teacher_data(
            train, model, device, thresholds, prominence, train_mode=True,
        )
        helpful, helpful_summary = _helpful_cases(
            train, train_examples, train_logits, thresholds, prominence,
        )
        fit = _fit(detector, train, train_births, helpful)
        result: dict[str, Any] = {
            "schema_version": 1, "kind": "passage_helpful_echo_guard_v2_result",
            "date": "2026-11-08", "freeze_sha256": sha256_file(FREEZE),
            "p065_sha256": p065_digest, "initial_model_sha256": sha256_file(first.WINNER),
            "train_population": train_population, "train_effects": effects,
            "train_helpful": helpful_summary, "fit": fit,
            "production_action": "none_P065_retained",
            "reviewed_real_used": False, "independent_generated": False,
        }
        if not fit["pass"]:
            result["decision"] = "abort_insufficient_helpful_training_evidence"
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        _write(STATE, {"stage": "build_disjoint_validation", "train_helpful": helpful_summary})
        validation = _evaluate_split("validation", model, detector, thresholds, prominence, device)
        _verify()
        _cases_dev, population_dev, _ex_dev, _logits_dev, births_dev, _effects_dev, _helpful_dev, _summary_dev = validation
        cutoff, classification = first._threshold(detector, births_dev)
        scored_dev = _score_split(
            detector, model, validation, cutoff, thresholds, prominence, device,
            min_gain=PROTOCOL["min_validation_fp_gain"],
        )
        eligible = all(
            population_dev["eligible_echo_worlds"].get(family, 0) >= PROTOCOL["min_validation_eligible_per_pattern"]
            for family in birth.PATTERNS
        )
        result.update(validation=scored_dev, validation_population_gate=eligible,
                      classification=classification)
        if not eligible or not scored_dev["gate"]["pass"]:
            result.update(
                decision="reject_helpful_echo_guard_before_independent",
                next_action="Do not select a different threshold or training epoch on consumed validation.",
            )
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result

        WINNER.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": detector.state_dict(), "threshold": cutoff,
            "feature_contract": (*birth.FEATURES, *first.CONTEXT_NAMES),
            "p065_sha256": p065_digest, "freeze_sha256": sha256_file(FREEZE),
        }, WINNER)
        digest = sha256_file(WINNER)
        _write(STATE, {"stage": "validation_checkpoint_frozen_before_independent",
                       "winner_sha256": digest, "threshold": cutoff})
        independent = _evaluate_split("independent", model, detector, thresholds, prominence, device)
        scored_ind = _score_split(
            detector, model, independent, cutoff, thresholds, prominence, device,
            min_gain=PROTOCOL["min_independent_fp_gain"],
        )
        population_ind = independent[1]
        eligible_ind = all(
            population_ind["eligible_echo_worlds"].get(family, 0) >= PROTOCOL["min_validation_eligible_per_pattern"]
            for family in birth.PATTERNS
        )
        accepted = scored_ind["gate"]["pass"] and eligible_ind
        result.update(
            independent_generated=True, independent=scored_ind,
            independent_population_gate=eligible_ind,
            selected_model_sha256=digest,
            decision=("supports_runtime_parity_and_blind_review" if accepted
                      else "reject_helpful_echo_guard_on_independent"),
            next_action="If independent passes, prove causal live runtime parity and frozen reviewed-real nonregression before promotion. Synthetic data alone is insufficient.",
        )
        _write(RESULT, result)
        STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--freeze", action="store_true")
    selection.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
