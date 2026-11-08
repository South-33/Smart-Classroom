"""Learn which newly born source fragments *cause* P065 false events.

Paired source-echo interventions provide offline causal labels on train worlds.
At inference the classifier receives only current and prior camera-local
geometry, and P065 scores available no later than the birth decision tick.
The numeric route ID is never learned; it is only a camera-local equality key.
P065 remains deployed. No independent sample is opened unless fresh validation
both reduces real settled event FPs and protects every genuine crossing.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as prior
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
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
FREEZE = RECEIPTS / "event-impact-birth-v1-freeze-20261108.json"
RESULT = RECEIPTS / "event-impact-birth-v1-result-20261108.json"
STATE = ROOT / "pipeline/passage/experiment/event_impact_birth/output/state-v1.json"
WINNER = ROOT / "pipeline/passage/experiment/event_impact_birth/output/winner-v1.pt"
PROTOCOL = {
    "train": "reuse_only_causal_token_echo_v1_train_seed_2026134801",
    "validation_seed": 2026134902,
    "independent_seed": 2026134903,
    "validation_worlds": 192,
    "independent_worlds": 192,
    "validation_broad_seed": 2026134912,
    "independent_broad_seed": 2026134913,
    "broad_each": 12,
    "model_seed": 2026134921,
    "echo_frames": 2,
    "jitter_ghost_validation": True,
    "classifier": "v1_birth_26d_plus_10d_p065_past_scores_context_48_24_1",
    "epochs": 80,
    "lr": 0.001,
    "batch_size": 128,
    "max_positive_weight": 60.0,
    "min_impact_train_positives": 5,
    "min_validation_echo_worlds_per_pattern": 20,
    "min_validation_fp_reduction": 2,
    "min_independent_fp_reduction": 2,
    "threshold": "max(0.5,nextafter(max_genuine_birth_validation_score,+infinity))",
    "causal_label": "injected_source_route_increases_p065_FP_count_without_increasing_TP_count_vs_unchanged_clean_truth",
    "no_reweighting_or_threshold_search_after_validation": True,
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__),
        "source_model": source.SOURCE,
        "source_birth_features": Path(prior.__file__),
        "source_birth_negative_result": prior.RESULT,
        "echo_intervention": Path(echo.__file__),
        "scene_model": ROOT / "pipeline/passage/scene_crossing.py",
        "scoring": ROOT / "pipeline/passage/training/scene_crossing.py",
        "simulation": ROOT / "pipeline/passage/training/train.py",
        "generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "route_replay": Path(route.__file__),
        "tests": ROOT / "pipeline/passage/experiment/event_impact_birth/test/test_run.py",
    }


def _write(path: Path, body: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, body)


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, STATE, WINNER)):
        raise RuntimeError("impact trial already frozen or started")
    previous = json.loads(prior.RESULT.read_text(encoding="utf-8"))
    if previous.get("decision") != "reject_causal_token_echo_recognizer_before_independent":
        raise RuntimeError("prior model failure not established")
    payload = {
        "schema_version": 1, "kind": "passage_event_impact_birth_v1_freeze", "date": "2026-11-08",
        "status": "frozen_before_new_synthetic_validation_generation",
        "hypothesis": "A causal model can distinguish false detector tracklets that create a second P065 settled event from benign artifacts, using source-local birth context plus the P065 score state at birth.",
        "protocol": PROTOCOL,
        "train_reuse_policy": "Only already consumed v1 train worlds; event effects are computed once there, never trained on v1 validation.",
        "validation_policy": "One prespecified conservative calibration, zero genuine route removals, nonregressing genuine TPs and protected family event errors. Do not open independent if any gate fails.",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, payload)
    return payload


def _verify() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("protocol") != PROTOCOL or any(payload["sources"].get(n) != sha256_file(p) for n, p in _sources().items()):
        raise RuntimeError("frozen event-impact trial mutated")


def _new_cases(split: str) -> tuple[list[prior.Case], dict[str, Any]]:
    """Keep the previous untouched train source; new splits get new seeds."""
    if split == "train":
        return prior._cases("train")
    worlds = generate_local_multiplicity_worlds(
        PROTOCOL[f"{split}_worlds"], split=f"event-impact-birth-v1-{split}",
        base_seed=PROTOCOL[f"{split}_seed"],
    )
    examples: list[prior.Case] = []
    population = Counter()
    for world in worlds:
        if world.pattern not in prior.PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        generated = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if generated.tape is None:
            raise RuntimeError("echo world missing physical observations")
        actor = next((event.actor_id for event in _truth_events(item) if event.direction == "exit"), None)
        if actor is None:
            actor = next((p.actor_id for p in world.actors if p.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("no-exit control lacks inside passby")
        dest = actor
        if not any(label.get("actor_id") == actor and label.get("camera_role") == "outside" for label in generated.scorer_labels):
            dest = next((p.actor_id for p in world.actors if p.scenario == "hall_passby"), "")
        ghost, meta = echo._inject(
            generated.tape, generated.scorer_labels,
            actor=actor, destination_actor=dest,
            echo_frames=PROTOCOL["echo_frames"], destination_rebirth=False,
        )
        if int(meta.get("ghost_frames", 0)) != PROTOCOL["echo_frames"]:
            continue
        old_routes = {prior._key(row) for row in generated.tape.observations}
        added = frozenset({prior._key(row) for row in ghost.observations} - old_routes)
        if len(added) != 1:
            raise RuntimeError("injected route cannot be isolated")
        keys = frozenset(generated.observable_event_keys)
        examples.extend((
            prior.Case(item, generated.tape, keys, f"echo_{world.pattern}_clean"),
            prior.Case(item, ghost, keys, f"echo_{world.pattern}_ghost", added),
        ))
        if PROTOCOL["jitter_ghost_validation"]:
            examples.append(prior.Case(
                item, prior._jitter_ghost(ghost, added, world_id=world.world_id), keys,
                f"echo_{world.pattern}_jitter", added,
            ))
        population[world.pattern] += 1
    broad = {
        "dense_crowd": generate_dense_crowd_worlds,
        "multi_crossing": generate_multi_crossing_worlds,
        "continuous_stream": generate_continuous_stream_worlds,
    }
    for index, (family, generator) in enumerate(broad.items()):
        for world in generator(
            PROTOCOL["broad_each"], split=f"event-impact-birth-v1-{split}-{family}",
            base_seed=PROTOCOL[f"{split}_broad_seed"] + index * 101,
        ):
            item = CurriculumWorld(family=family, world=world)
            generated = samples_for_world(item, retain_scorer_labels=False, start_observe_seconds=1.0)
            if generated.tape is None:
                raise RuntimeError("broad control has no tape")
            examples.append(prior.Case(item, generated.tape, frozenset(generated.observable_event_keys), family))
    return examples, {"cases": len(examples), "eligible_echo_worlds": dict(population),
                      "broad_cases": sum(case.family in broad for case in examples)}


CONTEXT_NAMES = (
    "p065_entry_current", "p065_entry_overflow_current",
    "p065_exit_current", "p065_exit_overflow_current",
    "p065_exit_previous_peak", "p065_exit_overflow_previous_peak",
    "p065_entry_previous_peak", "inside_visible_count", "outside_visible_count",
    "outside_camera_occupancy",
)


@dataclass(frozen=True)
class ImpactBirth:
    route: tuple[str, int]
    feature: tuple[float, ...]
    injected: bool
    harmful: bool


def _context(example: training.SceneCrossingExample,
             logits: torch.Tensor, timestamp_ms: float) -> tuple[float, ...]:
    """Use frozen P065 causal output only up to this route's first frame."""
    index = max(0, min(
        len(example.timestamps_ms) - 1,
        int(torch.searchsorted(example.timestamps_ms, torch.tensor(timestamp_ms, dtype=torch.float64)).item()),
    ))
    if float(example.timestamps_ms[index]) > timestamp_ms and index > 0:
        index -= 1
    if float(example.timestamps_ms[index]) > timestamp_ms:
        # A model tick after the birth would be future evidence. On a birth
        # preceding the first available tick, expose no model state instead.
        return (0.0,) * len(CONTEXT_NAMES)
    start = index
    while start > 0 and float(example.timestamps_ms[start - 1]) >= timestamp_ms - 1500.0:
        start -= 1
    scores = torch.sigmoid(logits)
    now = scores[index]
    earlier = scores[start:index] if start < index else scores[index:index + 1]
    value = (
        float(now[0, 0]), float(now[0, 1]),
        float(now[1, 0]), float(now[1, 1]),
        float(earlier[:, 1, 0].max()), float(earlier[:, 1, 1].max()),
        float(earlier[:, 0, 0].max()),
        float(example.people_mask[index, 0].sum()) / 8.0,
        float(example.people_mask[index, 1].sum()) / 8.0,
        float(example.camera_meta[index, 1, 3]),
    )
    if any(not math.isfinite(v) for v in value):
        raise RuntimeError("invalid causal model context")
    return value


def _births(case: prior.Case, example: training.SceneCrossingExample,
            logits: torch.Tensor, *, harmful_ghost: bool = False) -> list[ImpactBirth]:
    timestamp_by_route: dict[tuple[str, int], float] = {}
    for row in case.tape.observations:
        route_key = prior._key(row)
        timestamp_by_route[route_key] = min(
            timestamp_by_route.get(route_key, math.inf), float(row["timestamp_ms"]),
        )
    return [
        ImpactBirth(
            route=birth.route,
            feature=(*birth.features, *_context(example, logits, timestamp_by_route[birth.route])),
            injected=birth.route in case.ghost_keys,
            harmful=bool(harmful_ghost and birth.route in case.ghost_keys),
        )
        for birth in prior.birth_features(case.tape, echo_keys=case.ghost_keys)
    ]


class ImpactModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(len(prior.FEATURES) + len(CONTEXT_NAMES), 48), nn.ReLU(),
            nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values).squeeze(-1)


def _score_one(example: training.SceneCrossingExample,
               logits: torch.Tensor, threshold, prominence) -> dict[str, int]:
    metrics = training._evaluate_logits(
        [example], [logits], thresholds=threshold, peak_prominence=prominence,
    )
    return {key: int(metrics["confusion"][key]) for key in ("tp", "fp", "fn")}


def _teacher_data(
    cases: Sequence[prior.Case], model, device: torch.device, threshold, prominence,
    *, train_mode: bool,
) -> tuple[list[training.SceneCrossingExample], list[torch.Tensor], list[list[ImpactBirth]], dict]:
    examples = [prior._model_example(case, case.tape) for case in cases]
    logits = training._logits_for_examples(model, examples, device=device)
    metrics = [_score_one(example, output, threshold, prominence)
               for example, output in zip(examples, logits, strict=True)]
    clean: dict[str, dict[str, int]] = {}
    for case, metric in zip(cases, metrics, strict=True):
        if case.family.endswith("_clean"):
            clean[str(case.item.world.world_id)] = metric
    harmful = 0
    ghost_positive = 0
    rows: list[list[ImpactBirth]] = []
    outcomes = Counter()
    for index, (case, example, output, metric) in enumerate(zip(cases, examples, logits, metrics, strict=True)):
        control = clean.get(str(case.item.world.world_id))
        bad = bool(
            case.ghost_keys and control is not None
            and metric["fp"] > control["fp"]
            and metric["tp"] == control["tp"]
        )
        outcomes[f"{case.family}_caused_fp"] += int(bad)
        harmful += int(bad)
        births = _births(case, example, output, harmful_ghost=bad)
        ghost_positive += sum(row.harmful for row in births)
        rows.append(births)
        if (index + 1) % 64 == 0:
            print(json.dumps({"phase": "teacher_causal_labels", "training": train_mode, "cases": index + 1,
                              "causal_positive_routes": ghost_positive}), flush=True)
    return examples, logits, rows, {
        "causal_positive_routes": ghost_positive,
        "causal_cases": harmful,
        "candidate_births": sum(len(row) for row in rows),
        "births": dict(outcomes),
    }


def _fit(rows: list[ImpactBirth]) -> tuple[ImpactModel, dict[str, Any]]:
    positive = sum(row.harmful for row in rows)
    if positive < PROTOCOL["min_impact_train_positives"]:
        raise RuntimeError("causal-impact labels too rare for prespecified training")
    negative = len(rows) - positive
    inputs = torch.tensor([row.feature for row in rows], dtype=torch.float32)
    targets = torch.tensor([float(row.harmful) for row in rows], dtype=torch.float32)
    random.seed(PROTOCOL["model_seed"])
    torch.manual_seed(PROTOCOL["model_seed"])
    network = ImpactModel()
    optimizer = torch.optim.AdamW(network.parameters(), lr=PROTOCOL["lr"], weight_decay=0.001)
    generator = torch.Generator().manual_seed(PROTOCOL["model_seed"])
    weight = min(PROTOCOL["max_positive_weight"], negative / positive)
    history = []
    for epoch in range(1, PROTOCOL["epochs"] + 1):
        network.train()
        losses = []
        for order in torch.randperm(len(rows), generator=generator).split(PROTOCOL["batch_size"]):
            loss = F.binary_cross_entropy_with_logits(
                network(inputs[order]), targets[order], pos_weight=inputs.new_tensor(weight),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses)})
        if epoch % 20 == 0:
            print(json.dumps({"phase": "impact_training", **history[-1]}), flush=True)
    return network.eval(), {
        "positive_births": positive, "negative_births": negative,
        "parameters": sum(param.numel() for param in network.parameters()),
        "history": history,
    }


@torch.inference_mode()
def _probabilities(model: ImpactModel, births: Sequence[ImpactBirth]) -> list[float]:
    if not births:
        return []
    return torch.sigmoid(model(torch.tensor([row.feature for row in births], dtype=torch.float32))).tolist()


def _threshold(model: ImpactModel, rows: Sequence[list[ImpactBirth]]) -> tuple[float, dict[str, Any]]:
    scored = [(row, probability)
              for births in rows for row, probability in zip(births, _probabilities(model, births), strict=True)]
    genuine = [prob for row, prob in scored if not row.injected]
    harmful = [prob for row, prob in scored if row.harmful]
    if not genuine or not harmful:
        raise RuntimeError("missing real or causal-positive validation births")
    # Only a conservative zero-loss-of-real-birth threshold is permitted.
    decision = max(0.5, math.nextafter(max(genuine), math.inf))
    impact_above = sum(prob >= decision for prob in harmful)
    return decision, {
        "threshold": decision, "max_genuine_score": max(genuine),
        "causal_positive_births": len(harmful),
        "selected_causal_positive_births": impact_above,
        "genuine_births": len(genuine),
        "genuine_removed": sum(prob >= decision for prob in genuine),
        "any_injected_above": sum(prob >= decision for row, prob in scored if row.injected),
    }


def _aggregate(
    cases: Sequence[prior.Case], examples: Sequence[training.SceneCrossingExample],
    logits: Sequence[torch.Tensor], threshold, prominence,
) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    metrics = training._evaluate_logits(examples, logits, thresholds=threshold, peak_prominence=prominence)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, case in enumerate(cases):
        groups[case.family].append(index)
    grouped = {}
    for family, indices in groups.items():
        report = training._evaluate_logits(
            [examples[i] for i in indices], [logits[i] for i in indices],
            thresholds=threshold, peak_prominence=prominence,
        )
        grouped[family] = {
            name: int(report["confusion"][name]) for name in ("tp", "fp", "fn")
        }
    return metrics, grouped


def _event_trial(
    source_model, classifier: ImpactModel,
    cases: Sequence[prior.Case], examples: Sequence[training.SceneCrossingExample],
    logits: Sequence[torch.Tensor], births: Sequence[list[ImpactBirth]],
    cutoff: float, threshold, prominence, device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    removed = []
    adjusted: list[training.SceneCrossingExample] = []
    for case, example, births_for_case in zip(cases, examples, births, strict=True):
        probabilities = _probabilities(classifier, births_for_case)
        routes = frozenset(
            row.route for row, value in zip(births_for_case, probabilities, strict=True)
            if value >= cutoff
        )
        removed.append(routes)
        adjusted.append(
            prior._model_example(case, prior._remove_routes(case.tape, routes)) if routes else example
        )
    output_logits = [
        logits[index] if not removed[index]
        else training._logits_for_examples(source_model, [example], device=device)[0]
        for index, example in enumerate(adjusted)
    ]
    baseline, families_before = _aggregate(cases, examples, logits, threshold, prominence)
    candidate, families_after = _aggregate(cases, adjusted, output_logits, threshold, prominence)
    removed_by_family = defaultdict(lambda: {"cases": 0, "total": 0, "injected": 0, "genuine": 0, "harmful_injected": 0})
    for case, selected, rows in zip(cases, removed, births, strict=True):
        count = removed_by_family[case.family]
        count["cases"] += 1
        count["total"] += len(selected)
        count["injected"] += len(selected & case.ghost_keys)
        count["genuine"] += len(selected - case.ghost_keys)
        count["harmful_injected"] += sum(row.harmful for row in rows if row.route in selected)
    return (
        {"total": source._compact(baseline), "families": families_before},
        {"total": source._compact(candidate), "families": families_after},
        dict(removed_by_family),
    )


def _gate(before: Mapping[str, Any], after: Mapping[str, Any], removals: Mapping[str, Any],
          *, minimum_reduction: int) -> dict[str, Any]:
    base, candidate = before["total"], after["total"]
    checks = {
        "overall_tp_preserved": candidate["tp"] >= base["tp"],
        "overall_fp_reduced": base["fp"] - candidate["fp"] >= minimum_reduction,
        "overall_fn_not_increased": candidate["fn"] <= base["fn"],
        "overall_duplicates_not_increased": candidate["duplicates"] <= base["duplicates"],
        "overall_wrong_directions_not_increased": candidate["wrong_direction"] <= base["wrong_direction"],
        "never_remove_genuine_birth": all(row["genuine"] == 0 for row in removals.values()),
        "remove_causal_ghost_in_exact_arm": sum(
            row["harmful_injected"] for name, row in removals.items() if name.endswith("_ghost")
        ) >= 2,
        "remove_causal_ghost_in_jitter_arm": sum(
            row["harmful_injected"] for name, row in removals.items() if name.endswith("_jitter")
        ) >= 2,
    }
    for family in sorted(set(before["families"]) | set(after["families"])):
        original = before["families"].get(family, {})
        modified = after["families"].get(family, {})
        checks[f"family_{family}_tp"] = modified.get("tp", 0) >= original.get("tp", 0)
        checks[f"family_{family}_fp"] = modified.get("fp", 0) <= original.get("fp", 0)
        checks[f"family_{family}_fn"] = modified.get("fn", 0) <= original.get("fn", 0)
    return {
        "pass": all(checks.values()), "checks": checks,
        "tp_delta": candidate["tp"] - base["tp"],
        "fp_delta": candidate["fp"] - base["fp"],
        "duplicates_delta": candidate["duplicates"] - base["duplicates"],
    }


def run() -> dict[str, Any]:
    _verify()
    if any(p.exists() for p in (RESULT, STATE, WINNER)):
        raise RuntimeError("event-impact run already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="event-impact-birth-v1"):
        _write(STATE, {"stage": "replay_previously_consumed_train", "date": "2026-11-08"})
        model, metadata, digest = source._source_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        threshold = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train, train_population = _new_cases("train")
        _, _, train_births, train_effects = _teacher_data(
            train, model, device, threshold, prominence, train_mode=True,
        )
        result: dict[str, Any] = {
            "schema_version": 1, "kind": "passage_event_impact_birth_v1_result",
            "date": "2026-11-08", "freeze_sha256": sha256_file(FREEZE),
            "p065_sha256": digest,
            "train_population": train_population, "train_event_effects": train_effects,
            "production_action": "none_P065_retained",
            "independent_generated": False,
            "reviewed_real_used": False,
        }
        if train_effects["causal_positive_routes"] < PROTOCOL["min_impact_train_positives"]:
            result.update(decision="abort_insufficient_event_impact_train_labels")
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        train_rows = [row for rows in train_births for row in rows]
        classifier, fit = _fit(train_rows)
        result["training"] = fit
        _write(STATE, {"stage": "build_new_validation", "train_impact_positives": train_effects["causal_positive_routes"]})
        validation, validation_population = _new_cases("validation")
        _verify()
        examples, logits, births, effects = _teacher_data(
            validation, model, device, threshold, prominence, train_mode=False,
        )
        probability_cutoff, classification = _threshold(classifier, births)
        result.update(validation_population=validation_population, validation_event_effects=effects,
                      birth_classification=classification)
        population_eligible = all(
            validation_population["eligible_echo_worlds"].get(family, 0) >= PROTOCOL["min_validation_echo_worlds_per_pattern"]
            for family in prior.PATTERNS
        )
        _write(STATE, {"stage": "scoring_frozen_validation", "validation_population": validation_population})
        baseline, candidate, removed = _event_trial(
            model, classifier, validation, examples, logits, births,
            probability_cutoff, threshold, prominence, device,
        )
        gate = _gate(baseline, candidate, removed, minimum_reduction=PROTOCOL["min_validation_fp_reduction"])
        result.update(validation_population_gate=population_eligible,
                      baseline=baseline, candidate=candidate, removals=removed, validation_gate=gate)
        if not population_eligible or not gate["pass"]:
            result.update(decision="reject_event_impact_birth_model_before_independent",
                          next_action="Do not refit or change threshold on consumed validation. Test richer joint person/event representation or collect new independent real supervision.")
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result
        WINNER.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": classifier.state_dict(), "threshold": probability_cutoff,
                    "feature_contract": (*prior.FEATURES, *CONTEXT_NAMES),
                    "p065_sha256": digest, "freeze_sha256": sha256_file(FREEZE)}, WINNER)
        winner_sha = sha256_file(WINNER)
        _write(STATE, {"stage": "validation_winner_frozen_before_independent",
                       "winner_sha256": winner_sha, "threshold": probability_cutoff})
        independent, independent_population = _new_cases("independent")
        independent_examples, independent_logits, independent_births, independent_effects = _teacher_data(
            independent, model, device, threshold, prominence, train_mode=False,
        )
        independent_baseline, independent_candidate, independent_removals = _event_trial(
            model, classifier, independent, independent_examples, independent_logits, independent_births,
            probability_cutoff, threshold, prominence, device,
        )
        independent_gate = _gate(independent_baseline, independent_candidate, independent_removals,
                                 minimum_reduction=PROTOCOL["min_independent_fp_reduction"])
        result.update(
            independent_generated=True,
            independent_population=independent_population,
            independent_event_effects=independent_effects,
            independent_baseline=independent_baseline,
            independent_candidate=independent_candidate,
            independent_removals=independent_removals,
            independent_gate=independent_gate,
            winner_sha256=winner_sha,
            decision=("supports_parity_and_blind_review_trial" if independent_gate["pass"]
                      else "reject_event_impact_birth_model_on_independent"),
            next_action="Runtime equivalence and independent reviewed-real footage are mandatory before promoting a candidate.",
        )
        _write(RESULT, result)
        STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
