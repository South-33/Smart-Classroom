"""Two-stream P065 counterfactual: change neural influence, not count support.

Prior source-tracklet deletion substantially removed duplicate exits but also
removed genuine double-exit crossings. The independent result showed that a
ghost can provide useful neural evidence for a true exit. Here the *original*
physical observations always drive P065 count support and the event owner.
Only neural logits are interpolated between original and independently
echo-filtered causal streams. The detector is a fixed, previously frozen
checkpoint. Interpolation is selected on an already consumed TRAIN split;
new validation and independent splits are disjoint and precommitted.

This is an off-path feasibility experiment, NOT a live deployment. A two-pass
inference implementation would still require measured Jetson resources,
incremental causality parity, and independent reviewed-real gates.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as source
from pipeline.passage.experiment.causal_token_echo import run as birth
from pipeline.passage.experiment.event_impact_birth import run as impact
from pipeline.passage.experiment.helpful_echo_guard import run as parent
from pipeline.passage.experiment.harness.evidence_coverage import (
    audit_helpful_echo_population,
)
from pipeline.passage.training import scene_crossing as scoring
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.training.crowded_worlds import (
    generate_local_multiplicity_worlds,
    generate_dense_crowd_worlds,
    generate_multi_crossing_worlds,
    generate_continuous_stream_worlds,
)
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world, _truth_events

ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "source-preserving-neural-mediation-v1-freeze-20261108.json"
RESULT = RECEIPTS / "source-preserving-neural-mediation-v1-result-20261108.json"
STATE = ROOT / "pipeline/passage/experiment/source_preserving_mediation/output/state-v1.json"
SELECTED = ROOT / "pipeline/passage/experiment/source_preserving_mediation/output/frozen-mediation-v1.json"

PROTOCOL = {
    "train": "reuse_helpful_echo_guard_v2_train_only",
    "validation_worlds": 384, "independent_worlds": 384,
    "validation_seed": 2026135202, "independent_seed": 2026135203,
    "validation_broad_seed": 2026135212, "independent_broad_seed": 2026135213,
    "broad_each": 18,
    "selection_grid_original_neural_weight": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "minimum_train_fp_reduction": 2,
    "minimum_validation_fp_reduction": 2,
    "minimum_independent_fp_reduction": 2,
    "required_hardcase_coverage": "at least 1 helpful double exit exact and jitter, 2 harmful each, 20 double-exit worlds",
    "selection": "first safe minimum_FP candidate, tie break smaller ghost influence; never select on validation or independent",
    "model_source": "v2_helpful_echo_guard_frozen_checkpoint",
    "route_threshold": "unchanged_v2_frozen_checkpoint",
    "neural_path": "two causal P065 passes; unchanged source stream support, only exit logits interpolate",
    "candidate_on_train": "never_drop_any_physical_route_from_support",
    "candidate_on_validation": "same as train, no model adjustment",
}


def _sources() -> dict[str, Path]:
    return {
        "runner": Path(__file__), "p065": source.SOURCE,
        "prior_detector": parent.WINNER,
        "prior_detector_result": parent.RESULT,
        "prior_detector_source": Path(parent.__file__),
        "prior_feature_extractor": Path(birth.__file__),
        "prior_event_scoring": Path(impact.__file__),
        "runtime_scorer": ROOT / "pipeline/passage/training/scene_crossing.py",
        "source_model": ROOT / "pipeline/passage/scene_crossing.py",
        "simulation": ROOT / "pipeline/passage/training/train.py",
        "worlds": ROOT / "pipeline/passage/training/crowded_worlds.py",
        "echo_intervention": Path(echo.__file__),
        "coverage": ROOT / "pipeline/passage/experiment/harness/evidence_coverage.py",
        "tests": ROOT / "pipeline/passage/experiment/source_preserving_mediation/test/test_run.py",
    }


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source._write_json(path, value)


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, STATE, SELECTED)):
        raise RuntimeError("v1 dual neural mediation already frozen or started")
    prior = json.loads(parent.RESULT.read_text(encoding="utf-8"))
    if prior.get("decision") != "reject_helpful_echo_guard_on_independent":
        raise RuntimeError("prerequisite helpful-echo model rejection unavailable")
    if sha256_file(parent.WINNER) != prior.get("selected_model_sha256"):
        raise RuntimeError("prior neural detector checkpoint changed")
    output = {
        "schema_version": 1,
        "kind": "passage_source_preserving_neural_mediation_v1_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_validation_or_independent_generation",
        "hypothesis": "Keeping original source count support, while attenuating only neural echo influence, prevents the recall loss caused by deleting beneficial ghost tracklets.",
        "protocol": PROTOCOL,
        "train_only_selection": "Choose one fixed interpolation coefficient using v2 consumed training population; no validation epoch or threshold search.",
        "validation_policy": "Hard-case coverage is required from unchanged P065 paired clean/ghost teacher before scoring any challenger; never append a consumed validation population.",
        "independent_policy": "Independent opens only if the selected frozen alpha passes new validation event gates with no lost true crossing. No deployment from synthetic evidence.",
        "source_hashes": {name: sha256_file(path) for name, path in _sources().items()},
        "production_action": "none_P065_retained",
    }
    _write(FREEZE, output)
    return output


def _verify() -> None:
    receipt = json.loads(FREEZE.read_text(encoding="utf-8"))
    if receipt.get("protocol") != PROTOCOL or any(
        receipt["source_hashes"].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError("mediation protocol or frozen sources mutated")


def _cases(split: str):
    if split == "train":
        return parent._cases("train")
    worlds = generate_local_multiplicity_worlds(
        PROTOCOL[f"{split}_worlds"], split=f"source-preserving-mediation-v1-{split}",
        base_seed=PROTOCOL[f"{split}_seed"],
    )
    cases = []
    population = Counter()
    for world in worlds:
        if world.pattern not in birth.PATTERNS:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError("synthetic replay has no source observations")
        actor = next((event.actor_id for event in _truth_events(item) if event.direction == "exit"), None)
        if actor is None:
            actor = next((p.actor_id for p in world.actors if p.scenario == "inside_passby"), None)
        if actor is None:
            raise RuntimeError("source-only no-exit control has no inside actor")
        destination = actor
        if not any(label.get("actor_id") == actor and label.get("camera_role") == "outside"
                   for label in built.scorer_labels):
            destination = next((p.actor_id for p in world.actors if p.scenario == "hall_passby"), "")
        injected, metadata = echo._inject(
            built.tape, built.scorer_labels, actor=actor, destination_actor=destination,
            echo_frames=2, destination_rebirth=False,
        )
        if metadata.get("ghost_frames") != 2:
            continue
        original_keys = {birth._key(row) for row in built.tape.observations}
        ghost_keys = frozenset({birth._key(row) for row in injected.observations} - original_keys)
        if len(ghost_keys) != 1:
            raise RuntimeError("counterfactual ghost route identity is not unique")
        observable = frozenset(built.observable_event_keys)
        cases.extend((
            birth.Case(item, built.tape, observable, f"echo_{world.pattern}_clean"),
            birth.Case(item, injected, observable, f"echo_{world.pattern}_ghost", ghost_keys),
            birth.Case(
                item, birth._jitter_ghost(injected, ghost_keys, world_id=world.world_id),
                observable, f"echo_{world.pattern}_jitter", ghost_keys,
            ),
        ))
        population[world.pattern] += 1
    for index, (name, generator) in enumerate((
        ("dense_crowd", generate_dense_crowd_worlds),
        ("multi_crossing", generate_multi_crossing_worlds),
        ("continuous_stream", generate_continuous_stream_worlds),
    )):
        worlds = generator(
            PROTOCOL["broad_each"], split=f"source-preserving-mediation-v1-{split}-{name}",
            base_seed=PROTOCOL[f"{split}_broad_seed"] + index * 101,
        )
        for world in worlds:
            item = CurriculumWorld(family=name, world=world)
            built = samples_for_world(item, retain_scorer_labels=False, start_observe_seconds=1.0)
            if built.tape is None:
                raise RuntimeError("broad control missing observations")
            cases.append(birth.Case(item, built.tape, frozenset(built.observable_event_keys), name))
    return cases, {"cases": len(cases), "eligible_echo_worlds": dict(population),
                   "broad_cases": 3 * PROTOCOL["broad_each"]}


def blend_logits(original: torch.Tensor, filtered: torch.Tensor, *, alpha: float) -> torch.Tensor:
    """Preserve entry logits bit-for-bit; blend *only* exit neural scores.

    The two component models are causal. A deterministic convex combination
    is causal too. The supplied full original example, including tracker and
    support edges, is always used at event settlement.
    """
    if original.shape != filtered.shape or original.ndim != 3 or original.shape[1:] != (2, 2):
        raise ValueError("P065 original/filtered logits must share T×2×2 shape")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be 0..1")
    exit_scores = filtered[:, 1, :] * (1.0 - alpha) + original[:, 1, :] * alpha
    return torch.stack((original[:, 0, :], exit_scores), dim=1)


def _confidence_model() -> tuple[impact.ImpactModel, float]:
    frozen = torch.load(parent.WINNER, map_location="cpu", weights_only=True)
    expected = (*birth.FEATURES, *impact.CONTEXT_NAMES)
    if frozen.get("feature_contract") != expected:
        raise RuntimeError("birth detector feature contract changed")
    cutoff = float(frozen["threshold"])
    if not 0.0 < cutoff < 1.0:
        raise RuntimeError("birth detector threshold unqualified")
    detector = impact.ImpactModel().eval()
    detector.load_state_dict(frozen["state_dict"])
    return detector, cutoff


def _physical_information(cases, examples, original_logits, *, thresholds, prominence):
    """P065 teacher and physical truth only; no candidate model decisions."""
    metrics = [impact._score_one(example, logits, thresholds, prominence)
               for example, logits in zip(examples, original_logits, strict=True)]
    clean = {str(case.item.world.world_id): metric
             for case, metric in zip(cases, metrics, strict=True)
             if case.family.endswith("_clean")}
    helpful = Counter()
    harmful = Counter()
    harmful_worlds = set()
    helpful_worlds = set()
    for case, metric in zip(cases, metrics, strict=True):
        if not case.ghost_keys:
            continue
        control = clean.get(str(case.item.world.world_id))
        if control is None:
            raise RuntimeError("paired physical truth clean control unavailable")
        if metric["tp"] > control["tp"]:
            helpful[case.family] += 1
            helpful_worlds.add(str(case.item.world.world_id))
        if metric["fp"] > control["fp"] and metric["tp"] == control["tp"]:
            harmful[case.family + "_caused_fp"] += 1
            harmful_worlds.add(str(case.item.world.world_id))
    population = Counter(case.item.family for case in cases if case.family.endswith("_clean"))
    return {
        "helpful": {"helpful_ghost_cases": sum(helpful.values()), "by_family": dict(helpful)},
        "event_effects": {"causal_cases": sum(harmful.values()), "births": dict(harmful)},
        "population": {"eligible_echo_worlds": dict(population)},
        "helpful_distinct_worlds": len(helpful_worlds),
        "harmful_distinct_worlds": len(harmful_worlds),
    }


def _filter_logit_stream(
    model, device, detector, cutoff, cases, examples, original, birth_rows,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Change only P065 neural inputs in the secondary causal stream."""
    modified = []
    selected_routes = []
    details: dict[str, dict[str, int]] = defaultdict(lambda: {
        "cases": 0, "selected": 0, "injected_selected": 0, "genuine_selected": 0,
    })
    for case, example, logits, births in zip(cases, examples, original, birth_rows, strict=True):
        probabilities = impact._probabilities(detector, births)
        selected = frozenset(
            row.route for row, score in zip(births, probabilities, strict=True) if score >= cutoff
        )
        # Ghost identities/actor labels are used ONLY for retrospective
        # diagnostics. They never influence which route gets selected.
        count = details[case.family]
        count["cases"] += 1
        count["selected"] += len(selected)
        count["injected_selected"] += len(selected & case.ghost_keys)
        count["genuine_selected"] += len(selected - case.ghost_keys)
        selected_routes.append(selected)
        if not selected:
            modified.append(logits)
            continue
        alternate = birth._remove_routes(case.tape, selected)
        alternate_example = birth_case_example(case, alternate)
        if not torch.equal(alternate_example.timestamps_ms, example.timestamps_ms):
            raise RuntimeError("secondary causal stream changed original sample clock")
        if alternate_example.truth_events != example.truth_events:
            raise RuntimeError("secondary stream altered physical truth")
        filtered = scoring._logits_for_examples(model, [alternate_example], device=device)[0]
        modified.append(filtered)
    return modified, {
        "selected_route_count": sum(map(len, selected_routes)),
        "genuine_route_count": sum(len(selected - case.ghost_keys)
                                   for selected, case in zip(selected_routes, cases, strict=True)),
        "per_family": dict(details),
    }


def birth_case_example(case, tape):
    """Reconstruct only the secondary stream's neural tensor contract."""
    return birth._model_example(case, tape)


def _metrics(cases, examples, logits, *, thresholds, prominence) -> dict[str, Any]:
    totals, families = impact._aggregate(cases, examples, logits, thresholds, prominence)
    return {"total": source._compact(totals), "families": families}


def _gate(
    before: Mapping[str, Any], after: Mapping[str, Any], *, minimum_gain: int,
    helpful_loss: int, selected_details: Mapping[str, Any],
) -> dict[str, Any]:
    base, result = before["total"], after["total"]
    checks = {
        "preserve_total_true_crossings": result["tp"] >= base["tp"],
        "preserve_total_false_negatives": result["fn"] <= base["fn"],
        "reduce_false_positives": base["fp"] - result["fp"] >= minimum_gain,
        "do_not_increase_duplicates": result["duplicates"] <= base["duplicates"],
        "do_not_increase_wrong_directions": result["wrong_direction"] <= base["wrong_direction"],
        "no_genuine_tracklet_removed_in_neural_stream": selected_details["genuine_route_count"] == 0,
        "no_helpful_echo_true_exit_lost": helpful_loss == 0,
    }
    for family in sorted(set(before["families"]) | set(after["families"])):
        old = before["families"].get(family, {})
        new = after["families"].get(family, {})
        checks[f"{family}:tp"] = new.get("tp", 0) >= old.get("tp", 0)
        checks[f"{family}:fp"] = new.get("fp", 0) <= old.get("fp", 0)
        checks[f"{family}:fn"] = new.get("fn", 0) <= old.get("fn", 0)
    return {
        "pass": all(checks.values()), "checks": checks,
        "tp_delta": result["tp"] - base["tp"],
        "fp_delta": result["fp"] - base["fp"],
        "duplicate_delta": result["duplicates"] - base["duplicates"],
        "helpful_echo_true_exits_lost": helpful_loss,
    }


def _helpful_loss(cases, examples, original, blended, *, thresholds, prominence) -> int:
    helpful, _ = parent._helpful_cases(cases, examples, original, thresholds, prominence)
    lost = 0
    for is_helpful, example, base_scores, changed in zip(
        helpful, examples, original, blended, strict=True,
    ):
        if not is_helpful:
            continue
        base = impact._score_one(example, base_scores, thresholds, prominence)
        candidate = impact._score_one(example, changed, thresholds, prominence)
        lost += max(0, base["tp"] - candidate["tp"])
    return lost


def _score_alpha(cases, examples, original, filtered, alpha, *, thresholds, prominence,
                 minimum_gain, selected_details) -> dict[str, Any]:
    proposed = [blend_logits(initial, alternative, alpha=alpha)
                for initial, alternative in zip(original, filtered, strict=True)]
    baseline = _metrics(cases, examples, original, thresholds=thresholds, prominence=prominence)
    candidate = _metrics(cases, examples, proposed, thresholds=thresholds, prominence=prominence)
    lost = _helpful_loss(cases, examples, original, proposed, thresholds=thresholds, prominence=prominence)
    gate = _gate(baseline, candidate, minimum_gain=minimum_gain,
                 helpful_loss=lost, selected_details=selected_details)
    return {"alpha": alpha, "baseline": baseline, "candidate": candidate, "gate": gate}


def _source_batch(split, model, device, thresholds, prominence):
    cases, population = _cases(split)
    examples, original, births, _ = impact._teacher_data(
        cases, model, device, thresholds, prominence, train_mode=split == "train",
    )
    # This metadata comes only from the fixed P065 teacher and physical truth.
    # It is collected before evaluating any interpolation candidate.
    evidence = _physical_information(
        cases, examples, original, thresholds=thresholds, prominence=prominence,
    )
    return cases, population, examples, original, births, evidence


def _score_and_report(split, model, device, detector, cutoff, alpha,
                      thresholds, prominence, *, minimum_gain):
    cases, population, examples, original, births, evidence = _source_batch(
        split, model, device, thresholds, prominence,
    )
    coverage = audit_helpful_echo_population(
        validation_population=evidence["population"],
        validation_helpful=evidence["helpful"],
        validation_event_effects=evidence["event_effects"],
    )
    report: dict[str, Any] = {
        "population": population, "source_only_evidence": evidence,
        "hardcase_coverage": coverage,
    }
    if not coverage["qualified"]:
        report["decision"] = "source_hardcase_coverage_insufficient"
        return report
    filtered, selected = _filter_logit_stream(
        model, device, detector, cutoff, cases, examples, original, births,
    )
    report["selected_route_details"] = selected
    report["event_scores"] = _score_alpha(
        cases, examples, original, filtered, alpha,
        thresholds=thresholds, prominence=prominence,
        minimum_gain=minimum_gain, selected_details=selected,
    )
    report["decision"] = (
        "synthetic_gate_pass" if report["event_scores"]["gate"]["pass"]
        else "synthetic_gate_failed"
    )
    return report


def run() -> dict[str, Any]:
    _verify()
    if any(path.exists() for path in (RESULT, STATE, SELECTED)):
        raise RuntimeError("source-preserving mediation trial already ran")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="source-preserving-neural-mediation-v1"):
        _write(STATE, {"stage": "build_prior_frozen_train", "independent_opened": False})
        model, metadata, digest = source._source_model()
        model.eval().requires_grad_(False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        detector, cutoff = _confidence_model()
        cases, population, examples, original, births, evidence = _source_batch(
            "train", model, device, thresholds, prominence,
        )
        _write(STATE, {"stage": "two_stream_train_replay", "population": population,
                       "train_source_hardcases": evidence["helpful"], "independent_opened": False})
        filtered, selected = _filter_logit_stream(
            model, device, detector, cutoff, cases, examples, original, births,
        )
        history = []
        for alpha in PROTOCOL["selection_grid_original_neural_weight"]:
            report = _score_alpha(
                cases, examples, original, filtered, alpha,
                thresholds=thresholds, prominence=prominence,
                minimum_gain=PROTOCOL["minimum_train_fp_reduction"],
                selected_details=selected,
            )
            history.append(report)
            print(json.dumps({
                "phase": "train_ghost_influence_grid", "alpha": alpha,
                "baseline": report["baseline"]["total"],
                "candidate": report["candidate"]["total"],
                "gate": report["gate"],
            }), flush=True)
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": "passage_source_preserving_neural_mediation_v1_result",
            "date": "2026-11-08",
            "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest,
            "prior_detector_sha256": sha256_file(parent.WINNER),
            "train_population": population,
            "train_source_only_evidence": evidence,
            "train_selected_routes": selected,
            "train_alpha_grid": history,
            "independent_generated": False,
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
        }
        safe = [row for row in history if row["gate"]["pass"]]
        if not safe:
            result.update(
                decision="reject_neural_only_mediation_on_consumed_train",
                next_action="A two-stream score-only intervention cannot safely retain P065 close exits on training worlds; do not open new validation or independent data.",
            )
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result

        selected_row = min(safe, key=lambda row: (
            row["candidate"]["total"]["fp"],
            row["alpha"],
        ))
        alpha = float(selected_row["alpha"])
        _write(SELECTED, {
            "selected_original_neural_weight": alpha,
            "train_source": "prior_frozen_helpful_echo_guard_v2_train_only",
            "prior_classifier_sha256": sha256_file(parent.WINNER),
            "p065_sha256": digest,
            "freeze_sha256": sha256_file(FREEZE),
            "selection": "min_train_false_positives_subject_to_all_true_crossing_gates",
        })
        result["selected_alpha"] = alpha
        result["selected_frozen_sha256"] = sha256_file(SELECTED)
        _write(STATE, {"stage": "new_validation_source_only_hardcases",
                       "selected_alpha": alpha, "independent_opened": False})
        validation = _score_and_report(
            "validation", model, device, detector, cutoff, alpha,
            thresholds, prominence, minimum_gain=PROTOCOL["minimum_validation_fp_reduction"],
        )
        result["validation"] = validation
        _verify()
        if validation["decision"] != "synthetic_gate_pass":
            result.update(
                decision="reject_mediation_before_independent",
                next_action="Do not reuse or augment consumed validation after source-coverage or event gate failure.",
            )
            _write(RESULT, result)
            STATE.unlink(missing_ok=True)
            return result

        _write(STATE, {"stage": "frozen_alpha_independent", "independent_opened": True,
                       "selected_alpha": alpha, "selected_sha256": sha256_file(SELECTED)})
        independent = _score_and_report(
            "independent", model, device, detector, cutoff, alpha,
            thresholds, prominence, minimum_gain=PROTOCOL["minimum_independent_fp_reduction"],
        )
        result.update(
            independent_generated=True, independent=independent,
            decision=("supports_live_parity_and_blind_real_review"
                      if independent["decision"] == "synthetic_gate_pass"
                      else "reject_mediation_on_independent"),
            next_action="Synthetic evidence is not a deployment gate: require live incremental parity, resource limits and new independently blind-reviewed real footage.",
        )
        _write(RESULT, result)
        STATE.unlink(missing_ok=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
