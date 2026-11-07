"""Fresh-seed 9401 confidence-mismatch challenger for frozen P065.

This runner implements the post-9301 step that was preregistered before 9301
validation and before the 2026-11-08 reviewed-real diagnosis. It keeps 9301's
guaranteed-negative transition supervision, FIFO, ambiguity gate, decoder,
thresholds, selector and acceptance gates. The only representation change is one
anonymous scalar: abs(destination_confidence - source_confidence).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage.experiment.handoff_transition_pair_relation import run as pair
from pipeline.passage.experiment.handoff_transition_compact_pair_relation import guaranteed_negative
from pipeline.passage.experiment.handoff_transition_confidence_mismatch import model as confidence_mismatch
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.source_binding import sha256_file

ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
EXPERIMENT_PREFIX = "handoff-transition-confidence-mismatch-9401-v1"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/handoff-transition-confidence-mismatch-9401-v1-freeze-20261108.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/handoff-transition-confidence-mismatch-9401-v1-result-20261108.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/handoff-transition-confidence-mismatch-9401-v1-run-state-20261108.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/handoff-transition-confidence-mismatch-9401-v1-selected-20261108.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/handoff-transition-confidence-mismatch-9401-v1-branch-20261108.pt"

POST_9301_DECISION = ROOT / "pipeline/passage/benchmark/receipts/handoff-transition-post-9301-decision-tree-20261107.json"
CLOSEOUT_9301 = ROOT / "pipeline/passage/benchmark/receipts/handoff-transition-9301-closeout-20261107.json"
CONFIDENCE_EVIDENCE = ROOT / "pipeline/passage/benchmark/receipts/handoff-compact-confidence-mismatch-diagnostic-v1-result-20261107.json"
FRESH_FIELD_CENSUS = ROOT / "pipeline/passage/benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json"

PROTOCOL = deepcopy(pair.PROTOCOL)
PROTOCOL.update({
    "train_seed": 2026129401,
    "validation_seed": 2026129402,
    "independent_dev_seed": 2026129403,
    "model_seed": 2026129404,
    "split_namespace": EXPERIMENT_PREFIX,
    "pair_relation_policy": "compact_abs_dcx_dheight_dvh_plus_abs_confidence_mismatch_v1",
    "guaranteed_negative_transition_supervision_policy": "active_exit_transition_farther_than_event_association_from_all_physical_exit_truth_v1",
})
VALIDATION_GATE = dict(pair.VALIDATION_GATE)
ACCEPTANCE = dict(pair.ACCEPTANCE)
POPULATION_GATE = dict(pair.POPULATION_GATE)

LOCAL_SOURCE_PATHS = (
    "pipeline/passage/experiment/handoff_transition_confidence_mismatch/run.py",
    "pipeline/passage/experiment/handoff_transition_confidence_mismatch/model.py",
    "pipeline/passage/experiment/handoff_transition_compact_pair_relation/guaranteed_negative.py",
    "pipeline/passage/benchmark/receipts/handoff-transition-post-9301-decision-tree-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-9301-closeout-20261107.json",
    "pipeline/passage/benchmark/receipts/handoff-compact-confidence-mismatch-diagnostic-v1-result-20261107.json",
    "pipeline/passage/benchmark/receipts/fresh-trigger-diagnostic-p065-20261108.json",
)


def _portable_text_sha256(path: Path) -> str:
    data = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _local_source_hashes() -> dict[str, str]:
    return {relative: _portable_text_sha256(ROOT / relative) for relative in LOCAL_SOURCE_PATHS}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_state(stage: str, **extra: Any) -> None:
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_transition_confidence_mismatch_9401_v1_run_state",
        "date": DATE,
        "stage": stage,
        "helper_sha256": _portable_text_sha256(Path(__file__)),
        "train_seed": int(PROTOCOL["train_seed"]),
        "validation_seed": int(PROTOCOL["validation_seed"]),
        "independent_dev_seed": int(PROTOCOL["independent_dev_seed"]),
        "model_seed": int(PROTOCOL["model_seed"]),
        **extra,
    }
    _write_json(RUN_STATE, payload)


def _build_split(name: str, seed: int, config: Mapping[str, Any]):
    broad_split = f"{EXPERIMENT_PREFIX}-{name}-broad"
    gap_split = f"{EXPERIMENT_PREFIX}-{name}-handoff-gap"
    decoy_split = f"{EXPERIMENT_PREFIX}-{name}-decoy"
    broad_raw = pair.parent._build_broad(broad_split, seed, config)
    broad_patterns = pair.parent.base._broad_pattern_map(broad_split, seed, config)
    gap_raw, gap_patterns, gap_by_arm_raw = pair.parent._build_gap(
        gap_split, seed, int(config["handoff_gap_pairs"])
    )
    decoy_raw, decoy_patterns = pair.parent._build_decoy(
        decoy_split, seed, int(config["handoff_decoy"])
    )
    broad = [pair._with_dispersion(example) for example in broad_raw]
    gap = [pair._with_dispersion(example) for example in gap_raw]
    decoy = [pair._with_dispersion(example) for example in decoy_raw]
    gap_by_world = {example.world_id: example for example in gap}
    gap_by_arm = {
        arm: [gap_by_world[example.world_id] for example in examples]
        for arm, examples in gap_by_arm_raw.items()
    }
    return broad, gap, decoy, {**broad_patterns, **gap_patterns, **decoy_patterns}, gap_by_arm


def _candidate_model(source, seed: int):
    return confidence_mismatch.candidate_model(source, seed)


def _technical_smoke() -> dict[str, Any]:
    source, _metadata, _digest = pair.parent._source_model()
    model = _candidate_model(source, 2026130291).eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if model.TRANSITION_DIM != 25 or trainable != 464:
        raise RuntimeError(
            f"9401 model contract changed: dim={model.TRANSITION_DIM} trainable={trainable}"
        )
    if tuple(confidence_mismatch.TRANSITION_FEATURE_NAMES[-4:]) != (
        "abs_destination_minus_source_cx",
        "abs_destination_minus_source_height",
        "abs_destination_minus_source_vh_750",
        "abs_destination_minus_source_confidence",
    ):
        raise RuntimeError("9401 relation feature set changed")

    steps = 4
    people = torch.zeros(1, steps, len(pair.live.CAMERA_ROLES), pair.live.MAX_PEOPLE, pair.live.PERSON_DIM)
    mask = torch.zeros(1, steps, len(pair.live.CAMERA_ROLES), pair.live.MAX_PEOPLE, dtype=torch.bool)
    camera = torch.zeros(1, steps, len(pair.live.CAMERA_ROLES), pair.live.CAMERA_META_DIM)
    lifecycle = torch.zeros(1, steps, pair.DISPERSION_LIFECYCLE_DIM)
    shaped = lifecycle.reshape(
        1, steps, len(pair.live.CAMERA_ROLES), len(pair.live.LIFECYCLE_EVENT_KINDS), pair.DISPERSION_FEATURES_PER_BUCKET
    )
    inside = pair.live.CAMERA_ROLES.index("inside")
    outside = pair.live.CAMERA_ROLES.index("outside")
    loss = pair.live.LIFECYCLE_EVENT_KINDS.index("loss")
    birth = pair.live.LIFECYCLE_EVENT_KINDS.index("birth")
    shaped[0, 0, inside, loss, 0] = 0.125
    shaped[0, 0, inside, loss, 1:] = torch.tensor([0.8, 0.1, 0.3, -0.2, 0.1, 0.4, 0.6, 0.3, 0.5, 0.0])
    shaped[0, 1, outside, birth, 0] = 0.125
    shaped[0, 1, outside, birth, 1:] = torch.tensor([0.9, 0.1, 0.4, 0.2, 0.1, 0.7, 0.6, 0.3, 0.4, 0.0])
    token, gate = model._transition_features_and_ambiguity(lifecycle, people)
    base = pair.live.SceneCrossingDirectionalModel.forward(model, people, mask, camera, lifecycle)
    candidate = model(people, mask, camera, lifecycle)
    epoch0_error = float((candidate - base).abs().max().item())
    expected_tail = torch.tensor([0.3, 0.0, 0.0, 0.1])
    tail_error = float((token[0, 1, -4:] - expected_tail).abs().max().item())
    gate_value = float(gate[0, 1].item())
    if epoch0_error != 0.0 or tail_error > 1e-6 or abs(gate_value - 1.0) > 1e-6:
        raise RuntimeError(
            f"9401 smoke failed epoch0={epoch0_error} tail={tail_error} gate={gate_value}"
        )
    return {
        "transition_dim": int(model.TRANSITION_DIM),
        "transition_feature_names": list(confidence_mismatch.TRANSITION_FEATURE_NAMES),
        "trainable_parameters": int(trainable),
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "relation_tail_max_abs_error": tail_error,
        "clean_single_transition_gate": gate_value,
        "identity_values_used": False,
        "technical_seed": 2026130291,
        "seed_policy": "technical-only; never train, validation, independent-dev or model selection",
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("9401 freeze/fresh artifacts already exist")
    post = _read_json(POST_9301_DECISION)
    closeout = _read_json(CLOSEOUT_9301)
    confidence = _read_json(CONFIDENCE_EVIDENCE)
    fresh_field = _read_json(FRESH_FIELD_CENSUS)
    expected_seeds = {
        "train": 2026129401,
        "validation": 2026129402,
        "independent_dev": 2026129403,
        "model": 2026129404,
    }
    fallback = post.get("if_9301_fails_validation_scientifically", {})
    if fallback.get("fresh_seed_family") != expected_seeds:
        raise RuntimeError("post-9301 9401 seed precommit changed")
    expected_mechanism = (
        "Retain the exact 9301 guaranteed-negative supervision and exact compact "
        "runtime/FIFO/gate/decoder/threshold/selector/gates, and append only "
        "abs(destination_confidence - source_confidence) to the 24D token, "
        "yielding 25D and 464 trainable residual parameters."
    )
    if fallback.get("next_mechanism") != expected_mechanism:
        raise RuntimeError("post-9301 9401 representation precommit changed")
    if closeout.get("decision") != "scientific_early_rejection_at_epoch_7_after_verified_recovery":
        raise RuntimeError("9301 did not close as the scientific rejection required by 9401")
    protected = closeout.get("protected_evidence", {})
    if protected.get("independent_dev_opened") is not False or protected.get("reviewed_real_opened") is not False:
        raise RuntimeError("9301 unexpectedly opened protected evidence")
    if confidence.get("probe", {}).get("augmented_better_on_all_salts") is not True:
        raise RuntimeError("confidence-mismatch diagnostic no longer supports 9401")
    if confidence.get("reviewed_real_used") is not False or confidence.get("fresh_validation_evidence") is not False:
        raise RuntimeError("confidence-mismatch diagnostic used protected evidence")
    if fresh_field.get("next_action", {}).get("trial") != "9401":
        raise RuntimeError("fresh field census does not reopen 9401")
    source, metadata, digest = pair.parent._source_model()
    del source
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_transition_confidence_mismatch_9401_v1_freeze",
        "date": DATE,
        "status": "frozen_before_fresh_synthetic_generation",
        "decision": "launch_precommitted_fresh_9401_confidence_mismatch",
        "question": "Can one precommitted anonymous source/destination confidence-mismatch relation recover handoff recall while 9301 guaranteed-negative supervision prevents the dense/churn safety debt?",
        "architecture": "Exact 9301 runtime and training contract plus only abs(destination_confidence - source_confidence), expanding the compact transition token from 24D/448 trainable parameters to 25D/464.",
        "protocol": PROTOCOL,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "population_gate": POPULATION_GATE,
        "source_p065": {"sha256": digest, "thresholds": metadata["thresholds"]},
        "technical_smoke": smoke,
        "eligibility": {
            "pass": True,
            "reason": "9301 was a scientific validation rejection and the post-9301 tree preregistered 9401 with these exact seeds and representation."
        },
        "evidence": {
            "post_9301_decision": {"path": str(POST_9301_DECISION.relative_to(ROOT)).replace("\\", "/"), "sha256": _portable_text_sha256(POST_9301_DECISION)},
            "closeout_9301": {"path": str(CLOSEOUT_9301.relative_to(ROOT)).replace("\\", "/"), "sha256": _portable_text_sha256(CLOSEOUT_9301)},
            "confidence_mismatch_diagnostic": {"path": str(CONFIDENCE_EVIDENCE.relative_to(ROOT)).replace("\\", "/"), "sha256": _portable_text_sha256(CONFIDENCE_EVIDENCE)},
            "fresh_field_census": {"path": str(FRESH_FIELD_CENSUS.relative_to(ROOT)).replace("\\", "/"), "sha256": _portable_text_sha256(FRESH_FIELD_CENSUS)},
        },
        "parent_source_hashes": pair._source_hashes(),
        "local_source_hashes": _local_source_hashes(),
        "helper_sha256": _portable_text_sha256(Path(__file__)),
        "candidate_definition_precommitted_before_fresh_real": True,
        "reviewed_real_used_for_trial_selection": True,
        "reviewed_real_used_for_parameter_or_gate_selection": False,
        "production_action": "none_P065_retained",
        "if_validation_fails": "Reject before independent dev and retire 9401/9402/9403/9404. Do not tune on consumed validation.",
        "if_validation_passes": "Freeze the exact selected state before opening 9403 independent dev. Only a synthetic winner may be integrated for one-shot reviewed-real comparison.",
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = _read_json(FREEZE)
    if frozen["helper_sha256"] != _portable_text_sha256(Path(__file__)):
        raise RuntimeError("9401 helper changed after freeze")
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("9401 protocol changed after freeze")
    if frozen["validation_gate"] != VALIDATION_GATE or frozen["independent_dev_acceptance"] != ACCEPTANCE:
        raise RuntimeError("9401 gates changed after freeze")
    if frozen["parent_source_hashes"] != pair._source_hashes():
        raise RuntimeError("9401 parent source binding changed after freeze")
    if frozen["local_source_hashes"] != _local_source_hashes():
        raise RuntimeError("9401 local source binding changed after freeze")
    for name, path in (
        ("post_9301_decision", POST_9301_DECISION),
        ("closeout_9301", CLOSEOUT_9301),
        ("confidence_mismatch_diagnostic", CONFIDENCE_EVIDENCE),
        ("fresh_field_census", FRESH_FIELD_CENSUS),
    ):
        if frozen["evidence"][name]["sha256"] != _portable_text_sha256(path):
            raise RuntimeError(f"{name} changed after 9401 freeze")
    source, _metadata, digest = pair.parent._source_model()
    del source
    if frozen["source_p065"]["sha256"] != digest:
        raise RuntimeError("P065 changed after 9401 freeze")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("9401 fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("9401 selection requires CUDA")
    device = torch.device("cuda")
    with pair.parent.exclusive_heavy_job(ROOT, action=EXPERIMENT_PREFIX):
        _write_state("building_train")
        train_broad, train_gap, train_decoy, _train_patterns, train_gap_by_arm = _build_split("train", int(PROTOCOL["train_seed"]), PROTOCOL["train"])
        _write_state("building_validation", train_broad_worlds=len(train_broad), train_gap_worlds=len(train_gap), train_decoy_worlds=len(train_decoy))
        val_broad, val_gap, val_decoy, _val_patterns, val_gap_by_arm = _build_split("validation", int(PROTOCOL["validation_seed"]), PROTOCOL["validation"])
        source, metadata, digest = pair.parent._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_all = [*train_broad, *train_gap, *train_decoy]
        val_all = [*val_broad, *val_gap, *val_decoy]
        train_fit, stats = pair._selective_training_examples(source, train_all, thresholds=thresholds, prominence=prominence, device=device)
        handoff_positive_fraction = float(stats["handoff_positive_outside_birth_worlds"]) / max(1, int(stats["handoff_positive_worlds"]))
        probe_model = _candidate_model(source, int(PROTOCOL["model_seed"])).to(device).eval()
        train_fit, negative_stats = guaranteed_negative.add_guaranteed_negative_exit_supervision(
            train_fit, probe_model, device=device
        )
        stats = {**stats, **negative_stats}
        train_decoy_transition = pair.parent._decoy_transition_stats(probe_model, train_decoy, device=device)
        val_decoy_transition = pair.parent._decoy_transition_stats(probe_model, val_decoy, device=device)
        if int(stats["handoff_gap_free_observable_exit_misses"]) < int(POPULATION_GATE["train_handoff_gap_misses_min"]):
            raise RuntimeError(f"train handoff-gap miss gate failed: {stats}")
        if int(stats["free_observable_exit_misses"]) < int(POPULATION_GATE["train_free_observable_exit_misses_min"]):
            raise RuntimeError(f"train free-exit miss gate failed: {stats}")
        if handoff_positive_fraction < float(POPULATION_GATE["train_handoff_positive_outside_birth_fraction_min"]):
            raise RuntimeError(f"train handoff positive outside-birth gate failed: {stats}")
        if int(stats["handoff_negative_outside_birth_worlds"]) > int(POPULATION_GATE["train_handoff_negative_outside_birth_worlds_max"]):
            raise RuntimeError(f"train handoff negative outside-birth gate failed: {stats}")
        if int(stats["handoff_decoy_worlds"]) < int(POPULATION_GATE["train_decoy_worlds_min"]):
            raise RuntimeError(f"train handoff decoy population gate failed: {stats}")
        minimum_decoy_fraction = float(POPULATION_GATE["decoy_transition_world_fraction_min"])
        if float(train_decoy_transition["transition_world_fraction"]) < minimum_decoy_fraction or float(val_decoy_transition["transition_world_fraction"]) < minimum_decoy_fraction:
            raise RuntimeError("decoy transition population gate failed")

        validation_baseline = pair.parent.base._eval_bundle(source.to(device), val_broad, val_gap, val_gap_by_arm, thresholds=thresholds, prominence=prominence, device=device)
        validation_decoy_baseline = pair.parent._eval_decoy(source.to(device), val_decoy, thresholds=thresholds, prominence=prominence, device=device)
        if pair.parent.base._handoff_baseline_misses(validation_baseline) < int(POPULATION_GATE["validation_handoff_gap_misses_min"]):
            raise RuntimeError("validation handoff-gap baseline has insufficient misses")

        _write_state("training", train_worlds=len(train_all), validation_worlds=len(val_all), adaptation_stats=stats, train_decoy_transition=train_decoy_transition, validation_decoy_transition=val_decoy_transition)
        model = _candidate_model(pair.parent._source_model()[0], int(PROTOCOL["model_seed"]))
        model, selected_epoch, selected_loss, history = training.train_model(
            train_fit, val_all, model_seed=int(PROTOCOL["model_seed"]), epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]), learning_rate=float(PROTOCOL["learning_rate"]), device=device,
            initial_model=model, source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
            selection_key_fn=lambda candidate: pair._budget_selection_key(
                candidate, val_broad, val_gap, val_gap_by_arm, val_decoy,
                baseline_bundle=validation_baseline, baseline_decoy=validation_decoy_baseline,
                contract=VALIDATION_GATE, thresholds=thresholds, prominence=prominence, device=device,
            ),
        )
        validation_candidate = pair.parent.base._eval_bundle(model, val_broad, val_gap, val_gap_by_arm, thresholds=thresholds, prominence=prominence, device=device)
        validation_decoy_candidate = pair.parent._eval_decoy(model, val_decoy, thresholds=thresholds, prominence=prominence, device=device)
        selected_key = list(pair._budget_selection_key(model, val_broad, val_gap, val_gap_by_arm, val_decoy, baseline_bundle=validation_baseline, baseline_decoy=validation_decoy_baseline, contract=VALIDATION_GATE, thresholds=thresholds, prominence=prominence, device=device))
        validation_gate = pair.parent._gate(validation_baseline, validation_candidate, validation_decoy_baseline, validation_decoy_candidate, VALIDATION_GATE)
        common = {
            "schema_version": 1, "kind": "passage_handoff_transition_confidence_mismatch_9401_v1_result", "date": DATE,
            "adaptation_stats": stats, "train_handoff_positive_outside_birth_fraction": handoff_positive_fraction,
            "train_decoy_transition": train_decoy_transition, "validation_decoy_transition": val_decoy_transition,
            "selected_epoch": int(selected_epoch), "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key, "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate, "validation_decoy_baseline": validation_decoy_baseline,
            "validation_decoy_candidate": validation_decoy_candidate, "validation_gate": validation_gate,
            "train_history": history, "pair_relation_policy": str(PROTOCOL["pair_relation_policy"]),
            "guaranteed_negative_transition_supervision_policy": str(PROTOCOL["guaranteed_negative_transition_supervision_policy"]),
            "selection_policy": str(PROTOCOL["selection_policy"]), "reviewed_real_used": False,
            "production_action": "none_P065_retained", "helper_sha256": _portable_text_sha256(Path(__file__)),
        }
        if not validation_gate["pass"]:
            result = {**common, "decision": "reject_before_independent_dev", "independent_dev_generated": False,
                      "seed_disposition": "train/validation/model seeds consumed; independent-dev seed remains unused"}
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
            return result

        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if name.startswith("transition_")}
        torch.save({"kind": "handoff_transition_confidence_mismatch_9401_v1_selected_state", "source_p065_sha256": digest,
                    "protocol": PROTOCOL, "selected_epoch": int(selected_epoch), "selected_validation_runtime_key": selected_key,
                    "state_dict": state, "helper_sha256": _portable_text_sha256(Path(__file__))}, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state("building_independent_dev", selected_epoch=int(selected_epoch), selected_state_sha256=selected_sha)
        dev_broad, dev_gap, dev_decoy, _dev_patterns, dev_gap_by_arm = _build_split("independent-dev", int(PROTOCOL["independent_dev_seed"]), PROTOCOL["independent_dev"])
        baseline = pair.parent.base._eval_bundle(pair.parent._source_model()[0].to(device), dev_broad, dev_gap, dev_gap_by_arm, thresholds=thresholds, prominence=prominence, device=device)
        baseline_decoy = pair.parent._eval_decoy(pair.parent._source_model()[0].to(device), dev_decoy, thresholds=thresholds, prominence=prominence, device=device)
        dev_decoy_transition = pair.parent._decoy_transition_stats(model, dev_decoy, device=device)
        if float(dev_decoy_transition["transition_world_fraction"]) < minimum_decoy_fraction:
            raise RuntimeError("independent-dev decoy transition gate failed")
        if pair.parent.base._handoff_baseline_misses(baseline) < int(POPULATION_GATE["dev_handoff_gap_misses_min"]):
            raise RuntimeError("independent dev handoff-gap baseline has insufficient misses")
        candidate = pair.parent.base._eval_bundle(model, dev_broad, dev_gap, dev_gap_by_arm, thresholds=thresholds, prominence=prominence, device=device)
        candidate_decoy = pair.parent._eval_decoy(model, dev_decoy, thresholds=thresholds, prominence=prominence, device=device)
        acceptance = pair.parent._gate(baseline, candidate, baseline_decoy, candidate_decoy, ACCEPTANCE)
        if acceptance["pass"]:
            torch.save({"kind": "handoff_transition_confidence_mismatch_9401_v1_branch", "source_p065_sha256": digest,
                        "protocol": PROTOCOL, "selected_epoch": int(selected_epoch), "selected_state_sha256": selected_sha,
                        "state_dict": state}, BRANCH)
        result = {
            **common,
            "decision": "eligible_for_runtime_integration_and_fresh_synthetic_holdout" if acceptance["pass"] else "reject_before_runtime_integration",
            "selected_state": {"path": str(SELECTED_STATE.relative_to(ROOT)).replace("\\", "/"), "sha256": selected_sha},
            "independent_dev_baseline": baseline, "independent_dev_candidate": candidate,
            "independent_dev_decoy_baseline": baseline_decoy, "independent_dev_decoy_candidate": candidate_decoy,
            "independent_dev_decoy_transition": dev_decoy_transition, "synthetic_acceptance": acceptance,
            "branch": None if not acceptance["pass"] else {"path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(BRANCH)},
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
        }
        _write_json(RESULT, result)
        _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(json.dumps({"decision": result["decision"], "selected_epoch": result.get("selected_epoch"), "validation_gate": result.get("validation_gate"), "synthetic_acceptance": result.get("synthetic_acceptance")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


