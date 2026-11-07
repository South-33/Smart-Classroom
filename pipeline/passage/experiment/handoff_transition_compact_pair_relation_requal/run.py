"""Fresh requalification of the exact compact pair-relation residual.

The original 9101/9301 handoff metrics were later found to use aliased stream
IDs for the 600 ms and 1200 ms handoff-gap arms.  This runner changes no model,
training, decoder, threshold, or gate behavior.  It uses the corrected unique
arm stream IDs and fresh seeds to determine whether the exact 448-parameter
compact residual has a real zero-safety-debt recall gain.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_compact_pair_relation import model as compact
from pipeline.passage.experiment.handoff_transition_pair_relation import run as pair
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
EXPERIMENT_PREFIX = "handoff-transition-compact-pair-relation-requal-v1"
OLD_FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-transition-compact-pair-relation-r1-v1-freeze-20261107.json"
)
ALIAS_INVALIDATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-transition-historical-gap-stream-alias-invalidation-20261108.json"
)
FIX_RECEIPT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v1-stream-alias-invalidation-20261108.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-transition-compact-pair-relation-requal-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-transition-compact-pair-relation-requal-v1-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-transition-compact-pair-relation-requal-v1-run-state-20261108.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-transition-compact-pair-relation-requal-v1-selected-20261108.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-transition-compact-pair-relation-requal-v1-branch-20261108.pt"
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


_historical = _read_json(OLD_FREEZE)
PROTOCOL = deepcopy(_historical["protocol"])
PROTOCOL.update(
    {
        "train_seed": 2026132101,
        "validation_seed": 2026132102,
        "independent_dev_seed": 2026132103,
        "model_seed": 2026132104,
        "split_namespace": EXPERIMENT_PREFIX,
    }
)
VALIDATION_GATE = dict(_historical["validation_gate"])
ACCEPTANCE = dict(_historical["independent_dev_acceptance"])
POPULATION_GATE = dict(_historical["population_gate"])

LOCAL_SOURCE_PATHS = (
    "pipeline/passage/experiment/handoff_transition_compact_pair_relation_requal/run.py",
    "pipeline/passage/experiment/handoff_transition_compact_pair_relation/model.py",
    "pipeline/passage/experiment/handoff_transition_pair_relation/run.py",
    "pipeline/passage/experiment/handoff_transition_decoy_fifo/run.py",
    "pipeline/passage/experiment/subject_handoff_gap_reproduction/run.py",
    "pipeline/passage/benchmark/receipts/handoff-transition-historical-gap-stream-alias-invalidation-20261108.json",
    "pipeline/passage/benchmark/receipts/handoff-candidate-hidden-verifier-v1-stream-alias-invalidation-20261108.json",
    "pipeline/passage/benchmark/receipts/handoff-transition-compact-pair-relation-r1-v1-freeze-20261107.json",
)


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8-sig")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _local_source_hashes() -> dict[str, str]:
    return {relative: _portable_sha256(ROOT / relative) for relative in LOCAL_SOURCE_PATHS}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_state(stage: str, **extra: Any) -> None:
    if FREEZE.is_file():
        _require_freeze()
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_handoff_transition_compact_pair_relation_requal_v1_run_state",
            "date": DATE,
            "stage": stage,
            "helper_sha256": _portable_sha256(Path(__file__)),
            "train_seed": int(PROTOCOL["train_seed"]),
            "validation_seed": int(PROTOCOL["validation_seed"]),
            "independent_dev_seed": int(PROTOCOL["independent_dev_seed"]),
            "model_seed": int(PROTOCOL["model_seed"]),
            **extra,
        },
    )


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
    world_ids = [str(example.world_id) for example in gap]
    if len(world_ids) != len(set(world_ids)):
        raise RuntimeError("corrected handoff-gap streams are not unique")
    gap_by_world = {str(example.world_id): example for example in gap}
    gap_by_arm = {
        arm: [gap_by_world[str(example.world_id)] for example in examples]
        for arm, examples in gap_by_arm_raw.items()
    }
    arm_ids = {arm: {str(example.world_id) for example in rows} for arm, rows in gap_by_arm.items()}
    if arm_ids.get("gap_600ms", set()) & arm_ids.get("gap_1200ms", set()):
        raise RuntimeError("corrected handoff-gap arm streams still overlap")
    return broad, gap, decoy, {**broad_patterns, **gap_patterns, **decoy_patterns}, gap_by_arm


def _candidate_model(source, seed: int):
    return compact.candidate_model(source, seed)


def _technical_smoke() -> dict[str, Any]:
    source, _metadata, digest = pair.parent._source_model()
    model = _candidate_model(source, 2026132190).eval()
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    trainable_count = sum(value.numel() for value in model.parameters() if value.requires_grad)
    if compact.HandoffCompactPairRelationDirectionalModel.TRANSITION_DIM != 24:
        raise RuntimeError("compact transition dimension changed")
    if trainable != ["transition_input.weight", "transition_head.weight"] or trainable_count != 448:
        raise RuntimeError(f"compact trainable contract changed: {trainable} {trainable_count}")
    generator = torch.Generator().manual_seed(2026132190)
    steps = 5
    people = torch.randn(
        1, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator
    )
    mask = torch.rand(
        1, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator
    ) > 0.5
    camera = torch.randn(
        1, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator
    )
    lifecycle = torch.zeros(1, steps, pair.DISPERSION_LIFECYCLE_DIM)
    with torch.inference_mode():
        baseline = source(people, mask, camera, None)
        candidate = model(people, mask, camera, lifecycle)
    epoch0_error = float((candidate - baseline).abs().max().item())
    if epoch0_error > 1e-6:
        raise RuntimeError(f"compact requalification epoch-zero parity failed: {epoch0_error}")
    return {
        "transition_dim": 24,
        "transition_hidden_dim": 16,
        "trainable_parameters": int(trainable_count),
        "trainable_parameter_names": trainable,
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "identity_values_used": False,
        "technical_seed": 2026132190,
        "source_p065_sha256": digest,
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("compact requalification artifacts already exist")
    invalidation = _read_json(ALIAS_INVALIDATION)
    if invalidation.get("decision") != "invalidate_historical_handoff_arm_and_aggregate_gap_metrics":
        raise RuntimeError("historical alias invalidation changed")
    fix = _read_json(FIX_RECEIPT)
    if fix.get("decision") != "invalid_before_independent_dev":
        raise RuntimeError("authoritative gap stream fix evidence changed")
    source, metadata, digest = pair.parent._source_model()
    del source
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_transition_compact_pair_relation_requal_v1_freeze",
        "date": DATE,
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Does the exact historical compact 24-D pair-relation residual produce a real "
            "zero-safety-debt handoff recall gain after correcting the handoff-arm stream alias?"
        ),
        "architecture": (
            "Exact compact 24-D transition token with abs_dcx, abs_dheight and abs_dvh pair "
            "relations, 16-unit zero-init residual, 448 trainable parameters, newest-first "
            "3 s FIFO, fractional source-batch ambiguity gate, exact P065 decoder and thresholds."
        ),
        "protocol": PROTOCOL,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "population_gate": POPULATION_GATE,
        "stream_integrity": {
            "required": "all gap examples have unique world_id values and 600/1200 ms arm ID sets are disjoint",
            "historical_metrics_used_for_selection": False,
        },
        "evidence": {
            "historical_alias_invalidation": {
                "path": str(ALIAS_INVALIDATION.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(ALIAS_INVALIDATION),
            },
            "authoritative_stream_fix": {
                "path": str(FIX_RECEIPT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FIX_RECEIPT),
            },
            "historical_exact_architecture_freeze": {
                "path": str(OLD_FREEZE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(OLD_FREEZE),
                "role": "architecture, protocol and gates only; historical aliased handoff metrics are not selection evidence",
            },
        },
        "source_p065": {
            "path": "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt",
            "sha256": digest,
            "thresholds": metadata["thresholds"],
        },
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "technical_smoke": smoke,
        "local_source_hashes": _local_source_hashes(),
        "helper_sha256": _portable_sha256(Path(__file__)),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "if_validation_fails": "Reject before independent dev. Do not tune width, learning rate, features, supervision or gates on the consumed fresh validation.",
        "if_validation_passes": "Freeze exact selected state before opening 2026132103 independent dev.",
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = _read_json(FREEZE)
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("compact requalification helper changed after freeze")
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("compact requalification protocol changed after freeze")
    if frozen.get("validation_gate") != VALIDATION_GATE or frozen.get("independent_dev_acceptance") != ACCEPTANCE:
        raise RuntimeError("compact requalification gates changed after freeze")
    if frozen.get("local_source_hashes") != _local_source_hashes():
        raise RuntimeError("compact requalification source binding changed")
    for name, path in (
        ("historical_alias_invalidation", ALIAS_INVALIDATION),
        ("authoritative_stream_fix", FIX_RECEIPT),
        ("historical_exact_architecture_freeze", OLD_FREEZE),
    ):
        if frozen["evidence"][name]["sha256"] != sha256_file(path):
            raise RuntimeError(f"compact requalification evidence changed: {name}")
    source, _metadata, digest = pair.parent._source_model()
    del source
    if frozen["source_p065"]["sha256"] != digest:
        raise RuntimeError("P065 changed after compact requalification freeze")
    return frozen


def _population_check(stats, train_decoy_transition, val_decoy_transition, baseline_bundle) -> float:
    positive_fraction = float(stats["handoff_positive_outside_birth_worlds"]) / max(
        1, int(stats["handoff_positive_worlds"])
    )
    if int(stats["handoff_gap_free_observable_exit_misses"]) < int(POPULATION_GATE["train_handoff_gap_misses_min"]):
        raise RuntimeError(f"train handoff-gap miss gate failed: {stats}")
    if int(stats["free_observable_exit_misses"]) < int(POPULATION_GATE["train_free_observable_exit_misses_min"]):
        raise RuntimeError(f"train free-exit miss gate failed: {stats}")
    if positive_fraction < float(POPULATION_GATE["train_handoff_positive_outside_birth_fraction_min"]):
        raise RuntimeError(f"train handoff positive outside-birth gate failed: {stats}")
    if int(stats["handoff_negative_outside_birth_worlds"]) > int(POPULATION_GATE["train_handoff_negative_outside_birth_worlds_max"]):
        raise RuntimeError(f"train handoff negative outside-birth gate failed: {stats}")
    if int(stats["handoff_decoy_worlds"]) < int(POPULATION_GATE["train_decoy_worlds_min"]):
        raise RuntimeError(f"train handoff decoy gate failed: {stats}")
    minimum = float(POPULATION_GATE["decoy_transition_world_fraction_min"])
    if float(train_decoy_transition["transition_world_fraction"]) < minimum or float(val_decoy_transition["transition_world_fraction"]) < minimum:
        raise RuntimeError("decoy transition population gate failed")
    if pair.parent.base._handoff_baseline_misses(baseline_bundle) < int(POPULATION_GATE["validation_handoff_gap_misses_min"]):
        raise RuntimeError("validation handoff-gap baseline has insufficient misses")
    return positive_fraction


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("compact requalification fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("compact requalification requires CUDA")
    device = torch.device("cuda")
    with pair.parent.exclusive_heavy_job(ROOT, action=EXPERIMENT_PREFIX):
        _write_state("building_train")
        train_broad, train_gap, train_decoy, _tp, train_arms = _build_split(
            "train", int(PROTOCOL["train_seed"]), PROTOCOL["train"]
        )
        _require_freeze()
        _write_state(
            "building_validation",
            train_broad_worlds=len(train_broad),
            train_gap_worlds=len(train_gap),
            train_decoy_worlds=len(train_decoy),
        )
        val_broad, val_gap, val_decoy, _vp, val_arms = _build_split(
            "validation", int(PROTOCOL["validation_seed"]), PROTOCOL["validation"]
        )
        _require_freeze()
        source, metadata, source_digest = pair.parent._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_all = [*train_broad, *train_gap, *train_decoy]
        val_all = [*val_broad, *val_gap, *val_decoy]
        train_fit, stats = pair._selective_training_examples(
            source, train_all, thresholds=thresholds, prominence=prominence, device=device
        )
        probe = _candidate_model(source, int(PROTOCOL["model_seed"])).to(device).eval()
        train_decoy_transition = pair.parent._decoy_transition_stats(probe, train_decoy, device=device)
        val_decoy_transition = pair.parent._decoy_transition_stats(probe, val_decoy, device=device)
        baseline = pair.parent.base._eval_bundle(
            source.to(device), val_broad, val_gap, val_arms,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        baseline_decoy = pair.parent._eval_decoy(
            source.to(device), val_decoy, thresholds=thresholds, prominence=prominence, device=device
        )
        positive_fraction = _population_check(
            stats, train_decoy_transition, val_decoy_transition, baseline
        )
        _write_state(
            "training",
            train_worlds=len(train_all),
            validation_worlds=len(val_all),
            adaptation_stats=stats,
            train_decoy_transition=train_decoy_transition,
            validation_decoy_transition=val_decoy_transition,
        )
        model = _candidate_model(pair.parent._source_model()[0], int(PROTOCOL["model_seed"]))
        model, selected_epoch, selected_loss, history = training.train_model(
            train_fit,
            val_all,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
            selection_key_fn=lambda candidate: pair._budget_selection_key(
                candidate, val_broad, val_gap, val_arms, val_decoy,
                baseline_bundle=baseline, baseline_decoy=baseline_decoy,
                contract=VALIDATION_GATE, thresholds=thresholds,
                prominence=prominence, device=device,
            ),
        )
        candidate = pair.parent.base._eval_bundle(
            model, val_broad, val_gap, val_arms,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        candidate_decoy = pair.parent._eval_decoy(
            model, val_decoy, thresholds=thresholds, prominence=prominence, device=device
        )
        selected_key = list(
            pair._budget_selection_key(
                model, val_broad, val_gap, val_arms, val_decoy,
                baseline_bundle=baseline, baseline_decoy=baseline_decoy,
                contract=VALIDATION_GATE, thresholds=thresholds,
                prominence=prominence, device=device,
            )
        )
        gate = pair.parent._gate(
            baseline, candidate, baseline_decoy, candidate_decoy, VALIDATION_GATE
        )
        common = {
            "schema_version": 1,
            "kind": "passage_handoff_transition_compact_pair_relation_requal_v1_result",
            "date": DATE,
            "adaptation_stats": stats,
            "train_handoff_positive_outside_birth_fraction": positive_fraction,
            "train_decoy_transition": train_decoy_transition,
            "validation_decoy_transition": val_decoy_transition,
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key,
            "validation_baseline": baseline,
            "validation_candidate": candidate,
            "validation_decoy_baseline": baseline_decoy,
            "validation_decoy_candidate": candidate_decoy,
            "validation_gate": gate,
            "train_history": history,
            "stream_integrity": {
                "train_gap_unique_world_ids": len({str(e.world_id) for e in train_gap}) == len(train_gap),
                "validation_gap_unique_world_ids": len({str(e.world_id) for e in val_gap}) == len(val_gap),
                "train_gap_worlds": len(train_gap),
                "validation_gap_worlds": len(val_gap),
            },
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "helper_sha256": _portable_sha256(Path(__file__)),
        }
        if not gate["pass"]:
            result = {
                **common,
                "decision": "reject_before_independent_dev",
                "independent_dev_generated": False,
                "seed_disposition": "train/validation/model seeds consumed; independent-dev seed remains unopened",
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"], selected_epoch=int(selected_epoch))
            return result

        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if name.startswith("transition_")
        }
        torch.save(
            {
                "kind": "passage_handoff_transition_compact_pair_relation_requal_v1_selected_state",
                "source_p065_sha256": source_digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_validation_runtime_key": selected_key,
                "state_dict": state,
                "helper_sha256": _portable_sha256(Path(__file__)),
            },
            SELECTED_STATE,
        )
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state(
            "building_independent_dev",
            selected_epoch=int(selected_epoch),
            selected_state_sha256=selected_sha,
        )
        dev_broad, dev_gap, dev_decoy, _dp, dev_arms = _build_split(
            "independent-dev", int(PROTOCOL["independent_dev_seed"]), PROTOCOL["independent_dev"]
        )
        _require_freeze()
        source_dev = pair.parent._source_model()[0].to(device)
        dev_baseline = pair.parent.base._eval_bundle(
            source_dev, dev_broad, dev_gap, dev_arms,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        dev_baseline_decoy = pair.parent._eval_decoy(
            source_dev, dev_decoy, thresholds=thresholds, prominence=prominence, device=device
        )
        dev_decoy_transition = pair.parent._decoy_transition_stats(model, dev_decoy, device=device)
        if float(dev_decoy_transition["transition_world_fraction"]) < float(POPULATION_GATE["decoy_transition_world_fraction_min"]):
            raise RuntimeError("independent-dev decoy transition gate failed")
        if pair.parent.base._handoff_baseline_misses(dev_baseline) < int(POPULATION_GATE["dev_handoff_gap_misses_min"]):
            raise RuntimeError("independent-dev handoff-gap baseline has insufficient misses")
        dev_candidate = pair.parent.base._eval_bundle(
            model, dev_broad, dev_gap, dev_arms,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        dev_candidate_decoy = pair.parent._eval_decoy(
            model, dev_decoy, thresholds=thresholds, prominence=prominence, device=device
        )
        acceptance = pair.parent._gate(
            dev_baseline, dev_candidate, dev_baseline_decoy, dev_candidate_decoy, ACCEPTANCE
        )
        branch_payload = None
        if acceptance["pass"]:
            torch.save(
                {
                    "kind": "passage_handoff_transition_compact_pair_relation_requal_v1_branch",
                    "source_p065_sha256": source_digest,
                    "protocol": PROTOCOL,
                    "selected_epoch": int(selected_epoch),
                    "selected_state_sha256": selected_sha,
                    "state_dict": state,
                },
                BRANCH,
            )
            branch_payload = {
                "path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(BRANCH),
            }
        result = {
            **common,
            "decision": (
                "eligible_for_runtime_integration_and_fresh_synthetic_holdout"
                if acceptance["pass"]
                else "reject_before_runtime_integration"
            ),
            "selected_state": {
                "path": str(SELECTED_STATE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": selected_sha,
            },
            "independent_dev_baseline": dev_baseline,
            "independent_dev_candidate": dev_candidate,
            "independent_dev_decoy_baseline": dev_baseline_decoy,
            "independent_dev_decoy_candidate": dev_candidate_decoy,
            "independent_dev_decoy_transition": dev_decoy_transition,
            "synthetic_acceptance": acceptance,
            "branch": branch_payload,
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
    payload = freeze() if args.freeze else run()
    print(
        json.dumps(
            {
                "decision": payload.get("decision"),
                "selected_epoch": payload.get("selected_epoch"),
                "validation_gate": payload.get("validation_gate"),
                "synthetic_acceptance": payload.get("synthetic_acceptance"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
