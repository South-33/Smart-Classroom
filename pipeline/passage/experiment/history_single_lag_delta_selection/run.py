"""Synthetic-only selection of one anonymous history-delta lag for crowded exits.

One-step set change was precision-safe but recall-insufficient.  A five-lag delta
adapter added false events without improving the dense/sequential target.  This
experiment tests the smallest missing middle ground: exactly one fixed lag from a
predeclared set.  Every lag sees the same fresh train/validation worlds and the same
training shuffle seed.  Only a validation-safe winner is serialized before one
untouched independent-dev population is generated.

P065 entry/current-frame decoding, exit set queries, thresholds and prominence stay
frozen.  The only trainable parameter for each lag is one zero-initialized history
projection over current-minus-lagged anonymous set slots.  Reviewed real is closed.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.history_step_delta_selective_preservation import run as step_base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
BASE_HELPER = Path(step_base.__file__).resolve()
V1_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v1-freeze-20261106.json"
V1_ABORT = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v1-abort-20261106.json"
FREEZE = V1_FREEZE
RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/history-single-lag-delta-selection-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/history-single-lag-delta-selection-v1-20261106.pt"

DEBUG_SEED = 2026124590
PROTOCOL = {
    "train_seed": 2026124501,
    "validation_seed": 2026124502,
    "independent_dev_seed": 2026124503,
    "model_seed": 2026124504,
    "candidate_lags_steps": [2, 4, 8, 16],
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "source_preservation_weight": 0.25,
    "training_device": "cuda",
    "history_slots": 4,
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {"scale": .01, "multi_crossing": 32, "continuous_stream": 12, "local_multiplicity": 48, "handoff_robustness": 0, "dense_crowd": 192, "tangential_edge_transfer": 16},
    "validation": {"scale": .005, "multi_crossing": 16, "continuous_stream": 6, "local_multiplicity": 24, "handoff_robustness": 0, "dense_crowd": 96, "tangential_edge_transfer": 8},
    "independent_dev": {"scale": .005, "multi_crossing": 16, "continuous_stream": 6, "local_multiplicity": 24, "handoff_robustness": 0, "dense_crowd": 96, "tangential_edge_transfer": 8},
}
V1_PROTOCOL = deepcopy(PROTOCOL)
VARIANT = "v1"
EXPERIMENT_ID = "history-single-lag-delta-selection-v1"
RETRY_PROVENANCE: dict[str, Any] | None = None
POPULATION_GATE = dict(step_base.POPULATION_GATE)
ACCEPTANCE = dict(step_base.ACCEPTANCE)
VALIDATION_GATE = {
    "sequential_exit_tp_gain_min": 1,
    "sequential_exit_fp_increase_max": 0,
    "sequential_exit_duplicate_increase_max": 0,
    "duplicate_increase_max": 0,
    "dense_fp_increase_max": 1,
    "overall_precision_regression_max": 0.0,
    "overall_recall_regression_max": 0.0,
    "wrong_direction_increase_max": 0,
}
SOURCE_PATHS = step_base.SOURCE_PATHS


def _configure_variant(variant: str) -> None:
    """Select a fresh retry namespace before any synthetic generation."""

    global VARIANT, EXPERIMENT_ID, FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH
    global DEBUG_SEED, PROTOCOL, RETRY_PROVENANCE
    if variant == "v1":
        return
    if variant != "v2":
        raise ValueError(f"unsupported single-lag variant: {variant!r}")
    if not V1_ABORT.is_file():
        raise FileNotFoundError("V2 requires the completed V1 pre-validation abort receipt")
    abort = json.loads(V1_ABORT.read_text(encoding="utf-8-sig"))
    if abort.get("decision") != "aborted_before_validation_for_higher_value_frozen_challenger":
        raise RuntimeError("V1 abort provenance changed")
    if abort.get("quality_evidence_observed") is not False:
        raise RuntimeError("V2 refuses to retry if V1 observed model-quality evidence")
    if abort.get("validation_generated") is not False or abort.get("independent_dev_generated") is not False:
        raise RuntimeError("V2 refuses to retry if V1 generated validation or independent dev")

    VARIANT = "v2"
    EXPERIMENT_ID = "history-single-lag-delta-selection-v2"
    FREEZE = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v2-freeze-20261106.json"
    RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v2-result-20261106.json"
    RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v2-run-state-20261106.json"
    SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/history-single-lag-delta-selection-v2-selected-20261106.pt"
    BRANCH = ROOT / "pipeline/passage/output/tmp/history-single-lag-delta-selection-v2-20261106.pt"
    DEBUG_SEED = 2026125890
    PROTOCOL = deepcopy(V1_PROTOCOL)
    PROTOCOL.update({
        "train_seed": 2026125801,
        "validation_seed": 2026125802,
        "independent_dev_seed": 2026125803,
        "model_seed": 2026125804,
    })
    RETRY_PROVENANCE = {
        "reason": (
            "V1 was aborted while still building its training population, before validation, "
            "model selection, independent dev, or any model-quality evidence. V2 keeps the exact "
            "architecture, lag set, data counts, optimizer, losses, safety gates, acceptance gates, "
            "and selection procedure, and changes only fresh seeds plus artifact/split namespaces."
        ),
        "v1_abort": str(V1_ABORT.relative_to(ROOT)).replace("\\", "/"),
        "v1_abort_sha256": sha256_file(V1_ABORT),
        "v1_freeze": str(V1_FREEZE.relative_to(ROOT)).replace("\\", "/"),
        "v1_freeze_sha256": sha256_file(V1_FREEZE),
        "v1_quality_evidence_observed": False,
        "v1_validation_generated": False,
        "v1_independent_dev_generated": False,
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(tmp.read_text(encoding="utf-8"))
    tmp.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": f"passage_history_single_lag_delta_selection_{VARIANT}_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("single-lag delta selection requires directional P065")
    return model, metadata, digest


def _candidate_model(source: live.SceneCrossingDirectionalModel, lag: int):
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    model = step_base.HistoryStepDeltaDirectionalModel(
        history_lags_steps=(int(lag),),
        history_slots_per_lag=int(PROTOCOL["history_slots"]),
    )
    load = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"history_set.queries", "history_camera.weight"}
    if set(load.missing_keys) != expected or load.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->single-lag load lag={lag}: "
            f"missing={load.missing_keys} unexpected={load.unexpected_keys}"
        )
    if int(model.history_set.slots) != int(source.exit_expert.person_set.slots):
        raise RuntimeError("single-lag set slots must match frozen P065 exit set pool")
    model.history_set.load_state_dict(source.exit_expert.person_set.state_dict())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.history_camera.weight.requires_grad_(True)
    return model


def _trainable_digest(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    return training.build_examples(
        split=split,
        scale=float(config["scale"]),
        seed=int(seed),
        multi_crossing=int(config["multi_crossing"]),
        continuous_stream=int(config["continuous_stream"]),
        local_multiplicity=int(config["local_multiplicity"]),
        handoff_robustness=int(config["handoff_robustness"]),
        dense_crowd=int(config["dense_crowd"]),
        tangential_edge_transfer=int(config["tangential_edge_transfer"]),
        source_fps_values=tuple(float(value) for value in PROTOCOL["source_fps"]),
        dataset_workers=recommended_dataset_workers(),
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _counts(config: Mapping[str, Any]):
    counts = DEFAULT_COUNTS.scaled(float(config["scale"]))
    for name in (
        "multi_crossing", "continuous_stream", "local_multiplicity",
        "handoff_robustness", "dense_crowd", "tangential_edge_transfer",
    ):
        value = int(config[name])
        if value:
            counts = replace(counts, **{name: value})
    return counts


def _pattern_map(split: str, seed: int, config: Mapping[str, Any]):
    items = build_curriculum(split=split, counts=_counts(config), base_seed=int(seed))
    return {
        str(item.world.world_id): str(getattr(item.world, "pattern", item.family))
        for item in items
    }


def _validation_gate(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = baseline["overall"]; c = candidate["overall"]
    sb = baseline["sequential_exit"]; sc = candidate["sequential_exit"]
    bc = b["confusion"]; cc = c["confusion"]
    sbc = sb["confusion"]; scc = sc["confusion"]
    dense_b = (b.get("by_family") or {}).get("dense_crowd") or {}
    dense_c = (c.get("by_family") or {}).get("dense_crowd") or {}
    checks = {
        "sequential_exit_tp_gain": int(scc["tp"]) >= int(sbc["tp"]) + int(VALIDATION_GATE["sequential_exit_tp_gain_min"]),
        "sequential_exit_fp": int(scc["fp"]) <= int(sbc["fp"]) + int(VALIDATION_GATE["sequential_exit_fp_increase_max"]),
        "sequential_exit_duplicates": int(sc["duplicates"]) <= int(sb["duplicates"]) + int(VALIDATION_GATE["sequential_exit_duplicate_increase_max"]),
        "duplicates": int(c["duplicates"]) <= int(b["duplicates"]) + int(VALIDATION_GATE["duplicate_increase_max"]),
        "dense_fp": int(dense_c.get("fp", 0)) <= int(dense_b.get("fp", 0)) + int(VALIDATION_GATE["dense_fp_increase_max"]),
        "overall_precision": float(c["precision"]) >= float(b["precision"]) - float(VALIDATION_GATE["overall_precision_regression_max"]),
        "overall_recall": float(c["recall"]) >= float(b["recall"]) - float(VALIDATION_GATE["overall_recall_regression_max"]),
        "wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + int(VALIDATION_GATE["wrong_direction_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("single-lag smoke requires CUDA")
    device = torch.device("cuda")
    source, metadata, _ = _source_model()
    generator = torch.Generator().manual_seed(DEBUG_SEED)
    people = torch.randn(
        2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM,
        generator=generator,
    ).to(device)
    mask = (
        torch.rand(2, 40, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator)
        > 0.35
    ).to(device)
    camera = torch.randn(
        2, 40, len(live.CAMERA_ROLES), live.CAMERA_META_DIM,
        generator=generator,
    ).to(device)
    baseline = source.to(device)(people, mask, camera)
    rows: dict[str, Any] = {}
    for lag in PROTOCOL["candidate_lags_steps"]:
        model = _candidate_model(_source_model()[0], int(lag)).to(device).eval()
        initial = model(people, mask, camera)
        epoch0 = float((initial - baseline).abs().max().item())
        with torch.no_grad():
            model.history_camera.weight.normal_(0.0, 0.025)
        active = model(people, mask, camera)
        active_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
        entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())
        repeated_people = people[:, :1].expand(-1, 40, -1, -1, -1).contiguous()
        repeated_mask = mask[:, :1].expand(-1, 40, -1, -1).contiguous()
        repeated_encoded = model.exit_expert.person(repeated_people)
        repeated_summary = model._history_summary(repeated_encoded, repeated_mask)
        stable_error = float(repeated_summary[:, int(lag):].abs().max().item())
        unready_error = float(repeated_summary[:, :int(lag)].abs().max().item())
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if (
            epoch0 > 1e-6
            or active_delta <= 1e-5
            or entry_error > 1e-6
            or stable_error > 1e-6
            or unready_error > 1e-6
            or trainable != ["history_camera.weight"]
        ):
            raise RuntimeError(
                f"single-lag smoke failed lag={lag} epoch0={epoch0} active={active_delta} "
                f"entry={entry_error} stable={stable_error} unready={unready_error} "
                f"trainable={trainable}"
            )
        rows[str(lag)] = {
            "epoch0_max_abs_error_vs_P065": epoch0,
            "active_exit_max_abs_delta": active_delta,
            "entry_max_abs_error_vs_P065": entry_error,
            "stable_repeated_crowd_ready_history_max_abs": stable_error,
            "unready_history_max_abs": unready_error,
            "trainable_parameter_names": trainable,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    first = _candidate_model(_source_model()[0], int(PROTOCOL["candidate_lags_steps"][0]))
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], int(PROTOCOL["candidate_lags_steps"][0]))
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    if not deterministic:
        raise RuntimeError("single-lag initialization depends on ambient RNG")
    return {
        "by_lag": rows,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "thresholds": metadata["thresholds"],
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("single-lag artifacts already exist")
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": f"passage_history_single_lag_delta_selection_{VARIANT}_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "variant": VARIANT,
        "split_namespace": EXPERIMENT_ID,
        "question": "Does one intermediate anonymous set-change lag recover dense sequential exits without the duplicate/precision cost of accumulated multi-lag history?",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_safety_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "architecture": "Four predeclared single-lag candidates. P065 current entry/exit path and P065 exit set queries frozen; exactly one zero-initialized history_camera projection trains per candidate over current-set minus one lagged set.",
        "selection_contract": "All lag candidates share identical fresh train/validation worlds and one model/training seed. Epoch zero is eligible within each lag. A lag reaches independent dev only if it passes the frozen validation safety gate; among eligible lags the strict settled-runtime validation key selects one winner. Only that winner is serialized before independent-dev generation.",
        "decoder_contract": "Exact P065 thresholds and prominence; no calibration.",
        "identity_policy": "Anonymous camera-local set pooling only; no track-ID value, hard correspondence, ReID, names or cross-camera identity.",
        "technical_smoke": _technical_smoke(),
        "owner_sources": _source_hashes(),
        "base_step_helper": {"path": str(BASE_HELPER.relative_to(ROOT)), "sha256": sha256_file(BASE_HELPER)},
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "retry_provenance": RETRY_PROVENANCE,
        "helper_sha256": sha256_file(Path(__file__)),
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze():
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if (
        frozen.get("helper_sha256") != sha256_file(Path(__file__))
        or frozen.get("owner_sources") != _source_hashes()
        or frozen.get("base_step_helper", {}).get("sha256") != sha256_file(BASE_HELPER)
        or frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE)
    ):
        raise RuntimeError("single-lag freeze binding changed")
    return frozen


def run():
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("single-lag fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("single-lag selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action=EXPERIMENT_ID):
        _write_state("building_train")
        train = _build_examples(
            f"{EXPERIMENT_ID}-train",
            PROTOCOL["train_seed"],
            PROTOCOL["train"],
        )
        _write_state("building_validation", train_worlds=len(train))
        validation = _build_examples(
            f"{EXPERIMENT_ID}-validation",
            PROTOCOL["validation_seed"],
            PROTOCOL["validation"],
        )
        source, metadata, digest = _source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_patterns = _pattern_map(
            f"{EXPERIMENT_ID}-train",
            PROTOCOL["train_seed"],
            PROTOCOL["train"],
        )
        val_patterns = _pattern_map(
            f"{EXPERIMENT_ID}-validation",
            PROTOCOL["validation_seed"],
            PROTOCOL["validation"],
        )
        train_fit, stats = step_base._selective_training_examples(
            source, train, train_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        failed = []
        for gate_key, minimum in POPULATION_GATE.items():
            stat_key = gate_key.removeprefix("train_").removesuffix("_min")
            if int(stats[stat_key]) < int(minimum):
                failed.append(gate_key)
        if failed:
            raise RuntimeError(f"single-lag population gate failed {failed}: {stats}")

        validation_baseline = step_base._eval_bundle(
            _source_model()[0].to(device), validation, val_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        candidates: list[dict[str, Any]] = []
        selected_models: dict[int, torch.nn.Module] = {}
        for lag in PROTOCOL["candidate_lags_steps"]:
            _write_state(
                "training_lag",
                lag=int(lag),
                train_worlds=len(train),
                validation_worlds=len(validation),
                adaptation_stats=stats,
            )
            model = _candidate_model(_source_model()[0], int(lag))
            model, selected_epoch, selected_loss, history = training.train_model(
                train_fit,
                validation,
                model_seed=int(PROTOCOL["model_seed"]),
                epochs=int(PROTOCOL["epochs"]),
                batch_size=int(PROTOCOL["batch_size"]),
                learning_rate=float(PROTOCOL["learning_rate"]),
                device=device,
                initial_model=model,
                source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
                selection_key_fn=lambda candidate: step_base._selection_key(
                    candidate, validation, val_patterns,
                    thresholds=thresholds, prominence=prominence, device=device,
                ),
            )
            bundle = step_base._eval_bundle(
                model, validation, val_patterns,
                thresholds=thresholds, prominence=prominence, device=device,
            )
            key = list(step_base._selection_key(
                model, validation, val_patterns,
                thresholds=thresholds, prominence=prominence, device=device,
            ))
            gate = _validation_gate(validation_baseline, bundle)
            candidates.append({
                "lag": int(lag),
                "selected_epoch": int(selected_epoch),
                "selected_validation_loss": float(selected_loss),
                "selected_validation_runtime_key": key,
                "validation": bundle,
                "validation_safety_gate": gate,
                "history": history,
            })
            selected_models[int(lag)] = model

        eligible = [row for row in candidates if row["validation_safety_gate"]["pass"]]
        if not eligible:
            result = {
                "schema_version": 1,
                "kind": f"passage_history_single_lag_delta_selection_{VARIANT}_result",
                "date": "2026-11-06",
                "decision": "reject_all_lags_before_independent_dev",
                "adaptation_stats": stats,
                "validation_baseline": validation_baseline,
                "validation_candidates": candidates,
                "selected_lag": None,
                "independent_dev_generated": False,
                "reviewed_real_used": False,
                "production_action": "none_P065_retained",
                "seed_disposition": "train/validation/model seeds consumed; independent-dev seed remains unused",
                "helper_sha256": sha256_file(Path(__file__)),
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        winner = min(
            eligible,
            key=lambda row: tuple(float(value) for value in row["selected_validation_runtime_key"]),
        )
        selected_lag = int(winner["lag"])
        model = selected_models[selected_lag]
        state = {"history_camera.weight": model.history_camera.weight.detach().cpu().clone()}
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": f"history_single_lag_delta_selection_{VARIANT}_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_lag": selected_lag,
            "selected_epoch": int(winner["selected_epoch"]),
            "selected_validation_runtime_key": winner["selected_validation_runtime_key"],
            "state_dict": state,
            "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state(
            "building_independent_dev",
            selected_lag=selected_lag,
            selected_epoch=int(winner["selected_epoch"]),
            selected_state_sha256=selected_sha,
            validation_candidates=[{
                "lag": row["lag"],
                "selected_epoch": row["selected_epoch"],
                "selected_validation_runtime_key": row["selected_validation_runtime_key"],
                "validation_safety_gate": row["validation_safety_gate"],
            } for row in candidates],
        )
        independent = _build_examples(
            f"{EXPERIMENT_ID}-independent-dev",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
        )
        dev_patterns = _pattern_map(
            f"{EXPERIMENT_ID}-independent-dev",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
        )
        baseline = step_base._eval_bundle(
            _source_model()[0].to(device), independent, dev_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        candidate = step_base._eval_bundle(
            model, independent, dev_patterns,
            thresholds=thresholds, prominence=prominence, device=device,
        )
        acceptance = step_base._accept(baseline, candidate)
        if acceptance["pass"]:
            torch.save({
                "kind": f"history_single_lag_delta_selection_{VARIANT}_branch",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_lag": selected_lag,
                "selected_epoch": int(winner["selected_epoch"]),
                "selected_state_sha256": selected_sha,
                "state_dict": state,
            }, BRANCH)
        result = {
            "schema_version": 1,
            "kind": f"passage_history_single_lag_delta_selection_{VARIANT}_result",
            "date": "2026-11-06",
            "decision": (
                "integrate_runtime_and_freeze_before_reviewed_real"
                if acceptance["pass"]
                else "reject_before_reviewed_real"
            ),
            "adaptation_stats": stats,
            "validation_baseline": validation_baseline,
            "validation_candidates": candidates,
            "selected_lag": selected_lag,
            "selected_epoch": int(winner["selected_epoch"]),
            "selected_state": {"path": str(SELECTED_STATE.relative_to(ROOT)), "sha256": selected_sha},
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "branch": (
                None if not acceptance["pass"]
                else {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)}
            ),
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, result)
        _write_state(
            "completed",
            decision=result["decision"],
            selected_lag=selected_lag,
            selected_epoch=int(winner["selected_epoch"]),
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("v1", "v2"), default="v1")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    _configure_variant(args.variant)
    if args.smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(json.dumps({
        "decision": result["decision"],
        "selected_lag": result.get("selected_lag"),
        "independent_dev_generated": result.get("independent_dev_generated", True),
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
