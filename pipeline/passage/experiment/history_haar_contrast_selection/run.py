"""Select a bounded zero-DC anonymous-history contrast for crowded exits.

Long fixed-lag history can recover close exits, but the same set change remains
visible for many ticks and re-arms extra peaks.  One-step change is precision-safe
but too weak.  This experiment uses a causal Haar-style contrast instead: average
the current anonymous-set window and subtract the immediately preceding window.
A stable crowd is exactly zero, while one population change produces a bounded
triangular pulse that returns to zero without a learned reset.

P065 current-frame entry/exit paths, thresholds, prominence and exit set queries
stay frozen.  Only one zero-initialized history projection trains per predeclared
window.  Training/calibration are synthetic-only; reviewed real stays closed.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/history-haar-contrast-selection-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-haar-contrast-selection-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/history-haar-contrast-selection-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/history-haar-contrast-selection-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/history-haar-contrast-selection-v1-20261106.pt"
SINGLE_LAG_RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-single-lag-delta-selection-v2-result-20261106.json"
STEP_DELTA_RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-step-delta-selective-preservation-v1-result-20261106.json"
ABSOLUTE_HISTORY_RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-set-selective-preservation-v1-result-20261106.json"
CHURN_RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-duplicate-churn-reproduction-v1-result-20261106.json"

EXPERIMENT_ID = "history-haar-contrast-selection-v1"
DEBUG_SEED = 2026126090
PROTOCOL = {
    "train_seed": 2026126001,
    "validation_seed": 2026126002,
    "independent_dev_seed": 2026126003,
    "model_seed": 2026126004,
    "candidate_window_steps": [2, 4, 8],
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "source_preservation_weight": 0.25,
    "training_device": "cuda",
    "history_slots": 4,
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {
        "scale": .01,
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 48,
        "handoff_robustness": 0,
        "dense_crowd": 192,
        "tangential_edge_transfer": 16,
    },
    "validation": {
        "scale": .005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 96,
        "tangential_edge_transfer": 8,
    },
    "independent_dev": {
        "scale": .005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 96,
        "tangential_edge_transfer": 8,
    },
}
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
        "kind": "passage_history_haar_contrast_selection_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("Haar history contrast requires directional P065")
    return model, metadata, digest


class HistoryHaarContrastDirectionalModel(live.SceneCrossingHistorySetDirectionalModel):
    """Adjacent-window anonymous-set contrast with exactly zero DC response."""

    def __init__(self, *, window_steps: int, history_slots: int) -> None:
        if int(window_steps) < 1:
            raise ValueError("Haar history window must be positive")
        self.window_steps = int(window_steps)
        # One summary vector is projected.  The parent's lag value only fixes the
        # history projection dimension; _history_summary owns the actual contrast.
        super().__init__(history_lags_steps=(1,), history_slots_per_lag=int(history_slots))

    @staticmethod
    def _trailing_mean(value: torch.Tensor, width: int) -> torch.Tensor:
        zeros = torch.zeros_like(value[:, :1])
        cumulative = torch.cat((zeros, value.cumsum(dim=1)), dim=1)
        sums = cumulative[:, width:] - cumulative[:, :-width]
        output = torch.zeros_like(value)
        output[:, width - 1:] = sums / float(width)
        return output

    def _history_summary(self, encoded: torch.Tensor, people_mask: torch.Tensor) -> torch.Tensor:
        current = self.history_set(encoded, people_mask).flatten(start_dim=-2)
        recent = self._trailing_mean(current, self.window_steps)
        previous = self._lagged(recent, self.window_steps)
        contrast = recent - previous
        ready = 2 * self.window_steps - 1
        if ready >= contrast.shape[1]:
            return torch.zeros_like(contrast)
        contrast = contrast.clone()
        contrast[:, :ready] = 0.0
        return contrast


def _candidate_model(source: live.SceneCrossingDirectionalModel, window_steps: int):
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    model = HistoryHaarContrastDirectionalModel(
        window_steps=int(window_steps),
        history_slots=int(PROTOCOL["history_slots"]),
    )
    load = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"history_set.queries", "history_camera.weight"}
    if set(load.missing_keys) != expected or load.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->Haar load window={window_steps}: "
            f"missing={load.missing_keys} unexpected={load.unexpected_keys}"
        )
    if int(model.history_set.slots) != int(source.exit_expert.person_set.slots):
        raise RuntimeError("Haar set slots must match the frozen P065 exit set pool")
    model.history_set.load_state_dict(source.exit_expert.person_set.state_dict())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.history_camera.weight.requires_grad_(True)
    return model


def _trainable_digest(model: torch.nn.Module) -> str:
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
    b = baseline["overall"]
    c = candidate["overall"]
    bs = baseline["sequential_exit"]
    cs = candidate["sequential_exit"]
    checks = {
        "sequential_exit_tp_gain": (
            int(cs["confusion"]["tp"]) - int(bs["confusion"]["tp"])
            >= int(VALIDATION_GATE["sequential_exit_tp_gain_min"])
        ),
        "sequential_exit_fp": (
            int(cs["confusion"]["fp"]) - int(bs["confusion"]["fp"])
            <= int(VALIDATION_GATE["sequential_exit_fp_increase_max"])
        ),
        "sequential_exit_duplicates": (
            int(cs["duplicates"]) - int(bs["duplicates"])
            <= int(VALIDATION_GATE["sequential_exit_duplicate_increase_max"])
        ),
        "duplicates": int(c["duplicates"]) <= int(b["duplicates"]) + int(VALIDATION_GATE["duplicate_increase_max"]),
        "dense_fp": (
            int(c["by_family"]["dense_crowd"]["fp"]) - int(b["by_family"]["dense_crowd"]["fp"])
            <= int(VALIDATION_GATE["dense_fp_increase_max"])
        ),
        "overall_precision": float(c["precision"]) >= float(b["precision"]) - float(VALIDATION_GATE["overall_precision_regression_max"]),
        "overall_recall": float(c["recall"]) >= float(b["recall"]) - float(VALIDATION_GATE["overall_recall_regression_max"]),
        "wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + int(VALIDATION_GATE["wrong_direction_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("Haar history smoke requires CUDA")
    device = torch.device("cuda")
    source, metadata, _ = _source_model()
    generator = torch.Generator().manual_seed(DEBUG_SEED)
    people = torch.randn(
        2, 48, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM,
        generator=generator,
    ).to(device)
    mask = (
        torch.rand(2, 48, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator)
        > 0.35
    ).to(device)
    camera = torch.randn(
        2, 48, len(live.CAMERA_ROLES), live.CAMERA_META_DIM,
        generator=generator,
    ).to(device)
    baseline = source.to(device)(people, mask, camera)
    rows: dict[str, Any] = {}
    for width in PROTOCOL["candidate_window_steps"]:
        model = _candidate_model(_source_model()[0], int(width)).to(device).eval()
        initial = model(people, mask, camera)
        epoch0 = float((initial - baseline).abs().max().item())
        with torch.no_grad():
            model.history_camera.weight.normal_(0.0, 0.025)
        active = model(people, mask, camera)
        active_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
        entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())

        repeated_people = people[:, :1].expand(-1, 48, -1, -1, -1).contiguous()
        repeated_mask = torch.ones_like(mask[:, :1]).expand(-1, 48, -1, -1).contiguous()
        repeated_encoded = model.exit_expert.person(repeated_people)
        repeated_summary = model._history_summary(repeated_encoded, repeated_mask)
        stable_error = float(repeated_summary.abs().max().item())

        transition = 24
        changed_mask = repeated_mask.clone()
        changed_mask[:, transition:, :, -1] = False
        changed_summary = model._history_summary(repeated_encoded, changed_mask)
        ready = 2 * int(width) - 1
        startup_error = float(changed_summary[:, :ready].abs().max().item()) if ready else 0.0
        pulse_end = min(changed_summary.shape[1], transition + 2 * int(width) - 1)
        pulse_max = float(changed_summary[:, transition:pulse_end].abs().max().item())
        tail_error = (
            float(changed_summary[:, pulse_end:].abs().max().item())
            if pulse_end < changed_summary.shape[1]
            else 0.0
        )
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if (
            epoch0 > 1e-6
            or active_delta <= 1e-5
            or entry_error > 1e-6
            or stable_error > 1e-6
            or startup_error > 1e-6
            or pulse_max <= 1e-5
            or tail_error > 1e-5
            or trainable != ["history_camera.weight"]
        ):
            raise RuntimeError(
                f"Haar smoke failed width={width} epoch0={epoch0} active={active_delta} "
                f"entry={entry_error} stable={stable_error} startup={startup_error} "
                f"pulse={pulse_max} tail={tail_error} trainable={trainable}"
            )
        rows[str(width)] = {
            "epoch0_max_abs_error_vs_P065": epoch0,
            "active_exit_max_abs_delta": active_delta,
            "entry_max_abs_error_vs_P065": entry_error,
            "stable_repeated_crowd_max_abs": stable_error,
            "startup_max_abs": startup_error,
            "single_change_pulse_max_abs": pulse_max,
            "post_pulse_tail_max_abs": tail_error,
            "pulse_support_steps": 2 * int(width) - 1,
            "trainable_parameter_names": trainable,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        }
    first = _candidate_model(_source_model()[0], int(PROTOCOL["candidate_window_steps"][0]))
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], int(PROTOCOL["candidate_window_steps"][0]))
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    if not deterministic:
        raise RuntimeError("Haar initialization depends on ambient RNG")
    return {
        "by_window": rows,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "thresholds": metadata["thresholds"],
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("Haar contrast artifacts already exist")
    source, metadata, digest = _source_model()
    evidence_paths = [SINGLE_LAG_RESULT, STEP_DELTA_RESULT, ABSOLUTE_HISTORY_RESULT, CHURN_RESULT]
    for path in evidence_paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing prerequisite evidence: {path}")
    payload = {
        "schema_version": 1,
        "kind": "passage_history_haar_contrast_selection_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can an adjacent-window zero-DC anonymous-set contrast retain the recall signal "
            "seen at a long fixed lag without the persistent-history FP/duplicate re-arm cost?"
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_safety_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "architecture": (
            "For each predeclared width W, pool the frozen P065 exit person-set queries at every "
            "tick; average the most recent W pooled sets and subtract the immediately preceding W "
            "average. Zero the first 2W-1 ticks. Project only this one contrast through a zero-"
            "initialized history_camera into the frozen P065 exit camera hidden state."
        ),
        "boundedness_contract": (
            "A constant anonymous set has exactly zero history input. An isolated step change has "
            "finite support of 2W-1 ready ticks and returns exactly to zero without a threshold, "
            "reset state, proposal owner, tracker identity, or learned re-arm rule."
        ),
        "selection_contract": (
            "Widths 2/4/8 share identical fresh train/validation worlds and one model/training seed. "
            "Epoch zero remains eligible. A width reaches independent dev only if it gains at least "
            "one sequential-exit TP with no sequential FP/duplicate increase, no overall duplicate "
            "or precision/recall regression, at most one dense FP increase, and no wrong-direction "
            "increase. The strict settled-runtime validation key chooses one winner."
        ),
        "decoder_contract": "Exact P065 thresholds and prominence; no calibration or post-filter.",
        "identity_policy": (
            "Anonymous camera-local set pooling only; no tracker-ID value, hard correspondence, "
            "ReID, names, route identity, recognition identity, or cross-camera identity."
        ),
        "prior_evidence": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path)
            for path in evidence_paths
        },
        "technical_smoke": _technical_smoke(),
        "owner_sources": _source_hashes(),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "if_passes": (
            "Freeze a fresh synthetic holdout with dense/sequential target coverage and broad safety "
            "controls before any reviewed-real replay."
        ),
        "if_fails": (
            "Reject this representation. Do not tune widths, loss, thresholds, prominence, or post-"
            "filters on consumed validation/dev evidence."
        ),
        "helper_sha256": sha256_file(Path(__file__)),
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> Mapping[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if (
        frozen.get("helper_sha256") != sha256_file(Path(__file__))
        or frozen.get("owner_sources") != _source_hashes()
        or frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE)
    ):
        raise RuntimeError("Haar contrast freeze binding changed")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("Haar contrast fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("Haar contrast selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action=EXPERIMENT_ID):
        _write_state("building_train")
        train = _build_examples(f"{EXPERIMENT_ID}-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        _write_state("building_validation", train_worlds=len(train))
        validation = _build_examples(
            f"{EXPERIMENT_ID}-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"]
        )
        source, metadata, digest = _source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_patterns = _pattern_map(f"{EXPERIMENT_ID}-train", PROTOCOL["train_seed"], PROTOCOL["train"])
        val_patterns = _pattern_map(
            f"{EXPERIMENT_ID}-validation", PROTOCOL["validation_seed"], PROTOCOL["validation"]
        )
        train_fit, stats = step_base._selective_training_examples(
            source,
            train,
            train_patterns,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        failed = []
        for gate_key, minimum in POPULATION_GATE.items():
            stat_key = gate_key.removeprefix("train_").removesuffix("_min")
            if int(stats[stat_key]) < int(minimum):
                failed.append(gate_key)
        if failed:
            raise RuntimeError(f"Haar contrast population gate failed {failed}: {stats}")

        validation_baseline = step_base._eval_bundle(
            _source_model()[0].to(device),
            validation,
            val_patterns,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        candidates: list[dict[str, Any]] = []
        selected_models: dict[int, torch.nn.Module] = {}
        for width in PROTOCOL["candidate_window_steps"]:
            _write_state(
                "training_window",
                window_steps=int(width),
                train_worlds=len(train),
                validation_worlds=len(validation),
                adaptation_stats=stats,
            )
            model = _candidate_model(_source_model()[0], int(width))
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
                    candidate,
                    validation,
                    val_patterns,
                    thresholds=thresholds,
                    prominence=prominence,
                    device=device,
                ),
            )
            bundle = step_base._eval_bundle(
                model,
                validation,
                val_patterns,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            )
            key = list(step_base._selection_key(
                model,
                validation,
                val_patterns,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ))
            gate = _validation_gate(validation_baseline, bundle)
            candidates.append({
                "window_steps": int(width),
                "selected_epoch": int(selected_epoch),
                "selected_validation_loss": float(selected_loss),
                "selected_validation_runtime_key": key,
                "validation": bundle,
                "validation_safety_gate": gate,
                "history": history,
            })
            selected_models[int(width)] = model

        eligible = [row for row in candidates if row["validation_safety_gate"]["pass"]]
        if not eligible:
            result = {
                "schema_version": 1,
                "kind": "passage_history_haar_contrast_selection_v1_result",
                "date": "2026-11-06",
                "decision": "reject_all_windows_before_independent_dev",
                "adaptation_stats": stats,
                "validation_baseline": validation_baseline,
                "validation_candidates": candidates,
                "selected_window_steps": None,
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
        selected_width = int(winner["window_steps"])
        model = selected_models[selected_width]
        state = {"history_camera.weight": model.history_camera.weight.detach().cpu().clone()}
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "history_haar_contrast_selection_v1_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_window_steps": selected_width,
            "selected_epoch": int(winner["selected_epoch"]),
            "selected_validation_runtime_key": winner["selected_validation_runtime_key"],
            "state_dict": state,
            "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)
        _write_state(
            "building_independent_dev",
            selected_window_steps=selected_width,
            selected_epoch=int(winner["selected_epoch"]),
            selected_state_sha256=selected_sha,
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
            _source_model()[0].to(device),
            independent,
            dev_patterns,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        candidate = step_base._eval_bundle(
            model,
            independent,
            dev_patterns,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        acceptance = step_base._accept(baseline, candidate)
        if acceptance["pass"]:
            torch.save({
                "kind": "history_haar_contrast_selection_v1_branch",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_window_steps": selected_width,
                "selected_epoch": int(winner["selected_epoch"]),
                "selected_state_sha256": selected_sha,
                "state_dict": state,
            }, BRANCH)
        result = {
            "schema_version": 1,
            "kind": "passage_history_haar_contrast_selection_v1_result",
            "date": "2026-11-06",
            "decision": "authorize_fresh_synthetic_holdout" if acceptance["pass"] else "reject_before_holdout",
            "adaptation_stats": stats,
            "validation_baseline": validation_baseline,
            "validation_candidates": candidates,
            "selected_window_steps": selected_width,
            "selected_epoch": int(winner["selected_epoch"]),
            "selected_state": {"path": str(SELECTED_STATE.relative_to(ROOT)), "sha256": selected_sha},
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "branch": None if not acceptance["pass"] else {
                "path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)
            },
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, result)
        _write_state(
            "completed",
            decision=result["decision"],
            selected_window_steps=selected_width,
            selected_epoch=int(winner["selected_epoch"]),
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    print(json.dumps(run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
