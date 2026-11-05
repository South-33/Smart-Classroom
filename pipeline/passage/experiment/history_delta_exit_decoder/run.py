"""Synthetic-only P065-initialized anonymous history-delta exit decoder.

V57 showed that anonymous camera-local history can recover close exits, but its
absolute history can persist long enough to re-arm a second peak. This variant
reuses one P065-initialized set pool at the current and lagged frames and feeds
only lag-to-current set differences into the added branch. Stable history then
cancels instead of acting as repeated positive evidence.

The P065 entry path, cap-8 admission, raw-input exclusions, decoder thresholds,
peak prominence and settlement stay exact. Epoch 0 is P065. Training and model
selection use fresh synthetic populations only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    recommended_dataset_workers,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
REPRO = ROOT / "pipeline/passage/benchmark/receipts/history-duplicate-churn-reproduction-v1-result-20261106.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/history-delta-exit-decoder-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/history-delta-exit-decoder-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/history-delta-exit-decoder-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/history-delta-exit-decoder-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/history-delta-exit-decoder-v1-20261106.pt"

DEBUG_SEED = 2026123200
PROTOCOL = {
    "train_seed": 2026123201,
    "validation_seed": 2026123202,
    "independent_dev_seed": 2026123203,
    "model_seed": 2026123204,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "source_preservation_weight": 0.25,
    "training_device": "cuda",
    "history_lags_steps": [1, 4, 8, 16, 32],
    "history_slots_per_lag": 4,
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {
        "scale": 0.01, "multi_crossing": 32, "continuous_stream": 24,
        "local_multiplicity": 64, "handoff_robustness": 0,
        "dense_crowd": 128, "tangential_edge_transfer": 16,
    },
    "validation": {
        "scale": 0.005, "multi_crossing": 16, "continuous_stream": 12,
        "local_multiplicity": 32, "handoff_robustness": 0,
        "dense_crowd": 64, "tangential_edge_transfer": 8,
    },
    "independent_dev": {
        "scale": 0.005, "multi_crossing": 16, "continuous_stream": 12,
        "local_multiplicity": 32, "handoff_robustness": 0,
        "dense_crowd": 64, "tangential_edge_transfer": 8,
    },
}

SYNTHETIC_ACCEPTANCE = {
    "overall_error_reduction_min": 2,
    "dense_error_reduction_min": 2,
    "overall_precision_regression_max": 0.01,
    "overall_recall_regression_max": 0.0,
    "dense_tp_gain_min": 1,
    "dense_fp_increase_max": 1,
    "local_error_increase_max": 1,
    "multi_error_increase_max": 1,
    "duplicate_increase_max": 0,
    "wrong_direction_increase_max": 1,
}


SOURCE_PATHS = (
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/features.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/tracking/tracktrack.yaml",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_history_delta_exit_decoder_v1_run_state",
            "date": "2026-11-06",
            "stage": stage,
            "helper_sha256": sha256_file(Path(__file__)),
            **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
            **extra,
        },
    )


class HistoryDeltaExitDecoder(nn.Module):
    """P065-initialized exit decoder driven by anonymous set change."""

    def __init__(self, source: live.SceneCrossingDirectionalModel) -> None:
        super().__init__()
        self.source = source.requires_grad_(False)
        expert = source.exit_expert
        dim = live.PERSON_EMBED_DIM
        self.lags = tuple(int(value) for value in PROTOCOL["history_lags_steps"])
        slots = int(PROTOCOL["history_slots_per_lag"])
        self.current_set = deepcopy(expert.person_set)
        if int(self.current_set.slots) != slots:
            raise ValueError("history-delta slots must match the P065 set pool")
        history_dim = len(self.lags) * slots * dim
        self.current_camera = deepcopy(expert.camera[0])
        self.history_camera = nn.Linear(history_dim, expert.camera[0].out_features, bias=False)
        nn.init.zeros_(self.history_camera.weight)
        self.joint = deepcopy(expert.joint)
        self.temporal = deepcopy(expert.temporal)
        self.head = deepcopy(expert.head)

    def train(self, mode: bool = True):
        super().train(mode)
        self.source.eval()
        return self

    @staticmethod
    def _lagged(value: torch.Tensor, lag: int) -> torch.Tensor:
        output = torch.zeros_like(value)
        if lag < value.shape[1]:
            output[:, lag:] = value[:, :-lag]
        return output

    def _history_delta(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
        current_slots: torch.Tensor,
    ) -> torch.Tensor:
        rows = []
        for lag in self.lags:
            history = self._lagged(encoded, lag)
            history_mask = self._lagged(people_mask, lag)
            history_slots = self.current_set(history, history_mask).flatten(start_dim=-2)
            rows.append(current_slots - history_slots)
        return torch.cat(rows, dim=-1)

    def _pool_frame(self, encoded: torch.Tensor, people_mask: torch.Tensor, camera_meta: torch.Tensor) -> torch.Tensor:
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
        maximum = torch.where(
            people_mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum)
        )
        current_slots = self.current_set(encoded, people_mask).flatten(start_dim=-2)
        history = self._history_delta(encoded, people_mask, current_slots)
        current = torch.cat((summed, mean, maximum, current_slots, camera_meta), dim=-1)
        camera = torch.relu(self.current_camera(current) + self.history_camera(history))
        return self.joint(camera.flatten(start_dim=-2))

    def forward(self, people, people_mask, camera_meta, lifecycle_events=None):
        del lifecycle_events
        with torch.no_grad():
            entry = live.SceneCrossingModel.forward(
                self.source, people, people_mask, camera_meta
            )[..., 0, :]
            encoded = self.source.exit_expert.person(people)
        hidden = self._pool_frame(encoded, people_mask, camera_meta).transpose(1, 2)
        for block in self.temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        exit_logits = self.head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)


TARGET_FAMILIES = frozenset({"dense_crowd", "local_multiplicity", "multi_crossing"})


def _preservation_training_examples(examples):
    """Free target exits, preserve target negatives one-sided, preserve broad source fully."""
    output = []
    changed = 0
    for example in examples:
        has_exit = any(str(truth.direction) == "exit" for truth in example.truth_events)
        target_negative = example.family in TARGET_FAMILIES and not example.truth_events
        if example.family in TARGET_FAMILIES and (has_exit or target_negative):
            output.append(replace(example, family=f"reconstruction:{example.family}"))
            changed += 1
        else:
            output.append(example)
    return output, changed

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


def _source_model() -> tuple[live.SceneCrossingDirectionalModel, dict[str, Any], str]:
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("history-delta exit decoder requires directional P065")
    return model, metadata, digest


def _exit_zero_columns(model: live.SceneCrossingDirectionalModel) -> tuple[int, ...]:
    weight = model.exit_expert.person[0].weight.detach()
    return tuple(
        index
        for index in range(weight.shape[1])
        if float(weight[:, index].abs().max().item()) == 0.0
    )


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = (metrics.get("by_family") or {}).get(family) or {}
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _selection_key(
    model: nn.Module,
    examples,
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
    device: torch.device,
) -> tuple[float, ...]:
    metrics = training.evaluate(
        model, examples, thresholds=thresholds, peak_prominence=prominence, device=device
    )
    confusion = metrics["confusion"]
    dense = (metrics.get("by_family") or {}).get("dense_crowd") or {}
    return (
        float(dense.get("fn", 0)),
        float(metrics["duplicates"]),
        float(_family_error(metrics, "dense_crowd")),
        float(int(confusion["fp"]) + int(confusion["fn"])),
        float(confusion["fp"]),
        float(metrics["wrong_direction"]),
        -float(metrics["f1"]),
    )

def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(metrics["confusion"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "by_family": {
            family: dict(row)
            for family, row in (metrics.get("by_family") or {}).items()
            if family
            in {
                "dense_crowd",
                "local_multiplicity",
                "multi_crossing",
                "tangential_edge_transfer",
            }
        },
    }


def _acceptance(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = base["confusion"]
    c = candidate["confusion"]
    dense_b = (base.get("by_family") or {}).get("dense_crowd") or {}
    dense_c = (candidate.get("by_family") or {}).get("dense_crowd") or {}
    checks = {
        "overall_error_reduction": int(b["fp"]) + int(b["fn"]) - int(c["fp"]) - int(c["fn"])
        >= int(SYNTHETIC_ACCEPTANCE["overall_error_reduction_min"]),
        "dense_error_reduction": int(dense_b.get("fp", 0)) + int(dense_b.get("fn", 0))
        - int(dense_c.get("fp", 0)) - int(dense_c.get("fn", 0))
        >= int(SYNTHETIC_ACCEPTANCE["dense_error_reduction_min"]),
        "overall_precision": float(candidate["precision"])
        >= float(base["precision"])
        - float(SYNTHETIC_ACCEPTANCE["overall_precision_regression_max"]),
        "overall_recall": float(candidate["recall"])
        >= float(base["recall"])
        - float(SYNTHETIC_ACCEPTANCE["overall_recall_regression_max"]),
        "dense_tp_gain": int(dense_c.get("tp", 0))
        >= int(dense_b.get("tp", 0)) + int(SYNTHETIC_ACCEPTANCE["dense_tp_gain_min"]),
        "dense_fp": int(dense_c.get("fp", 0))
        <= int(dense_b.get("fp", 0)) + int(SYNTHETIC_ACCEPTANCE["dense_fp_increase_max"]),
        "local_error": _family_error(candidate, "local_multiplicity")
        <= _family_error(base, "local_multiplicity")
        + int(SYNTHETIC_ACCEPTANCE["local_error_increase_max"]),
        "multi_error": _family_error(candidate, "multi_crossing")
        <= _family_error(base, "multi_crossing")
        + int(SYNTHETIC_ACCEPTANCE["multi_error_increase_max"]),
        "duplicates": int(candidate["duplicates"])
        <= int(base["duplicates"]) + int(SYNTHETIC_ACCEPTANCE["duplicate_increase_max"]),
        "wrong_direction": int(candidate["wrong_direction"])
        <= int(base["wrong_direction"])
        + int(SYNTHETIC_ACCEPTANCE["wrong_direction_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("history-delta smoke requires CUDA by protocol")
    device = torch.device("cuda")
    source, metadata, _digest = _source_model()
    torch.manual_seed(DEBUG_SEED)
    torch.cuda.manual_seed_all(DEBUG_SEED)
    model = HistoryDeltaExitDecoder(source).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    batch, steps = 2, 40
    people = torch.randn(batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator).to(device)
    mask = (torch.rand(batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > 0.35).to(device)
    meta = torch.randn(batch, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator).to(device)
    baseline = source.to(device)(people, mask, meta)
    output = model(people, mask, meta)
    epoch0_error = float((output - baseline).abs().max().item())

    with torch.no_grad():
        model.history_camera.weight.normal_(mean=0.0, std=0.025)
    active = model(people, mask, meta)
    active_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())

    permuted_people = people.clone(); permuted_mask = mask.clone()
    permutation_generator = torch.Generator().manual_seed(DEBUG_SEED + 2)
    for b in range(batch):
        for t in range(steps):
            for c in range(len(live.CAMERA_ROLES)):
                order = torch.randperm(live.MAX_PEOPLE, generator=permutation_generator).to(device)
                permuted_people[b, t, c] = people[b, t, c, order]
                permuted_mask[b, t, c] = mask[b, t, c, order]
    permuted = model(permuted_people, permuted_mask, meta)
    permutation_error = float((active - permuted).abs().max().item())

    zero_columns = _exit_zero_columns(source)
    altered = people.clone()
    altered[..., list(zero_columns)] = torch.randn(altered[..., list(zero_columns)].shape, generator=generator).to(device) * 20.0
    altered_exit = model(altered, mask, meta)[..., 1, :]
    exclusion_error = float((active[..., 1, :] - altered_exit).abs().max().item())

    future = people.clone()
    future[:, 20:] = torch.randn(future[:, 20:].shape, generator=generator).to(device) * 20.0
    future_logits = model(future, mask, meta)
    causal_error = float((active[:, :20] - future_logits[:, :20]).abs().max().item())

    history_changed = people.clone()
    history_changed[:, :8] = torch.randn(history_changed[:, :8].shape, generator=generator).to(device) * 4.0
    history_logits = model(history_changed, mask, meta)
    history_delta = float((active[:, 8:, 1, :] - history_logits[:, 8:, 1, :]).abs().max().item())
    if epoch0_error > 1e-6 or active_delta <= 1e-5 or permutation_error > 4e-6 or exclusion_error > 1e-6 or causal_error > 1e-6 or history_delta <= 1e-5:
        raise RuntimeError(
            f"history-delta smoke failed epoch0={epoch0_error} active={active_delta} "
            f"permutation={permutation_error} excluded={exclusion_error} causal={causal_error} history={history_delta}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0_error,
        "active_history_path_max_abs_delta_vs_P065_exit": active_delta,
        "person_permutation_max_abs_error": permutation_error,
        "excluded_exit_input_max_abs_error": exclusion_error,
        "future_causality_max_abs_error": causal_error,
        "history_sensitivity_max_abs_delta": history_delta,
        "exit_zero_columns": list(zero_columns),
        "history_lags_steps": list(model.lags),
        "history_slots_per_lag": int(PROTOCOL["history_slots_per_lag"]),
        "thresholds": metadata["thresholds"],
    }

def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("history-delta decoder freeze/run artifacts already exist")
    if not REPRO.is_file():
        raise FileNotFoundError("freeze requires the completed synthetic duplicate reproduction")
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_history_delta_exit_decoder_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_train_validation_or_independent_dev_generation",
        "question": (
            "Can lag-to-current anonymous set differences keep the dense/close exit gain from "
            "history while preventing persistent old evidence from re-arming duplicate peaks?"
        ),
        "architecture": {
            "source_person_encoder": "frozen_P065_exit_person_encoder",
            "current_exit_decoder": "P065_weights_copied_exactly_and_trainable",
            "history_lags_steps": PROTOCOL["history_lags_steps"],
            "history_slots_per_lag": PROTOCOL["history_slots_per_lag"],
            "history_pool": "one shared P065-initialized anonymous set pool for current and lagged frames",
            "history_injection": "current_set_slots_minus_lagged_set_slots projected by a zero-initialized branch before the original P065 camera ReLU",
            "entry": "exact_P065",
        },
        "protocol": PROTOCOL,
        "synthetic_acceptance": SYNTHETIC_ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "synthetic_duplicate_reproduction": {
            "path": str(REPRO.relative_to(ROOT)),
            "sha256": sha256_file(REPRO),
        },
        "decoder_contract": "P065 thresholds and peak prominence remain exact; no candidate calibration",
        "entry_contract": "P065 entry function remains exact and frozen",
        "input_contract": "Frozen P065 person encoder preserves every intended zero raw-input column; cap-8 admission is unchanged.",
        "identity_policy": (
            "History uses anonymous same-camera set differences at fixed lags only. No numeric track ID, hard correspondence, appearance/ReID, names, reviewer identity or cross-camera link."
        ),
        "execution_device_contract": "Training and model selection require CUDA; CPU fallback is forbidden.",
        "source_preservation_contract": "Target exit positives are free; target no-truth controls use one-sided nonincrease preservation; broad source families use full P065 preservation at weight 0.25.",
        "selected_state_contract": "Selected decoder bytes are serialized and hashed before independent-dev generation.",
        "technical_smoke": _technical_smoke(),
        "owner_sources": _source_hashes(),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "if_synthetic_passes": (
            "Integrate this exact history-delta decoder into bounded step runtime, prove batch/step parity, "
            "freeze that checkpoint, then perform the first reviewed-real replay."
        ),
        "if_synthetic_fails": "Reject before reviewed real; do not retune consumed seeds.",
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze history-delta decoder protocol before science")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("history-delta decoder helper changed after freeze")
    if payload.get("owner_sources") != _source_hashes():
        raise RuntimeError("Passage owner sources changed after history-delta decoder freeze")
    if payload.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after history-delta decoder freeze")
    if payload.get("synthetic_duplicate_reproduction", {}).get("sha256") != sha256_file(REPRO):
        raise RuntimeError("synthetic duplicate reproduction changed after history-delta freeze")
    return payload


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("fresh history-delta decoder artifacts already exist; do not reuse seeds")
    if not torch.cuda.is_available():
        raise RuntimeError("history-delta exit decoder requires CUDA by frozen protocol")
    device = torch.device("cuda")

    with exclusive_heavy_job(ROOT, action="history-delta-exit-decoder-v1"):
        _write_run_state("building_train")
        train = _build_examples(
            "history-delta-exit-decoder-v1-train",
            PROTOCOL["train_seed"],
            PROTOCOL["train"],
        )
        _write_run_state("building_validation", train_worlds=len(train))
        validation = _build_examples(
            "history-delta-exit-decoder-v1-validation",
            PROTOCOL["validation_seed"],
            PROTOCOL["validation"],
        )

        source, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during history-delta decoder run")
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        torch.manual_seed(int(PROTOCOL["model_seed"]))
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
        model = HistoryDeltaExitDecoder(source)
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or any(name.startswith("source.") for name in trainable):
            raise RuntimeError(f"unexpected trainable history-delta parameters: {trainable}")
        _write_run_state(
            "training",
            train_worlds=len(train),
            validation_worlds=len(validation),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        train_for_fit, preservation_target_worlds = _preservation_training_examples(train)
        model, selected_epoch, selected_loss, history = training.train_model(
            train_for_fit,
            validation,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=float(PROTOCOL["source_preservation_weight"]),
            selection_key_fn=lambda candidate: _selection_key(
                candidate,
                validation,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        selected_runtime_key = list(
            _selection_key(
                model,
                validation,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            )
        )
        branch_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if not name.startswith("source.")
        }
        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "history_delta_exit_decoder_v1_selected_state",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_validation_loss": float(selected_loss),
                "selected_validation_runtime_key": selected_runtime_key,
                "state_dict": branch_state,
                "helper_sha256": sha256_file(Path(__file__)),
            },
            SELECTED_STATE,
        )
        selected_state_sha256 = sha256_file(SELECTED_STATE)
        _write_run_state(
            "building_independent_dev",
            selected_epoch=int(selected_epoch),
            selected_validation_runtime_key=selected_runtime_key,
            selected_state_sha256=selected_state_sha256,
        )

        independent = _build_examples(
            "history-delta-exit-decoder-v1-independent-dev",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
        )
        baseline_source, _meta, baseline_sha = _source_model()
        if baseline_sha != digest:
            raise RuntimeError("P065 changed before history-delta independent dev")
        baseline_source = baseline_source.to(device)
        baseline = _compact(
            training.evaluate(
                baseline_source,
                independent,
                thresholds=thresholds,
                peak_prominence=prominence,
                device=device,
            )
        )
        candidate = _compact(
            training.evaluate(
                model,
                independent,
                thresholds=thresholds,
                peak_prominence=prominence,
                device=device,
            )
        )
        acceptance = _acceptance(baseline, candidate)

        if acceptance["pass"]:
            torch.save(
                {
                    "kind": "history_delta_exit_decoder_v1_branch",
                    "source_p065_sha256": digest,
                    "protocol": PROTOCOL,
                    "selected_epoch": int(selected_epoch),
                    "selected_state_sha256": selected_state_sha256,
                    "state_dict": branch_state,
                },
                BRANCH,
            )

        result = {
            "schema_version": 1,
            "kind": "passage_history_delta_exit_decoder_v1_result",
            "date": "2026-11-06",
            "decision": (
                "integrate_runtime_and_freeze_before_reviewed_real"
                if acceptance["pass"]
                else "reject_before_reviewed_real"
            ),
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_runtime_key,
            "history": history,
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "technical_smoke": frozen["technical_smoke"],
            "trainable_parameter_names": trainable,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "preservation_target_worlds": int(preservation_target_worlds),
            "selected_state": {
                "path": str(SELECTED_STATE.relative_to(ROOT)),
                "sha256": selected_state_sha256,
            },
            "branch": (
                None
                if not acceptance["pass"]
                else {"path": str(BRANCH.relative_to(ROOT)), "sha256": sha256_file(BRANCH)}
            ),
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        _write_json(RESULT, result)
        _write_run_state(
            "completed",
            decision=result["decision"],
            selected_epoch=int(selected_epoch),
        )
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
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_epoch": result["selected_epoch"],
                "synthetic_acceptance": result["synthetic_acceptance"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
