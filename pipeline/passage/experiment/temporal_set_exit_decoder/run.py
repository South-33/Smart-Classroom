"""Synthetic-only gate for an authoritative identity-free temporal-set exit decoder.

P065 compresses each camera's people before temporal reasoning.  This challenger
keeps the frozen P065 person encoder but replaces the exit pooling/temporal/head
stack.  A bounded causal set of anonymous person embeddings is read by ephemeral
latent slots before the two exit-lane queries emit logits.  No tracker ID,
appearance/ReID, name, reviewer identity, or persistent route enters the model.

The P065 entry path, cap-8 admission, raw-input exclusions, decoder thresholds,
peak prominence, and production settlement remain exact.  Synthetic selection
is complete before independent dev is generated, and the selected decoder bytes
are serialized before that one-shot gate.
"""
from __future__ import annotations

import argparse
import json
import math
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v1-freeze-20261106.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v1-result-20261106.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/temporal-set-exit-decoder-v1-run-state-20261106.json"
SELECTED_STATE = ROOT / "pipeline/passage/output/tmp/temporal-set-exit-decoder-v1-selected-20261106.pt"
BRANCH = ROOT / "pipeline/passage/output/tmp/temporal-set-exit-decoder-v1-20261106.pt"

DEBUG_SEED = 2026122960
PROTOCOL = {
    "train_seed": 2026122961,
    "validation_seed": 2026122962,
    "independent_dev_seed": 2026122963,
    "model_seed": 2026122964,
    "epochs": 12,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "training_device": "cuda",
    "history_lags_steps": [0, 1, 4, 8, 16, 32],
    "latent_slots": 8,
    "head_bias": -2.0,
    "source_fps": [15.0, 20.0, 30.0],
    "decoder_policy": "exact_P065_thresholds_and_peak_prominence",
    "train": {
        "scale": 0.01,
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 48,
        "handoff_robustness": 0,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "validation": {
        "scale": 0.005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 48,
        "tangential_edge_transfer": 8,
    },
    "independent_dev": {
        "scale": 0.005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 48,
        "tangential_edge_transfer": 8,
    },
}

SYNTHETIC_ACCEPTANCE = {
    "overall_error_reduction_min": 2,
    "dense_error_reduction_min": 2,
    "overall_precision_regression_max": 0.01,
    "overall_recall_regression_max": 0.0,
    "dense_tp_regression_max": 0,
    "dense_fp_increase_max": 1,
    "local_error_increase_max": 1,
    "multi_error_increase_max": 1,
    "duplicate_increase_max": 1,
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
            "kind": "passage_temporal_set_exit_decoder_v1_run_state",
            "date": "2026-11-06",
            "stage": stage,
            "helper_sha256": sha256_file(Path(__file__)),
            **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
            **extra,
        },
    )


class SetAttention(nn.Module):
    """Small deterministic single-head attention over an unordered key set."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.query(query)
        k = self.key(key_value)
        v = self.value(key_value)
        scores = torch.einsum("...qd,...kd->...qk", q, k) / math.sqrt(float(self.dim))
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.unsqueeze(-2), -1e4)
        weights = torch.softmax(scores, dim=-1)
        return self.output(torch.einsum("...qk,...kd->...qd", weights, v))


class TemporalSetExitDecoder(nn.Module):
    """Frozen P065 encoder plus authoritative causal temporal-set exit readout."""

    def __init__(self, source: live.SceneCrossingDirectionalModel) -> None:
        super().__init__()
        self.source = source
        self.source.requires_grad_(False)
        dim = live.PERSON_EMBED_DIM
        self.lags = tuple(int(value) for value in PROTOCOL["history_lags_steps"])
        latent_slots = int(PROTOCOL["latent_slots"])

        self.age_embedding = nn.Parameter(torch.empty(len(self.lags), dim))
        self.camera_embedding = nn.Parameter(torch.empty(len(live.CAMERA_ROLES), dim))
        self.null_token = nn.Parameter(torch.empty(1, dim))
        self.latent_queries = nn.Parameter(torch.empty(latent_slots, dim))
        self.lane_queries = nn.Parameter(torch.empty(len(live.EVENT_LANES), dim))
        self.meta = nn.Sequential(
            nn.Linear(len(live.CAMERA_ROLES) * live.CAMERA_META_DIM, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.cross_first = SetAttention(dim)
        self.latent_self = SetAttention(dim)
        self.cross_second = SetAttention(dim)
        self.lane_read = SetAttention(dim)
        self.latent_norm_1 = nn.LayerNorm(dim)
        self.latent_norm_2 = nn.LayerNorm(dim)
        self.latent_norm_3 = nn.LayerNorm(dim)
        self.latent_norm_4 = nn.LayerNorm(dim)
        self.latent_ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.lane_norm_1 = nn.LayerNorm(dim)
        self.lane_norm_2 = nn.LayerNorm(dim)
        self.lane_ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim)
        )
        self.head = nn.Linear(dim, 1)

        nn.init.normal_(self.age_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.camera_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.null_token, mean=0.0, std=0.02)
        nn.init.normal_(self.latent_queries, mean=0.0, std=0.02)
        nn.init.normal_(self.lane_queries, mean=0.0, std=0.02)
        nn.init.constant_(self.head.bias, float(PROTOCOL["head_bias"]))

    def train(self, mode: bool = True):
        super().train(mode)
        self.source.eval()
        return self

    @staticmethod
    def _lagged(value: torch.Tensor, lag: int) -> torch.Tensor:
        if lag == 0:
            return value
        output = torch.zeros_like(value)
        if lag < value.shape[1]:
            output[:, lag:] = value[:, :-lag]
        return output

    def _tokens(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, steps, cameras, people, dim = encoded.shape
        camera = self.camera_embedding.view(1, 1, cameras, 1, dim)
        token_rows = []
        mask_rows = []
        for age_index, lag in enumerate(self.lags):
            history = self._lagged(encoded, lag)
            history_mask = self._lagged(people_mask, lag)
            age = self.age_embedding[age_index].view(1, 1, 1, 1, dim)
            token_rows.append((history + camera + age).reshape(batch, steps, cameras * people, dim))
            mask_rows.append(history_mask.reshape(batch, steps, cameras * people))
        tokens = torch.cat(token_rows, dim=-2)
        mask = torch.cat(mask_rows, dim=-1)
        null = self.null_token.view(1, 1, 1, dim).expand(batch, steps, 1, dim)
        tokens = torch.cat((tokens, null), dim=-2)
        mask = torch.cat(
            (mask, torch.ones((batch, steps, 1), dtype=torch.bool, device=mask.device)),
            dim=-1,
        )
        return tokens, mask

    def forward(self, people, people_mask, camera_meta, lifecycle_events=None):
        del lifecycle_events
        with torch.no_grad():
            entry = live.SceneCrossingModel.forward(
                self.source, people, people_mask, camera_meta
            )[..., 0, :]
            encoded = self.source.exit_expert.person(people)

        tokens, token_mask = self._tokens(encoded, people_mask)
        meta = self.meta(camera_meta.flatten(start_dim=-2))
        latents = self.latent_queries.view(1, 1, -1, encoded.shape[-1]) + meta.unsqueeze(-2)
        latents = self.latent_norm_1(
            latents + self.cross_first(latents, tokens, token_mask)
        )
        latents = self.latent_norm_2(
            latents + self.latent_self(latents, latents)
        )
        latents = self.latent_norm_3(
            latents + self.cross_second(latents, tokens, token_mask)
        )
        latents = self.latent_norm_4(latents + self.latent_ffn(latents))

        lanes = self.lane_queries.view(1, 1, -1, encoded.shape[-1]) + meta.unsqueeze(-2)
        lanes = self.lane_norm_1(lanes + self.lane_read(lanes, latents))
        lanes = self.lane_norm_2(lanes + self.lane_ffn(lanes))
        exit_logits = self.head(lanes).squeeze(-1)
        return torch.stack((entry, exit_logits), dim=-2)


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
        raise TypeError("temporal-set exit decoder requires directional P065")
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
        model,
        examples,
        thresholds=thresholds,
        peak_prominence=prominence,
        device=device,
    )
    confusion = metrics["confusion"]
    dense = (metrics.get("by_family") or {}).get("dense_crowd") or {}
    return (
        float(_family_error(metrics, "dense_crowd")),
        -float(dense.get("tp", 0)),
        float(int(confusion["fp"]) + int(confusion["fn"])),
        float(confusion["fp"]),
        float(metrics["wrong_direction"]),
        float(metrics["duplicates"]),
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
        "dense_tp": int(dense_c.get("tp", 0))
        >= int(dense_b.get("tp", 0)) - int(SYNTHETIC_ACCEPTANCE["dense_tp_regression_max"]),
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
    source, metadata, _digest = _source_model()
    torch.manual_seed(DEBUG_SEED)
    model = TemporalSetExitDecoder(source).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    batch, steps = 2, 40
    people = torch.randn(
        batch,
        steps,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        live.PERSON_DIM,
        generator=generator,
    )
    mask = torch.rand(
        batch,
        steps,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        generator=generator,
    ) > 0.35
    meta = torch.randn(
        batch,
        steps,
        len(live.CAMERA_ROLES),
        live.CAMERA_META_DIM,
        generator=generator,
    )
    baseline = source(people, mask, meta)
    output = model(people, mask, meta)
    entry_error = float((output[..., 0, :] - baseline[..., 0, :]).abs().max().item())
    finite = bool(torch.isfinite(output).all().item())

    permuted_people = people.clone()
    permuted_mask = mask.clone()
    for b in range(batch):
        for t in range(steps):
            for c in range(len(live.CAMERA_ROLES)):
                order = torch.randperm(live.MAX_PEOPLE, generator=generator)
                permuted_people[b, t, c] = people[b, t, c, order]
                permuted_mask[b, t, c] = mask[b, t, c, order]
    permuted = model(permuted_people, permuted_mask, meta)
    permutation_error = float((output - permuted).abs().max().item())

    future_people = people.clone()
    future_people[:, 20:] = torch.randn(
        future_people[:, 20:].shape, generator=generator
    ) * 20.0
    future = model(future_people, mask, meta)
    causal_error = float((output[:, :20] - future[:, :20]).abs().max().item())

    zero_columns = _exit_zero_columns(source)
    excluded_people = people.clone()
    excluded_people[..., list(zero_columns)] = torch.randn(
        excluded_people[..., list(zero_columns)].shape, generator=generator
    ) * 20.0
    excluded = model(excluded_people, mask, meta)
    exclusion_error = float((output[..., 1, :] - excluded[..., 1, :]).abs().max().item())

    history_people = people.clone()
    history_people[:, :8] = torch.randn(
        history_people[:, :8].shape, generator=generator
    ) * 4.0
    history = model(history_people, mask, meta)
    history_delta = float((output[:, 8:, 1, :] - history[:, 8:, 1, :]).abs().max().item())

    if (
        not finite
        or entry_error > 1e-6
        or permutation_error > 4e-6
        or causal_error > 1e-6
        or exclusion_error > 1e-6
        or history_delta <= 1e-5
    ):
        raise RuntimeError(
            "temporal-set decoder smoke failed "
            f"finite={finite} entry={entry_error} permutation={permutation_error} "
            f"causal={causal_error} exclusions={exclusion_error} history={history_delta}"
        )
    return {
        "entry_max_abs_error_vs_P065": entry_error,
        "person_permutation_max_abs_error": permutation_error,
        "future_causality_max_abs_error": causal_error,
        "excluded_exit_input_max_abs_error": exclusion_error,
        "history_sensitivity_max_abs_delta": history_delta,
        "exit_zero_columns": list(zero_columns),
        "history_lags_steps": list(model.lags),
        "latent_slots": int(PROTOCOL["latent_slots"]),
        "thresholds": metadata["thresholds"],
        "identity_policy": "anonymous person-time set only; no tracker IDs, appearance, names, reviewer identity or cross-camera identity",
    }


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("temporal-set decoder freeze/run artifacts already exist")
    source, metadata, digest = _source_model()
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_set_exit_decoder_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_train_validation_or_independent_dev_generation",
        "question": (
            "Can an authoritative identity-free causal temporal-set exit decoder over frozen P065 "
            "person embeddings recover dense sequential exits that per-frame pooling loses?"
        ),
        "architecture": {
            "source_person_encoder": "frozen_P065_exit_person_encoder",
            "history_lags_steps": PROTOCOL["history_lags_steps"],
            "latent_slots": PROTOCOL["latent_slots"],
            "set_attention_rounds": "token_cross_then_latent_self_then_token_cross_then_lane_read",
            "exit_ownership": "authoritative_replacement_of_P065_exit_pool_temporal_head",
            "entry": "exact_P065",
        },
        "protocol": PROTOCOL,
        "synthetic_acceptance": SYNTHETIC_ACCEPTANCE,
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": digest},
        "decoder_contract": "P065 thresholds and peak prominence remain exact; no candidate calibration",
        "entry_contract": "P065 entry function remains exact and frozen",
        "input_contract": "frozen P065 person encoder preserves every intended zero raw-input column",
        "identity_policy": (
            "The decoder sees only anonymous person embeddings, camera role, causal lag and camera metadata. "
            "No numeric track ID, appearance/ReID, names, reviewer identity or persistent cross-camera link."
        ),
        "execution_device_contract": "Training and model selection require CUDA; CPU fallback is forbidden.",
        "selected_state_contract": "Selected decoder bytes are serialized and hashed before independent-dev generation.",
        "technical_smoke": _technical_smoke(),
        "owner_sources": _source_hashes(),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "if_synthetic_passes": (
            "Integrate this exact selected decoder into bounded step runtime, prove batch/step parity, "
            "freeze that checkpoint, then perform the first reviewed-real replay."
        ),
        "if_synthetic_fails": "Reject before reviewed real; do not retune consumed seeds.",
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze temporal-set decoder protocol before science")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("temporal-set decoder helper changed after freeze")
    if payload.get("owner_sources") != _source_hashes():
        raise RuntimeError("Passage owner sources changed after temporal-set decoder freeze")
    if payload.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after temporal-set decoder freeze")
    return payload


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("fresh temporal-set decoder artifacts already exist; do not reuse seeds")
    if not torch.cuda.is_available():
        raise RuntimeError("temporal-set exit decoder requires CUDA by frozen protocol")
    device = torch.device("cuda")

    with exclusive_heavy_job(ROOT, action="temporal-set-exit-decoder-v1"):
        _write_run_state("building_train")
        train = _build_examples(
            "temporal-set-exit-decoder-v1-train",
            PROTOCOL["train_seed"],
            PROTOCOL["train"],
        )
        _write_run_state("building_validation", train_worlds=len(train))
        validation = _build_examples(
            "temporal-set-exit-decoder-v1-validation",
            PROTOCOL["validation_seed"],
            PROTOCOL["validation"],
        )

        source, metadata, digest = _source_model()
        if digest != frozen["source_p065"]["sha256"]:
            raise RuntimeError("P065 changed during temporal-set decoder run")
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        torch.manual_seed(int(PROTOCOL["model_seed"]))
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
        model = TemporalSetExitDecoder(source)
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable or any(name.startswith("source.") for name in trainable):
            raise RuntimeError(f"unexpected trainable temporal-set parameters: {trainable}")
        _write_run_state(
            "training",
            train_worlds=len(train),
            validation_worlds=len(validation),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        model, selected_epoch, selected_loss, history = training.train_model(
            train,
            validation,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=model,
            source_preservation_weight=0.0,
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
                "kind": "temporal_set_exit_decoder_v1_selected_state",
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
            "temporal-set-exit-decoder-v1-independent-dev",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
        )
        baseline_source, _meta, baseline_sha = _source_model()
        if baseline_sha != digest:
            raise RuntimeError("P065 changed before temporal-set independent dev")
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
                    "kind": "temporal_set_exit_decoder_v1_branch",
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
            "kind": "passage_temporal_set_exit_decoder_v1_result",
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
