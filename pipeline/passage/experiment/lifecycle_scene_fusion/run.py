"""Scene-conditioned anonymous lifecycle fusion challenger for frozen P065.

Two direct lifecycle experiments failed cleanly at epoch zero even though every
matched handoff positive exposed outside-birth evidence and every matched retreat
negative exposed none.  This experiment moves the existing anonymous lifecycle
descriptor upstream: it encodes all per-camera birth/loss endpoint descriptors,
conditions that representation on P065's current exit scene latent, and adds a
zero-initialized residual to that latent before P065's frozen causal temporal
decoder.

Tracker ID values, cross-camera correspondence, route identity, recognition and
ReID are excluded.  Entry, all P065 parameters, thresholds, peak prominence and
settlement remain unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch
from torch import nn
import torch.nn.functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.lifecycle_edge_exit_adapter import run as base
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
PRIOR_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-pair-residual-v1-result-20261106.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-scene-fusion-v1-freeze-20261106.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-scene-fusion-v1-result-20261106.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-scene-fusion-v1-run-state-20261106.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "lifecycle-scene-fusion-v1-selected-20261106.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "lifecycle-scene-fusion-v1-branch-20261106.pt"
)

DEBUG_SEED = 2026126990
PROTOCOL = deepcopy(base.PROTOCOL)
PROTOCOL.update({
    "train_seed": 2026126901,
    "validation_seed": 2026126902,
    "independent_dev_seed": 2026126903,
    "model_seed": 2026126904,
    "lifecycle_hidden_dim": 32,
    "lifecycle_dilations": [1, 2, 4, 8],
    "scene_condition_dim": 32,
})
POPULATION_GATE = dict(base.POPULATION_GATE)
VALIDATION_GATE = dict(base.VALIDATION_GATE)
ACCEPTANCE = dict(base.ACCEPTANCE)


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
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_lifecycle_scene_fusion_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("lifecycle-scene fusion requires directional P065")
    return model, metadata, digest


class LifecycleSceneFusionDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 exit decoder with anonymous lifecycle-conditioned scene fusion."""

    def __init__(self) -> None:
        super().__init__()
        hidden = int(PROTOCOL["lifecycle_hidden_dim"])
        scene_dim = int(PROTOCOL["scene_condition_dim"])
        self.lifecycle_input = nn.Conv1d(
            live.LIFECYCLE_EVENT_DIM,
            hidden,
            kernel_size=1,
            bias=False,
        )
        self.lifecycle_temporal = nn.ModuleList([
            nn.Conv1d(
                hidden,
                hidden,
                kernel_size=3,
                dilation=int(dilation),
                bias=False,
            )
            for dilation in PROTOCOL["lifecycle_dilations"]
        ])
        self.scene_projection = nn.Linear(
            live.JOINT_DIM,
            scene_dim,
            bias=False,
        )
        if scene_dim != hidden:
            raise ValueError("scene condition dim must match lifecycle hidden dim")
        self.fusion_output = nn.Linear(
            hidden * 2,
            live.JOINT_DIM,
            bias=False,
        )
        nn.init.zeros_(self.fusion_output.weight)

    @staticmethod
    def _lifecycle_features(
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if lifecycle_events is None:
            return reference.new_zeros(
                (*reference.shape[:-3], live.LIFECYCLE_EVENT_DIM)
            )
        if lifecycle_events.shape[-1] != live.LIFECYCLE_EVENT_DIM:
            raise ValueError(
                "lifecycle edge dim changed: "
                f"{lifecycle_events.shape[-1]} != {live.LIFECYCLE_EVENT_DIM}"
            )
        return lifecycle_events

    def _lifecycle_hidden(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        features = self._lifecycle_features(lifecycle_events, reference)
        value = F.relu(self.lifecycle_input(features.transpose(1, 2)))
        for convolution, dilation in zip(
            self.lifecycle_temporal,
            PROTOCOL["lifecycle_dilations"],
            strict=True,
        ):
            current = convolution(F.pad(value, (2 * int(dilation), 0)))
            value = F.relu(value + current)
        return value.transpose(1, 2)

    def _exit_frame(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        return self.exit_expert._pool_frame(
            self.exit_expert.person(people),
            people_mask,
            camera_meta,
        )

    def _fused_exit_frame(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None,
    ) -> torch.Tensor:
        frame = self._exit_frame(people, people_mask, camera_meta)
        lifecycle = self._lifecycle_hidden(lifecycle_events, people)
        scene = torch.tanh(self.scene_projection(frame))
        interaction = torch.cat((lifecycle, lifecycle * scene), dim=-1)
        return frame + self.fusion_output(interaction)

    def _exit_hidden(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden = self._fused_exit_frame(
            people,
            people_mask,
            camera_meta,
            lifecycle_events,
        ).transpose(1, 2)
        for block in self.exit_expert.temporal:
            hidden = block(hidden)
        return hidden.transpose(1, 2)

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., live.BASE_PERSON_DIM] != -2.0)
        entry = live.SceneCrossingModel.forward(
            self,
            people,
            entry_mask,
            camera_meta,
            lifecycle_events,
        )[..., 0, :]
        exit_hidden = self._exit_hidden(
            people,
            people_mask,
            camera_meta,
            lifecycle_events,
        )
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            *exit_hidden.shape[:-1],
            len(live.DIRECTIONS),
            len(live.EVENT_LANES),
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = LifecycleSceneFusionDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {
        "lifecycle_input.weight",
        "scene_projection.weight",
        "fusion_output.weight",
        *{
            f"lifecycle_temporal.{index}.weight"
            for index in range(len(PROTOCOL["lifecycle_dilations"]))
        },
    }
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->lifecycle-scene load: missing={loaded.missing_keys} "
            f"unexpected={loaded.unexpected_keys}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in (
        *model.lifecycle_input.parameters(),
        *model.lifecycle_temporal.parameters(),
        *model.scene_projection.parameters(),
        *model.fusion_output.parameters(),
    ):
        parameter.requires_grad_(True)
    return model


def _trainable_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _base_protocol() -> Iterator[None]:
    original = base.PROTOCOL
    base.PROTOCOL = PROTOCOL
    try:
        yield
    finally:
        base.PROTOCOL = original


def _build_split(name: str, seed: int, config: Mapping[str, Any]):
    broad_split = f"lifecycle-scene-fusion-v1-{name}-broad"
    gap_split = f"lifecycle-scene-fusion-v1-{name}-handoff-gap"
    with _base_protocol():
        broad = base._build_broad(broad_split, seed, config)
        broad_patterns = base._broad_pattern_map(broad_split, seed, config)
        gap, gap_patterns, arm_by_world = base._build_gap(
            gap_split,
            seed,
            int(config["handoff_gap_pairs"]),
        )
    return broad, gap, {**broad_patterns, **gap_patterns}, arm_by_world


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source, _metadata, _digest = _source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(
        2, 48, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM,
        generator=generator,
    ).to(device)
    mask = (
        torch.rand(
            2, 48, len(live.CAMERA_ROLES), live.MAX_PEOPLE,
            generator=generator,
        ) > 0.35
    ).to(device)
    camera = torch.randn(
        2, 48, len(live.CAMERA_ROLES), live.CAMERA_META_DIM,
        generator=generator,
    ).to(device)
    lifecycle = torch.zeros(2, 48, live.LIFECYCLE_EVENT_DIM, device=device)
    shaped = lifecycle.reshape(
        2, 48,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    inside = live.CAMERA_ROLES.index("inside")
    outside = live.CAMERA_ROLES.index("outside")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
    shaped[:, 8, inside, loss] = torch.tensor(
        [0.125, 0.82, 0.20, 0.34, -0.40, -0.18], device=device
    )
    shaped[:, 22, outside, birth] = torch.tensor(
        [0.125, 0.91, 0.14, 0.48, 0.32, 0.21], device=device
    )

    baseline = source.to(device).eval()(people, mask, camera, lifecycle)
    initial = model(people, mask, camera, lifecycle)
    epoch0 = float((initial - baseline).abs().max().item())

    with torch.no_grad():
        model.fusion_output.weight.normal_(0.0, 0.04)
    active = model(people, mask, camera, lifecycle)
    exit_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())

    descriptor_variant = lifecycle.clone()
    descriptor_shaped = descriptor_variant.reshape(
        2, 48,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    descriptor_shaped[..., 1:] *= -0.75
    descriptor_delta = float(
        (
            model(people, mask, camera, lifecycle)[..., 1, :]
            - model(people, mask, camera, descriptor_variant)[..., 1, :]
        ).abs().max().item()
    )

    zero = torch.zeros_like(lifecycle)
    zero_error = float(
        (model(people, mask, camera, zero) - source(people, mask, camera, zero))
        .abs().max().item()
    )

    future = lifecycle.clone()
    future[:, 28:] = torch.randn(
        future[:, 28:].shape,
        generator=generator,
    ).to(device)
    future_error = float(
        (
            model(people, mask, camera, lifecycle)[:, :28]
            - model(people, mask, camera, future)[:, :28]
        ).abs().max().item()
    )

    lifecycle_hidden = model._lifecycle_hidden(lifecycle, people)
    scene_a = torch.tanh(model.scene_projection(model._exit_frame(people, mask, camera)))
    altered_people = people.clone()
    altered_people[:, :, :, :, :6] *= -1.0
    scene_b = torch.tanh(
        model.scene_projection(model._exit_frame(altered_people, mask, camera))
    )
    conditioned_a = lifecycle_hidden * scene_a
    conditioned_b = lifecycle_hidden * scene_b
    active_lifecycle = lifecycle_hidden.abs().sum(dim=-1) > 1e-8
    scene_conditioning_delta = float(
        (conditioned_a[active_lifecycle] - conditioned_b[active_lifecycle])
        .abs().max().item()
    )

    first = _candidate_model(_source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [
        name for name, parameter in first.named_parameters() if parameter.requires_grad
    ]
    expected_names = [
        "lifecycle_input.weight",
        *[
            f"lifecycle_temporal.{index}.weight"
            for index in range(len(PROTOCOL["lifecycle_dilations"]))
        ],
        "scene_projection.weight",
        "fusion_output.weight",
    ]
    if (
        epoch0 > 1e-6
        or exit_delta <= 1e-5
        or descriptor_delta <= 1e-7
        or entry_error > 1e-6
        or zero_error > 1e-6
        or future_error > 1e-6
        or scene_conditioning_delta <= 1e-7
        or not deterministic
        or trainable != expected_names
    ):
        raise RuntimeError(
            "lifecycle-scene smoke failed "
            f"epoch0={epoch0} exit_delta={exit_delta} descriptor={descriptor_delta} "
            f"entry={entry_error} zero={zero_error} future={future_error} "
            f"scene_conditioning={scene_conditioning_delta} "
            f"deterministic={deterministic} trainable={trainable}"
        )
    receptive_steps = 1 + 2 * sum(
        int(value) for value in PROTOCOL["lifecycle_dilations"]
    )
    learned_features = [
        f"{role}_{kind}_{feature}"
        for role in live.CAMERA_ROLES
        for kind in live.LIFECYCLE_EVENT_KINDS
        for feature in live.LIFECYCLE_EVENT_FEATURE_NAMES
    ]
    return {
        "smoke_device": str(device),
        "epoch0_max_abs_error_vs_P065": epoch0,
        "active_exit_max_abs_delta": exit_delta,
        "non_count_descriptor_max_abs_delta": descriptor_delta,
        "active_entry_max_abs_error_vs_P065": entry_error,
        "zero_lifecycle_max_abs_error_vs_P065_after_activation": zero_error,
        "future_causality_max_abs_error": future_error,
        "scene_conditioning_max_abs_delta": scene_conditioning_delta,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in first.parameters()
            if parameter.requires_grad
        ),
        "lifecycle_receptive_field_steps": receptive_steps,
        "lifecycle_receptive_field_ms_at_20hz": 50.0 * receptive_steps,
        "learned_lifecycle_features": learned_features,
        "identity_values_used": False,
    }


def _prior_evidence() -> dict[str, Any]:
    if not PRIOR_RESULT.is_file():
        raise FileNotFoundError(
            "lifecycle-scene fusion requires completed lifecycle-pair evidence"
        )
    result = json.loads(PRIOR_RESULT.read_text(encoding="utf-8"))
    if result.get("decision") != "reject_before_independent_dev":
        raise RuntimeError("lifecycle-pair decision changed")
    if int(result.get("selected_epoch", -1)) != 0:
        raise RuntimeError("lifecycle-pair no longer selected epoch zero")
    gate = result.get("validation_gate") or {}
    if int(gate.get("handoff_tp_gain", -1)) != 0:
        raise RuntimeError("lifecycle-pair handoff gain changed")
    if result.get("independent_dev_generated") is not False:
        raise RuntimeError("lifecycle-pair unexpectedly generated independent dev")
    if result.get("reviewed_real_used") is not False:
        raise RuntimeError("lifecycle-pair unexpectedly used reviewed real")
    return result


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("lifecycle-scene artifacts already exist")
    base._confirmation_evidence()
    _prior_evidence()
    _source, metadata, digest = _source_model()
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_lifecycle_scene_fusion_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can full anonymous lifecycle endpoint descriptors recover confirmed handoff-gap "
            "exits when they are interpreted jointly with P065's current exit scene state?"
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "architecture": (
            "Freeze every P065 parameter. Encode the existing 24 anonymous lifecycle descriptor "
            "channels with a bias-free 24->32 projection and causal residual convolutions at "
            "dilations 1/2/4/8. Project P065's frozen 96D current exit scene frame to 32D, "
            "multiply it with the lifecycle state, concatenate raw lifecycle plus the interaction, "
            "and apply a zero-initialized 64->96 fusion residual to the current exit frame before "
            "P065's frozen temporal stack and head. Entry is exact P065."
        ),
        "why_new_architecture": (
            "Count-only one-tick camera injection and a separate causal count-only logit residual "
            "both selected epoch zero despite perfect outside-birth separation on matched handoff "
            "positives/negatives. This candidate changes the representation: all already-packed "
            "anonymous endpoint descriptors are interpreted in the context of P065's current "
            "exit scene before P065 temporal decoding."
        ),
        "causality": (
            "Lifecycle convolutions use left-only padding with a 31-step / 1550 ms receptive "
            "field. Scene conditioning uses only the current P065 frame. Bias-free lifecycle "
            "layers and multiplicative conditioning make the learned residual exactly zero when "
            "no lifecycle edge is present, even after training."
        ),
        "identity_policy": (
            "Learned lifecycle inputs are only camera role, birth/loss kind, count, confidence, "
            "association cost/margin, normalized horizontal velocity and height-change summary. "
            "Tracker ID values route endpoint collection but never enter the tensor. Route "
            "identity, actor identity, recognition identity, ReID and cross-camera correspondence "
            "are excluded."
        ),
        "supervision_contract": (
            "Reuse the frozen selective-supervision policy on fresh synthetic seeds: only "
            "observable P065-missed exit windows in target families are free, target negatives "
            "are no-increase, and unrelated worlds are source-preservation-only."
        ),
        "selection_contract": (
            "Reuse the frozen safety-first validation and independent-dev gates on fresh seeds. "
            "Epoch zero is eligible and exactly P065."
        ),
        "if_passes": (
            "Freeze selected state and a separately frozen fresh synthetic holdout before any "
            "reviewed-real replay."
        ),
        "if_fails": (
            "Reject without tuning this architecture, lifecycle gaps, loss, thresholds, family "
            "weights, or consumed split."
        ),
        "source_p065": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "prior_lifecycle_pair_result": {
            "path": str(PRIOR_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(PRIOR_RESULT),
        },
        "base_helper": {
            "path": str(Path(base.__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(Path(base.__file__).resolve()),
        },
        "owner_sources": base._source_hashes(),
        "technical_smoke": smoke,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    base._confirmation_evidence()
    _prior_evidence()
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("lifecycle-scene helper changed after freeze")
    if frozen.get("owner_sources") != base._source_hashes():
        raise RuntimeError("Passage owner sources changed after lifecycle-scene freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after lifecycle-scene freeze")
    if frozen.get("prior_lifecycle_pair_result", {}).get("sha256") != sha256_file(PRIOR_RESULT):
        raise RuntimeError("lifecycle-pair result changed after freeze")
    if frozen.get("base_helper", {}).get("sha256") != sha256_file(Path(base.__file__).resolve()):
        raise RuntimeError("lifecycle base helper changed after freeze")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("lifecycle-scene fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("lifecycle-scene selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="lifecycle-scene-fusion-v1"):
        _write_state("building_train")
        train_broad, train_gap, train_patterns, _train_arms = _build_split(
            "train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
        )
        _write_state(
            "building_validation",
            train_broad_worlds=len(train_broad),
            train_gap_worlds=len(train_gap),
        )
        val_broad, val_gap, _val_patterns, val_arms = _build_split(
            "validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
        )
        source, metadata, digest = _source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_all = [*train_broad, *train_gap]
        val_all = [*val_broad, *val_gap]
        train_fit, stats = base._selective_training_examples(
            source,
            train_all,
            train_patterns,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        handoff_positive_fraction = (
            float(stats["handoff_positive_outside_birth_worlds"])
            / max(1, int(stats["handoff_positive_worlds"]))
        )
        if int(stats["handoff_gap_free_observable_exit_misses"]) < int(
            POPULATION_GATE["train_handoff_gap_misses_min"]
        ):
            raise RuntimeError(f"train handoff-gap miss gate failed: {stats}")
        if int(stats["free_observable_exit_misses"]) < int(
            POPULATION_GATE["train_free_observable_exit_misses_min"]
        ):
            raise RuntimeError(f"train free-exit miss gate failed: {stats}")
        if handoff_positive_fraction < float(
            POPULATION_GATE["train_handoff_positive_outside_birth_fraction_min"]
        ):
            raise RuntimeError(
                "train handoff positive outside-birth coverage failed: "
                f"fraction={handoff_positive_fraction} stats={stats}"
            )
        if int(stats["handoff_negative_outside_birth_worlds"]) > int(
            POPULATION_GATE["train_handoff_negative_outside_birth_worlds_max"]
        ):
            raise RuntimeError(f"train handoff negative outside-birth gate failed: {stats}")

        validation_baseline = base._eval_bundle(
            _source_model()[0].to(device),
            val_broad,
            val_gap,
            val_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if base._handoff_baseline_misses(validation_baseline) < int(
            POPULATION_GATE["validation_handoff_gap_misses_min"]
        ):
            raise RuntimeError(
                "validation handoff-gap baseline has insufficient misses: "
                f"{validation_baseline['handoff_gap']['confusion']}"
            )

        _write_state(
            "training",
            train_worlds=len(train_all),
            validation_worlds=len(val_all),
            adaptation_stats=stats,
        )
        model = _candidate_model(_source_model()[0], int(PROTOCOL["model_seed"]))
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
            selection_key_fn=lambda candidate: base._selection_key(
                candidate,
                val_broad,
                val_gap,
                val_arms,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        validation_candidate = base._eval_bundle(
            model,
            val_broad,
            val_gap,
            val_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        selected_key = list(base._selection_key(
            model,
            val_broad,
            val_gap,
            val_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        ))
        validation_gate = base._gate(
            validation_baseline,
            validation_candidate,
            VALIDATION_GATE,
        )
        common = {
            "schema_version": 1,
            "kind": "passage_lifecycle_scene_fusion_v1_result",
            "date": "2026-11-06",
            "adaptation_stats": stats,
            "train_handoff_positive_outside_birth_fraction": handoff_positive_fraction,
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_loss),
            "selected_validation_runtime_key": selected_key,
            "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate,
            "validation_gate": validation_gate,
            "train_history": history,
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "helper_sha256": sha256_file(Path(__file__)),
        }
        if not validation_gate["pass"]:
            result = {
                **common,
                "decision": "reject_before_independent_dev",
                "independent_dev_generated": False,
                "seed_disposition": (
                    "train/validation/model seeds consumed; independent-dev seed remains unused"
                ),
            }
            _write_json(RESULT, result)
            _write_state(
                "completed",
                decision=result["decision"],
                selected_epoch=int(selected_epoch),
            )
            return result

        SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
        adapter_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if (
                name.startswith("lifecycle_")
                or name.startswith("scene_projection.")
                or name.startswith("fusion_output.")
            )
        }
        torch.save({
            "kind": "lifecycle_scene_fusion_v1_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_epoch": int(selected_epoch),
            "selected_validation_runtime_key": selected_key,
            "state_dict": adapter_state,
            "helper_sha256": sha256_file(Path(__file__)),
        }, SELECTED_STATE)
        selected_sha = sha256_file(SELECTED_STATE)

        _write_state(
            "building_independent_dev",
            selected_epoch=int(selected_epoch),
            selected_state_sha256=selected_sha,
        )
        dev_broad, dev_gap, _dev_patterns, dev_arms = _build_split(
            "independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
        )
        baseline = base._eval_bundle(
            _source_model()[0].to(device),
            dev_broad,
            dev_gap,
            dev_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        if base._handoff_baseline_misses(baseline) < int(
            POPULATION_GATE["dev_handoff_gap_misses_min"]
        ):
            raise RuntimeError(
                "independent dev handoff-gap baseline has insufficient misses: "
                f"{baseline['handoff_gap']['confusion']}"
            )
        candidate = base._eval_bundle(
            model,
            dev_broad,
            dev_gap,
            dev_arms,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        acceptance = base._gate(baseline, candidate, ACCEPTANCE)
        if acceptance["pass"]:
            torch.save({
                "kind": "lifecycle_scene_fusion_v1_branch",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_state_sha256": selected_sha,
                "state_dict": adapter_state,
            }, BRANCH)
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
            "independent_dev_baseline": baseline,
            "independent_dev_candidate": candidate,
            "synthetic_acceptance": acceptance,
            "branch": (
                None
                if not acceptance["pass"]
                else {
                    "path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(BRANCH),
                }
            ),
            "seed_disposition": (
                "train/validation/independent-dev/model seeds consumed; do not reuse"
            ),
        }
        _write_json(RESULT, result)
        _write_state(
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
    print(json.dumps({
        "decision": result["decision"],
        "selected_epoch": result.get("selected_epoch"),
        "validation_gate": result.get("validation_gate"),
        "synthetic_acceptance": result.get("synthetic_acceptance"),
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

