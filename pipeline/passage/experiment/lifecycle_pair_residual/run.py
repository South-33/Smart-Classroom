"""Direct causal lifecycle-pair residual challenger for frozen P065.

The first lifecycle experiment proved that a one-tick birth/loss projection
into P065's frozen camera embedding is too weak: epoch zero stayed best and no
handoff-gap truth was recovered.  This variant changes the architecture rather
than tuning that consumed split.  It gives the already-existing anonymous
per-camera birth/loss count impulses their own tiny causal temporal branch and
adds only its two-lane residual to P065 exit logits.

The branch cannot see tracker ID values, correspondence, ReID, recognition,
association metadata, person geometry, or future observations.  Entry, P065,
decoder thresholds, prominence, and settlement remain unchanged.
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
V1_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-edge-exit-adapter-v1-result-20261106.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-pair-residual-v1-freeze-20261106.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-pair-residual-v1-result-20261106.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "lifecycle-pair-residual-v1-run-state-20261106.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "lifecycle-pair-residual-v1-selected-20261106.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "lifecycle-pair-residual-v1-branch-20261106.pt"
)

DEBUG_SEED = 2026126690
PROTOCOL = deepcopy(base.PROTOCOL)
PROTOCOL.update({
    "train_seed": 2026126601,
    "validation_seed": 2026126602,
    "independent_dev_seed": 2026126603,
    "model_seed": 2026126604,
    "lifecycle_hidden_dim": 16,
    "lifecycle_dilations": [1, 2, 4, 8],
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
        "kind": "passage_lifecycle_pair_residual_v1_run_state",
        "date": "2026-11-06",
        "stage": stage,
        "helper_sha256": sha256_file(Path(__file__)),
        **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
        **extra,
    })


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("lifecycle-pair residual requires directional P065")
    return model, metadata, digest


class LifecyclePairResidualDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 plus a zero-when-empty causal residual over lifecycle counts."""

    def __init__(self) -> None:
        super().__init__()
        hidden = int(PROTOCOL["lifecycle_hidden_dim"])
        self.lifecycle_input = nn.Conv1d(
            len(live.CAMERA_ROLES) * len(live.LIFECYCLE_EVENT_KINDS),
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
        self.lifecycle_head = nn.Conv1d(
            hidden,
            len(live.EVENT_LANES),
            kernel_size=1,
            bias=False,
        )
        nn.init.zeros_(self.lifecycle_head.weight)

    @staticmethod
    def _counts(
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if lifecycle_events is None:
            return reference.new_zeros(
                (
                    *reference.shape[:-3],
                    len(live.CAMERA_ROLES) * len(live.LIFECYCLE_EVENT_KINDS),
                )
            )
        if lifecycle_events.shape[-1] != live.LIFECYCLE_EVENT_DIM:
            raise ValueError(
                "lifecycle edge dim changed: "
                f"{lifecycle_events.shape[-1]} != {live.LIFECYCLE_EVENT_DIM}"
            )
        shaped = lifecycle_events.reshape(
            *lifecycle_events.shape[:-1],
            len(live.CAMERA_ROLES),
            len(live.LIFECYCLE_EVENT_KINDS),
            live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
        )
        return shaped[..., 0].flatten(start_dim=-2)

    def _residual(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        counts = self._counts(lifecycle_events, reference)
        value = F.relu(self.lifecycle_input(counts.transpose(1, 2)))
        for convolution, dilation in zip(
            self.lifecycle_temporal,
            PROTOCOL["lifecycle_dilations"],
            strict=True,
        ):
            current = convolution(F.pad(value, (2 * int(dilation), 0)))
            value = F.relu(value + current)
        return self.lifecycle_head(value).transpose(1, 2)

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        baseline = live.SceneCrossingDirectionalModel.forward(
            self,
            people,
            people_mask,
            camera_meta,
            lifecycle_events,
        )
        residual = self._residual(lifecycle_events, people)
        return torch.stack(
            (
                baseline[..., 0, :],
                baseline[..., 1, :] + residual,
            ),
            dim=-2,
        )


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = LifecyclePairResidualDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {
        "lifecycle_input.weight",
        "lifecycle_head.weight",
        *{
            f"lifecycle_temporal.{index}.weight"
            for index in range(len(PROTOCOL["lifecycle_dilations"]))
        },
    }
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected P065->lifecycle-pair load: missing={loaded.missing_keys} "
            f"unexpected={loaded.unexpected_keys}"
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in (
        *model.lifecycle_input.parameters(),
        *model.lifecycle_temporal.parameters(),
        *model.lifecycle_head.parameters(),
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
    broad_split = f"lifecycle-pair-residual-v1-{name}-broad"
    gap_split = f"lifecycle-pair-residual-v1-{name}-handoff-gap"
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
    if not torch.cuda.is_available():
        raise RuntimeError("lifecycle-pair smoke requires CUDA")
    device = torch.device("cuda")
    source, _metadata, _digest = _source_model()
    model = _candidate_model(source, DEBUG_SEED).to(device).eval()
    generator = torch.Generator().manual_seed(DEBUG_SEED + 1)
    people = torch.randn(
        2,
        48,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        live.PERSON_DIM,
        generator=generator,
    ).to(device)
    mask = (
        torch.rand(
            2,
            48,
            len(live.CAMERA_ROLES),
            live.MAX_PEOPLE,
            generator=generator,
        )
        > 0.35
    ).to(device)
    camera = torch.randn(
        2,
        48,
        len(live.CAMERA_ROLES),
        live.CAMERA_META_DIM,
        generator=generator,
    ).to(device)
    lifecycle = torch.zeros(2, 48, live.LIFECYCLE_EVENT_DIM, device=device)
    shaped = lifecycle.reshape(
        2,
        48,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        live.LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
    )
    shaped[:, 8, live.CAMERA_ROLES.index("inside"), live.LIFECYCLE_EVENT_KINDS.index("loss"), 0] = 0.125
    shaped[:, 22, live.CAMERA_ROLES.index("outside"), live.LIFECYCLE_EVENT_KINDS.index("birth"), 0] = 0.125

    baseline = source.to(device).eval()(people, mask, camera, lifecycle)
    initial = model(people, mask, camera, lifecycle)
    epoch0 = float((initial - baseline).abs().max().item())
    with torch.no_grad():
        model.lifecycle_head.weight.normal_(0.0, 0.1)
    active = model(people, mask, camera, lifecycle)
    exit_delta = float((active[..., 1, :] - baseline[..., 1, :]).abs().max().item())
    entry_error = float((active[..., 0, :] - baseline[..., 0, :]).abs().max().item())
    zero = torch.zeros_like(lifecycle)
    zero_error = float(
        (
            model(people, mask, camera, zero)
            - source(people, mask, camera, zero)
        ).abs().max().item()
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
    first = _candidate_model(_source_model()[0], DEBUG_SEED)
    torch.randn(1000)
    second = _candidate_model(_source_model()[0], DEBUG_SEED)
    deterministic = _trainable_digest(first) == _trainable_digest(second)
    trainable = [
        name for name, parameter in first.named_parameters() if parameter.requires_grad
    ]
    receptive_steps = 1 + 2 * sum(int(value) for value in PROTOCOL["lifecycle_dilations"])
    expected_names = [
        "lifecycle_input.weight",
        *[
            f"lifecycle_temporal.{index}.weight"
            for index in range(len(PROTOCOL["lifecycle_dilations"]))
        ],
        "lifecycle_head.weight",
    ]
    if (
        epoch0 > 1e-6
        or exit_delta <= 1e-5
        or entry_error > 1e-6
        or zero_error > 1e-6
        or future_error > 1e-6
        or not deterministic
        or trainable != expected_names
    ):
        raise RuntimeError(
            "lifecycle-pair smoke failed "
            f"epoch0={epoch0} exit_delta={exit_delta} entry={entry_error} "
            f"zero={zero_error} future={future_error} deterministic={deterministic} "
            f"trainable={trainable}"
        )
    return {
        "epoch0_max_abs_error_vs_P065": epoch0,
        "active_exit_max_abs_delta": exit_delta,
        "active_entry_max_abs_error_vs_P065": entry_error,
        "zero_lifecycle_max_abs_error_vs_P065": zero_error,
        "future_causality_max_abs_error": future_error,
        "same_seed_trainable_digest_equal_after_rng_consumption": deterministic,
        "trainable_parameter_names": trainable,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in first.parameters()
            if parameter.requires_grad
        ),
        "receptive_field_steps": receptive_steps,
        "receptive_field_ms_at_20hz": 50.0 * receptive_steps,
        "learned_lifecycle_features": [
            "inside_birth_count",
            "inside_loss_count",
            "outside_birth_count",
            "outside_loss_count",
        ],
        "identity_values_used": False,
    }


def _v1_evidence() -> dict[str, Any]:
    if not V1_RESULT.is_file():
        raise FileNotFoundError("lifecycle-pair residual requires completed linear adapter evidence")
    result = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    if result.get("decision") != "reject_before_independent_dev":
        raise RuntimeError("linear lifecycle adapter decision changed")
    if int(result.get("selected_epoch", -1)) != 0:
        raise RuntimeError("linear lifecycle adapter no longer selected epoch zero")
    gate = result.get("validation_gate") or {}
    if int(gate.get("handoff_tp_gain", -1)) != 0:
        raise RuntimeError("linear lifecycle adapter handoff gain changed")
    if result.get("reviewed_real_used") is not False:
        raise RuntimeError("linear lifecycle adapter unexpectedly used reviewed real")
    return result


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("lifecycle-pair artifacts already exist")
    base._confirmation_evidence()
    _v1_evidence()
    _source, metadata, digest = _source_model()
    smoke = _technical_smoke()
    payload = {
        "schema_version": 1,
        "kind": "passage_lifecycle_pair_residual_v1_freeze",
        "date": "2026-11-06",
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can a direct causal temporal residual over existing anonymous birth/loss count "
            "impulses recover confirmed handoff-gap exits without changing broad P065 safety?"
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "validation_gate": VALIDATION_GATE,
        "independent_dev_acceptance": ACCEPTANCE,
        "architecture": (
            "Freeze every P065 parameter. Flatten the existing per-camera birth/loss count "
            "impulses to four channels, pass them through a bias-free 4->16 projection and "
            "four causal residual convolutions with dilations 1/2/4/8, then a zero-initialized "
            "16->2 head. Add those two residual logits only to P065 exit lanes. Entry, P065 "
            "people features, decoder thresholds, peak prominence and settlement are exact."
        ),
        "why_new_architecture": (
            "The consumed linear-injection V1 selected epoch zero and recovered zero handoff "
            "truths. Its sparse lifecycle impulses were forced through P065 temporal filters "
            "trained for people embeddings. This challenger instead learns the inside-loss to "
            "outside-birth timing relation directly; it does not tune V1's projection, loss, "
            "thresholds, gaps, or consumed seeds."
        ),
        "causality": (
            "All temporal convolutions use left-only padding. The 31-step / 1550 ms receptive "
            "field covers both independently confirmed 600 ms and 1200 ms handoff gaps without "
            "future observations. Bias-free layers make the residual exactly zero when no "
            "lifecycle edge is present."
        ),
        "identity_policy": (
            "Only anonymous count impulses by camera role and lifecycle kind enter the learned "
            "branch. Tracker ID values, association metadata, route identity, actor identity, "
            "recognition identity, ReID and cross-camera correspondence are excluded."
        ),
        "supervision_contract": (
            "Reuse the frozen V1 selective-supervision policy on fresh synthetic seeds: only "
            "observable P065-missed exit windows in target families are free, target negatives "
            "are no-increase, and unrelated worlds are source-preservation-only."
        ),
        "selection_contract": (
            "Reuse V1's frozen safety-first validation and independent-dev gates on fresh seeds. "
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
        "linear_adapter_result": {
            "path": str(V1_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(V1_RESULT),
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
    _v1_evidence()
    if frozen.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("lifecycle-pair helper changed after freeze")
    if frozen.get("owner_sources") != base._source_hashes():
        raise RuntimeError("Passage owner sources changed after lifecycle-pair freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after lifecycle-pair freeze")
    if frozen.get("linear_adapter_result", {}).get("sha256") != sha256_file(V1_RESULT):
        raise RuntimeError("linear lifecycle adapter result changed after freeze")
    if frozen.get("base_helper", {}).get("sha256") != sha256_file(Path(base.__file__).resolve()):
        raise RuntimeError("linear lifecycle base helper changed after freeze")
    return frozen


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("lifecycle-pair fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("lifecycle-pair selection requires CUDA")
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="lifecycle-pair-residual-v1"):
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
            "kind": "passage_lifecycle_pair_residual_v1_result",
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
        lifecycle_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if name.startswith("lifecycle_")
        }
        torch.save({
            "kind": "lifecycle_pair_residual_v1_selected_state",
            "source_p065_sha256": digest,
            "protocol": PROTOCOL,
            "selected_epoch": int(selected_epoch),
            "selected_validation_runtime_key": selected_key,
            "state_dict": lifecycle_state,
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
                "kind": "lifecycle_pair_residual_v1_branch",
                "source_p065_sha256": digest,
                "protocol": PROTOCOL,
                "selected_epoch": int(selected_epoch),
                "selected_state_sha256": selected_sha,
                "state_dict": lifecycle_state,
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
