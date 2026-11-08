"""Consumed-data information probe for soft anonymous relation ownership.

The auxiliary relation event path proved that synthetic same-actor supervision
learns a strong anonymous cross-camera relation, but global mean/max pooling
failed independent dev by adding duplicate debt in close multiplicity.  This
probe changes only that pooling step.

The pair encoder and scalar pair head are trained with synthetic actor labels.
At runtime, actor labels are absent.  Anonymous pair logits form a continuous
soft mutual-assignment weight: sigmoid(logit) times the row and column softmax
preference.  The frame receives a weighted relation mean plus two scalars:
soft matched mass and peak confidence.  There is no threshold, hard matcher,
identity input, or new settlement rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import route_labels
from pipeline.passage.experiment.auxiliary_relation_event_path import run as parent
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-soft-ownership-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-soft-ownership-information-v1-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-soft-ownership-information-v1-run-state-20261108.json"
)
INFORMATION_RESULT = parent.RESULT
FRESH_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-event-path-fresh-v1-result-20261108.json"
)


PROTOCOL = {
    "train_seed": 2026113801,
    "dev_seed": 2026113802,
    "model_seed": 2026132501,
    "train_scale": float(parent.PROTOCOL["train_scale"]),
    "dev_scale": float(parent.PROTOCOL["dev_scale"]),
    "train_counts": dict(parent.PROTOCOL["train_counts"]),
    "dev_counts": dict(parent.PROTOCOL["dev_counts"]),
    "source_fps": list(parent.PROTOCOL["source_fps"]),
    "dataset_workers": int(parent.PROTOCOL["dataset_workers"]),
    "pair_epochs": int(parent.PROTOCOL["pair_epochs"]),
    "pair_batch_size": int(parent.PROTOCOL["pair_batch_size"]),
    "pair_learning_rate": float(parent.PROTOCOL["pair_learning_rate"]),
    "pair_weight_decay": float(parent.PROTOCOL["pair_weight_decay"]),
    "pair_auc_min": 0.95,
    "pair_positive_min": int(parent.PROTOCOL["pair_positive_min"]),
    "pair_negative_min": int(parent.PROTOCOL["pair_negative_min"]),
    "event_epochs": int(parent.PROTOCOL["event_epochs"]),
    "event_batch_size": int(parent.PROTOCOL["event_batch_size"]),
    "event_learning_rate": float(parent.PROTOCOL["event_learning_rate"]),
    "event_source_preservation_weight": float(
        parent.PROTOCOL["event_source_preservation_weight"]
    ),
    "event_error_reduction_min": 2,
    "event_fp_reduction_min": 1,
}

PROTECTED_FAMILIES = tuple(parent.PROTECTED_FAMILIES)


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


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
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_auxiliary_relation_soft_ownership_information_v1_run_state",
            "date": DATE,
            "stage": stage,
            "helper_sha256": _portable_sha256(Path(__file__)),
            **extra,
        },
    )


class SoftOwnershipDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 plus a frozen auxiliary relation and soft mutual ownership pool."""

    POOL_DIM = int(parent.PROTOCOL["relation_dim"]) + 2

    def __init__(self) -> None:
        super().__init__()
        self.relation_pair_encoder = parent.PairEncoder()
        self.relation_pair_head = nn.Linear(int(parent.PROTOCOL["relation_dim"]), 1)
        self.relation_projection = nn.Linear(self.POOL_DIM, live.JOINT_DIM, bias=False)
        nn.init.zeros_(self.relation_projection.weight)

    @staticmethod
    def _pair_features(
        encoded: torch.Tensor, people_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return parent.AuxiliaryRelationDirectionalModel._pair_features(
            encoded, people_mask
        )

    def _relation_pool(
        self, encoded: torch.Tensor, people_mask: torch.Tensor
    ) -> torch.Tensor:
        pair_features, valid = self._pair_features(encoded, people_mask)
        relation = self.relation_pair_encoder(pair_features)
        logits = self.relation_pair_head(relation).squeeze(-1)
        masked_logits = logits.masked_fill(~valid, -1e4)
        confidence = torch.sigmoid(logits) * valid.to(logits.dtype)
        row_preference = torch.softmax(masked_logits, dim=-1) * valid.to(logits.dtype)
        col_preference = torch.softmax(masked_logits, dim=-2) * valid.to(logits.dtype)
        mutual = confidence * row_preference * col_preference
        mass = mutual.sum(dim=(-2, -1))
        weighted = (relation * mutual.unsqueeze(-1)).sum(dim=(-3, -2))
        mean = weighted / mass.clamp(min=1e-6).unsqueeze(-1)
        mean = torch.where(mass.unsqueeze(-1) > 0, mean, torch.zeros_like(mean))
        peak = confidence.amax(dim=(-2, -1))
        return torch.cat((mean, mass.unsqueeze(-1), peak.unsqueeze(-1)), dim=-1)

    def _exit_hidden_with_relation(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.exit_expert.person(people)
        frame = self.exit_expert._pool_frame(encoded, people_mask, camera_meta)
        frame = frame + self.relation_projection(
            self._relation_pool(encoded, people_mask)
        )
        hidden = frame.transpose(1, 2)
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
            self, people, entry_mask, camera_meta, lifecycle_events
        )
        hidden = self._exit_hidden_with_relation(people, people_mask, camera_meta)
        exit_logits = self.exit_expert.head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )
        return torch.stack((entry[..., 0, :], exit_logits[..., 1, :]), dim=-2)


def _candidate_model(
    source: live.SceneCrossingDirectionalModel,
    pair_encoder_state: Mapping[str, torch.Tensor],
    pair_head_state: Mapping[str, torch.Tensor],
) -> SoftOwnershipDirectionalModel:
    model = SoftOwnershipDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {
        *{
            f"relation_pair_encoder.{key}"
            for key in model.relation_pair_encoder.state_dict()
        },
        *{f"relation_pair_head.{key}" for key in model.relation_pair_head.state_dict()},
        "relation_projection.weight",
    }
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(f"unexpected soft ownership load result: {loaded}")
    model.relation_pair_encoder.load_state_dict(pair_encoder_state)
    model.relation_pair_head.load_state_dict(pair_head_state)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.relation_projection.weight.requires_grad_(True)
    return model


@torch.inference_mode()
def _technical_smoke() -> dict[str, Any]:
    torch.manual_seed(2026132590)
    source, _metadata, digest = parent._source_model()
    template = SoftOwnershipDirectionalModel()
    candidate = _candidate_model(
        source,
        template.relation_pair_encoder.state_dict(),
        template.relation_pair_head.state_dict(),
    ).eval()
    generator = torch.Generator().manual_seed(2026132590)
    people = torch.randn(
        2,
        12,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        live.PERSON_DIM,
        generator=generator,
    )
    mask = torch.rand(
        2,
        12,
        len(live.CAMERA_ROLES),
        live.MAX_PEOPLE,
        generator=generator,
    ) > 0.5
    camera = torch.randn(
        2,
        12,
        len(live.CAMERA_ROLES),
        live.CAMERA_META_DIM,
        generator=generator,
    )
    mask[0, :, live.CAMERA_ROLES.index("inside")] = False
    source_logits = source(people, mask, camera, None)
    candidate_logits = candidate(people, mask, camera, None)
    parity = float((source_logits - candidate_logits).abs().max().item())
    pool = candidate._relation_pool(candidate.exit_expert.person(people), mask)
    no_pair_pool = pool[0]
    trainable = [
        name for name, parameter in candidate.named_parameters() if parameter.requires_grad
    ]
    if parity > 1e-6:
        raise RuntimeError(f"soft ownership zero-adapter parity failed: {parity}")
    if not torch.isfinite(pool).all():
        raise RuntimeError("soft ownership pool produced non-finite values")
    if float(no_pair_pool.abs().max().item()) > 1e-7:
        raise RuntimeError("soft ownership no-pair pool is not zero")
    return {
        "source_p065_sha256": digest,
        "zero_adapter_max_abs_logit_error": parity,
        "no_pair_pool_max_abs": float(no_pair_pool.abs().max().item()),
        "pool_dim": int(SoftOwnershipDirectionalModel.POOL_DIM),
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in candidate.parameters()
            if parameter.requires_grad
        ),
        "trainable_parameter_names": trainable,
        "identity_values_used": False,
    }


def _pair_auc(
    encoder: parent.PairEncoder,
    head: nn.Linear,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: torch.device,
) -> float:
    encoder = encoder.to(device).eval()
    head = head.to(device).eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(features), 4096):
            scores.append(
                torch.sigmoid(
                    head(encoder(features[start : start + 4096].to(device))).squeeze(-1)
                ).cpu()
            )
    value = parent._auc(labels, torch.cat(scores))
    encoder.cpu()
    head.cpu()
    return value


def _train_pair_encoder(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    dev_features: torch.Tensor,
    dev_labels: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[parent.PairEncoder, nn.Linear, dict[str, Any]]:
    positive = int(train_labels.sum().item())
    negative = len(train_labels) - positive
    if positive < int(PROTOCOL["pair_positive_min"]):
        raise RuntimeError(f"soft ownership pair positives too small: {positive}")
    if negative < int(PROTOCOL["pair_negative_min"]):
        raise RuntimeError(f"soft ownership pair negatives too small: {negative}")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    encoder = parent.PairEncoder().to(device)
    head = nn.Linear(int(parent.PROTOCOL["relation_dim"]), 1).to(device)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(PROTOCOL["pair_learning_rate"]),
        weight_decay=float(PROTOCOL["pair_weight_decay"]),
    )
    pos_weight = torch.tensor([negative / positive], device=device)
    loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=int(PROTOCOL["pair_batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(PROTOCOL["model_seed"])),
        pin_memory=True,
    )
    best = None
    best_loss = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(PROTOCOL["pair_epochs"]) + 1):
        encoder.train()
        head.train()
        total = 0.0
        count = 0
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = head(encoder(features)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=pos_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()
            total += float(loss.item()) * len(labels)
            count += len(labels)
        encoder.eval()
        head.eval()
        with torch.inference_mode():
            dev_logits = []
            for start in range(0, len(dev_features), 4096):
                dev_logits.append(
                    head(encoder(dev_features[start : start + 4096].to(device)))
                    .squeeze(-1)
                    .cpu()
                )
            logits_tensor = torch.cat(dev_logits)
            dev_pos_weight = torch.tensor(
                [
                    max(1, int((dev_labels <= 0.5).sum()))
                    / max(1, int((dev_labels > 0.5).sum()))
                ]
            )
            dev_loss = float(
                F.binary_cross_entropy_with_logits(
                    logits_tensor, dev_labels, pos_weight=dev_pos_weight
                ).item()
            )
            dev_auc = parent._auc(dev_labels, torch.sigmoid(logits_tensor))
        row = {
            "epoch": epoch,
            "train_loss": total / max(1, count),
            "dev_loss": dev_loss,
            "dev_auc": dev_auc,
        }
        history.append(row)
        print(json.dumps({"phase": "soft_ownership_pair_train", **row}), flush=True)
        if dev_loss < best_loss - 1e-12:
            best_loss = dev_loss
            best = {
                "epoch": epoch,
                "encoder": {
                    name: value.detach().cpu().clone()
                    for name, value in encoder.state_dict().items()
                },
                "head": {
                    name: value.detach().cpu().clone()
                    for name, value in head.state_dict().items()
                },
            }
    if best is None:
        raise RuntimeError("soft ownership pair encoder selected no epoch")
    encoder.load_state_dict(best["encoder"])
    head.load_state_dict(best["head"])
    dev_auc = _pair_auc(encoder, head, dev_features, dev_labels, device=device)
    return encoder.cpu(), head.cpu(), {
        "selected_epoch": int(best["epoch"]),
        "selected_dev_loss": best_loss,
        "dev_auc": dev_auc,
        "history": history,
    }


def _family_errors(metrics: Mapping[str, Any], family: str) -> int:
    row = metrics["by_family"].get(family, {"fp": 0, "fn": 0})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _event_gate(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, Any]:
    base = baseline["confusion"]
    cand = candidate["confusion"]
    error_reduction = (int(base["fp"]) + int(base["fn"])) - (
        int(cand["fp"]) + int(cand["fn"])
    )
    fp_reduction = int(base["fp"]) - int(cand["fp"])
    checks = {
        "tp": int(cand["tp"]) >= int(base["tp"]),
        "fp": int(cand["fp"]) <= int(base["fp"]),
        "fp_reduction": fp_reduction >= int(PROTOCOL["event_fp_reduction_min"]),
        "duplicates": int(candidate["duplicates"]) <= int(baseline["duplicates"]),
        "wrong_direction": int(candidate["wrong_direction"])
        <= int(baseline["wrong_direction"]),
        "error_reduction": error_reduction
        >= int(PROTOCOL["event_error_reduction_min"]),
    }
    for family in PROTECTED_FAMILIES:
        checks[f"family_{family}"] = _family_errors(candidate, family) <= _family_errors(
            baseline, family
        )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "error_reduction": error_reduction,
        "fp_reduction": fp_reduction,
        "tp_gain": int(cand["tp"]) - int(base["tp"]),
        "fp_delta": int(cand["fp"]) - int(base["fp"]),
        "duplicate_delta": int(candidate["duplicates"]) - int(baseline["duplicates"]),
        "wrong_direction_delta": int(candidate["wrong_direction"])
        - int(baseline["wrong_direction"]),
    }


def _selection_key_fn(
    dev_examples: Sequence[training.SceneCrossingExample],
    baseline: Mapping[str, Any],
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
    device: torch.device,
):
    base = baseline["confusion"]

    def key(model) -> tuple[float, ...]:
        metrics = training.evaluate(
            model,
            dev_examples,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        cand = metrics["confusion"]
        safety = (
            max(0, int(cand["fp"]) - int(base["fp"])),
            max(0, int(metrics["duplicates"]) - int(baseline["duplicates"])),
            max(0, int(metrics["wrong_direction"]) - int(baseline["wrong_direction"])),
            max(0, int(base["tp"]) - int(cand["tp"])),
        )
        family_excess = [
            max(0, _family_errors(metrics, family) - _family_errors(baseline, family))
            for family in PROTECTED_FAMILIES
        ]
        return (
            float(max(safety)),
            float(sum(safety)),
            float(max(family_excess, default=0)),
            float(sum(family_excess)),
            float(int(cand["fp"]) + int(cand["fn"])),
            float(int(cand["fp"])),
            float(-int(cand["tp"])),
            float(metrics["duplicates"]),
            float(metrics["wrong_direction"]),
        )

    return key


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("soft ownership protocol changed after freeze")
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("soft ownership helper changed after freeze")
    if frozen.get("parent_helper_sha256") != _portable_sha256(Path(parent.__file__)):
        raise RuntimeError("parent relation helper changed after freeze")
    if frozen.get("route_labels_sha256") != _portable_sha256(Path(route_labels.__file__)):
        raise RuntimeError("route-label sidecar changed after freeze")
    if frozen.get("information_result_sha256") != sha256_file(INFORMATION_RESULT):
        raise RuntimeError("relation information result changed after freeze")
    if frozen.get("fresh_rejection_sha256") != sha256_file(FRESH_REJECTION):
        raise RuntimeError("relation fresh rejection changed after freeze")
    if frozen.get("source_p065_sha256") != sha256_file(parent.SOURCE):
        raise RuntimeError("P065 changed after soft ownership freeze")
    return frozen


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("soft ownership information artifacts already exist")
    information = json.loads(INFORMATION_RESULT.read_text(encoding="utf-8"))
    fresh = json.loads(FRESH_REJECTION.read_text(encoding="utf-8"))
    if information.get("decision") != "supports_fresh_auxiliary_relation_event_path_trial":
        raise RuntimeError("parent information result changed")
    if fresh.get("decision") != "rejected_on_independent_dev":
        raise RuntimeError("fresh relation rejection changed")
    payload = {
        "schema_version": 1,
        "kind": "passage_auxiliary_relation_soft_ownership_information_v1_freeze",
        "date": DATE,
        "status": "frozen_before_consumed_synthetic_information_probe",
        "question": (
            "Can the already-learnable anonymous relation become event-safe when pooling preserves "
            "soft one-to-one preference and matched multiplicity instead of global mean/max?"
        ),
        "architecture": {
            "pair_encoder": "same 128->64->32 auxiliary-supervised encoder",
            "pair_head": "same scalar auxiliary same-actor head, retained at runtime but frozen",
            "soft_weight": (
                "sigmoid(pair_logit) * row_softmax(pair_logit) * column_softmax(pair_logit); "
                "invalid pairs masked; no threshold or hard assignment"
            ),
            "pool": (
                "32-D soft-weighted relation mean + scalar mutual matched mass + scalar peak pair confidence"
            ),
            "event_adapter": "zero-initialized Linear(34,96,bias=False); only event-trainable parameters",
            "p065": "entry, person encoder, temporal stack, heads, decoder, thresholds, support and settlement frozen",
        },
        "protocol": PROTOCOL,
        "protected_families": list(PROTECTED_FAMILIES),
        "acceptance": (
            "Pair dev AUC >= 0.95; selected event epoch > 0; FP+FN drops by >=2; FP drops by >=1; "
            "TP nondecreasing; duplicates and wrong-direction nonincreasing; protected-family FP+FN nonincreasing."
        ),
        "selection": (
            "Consumed dev only. Epoch zero eligible. Safety-first lexicographic event selection; among safe epochs "
            "prefer lower FP+FN, then lower FP. No threshold, temperature, top-k, or assignment tuning."
        ),
        "data_policy": {
            "synthetic_only": True,
            "reuse_consumed_relation_train_dev_worlds": True,
            "fresh_seed_opened": False,
            "independent_dev_used_for_parameter_selection": False,
            "reviewed_real_used": False,
        },
        "failure_motivation": (
            "The exact current-frame mean/max relation branch passed fresh validation but added one FP and two "
            "duplicates on independent dev, with local multiplicity regression. Independent dev motivates the "
            "distinct multiplicity-preserving representation only; it is not used to select any numeric parameter."
        ),
        "technical_smoke": _technical_smoke(),
        "information_result_sha256": sha256_file(INFORMATION_RESULT),
        "fresh_rejection_sha256": sha256_file(FRESH_REJECTION),
        "source_p065_sha256": sha256_file(parent.SOURCE),
        "parent_helper_sha256": _portable_sha256(Path(parent.__file__)),
        "route_labels_sha256": _portable_sha256(Path(route_labels.__file__)),
        "helper_sha256": _portable_sha256(Path(__file__)),
        "production_action": "none_P065_retained",
    }
    _write_json(FREEZE, payload)
    return payload


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE)):
        raise RuntimeError("soft ownership information run artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("soft ownership information probe requires CUDA")
    configure_development_environment()
    lower_current_process_priority()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(int(PROTOCOL["model_seed"]))
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")

    with exclusive_heavy_job(ROOT, action="auxiliary-relation-soft-ownership-information-v1"):
        _write_state("building_consumed_train_dev")
        train_rows = route_labels.build_routed_examples(
            "auxiliary-relation-consumed-train",
            seed=int(PROTOCOL["train_seed"]),
            scale=float(PROTOCOL["train_scale"]),
            counts=PROTOCOL["train_counts"],
            source_fps=PROTOCOL["source_fps"],
            workers=int(PROTOCOL["dataset_workers"]),
        )
        dev_rows = route_labels.build_routed_examples(
            "auxiliary-relation-consumed-dev",
            seed=int(PROTOCOL["dev_seed"]),
            scale=float(PROTOCOL["dev_scale"]),
            counts=PROTOCOL["dev_counts"],
            source_fps=PROTOCOL["source_fps"],
            workers=int(PROTOCOL["dataset_workers"]),
        )
        _require_freeze()
        source, metadata, digest = parent._source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write_state(
            "building_auxiliary_pairs",
            train_worlds=len(train_rows),
            dev_worlds=len(dev_rows),
        )
        train_features, train_labels, train_population = parent._pair_dataset(
            source, train_rows, device=device
        )
        dev_features, dev_labels, dev_population = parent._pair_dataset(
            source, dev_rows, device=device
        )
        _write_state(
            "training_auxiliary_pair_encoder",
            train_pair_population=train_population,
            dev_pair_population=dev_population,
        )
        pair_encoder, pair_head, pair_metrics = _train_pair_encoder(
            train_features,
            train_labels,
            dev_features,
            dev_labels,
            device=device,
        )
        del train_features, train_labels, dev_features, dev_labels
        torch.cuda.empty_cache()
        if pair_metrics["dev_auc"] < float(PROTOCOL["pair_auc_min"]):
            result = {
                "schema_version": 1,
                "kind": "passage_auxiliary_relation_soft_ownership_information_v1_result",
                "date": DATE,
                "decision": "close_before_event_adapter",
                "reason": "soft ownership pair representation missed frozen AUC gate",
                "pair_metrics": pair_metrics,
                "train_pair_population": train_population,
                "dev_pair_population": dev_population,
                "event_adapter_trained": False,
                "production_action": "none_P065_retained",
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        train_examples = [row.example for row in train_rows]
        dev_examples = [row.example for row in dev_rows]
        baseline = training.evaluate(
            source.to(device),
            dev_examples,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        source.cpu()
        candidate = _candidate_model(
            source, pair_encoder.state_dict(), pair_head.state_dict()
        )
        with torch.inference_mode():
            parity_examples = dev_examples[: min(8, len(dev_examples))]
            source_logits = training._logits_for_examples(
                source, parity_examples, device=torch.device("cpu")
            )
            candidate_logits = training._logits_for_examples(
                candidate, parity_examples, device=torch.device("cpu")
            )
            parity_error = max(
                float((left - right).abs().max().item())
                for left, right in zip(source_logits, candidate_logits, strict=True)
            )
        if parity_error > 1e-6:
            raise RuntimeError(f"zero soft ownership adapter changed P065 logits: {parity_error}")
        _write_state(
            "training_event_adapter",
            pair_metrics=pair_metrics,
            initial_parity_max_abs_logit_error=parity_error,
            baseline=parent._compact(baseline),
        )
        candidate, epoch, loss, history = training.train_model(
            train_examples,
            dev_examples,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["event_epochs"]),
            batch_size=int(PROTOCOL["event_batch_size"]),
            learning_rate=float(PROTOCOL["event_learning_rate"]),
            device=device,
            initial_model=candidate,
            source_preservation_weight=float(PROTOCOL["event_source_preservation_weight"]),
            selection_key_fn=_selection_key_fn(
                dev_examples,
                baseline,
                thresholds=thresholds,
                prominence=prominence,
                device=device,
            ),
        )
        candidate_metrics = training.evaluate(
            candidate,
            dev_examples,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        gate = _event_gate(baseline, candidate_metrics)
        supports = int(epoch) > 0 and gate["pass"]
        result = {
            "schema_version": 1,
            "kind": "passage_auxiliary_relation_soft_ownership_information_v1_result",
            "date": DATE,
            "decision": (
                "supports_fresh_soft_ownership_trial"
                if supports
                else "close_soft_ownership_relation_direction"
            ),
            "source_p065_sha256": digest,
            "train_worlds": len(train_rows),
            "dev_worlds": len(dev_rows),
            "train_pair_population": train_population,
            "dev_pair_population": dev_population,
            "pair_metrics": pair_metrics,
            "initial_parity_max_abs_logit_error": parity_error,
            "selected_event_epoch": int(epoch),
            "selected_event_dev_loss": float(loss),
            "event_history": history,
            "baseline": parent._compact(baseline),
            "candidate": parent._compact(candidate_metrics),
            "event_gate": gate,
            "data_policy": {
                "synthetic_only": True,
                "consumed_train_dev_seeds": [
                    int(PROTOCOL["train_seed"]),
                    int(PROTOCOL["dev_seed"]),
                ],
                "fresh_seed_opened": False,
                "reviewed_real_used": False,
            },
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze fresh train/validation/independent-dev seeds before new generation."
                if supports
                else "Close this soft ownership pool; choose a distinct relation/ownership representation."
            ),
            "helper_sha256": _portable_sha256(Path(__file__)),
            "route_labels_sha256": _portable_sha256(Path(route_labels.__file__)),
        }
        _write_json(RESULT, result)
        _write_state("completed", decision=result["decision"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(
        json.dumps(
            {
                "decision": payload.get("decision"),
                "pair_metrics": payload.get("pair_metrics"),
                "selected_event_epoch": payload.get("selected_event_epoch"),
                "event_gate": payload.get("event_gate"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
