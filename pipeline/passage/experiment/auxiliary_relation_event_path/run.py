"""Consumed-data probe for auxiliary-supervised anonymous relation features.

The old relation-temporal branch injected anonymous inside/outside pair features
into P065 but trained those features only through event loss. It regressed.
Separately, synthetic same-actor supervision learned useful correspondence
structure but was too unsafe as a hard post-hoc matcher.

This probe combines those lessons with fewer runtime decisions: synthetic actor
identity supervises a small pair encoder only during training. The encoder is
then frozen and its anonymous current-frame pair states are mean/max pooled and
fed through one zero-initialized projection into the frozen P065 exit frame
representation. Runtime inputs contain no actor identity or cross-camera IDs.

Only already-consumed synthetic train/dev seeds are used here. A safe event
improvement can justify a separately frozen fresh-seed trial; otherwise this
direction closes before fresh evidence.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import route_labels
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-event-path-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-event-path-information-v1-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "auxiliary-relation-event-path-information-v1-run-state-20261108.json"
)
PAIR_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "transfer-pair-confidence-information-result-20261104.json"
)
RELATION_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "relation-temporal-smoke-rejection-20261103.json"
)
SETTLEMENT_CLOSEOUT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "overflow-episode-ownership-indistinguishability-v1-result-20261108.json"
)


PROTOCOL = {
    # Reuse the already-consumed transfer-pair train/dev seeds and population.
    "train_seed": 2026113801,
    "dev_seed": 2026113802,
    "model_seed": 2026132301,
    "train_scale": 0.001,
    "dev_scale": 0.001,
    "train_counts": {
        "multi_crossing": 64,
        "continuous_stream": 24,
        "local_multiplicity": 128,
        "handoff_robustness": 16,
        "dense_crowd": 96,
        "tangential_edge_transfer": 32,
    },
    "dev_counts": {
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 64,
        "handoff_robustness": 8,
        "dense_crowd": 48,
        "tangential_edge_transfer": 24,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "dataset_workers": 2,
    "pair_hidden": 64,
    "relation_dim": 32,
    "pair_epochs": 8,
    "pair_batch_size": 1024,
    "pair_learning_rate": 3e-4,
    "pair_weight_decay": 1e-4,
    "pair_dev_auc_min": 0.80,
    "pair_positive_min": 100,
    "pair_negative_min": 100,
    "event_epochs": 10,
    "event_batch_size": 16,
    "event_learning_rate": 3e-4,
    "event_source_preservation_weight": 2.0,
    "event_error_reduction_min": 2,
}

PROTECTED_FAMILIES = (
    "dense_crowd",
    "handoff_robustness",
    "local_multiplicity",
    "multi_crossing",
    "tangential_edge_transfer",
)


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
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
            "kind": "passage_auxiliary_relation_event_path_information_v1_run_state",
            "date": "2026-11-08",
            "stage": stage,
            "helper_sha256": _portable_sha256(Path(__file__)),
            **extra,
        },
    )


class PairEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM * 4, int(PROTOCOL["pair_hidden"])),
            nn.ReLU(),
            nn.Linear(int(PROTOCOL["pair_hidden"]), int(PROTOCOL["relation_dim"])),
            nn.ReLU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class AuxiliaryRelationDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 plus a frozen actor-supervised anonymous pair representation."""

    def __init__(self) -> None:
        super().__init__()
        self.relation_pair_encoder = PairEncoder()
        self.relation_projection = nn.Linear(
            int(PROTOCOL["relation_dim"]) * 2,
            live.JOINT_DIM,
            bias=False,
        )
        nn.init.zeros_(self.relation_projection.weight)

    @staticmethod
    def _pair_features(
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inside = live.CAMERA_ROLES.index("inside")
        outside = live.CAMERA_ROLES.index("outside")
        source = encoded[..., inside, :, :]
        destination = encoded[..., outside, :, :]
        left = source.unsqueeze(-2).expand(
            *source.shape[:-2], live.MAX_PEOPLE, live.MAX_PEOPLE, live.PERSON_EMBED_DIM
        )
        right = destination.unsqueeze(-3).expand_as(left)
        features = torch.cat((left, right, (left - right).abs(), left * right), dim=-1)
        valid = people_mask[..., inside, :].unsqueeze(-1) & people_mask[
            ..., outside, :
        ].unsqueeze(-2)
        return features, valid

    def _relation_pool(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
    ) -> torch.Tensor:
        pair_features, valid = self._pair_features(encoded, people_mask)
        relation = self.relation_pair_encoder(pair_features)
        mask = valid.unsqueeze(-1)
        count = valid.sum(dim=(-2, -1), keepdim=False).clamp(min=1).to(relation.dtype)
        summed = (relation * mask).sum(dim=(-3, -2))
        mean = summed / count.unsqueeze(-1)
        maximum = relation.masked_fill(~mask, -1e4).amax(dim=(-3, -2))
        maximum = torch.where(
            valid.any(dim=(-2, -1)).unsqueeze(-1),
            maximum,
            torch.zeros_like(maximum),
        )
        return torch.cat((mean, maximum), dim=-1)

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
        exit_hidden = self._exit_hidden_with_relation(people, people_mask, camera_meta)
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            *exit_hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )
        return torch.stack((entry[..., 0, :], exit_logits[..., 1, :]), dim=-2)


def _source_model() -> tuple[live.SceneCrossingDirectionalModel, dict[str, Any], str]:
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 is not a directional model")
    return model.cpu().eval(), metadata, digest


def _candidate_model(
    source: live.SceneCrossingDirectionalModel,
    pair_state: Mapping[str, torch.Tensor] | None = None,
) -> AuxiliaryRelationDirectionalModel:
    model = AuxiliaryRelationDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    missing = set(loaded.missing_keys)
    expected = {
        *{f"relation_pair_encoder.{key}" for key in model.relation_pair_encoder.state_dict()},
        "relation_projection.weight",
    }
    if missing != expected or loaded.unexpected_keys:
        raise RuntimeError(f"unexpected auxiliary relation load result: {loaded}")
    if pair_state is not None:
        model.relation_pair_encoder.load_state_dict(pair_state)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.relation_projection.weight.requires_grad_(True)
    return model


@torch.inference_mode()
def _pair_dataset(
    source: live.SceneCrossingDirectionalModel,
    rows: Sequence[route_labels.RoutedExample],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    features_out: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
    by_family: dict[str, dict[str, int]] = {}
    encoder = source.exit_expert.person.to(device).eval()
    inside = live.CAMERA_ROLES.index("inside")
    outside = live.CAMERA_ROLES.index("outside")
    for index, routed in enumerate(rows):
        example = routed.example
        encoded = encoder(example.people.to(device)).cpu()
        labels = routed.route_actor_labels
        valid_people = example.people_mask
        family_stats = by_family.setdefault(
            str(example.family), {"pairs": 0, "positive": 0, "negative": 0}
        )
        for tick in range(len(example.timestamps_ms)):
            inside_people = (
                valid_people[tick, inside]
                & (labels[tick, inside] >= 0)
            ).nonzero(as_tuple=False).flatten()
            outside_people = (
                valid_people[tick, outside]
                & (labels[tick, outside] >= 0)
            ).nonzero(as_tuple=False).flatten()
            if not len(inside_people) or not len(outside_people):
                continue
            left = encoded[tick, inside, inside_people]
            right = encoded[tick, outside, outside_people]
            left_grid = left[:, None, :].expand(-1, len(outside_people), -1)
            right_grid = right[None, :, :].expand(len(inside_people), -1, -1)
            pair_features = torch.cat(
                (
                    left_grid,
                    right_grid,
                    (left_grid - right_grid).abs(),
                    left_grid * right_grid,
                ),
                dim=-1,
            ).reshape(-1, live.PERSON_EMBED_DIM * 4)
            left_labels = labels[tick, inside, inside_people]
            right_labels = labels[tick, outside, outside_people]
            pair_labels = (
                left_labels[:, None] == right_labels[None, :]
            ).reshape(-1).to(torch.float32)
            features_out.append(pair_features)
            labels_out.append(pair_labels)
            positive = int(pair_labels.sum().item())
            family_stats["pairs"] += len(pair_labels)
            family_stats["positive"] += positive
            family_stats["negative"] += len(pair_labels) - positive
        if (index + 1) % 64 == 0 or index + 1 == len(rows):
            print(
                json.dumps(
                    {
                        "phase": "aux_pair_features",
                        "completed": index + 1,
                        "total": len(rows),
                    }
                ),
                flush=True,
            )
    if not features_out:
        raise RuntimeError("auxiliary relation pair dataset is empty")
    features = torch.cat(features_out)
    pair_labels = torch.cat(labels_out)
    positive = int(pair_labels.sum().item())
    return features, pair_labels, {
        "pairs": len(pair_labels),
        "positive": positive,
        "negative": len(pair_labels) - positive,
        "by_family": dict(sorted(by_family.items())),
    }


def _auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    positive = scores[labels > 0.5]
    negative = scores[labels <= 0.5]
    if not len(positive) or not len(negative):
        return 0.5
    # Pair datasets are moderate. Chunk positives to avoid a large full matrix.
    wins = 0.0
    for chunk in positive.split(256):
        comparison = chunk[:, None] - negative[None, :]
        wins += float((comparison > 0).sum().item())
        wins += 0.5 * float((comparison == 0).sum().item())
    return wins / float(len(positive) * len(negative))


def _train_pair_encoder(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    dev_features: torch.Tensor,
    dev_labels: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[PairEncoder, dict[str, Any]]:
    positive = int(train_labels.sum().item())
    negative = len(train_labels) - positive
    if positive < int(PROTOCOL["pair_positive_min"]):
        raise RuntimeError(f"auxiliary pair positives too small: {positive}")
    if negative < int(PROTOCOL["pair_negative_min"]):
        raise RuntimeError(f"auxiliary pair negatives too small: {negative}")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    encoder = PairEncoder().to(device)
    head = nn.Linear(int(PROTOCOL["relation_dim"]), 1).to(device)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(PROTOCOL["pair_learning_rate"]),
        weight_decay=float(PROTOCOL["pair_weight_decay"]),
    )
    pos_weight = torch.tensor([negative / positive], device=device)
    dataset = TensorDataset(train_features, train_labels)
    loader = DataLoader(
        dataset,
        batch_size=int(PROTOCOL["pair_batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(PROTOCOL["model_seed"])),
        pin_memory=device.type == "cuda",
    )
    best_state = None
    best_dev_loss = float("inf")
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(PROTOCOL["pair_epochs"]) + 1):
        encoder.train()
        head.train()
        total = 0.0
        count = 0
        for features, labels in loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            logits = head(encoder(features)).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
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
                features = dev_features[start : start + 4096].to(device)
                dev_logits.append(head(encoder(features)).squeeze(-1).cpu())
            dev_logits_tensor = torch.cat(dev_logits)
            dev_loss = float(
                torch.nn.functional.binary_cross_entropy_with_logits(
                    dev_logits_tensor,
                    dev_labels,
                    pos_weight=torch.tensor(
                        [max(1, int((dev_labels <= 0.5).sum())) / max(1, int((dev_labels > 0.5).sum()))]
                    ),
                ).item()
            )
            dev_auc = _auc(dev_labels, torch.sigmoid(dev_logits_tensor))
        row = {
            "epoch": epoch,
            "train_loss": total / max(1, count),
            "dev_loss": dev_loss,
            "dev_auc": dev_auc,
        }
        history.append(row)
        print(json.dumps({"phase": "aux_pair_train", **row}), flush=True)
        if dev_loss < best_dev_loss - 1e-12:
            best_dev_loss = dev_loss
            best_state = {
                "encoder": {
                    name: value.detach().cpu().clone()
                    for name, value in encoder.state_dict().items()
                },
                "head": {
                    name: value.detach().cpu().clone()
                    for name, value in head.state_dict().items()
                },
                "epoch": epoch,
            }
    if best_state is None:
        raise RuntimeError("auxiliary pair encoder did not select an epoch")
    encoder.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])
    encoder.eval()
    head.eval()
    with torch.inference_mode():
        scores = []
        for start in range(0, len(dev_features), 4096):
            scores.append(
                torch.sigmoid(
                    head(encoder(dev_features[start : start + 4096].to(device))).squeeze(-1)
                ).cpu()
            )
        dev_scores = torch.cat(scores)
    return encoder.cpu(), {
        "selected_epoch": int(best_state["epoch"]),
        "selected_dev_loss": best_dev_loss,
        "dev_auc": _auc(dev_labels, dev_scores),
        "history": history,
    }


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    confusion = metrics["confusion"]
    return {
        "tp": int(confusion["tp"]),
        "fp": int(confusion["fp"]),
        "fn": int(confusion["fn"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "by_family": metrics["by_family"],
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
    checks = {
        "tp": int(cand["tp"]) >= int(base["tp"]),
        "fp": int(cand["fp"]) <= int(base["fp"]),
        "duplicates": int(candidate["duplicates"]) <= int(baseline["duplicates"]),
        "wrong_direction": int(candidate["wrong_direction"])
        <= int(baseline["wrong_direction"]),
        "error_reduction": error_reduction >= int(PROTOCOL["event_error_reduction_min"]),
    }
    for family in PROTECTED_FAMILIES:
        checks[f"family_{family}"] = _family_errors(candidate, family) <= _family_errors(
            baseline, family
        )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "error_reduction": error_reduction,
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
    base_confusion = baseline["confusion"]

    def key(model: live.SceneCrossingDirectionalModel) -> tuple[float, ...]:
        metrics = training.evaluate(
            model,
            dev_examples,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        confusion = metrics["confusion"]
        safety = (
            max(0, int(confusion["fp"]) - int(base_confusion["fp"])),
            max(0, int(metrics["duplicates"]) - int(baseline["duplicates"])),
            max(
                0,
                int(metrics["wrong_direction"]) - int(baseline["wrong_direction"]),
            ),
            max(0, int(base_confusion["tp"]) - int(confusion["tp"])),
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
            float(int(confusion["fp"]) + int(confusion["fn"])),
            float(-int(confusion["tp"])),
            float(metrics["duplicates"]),
            float(metrics["wrong_direction"]),
        )

    return key


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("auxiliary relation protocol changed after freeze")
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("auxiliary relation helper changed after freeze")
    if frozen.get("route_labels_sha256") != _portable_sha256(Path(route_labels.__file__)):
        raise RuntimeError("route-label sidecar changed after freeze")
    antecedents = frozen.get("antecedents", {})
    for key, path in {
        "pair_result": PAIR_RESULT,
        "relation_rejection": RELATION_REJECTION,
        "settlement_closeout": SETTLEMENT_CLOSEOUT,
    }.items():
        if antecedents.get(key, {}).get("sha256") != sha256_file(path):
            raise RuntimeError(f"auxiliary relation antecedent changed: {key}")
    if frozen.get("source_p065_sha256") != sha256_file(SOURCE):
        raise RuntimeError("P065 changed after auxiliary relation freeze")
    return frozen


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("auxiliary relation information artifacts already exist")
    pair_result = json.loads(PAIR_RESULT.read_text(encoding="utf-8"))
    relation = json.loads(RELATION_REJECTION.read_text(encoding="utf-8"))
    closeout = json.loads(SETTLEMENT_CLOSEOUT.read_text(encoding="utf-8"))
    if pair_result.get("decision") != "reject_before_event_path_relation":
        raise RuntimeError("unexpected transfer-pair antecedent decision")
    if relation.get("decision") != "reject_before_fresh_broad_gate":
        raise RuntimeError("unexpected relation-temporal antecedent decision")
    if closeout.get("decision") != "close_settlement_only_overflow_ownership":
        raise RuntimeError("settlement closeout does not authorize upstream relation work")
    payload = {
        "schema_version": 1,
        "kind": "passage_auxiliary_relation_event_path_information_v1_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_consumed_synthetic_information_probe",
        "question": (
            "Does synthetic same-actor auxiliary supervision make an anonymous current-frame "
            "pair representation useful inside the normal P065 exit temporal path without "
            "the false-accept debt of a hard post-hoc matcher?"
        ),
        "protocol": PROTOCOL,
        "runtime_inputs": (
            "P065 anonymous 93-D person tokens only; no actor identity, face, embedding, "
            "numeric tracker ID value, or cross-camera ID correspondence"
        ),
        "training_only_identity": (
            "synthetic actor IDs label simultaneous inside/outside token pairs for the "
            "auxiliary pair encoder; labels are absent from event training inputs and runtime"
        ),
        "architecture": {
            "pair_encoder": "Linear(128,64)+ReLU+Linear(64,32)+ReLU",
            "pair_features": "inside, outside, abs(inside-outside), inside*out outside P065 person embeddings",
            "pool": "masked mean + max over all current inside/outside pairs",
            "event_adapter": "zero-initialized Linear(64,96,bias=False) added to frozen P065 exit frame before frozen causal temporal stack",
            "trainable_during_event_fit": "event adapter only",
            "entry_decoder_thresholds_support_settlement": "unchanged P065",
        },
        "selection": (
            "Consumed dev only. Safety-first lexicographic selection retains epoch 0 unless "
            "FP, duplicates, wrong-direction, TP, and protected-family errors are no worse; "
            "then prefer lower FP+FN."
        ),
        "acceptance": (
            "Supports a fresh-seed trial only if auxiliary dev AUC >= 0.80, selected event "
            "epoch > 0, overall FP+FN drops by at least 2, TP does not fall, FP/duplicates/"
            "wrong-direction do not increase, and protected-family FP+FN do not increase."
        ),
        "protected_families": list(PROTECTED_FAMILIES),
        "data_policy": {
            "synthetic_only": True,
            "reuse_consumed_transfer_pair_train_dev_seeds": True,
            "fresh_candidate_selection": False,
            "reviewed_real_used": False,
        },
        "antecedents": {
            "pair_result": {
                "path": str(PAIR_RESULT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(PAIR_RESULT),
            },
            "relation_rejection": {
                "path": str(RELATION_REJECTION.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(RELATION_REJECTION),
            },
            "settlement_closeout": {
                "path": str(SETTLEMENT_CLOSEOUT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(SETTLEMENT_CLOSEOUT),
            },
        },
        "source_p065_sha256": sha256_file(SOURCE),
        "helper_sha256": _portable_sha256(Path(__file__)),
        "route_labels_sha256": _portable_sha256(Path(route_labels.__file__)),
        "production_action": "none_P065_retained",
    }
    _write_json(FREEZE, payload)
    return payload


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE)):
        raise RuntimeError("auxiliary relation information run artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("auxiliary relation information probe requires CUDA")
    configure_development_environment()
    lower_current_process_priority()
    device = torch.device("cuda")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    with exclusive_heavy_job(ROOT, action="auxiliary-relation-event-path-information-v1"):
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
        source, metadata, digest = _source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])

        _write_state(
            "building_auxiliary_pairs",
            train_worlds=len(train_rows),
            dev_worlds=len(dev_rows),
        )
        train_pair_features, train_pair_labels, train_pair_population = _pair_dataset(
            source, train_rows, device=device
        )
        dev_pair_features, dev_pair_labels, dev_pair_population = _pair_dataset(
            source, dev_rows, device=device
        )
        _write_state(
            "training_auxiliary_pair_encoder",
            train_pair_population=train_pair_population,
            dev_pair_population=dev_pair_population,
        )
        pair_encoder, pair_metrics = _train_pair_encoder(
            train_pair_features,
            train_pair_labels,
            dev_pair_features,
            dev_pair_labels,
            device=device,
        )
        if pair_metrics["dev_auc"] < float(PROTOCOL["pair_dev_auc_min"]):
            result = {
                "schema_version": 1,
                "kind": "passage_auxiliary_relation_event_path_information_v1_result",
                "date": "2026-11-08",
                "decision": "close_before_event_adapter",
                "reason": "auxiliary current-frame pair representation missed preregistered dev AUC gate",
                "source_p065_sha256": digest,
                "train_pair_population": train_pair_population,
                "dev_pair_population": dev_pair_population,
                "pair_metrics": pair_metrics,
                "event_adapter_trained": False,
                "production_action": "none_P065_retained",
                "reviewed_real_used": False,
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
        candidate = _candidate_model(source, pair_encoder.state_dict())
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
            raise RuntimeError(f"zero relation adapter changed P065 logits: {parity_error}")

        _write_state(
            "training_event_adapter",
            train_pair_population=train_pair_population,
            dev_pair_population=dev_pair_population,
            pair_metrics=pair_metrics,
            initial_parity_max_abs_logit_error=parity_error,
            baseline=_compact(baseline),
        )
        selection = _selection_key_fn(
            dev_examples,
            baseline,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        candidate, selected_epoch, selected_loss, history = training.train_model(
            train_examples,
            dev_examples,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["event_epochs"]),
            batch_size=int(PROTOCOL["event_batch_size"]),
            learning_rate=float(PROTOCOL["event_learning_rate"]),
            device=device,
            initial_model=candidate,
            source_preservation_weight=float(PROTOCOL["event_source_preservation_weight"]),
            selection_key_fn=selection,
        )
        candidate_metrics = training.evaluate(
            candidate,
            dev_examples,
            thresholds=thresholds,
            peak_prominence=prominence,
            device=device,
        )
        gate = _event_gate(baseline, candidate_metrics)
        supports = (
            pair_metrics["dev_auc"] >= float(PROTOCOL["pair_dev_auc_min"])
            and int(selected_epoch) > 0
            and gate["pass"]
        )
        result = {
            "schema_version": 1,
            "kind": "passage_auxiliary_relation_event_path_information_v1_result",
            "date": "2026-11-08",
            "decision": (
                "supports_fresh_auxiliary_relation_event_path_trial"
                if supports
                else "close_auxiliary_relation_event_path_direction"
            ),
            "source_p065_sha256": digest,
            "data_policy": {
                "synthetic_only": True,
                "consumed_train_dev_seeds": [
                    int(PROTOCOL["train_seed"]),
                    int(PROTOCOL["dev_seed"]),
                ],
                "reviewed_real_used": False,
                "fresh_seed_opened": False,
            },
            "train_worlds": len(train_rows),
            "dev_worlds": len(dev_rows),
            "train_pair_population": train_pair_population,
            "dev_pair_population": dev_pair_population,
            "pair_metrics": pair_metrics,
            "initial_parity_max_abs_logit_error": parity_error,
            "selected_event_epoch": int(selected_epoch),
            "selected_event_dev_loss": float(selected_loss),
            "event_history": history,
            "baseline": _compact(baseline),
            "candidate": _compact(candidate_metrics),
            "event_gate": gate,
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze a fresh-seed auxiliary relation event-path trial before generating new data."
                if supports
                else "Do not expand this relation architecture; choose a distinct upstream representation."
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
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
