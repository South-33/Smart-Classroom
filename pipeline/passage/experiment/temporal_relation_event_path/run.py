"""Consumed-data test of a persistent, confidence-bearing relation event input.

The current-frame relation trial learned excellent pair AUC but added duplicates
on independent event dev. This distinct representation gives the frozen P065
exit path soft actor-continuity evidence at several *past* causal offsets,
including within-camera persistence and cross-camera handoff. Synthetic actor
IDs label training pairs only. Runtime features remain anonymous 93-D tokens.
No pair match, track ownership, threshold, or settlement decision is added.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as previous
from pipeline.passage.experiment.auxiliary_relation_event_path import route_labels
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
REJECTION = RECEIPTS / "auxiliary-relation-event-path-fresh-v1-result-20261108.json"
FREEZE = RECEIPTS / "temporal-relation-event-path-information-v1-freeze-20261108.json"
RESULT = RECEIPTS / "temporal-relation-event-path-information-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "temporal-relation-event-path-information-v1-run-state-20261108.json"

# Causal 20 Hz offsets: now, 200 ms, 600 ms and 1200 ms ago.
# The zero-lag self-camera pairs would match each person to itself and carry
# no continuity information; only the cross-camera group includes lag zero.
GROUPS = (
    ("cross_handoff", "outside", "inside", (0, 4, 12, 24)),
    ("inside_continuity", "inside", "inside", (4, 12, 24)),
    ("outside_continuity", "outside", "outside", (4, 12, 24)),
)
PROTOCOL = {
    "train_seed": 2026113801,  # already-consumed synthetic generation seeds
    "dev_seed": 2026113802,
    "model_seed": 2026132401,
    "train_scale": 0.001,
    "dev_scale": 0.001,
    "train_counts": {
        "continuous_stream": 12,
        "dense_crowd": 48,
        "handoff_robustness": 8,
        "local_multiplicity": 64,
        "multi_crossing": 32,
        "tangential_edge_transfer": 16,
    },
    "dev_counts": {
        "continuous_stream": 8,
        "dense_crowd": 24,
        "handoff_robustness": 6,
        "local_multiplicity": 32,
        "multi_crossing": 16,
        "tangential_edge_transfer": 12,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "dataset_workers": 2,
    "lags": [[name, current, historical, list(lags)] for name, current, historical, lags in GROUPS],
    "pair_tick_stride": 4,
    "pair_positive_same_route_cap_per_world": 64,
    "pair_positive_other_route_cap_per_world": 128,
    "pair_negative_cap_per_world": 256,
    "pair_positive_min": 100,
    "pair_negative_min": 100,
    "pair_other_route_positive_min": 30,
    "pair_hidden": 64,
    "relation_dim": 32,
    "pair_epochs": 6,
    "pair_batch_size": 1024,
    "pair_learning_rate": 0.0003,
    "pair_weight_decay": 0.0001,
    "pair_auc_min": 0.80,
    "event_epochs": 8,
    "event_batch_size": 16,
    "event_learning_rate": 0.0003,
    "event_source_preservation_weight": 2.0,
    "event_error_reduction_min": 2,
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _write_state(stage: str, **data: Any) -> None:
    previous._write_json(RUN_STATE, {
        "kind": "passage_temporal_relation_event_path_information_v1_run_state",
        "date": "2026-11-08", "stage": stage,
        "helper_sha256": _digest(Path(__file__)), **data,
    })


class TemporalRelationDirectionalModel(live.SceneCrossingDirectionalModel):
    """P065 exit frame receives soft confidence at causal tracklet offsets."""

    def __init__(self) -> None:
        super().__init__()
        self.relation_pair_encoder = previous.PairEncoder()
        self.relation_head = nn.Linear(PROTOCOL["relation_dim"], 1)
        # For each group/lag, mean, max, and valid-pair density. Unlike the
        # old pair-state pool, this preserves the supervised match score.
        feature_dim = 3 * sum(len(group[3]) for group in GROUPS)
        self.relation_projection = nn.Linear(feature_dim, live.JOINT_DIM, bias=False)
        nn.init.zeros_(self.relation_projection.weight)

    @staticmethod
    def _past(tensor: torch.Tensor, lag: int) -> torch.Tensor:
        if lag == 0:
            return tensor
        if lag >= tensor.shape[1]:
            return torch.zeros_like(tensor)
        return torch.cat((torch.zeros_like(tensor[:, :lag]), tensor[:, :-lag]), dim=1)

    @staticmethod
    def _features(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left = left.unsqueeze(-2).expand(*left.shape[:-2], left.shape[-2], right.shape[-2], left.shape[-1])
        right = right.unsqueeze(-3).expand_as(left)
        return torch.cat((left, right, (left - right).abs(), left * right), dim=-1)

    def _temporal_relation(self, encoded: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # encoded [B,T,roles,people,32]; no actor/tracker-ID values.
        groups: list[torch.Tensor] = []
        for _name, current_role, previous_role, lags in GROUPS:
            current_index = live.CAMERA_ROLES.index(current_role)
            previous_index = live.CAMERA_ROLES.index(previous_role)
            current = encoded[:, :, current_index]
            current_mask = mask[:, :, current_index]
            for lag in lags:
                older = self._past(encoded[:, :, previous_index], lag)
                older_mask = self._past(mask[:, :, previous_index], lag)
                features = self._features(current, older)
                probability = torch.sigmoid(
                    self.relation_head(self.relation_pair_encoder(features))
                ).squeeze(-1)
                valid = current_mask.unsqueeze(-1) & older_mask.unsqueeze(-2)
                valid_count = valid.sum(dim=(-2, -1))
                mean = (probability * valid).sum(dim=(-2, -1)) / valid_count.clamp(min=1)
                highest = probability.masked_fill(~valid, -1e4).amax(dim=(-2, -1))
                highest = torch.where(valid_count > 0, highest, torch.zeros_like(highest))
                density = valid_count.to(probability.dtype) / float(live.MAX_PEOPLE**2)
                groups.extend((mean.unsqueeze(-1), highest.unsqueeze(-1), density.unsqueeze(-1)))
        return torch.cat(groups, dim=-1)

    def forward(
        self, people: torch.Tensor, people_mask: torch.Tensor,
        camera_meta: torch.Tensor, lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., live.BASE_PERSON_DIM] != -2.0)
        entry = live.SceneCrossingModel.forward(
            self, people, entry_mask, camera_meta, lifecycle_events
        )
        encoded = self.exit_expert.person(people)
        frame = self.exit_expert._pool_frame(encoded, people_mask, camera_meta)
        frame = frame + self.relation_projection(self._temporal_relation(encoded, people_mask))
        hidden = frame.transpose(1, 2)
        for block in self.exit_expert.temporal:
            hidden = block(hidden)
        exit_hidden = hidden.transpose(1, 2)
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            *exit_hidden.shape[:2], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )
        return torch.stack((entry[..., 0, :], exit_logits[..., 1, :]), dim=-2)


def _candidate(source: live.SceneCrossingDirectionalModel, encoder: nn.Module, head: nn.Module) -> TemporalRelationDirectionalModel:
    candidate = TemporalRelationDirectionalModel()
    missing = candidate.load_state_dict(source.state_dict(), strict=False)
    expected = {
        *{f"relation_pair_encoder.{name}" for name in candidate.relation_pair_encoder.state_dict()},
        *{f"relation_head.{name}" for name in candidate.relation_head.state_dict()},
        "relation_projection.weight",
    }
    if set(missing.missing_keys) != expected or missing.unexpected_keys:
        raise RuntimeError(f"unexpected temporal relation parameter mapping: {missing}")
    candidate.relation_pair_encoder.load_state_dict(encoder.state_dict())
    candidate.relation_head.load_state_dict(head.state_dict())
    for parameter in candidate.parameters():
        parameter.requires_grad_(False)
    candidate.relation_projection.weight.requires_grad_(True)
    return candidate


def _sample(features: list[torch.Tensor], limit: int, generator: torch.Generator) -> torch.Tensor:
    if not features:
        return torch.empty((0, live.PERSON_EMBED_DIM * 4), dtype=torch.float32)
    rows = torch.cat(features)
    if len(rows) > limit:
        rows = rows[torch.randperm(len(rows), generator=generator)[:limit]]
    return rows


@torch.inference_mode()
def _pair_dataset(
    source: live.SceneCrossingDirectionalModel,
    rows: Sequence[route_labels.RoutedExample],
    *, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Hard-bounded world-stratified pairs; route IDs are labels, not features."""
    encoder = source.exit_expert.person.to(device).eval()
    positives_same: list[torch.Tensor] = []
    positives_other: list[torch.Tensor] = []
    negatives: list[torch.Tensor] = []
    counts: dict[str, int] = defaultdict(int)
    for world_index, routed in enumerate(rows):
        example = routed.example
        embedded = encoder(example.people.to(device)).cpu()
        actors = routed.route_actor_labels
        routes = routed.route_ids
        mask = example.people_mask
        same: list[torch.Tensor] = []
        other: list[torch.Tensor] = []
        negative: list[torch.Tensor] = []
        for tick in range(0, len(example.timestamps_ms), PROTOCOL["pair_tick_stride"]):
            for _name, current_role, previous_role, lags in GROUPS:
                current = live.CAMERA_ROLES.index(current_role)
                past_role = live.CAMERA_ROLES.index(previous_role)
                present = (mask[tick, current] & (actors[tick, current] >= 0)).nonzero(as_tuple=False).flatten()
                if not len(present):
                    continue
                for lag in lags:
                    if tick < lag:
                        continue
                    earlier = tick - lag
                    historical = (mask[earlier, past_role] & (actors[earlier, past_role] >= 0)).nonzero(as_tuple=False).flatten()
                    if not len(historical):
                        continue
                    left = embedded[tick, current, present]
                    right = embedded[earlier, past_role, historical]
                    features = TemporalRelationDirectionalModel._features(left, right).reshape(-1, live.PERSON_EMBED_DIM * 4)
                    pair_actor_equal = (actors[tick, current, present][:, None] == actors[earlier, past_role, historical][None, :]).reshape(-1)
                    pair_route_equal = (routes[tick, current, present][:, None] == routes[earlier, past_role, historical][None, :]).reshape(-1)
                    if pair_actor_equal.any():
                        same_mask = pair_actor_equal & pair_route_equal
                        if same_mask.any():
                            same.append(features[same_mask])
                        if (pair_actor_equal & ~pair_route_equal).any():
                            other.append(features[pair_actor_equal & ~pair_route_equal])
                    if (~pair_actor_equal).any():
                        negative.append(features[~pair_actor_equal])
        generator = torch.Generator().manual_seed(PROTOCOL["model_seed"] + world_index)
        same_rows = _sample(same, PROTOCOL["pair_positive_same_route_cap_per_world"], generator)
        other_rows = _sample(other, PROTOCOL["pair_positive_other_route_cap_per_world"], generator)
        negative_rows = _sample(negative, PROTOCOL["pair_negative_cap_per_world"], generator)
        positives_same.append(same_rows)
        positives_other.append(other_rows)
        negatives.append(negative_rows)
        counts["positive_same_route"] += len(same_rows)
        counts["positive_other_route"] += len(other_rows)
        counts["negative"] += len(negative_rows)
        if (world_index + 1) % 64 == 0 or world_index + 1 == len(rows):
            print(json.dumps({"phase": "temporal_pair_features", "completed": world_index + 1, "total": len(rows)}), flush=True)
    positive = torch.cat([*positives_same, *positives_other])
    negative = torch.cat(negatives)
    features = torch.cat((positive, negative))
    labels = torch.cat((torch.ones(len(positive)), torch.zeros(len(negative))))
    counts["positive"] = len(positive)
    counts["pairs"] = len(features)
    return features, labels, dict(sorted(counts.items()))


def _auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    positive = scores[labels > 0.5]
    negative = scores[labels <= 0.5]
    if len(positive) == 0 or len(negative) == 0:
        return 0.5
    sorted_negative = torch.sort(negative).values.contiguous()
    less = torch.searchsorted(sorted_negative, positive, right=False)
    less_or_equal = torch.searchsorted(sorted_negative, positive, right=True)
    wins = less.to(torch.float64) + 0.5 * (less_or_equal - less).to(torch.float64)
    return float(wins.sum() / (len(positive) * len(negative)))


def _fit_pair(
    train_features: torch.Tensor, train_labels: torch.Tensor,
    dev_features: torch.Tensor, dev_labels: torch.Tensor, *, device: torch.device,
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    encoder = previous.PairEncoder().to(device)
    head = nn.Linear(PROTOCOL["relation_dim"], 1).to(device)
    parameters = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=PROTOCOL["pair_learning_rate"], weight_decay=PROTOCOL["pair_weight_decay"])
    positive = int(train_labels.sum())
    negative = len(train_labels) - positive
    weight = torch.tensor([negative / max(1, positive)], device=device)
    loader = DataLoader(
        TensorDataset(train_features, train_labels), batch_size=PROTOCOL["pair_batch_size"],
        shuffle=True, generator=torch.Generator().manual_seed(PROTOCOL["model_seed"]),
        pin_memory=device.type == "cuda",
    )
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int] | None = None
    dev_weight = torch.tensor([float((dev_labels == 0).sum()) / max(1, int((dev_labels > 0).sum()))], device=device)
    for epoch in range(1, PROTOCOL["pair_epochs"] + 1):
        encoder.train()
        head.train()
        total_loss = 0.0
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            prediction = head(encoder(features)).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(prediction, labels, pos_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 2.0)
            optimizer.step()
            total_loss += float(loss) * len(features)
        encoder.eval()
        head.eval()
        with torch.inference_mode():
            dev_logits = torch.cat([
                head(encoder(chunk.to(device))).squeeze(-1).cpu()
                for chunk in dev_features.split(4096)
            ])
        dev_loss = float(nn.functional.binary_cross_entropy_with_logits(dev_logits, dev_labels, pos_weight=dev_weight.cpu()))
        auc = _auc(dev_labels, torch.sigmoid(dev_logits))
        row = {"epoch": epoch, "train_loss": total_loss / len(train_features), "dev_loss": dev_loss, "dev_auc": auc}
        history.append(row)
        print(json.dumps({"phase": "temporal_pair_train", **row}), flush=True)
        if dev_loss < best_loss - 1e-12:
            best_loss = dev_loss
            best = (
                {name: value.detach().cpu().clone() for name, value in encoder.state_dict().items()},
                {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}, epoch,
            )
    if best is None:
        raise RuntimeError("temporal pair encoder selected no epoch")
    encoder.load_state_dict(best[0])
    head.load_state_dict(best[1])
    encoder.eval()
    head.eval()
    with torch.inference_mode():
        selected_scores = torch.cat([
            torch.sigmoid(head(encoder(chunk.to(device))).squeeze(-1)).cpu()
            for chunk in dev_features.split(4096)
        ])
    return encoder.cpu(), head.cpu(), {
        "selected_epoch": best[2], "selected_dev_loss": best_loss,
        "dev_auc": _auc(dev_labels, selected_scores), "history": history,
    }


def _source_paths() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "route_labels": Path(route_labels.__file__),
        "previous_probe": Path(previous.__file__),
        "independent_rejection": REJECTION,
        "source_p065": previous.SOURCE,
    }


def _require_freeze() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("temporal relation protocol changed after freeze")
    for name, path in _source_paths().items():
        if frozen["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"temporal relation source changed: {name}")
    return frozen


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("temporal relation experiment already exists")
    rejected = json.loads(REJECTION.read_text(encoding="utf-8"))
    if rejected.get("decision") != "rejected_on_independent_dev":
        raise RuntimeError("missing independent rejection prerequisite")
    payload = {
        "schema_version": 1,
        "kind": "passage_temporal_relation_event_path_information_v1_freeze",
        "date": "2026-11-08",
        "status": "frozen_before_consumed_synthetic_information_probe",
        "question": "Can synthetic same-actor supervision across causal time offsets provide confidence-bearing anonymous continuity/handoff evidence inside the frozen P065 exit event path, without the current-frame relation model's duplicate debt?",
        "protocol": PROTOCOL,
        "architecture": {
            "pair_encoder": "P065 exit person features, Linear(128,64)+ReLU+Linear(64,32)+ReLU plus binary match head",
            "temporal_features": "per lag: soft pair-match mean/max and valid-pair density for current-outside/past-inside, current-inside/past-inside and current-outside/past-outside",
            "event_path": "zero-initialized Linear(30,96) residual into frozen exit frame; frozen entry/exit temporal paths, head, decoder, thresholds, support, settlement",
            "trainable_during_event_fit": "event projection only",
            "runtime_inputs": "anonymous P065 93-D person tokens at current and past causal ticks; no synthetic actor IDs, numeric tracker IDs, faces, or cross-camera identity",
        },
        "gates": {
            "pair": "positive >=100, negative >=100, different-route positive >=30, auxiliary consumed dev AUC >=0.80",
            "event": "selected epoch >0, FP+FN reduction >=2, TP nondecreasing, FP/duplicates/wrong-direction nonincreasing, protected family FP+FN nonincreasing",
        },
        "data_policy": "already-consumed synthetic seeds for information only; fresh train/validation/independent dev if this passes; no reviewed real used",
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _source_paths().items()},
    }
    previous._write_json(FREEZE, payload)
    return payload


def run() -> dict:
    _require_freeze()
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("temporal relation probe already started")
    if not torch.cuda.is_available():
        raise RuntimeError("temporal relation probe requires CUDA")
    configure_development_environment()
    lower_current_process_priority()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(PROTOCOL["model_seed"])
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="temporal-relation-event-path-information-v1"):
        _write_state("building_consumed_temporal_train_dev")
        train_rows = route_labels.build_routed_examples(
            "temporal-relation-consumed-train", seed=PROTOCOL["train_seed"],
            scale=PROTOCOL["train_scale"], counts=PROTOCOL["train_counts"],
            source_fps=PROTOCOL["source_fps"], workers=PROTOCOL["dataset_workers"],
        )
        dev_rows = route_labels.build_routed_examples(
            "temporal-relation-consumed-dev", seed=PROTOCOL["dev_seed"],
            scale=PROTOCOL["dev_scale"], counts=PROTOCOL["dev_counts"],
            source_fps=PROTOCOL["source_fps"], workers=PROTOCOL["dataset_workers"],
        )
        _require_freeze()
        source, metadata, digest = previous._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write_state("building_temporal_pair_features", train_worlds=len(train_rows), dev_worlds=len(dev_rows))
        train_features, train_labels, train_stats = _pair_dataset(source, train_rows, device=device)
        dev_features, dev_labels, dev_stats = _pair_dataset(source, dev_rows, device=device)
        result: dict[str, Any] = {
            "schema_version": 1,
            "kind": "passage_temporal_relation_event_path_information_v1_result",
            "date": "2026-11-08",
            "source_p065_sha256": digest,
            "freeze_sha256": sha256_file(FREEZE),
            "train_worlds": len(train_rows), "dev_worlds": len(dev_rows),
            "train_pair_population": train_stats, "dev_pair_population": dev_stats,
            "data_policy": "consumed synthetic only; no reviewed real; no fresh seeds opened",
            "production_action": "none_P065_retained",
        }
        if (
            train_stats["positive"] < PROTOCOL["pair_positive_min"]
            or train_stats["negative"] < PROTOCOL["pair_negative_min"]
            or train_stats["positive_other_route"] < PROTOCOL["pair_other_route_positive_min"]
            or dev_stats["positive"] < PROTOCOL["pair_positive_min"]
            or dev_stats["negative"] < PROTOCOL["pair_negative_min"]
            or dev_stats["positive_other_route"] < PROTOCOL["pair_other_route_positive_min"]
        ):
            result.update(decision="close_insufficient_temporal_pair_population", event_adapter_trained=False)
            previous._write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result
        _write_state("training_temporal_pair_encoder", train_pair_population=train_stats, dev_pair_population=dev_stats)
        encoder, head, pair_metrics = _fit_pair(
            train_features, train_labels, dev_features, dev_labels, device=device,
        )
        result["pair_metrics"] = pair_metrics
        if pair_metrics["dev_auc"] < PROTOCOL["pair_auc_min"]:
            result.update(decision="close_auxiliary_temporal_pair_quality", event_adapter_trained=False)
            previous._write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        train_examples = [row.example for row in train_rows]
        dev_examples = [row.example for row in dev_rows]
        baseline = training.evaluate(source.to(device), dev_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        source.cpu()
        model = _candidate(source, encoder, head)
        with torch.inference_mode():
            small = dev_examples[: min(8, len(dev_examples))]
            source_logits = training._logits_for_examples(source, small, device=torch.device("cpu"))
            candidate_logits = training._logits_for_examples(model, small, device=torch.device("cpu"))
            parity = max(float((a - b).abs().max()) for a, b in zip(source_logits, candidate_logits, strict=True))
        if parity > 1e-6:
            raise RuntimeError(f"zero temporal relation residual changed P065: {parity}")
        _write_state("training_temporal_event_adapter", pair_auc=pair_metrics["dev_auc"], baseline=previous._compact(baseline), zero_adapter_parity=parity)
        selector = previous._selection_key_fn(
            dev_examples, baseline, thresholds=thresholds, prominence=prominence, device=device,
        )
        model, epoch, loss, history = training.train_model(
            train_examples, dev_examples, model_seed=PROTOCOL["model_seed"],
            epochs=PROTOCOL["event_epochs"], batch_size=PROTOCOL["event_batch_size"],
            learning_rate=PROTOCOL["event_learning_rate"], device=device,
            initial_model=model,
            source_preservation_weight=PROTOCOL["event_source_preservation_weight"],
            selection_key_fn=selector,
        )
        candidate_metrics = training.evaluate(
            model, dev_examples, thresholds=thresholds, peak_prominence=prominence, device=device,
        )
        gate = previous._event_gate(baseline, candidate_metrics)
        # The original guard's required gain of 2 is also this trial's freeze.
        accepted = epoch > 0 and gate["pass"]
        result.update(
            decision="supports_fresh_temporal_relation_trial" if accepted else "close_temporal_relation_event_path_direction",
            event_adapter_trained=True,
            zero_adapter_parity=parity,
            selected_event_epoch=epoch,
            selected_event_dev_loss=loss,
            event_history=history,
            baseline=previous._compact(baseline),
            candidate=previous._compact(candidate_metrics),
            event_gate=gate,
            next_action="Freeze new train/validation/independent seeds before fresh data" if accepted else "Do not tune on consumed dev; close or design a genuinely different representation",
        )
        previous._write_json(RESULT, result)
        _write_state("completed", decision=result["decision"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
