"""Does raw anonymous motion/pose context recover temporal actor continuity?

Prior temporal relation failed its consumed pair-AUC gate when built from the
frozen P065 32-D crossing embedding. The 93-D production token still contains
anonymous geometry, pose, motion and tracker lifecycle observations. This trial
learns a separate temporal pair encoder directly from those tokens, labels it
with synthetic actor identity, and tests whether its confidence improves the
existing P065 exit event path. Actor/route ID *values* never reach the model.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import route_labels
from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.temporal_relation_event_path import run as temporal
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "raw-temporal-relation-information-v2-freeze-20261108.json"
RESULT = RECEIPTS / "raw-temporal-relation-information-v2-result-20261108.json"
RUN_STATE = RECEIPTS / "raw-temporal-relation-information-v2-run-state-20261108.json"
RESOURCE_FAILURE = RECEIPTS / "raw-temporal-relation-information-v1-result-20261108.json"
ORIGINAL_FREEZE = RECEIPTS / "raw-temporal-relation-information-v1-freeze-20261108.json"
PRIOR_REJECTION = temporal.RESULT
GROUPS = temporal.GROUPS
# Pure execution chunk size, not an architecture or optimizer option.
TIME_CHUNK_TICKS = 48

PROTOCOL = {
    "train_seed": 2026113801, "dev_seed": 2026113802,
    "model_seed": 2026132601,
    "train_scale": 0.001, "dev_scale": 0.001,
    "train_counts": dict(temporal.PROTOCOL["train_counts"]),
    "dev_counts": dict(temporal.PROTOCOL["dev_counts"]),
    "source_fps": list(temporal.PROTOCOL["source_fps"]),
    "dataset_workers": 2,
    "lags": [[name, a, b, list(lags)] for name, a, b, lags in GROUPS],
    "pair_tick_stride": 4,
    "pair_positive_same_route_cap_per_world": 64,
    "pair_positive_other_route_cap_per_world": 128,
    "pair_negative_cap_per_world": 256,
    "pair_positive_min": 100, "pair_negative_min": 100,
    "pair_other_route_positive_min": 30,
    "pair_epochs": 8, "pair_batch_size": 1024,
    "pair_learning_rate": 0.0003, "pair_weight_decay": 0.0001,
    "pair_auc_min": 0.85, "pair_other_route_auc_min": 0.80,
    "event_epochs": 8, "event_batch_size": 16,
    "event_learning_rate": 0.0003, "event_source_preservation_weight": 2.0,
    "event_error_reduction_min": 2,
}


def _paths() -> dict[str, Path]:
    return {
        "launcher": Path(__file__), "prior_rejection": PRIOR_REJECTION,
        "prior_temporal": Path(temporal.__file__),
        "route_labels": Path(route_labels.__file__),
        "source_p065": base.SOURCE,
        "original_freeze": ORIGINAL_FREEZE,
        "original_resource_failure": RESOURCE_FAILURE,
    }


def _state(stage: str, **extra: Any) -> None:
    base._write_json(RUN_STATE, {
        "kind": "passage_raw_temporal_relation_information_v2_run_state",
        "date": "2026-11-08", "stage": stage, **extra,
    })


def _require_freeze() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL:
        raise RuntimeError("raw temporal protocol changed after freeze")
    for name, path in _paths().items():
        if frozen["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"raw temporal frozen source changed: {name}")
    return frozen


class RawPairEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(live.PERSON_DIM * 4 + 4, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
        )

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return self.net(pair)


def _features(left: torch.Tensor, right: torch.Tensor, group: int, lag: int) -> torch.Tensor:
    """All numeric inputs are available from production anonymous tokens."""
    left = left.unsqueeze(-2).expand(*left.shape[:-2], left.shape[-2], right.shape[-2], left.shape[-1])
    right = right.unsqueeze(-3).expand_as(left)
    extra = left.new_zeros((*left.shape[:-1], 4))
    extra[..., group] = 1.0
    extra[..., 3] = float(lag) / 24.0
    return torch.cat((left, right, (left - right).abs(), left * right, extra), dim=-1)


class RawTemporalDirectionalModel(live.SceneCrossingDirectionalModel):
    """A frozen event backbone with continuous anonymous raw-token temporal evidence."""

    def __init__(self) -> None:
        super().__init__()
        self.relation_pair_encoder = RawPairEncoder()
        self.relation_head = nn.Linear(32, 1)
        self.relation_projection = nn.Linear(3 * sum(len(x[3]) for x in GROUPS), live.JOINT_DIM, bias=False)
        nn.init.zeros_(self.relation_projection.weight)

    def _relation(self, people: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Limit transient GPU activations, not the causal receptive field.
        # Past 24 ticks accompany each chunk; only new ticks enter the result.
        if people.shape[1] <= TIME_CHUNK_TICKS:
            return self._relation_window(people, mask)
        parts = []
        max_lag = max(lag for _name, _a, _b, lags in GROUPS for lag in lags)
        for start in range(0, people.shape[1], TIME_CHUNK_TICKS):
            begin = max(0, start - max_lag)
            end = min(people.shape[1], start + TIME_CHUNK_TICKS)
            values = self._relation_window(people[:, begin:end], mask[:, begin:end])
            parts.append(values[:, start - begin:])
        return torch.cat(parts, dim=1)

    def _relation_window(self, people: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feature_rows = []
        for group, (_name, current_role, past_role, lags) in enumerate(GROUPS):
            current_id = live.CAMERA_ROLES.index(current_role)
            older_id = live.CAMERA_ROLES.index(past_role)
            current = people[:, :, current_id]
            current_mask = mask[:, :, current_id]
            for lag in lags:
                older = temporal.TemporalRelationDirectionalModel._past(people[:, :, older_id], lag)
                older_mask = temporal.TemporalRelationDirectionalModel._past(mask[:, :, older_id], lag)
                pair = _features(current, older, group, lag)
                confidence = torch.sigmoid(self.relation_head(self.relation_pair_encoder(pair))).squeeze(-1)
                valid = current_mask.unsqueeze(-1) & older_mask.unsqueeze(-2)
                count = valid.sum(dim=(-2, -1))
                mean = (confidence * valid).sum(dim=(-2, -1)) / count.clamp(min=1)
                peak = confidence.masked_fill(~valid, -1e4).amax(dim=(-2, -1))
                peak = torch.where(count > 0, peak, torch.zeros_like(peak))
                density = count.to(confidence.dtype) / float(live.MAX_PEOPLE**2)
                feature_rows.extend((mean.unsqueeze(-1), peak.unsqueeze(-1), density.unsqueeze(-1)))
        return torch.cat(feature_rows, dim=-1)

    def forward(self, people: torch.Tensor, people_mask: torch.Tensor,
                camera_meta: torch.Tensor, lifecycle_events: torch.Tensor | None = None) -> torch.Tensor:
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., live.BASE_PERSON_DIM] != -2.0)
        entry = live.SceneCrossingModel.forward(self, people, entry_mask, camera_meta, lifecycle_events)
        encoded = self.exit_expert.person(people)
        frame = self.exit_expert._pool_frame(encoded, people_mask, camera_meta)
        frame = frame + self.relation_projection(self._relation(people, people_mask))
        hidden = frame.transpose(1, 2)
        for block in self.exit_expert.temporal:
            hidden = block(hidden)
        logits = self.exit_expert.head(hidden.transpose(1, 2)).reshape(
            *frame.shape[:2], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )
        return torch.stack((entry[..., 0, :], logits[..., 1, :]), dim=-2)


def _candidate(source: live.SceneCrossingDirectionalModel, encoder: nn.Module, head: nn.Module) -> RawTemporalDirectionalModel:
    model = RawTemporalDirectionalModel()
    missing = model.load_state_dict(source.state_dict(), strict=False)
    expected = {
        *{f"relation_pair_encoder.{name}" for name in model.relation_pair_encoder.state_dict()},
        *{f"relation_head.{name}" for name in model.relation_head.state_dict()},
        "relation_projection.weight",
    }
    if set(missing.missing_keys) != expected or missing.unexpected_keys:
        raise RuntimeError(f"unexpected relation keys: {missing}")
    model.relation_pair_encoder.load_state_dict(encoder.state_dict())
    model.relation_head.load_state_dict(head.state_dict())
    for p in model.parameters():
        p.requires_grad_(False)
    model.relation_projection.weight.requires_grad_(True)
    return model


def _sample(rows: list[torch.Tensor], limit: int, generator: torch.Generator) -> torch.Tensor:
    if not rows:
        return torch.empty((0, live.PERSON_DIM * 4 + 4), dtype=torch.float32)
    joined = torch.cat(rows)
    if len(joined) > limit:
        joined = joined[torch.randperm(len(joined), generator=generator)[:limit]]
    return joined


@torch.inference_mode()
def _pairs(rows: Sequence[route_labels.RoutedExample]) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """World-stratified pairs with synthetic scorer actor IDs as labels only."""
    same_rows: list[torch.Tensor] = []
    other_rows: list[torch.Tensor] = []
    neg_rows: list[torch.Tensor] = []
    stats: dict[str, int] = defaultdict(int)
    for index, routed in enumerate(rows):
        example = routed.example
        actors, routes, mask, people = routed.route_actor_labels, routed.route_ids, example.people_mask, example.people
        same: list[torch.Tensor] = []
        other: list[torch.Tensor] = []
        negative: list[torch.Tensor] = []
        for tick in range(0, len(example.timestamps_ms), PROTOCOL["pair_tick_stride"]):
            for group, (_name, current_role, old_role, lags) in enumerate(GROUPS):
                current = live.CAMERA_ROLES.index(current_role)
                older_role = live.CAMERA_ROLES.index(old_role)
                present = (mask[tick, current] & (actors[tick, current] >= 0)).nonzero(as_tuple=False).flatten()
                if len(present) == 0:
                    continue
                for lag in lags:
                    if tick < lag:
                        continue
                    old = tick - lag
                    previous = (mask[old, older_role] & (actors[old, older_role] >= 0)).nonzero(as_tuple=False).flatten()
                    if len(previous) == 0:
                        continue
                    features = _features(people[tick, current, present], people[old, older_role, previous], group, lag).reshape(-1, live.PERSON_DIM * 4 + 4)
                    equal_actor = (actors[tick, current, present][:, None] == actors[old, older_role, previous][None, :]).reshape(-1)
                    equal_route = (routes[tick, current, present][:, None] == routes[old, older_role, previous][None, :]).reshape(-1)
                    if (equal_actor & equal_route).any():
                        same.append(features[equal_actor & equal_route])
                    if (equal_actor & ~equal_route).any():
                        other.append(features[equal_actor & ~equal_route])
                    if (~equal_actor).any():
                        negative.append(features[~equal_actor])
        generator = torch.Generator().manual_seed(PROTOCOL["model_seed"] + index)
        for collected, source, cap in (
            (same_rows, same, "pair_positive_same_route_cap_per_world"),
            (other_rows, other, "pair_positive_other_route_cap_per_world"),
            (neg_rows, negative, "pair_negative_cap_per_world"),
        ):
            collected.append(_sample(source, PROTOCOL[cap], generator))
        if (index + 1) % 64 == 0 or index + 1 == len(rows):
            print(json.dumps({"phase": "raw_temporal_pairs", "completed": index + 1, "total": len(rows)}), flush=True)
    same_features = torch.cat(same_rows)
    other_features = torch.cat(other_rows)
    negative_features = torch.cat(neg_rows)
    features = torch.cat((same_features, other_features, negative_features))
    labels = torch.cat((
        torch.ones(len(same_features) + len(other_features)),
        torch.zeros(len(negative_features)),
    ))
    stats.update({
        "positive_same_route": len(same_features),
        "positive_other_route": len(other_features),
        "positive": len(same_features) + len(other_features),
        "negative": len(negative_features),
        "pairs": len(features),
    })
    return features, labels, dict(sorted(stats.items()))


def _fit_pair(train: torch.Tensor, train_labels: torch.Tensor,
              dev: torch.Tensor, dev_labels: torch.Tensor,
              *, device: torch.device, dev_stats: Mapping[str, int]) -> tuple[nn.Module, nn.Module, dict]:
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    encoder = RawPairEncoder().to(device)
    head = nn.Linear(32, 1).to(device)
    params = [*encoder.parameters(), *head.parameters()]
    optimizer = torch.optim.AdamW(params, lr=PROTOCOL["pair_learning_rate"], weight_decay=PROTOCOL["pair_weight_decay"])
    pos_weight = torch.tensor([int((train_labels == 0).sum()) / max(1, int((train_labels > 0).sum()))], device=device)
    dev_weight = torch.tensor([int((dev_labels == 0).sum()) / max(1, int((dev_labels > 0).sum()))])
    loader = DataLoader(TensorDataset(train, train_labels), batch_size=PROTOCOL["pair_batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(PROTOCOL["model_seed"]),
                        pin_memory=device.type == "cuda")
    best_loss = float("inf")
    best_state: tuple[dict, dict, int] | None = None
    history: list[dict] = []
    for epoch in range(1, PROTOCOL["pair_epochs"] + 1):
        encoder.train()
        head.train()
        cumulative = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = head(encoder(x)).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            optimizer.step()
            cumulative += float(loss) * len(x)
        encoder.eval()
        head.eval()
        with torch.inference_mode():
            dev_logits = torch.cat([head(encoder(part.to(device))).squeeze(-1).cpu() for part in dev.split(4096)])
        dev_loss = float(nn.functional.binary_cross_entropy_with_logits(dev_logits, dev_labels, pos_weight=dev_weight))
        auc = temporal._auc(dev_labels, torch.sigmoid(dev_logits))
        row = {"epoch": epoch, "train_loss": cumulative / len(train), "dev_loss": dev_loss, "dev_auc": auc}
        history.append(row)
        print(json.dumps({"phase": "raw_temporal_pair_training", **row}), flush=True)
        if dev_loss < best_loss - 1e-12:
            best_loss = dev_loss
            best_state = (
                {name: p.detach().cpu().clone() for name, p in encoder.state_dict().items()},
                {name: p.detach().cpu().clone() for name, p in head.state_dict().items()},
                epoch,
            )
    if best_state is None:
        raise RuntimeError("raw pair encoder selected no epoch")
    encoder.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    encoder.eval()
    head.eval()
    with torch.inference_mode():
        scores = torch.cat([torch.sigmoid(head(encoder(part.to(device))).squeeze(-1)).cpu() for part in dev.split(4096)])
    same = int(dev_stats["positive_same_route"])
    other = int(dev_stats["positive_other_route"])
    negative_scores = scores[same + other:]
    different_route_auc = temporal._auc(
        torch.cat((torch.ones(other), torch.zeros(len(negative_scores)))),
        torch.cat((scores[same:same + other], negative_scores)),
    )
    return encoder.cpu(), head.cpu(), {
        "selected_epoch": best_state[2], "selected_dev_loss": best_loss,
        "dev_auc": temporal._auc(dev_labels, scores),
        "different_route_dev_auc": different_route_auc,
        "history": history,
    }


def _smoke() -> dict:
    source, _metadata, digest = base._source_model()
    encoder, head = RawPairEncoder(), nn.Linear(32, 1)
    model = _candidate(source, encoder, head).eval()
    generator = torch.Generator().manual_seed(2026132690)
    people = torch.randn(2, 97, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM, generator=generator)
    mask = torch.rand(2, 97, len(live.CAMERA_ROLES), live.MAX_PEOPLE, generator=generator) > 0.4
    camera = torch.randn(2, 97, len(live.CAMERA_ROLES), live.CAMERA_META_DIM, generator=generator)
    with torch.inference_mode():
        source_logits = source(people, mask, camera)
        model_logits = model(people, mask, camera)
        chunk_relation = model._relation(people, mask)
        full_relation = model._relation_window(people, mask)
    difference = float((source_logits - model_logits).abs().max())
    chunk_difference = float((chunk_relation - full_relation).abs().max())
    if difference > 1e-6 or chunk_difference > 1e-6 or not torch.isfinite(model_logits).all():
        raise RuntimeError(f"raw temporal parity failed: logits={difference}, chunk={chunk_difference}")
    return {
        "source_p065_sha256": digest,
        "zero_adapter_max_abs_logit_error": difference,
        "trainable_parameter_names": [name for name, p in model.named_parameters() if p.requires_grad],
        "pair_input_dim": live.PERSON_DIM * 4 + 4,
        "relation_feature_dim": model.relation_projection.in_features,
        "chunk_size_ticks": TIME_CHUNK_TICKS,
        "bounded_unbounded_max_abs_relation_error": chunk_difference,
    }


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE)):
        raise RuntimeError("raw temporal trial artifacts already exist")
    rejected = json.loads(PRIOR_REJECTION.read_text(encoding="utf-8"))
    if rejected.get("decision") != "close_auxiliary_temporal_pair_quality":
        raise RuntimeError("the prior temporal representation was not rejected")
    failure = json.loads(RESOURCE_FAILURE.read_text(encoding="utf-8-sig"))
    if failure.get("decision") != "invalid_resource_before_first_event_epoch":
        raise RuntimeError("the v1 resource failure does not authorize an equivalent retry")
    smoke = _smoke()
    payload = {
        "kind": "passage_raw_temporal_relation_information_v2_freeze", "schema_version": 1,
        "date": "2026-11-08", "status": "frozen_before_consumed_synthetic_generation",
        "question": "Does preserving full anonymous 93-D geometry, pose and motion plus causal lag and camera-role context make temporal same-actor evidence useful in P065's existing exit event path?",
        "antecedent": "Frozen P065 32-D person embedding achieved only 0.7107 consumed temporal pair AUC; earlier 93-D endpoint correspondence achieved 0.9597, but hard matching was unsafe.",
        "retry_reason": "V1 passed pair AUC gates but exhausted the 8 GB CUDA allocation in initial event-dev evaluation before any event epoch.",
        "resource_only_change": "Bound frozen temporal relation computations to 48-tick time chunks, including 24 past ticks of exact causal context. Model, data seeds, optimizer, thresholds and event selection stay unchanged.",
        "architecture": {
            "pair_input": "ordered full 93-D anonymous current/past tokens, absolute difference, product, one-hot camera pair group and normalized causal tick lag",
            "pair_encoder": "Linear(376,64)+ReLU+Linear(64,32)+ReLU and scalar sigmoid same-actor head",
            "temporal_pool": "for each frozen role/lag group, supervised confidence mean/max and valid-pair density",
            "event_adapter": "zero-initialized Linear(30,96,bias=False) into frozen P065 exit frame; only this projection trainable for event fit",
            "unchanged": "P065 entry/exit person+temporal+head, settlement, support, thresholds, decoder",
            "no_identity_input": "runtime never reads actor IDs, face IDs, numeric tracker IDs or cross-camera identity; actor/route labels are training-only",
        },
        "protocol": PROTOCOL,
        "gates": {
            "pair": "at least 100 positives/negatives and 30 different-route positives per split; dev AUC >=0.85 and different-route positive vs negative dev AUC >=0.80",
            "event": "selected epoch >0, overall FP+FN reduction >=2, TP nondecreasing, FP/duplicates/wrong-direction nonincreasing, protected-family FP+FN nonincreasing",
        },
        "policy": "Consumed synthetic seeds are information-only. Freeze fresh train/validation/independent seeds before opening fresh worlds if all gates pass. Never select parameters on reviewed real or independent dev.",
        "technical_smoke": smoke,
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _paths().items()},
    }
    base._write_json(FREEZE, payload)
    return payload


def run() -> dict:
    _require_freeze()
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("raw temporal information probe already started")
    if not torch.cuda.is_available():
        raise RuntimeError("raw temporal probe requires laptop CUDA")
    configure_development_environment()
    lower_current_process_priority()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    random.seed(PROTOCOL["model_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="raw-temporal-relation-information-v2"):
        _state("building_consumed_train_dev")
        train_rows = route_labels.build_routed_examples(
            "raw-temporal-consumed-train", seed=PROTOCOL["train_seed"], scale=PROTOCOL["train_scale"],
            counts=PROTOCOL["train_counts"], source_fps=PROTOCOL["source_fps"], workers=PROTOCOL["dataset_workers"],
        )
        dev_rows = route_labels.build_routed_examples(
            "raw-temporal-consumed-dev", seed=PROTOCOL["dev_seed"], scale=PROTOCOL["dev_scale"],
            counts=PROTOCOL["dev_counts"], source_fps=PROTOCOL["source_fps"], workers=PROTOCOL["dataset_workers"],
        )
        _require_freeze()
        source, metadata, digest = base._source_model()
        _state("building_raw_temporal_pairs", train_worlds=len(train_rows), dev_worlds=len(dev_rows))
        train_features, train_labels, train_pop = _pairs(train_rows)
        dev_features, dev_labels, dev_pop = _pairs(dev_rows)
        result: dict[str, Any] = {
            "kind": "passage_raw_temporal_relation_information_v2_result", "schema_version": 1,
            "date": "2026-11-08", "source_p065_sha256": digest,
            "freeze_sha256": sha256_file(FREEZE),
            "train_worlds": len(train_rows), "dev_worlds": len(dev_rows),
            "train_pair_population": train_pop, "dev_pair_population": dev_pop,
            "data_policy": "consumed synthetic only; no reviewed real, no fresh seeds opened",
            "production_action": "none_P065_retained",
        }
        if any(pop["positive"] < PROTOCOL["pair_positive_min"] or pop["negative"] < PROTOCOL["pair_negative_min"] or pop["positive_other_route"] < PROTOCOL["pair_other_route_positive_min"] for pop in (train_pop, dev_pop)):
            result.update(decision="close_insufficient_raw_temporal_pair_population", event_adapter_trained=False)
            base._write_json(RESULT, result)
            _state("completed", decision=result["decision"])
            return result
        _state("training_raw_temporal_pair_encoder", train_pair_population=train_pop, dev_pair_population=dev_pop)
        encoder, head, pair_metrics = _fit_pair(train_features, train_labels, dev_features, dev_labels, device=device, dev_stats=dev_pop)
        result["pair_metrics"] = pair_metrics
        if pair_metrics["dev_auc"] < PROTOCOL["pair_auc_min"] or pair_metrics["different_route_dev_auc"] < PROTOCOL["pair_other_route_auc_min"]:
            result.update(decision="close_raw_temporal_pair_quality", event_adapter_trained=False)
            base._write_json(RESULT, result)
            _state("completed", decision=result["decision"])
            return result
        train_examples = [row.example for row in train_rows]
        dev_examples = [row.example for row in dev_rows]
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        baseline = training.evaluate(source.to(device), dev_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        source.cpu()
        candidate = _candidate(source, encoder, head)
        with torch.inference_mode():
            small = dev_examples[: min(8, len(dev_examples))]
            original = training._logits_for_examples(source, small, device=torch.device("cpu"))
            expanded = training._logits_for_examples(candidate, small, device=torch.device("cpu"))
            parity = max(float((a - b).abs().max()) for a, b in zip(original, expanded, strict=True))
        if parity > 1e-6:
            raise RuntimeError(f"zero raw temporal projection changed P065 logits: {parity}")
        _state("training_raw_temporal_event_adapter", pair_auc=pair_metrics["dev_auc"], other_route_auc=pair_metrics["different_route_dev_auc"], baseline=base._compact(baseline), parity=parity)
        selector = base._selection_key_fn(dev_examples, baseline, thresholds=thresholds, prominence=prominence, device=device)
        candidate, epoch, loss, history = training.train_model(
            train_examples, dev_examples, model_seed=PROTOCOL["model_seed"],
            epochs=PROTOCOL["event_epochs"], batch_size=PROTOCOL["event_batch_size"],
            learning_rate=PROTOCOL["event_learning_rate"], device=device,
            initial_model=candidate, source_preservation_weight=PROTOCOL["event_source_preservation_weight"],
            selection_key_fn=selector,
        )
        comparison = training.evaluate(candidate, dev_examples, thresholds=thresholds, peak_prominence=prominence, device=device)
        gate = base._event_gate(baseline, comparison)
        result.update(
            decision="supports_fresh_raw_temporal_trial" if epoch > 0 and gate["pass"] else "close_raw_temporal_event_path_direction",
            event_adapter_trained=True, zero_adapter_parity=parity,
            selected_event_epoch=epoch, selected_event_dev_loss=loss, event_history=history,
            baseline=base._compact(baseline), candidate=base._compact(comparison), event_gate=gate,
            next_action="Freeze entirely new synthetic train/validation/independent seeds before fresh data" if epoch > 0 and gate["pass"] else "Close representation; do not retune on consumed dev",
        )
        base._write_json(RESULT, result)
        _state("completed", decision=result["decision"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

