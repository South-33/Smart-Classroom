"""Test a direct event-ownership readout instead of changing crossing logits.

P065's source-echo errors persisted after exit-head retraining; a fixed short
source age veto removed duplicates but also removed real crossings. This
experiment learns a *conservative* event-level accept/reject score from causal
support provenance and the previous proposal ledger. It only vetoes P065 exit
events, never creates an event or changes its decoder, support accounting,
entry behavior, checkpoint or other runtime state.

Synthetic actor identity is used only to label frozen P065 proposals during
training. Runtime features use local route IDs for equality only, never their
values; no real identity, face, cross-camera linking or future evidence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.post_crossing_detector_echo import run as echo
from pipeline.passage.experiment.post_handoff_route_churn import run as route
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training import train as scoring
from pipeline.passage.training.crowded_worlds import generate_local_multiplicity_worlds
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import samples_for_world


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "causal-event-owner-v1-freeze-20261108.json"
RESULT = RECEIPTS / "causal-event-owner-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "causal-event-owner-v1-run-state-20261108.json"
MODEL = ROOT / "pipeline/passage/experiment/causal_event_owner/output/selected-v1.pt"
DATE = "2026-11-08"
FEATURES = (
    "confidence", "overflow", "source_snapshot", "destination_snapshot",
    "source_span_3s", "destination_span_3s", "source_confidence", "destination_confidence",
    "source_association_margin", "destination_association_margin",
    "source_abs_normalized_vx", "destination_abs_normalized_vx",
    "source_abs_vh", "destination_abs_vh", "source_height", "destination_height",
    "source_cx", "destination_cx", "source_cy", "destination_cy",
    "source_destination_gap_3s", "evidence_source_gap_3s",
    "prior_same_direction_count_3s", "prior_same_direction_gap_3s",
    "prior_same_source_route", "prior_same_destination_route",
    "prior_same_direction_confidence", "source_birth_backed", "destination_birth_backed",
    "source_masked_replacement", "source_live_count", "destination_live_count",
)
PROTECTED = (
    "dense_crowd", "multi_crossing", "local_multiplicity",
    "continuous_stream", "handoff_robustness", "tangential_edge_transfer",
    "echo_local_exit_single_confuser_clean", "echo_local_exit_single_confuser_ghost",
    "echo_local_double_exit_clean", "echo_local_double_exit_ghost",
    "echo_local_dual_passby_clean", "echo_local_dual_passby_ghost",
)
PROTOCOL = {
    "train_broad_seed": 2026133701,
    "validation_broad_seed": 2026133702,
    "independent_broad_seed": 2026133703,
    "train_echo_seed": 2026133711,
    "validation_echo_seed": 2026133712,
    "independent_echo_seed": 2026133713,
    "model_seed": 2026133721,
    "train_broad_counts": {
        "dense_crowd": 48, "local_multiplicity": 48,
        "multi_crossing": 24, "continuous_stream": 12,
        "handoff_robustness": 8, "tangential_edge_transfer": 12,
    },
    "validation_broad_counts": {
        "dense_crowd": 24, "local_multiplicity": 24,
        "multi_crossing": 12, "continuous_stream": 8,
        "handoff_robustness": 4, "tangential_edge_transfer": 8,
    },
    "independent_broad_counts": {
        "dense_crowd": 24, "local_multiplicity": 24,
        "multi_crossing": 12, "continuous_stream": 8,
        "handoff_robustness": 4, "tangential_edge_transfer": 8,
    },
    "broad_scale": 0.001,
    "broad_fps": [15.0, 20.0, 30.0],
    "dataset_workers": 2,
    "echo_train_worlds": 192,
    "echo_validation_worlds": 96,
    "echo_independent_worlds": 96,
    "echo_frames": 2,
    "epochs": 24,
    "learning_rate": 0.001,
    "weight_decay": 0.001,
    "batch_size": 256,
    "min_train_negative_proposals": 8,
    "min_validation_negative_proposals": 4,
    "auxiliary_dev_auc_min": 0.75,
    "decision_thresholds": [0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995],
    "min_dev_removed_fp": 2,
    "min_dev_removed_duplicates": 2,
    "min_independent_removed_fp": 2,
    "min_independent_removed_duplicates": 1,
    "required_tp_loss": 0,
    "event_history_ms": 3000.0,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "p065": base.SOURCE,
        "echo": Path(echo.__file__),
        "echo_qualified_negative": RECEIPTS / "post-crossing-detector-echo-negative-control-v1-result-20261108.json",
        "source_age_rejected": RECEIPTS / "source-track-ownership-information-v1-result-20261108.json",
        "echo_head_rejected": RECEIPTS / "echo-exit-relearn-v1-result-20261108.json",
        "route": Path(route.__file__),
        "training": ROOT / "pipeline/passage/training/scene_crossing.py",
        "scorer": ROOT / "pipeline/passage/training/train.py",
        "scene": ROOT / "pipeline/passage/scene_crossing.py",
        "curriculum": ROOT / "pipeline/passage/training/curriculum.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    base._write_json(path, payload)


def _require_freeze() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL or frozen["feature_names"] != list(FEATURES):
        raise RuntimeError("causal event owner protocol or input schema changed")
    for name, path in _sources().items():
        if frozen["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"event owner source mutated after freeze: {name}")
    return frozen


def _norm(value: float | None, scale: float, *, signed: bool = False) -> float:
    if value is None or not math.isfinite(float(value)):
        return 0.0
    ratio = float(value) / float(scale)
    return max(-1.0 if signed else 0.0, min(1.0, ratio))


class OwnershipCapture(live.SceneCrossingSettlement):
    """Causal proposal-only readout; no emission suppression during capture."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.feature_rows: list[torch.Tensor] = []
        self.proposal_ledger: list[tuple[str, float, tuple[str, int] | None, tuple[str, int] | None, float]] = []

    def _emit_decoded(self, *, lane_index, decoded, emitted_at_ms, event_timestamp_ms=None, support_pair=None):
        now_ms = float(emitted_at_ms)
        direction = str(decoded.direction)
        prior = [
            row for row in self.proposal_ledger
            if row[0] == direction and 0 <= now_ms - row[1] <= PROTOCOL["event_history_ms"]
        ]

        def endpoint(index: int) -> tuple[Any | None, tuple[str, int] | None, int | None]:
            if support_pair is None:
                return None, None, None
            edge_id = int(support_pair[index])
            lifecycle = self._support_edge_lifecycle.get(edge_id)
            snapshot = self._support_edge_endpoint.get(edge_id)
            key = None if lifecycle is None else (str(lifecycle.slot_id), int(lifecycle.local_track_id))
            return snapshot, key, edge_id

        src, source_key, src_id = endpoint(1)
        dst, destination_key, dst_id = endpoint(3)
        prior_gap = min((now_ms - r[1] for r in prior), default=PROTOCOL["event_history_ms"])
        prior_confidence = max((r[4] for r in prior), default=0.0)
        src_role, dst_role = self._support_roles(direction)

        def val(snapshot, key, name: str) -> float:
            return 0.0 if snapshot is None else float(getattr(snapshot, name)) if getattr(snapshot, name) is not None else 0.0

        data = (
            float(decoded.confidence), float(lane_index != 0),
            float(src is not None), float(dst is not None),
            _norm(val(src, source_key, "observed_span_ms"), 3000.0),
            _norm(val(dst, destination_key, "observed_span_ms"), 3000.0),
            _norm(val(src, source_key, "confidence"), 1.0),
            _norm(val(dst, destination_key, "confidence"), 1.0),
            _norm(val(src, source_key, "association_margin"), 1.0, signed=True),
            _norm(val(dst, destination_key, "association_margin"), 1.0, signed=True),
            _norm(abs(val(src, source_key, "vx_750")) / max(val(src, source_key, "height"), .05) if src else 0.0, 3.0),
            _norm(abs(val(dst, destination_key, "vx_750")) / max(val(dst, destination_key, "height"), .05) if dst else 0.0, 3.0),
            _norm(abs(val(src, source_key, "vh_750")), 3.0),
            _norm(abs(val(dst, destination_key, "vh_750")), 3.0),
            _norm(val(src, source_key, "height"), 1.0),
            _norm(val(dst, destination_key, "height"), 1.0),
            _norm(val(src, source_key, "cx"), 1.0),
            _norm(val(dst, destination_key, "cx"), 1.0),
            _norm(val(src, source_key, "cy"), 1.0),
            _norm(val(dst, destination_key, "cy"), 1.0),
            0.0 if support_pair is None else _norm(float(support_pair[2]) - float(support_pair[0]), 3000.0, signed=True),
            0.0 if support_pair is None else _norm(float(decoded.evidence_timestamp_ms) - float(support_pair[0]), 3000.0, signed=True),
            _norm(len(prior), 4.0),
            _norm(prior_gap, PROTOCOL["event_history_ms"]),
            float(source_key is not None and any(source_key == r[2] for r in prior)),
            float(destination_key is not None and any(destination_key == r[3] for r in prior)),
            prior_confidence,
            float(src_id is not None and src_id in self._birth_backed_arrival_edge_ids),
            float(dst_id is not None and dst_id in self._birth_backed_arrival_edge_ids),
            float(src_id is not None and src_id in self._masked_replacement_edge_ids),
            _norm(self._last_live_count[src_role], live.MAX_PEOPLE),
            _norm(self._last_live_count[dst_role], live.MAX_PEOPLE),
        )
        if len(data) != len(FEATURES):
            raise AssertionError("causal event feature vector contract changed")
        self.feature_rows.append(torch.tensor(data, dtype=torch.float32))
        self.proposal_ledger.append((direction, now_ms, source_key, destination_key, float(decoded.confidence)))
        return super()._emit_decoded(
            lane_index=lane_index, decoded=decoded,
            emitted_at_ms=emitted_at_ms, event_timestamp_ms=event_timestamp_ms,
            support_pair=support_pair,
        )


@torch.inference_mode()
def _capture(example: training.SceneCrossingExample, logits: torch.Tensor, *, thresholds, prominence):
    collector = OwnershipCapture(run_id=example.world_id, thresholds=thresholds, peak_prominence=prominence)
    frames = training._calibration_frames(example)
    if len(frames) != len(logits):
        raise ValueError("event capture logits and time axis differ")
    for index, (frame, probs) in enumerate(zip(frames, torch.sigmoid(logits).tolist(), strict=True)):
        if example.endpoint_edges:
            collector._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        collector.settle_frame(frame, probs)
    if frames:
        collector.flush(float(frames[-1].timestamp_ms) + collector.settle_ms)
    events = tuple(settled_events_from_snapshot({"events": list(collector._events)}, stream_id=example.world_id))
    if len(events) != len(collector.feature_rows):
        raise AssertionError("event features and emission count differ")
    return events, tuple(collector.feature_rows)


def _model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(len(FEATURES), 48), nn.ReLU(),
        nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1),
    )


def _broad(split: str, seed: int, counts: Mapping[str, int]):
    return training.build_examples(
        split=split, seed=seed, scale=PROTOCOL["broad_scale"],
        multi_crossing=counts["multi_crossing"],
        continuous_stream=counts["continuous_stream"],
        local_multiplicity=counts["local_multiplicity"],
        handoff_robustness=counts["handoff_robustness"],
        dense_crowd=counts["dense_crowd"],
        tangential_edge_transfer=counts["tangential_edge_transfer"],
        source_fps_values=PROTOCOL["broad_fps"],
        dataset_workers=PROTOCOL["dataset_workers"],
    )


def _echo_examples(split: str, seed: int, count: int):
    worlds = generate_local_multiplicity_worlds(count, split=split, base_seed=seed)
    result: list[training.SceneCrossingExample] = []
    totals = defaultdict(int)
    for index, world in enumerate(worlds):
        if world.pattern not in {"local_exit_single_confuser", "local_double_exit", "local_dual_passby"}:
            continue
        item = CurriculumWorld(family=world.pattern, world=world)
        built = samples_for_world(item, retain_scorer_labels=True, start_observe_seconds=1.0)
        if built.tape is None:
            raise RuntimeError("echo owner sample has no runtime tape")
        truth = scoring._truth_events(item)
        actor = next((row.actor_id for row in truth if row.direction == "exit"), None)
        if actor is None:
            actor = next(p.actor_id for p in world.actors if p.scenario == "inside_passby")
        destination = actor
        if not any(row.get("actor_id") == actor and row.get("camera_role") == "outside" for row in built.scorer_labels):
            destination = next((p.actor_id for p in world.actors if p.scenario == "hall_passby"), "")
        for arm in ("clean", "ghost"):
            tape, meta = echo._inject(
                built.tape, built.scorer_labels, actor=actor, destination_actor=destination,
                echo_frames=0 if arm == "clean" else PROTOCOL["echo_frames"],
                destination_rebirth=False,
            )
            example = route._example(item, tape, built.observable_event_keys)
            id_ = f"{example.world_id}:owner_{arm}"
            truth_ = tuple(replace(row, world_id=id_) for row in example.truth_events)
            observable = frozenset(
                new.key for old, new in zip(example.truth_events, truth_, strict=True)
                if old.key in example.observable_event_keys
            )
            result.append(replace(
                example, world_id=id_, family=f"echo_{world.pattern}_{arm}",
                truth_events=truth_, observable_event_keys=observable,
            ))
            totals[f"{world.pattern}_{arm}"] += 1
            if arm == "ghost" and meta.get("ghost_frames") == PROTOCOL["echo_frames"]:
                totals[f"{world.pattern}_eligible_ghost"] += 1
        if (index + 1) % 48 == 0:
            print(json.dumps({"phase": "owner_echo_build", "split": split, "worlds": index + 1, "total": count}), flush=True)
    return result, dict(totals)


def _split(split: str, broad_seed: int, echo_seed: int, counts: Mapping[str, int], echo_count: int):
    broad = _broad(f"{split}-broad", broad_seed, counts)
    ghost, echo_info = _echo_examples(f"{split}-echo", echo_seed, echo_count)
    examples = [*broad, *ghost]
    if len({e.world_id for e in examples}) != len(examples):
        raise AssertionError("duplicate stream keys across owner split")
    return examples, {"broad_worlds": len(broad), "echo_examples": len(ghost), "echo_population": echo_info}


def _parity_smoke() -> dict:
    model, metadata, digest = base._source_model()
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    worlds = generate_local_multiplicity_worlds(6, split="causal-event-owner-technical-smoke", base_seed=2026133790)
    population = 0
    for index in (1, 3, 5):
        world = worlds[index]
        item = CurriculumWorld(family=world.pattern, world=world)
        generated = samples_for_world(item, start_observe_seconds=1.0, retain_scorer_labels=True)
        if generated.tape is None:
            raise RuntimeError("event owner smoke lost synthetic tape")
        example = route._example(item, generated.tape, generated.observable_event_keys)
        logits = training._logits_for_examples(model, [example], device=torch.device("cpu"))[0]
        captured, features = _capture(example, logits, thresholds=thresholds, prominence=prominence)
        expected = training._events_for_logits(example, logits, thresholds=thresholds, peak_prominence=prominence)
        if captured != expected:
            raise RuntimeError("event owner proposal capture changed frozen P065 events")
        if any(len(row) != len(FEATURES) or not bool(torch.isfinite(row).all()) for row in features):
            raise RuntimeError("event owner feature shape or finite contract broke")
        population += len(captured)
    if not population:
        raise RuntimeError("event owner smoke produced no events")
    return {"p065_sha256": digest, "worlds": 3, "proposal_count": population,
            "all_proposals_match_original_p065": True, "feature_dim": len(FEATURES)}


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, MODEL)):
        raise RuntimeError("event owner experiment is already frozen or started")
    age = json.loads(_sources()["source_age_rejected"].read_text(encoding="utf-8"))
    echo_head = json.loads(_sources()["echo_head_rejected"].read_text(encoding="utf-8"))
    negative = json.loads(_sources()["echo_qualified_negative"].read_text(encoding="utf-8"))
    if (
        age.get("decision") != "close_short_source_age_ownership_rule"
        or echo_head.get("decision") != "reject_echo_exit_relearn_before_independent"
        or negative.get("decision") != "supports_qualified_synthetic_echo_ownership_training_family"
    ):
        raise RuntimeError("prior owner and echo research does not authorize this new probe")
    smoke = _parity_smoke()
    payload = {
        "kind": "passage_causal_event_owner_v1_freeze", "schema_version": 1,
        "date": DATE, "status": "frozen_before_fresh_synthetic_generation",
        "question": "Can an event-level learned source/destination lifecycle ownership score suppress P065 duplicate exits without any loss of true crossings?",
        "architecture": "Frozen P065 logits, support and settlement. A 32D causal proposal token of confidence, lane, source/destination endpoint lifetimes/motion, support timing, nearby event proposals and same-local-route equality; 32->48->24->1 ReLU MLP emits a veto probability only for exit proposals. The numeric route ID is never a feature.",
        "protocol": PROTOCOL,
        "feature_names": list(FEATURES),
        "supervision": "Synthetic truth labels each already-settled P065 event as matched or unmatched. No hindsight or synthetic actor IDs enter the model; features are computed just before each baseline event emission, with a causal proposal ledger, not an accepted-event ledger.",
        "validation_selection": "Choose classifier epoch by validation AUC, then choose among fixed veto thresholds only if no TP lost, FP and duplicates each decrease by >=2, no wrong-direction increase, and no protected-family FP+FN increase. Never retrain or choose thresholds on independent dev.",
        "independent_requirement": "On separately generated independent synthetic worlds, FP decrease >=2, duplicates decrease >=1, zero TP loss, no wrong-direction increase, no protected-family FP+FN increase; no reviewed real or deployment before pass.",
        "limitations": "A veto cannot increase recall and is a limited precision intervention. A passing batch-replay prototype still needs a production incremental parity implementation and reviewed-real veto before deployment.",
        "no_identity_data": True,
        "training_hardware": "laptop_only",
        "production_action": "none_P065_retained",
        "technical_smoke": smoke,
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
    }
    _write(FREEZE, payload)
    return payload


@torch.inference_mode()
def _cache(model: nn.Module, examples, *, thresholds, prominence, device) -> tuple[list[dict], dict]:
    cache: list[dict] = []
    stats = defaultdict(int)
    for index, example in enumerate(examples):
        logits = training._logits_for_examples(model, [example], device=device)[0]
        events, features = _capture(example, logits, thresholds=thresholds, prominence=prominence)
        matches, matched, _truth = scoring._match_events_to_truth(
            events, example.truth_events, event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        del matches
        label = torch.tensor(
            [float(i not in matched) for i in range(len(events))],
            dtype=torch.float32,
        )
        rows = torch.stack(features) if features else torch.zeros((0, len(FEATURES)))
        cache.append({"example": example, "events": events, "features": rows, "labels": label})
        stats["worlds"] += 1
        stats["proposals"] += len(events)
        stats["matched"] += len(matched)
        stats["unmatched"] += len(events) - len(matched)
        for i, event in enumerate(events):
            if event.direction != "exit":
                continue
            stats["exit_proposals"] += 1
            stats["exit_false"] += int(i not in matched)
        if (index + 1) % 60 == 0:
            print(json.dumps({"phase": "owner_capture", "completed": index + 1,
                              "total": len(examples), "proposals": stats["proposals"]}), flush=True)
    return cache, dict(sorted(stats.items()))


def _training_rows(cache: Sequence[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    features, labels = [], []
    for row in cache:
        indices = [i for i, event in enumerate(row["events"]) if event.direction == "exit"]
        if indices:
            features.append(row["features"][indices])
            labels.append(row["labels"][indices])
    if not features:
        return torch.empty((0, len(FEATURES))), torch.empty((0,))
    return torch.cat(features), torch.cat(labels)


def _auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    false = scores[labels >= 0.5]
    true = scores[labels < 0.5]
    if not len(false) or not len(true):
        return 0.5
    return float(((false[:, None] > true[None, :]).float() + .5 * (false[:, None] == true[None, :]).float()).mean())


def _fit(train_cache: Sequence[dict], dev_cache: Sequence[dict], *, device) -> tuple[nn.Module, dict]:
    train_x, train_y = _training_rows(train_cache)
    dev_x, dev_y = _training_rows(dev_cache)
    if int(train_y.sum()) < PROTOCOL["min_train_negative_proposals"] or int(dev_y.sum()) < PROTOCOL["min_validation_negative_proposals"]:
        raise ValueError("insufficient false P065 proposals for a direct ownership classifier")
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    model = _model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PROTOCOL["learning_rate"], weight_decay=PROTOCOL["weight_decay"])
    # The rare false-event class must contribute to training. This weighting is
    # computed on training data only, never on validation or independent dev.
    pos_weight = torch.tensor([int((train_y == 0).sum()) / max(1, int(train_y.sum()))], device=device).clamp(max=30.0)
    validation_pos_weight = pos_weight.detach().cpu()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_x, train_y),
        batch_size=PROTOCOL["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(PROTOCOL["model_seed"]),
    )
    best_key: tuple[float, float] | None = None
    best_state = None
    history = []
    for epoch in range(1, PROTOCOL["epochs"] + 1):
        model.train()
        sum_loss = 0.0
        for features, labels in loader:
            x, y = features.to(device), labels.to(device)
            prediction = model(x).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(prediction, y, pos_weight=pos_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            sum_loss += float(loss.detach()) * len(features)
        model.eval()
        with torch.no_grad():
            predictions = torch.cat([model(x.to(device)).squeeze(-1).cpu() for x in dev_x.split(2048)])
        loss = float(nn.functional.binary_cross_entropy_with_logits(predictions, dev_y, pos_weight=validation_pos_weight))
        auc = _auc(dev_y, torch.sigmoid(predictions))
        row = {"epoch": epoch, "train_loss": sum_loss / len(train_x),
               "dev_loss": loss, "dev_auc": auc}
        history.append(row)
        key = (-auc, loss)
        if best_key is None or key < best_key:
            best_key = key
            best_state = (epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if epoch % 4 == 0 or epoch == 1:
            print(json.dumps({"phase": "owner_fit", **row}), flush=True)
    if best_state is None:
        raise RuntimeError("owner fit selected no epoch")
    model.cpu().load_state_dict(best_state[1])
    model.eval()
    return model, {
        "selected_epoch": best_state[0],
        "dev_auc": -best_key[0],
        "dev_loss": best_key[1],
        "train_exit_count": len(train_x),
        "dev_exit_count": len(dev_x),
        "train_false_exit_count": int(train_y.sum()),
        "dev_false_exit_count": int(dev_y.sum()),
        "history": history,
    }


@torch.inference_mode()
def _probabilities(model: nn.Module, cache: Sequence[dict]) -> list[torch.Tensor]:
    model.eval()
    output = []
    for row in cache:
        if len(row["features"]):
            output.append(torch.sigmoid(model(row["features"]).squeeze(-1)))
        else:
            output.append(torch.empty(0))
    return output


def _score(cache: Sequence[dict], probabilities: Sequence[torch.Tensor] | None, threshold: float | None, *, family: str | None = None) -> dict:
    events = []
    examples = []
    for row, scores in zip(cache, probabilities if probabilities is not None else (None for _ in cache), strict=True):
        example = row["example"]
        if family is not None and example.family != family:
            continue
        examples.append(example)
        for i, event in enumerate(row["events"]):
            if scores is not None and threshold is not None and event.direction == "exit" and float(scores[i]) >= threshold:
                continue
            events.append(event)
    return scoring._score_settled_events(
        events,
        truth_events=[truth for example in examples for truth in example.truth_events],
        observable_event_keys={key for example in examples for key in example.observable_event_keys},
        family_by_stream={example.world_id: example.family for example in examples},
        event_association_ms=scoring.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _comparison(cache, scores, *, threshold: float, required_fp: int, required_duplicates: int):
    baseline = _score(cache, None, None)
    candidate = _score(cache, scores, threshold)
    before = baseline["confusion"]
    after = candidate["confusion"]
    families = sorted({row["example"].family for row in cache})
    family_comparison = {}
    for family in families:
        initial = _score(cache, None, None, family=family)
        changed = _score(cache, scores, threshold, family=family)
        a, b = initial["confusion"], changed["confusion"]
        family_comparison[family] = {
            "tp_delta": int(b["tp"] - a["tp"]),
            "fp_delta": int(b["fp"] - a["fp"]),
            "fn_delta": int(b["fn"] - a["fn"]),
            "duplicates_delta": int(changed["duplicates"] - initial["duplicates"]),
        }
    checks = {
        "no_tp_loss": after["tp"] >= before["tp"],
        "fp_reduction": before["fp"] - after["fp"] >= required_fp,
        "duplicate_reduction": baseline["duplicates"] - candidate["duplicates"] >= required_duplicates,
        "no_wrong_direction_increase": candidate["wrong_direction"] <= baseline["wrong_direction"],
        "protected_family_error": all(
            row["fp_delta"] + row["fn_delta"] <= 0
            for name, row in family_comparison.items() if name in PROTECTED
        ),
    }
    return {
        "pass": all(checks.values()), "checks": checks,
        "baseline": base._compact(baseline), "candidate": base._compact(candidate),
        "fp_removed": int(before["fp"] - after["fp"]),
        "duplicates_removed": int(baseline["duplicates"] - candidate["duplicates"]),
        "tp_lost": int(before["tp"] - after["tp"]),
        "family_deltas": family_comparison,
        "vetoed_events": sum(
            sum(e.direction == "exit" and float(scores[i]) >= threshold for i, e in enumerate(row["events"]))
            for row, scores in zip(cache, scores, strict=True)
        ),
    }


def run() -> dict:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, MODEL)):
        raise RuntimeError("event owner v1 already started")
    if not torch.cuda.is_available():
        raise RuntimeError("direct event owner trial requires laptop CUDA")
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
    with exclusive_heavy_job(ROOT, action="causal-event-owner-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_fresh_train_validation"})
        train, train_info = _split(
            "causal-event-owner-v1-train", PROTOCOL["train_broad_seed"],
            PROTOCOL["train_echo_seed"], PROTOCOL["train_broad_counts"], PROTOCOL["echo_train_worlds"],
        )
        dev, dev_info = _split(
            "causal-event-owner-v1-validation", PROTOCOL["validation_broad_seed"],
            PROTOCOL["validation_echo_seed"], PROTOCOL["validation_broad_counts"], PROTOCOL["echo_validation_worlds"],
        )
        _require_freeze()
        source, metadata, digest = base._source_model()
        thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "capturing_fresh_p065_event_proposals",
                            "train_info": train_info, "validation_info": dev_info})
        source.to(device)
        train_cache, train_population = _cache(source, train, thresholds=thresholds, prominence=prominence, device=device)
        dev_cache, dev_population = _cache(source, dev, thresholds=thresholds, prominence=prominence, device=device)
        source.cpu()
        result: dict[str, Any] = {
            "kind": "passage_causal_event_owner_v1_result", "schema_version": 1,
            "date": DATE, "source_p065_sha256": digest, "freeze_sha256": sha256_file(FREEZE),
            "train_info": train_info, "validation_info": dev_info,
            "train_proposal_population": train_population,
            "validation_proposal_population": dev_population,
            "production_action": "none_P065_retained",
            "data_policy": "synthetic-only: independent unopened until validation gates; no reviewed-real labels",
        }
        if train_population["exit_false"] < PROTOCOL["min_train_negative_proposals"] or dev_population["exit_false"] < PROTOCOL["min_validation_negative_proposals"]:
            result.update(decision="close_insufficient_event_proposal_negatives", independent_generated=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result
        _write(RUN_STATE, {"date": DATE, "stage": "training_direct_event_owner", "train_proposals": train_population, "validation_proposals": dev_population})
        verifier, fit = _fit(train_cache, dev_cache, device=device)
        result["fit"] = fit
        if fit["dev_auc"] < PROTOCOL["auxiliary_dev_auc_min"]:
            result.update(decision="close_direct_event_owner_low_auc", independent_generated=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result
        dev_scores = _probabilities(verifier, dev_cache)
        diagnostics = [
            {"threshold": threshold, **_comparison(
                dev_cache, dev_scores, threshold=threshold,
                required_fp=PROTOCOL["min_dev_removed_fp"],
                required_duplicates=PROTOCOL["min_dev_removed_duplicates"],
            )}
            for threshold in PROTOCOL["decision_thresholds"]
        ]
        passed = [row for row in diagnostics if row["pass"]]
        selected = (
            max(passed, key=lambda row: (row["fp_removed"], row["duplicates_removed"], row["threshold"]))
            if passed else None
        )
        result.update(validation_threshold_trials=diagnostics, selected_threshold=None if selected is None else selected["threshold"])
        if selected is None:
            result.update(decision="close_direct_event_owner_unsafe_on_fresh_validation", independent_generated=False,
                          next_action="Do not tune classifier architecture or veto threshold on consumed validation")
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result

        _write(RUN_STATE, {"date": DATE, "stage": "generating_unopened_independent_dev", "selected_threshold": selected["threshold"], "validation_gate": selected["checks"]})
        independent, independent_info = _split(
            "causal-event-owner-v1-independent", PROTOCOL["independent_broad_seed"],
            PROTOCOL["independent_echo_seed"], PROTOCOL["independent_broad_counts"], PROTOCOL["echo_independent_worlds"],
        )
        source_ind, _metadata, source_digest = base._source_model()
        if source_digest != digest:
            raise RuntimeError("independent P065 source changed")
        independent_cache, independent_population = _cache(
            source_ind.to(device), independent, thresholds=thresholds, prominence=prominence, device=device,
        )
        independent_scores = _probabilities(verifier, independent_cache)
        independent_gate = _comparison(
            independent_cache, independent_scores, threshold=selected["threshold"],
            required_fp=PROTOCOL["min_independent_removed_fp"],
            required_duplicates=PROTOCOL["min_independent_removed_duplicates"],
        )
        accepted = independent_gate["pass"]
        result.update(
            decision="supports_causal_event_owner_for_runtime_integration" if accepted else "reject_direct_event_owner_on_independent",
            independent_generated=True,
            independent_info=independent_info,
            independent_population=independent_population,
            independent_gate=independent_gate,
            next_action="If accepted, freeze model and implement incremental runtime parity before reviewed-real regression; if rejected, close architecture without retuning",
        )
        if accepted:
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": verifier.state_dict(), "feature_names": FEATURES,
                        "threshold": selected["threshold"], "freeze_sha256": sha256_file(FREEZE)}, MODEL)
            result["prototype_path"] = str(MODEL.relative_to(ROOT)).replace("\\", "/")
            result["prototype_sha256"] = sha256_file(MODEL)
        _write(RESULT, result)
        _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

