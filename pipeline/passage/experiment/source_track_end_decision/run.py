"""Synthetic-only balanced source-track-end exit information probe.

The probe keeps camera-local tracks separate through the readout.  Local tracker
IDs are routing keys only; their numeric values never enter a tensor.  Synthetic
actor identity is used only after feature construction to label whether an
inside-camera source-track retirement belongs to a physical exit.

This is an information gate, not a Passage runtime or rescue path. Each source-track
end contributes one classifier decision, avoiding the rejected continuous tick-emission
path. A pass only authorizes a separately frozen runtime event proposal experiment on
fresh seeds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/source-track-end-decision-information-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/source-track-end-decision-information-result-20261104.json"

DEBUG_SEED = 2026112390
PROTOCOL = {
    "train_seed": 2026112301,
    "dev_seed": 2026112302,
    "model_seed": 2026112303,
    "train_scale": 0.001,
    "dev_scale": 0.001,
    "train_counts": {
        "multi_crossing": 48,
        "continuous_stream": 24,
        "local_multiplicity": 96,
        "handoff_robustness": 16,
        "dense_crowd": 64,
        "tangential_edge_transfer": 32,
    },
    "dev_counts": {
        "multi_crossing": 24,
        "continuous_stream": 12,
        "local_multiplicity": 48,
        "handoff_robustness": 8,
        "dense_crowd": 40,
        "tangential_edge_transfer": 24,
    },
    "source_fps": (15.0, 20.0, 30.0),
    "track_dilations": (1, 2, 4, 8),
    "hidden_dim": 64,
    "epochs": 10,
    "batch_size": 64,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "validation_modulus": 5,
    "dataset_workers": 2,
}

ACCEPTANCE = {
    "overall_ap_min": 0.90,
    "overall_auc_min": 0.95,
    "overall_ap_gain_over_p065_min": 0.10,
    "local_multiplicity_ap_min": 0.85,
    "dense_crowd_ap_min": 0.80,
    "tangential_ap_min": 0.85,
    "zero_validation_fp_dev_fp_max": 0,
    "zero_validation_fp_dev_tp_min": 6,
    "failure": "Reject before event-slot runtime integration. Do not retune these dev seeds.",
}


@dataclass(slots=True)
class RoutedWorld:
    world_id: str
    family: str
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    routes: torch.Tensor
    source_candidates: tuple[tuple[int, int], ...]  # (route label, 0/1 exit label)


@dataclass(slots=True)
class Candidate:
    world_id: str
    family: str
    track: torch.Tensor  # [time,32] frozen P065 person embeddings
    scene: torch.Tensor  # [96] frozen P065 exit hidden at final represented tick
    baseline_score: float
    label: int


class RoutedCollector:
    """Exact P065 feature stream plus a non-feature local-route sidecar."""
    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.frames: list[live.SceneCrossingFrame] = []
        self.routes: list[torch.Tensor] = []
        self._latest_routes: dict[str, tuple[float, torch.Tensor]] = {}
        self.route_labels: dict[tuple[str, str, int], int] = {}
        self._next_route = 0

    def _label(self, role: str, slot_id: str, track_id: int) -> int:
        key = (str(role), str(slot_id), int(track_id))
        value = self.route_labels.get(key)
        if value is None:
            value = self._next_route
            self._next_route += 1
            self.route_labels[key] = value
        return value

    def _route_row(
        self, *, slot_id: str, camera_role: str, timestamp_ms: float,
        person_tracks: Sequence[Any], tracker_lifecycle: Mapping[str, Any],
    ) -> torch.Tensor:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(max(0, track.bbox[2] - track.bbox[0]) * max(0, track.bbox[3] - track.bbox[1])),
            ),
        )[: live.MAX_PEOPLE]
        keys: list[tuple[str, int]] = [(str(slot_id), int(track.track_id)) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            lost_candidates: list[tuple[float, tuple[str, int]]] = []
            for track_id in tracker_lifecycle.get("lost_track_ids") or ():
                key = (str(slot_id), int(track_id))
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                age_ms = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost_candidates.append((age_ms, key))
            lost_candidates.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend(key for _age, key in lost_candidates[: live.MAX_PEOPLE - len(keys)])
        route = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, (slot, track_id) in enumerate(keys):
            route[index] = self._label(camera_role, slot, track_id)
        return route

    def observe_stream(
        self, *, slot_id, camera_role, timestamp_ms, frame_index, frame_size,
        person_tracks, tracker_lifecycle,
    ) -> None:
        del frame_index
        self.features.observe_stream(
            slot_id=slot_id, camera_role=camera_role, timestamp_ms=timestamp_ms,
            frame_size=frame_size, person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )
        self._latest_routes[str(camera_role)] = (
            float(timestamp_ms),
            self._route_row(
                slot_id=slot_id, camera_role=camera_role, timestamp_ms=timestamp_ms,
                person_tracks=person_tracks, tracker_lifecycle=tracker_lifecycle,
            ),
        )

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        routes = torch.full((len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long)
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            routed = self._latest_routes.get(role)
            if latest is None or routed is None:
                continue
            age_ms = max(0.0, float(timestamp_ms) - float(latest.timestamp_ms))
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(routed[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("routing sidecar source timestamp diverged")
            routes[role_index] = routed[1]
            if int((routes[role_index] >= 0).sum()) != int(frame.people_mask[role_index].sum()):
                raise AssertionError("routing sidecar changed P065 packed population")
        self.frames.append(frame)
        self.routes.append(routes)

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _routed_world_for_item(item) -> RoutedWorld:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("source-track world did not retain runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("source-track feature clock emitted no frames")

    candidates: list[tuple[int, int]] = []
    seen_routes: set[int] = set()
    for sample in build.samples:
        if sample.camera_role != "inside" or sample.boundary != "end":
            continue
        matches = [
            route for (role, _slot, track_id), route in collector.route_labels.items()
            if role == "inside" and track_id == int(sample.local_track_id)
        ]
        if len(matches) != 1:
            continue
        route = matches[0]
        if route in seen_routes:
            continue
        seen_routes.add(route)
        label = int(sample.label == 1 and sample.crossing_direction == "exit")
        candidates.append((route, label))

    return RoutedWorld(
        world_id=str(item.world.world_id), family=str(item.family),
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in collector.frames]),
        routes=torch.stack(collector.routes), source_candidates=tuple(candidates),
    )


def _items(split: str, *, seed: int, scale: float, counts: Mapping[str, int]):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"]) for item in items]


def _build(prefix: str) -> list[RoutedWorld]:
    items = _items(
        split=f"source-track-end-decision-{prefix}",
        seed=int(PROTOCOL[f"{prefix}_seed"]),
        scale=float(PROTOCOL[f"{prefix}_scale"]),
        counts=PROTOCOL[f"{prefix}_counts"],
    )
    workers = int(PROTOCOL["dataset_workers"])
    if workers <= 1:
        return [_routed_world_for_item(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
        return list(pool.map(_routed_world_for_item, items, chunksize=1))


def _last_contiguous_segment(coordinates: torch.Tensor) -> torch.Tensor:
    if not len(coordinates):
        return coordinates
    start = len(coordinates) - 1
    while start > 0 and int(coordinates[start, 0]) == int(coordinates[start - 1, 0]) + 1:
        start -= 1
    return coordinates[start:]


@torch.inference_mode()
def _prepare_candidates(
    base: live.SceneCrossingDirectionalModel,
    worlds: Sequence[RoutedWorld], *, device: torch.device,
) -> list[Candidate]:
    base = base.to(device).eval()
    inside_index = live.CAMERA_ROLES.index("inside")
    output: list[Candidate] = []
    for world in worlds:
        people = world.people.unsqueeze(0).to(device)
        mask = world.people_mask.unsqueeze(0).to(device)
        meta = world.camera_meta.unsqueeze(0).to(device)
        encoded = base.exit_expert.person(people)[0].cpu()
        scene = base.exit_expert._forward_hidden(people, mask, meta)[0].cpu()
        logits = base.exit_expert(people, mask, meta)[0, :, 1, :].cpu()
        for route, label in world.source_candidates:
            coordinates = (world.routes[:, inside_index] == int(route)).nonzero(as_tuple=False)
            segment = _last_contiguous_segment(coordinates)
            if not len(segment):
                continue
            track = torch.stack([
                encoded[int(t), inside_index, int(person)] for t, person in segment.tolist()
            ])
            final_tick = int(segment[-1, 0])
            output.append(Candidate(
                world_id=world.world_id, family=world.family, track=track,
                scene=scene[final_tick],
                baseline_score=float(torch.sigmoid(logits[final_tick]).max()),
                label=int(label),
            ))
    return output


class SourceHypothesisHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.track_temporal = nn.ModuleList(
            live.CausalConvBlock(live.PERSON_EMBED_DIM, dilation)
            for dilation in PROTOCOL["track_dilations"]
        )
        self.head = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM + live.JOINT_DIM, int(PROTOCOL["hidden_dim"])),
            nn.ReLU(),
            nn.Linear(int(PROTOCOL["hidden_dim"]), 1),
        )

    def forward_one(self, track: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        value = track.transpose(0, 1).unsqueeze(0)
        for block in self.track_temporal:
            value = block(value)
        track_state = value[0, :, -1]
        return self.head(torch.cat((track_state, scene), dim=-1)).squeeze(-1)

    def forward_batch(self, candidates: Sequence[Candidate], device: torch.device) -> torch.Tensor:
        return torch.stack([
            self.forward_one(candidate.track.to(device), candidate.scene.to(device))
            for candidate in candidates
        ])


def _split_train(candidates: Sequence[Candidate]) -> tuple[list[Candidate], list[Candidate]]:
    by_world: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_world[candidate.world_id].append(candidate)
    validation_worlds = {
        world_id for world_id in by_world
        if int(hashlib.sha256(world_id.encode()).hexdigest()[:8], 16) % int(PROTOCOL["validation_modulus"]) == 0
    }
    if not validation_worlds:
        validation_worlds.add(sorted(by_world)[0])
    fit = [candidate for candidate in candidates if candidate.world_id not in validation_worlds]
    validation = [candidate for candidate in candidates if candidate.world_id in validation_worlds]
    if not fit or not validation:
        raise RuntimeError("source-hypothesis fit/validation split is empty")
    return fit, validation


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool(); positives = int(labels.sum()); negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores, descending=False, stable=True)
    sorted_scores = scores[order]; sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    ends = torch.cumsum(counts, dim=0).to(torch.float64); starts = ends - counts.to(torch.float64) + 1.0
    ranks = (starts + ends) * 0.5; groups = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positive_counts = torch.zeros(len(counts), dtype=torch.float64); positive_counts.scatter_add_(0, groups, sorted_labels)
    rank_sum = float((ranks * positive_counts).sum())
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def _ap(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool(); positives = int(labels.sum())
    if positives == 0:
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_scores = scores[order]; sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    groups = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positive_counts = torch.zeros(len(counts), dtype=torch.float64); positive_counts.scatter_add_(0, groups, sorted_labels)
    cumulative_positive = torch.cumsum(positive_counts, dim=0)
    precision = cumulative_positive / torch.cumsum(counts, dim=0).to(torch.float64)
    return float((precision * positive_counts).sum() / positives)


def _metrics(candidates: Sequence[Candidate], scores: torch.Tensor, threshold: float | None = None) -> dict[str, Any]:
    families = sorted({candidate.family for candidate in candidates})
    labels = torch.tensor([candidate.label for candidate in candidates], dtype=torch.bool)

    def summary(indices: list[int]) -> dict[str, Any]:
        local_scores = scores[indices]; local_labels = labels[indices]
        row: dict[str, Any] = {
            "candidates": len(indices), "positives": int(local_labels.sum()),
            "auc": _auc(local_scores, local_labels), "ap": _ap(local_scores, local_labels),
        }
        if threshold is not None:
            predicted = local_scores >= float(threshold)
            row.update(
                tp=int((predicted & local_labels).sum()),
                fp=int((predicted & ~local_labels).sum()),
                fn=int((~predicted & local_labels).sum()),
            )
        return row

    result = {"overall": summary(list(range(len(candidates)))), "by_family": {}}
    for family in families:
        indices = [index for index, candidate in enumerate(candidates) if candidate.family == family]
        result["by_family"][family] = summary(indices)
    return result


def _zero_fp_threshold(candidates: Sequence[Candidate], scores: torch.Tensor) -> float:
    negatives = scores[torch.tensor([candidate.label == 0 for candidate in candidates])]
    if not len(negatives):
        raise RuntimeError("validation source hypotheses contain no negatives")
    maximum = negatives.max()
    return float(torch.nextafter(maximum, torch.tensor(float("inf"), dtype=maximum.dtype)))


def _train(candidates: Sequence[Candidate], *, device: torch.device):
    fit, validation = _split_train(candidates)
    positives = sum(candidate.label for candidate in fit); negatives = len(fit) - positives
    if positives < 2 or negatives < 2:
        raise RuntimeError(f"insufficient source-hypothesis train population: {positives=} {negatives=}")
    pos_weight = min(12.0, math.sqrt(negatives / positives))
    torch.manual_seed(int(PROTOCOL["model_seed"])); random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda": torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    head = SourceHypothesisHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(PROTOCOL["learning_rate"]), weight_decay=float(PROTOCOL["weight_decay"]))
    history = []; best_epoch = 0; best_loss = float("inf"); best_state = deepcopy(head.state_dict())
    rng = random.Random(int(PROTOCOL["model_seed"]))
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        order = list(range(len(fit))); rng.shuffle(order); head.train(); total = 0.0; batches = 0
        for start in range(0, len(order), int(PROTOCOL["batch_size"])):
            batch = [fit[index] for index in order[start:start + int(PROTOCOL["batch_size"])]]
            logits = head.forward_batch(batch, device)
            labels = torch.tensor([candidate.label for candidate in batch], dtype=torch.float32, device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
            )
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0); optimizer.step()
            total += float(loss.detach()); batches += 1
        head.eval()
        with torch.inference_mode():
            val_logits = head.forward_batch(validation, device)
            val_labels = torch.tensor([candidate.label for candidate in validation], dtype=torch.float32, device=device)
            val_loss = float(torch.nn.functional.binary_cross_entropy_with_logits(
                val_logits, val_labels,
                pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device),
            ))
        history.append({"epoch": epoch, "train_loss": total / max(1, batches), "validation_loss": val_loss})
        print(json.dumps({"phase": "source_hypothesis_train", **history[-1]}), flush=True)
        if val_loss < best_loss - 1e-12:
            best_loss = val_loss; best_epoch = epoch; best_state = deepcopy(head.state_dict())
    head.load_state_dict(best_state); head.eval()
    with torch.inference_mode():
        validation_scores = torch.sigmoid(head.forward_batch(validation, device)).cpu()
    threshold = _zero_fp_threshold(validation, validation_scores)
    validation_metrics = _metrics(validation, validation_scores, threshold)
    return head, best_epoch, history, threshold, validation_metrics, pos_weight


@torch.inference_mode()
def _scores(head: SourceHypothesisHead, candidates: Sequence[Candidate], device: torch.device) -> torch.Tensor:
    head.eval(); return torch.sigmoid(head.forward_batch(candidates, device)).cpu()


def _accept(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    overall = candidate["overall"]; local = candidate["by_family"].get("local_multiplicity", {})
    dense = candidate["by_family"].get("dense_crowd", {}); tangent = candidate["by_family"].get("tangential_edge_transfer", {})
    checks = {
        "overall_ap": (overall.get("ap") or 0.0) >= ACCEPTANCE["overall_ap_min"],
        "overall_auc": (overall.get("auc") or 0.0) >= ACCEPTANCE["overall_auc_min"],
        "overall_ap_gain": (
            baseline["overall"].get("ap") is not None and overall.get("ap") is not None
            and overall["ap"] - baseline["overall"]["ap"] >= ACCEPTANCE["overall_ap_gain_over_p065_min"]
        ),
        "local_multiplicity_ap": (local.get("ap") or 0.0) >= ACCEPTANCE["local_multiplicity_ap_min"],
        "dense_crowd_ap": (dense.get("ap") or 0.0) >= ACCEPTANCE["dense_crowd_ap_min"],
        "tangential_ap": (tangent.get("ap") or 0.0) >= ACCEPTANCE["tangential_ap_min"],
        "zero_validation_fp_dev_fp": int(overall.get("fp", 10**9)) <= ACCEPTANCE["zero_validation_fp_dev_fp_max"],
        "zero_validation_fp_dev_tp": int(overall.get("tp", 0)) >= ACCEPTANCE["zero_validation_fp_dev_tp_min"],
    }
    return {"pass": all(checks.values()), "checks": checks}


def _population_summary(worlds: Sequence[RoutedWorld]) -> dict[str, Any]:
    families: dict[str, dict[str, int]] = defaultdict(lambda: {"candidates": 0, "positives": 0})
    for world in worlds:
        families[world.family]["candidates"] += len(world.source_candidates)
        families[world.family]["positives"] += sum(label for _route, label in world.source_candidates)
    return {
        "worlds": len(worlds),
        "candidates": sum(len(world.source_candidates) for world in worlds),
        "positives": sum(label for world in worlds for _route, label in world.source_candidates),
        "by_family": dict(sorted(families.items())),
    }


def _canonical_sha(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_source_track_end_decision_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_synthetic_train_or_dev_generation",
        "question": "Can one balanced causal inside-camera source-track-end decision separate true exits from dense-crowd/turnback retirements strongly enough to justify a fresh runtime event proposal model?",
        "production_baseline": {"changed": False, "path": str(SOURCE.relative_to(ROOT)), "sha256": sha256_file(SOURCE)},
        "representation": {
            "frozen_inputs": "P065 32-D per-person embedding sequence plus P065 96-D exit scene hidden at the final represented source-track tick.",
            "new_probe": "One shared causal 32-D track TCN, then [track state, frozen scene hidden] -> 64 -> one source-exit logit.",
            "candidate": "One unambiguous synthetic inside-camera track end/loss lifecycle witness. Redundant same-event witnesses are already removed by the shared synthetic label owner.",
            "truth_policy": "Synthetic actor ownership labels the candidate only after all runtime-visible features and routing are built; actor identity is never an input.",
            "routing_policy": "Local tracker IDs only select an ephemeral camera-local route and never enter learned tensors. Track state resets across an actual route gap.",
            "baseline": "Installed P065 max exit-lane probability at the candidate source track's final represented tick.",
        },
        "distinction": {
            "track_routed_residual": "Rejected broad residual pooled track continuity back into one scene heatmap. This probe leaves P065 unchanged and scores each source track as a separate event hypothesis.",
            "endpoint_rescues": "Rejected endpoint gates/pair matchers scored lifecycle relations after scene output. This probe learns one causal source-track representation before event competition and is information-only.",
            "transfer_bag": "Rejected transfer bag asks whether an outside birth has any matching source loss. This probe asks which source track itself represents an exit and does not perform cross-camera matching or rescue emission.",
            "global_count": "Rejected trailing-count head used one pooled scene vector. This probe preserves source multiplicity explicitly through the readout.",
            "continuous_overflow_2101_2201": "The 2101 per-tick overflow branch was inert and the 2201 route-balanced branch recovered 5 TP but added 12 FP and doubled duplicates. This probe removes persistent tick emission by making one source-end decision only.",
            "prior_unscored_probe": "The 1801/1802 source-hypothesis probe was superseded before scoring and its shared seeds were consumed. This is a fresh-seed revival after later runtime evidence established why the event-level question is distinct and necessary.",
        },
        "protocol": json.loads(json.dumps(PROTOCOL)),
        "selection": {
            "epoch": "Minimum source-hypothesis BCE on deterministic train-world internal validation; independent dev is not used for epoch selection.",
            "threshold": "Internal-validation threshold immediately above the highest negative score, fixed before independent dev; no dev threshold search.",
            "dev": "One-way information gate only. A pass authorizes a separately frozen runtime event-slot experiment with new seeds.",
        },
        "acceptance": ACCEPTANCE,
        "data_policy": {"synthetic_only": True, "reviewed_real_used": False, "no_rescue_tuning_after_failed_dev": True},
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "owner_sources_sha256": _canonical_sha(owners),
    }


def _debug_census() -> dict[str, Any]:
    counts = {"multi_crossing": 8, "continuous_stream": 4, "local_multiplicity": 16, "handoff_robustness": 4, "dense_crowd": 16, "tangential_edge_transfer": 8}
    items = _items("source-track-end-decision-debug", seed=DEBUG_SEED, scale=0.001, counts=counts)
    worlds = [_routed_world_for_item(item) for item in items]
    return {"debug_seed": DEBUG_SEED, **_population_summary(worlds)}


def _run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8")); expected = _freeze_payload()
    for key in ("protocol", "acceptance", "helper_sha256", "owner_sources", "owner_sources_sha256"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"source-hypothesis freeze mismatch: {key}")
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional source required")
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after source-hypothesis freeze")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    with exclusive_heavy_job(ROOT, action="source-track-end-decision-information"):
        train_worlds = _build("train"); dev_worlds = _build("dev")
        if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
            raise RuntimeError("Passage scored sources changed during source-hypothesis build")
        train_candidates = _prepare_candidates(base, train_worlds, device=device)
        dev_candidates = _prepare_candidates(base, dev_worlds, device=device)
        head, epoch, history, threshold, validation_metrics, pos_weight = _train(train_candidates, device=device)
        dev_scores = _scores(head, dev_candidates, device)
        baseline_scores = torch.tensor([candidate.baseline_score for candidate in dev_candidates])
        candidate_metrics = _metrics(dev_candidates, dev_scores, threshold)
        baseline_metrics = _metrics(dev_candidates, baseline_scores)
        acceptance = _accept(candidate_metrics, baseline_metrics)
    result = {
        "schema_version": 1, "kind": "passage_source_track_end_decision_information_result", "date": "2026-11-04",
        "decision": "eligible_for_fresh_event_slot_runtime_experiment" if acceptance["pass"] else "reject_before_runtime_integration",
        "synthetic_only": True, "reviewed_real_used": False, "production_action": "none_P065_retained",
        "source_model_sha256": source_sha, "protocol": PROTOCOL,
        "train_population": _population_summary(train_worlds), "dev_population": _population_summary(dev_worlds),
        "train_candidates": len(train_candidates), "dev_candidates": len(dev_candidates), "pos_weight": pos_weight,
        "selected_epoch": epoch, "history": history, "validation_zero_fp_threshold": threshold,
        "validation_metrics": validation_metrics, "baseline_dev": baseline_metrics, "candidate_dev": candidate_metrics,
        "acceptance": acceptance, "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Synthetic-only source-bound information gate. No runtime emission, no cross-camera identity, no dev threshold tuning, no reviewed-real replay.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug-census", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv); lower_current_process_priority()
    if args.debug_census:
        print(json.dumps(_debug_census(), indent=2, sort_keys=True)); return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True)); return
    result = _run()
    print(json.dumps({
        "decision": result["decision"], "selected_epoch": result["selected_epoch"],
        "threshold": result["validation_zero_fp_threshold"], "acceptance": result["acceptance"],
        "baseline": result["baseline_dev"], "candidate": result["candidate_dev"], "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
