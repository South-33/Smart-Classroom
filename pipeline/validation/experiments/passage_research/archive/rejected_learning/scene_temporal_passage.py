"""Research-only scene-history passage learner.

This module deliberately consumes local observations *before* they are
compressed into approach/emerge endpoints.  Synthetic actor IDs are used only
to construct targets and score predictions; they never enter model features.

The model is intentionally small:

* one GRU encodes each bounded local-track history;
* a two-layer scene transformer lets recent tracks from both cameras interact;
* a few learned event queries predict a set of recent entry/exit events,
  including source/arrival local-track pointers and crossing time.

Set prediction gives no-event supervision and a direct duplicate penalty
without requiring a handcrafted source endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


HISTORY_MS = 4_000.0
TARGET_DECISION_DELAY_MS = 500.0
MAX_DECISION_DELAY_MS = 620.0
TICK_MS = 100.0
MAX_TRACKS = 12
MAX_OBSERVATIONS = 32
EVENT_QUERIES = 4
MAX_EVENT_AGE_MS = 1_000.0
APPEARANCE_DIM = 384

# Every entry here is production-observable.  Scorer actor IDs are kept out of
# this list on purpose and tests lock that boundary.
FEATURE_NAMES = (
    "cx_norm",
    "cy_norm",
    "w_norm",
    "h_norm",
    "detection_confidence",
    "age_norm",
    "delta_t_norm",
    "support_only",
    "association_high",
    "association_low",
    "association_new",
    "association_cost",
    "association_margin",
    "association_margin_known",
    "association_reciprocal",
)

CLASS_NO_EVENT = 0
CLASS_ENTRY = 1
CLASS_EXIT = 2


@dataclass(frozen=True)
class EventTarget:
    actor_id: str
    direction: str
    truth_timestamp_ms: float
    source_index: int
    arrival_index: int

    @property
    def class_index(self) -> int:
        return CLASS_ENTRY if self.direction == "entry" else CLASS_EXIT


@dataclass
class SceneSnapshot:
    world_id: str
    cutoff_ms: float
    track_features: torch.Tensor
    track_lengths: torch.Tensor
    track_roles: torch.Tensor
    track_meta: torch.Tensor
    track_appearance: torch.Tensor
    track_appearance_galleries: tuple[tuple[np.ndarray, ...], ...]
    track_time_bounds_ms: tuple[tuple[float, float], ...]
    track_keys: tuple[tuple[str, int], ...]
    track_actor_ids: tuple[str | None, ...]
    targets: tuple[EventTarget, ...]
    passage_target_times_ms: tuple[float, ...]


@dataclass(frozen=True)
class TruthObservability:
    world_id: str
    actor_id: str
    direction: str
    timestamp_ms: float
    source_observations: int
    arrival_observations: int

    @property
    def source_observable(self) -> bool:
        return self.source_observations > 0

    @property
    def arrival_observable(self) -> bool:
        return self.arrival_observations > 0

    @property
    def pair_observable(self) -> bool:
        return self.source_observable and self.arrival_observable

    @property
    def well_observed(self) -> bool:
        return self.source_observations >= 3 and self.arrival_observations >= 3


def _role_index(role: str) -> int:
    if role == "outside":
        return 0
    if role == "inside":
        return 1
    raise ValueError(f"unsupported camera role: {role!r}")


def _association_features(observation: Mapping[str, Any]) -> tuple[float, ...]:
    association = dict(observation.get("association") or {})
    stage = str(association.get("stage") or "")
    raw_cost = association.get("cost")
    raw_margin = association.get("margin")
    reciprocal = association.get("reciprocal")
    cost = 0.0 if raw_cost is None else min(2.0, max(0.0, float(raw_cost))) / 2.0
    margin_known = raw_margin is not None
    margin = 0.0 if raw_margin is None else min(1.0, max(0.0, float(raw_margin)))
    return (
        float(stage == "high"),
        float(stage == "low"),
        float(stage == "new" or not stage),
        cost,
        margin,
        float(margin_known),
        float(reciprocal is True),
    )


def observation_features(
    observation: Mapping[str, Any],
    *,
    cutoff_ms: float,
    previous_timestamp_ms: float | None,
) -> tuple[float, ...]:
    """Convert one observation to a scorer-truth-free production feature row."""

    x1, y1, x2, y2 = (float(value) for value in observation["bbox"])
    width, height = (float(value) for value in observation["frame_size"])
    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    timestamp_ms = float(observation["timestamp_ms"])
    delta_t = 0.0 if previous_timestamp_ms is None else timestamp_ms - previous_timestamp_ms
    confidence = float(observation.get("detection_confidence", 1.0))
    return (
        ((x1 + x2) * 0.5) / max(1.0, width),
        ((y1 + y2) * 0.5) / max(1.0, height),
        box_width / max(1.0, width),
        box_height / max(1.0, height),
        min(1.0, max(0.0, confidence)),
        min(1.0, max(0.0, (cutoff_ms - timestamp_ms) / HISTORY_MS)),
        min(1.0, max(0.0, delta_t / 500.0)),
        float(bool(observation.get("support_only", False))),
        *_association_features(observation),
    )


def _majority_actor(rows: Sequence[Mapping[str, Any]]) -> str | None:
    counts: dict[str, int] = {}
    for row in rows:
        actor = row.get("scorer_actor_id")
        if actor is not None:
            counts[str(actor)] = counts.get(str(actor), 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda actor: (-counts[actor], actor))


def _source_arrival_roles(direction: str) -> tuple[str, str]:
    if direction == "entry":
        return "outside", "inside"
    if direction == "exit":
        return "inside", "outside"
    raise ValueError(f"unsupported direction: {direction!r}")


def truth_observability(result: Mapping[str, Any]) -> list[TruthObservability]:
    observations = list(result.get("observations") or ())
    rows: list[TruthObservability] = []
    for truth in result.get("truth") or ():
        actor_id = str(truth["actor_id"])
        direction = str(truth["direction"])
        source_role, arrival_role = _source_arrival_roles(direction)
        by_role = {
            role: sum(
                1
                for observation in observations
                if observation.get("scorer_actor_id") == actor_id
                and observation.get("camera_role") == role
            )
            for role in (source_role, arrival_role)
        }
        rows.append(
            TruthObservability(
                world_id=str(result["world"]["world_id"]),
                actor_id=actor_id,
                direction=direction,
                timestamp_ms=float(truth["timestamp_ms"]),
                source_observations=by_role[source_role],
                arrival_observations=by_role[arrival_role],
            )
        )
    return rows


def _event_tick(truth_timestamp_ms: float) -> float:
    requested = truth_timestamp_ms + TARGET_DECISION_DELAY_MS
    tick = math.ceil(requested / TICK_MS - 1e-9) * TICK_MS
    if tick - truth_timestamp_ms > MAX_DECISION_DELAY_MS + 1e-9:
        raise RuntimeError("tick cadence violates the bounded passage decision delay")
    return tick


def world_ticks(result: Mapping[str, Any]) -> list[float]:
    world = dict(result["world"])
    actors = list(world.get("actors") or ())
    observations = list(result.get("observations") or ())
    starts = [float(actor["start_ms"]) for actor in actors]
    ends = [float(actor["end_ms"]) for actor in actors]
    if observations:
        starts.extend(float(row["timestamp_ms"]) for row in observations)
        ends.extend(float(row["timestamp_ms"]) for row in observations)
    if not starts:
        return []
    start = math.floor(max(0.0, min(starts)) / TICK_MS) * TICK_MS
    end = math.ceil((max(ends) + MAX_DECISION_DELAY_MS) / TICK_MS) * TICK_MS
    count = int(round((end - start) / TICK_MS)) + 1
    return [start + index * TICK_MS for index in range(count)]


def _select_label_track(
    groups: Sequence[tuple[tuple[str, int], list[Mapping[str, Any]]]],
    *,
    actor_id: str,
    role: str,
    truth_timestamp_ms: float,
    prefer_before: bool,
) -> int | None:
    scored: list[tuple[float, int]] = []
    for index, ((group_role, _track_id), rows) in enumerate(groups):
        if group_role != role:
            continue
        actor_times = [
            float(row["timestamp_ms"])
            for row in rows
            if row.get("scorer_actor_id") == actor_id
        ]
        if not actor_times:
            continue
        preferred = [
            timestamp
            for timestamp in actor_times
            if (timestamp <= truth_timestamp_ms if prefer_before else timestamp >= truth_timestamp_ms)
        ]
        candidates = preferred if preferred else actor_times
        distance = min(abs(timestamp - truth_timestamp_ms) for timestamp in candidates)
        scored.append((distance, index))
    return None if not scored else min(scored)[1]


def build_snapshot(
    result: Mapping[str, Any],
    cutoff_ms: float,
    *,
    max_tracks: int = MAX_TRACKS,
    max_observations: int = MAX_OBSERVATIONS,
) -> SceneSnapshot:
    start_ms = cutoff_ms - HISTORY_MS
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for observation in result.get("observations") or ():
        timestamp_ms = float(observation["timestamp_ms"])
        if timestamp_ms < start_ms - 1e-9 or timestamp_ms > cutoff_ms + 1e-9:
            continue
        key = (str(observation["camera_role"]), int(observation["track_id"]))
        grouped.setdefault(key, []).append(observation)
    for rows in grouped.values():
        rows.sort(key=lambda row: float(row["timestamp_ms"]))

    ranked = sorted(
        grouped.items(),
        key=lambda item: (
            -float(item[1][-1]["timestamp_ms"]),
            -len(item[1]),
            item[0][0],
            item[0][1],
        ),
    )[:max_tracks]
    ranked.sort(key=lambda item: (item[0][0], item[0][1]))

    features = torch.zeros(max_tracks, max_observations, len(FEATURE_NAMES), dtype=torch.float32)
    lengths = torch.zeros(max_tracks, dtype=torch.long)
    roles = torch.zeros(max_tracks, dtype=torch.long)
    meta = torch.zeros(max_tracks, 3, dtype=torch.float32)
    appearance = torch.zeros(max_tracks, APPEARANCE_DIM, dtype=torch.float32)
    appearance_galleries: list[tuple[np.ndarray, ...]] = []
    time_bounds: list[tuple[float, float]] = []
    keys: list[tuple[str, int]] = []
    actors: list[str | None] = []

    for track_index, (key, all_rows) in enumerate(ranked):
        role, _track_id = key
        rows = all_rows[-max_observations:]
        previous: float | None = None
        for row_index, row in enumerate(rows):
            features[track_index, row_index] = torch.tensor(
                observation_features(row, cutoff_ms=cutoff_ms, previous_timestamp_ms=previous),
                dtype=torch.float32,
            )
            previous = float(row["timestamp_ms"])
        lengths[track_index] = len(rows)
        roles[track_index] = _role_index(role)
        first_ms = float(rows[0]["timestamp_ms"])
        last_ms = float(rows[-1]["timestamp_ms"])
        time_bounds.append((first_ms, last_ms))
        meta[track_index] = torch.tensor(
            (
                min(1.0, max(0.0, (cutoff_ms - last_ms) / HISTORY_MS)),
                min(1.0, max(0.0, (last_ms - first_ms) / HISTORY_MS)),
                min(1.0, len(rows) / max_observations),
            ),
            dtype=torch.float32,
        )
        appearance_rows = [
            np.asarray(row["appearance_embedding"], dtype=np.float32)
            for row in rows
            if row.get("appearance_embedding") is not None
        ]
        gallery: list[np.ndarray] = []
        for embedding in appearance_rows:
            norm = float(np.linalg.norm(embedding))
            if norm <= 1e-8:
                continue
            normalized = embedding / norm
            if gallery and float(np.dot(gallery[-1], normalized)) >= 0.9995:
                continue
            gallery.append(np.ascontiguousarray(normalized, dtype=np.float32))
            if len(gallery) > 5:
                del gallery[:-5]
        appearance_galleries.append(tuple(gallery))
        if appearance_rows:
            mean_appearance = np.mean(np.stack(appearance_rows, axis=0), axis=0)
            norm = float(np.linalg.norm(mean_appearance))
            if norm > 1e-8:
                mean_appearance = mean_appearance / norm
            appearance[track_index] = torch.from_numpy(mean_appearance)
        keys.append(key)
        actors.append(_majority_actor(rows))

    targets: list[EventTarget] = []
    passage_target_times: list[float] = []
    for truth in result.get("truth") or ():
        truth_ms = float(truth["timestamp_ms"])
        if abs(_event_tick(truth_ms) - cutoff_ms) > 1e-6:
            continue
        actor_id = str(truth["actor_id"])
        direction = str(truth["direction"])
        source_role, arrival_role = _source_arrival_roles(direction)
        actor_rows = [
            row
            for row in result.get("observations") or ()
            if str(row.get("scorer_actor_id")) == actor_id
            and cutoff_ms - HISTORY_MS <= float(row["timestamp_ms"]) <= cutoff_ms
        ]
        if any(row["camera_role"] == source_role for row in actor_rows) and any(
            row["camera_role"] == arrival_role for row in actor_rows
        ):
            passage_target_times.append(truth_ms)
        source_index = _select_label_track(
            ranked,
            actor_id=actor_id,
            role=source_role,
            truth_timestamp_ms=truth_ms,
            prefer_before=True,
        )
        arrival_index = _select_label_track(
            ranked,
            actor_id=actor_id,
            role=arrival_role,
            truth_timestamp_ms=truth_ms,
            prefer_before=False,
        )
        if source_index is None or arrival_index is None:
            continue
        targets.append(
            EventTarget(
                actor_id=actor_id,
                direction=direction,
                truth_timestamp_ms=truth_ms,
                source_index=source_index,
                arrival_index=arrival_index,
            )
        )

    return SceneSnapshot(
        world_id=str(result["world"]["world_id"]),
        cutoff_ms=float(cutoff_ms),
        track_features=features,
        track_lengths=lengths,
        track_roles=roles,
        track_meta=meta,
        track_appearance=appearance,
        track_appearance_galleries=tuple(appearance_galleries),
        track_time_bounds_ms=tuple(time_bounds),
        track_keys=tuple(keys),
        track_actor_ids=tuple(actors),
        targets=tuple(targets[:EVENT_QUERIES]),
        passage_target_times_ms=tuple(passage_target_times[:EVENT_QUERIES]),
    )


def build_world_snapshots(
    result: Mapping[str, Any],
    *,
    training: bool,
    negative_per_world: int = 6,
) -> list[SceneSnapshot]:
    ticks = world_ticks(result)
    if not ticks:
        return []
    positive_ticks = {
        _event_tick(float(truth["timestamp_ms"]))
        for truth in result.get("truth") or ()
    }
    if training:
        negative_ticks = [tick for tick in ticks if tick not in positive_ticks]
        if len(negative_ticks) > negative_per_world:
            # Deterministic spread across the no-event lifetime rather than a
            # random draw, which makes dataset reproduction and paired ideal vs
            # degraded comparisons exact.
            positions = np.linspace(0, len(negative_ticks) - 1, negative_per_world)
            negative_ticks = [negative_ticks[int(round(position))] for position in positions]
        chosen = sorted(positive_ticks | set(negative_ticks))
    else:
        chosen = ticks
    return [build_snapshot(result, cutoff) for cutoff in chosen]


def collate_snapshots(batch: Sequence[SceneSnapshot]) -> dict[str, Any]:
    return {
        "features": torch.stack([item.track_features for item in batch]),
        "lengths": torch.stack([item.track_lengths for item in batch]),
        "roles": torch.stack([item.track_roles for item in batch]),
        "meta": torch.stack([item.track_meta for item in batch]),
        "appearance": torch.stack([item.track_appearance for item in batch]),
        "snapshots": list(batch),
    }


class SceneTemporalPassage(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int = len(FEATURE_NAMES),
        hidden_dim: int = 64,
        event_queries: int = EVENT_QUERIES,
        use_appearance: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.event_queries = event_queries
        self.use_appearance = bool(use_appearance)
        self.history = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.role_embedding = nn.Embedding(2, hidden_dim)
        self.meta = nn.Sequential(nn.Linear(3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        if self.use_appearance:
            self.appearance = nn.Linear(APPEARANCE_DIM, hidden_dim, bias=False)
        scene_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
        )
        self.scene = nn.TransformerEncoder(scene_layer, num_layers=2)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
        )
        self.events = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.event_queries_tensor = nn.Parameter(torch.randn(event_queries, hidden_dim) * 0.02)
        self.class_head = nn.Linear(hidden_dim, 3)
        self.age_head = nn.Linear(hidden_dim, 1)
        self.pointer_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.source_keys = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.arrival_keys = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        roles: torch.Tensor,
        meta: torch.Tensor,
        appearance: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, tracks, observations, feature_dim = features.shape
        flat = features.reshape(batch * tracks, observations, feature_dim)
        flat_lengths = lengths.reshape(batch * tracks)
        valid_flat = flat_lengths > 0
        encoded = torch.zeros(batch * tracks, self.hidden_dim, device=features.device, dtype=features.dtype)
        if valid_flat.any():
            selected = flat[valid_flat]
            selected_lengths = flat_lengths[valid_flat].detach().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                selected,
                selected_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            _output, hidden = self.history(packed)
            encoded[valid_flat] = hidden[-1]
        memory = encoded.reshape(batch, tracks, self.hidden_dim)
        memory = memory + self.role_embedding(roles) + self.meta(meta)
        if self.use_appearance:
            if appearance is None:
                raise ValueError("appearance tensor is required when use_appearance=True")
            memory = memory + self.appearance(appearance)
        padding = lengths <= 0
        memory = self.scene(memory, src_key_padding_mask=padding)
        queries = self.event_queries_tensor.unsqueeze(0).expand(batch, -1, -1)
        decoded = self.events(
            queries,
            memory,
            memory_key_padding_mask=padding,
        )
        pointer_query = self.pointer_query(decoded)
        scale = math.sqrt(self.hidden_dim)
        source_logits = torch.einsum("bqd,bmd->bqm", pointer_query, self.source_keys(memory)) / scale
        arrival_logits = torch.einsum("bqd,bmd->bqm", pointer_query, self.arrival_keys(memory)) / scale
        source_logits = source_logits.masked_fill(padding.unsqueeze(1), -1e4)
        arrival_logits = arrival_logits.masked_fill(padding.unsqueeze(1), -1e4)
        return {
            "class_logits": self.class_head(decoded),
            "age": torch.sigmoid(self.age_head(decoded).squeeze(-1)),
            "source_logits": source_logits,
            "arrival_logits": arrival_logits,
        }


class ScenePassageProposal(nn.Module):
    """Small scene-history model that predicts only passage existence and time."""

    def __init__(self, *, feature_dim: int = len(FEATURE_NAMES), hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.history = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.role_embedding = nn.Embedding(2, hidden_dim)
        self.meta = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        scene_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
        )
        self.scene = nn.TransformerEncoder(scene_layer, num_layers=2)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.05,
            batch_first=True,
            norm_first=True,
        )
        self.events = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.event_queries_tensor = nn.Parameter(torch.randn(EVENT_QUERIES, hidden_dim) * 0.02)
        self.class_head = nn.Linear(hidden_dim, 2)
        self.age_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
        roles: torch.Tensor,
        meta: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, tracks, observations, feature_dim = features.shape
        flat = features.reshape(batch * tracks, observations, feature_dim)
        flat_lengths = lengths.reshape(batch * tracks)
        valid_flat = flat_lengths > 0
        encoded = torch.zeros(
            batch * tracks, self.hidden_dim, device=features.device, dtype=features.dtype
        )
        if valid_flat.any():
            selected = flat[valid_flat]
            selected_lengths = flat_lengths[valid_flat].detach().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                selected,
                selected_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            _output, hidden = self.history(packed)
            encoded[valid_flat] = hidden[-1]
        memory = encoded.reshape(batch, tracks, self.hidden_dim)
        memory = memory + self.role_embedding(roles) + self.meta(meta)
        padding = lengths <= 0
        memory = self.scene(memory, src_key_padding_mask=padding)
        queries = self.event_queries_tensor.unsqueeze(0).expand(batch, -1, -1)
        decoded = self.events(queries, memory, memory_key_padding_mask=padding)
        return {
            "class_logits": self.class_head(decoded),
            "age": torch.sigmoid(self.age_head(decoded).squeeze(-1)),
        }


def passage_proposal_loss(
    prediction: Mapping[str, torch.Tensor],
    snapshots: Sequence[SceneSnapshot],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Set loss for event/no-event proposals without endpoint pointer labels."""

    device = prediction["class_logits"].device
    total_class = torch.zeros((), device=device)
    total_age = torch.zeros((), device=device)
    total_duplicate = torch.zeros((), device=device)
    event_count = 0
    weights = torch.tensor((0.12, 1.0), device=device)
    for batch_index, snapshot in enumerate(snapshots):
        target_times = snapshot.passage_target_times_ms
        query_count = prediction["class_logits"].shape[1]
        assigned: tuple[int, ...] = ()
        if target_times:
            logp = prediction["class_logits"][batch_index].log_softmax(-1).detach()
            ages = prediction["age"][batch_index].detach()
            best: tuple[float, tuple[int, ...]] | None = None
            for queries in itertools.permutations(range(query_count), len(target_times)):
                cost = 0.0
                for target_ms, query in zip(target_times, queries):
                    target_age = min(
                        1.0,
                        max(0.0, (snapshot.cutoff_ms - target_ms) / MAX_EVENT_AGE_MS),
                    )
                    cost += float(-logp[query, 1])
                    cost += 2.0 * abs(float(ages[query]) - target_age)
                candidate = (cost, tuple(queries))
                if best is None or candidate < best:
                    best = candidate
            assert best is not None
            assigned = best[1]

        class_targets = torch.zeros(query_count, dtype=torch.long, device=device)
        for target_ms, query in zip(target_times, assigned):
            class_targets[query] = 1
            target_age = min(
                1.0,
                max(0.0, (snapshot.cutoff_ms - target_ms) / MAX_EVENT_AGE_MS),
            )
            total_age = total_age + F.smooth_l1_loss(
                prediction["age"][batch_index, query],
                torch.tensor(target_age, device=device),
            )
            event_count += 1
        total_class = total_class + F.cross_entropy(
            prediction["class_logits"][batch_index], class_targets, weight=weights
        )
        event_probability = prediction["class_logits"][batch_index].softmax(-1)[:, 1]
        excess = torch.relu(event_probability.sum() - float(len(target_times)))
        total_duplicate = total_duplicate + excess.square()

    batch_size = max(1, len(snapshots))
    event_denominator = max(1, event_count)
    loss = (
        total_class / batch_size
        + 0.5 * total_age / event_denominator
        + 0.15 * total_duplicate / batch_size
    )
    return loss, {
        "class": float(total_class.detach()) / batch_size,
        "age": float(total_age.detach()) / event_denominator,
        "duplicate": float(total_duplicate.detach()) / batch_size,
        "events": float(event_count),
    }


def decode_proposal_batch(
    prediction: Mapping[str, torch.Tensor],
    snapshots: Sequence[SceneSnapshot],
) -> list[list[dict[str, Any]]]:
    probabilities = prediction["class_logits"].softmax(-1)
    ages = prediction["age"]
    decoded: list[list[dict[str, Any]]] = []
    for batch_index, snapshot in enumerate(snapshots):
        events: list[dict[str, Any]] = []
        for query_index in range(probabilities.shape[1]):
            if int(probabilities[batch_index, query_index].argmax()) == 0:
                continue
            events.append(
                {
                    "timestamp_ms": snapshot.cutoff_ms
                    - float(ages[batch_index, query_index]) * MAX_EVENT_AGE_MS,
                    "decision_timestamp_ms": snapshot.cutoff_ms,
                    "confidence": float(probabilities[batch_index, query_index, 1]),
                    "query_index": int(query_index),
                }
            )
        decoded.append(events)
    return decoded


def _target_age(snapshot: SceneSnapshot, target: EventTarget) -> float:
    return min(1.0, max(0.0, (snapshot.cutoff_ms - target.truth_timestamp_ms) / MAX_EVENT_AGE_MS))


def _best_query_assignment(
    prediction: Mapping[str, torch.Tensor],
    batch_index: int,
    snapshot: SceneSnapshot,
) -> tuple[int, ...]:
    targets = snapshot.targets
    if not targets:
        return ()
    class_logp = prediction["class_logits"][batch_index].log_softmax(-1).detach()
    source_logp = prediction["source_logits"][batch_index].log_softmax(-1).detach()
    arrival_logp = prediction["arrival_logits"][batch_index].log_softmax(-1).detach()
    age = prediction["age"][batch_index].detach()
    query_count = class_logp.shape[0]
    best: tuple[float, tuple[int, ...]] | None = None
    for queries in itertools.permutations(range(query_count), len(targets)):
        cost = 0.0
        for target, query in zip(targets, queries):
            cost += float(-class_logp[query, target.class_index])
            cost += float(-0.5 * source_logp[query, target.source_index])
            cost += float(-0.5 * arrival_logp[query, target.arrival_index])
            cost += 2.0 * abs(float(age[query]) - _target_age(snapshot, target))
        candidate = (cost, tuple(queries))
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best[1]


def scene_set_loss(
    prediction: Mapping[str, torch.Tensor],
    snapshots: Sequence[SceneSnapshot],
) -> tuple[torch.Tensor, dict[str, float]]:
    device = prediction["class_logits"].device
    total_class = torch.zeros((), device=device)
    total_pointer = torch.zeros((), device=device)
    total_age = torch.zeros((), device=device)
    total_duplicate = torch.zeros((), device=device)
    event_count = 0
    weights = torch.tensor((0.12, 1.0, 1.0), device=device)

    for batch_index, snapshot in enumerate(snapshots):
        assigned = _best_query_assignment(prediction, batch_index, snapshot)
        class_targets = torch.full(
            (prediction["class_logits"].shape[1],),
            CLASS_NO_EVENT,
            dtype=torch.long,
            device=device,
        )
        for target, query in zip(snapshot.targets, assigned):
            class_targets[query] = target.class_index
            total_pointer = total_pointer + F.cross_entropy(
                prediction["source_logits"][batch_index, query].unsqueeze(0),
                torch.tensor([target.source_index], device=device),
            )
            total_pointer = total_pointer + F.cross_entropy(
                prediction["arrival_logits"][batch_index, query].unsqueeze(0),
                torch.tensor([target.arrival_index], device=device),
            )
            total_age = total_age + F.smooth_l1_loss(
                prediction["age"][batch_index, query],
                torch.tensor(_target_age(snapshot, target), device=device),
            )
            event_count += 1
        total_class = total_class + F.cross_entropy(
            prediction["class_logits"][batch_index],
            class_targets,
            weight=weights,
        )
        event_probability = 1.0 - prediction["class_logits"][batch_index].softmax(-1)[:, CLASS_NO_EVENT]
        # A set should not contain more active event slots than the scene target.
        excess = torch.relu(event_probability.sum() - float(len(snapshot.targets)))
        total_duplicate = total_duplicate + excess.square()

    batch_size = max(1, len(snapshots))
    event_denominator = max(1, event_count)
    loss = (
        total_class / batch_size
        + 0.65 * total_pointer / event_denominator
        + 0.5 * total_age / event_denominator
        + 0.15 * total_duplicate / batch_size
    )
    return loss, {
        "class": float(total_class.detach()) / batch_size,
        "pointer": float(total_pointer.detach()) / event_denominator,
        "age": float(total_age.detach()) / event_denominator,
        "duplicate": float(total_duplicate.detach()) / batch_size,
        "events": float(event_count),
    }


def move_batch(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        **batch,
        "features": batch["features"].to(device),
        "lengths": batch["lengths"].to(device),
        "roles": batch["roles"].to(device),
        "meta": batch["meta"].to(device),
        "appearance": batch["appearance"].to(device),
    }


def infer_snapshot(
    model: SceneTemporalPassage,
    snapshot: SceneSnapshot,
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    batch = move_batch(collate_snapshots([snapshot]), device)
    with torch.no_grad():
        prediction = model(
            batch["features"],
            batch["lengths"],
            batch["roles"],
            batch["meta"],
            batch["appearance"],
        )
    classes = prediction["class_logits"][0].softmax(-1)
    ages = prediction["age"][0]
    sources = prediction["source_logits"][0].argmax(-1)
    arrivals = prediction["arrival_logits"][0].argmax(-1)
    events: list[dict[str, Any]] = []
    track_count = len(snapshot.track_keys)
    for query_index in range(model.event_queries):
        class_index = int(classes[query_index].argmax())
        if class_index == CLASS_NO_EVENT:
            continue
        source_index = int(sources[query_index])
        arrival_index = int(arrivals[query_index])
        if source_index >= track_count or arrival_index >= track_count:
            continue
        direction = "entry" if class_index == CLASS_ENTRY else "exit"
        expected_source, expected_arrival = _source_arrival_roles(direction)
        source_key = snapshot.track_keys[source_index]
        arrival_key = snapshot.track_keys[arrival_index]
        if source_key[0] != expected_source or arrival_key[0] != expected_arrival:
            continue
        if source_key == arrival_key:
            continue
        source_actor = snapshot.track_actor_ids[source_index]
        arrival_actor = snapshot.track_actor_ids[arrival_index]
        actor_id = source_actor if source_actor is not None and source_actor == arrival_actor else None
        events.append(
            {
                "direction": direction,
                "timestamp_ms": snapshot.cutoff_ms - float(ages[query_index]) * MAX_EVENT_AGE_MS,
                "decision_timestamp_ms": snapshot.cutoff_ms,
                "confidence": float(classes[query_index, class_index]),
                "source_track_key": source_key,
                "arrival_track_key": arrival_key,
                "scorer_source_actor_id": source_actor,
                "scorer_arrival_actor_id": arrival_actor,
                "scorer_actor_id": actor_id,
                "scorer_wrong_actor_pair": (
                    source_actor is not None and arrival_actor is not None and source_actor != arrival_actor
                ),
            }
        )
    return events


def decode_prediction_batch(
    prediction: Mapping[str, torch.Tensor],
    snapshots: Sequence[SceneSnapshot],
) -> list[list[dict[str, Any]]]:
    """Decode an already-batched model result without scorer truth in decisions."""

    classes = prediction["class_logits"].softmax(-1)
    ages = prediction["age"]
    sources = prediction["source_logits"].argmax(-1)
    arrivals = prediction["arrival_logits"].argmax(-1)
    decoded: list[list[dict[str, Any]]] = []
    for batch_index, snapshot in enumerate(snapshots):
        events: list[dict[str, Any]] = []
        track_count = len(snapshot.track_keys)
        for query_index in range(classes.shape[1]):
            class_index = int(classes[batch_index, query_index].argmax())
            if class_index == CLASS_NO_EVENT:
                continue
            source_index = int(sources[batch_index, query_index])
            arrival_index = int(arrivals[batch_index, query_index])
            if source_index >= track_count or arrival_index >= track_count:
                continue
            direction = "entry" if class_index == CLASS_ENTRY else "exit"
            expected_source, expected_arrival = _source_arrival_roles(direction)
            source_key = snapshot.track_keys[source_index]
            arrival_key = snapshot.track_keys[arrival_index]
            if source_key[0] != expected_source or arrival_key[0] != expected_arrival:
                continue
            if source_key == arrival_key:
                continue
            source_actor = snapshot.track_actor_ids[source_index]
            arrival_actor = snapshot.track_actor_ids[arrival_index]
            actor_id = source_actor if source_actor is not None and source_actor == arrival_actor else None
            events.append(
                {
                    "direction": direction,
                    "timestamp_ms": snapshot.cutoff_ms
                    - float(ages[batch_index, query_index]) * MAX_EVENT_AGE_MS,
                    "decision_timestamp_ms": snapshot.cutoff_ms,
                    "confidence": float(classes[batch_index, query_index, class_index]),
                    "source_track_key": source_key,
                    "arrival_track_key": arrival_key,
                    "scorer_source_actor_id": source_actor,
                    "scorer_arrival_actor_id": arrival_actor,
                    "scorer_actor_id": actor_id,
                    "scorer_wrong_actor_pair": (
                        source_actor is not None
                        and arrival_actor is not None
                        and source_actor != arrival_actor
                    ),
                }
            )
        decoded.append(events)
    return decoded


def decode_event_hypotheses_batch(
    prediction: Mapping[str, torch.Tensor],
    snapshots: Sequence[SceneSnapshot],
) -> list[list[dict[str, Any]]]:
    """Decode only passage existence/direction/time, without identity pointers."""

    classes = prediction["class_logits"].softmax(-1)
    ages = prediction["age"]
    decoded: list[list[dict[str, Any]]] = []
    for batch_index, snapshot in enumerate(snapshots):
        events: list[dict[str, Any]] = []
        for query_index in range(classes.shape[1]):
            class_index = int(classes[batch_index, query_index].argmax())
            if class_index == CLASS_NO_EVENT:
                continue
            direction = "entry" if class_index == CLASS_ENTRY else "exit"
            events.append(
                {
                    "direction": direction,
                    "timestamp_ms": snapshot.cutoff_ms
                    - float(ages[batch_index, query_index]) * MAX_EVENT_AGE_MS,
                    "decision_timestamp_ms": snapshot.cutoff_ms,
                    "confidence": float(classes[batch_index, query_index, class_index]),
                    "query_index": int(query_index),
                }
            )
        decoded.append(events)
    return decoded


def deduplicate_event_hypotheses(
    predictions: Iterable[dict[str, Any]],
    *,
    refractory_ms: float = 1_200.0,
) -> list[dict[str, Any]]:
    """Suppress repeat online emissions using only learned event-slot identity."""

    kept: list[dict[str, Any]] = []
    for event in sorted(predictions, key=lambda item: float(item["decision_timestamp_ms"])):
        duplicate = next(
            (
                prior
                for prior in reversed(kept)
                if event["direction"] == prior["direction"]
                and int(event["query_index"]) == int(prior["query_index"])
                and float(event["decision_timestamp_ms"])
                - float(prior["decision_timestamp_ms"])
                <= refractory_ms
            ),
            None,
        )
        if duplicate is None:
            kept.append(event)
    return kept


def _appearance_gallery_score(
    first: Sequence[np.ndarray],
    second: Sequence[np.ndarray],
    *,
    top_k: int,
) -> float | None:
    if not first or not second:
        return None
    first_array = np.asarray(first, dtype=np.float32)
    second_array = np.asarray(second, dtype=np.float32)
    scores = np.sort((first_array @ second_array.T).reshape(-1))[::-1]
    count = min(int(top_k), len(scores))
    return float(np.mean(scores[:count]))


def pair_event_hypotheses(
    snapshot: SceneSnapshot,
    hypotheses: Sequence[Mapping[str, Any]],
    *,
    match_threshold: float = 0.5,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Pair learned passage events with explicit frozen-style appearance matching.

    The event model decides only that a passage occurred, its direction, and
    approximate time.  Identity linkage is a separate one-to-one tracklet
    assignment using the same cosine-gallery score and threshold as V30/V32.
    """

    used_tracks: set[int] = set()
    paired: list[dict[str, Any]] = []
    track_count = len(snapshot.track_keys)
    for hypothesis in sorted(hypotheses, key=lambda item: float(item["timestamp_ms"])):
        direction = str(hypothesis["direction"])
        source_role, arrival_role = _source_arrival_roles(direction)
        candidates: list[tuple[float, float, int, int]] = []
        event_ms = float(hypothesis["timestamp_ms"])
        for source_index in range(track_count):
            if source_index in used_tracks or snapshot.track_keys[source_index][0] != source_role:
                continue
            source_gallery = snapshot.track_appearance_galleries[source_index]
            if not source_gallery:
                continue
            for arrival_index in range(track_count):
                if arrival_index in used_tracks or snapshot.track_keys[arrival_index][0] != arrival_role:
                    continue
                arrival_gallery = snapshot.track_appearance_galleries[arrival_index]
                score = _appearance_gallery_score(source_gallery, arrival_gallery, top_k=top_k)
                if score is None or score < match_threshold:
                    continue
                # Appearance owns the decision.  Event-time proximity only
                # breaks ties between similarly matching tracklet pairs.
                source_age_ms = float(snapshot.track_meta[source_index, 0]) * HISTORY_MS
                arrival_age_ms = float(snapshot.track_meta[arrival_index, 0]) * HISTORY_MS
                recency_distance = abs(
                    (float(snapshot.cutoff_ms) - 0.5 * (source_age_ms + arrival_age_ms))
                    - event_ms
                )
                candidates.append((score, -recency_distance, source_index, arrival_index))
        if not candidates:
            continue
        score, _recency, source_index, arrival_index = max(candidates)
        used_tracks.add(source_index)
        used_tracks.add(arrival_index)
        source_actor = snapshot.track_actor_ids[source_index]
        arrival_actor = snapshot.track_actor_ids[arrival_index]
        actor_id = source_actor if source_actor is not None and source_actor == arrival_actor else None
        paired.append(
            {
                **dict(hypothesis),
                "source_track_key": snapshot.track_keys[source_index],
                "arrival_track_key": snapshot.track_keys[arrival_index],
                "appearance_score": float(score),
                "scorer_source_actor_id": source_actor,
                "scorer_arrival_actor_id": arrival_actor,
                "scorer_actor_id": actor_id,
                "scorer_wrong_actor_pair": (
                    source_actor is not None
                    and arrival_actor is not None
                    and source_actor != arrival_actor
                ),
            }
        )
    return paired


def decode_passage_hypotheses_batch(
    prediction: Mapping[str, torch.Tensor],
    snapshots: Sequence[SceneSnapshot],
) -> list[list[dict[str, Any]]]:
    """Collapse entry/exit classes into one learned passage-existence signal."""

    classes = prediction["class_logits"].softmax(-1)
    ages = prediction["age"]
    decoded: list[list[dict[str, Any]]] = []
    for batch_index, snapshot in enumerate(snapshots):
        events: list[dict[str, Any]] = []
        for query_index in range(classes.shape[1]):
            class_index = int(classes[batch_index, query_index].argmax())
            if class_index == CLASS_NO_EVENT:
                continue
            events.append(
                {
                    "timestamp_ms": snapshot.cutoff_ms
                    - float(ages[batch_index, query_index]) * MAX_EVENT_AGE_MS,
                    "decision_timestamp_ms": snapshot.cutoff_ms,
                    "confidence": float(1.0 - classes[batch_index, query_index, CLASS_NO_EVENT]),
                    "query_index": int(query_index),
                }
            )
        decoded.append(events)
    return decoded


def deduplicate_passage_hypotheses(
    predictions: Iterable[dict[str, Any]],
    *,
    refractory_ms: float = 1_200.0,
) -> list[dict[str, Any]]:
    """Suppress repeated passage emissions by stable event slot, not direction."""

    kept: list[dict[str, Any]] = []
    for event in sorted(predictions, key=lambda item: float(item["decision_timestamp_ms"])):
        duplicate = next(
            (
                prior
                for prior in reversed(kept)
                if int(event["query_index"]) == int(prior["query_index"])
                and float(event["decision_timestamp_ms"])
                - float(prior["decision_timestamp_ms"])
                <= refractory_ms
            ),
            None,
        )
        if duplicate is None:
            kept.append(event)
    return kept


def pair_passage_hypotheses_directionless(
    snapshot: SceneSnapshot,
    hypotheses: Sequence[Mapping[str, Any]],
    *,
    match_threshold: float = 0.5,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Match cross-camera tracklets first, then infer direction from temporal order."""

    used_tracks: set[int] = set()
    paired: list[dict[str, Any]] = []
    track_count = len(snapshot.track_keys)
    for hypothesis in sorted(hypotheses, key=lambda item: float(item["timestamp_ms"])):
        event_ms = float(hypothesis["timestamp_ms"])
        candidates: list[tuple[float, float, int, int]] = []
        for outside_index in range(track_count):
            if outside_index in used_tracks or snapshot.track_keys[outside_index][0] != "outside":
                continue
            outside_gallery = snapshot.track_appearance_galleries[outside_index]
            if not outside_gallery:
                continue
            for inside_index in range(track_count):
                if inside_index in used_tracks or snapshot.track_keys[inside_index][0] != "inside":
                    continue
                inside_gallery = snapshot.track_appearance_galleries[inside_index]
                score = _appearance_gallery_score(outside_gallery, inside_gallery, top_k=top_k)
                if score is None or score < match_threshold:
                    continue
                outside_first, outside_last = snapshot.track_time_bounds_ms[outside_index]
                inside_first, inside_last = snapshot.track_time_bounds_ms[inside_index]
                outside_center = 0.5 * (outside_first + outside_last)
                inside_center = 0.5 * (inside_first + inside_last)
                pair_center = 0.5 * (outside_center + inside_center)
                candidates.append(
                    (score, -abs(pair_center - event_ms), outside_index, inside_index)
                )
        if not candidates:
            continue
        score, _timing, outside_index, inside_index = max(candidates)
        used_tracks.add(outside_index)
        used_tracks.add(inside_index)

        outside_first, outside_last = snapshot.track_time_bounds_ms[outside_index]
        inside_first, inside_last = snapshot.track_time_bounds_ms[inside_index]
        outside_center = 0.5 * (outside_first + outside_last)
        inside_center = 0.5 * (inside_first + inside_last)
        direction = "entry" if outside_center < inside_center else "exit"
        if direction == "entry":
            source_index, arrival_index = outside_index, inside_index
        else:
            source_index, arrival_index = inside_index, outside_index
        source_actor = snapshot.track_actor_ids[source_index]
        arrival_actor = snapshot.track_actor_ids[arrival_index]
        actor_id = source_actor if source_actor is not None and source_actor == arrival_actor else None
        paired.append(
            {
                **dict(hypothesis),
                "direction": direction,
                "source_track_key": snapshot.track_keys[source_index],
                "arrival_track_key": snapshot.track_keys[arrival_index],
                "appearance_score": float(score),
                "outside_center_ms": outside_center,
                "inside_center_ms": inside_center,
                "scorer_source_actor_id": source_actor,
                "scorer_arrival_actor_id": arrival_actor,
                "scorer_actor_id": actor_id,
                "scorer_wrong_actor_pair": (
                    source_actor is not None
                    and arrival_actor is not None
                    and source_actor != arrival_actor
                ),
            }
        )
    return paired


def explicit_tracklet_transfers(
    snapshot: SceneSnapshot,
    *,
    match_threshold: float = 0.5,
    top_k: int = 5,
    maximum_transition_ms: float = 2_600.0,
) -> list[dict[str, Any]]:
    """Infer completed camera transfers directly from appearance tracklets.

    This is intentionally simpler than the learned scene proposer.  A pair is
    eligible only when one camera-local tracklet has ended before the matching
    tracklet starts on the other camera, and that non-overlap gap fits inside
    the already-frozen V30 passage transition window.  Identity comes only from
    the existing PersonViT gallery score; direction comes only from temporal
    order.  Scorer actor labels are attached after selection for diagnostics
    and never participate in the decision.
    """

    if maximum_transition_ms <= 0.0:
        raise ValueError("maximum_transition_ms must be positive")

    candidates: list[tuple[float, float, int, int, str, float]] = []
    track_count = len(snapshot.track_keys)
    for outside_index in range(track_count):
        if snapshot.track_keys[outside_index][0] != "outside":
            continue
        outside_gallery = snapshot.track_appearance_galleries[outside_index]
        if not outside_gallery:
            continue
        outside_first, outside_last = snapshot.track_time_bounds_ms[outside_index]
        for inside_index in range(track_count):
            if snapshot.track_keys[inside_index][0] != "inside":
                continue
            inside_gallery = snapshot.track_appearance_galleries[inside_index]
            if not inside_gallery:
                continue
            inside_first, inside_last = snapshot.track_time_bounds_ms[inside_index]
            score = _appearance_gallery_score(outside_gallery, inside_gallery, top_k=top_k)
            if score is None or score < match_threshold:
                continue

            if outside_last <= inside_first:
                direction = "entry"
                gap_ms = inside_first - outside_last
                event_ms = 0.5 * (outside_last + inside_first)
            elif inside_last <= outside_first:
                direction = "exit"
                gap_ms = outside_first - inside_last
                event_ms = 0.5 * (inside_last + outside_first)
            else:
                # Overlapping visibility is not a completed camera handoff.
                continue
            if gap_ms > maximum_transition_ms:
                continue
            candidates.append(
                (float(score), -float(gap_ms), outside_index, inside_index, direction, event_ms)
            )

    used_tracks: set[int] = set()
    transfers: list[dict[str, Any]] = []
    for score, negative_gap, outside_index, inside_index, direction, event_ms in sorted(
        candidates,
        reverse=True,
    ):
        if outside_index in used_tracks or inside_index in used_tracks:
            continue
        used_tracks.add(outside_index)
        used_tracks.add(inside_index)
        if direction == "entry":
            source_index, arrival_index = outside_index, inside_index
        else:
            source_index, arrival_index = inside_index, outside_index
        source_actor = snapshot.track_actor_ids[source_index]
        arrival_actor = snapshot.track_actor_ids[arrival_index]
        actor_id = source_actor if source_actor is not None and source_actor == arrival_actor else None
        transfers.append(
            {
                "direction": direction,
                "timestamp_ms": float(event_ms),
                "decision_timestamp_ms": float(snapshot.cutoff_ms),
                "confidence": float(score),
                "source_track_key": snapshot.track_keys[source_index],
                "arrival_track_key": snapshot.track_keys[arrival_index],
                "appearance_score": float(score),
                "transition_gap_ms": float(-negative_gap),
                "scorer_source_actor_id": source_actor,
                "scorer_arrival_actor_id": arrival_actor,
                "scorer_actor_id": actor_id,
                "scorer_wrong_actor_pair": (
                    source_actor is not None
                    and arrival_actor is not None
                    and source_actor != arrival_actor
                ),
            }
        )
    return transfers


@dataclass(slots=True)
class _CausalIdentitySideState:
    """Bounded passage-appearance memory for one transient logical identity."""

    galleries: dict[str, list[tuple[float, np.ndarray]]]
    visit_role: str
    visit_track_key: tuple[str, int]
    visit_actor_id: str | None
    last_seen_by_role: dict[str, float | None]
    last_seen_ms: float


def _append_timed_novel_embedding(
    gallery: list[tuple[float, np.ndarray]],
    timestamp_ms: float,
    embedding: np.ndarray,
    *,
    history_ms: float,
    novelty_similarity: float,
) -> None:
    cutoff = float(timestamp_ms) - history_ms
    gallery[:] = [(ts, item) for ts, item in gallery if ts >= cutoff - 1e-9]
    if (
        not gallery
        or max(float(np.dot(embedding, item)) for _ts, item in gallery)
        < novelty_similarity
    ):
        gallery.append((float(timestamp_ms), embedding))


def _gallery_vectors(
    gallery: list[tuple[float, np.ndarray]],
    *,
    now_ms: float,
    history_ms: float,
) -> list[np.ndarray]:
    cutoff = float(now_ms) - history_ms
    gallery[:] = [(ts, item) for ts, item in gallery if ts >= cutoff - 1e-9]
    return [item for _ts, item in gallery]


def causal_identity_side_passages(
    result: Mapping[str, Any],
    *,
    match_threshold: float = 0.5,
    minimum_margin: float = 0.04,
    top_k: int = 5,
    novelty_similarity: float = 0.9995,
    identity_memory_ms: float = 10_000.0,
    decision_hold_ms: float = 400.0,
    missing_after_ms: float = 220.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Count causal side changes for non-transitive appearance identities.

    Each camera-local track gets at most one logical-identity assignment.
    After the existing passage decision hold it may attach to one inactive
    identity as soon as the frozen appearance gate is unambiguous. If evidence
    is still weak, the track remains uncommitted instead of being forced into a
    new identity; only local-track retirement commits an unmatched track as a
    new root identity. Existing logical identities are never merged. Same-side
    fragments collapse into one visit; a completed opposite-side transfer emits
    one passage.

    Cross-camera matching reuses the frozen passage appearance semantics: a
    ten-second sparse PersonViT history, top-five pairwise score, 0.50 match
    gate, and the existing 0.04 ambiguity margin. The local stabilizer's
    five-vector gallery cap is intentionally not reused here because production
    passage appearance history is time-bounded rather than count-bounded.

    A candidate source visit must already be missing at decision time, and its
    last observation must not overlap the new track's first observation. Event
    time is the midpoint of that bounded source-to-arrival interval. Gaps beyond
    the appearance-history lifetime expire and therefore abstain.

    Synthetic ``scorer_actor_id`` values are attached only after an observable
    assignment has been chosen. They never participate in matching.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if minimum_margin < 0.0:
        raise ValueError("minimum_margin must be non-negative")
    if identity_memory_ms <= 0.0:
        raise ValueError("identity_memory_ms must be positive")
    if decision_hold_ms < 0.0:
        raise ValueError("decision_hold_ms must be non-negative")
    if missing_after_ms < 0.0:
        raise ValueError("missing_after_ms must be non-negative")

    observations = sorted(
        result.get("observations") or (),
        key=lambda row: (
            float(row["timestamp_ms"]),
            str(row["camera_role"]),
            int(row["track_id"]),
        ),
    )
    if not observations:
        return [], {
            "identity_states": 0,
            "local_tracks": 0,
            "events": 0,
            "gallery_vectors": 0,
            "peak_identity_states": 0,
            "peak_local_tracks": 0,
            "peak_gallery_vectors": 0,
        }

    track_rows: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in observations:
        key = (str(row["camera_role"]), int(row["track_id"]))
        track_rows.setdefault(key, []).append(row)
    track_start_ms = {
        key: float(rows[0]["timestamp_ms"])
        for key, rows in track_rows.items()
    }
    track_end_ms = {
        key: float(rows[-1]["timestamp_ms"])
        for key, rows in track_rows.items()
    }
    match_ready_ms = {
        key: track_start_ms[key] + decision_hold_ms
        for key in track_rows
    }
    retirement_ms = {
        key: track_end_ms[key] + missing_after_ms
        for key in track_rows
    }

    local_identity: dict[tuple[str, int], int] = {}
    local_galleries: dict[tuple[str, int], list[tuple[float, np.ndarray]]] = {}
    local_last_seen_ms: dict[tuple[str, int], float] = {}
    local_actor_id: dict[tuple[str, int], str] = {}
    identities: dict[int, _CausalIdentitySideState] = {}
    next_identity_id = 0
    events: list[dict[str, Any]] = []
    peak_identity_states = 0
    peak_local_tracks = 0
    peak_gallery_vectors = 0

    def vector_count() -> int:
        return sum(
            len(state.galleries["outside"]) + len(state.galleries["inside"])
            for state in identities.values()
        )

    def update_peaks() -> None:
        nonlocal peak_identity_states, peak_local_tracks, peak_gallery_vectors
        peak_identity_states = max(peak_identity_states, len(identities))
        peak_local_tracks = max(peak_local_tracks, len(local_galleries))
        peak_gallery_vectors = max(peak_gallery_vectors, vector_count())

    def prune(now_ms: float) -> None:
        history_cutoff = float(now_ms) - identity_memory_ms
        stale_tracks = [
            key
            for key, last_seen_ms in local_last_seen_ms.items()
            if last_seen_ms < history_cutoff - 1e-9
        ]
        for key in stale_tracks:
            local_identity.pop(key, None)
            local_galleries.pop(key, None)
            local_last_seen_ms.pop(key, None)
            local_actor_id.pop(key, None)

        stale_identities = [
            identity_id
            for identity_id, state in identities.items()
            if state.last_seen_ms < history_cutoff - 1e-9
        ]
        for identity_id in stale_identities:
            identities.pop(identity_id, None)
            for key in [
                item_key
                for item_key, bound_identity in local_identity.items()
                if bound_identity == identity_id
            ]:
                local_identity.pop(key, None)

        for state in identities.values():
            for role in ("outside", "inside"):
                _gallery_vectors(
                    state.galleries[role],
                    now_ms=now_ms,
                    history_ms=identity_memory_ms,
                )
        for key, gallery in list(local_galleries.items()):
            _gallery_vectors(
                gallery,
                now_ms=now_ms,
                history_ms=identity_memory_ms,
            )
            if not gallery and key not in local_identity:
                local_galleries.pop(key, None)

    def append_state_gallery(
        state: _CausalIdentitySideState,
        role: str,
        entries: Iterable[tuple[float, np.ndarray]],
        *,
        now_ms: float,
    ) -> None:
        for entry_ms, embedding in entries:
            if entry_ms > now_ms + 1e-9:
                continue
            _append_timed_novel_embedding(
                state.galleries[role],
                entry_ms,
                embedding,
                history_ms=identity_memory_ms,
                novelty_similarity=novelty_similarity,
            )

    def assign_track(
        track_key: tuple[str, int],
        now_ms: float,
        *,
        commit_if_unmatched: bool,
    ) -> bool:
        nonlocal next_identity_id
        if track_key in local_identity:
            return True
        if not commit_if_unmatched and now_ms + 1e-9 < match_ready_ms[track_key]:
            return False
        track_gallery = local_galleries.get(track_key) or []
        track_vectors = _gallery_vectors(
            track_gallery,
            now_ms=now_ms,
            history_ms=identity_memory_ms,
        )
        if not track_vectors:
            return False

        role = track_key[0]
        first_seen_ms = track_start_ms[track_key]
        ranked: list[tuple[float, float, int, int]] = []
        for identity_id, state in identities.items():
            previous_role = state.visit_role
            previous_last_seen = state.last_seen_by_role.get(previous_role)
            if previous_last_seen is None:
                continue
            if now_ms - float(previous_last_seen) < missing_after_ms - 1e-9:
                # The current visit is still physically active. Do not explain a
                # second track with it yet.
                continue
            if float(previous_last_seen) > first_seen_ms + 1e-9:
                # Overlapping local visits are not a completed handoff.
                continue
            reference_vectors = _gallery_vectors(
                state.galleries[previous_role],
                now_ms=now_ms,
                history_ms=identity_memory_ms,
            )
            score = _appearance_gallery_score(
                reference_vectors,
                track_vectors,
                top_k=top_k,
            )
            if score is None:
                continue
            ranked.append((float(score), float(state.last_seen_ms), -identity_id, identity_id))
        ranked.sort(reverse=True)

        chosen_identity: int | None = None
        chosen_score: float | None = None
        if ranked and ranked[0][0] >= match_threshold:
            second_score = ranked[1][0] if len(ranked) > 1 else -1.0
            if ranked[0][0] - second_score >= minimum_margin:
                chosen_score = ranked[0][0]
                chosen_identity = ranked[0][3]

        if chosen_identity is None and not commit_if_unmatched:
            return False
        if chosen_identity is None:
            chosen_identity = next_identity_id
            next_identity_id += 1
            identities[chosen_identity] = _CausalIdentitySideState(
                galleries={"outside": [], "inside": []},
                visit_role=role,
                visit_track_key=track_key,
                visit_actor_id=local_actor_id.get(track_key),
                last_seen_by_role={"outside": None, "inside": None},
                last_seen_ms=local_last_seen_ms.get(track_key, now_ms),
            )

        state = identities[chosen_identity]
        previous_role = state.visit_role
        previous_track_key = state.visit_track_key
        previous_actor_id = state.visit_actor_id
        previous_last_seen = state.last_seen_by_role.get(previous_role)
        arrival_actor_id = local_actor_id.get(track_key)

        if previous_role != role and previous_last_seen is not None:
            direction = "entry" if previous_role == "outside" else "exit"
            events.append(
                {
                    "direction": direction,
                    "timestamp_ms": 0.5 * (float(previous_last_seen) + first_seen_ms),
                    "decision_timestamp_ms": float(now_ms),
                    "confidence": float(chosen_score),
                    "source_track_key": previous_track_key,
                    "arrival_track_key": track_key,
                    "appearance_score": chosen_score,
                    "scorer_source_actor_id": previous_actor_id,
                    "scorer_arrival_actor_id": arrival_actor_id,
                    "scorer_actor_id": (
                        previous_actor_id
                        if previous_actor_id is not None and previous_actor_id == arrival_actor_id
                        else None
                    ),
                    "scorer_wrong_actor_pair": (
                        previous_actor_id is not None
                        and arrival_actor_id is not None
                        and previous_actor_id != arrival_actor_id
                    ),
                }
            )
            state.visit_role = role
            state.visit_track_key = track_key
            state.visit_actor_id = arrival_actor_id
            # This camera may contain appearance from an older visit by the same
            # logical identity. A side change starts a new visit, so do not let
            # that stale destination-side gallery influence the next return.
            state.galleries[role].clear()
        elif previous_role == role:
            state.visit_track_key = track_key
            state.visit_actor_id = arrival_actor_id

        local_identity[track_key] = chosen_identity
        append_state_gallery(
            state,
            role,
            track_gallery,
            now_ms=now_ms,
        )
        observed_last = local_last_seen_ms.get(track_key, first_seen_ms)
        state.last_seen_by_role[role] = float(observed_last)
        state.last_seen_ms = max(float(state.last_seen_ms), float(observed_last))
        update_peaks()
        return True

    timeline: list[tuple[float, int, tuple[str, int], Mapping[str, Any] | None]] = []
    for row in observations:
        key = (str(row["camera_role"]), int(row["track_id"]))
        timeline.append((float(row["timestamp_ms"]), 0, key, row))
    for key, ready_ms in match_ready_ms.items():
        timeline.append((float(ready_ms), 1, key, None))
    for key, retired_ms in retirement_ms.items():
        timeline.append((float(retired_ms), 2, key, None))
    timeline.sort(key=lambda item: (item[0], item[1], item[2][0], item[2][1]))

    for timestamp_ms, kind, track_key, row in timeline:
        prune(timestamp_ms)
        if kind == 1:
            assign_track(track_key, timestamp_ms, commit_if_unmatched=False)
            continue
        if kind == 2:
            assign_track(track_key, timestamp_ms, commit_if_unmatched=True)
            continue

        assert row is not None
        local_last_seen_ms[track_key] = timestamp_ms
        if row.get("scorer_actor_id") is not None:
            local_actor_id[track_key] = str(row["scorer_actor_id"])

        raw_embedding = row.get("appearance_embedding")
        if raw_embedding is not None:
            embedding = np.asarray(raw_embedding, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(embedding))
            if norm > 1e-8:
                embedding = np.ascontiguousarray(embedding / norm, dtype=np.float32)
                track_gallery = local_galleries.setdefault(track_key, [])
                _append_timed_novel_embedding(
                    track_gallery,
                    timestamp_ms,
                    embedding,
                    history_ms=identity_memory_ms,
                    novelty_similarity=novelty_similarity,
                )
                bound_identity = local_identity.get(track_key)
                if bound_identity is not None and bound_identity in identities:
                    state = identities[bound_identity]
                    _append_timed_novel_embedding(
                        state.galleries[track_key[0]],
                        timestamp_ms,
                        embedding,
                        history_ms=identity_memory_ms,
                        novelty_similarity=novelty_similarity,
                    )
                    state.last_seen_by_role[track_key[0]] = timestamp_ms
                    state.last_seen_ms = timestamp_ms
                elif timestamp_ms + 1e-9 >= match_ready_ms[track_key]:
                    assign_track(track_key, timestamp_ms, commit_if_unmatched=False)
        update_peaks()

    final_ms = max(
        max(float(row["timestamp_ms"]) for row in observations),
        max(retirement_ms.values(), default=0.0),
    )
    prune(final_ms)
    diagnostics = {
        "identity_states": len(identities),
        "local_tracks": len(local_galleries),
        "events": len(events),
        "gallery_vectors": vector_count(),
        "peak_identity_states": peak_identity_states,
        "peak_local_tracks": peak_local_tracks,
        "peak_gallery_vectors": peak_gallery_vectors,
    }
    return events, diagnostics


def deduplicate_predictions(
    predictions: Iterable[dict[str, Any]],
    *,
    refractory_ms: float = 1_200.0,
) -> list[dict[str, Any]]:
    """Bound repeated online emissions using only predicted local track keys."""

    kept: list[dict[str, Any]] = []
    for event in sorted(predictions, key=lambda item: float(item["decision_timestamp_ms"])):
        duplicate = next(
            (
                prior
                for prior in reversed(kept)
                if event["direction"] == prior["direction"]
                and event["source_track_key"] == prior["source_track_key"]
                and event["arrival_track_key"] == prior["arrival_track_key"]
                and float(event["decision_timestamp_ms"]) - float(prior["decision_timestamp_ms"])
                <= refractory_ms
            ),
            None,
        )
        if duplicate is None:
            kept.append(event)
    return kept


def score_world_predictions(
    result: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    *,
    tolerance_ms: float = 1_500.0,
) -> dict[str, Any]:
    matched_predictions: set[int] = set()
    matches: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for truth in result.get("truth") or ():
        candidates = [
            (index, prediction)
            for index, prediction in enumerate(predictions)
            if index not in matched_predictions
            and prediction["direction"] == truth["direction"]
            and prediction.get("scorer_actor_id") == truth["actor_id"]
            and abs(float(prediction["timestamp_ms"]) - float(truth["timestamp_ms"])) <= tolerance_ms
        ]
        if not candidates:
            misses.append(dict(truth))
            continue
        index, prediction = min(
            candidates,
            key=lambda item: abs(float(item[1]["timestamp_ms"]) - float(truth["timestamp_ms"])),
        )
        matched_predictions.add(index)
        matches.append(
            {
                "truth": dict(truth),
                "event": dict(prediction),
                "decision_delay_ms": float(prediction["decision_timestamp_ms"]) - float(truth["timestamp_ms"]),
            }
        )
    false_events = [
        dict(prediction)
        for index, prediction in enumerate(predictions)
        if index not in matched_predictions
    ]
    return {
        "world_id": str(result["world"]["world_id"]),
        "matches": matches,
        "misses": misses,
        "false_events": false_events,
        "event_count_exact": len(predictions) == len(result.get("truth") or ()),
    }


def summarize_world_scores(
    world_scores: Sequence[Mapping[str, Any]],
    observability: Sequence[TruthObservability],
) -> dict[str, Any]:
    truth_count = sum(len(row["matches"]) + len(row["misses"]) for row in world_scores)
    matched = sum(len(row["matches"]) for row in world_scores)
    false = sum(len(row["false_events"]) for row in world_scores)
    wrong_actor = sum(
        int(bool(event.get("scorer_wrong_actor_pair")))
        for row in world_scores
        for event in row["false_events"]
    )
    delays = [
        float(match["decision_delay_ms"])
        for row in world_scores
        for match in row["matches"]
    ]
    observable_keys = {
        (row.world_id, row.actor_id, row.direction, round(row.timestamp_ms, 3))
        for row in observability
        if row.pair_observable
    }
    well_observed_keys = {
        (row.world_id, row.actor_id, row.direction, round(row.timestamp_ms, 3))
        for row in observability
        if row.well_observed
    }
    matched_keys = {
        (
            str(row["world_id"]),
            str(match["truth"]["actor_id"]),
            str(match["truth"]["direction"]),
            round(float(match["truth"]["timestamp_ms"]), 3),
        )
        for row in world_scores
        for match in row["matches"]
    }
    precision = matched / max(1, matched + false)
    recall = matched / max(1, truth_count)
    return {
        "worlds": len(world_scores),
        "expected_events": truth_count,
        "matched_events": matched,
        "false_events": false,
        "wrong_actor_pair_events": wrong_actor,
        "precision": precision,
        "recall": recall,
        "f1": 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall),
        "event_count_exact_worlds": sum(bool(row["event_count_exact"]) for row in world_scores),
        "event_count_exact_rate": sum(bool(row["event_count_exact"]) for row in world_scores) / max(1, len(world_scores)),
        "observable_truth_events": len(observable_keys),
        "observable_matched_events": len(observable_keys & matched_keys),
        "observable_recall": len(observable_keys & matched_keys) / max(1, len(observable_keys)),
        "well_observed_truth_events": len(well_observed_keys),
        "well_observed_matched_events": len(well_observed_keys & matched_keys),
        "well_observed_recall": len(well_observed_keys & matched_keys) / max(1, len(well_observed_keys)),
        "unobservable_truth_events": truth_count - len(observable_keys),
        "decision_delay_ms": {
            "median": None if not delays else float(np.quantile(delays, 0.5)),
            "p90": None if not delays else float(np.quantile(delays, 0.9)),
            "p95": None if not delays else float(np.quantile(delays, 0.95)),
            "max": None if not delays else max(delays),
        },
    }
