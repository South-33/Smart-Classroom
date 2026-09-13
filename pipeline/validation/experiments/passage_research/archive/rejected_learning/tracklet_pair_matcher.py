"""Research-only learned compatibility for two-camera passage tracklet pairs.

The model in this module does not own passage occurrence, direction, duplicate
suppression, occupancy, or person identity.  It scores one already-causal
outside/inside local-tracklet pair.  The surrounding passage grammar decides
whether that pair can become an event.

Synthetic actor IDs are used only while building training labels and while
attaching scorer diagnostics after a decision.  They never enter model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .scene_temporal_passage import (
    FEATURE_NAMES,
    SceneSnapshot,
    _appearance_gallery_score,
    build_snapshot,
    build_world_snapshots,
    world_ticks,
)


MAXIMUM_TRANSITION_MS = 2_600.0
APPEARANCE_TOP_K = 5
PAIR_SCALAR_DIM = 12
TRUTH_MATCH_TOLERANCE_MS = 1_500.0


@dataclass(frozen=True, slots=True)
class TrackletPairCandidate:
    """One causal opposite-camera handoff candidate with no scorer truth."""

    outside_index: int
    inside_index: int
    source_index: int
    arrival_index: int
    direction: str
    transition_gap_ms: float
    event_timestamp_ms: float


@dataclass(frozen=True, slots=True)
class TrackletPairExample:
    """Training wrapper around a runtime-safe candidate.

    ``label`` is the only field derived from scorer truth.  Runtime inference
    constructs the same candidates without this field.
    """

    snapshot: SceneSnapshot
    candidate: TrackletPairCandidate
    label: int


@dataclass(frozen=True, slots=True)
class ScoredTrackletPair:
    candidate: TrackletPairCandidate
    positive_logit: float
    negative_logit: float
    probability: float
    appearance_score: float | None

    @property
    def margin(self) -> float:
        return self.positive_logit - self.negative_logit


@dataclass(frozen=True, slots=True)
class PairSupervisionResult:
    examples: tuple[TrackletPairExample, ...]
    truth_count: int
    supervised_truth_count: int
    positive_examples: int
    negative_examples: int
    positive_snapshots: int
    negative_snapshots: int

    @property
    def unsupervised_truth_count(self) -> int:
        return self.truth_count - self.supervised_truth_count


def causal_tracklet_pair_candidates(
    snapshot: SceneSnapshot,
    *,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
    require_appearance: bool = True,
) -> list[TrackletPairCandidate]:
    """Enumerate completed opposite-camera handoffs without scorer labels."""

    if maximum_transition_ms <= 0.0:
        raise ValueError("maximum_transition_ms must be positive")

    candidates: list[TrackletPairCandidate] = []
    track_count = len(snapshot.track_keys)
    for outside_index in range(track_count):
        if snapshot.track_keys[outside_index][0] != "outside":
            continue
        if require_appearance and not snapshot.track_appearance_galleries[outside_index]:
            continue
        outside_first, outside_last = snapshot.track_time_bounds_ms[outside_index]
        for inside_index in range(track_count):
            if snapshot.track_keys[inside_index][0] != "inside":
                continue
            if require_appearance and not snapshot.track_appearance_galleries[inside_index]:
                continue
            inside_first, inside_last = snapshot.track_time_bounds_ms[inside_index]
            if outside_last <= inside_first:
                direction = "entry"
                transition_gap_ms = inside_first - outside_last
                event_timestamp_ms = 0.5 * (outside_last + inside_first)
                source_index, arrival_index = outside_index, inside_index
            elif inside_last <= outside_first:
                direction = "exit"
                transition_gap_ms = outside_first - inside_last
                event_timestamp_ms = 0.5 * (inside_last + outside_first)
                source_index, arrival_index = inside_index, outside_index
            else:
                continue
            if transition_gap_ms > maximum_transition_ms:
                continue
            candidates.append(
                TrackletPairCandidate(
                    outside_index=outside_index,
                    inside_index=inside_index,
                    source_index=source_index,
                    arrival_index=arrival_index,
                    direction=direction,
                    transition_gap_ms=float(transition_gap_ms),
                    event_timestamp_ms=float(event_timestamp_ms),
                )
            )
    return candidates


def labelled_pair_examples(
    snapshot: SceneSnapshot,
    *,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
) -> list[TrackletPairExample]:
    """Attach synthetic scorer truth to runtime-safe candidates for training."""

    positive_pairs = {
        (target.source_index, target.arrival_index)
        for target in snapshot.targets
    }
    return [
        TrackletPairExample(
            snapshot=snapshot,
            candidate=candidate,
            label=int((candidate.source_index, candidate.arrival_index) in positive_pairs),
        )
        for candidate in causal_tracklet_pair_candidates(
            snapshot,
            maximum_transition_ms=maximum_transition_ms,
        )
    ]


def _candidate_actor_id(
    snapshot: SceneSnapshot,
    candidate: TrackletPairCandidate,
) -> str | None:
    source_actor = snapshot.track_actor_ids[candidate.source_index]
    arrival_actor = snapshot.track_actor_ids[candidate.arrival_index]
    if source_actor is None or source_actor != arrival_actor:
        return None
    return source_actor


def _truth_compatible_candidate(
    snapshot: SceneSnapshot,
    candidate: TrackletPairCandidate,
    truth: Mapping[str, Any],
    *,
    tolerance_ms: float,
) -> bool:
    actor_id = _candidate_actor_id(snapshot, candidate)
    return (
        actor_id is not None
        and actor_id == str(truth["actor_id"])
        and candidate.direction == str(truth["direction"])
        and abs(candidate.event_timestamp_ms - float(truth["timestamp_ms"])) <= tolerance_ms
    )


def first_observable_pair_supervision(
    result: Mapping[str, Any],
    *,
    negative_per_world: int = 6,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
    truth_match_tolerance_ms: float = TRUTH_MATCH_TOLERANCE_MS,
) -> PairSupervisionResult:
    """Label a true pair when its completed handoff first becomes representable.

    The earlier scene learner supervised a fixed decision tick roughly 500 ms
    after truth. Some slow crossings do not yet have a completed destination
    tracklet at that point. Pair supervision instead scans causal snapshots and
    uses the first snapshot where the true source/arrival pair exists.

    Scorer actor IDs and truth timestamps are used only to create labels. Model
    features remain exactly the runtime-safe tracklet tensors and pair context.
    ``truth_match_tolerance_ms`` reuses the existing scene scorer's frozen
    1.5-second truth/event window rather than introducing a fitted threshold.
    """

    if negative_per_world < 0:
        raise ValueError("negative_per_world must be non-negative")

    truths = [dict(item) for item in result.get("truth") or ()]
    if not truths:
        snapshots = build_world_snapshots(
            result,
            training=True,
            negative_per_world=negative_per_world,
        )
        examples = tuple(
            TrackletPairExample(snapshot=snapshot, candidate=candidate, label=0)
            for snapshot in snapshots
            for candidate in causal_tracklet_pair_candidates(
                snapshot,
                maximum_transition_ms=maximum_transition_ms,
            )
        )
        return PairSupervisionResult(
            examples=examples,
            truth_count=0,
            supervised_truth_count=0,
            positive_examples=0,
            negative_examples=len(examples),
            positive_snapshots=0,
            negative_snapshots=len(snapshots),
        )

    unmatched_truths = set(range(len(truths)))
    positive_batches: list[list[TrackletPairExample]] = []
    safe_negative_batches: list[list[TrackletPairExample]] = []

    for cutoff_ms in world_ticks(result):
        snapshot = build_snapshot(result, cutoff_ms)
        candidates = causal_tracklet_pair_candidates(
            snapshot,
            maximum_transition_ms=maximum_transition_ms,
        )
        if not candidates:
            continue

        assignments: dict[int, int] = {}
        used_candidates: set[int] = set()
        for truth_index in sorted(
            unmatched_truths,
            key=lambda index: (float(truths[index]["timestamp_ms"]), index),
        ):
            truth = truths[truth_index]
            compatible = [
                (candidate_index, candidate)
                for candidate_index, candidate in enumerate(candidates)
                if candidate_index not in used_candidates
                and _truth_compatible_candidate(
                    snapshot,
                    candidate,
                    truth,
                    tolerance_ms=truth_match_tolerance_ms,
                )
            ]
            if not compatible:
                continue
            candidate_index, _candidate = min(
                compatible,
                key=lambda item: (
                    abs(item[1].event_timestamp_ms - float(truth["timestamp_ms"])),
                    item[1].transition_gap_ms,
                    item[1].source_index,
                    item[1].arrival_index,
                ),
            )
            assignments[candidate_index] = truth_index
            used_candidates.add(candidate_index)

        if assignments:
            positive_batches.append(
                [
                    TrackletPairExample(
                        snapshot=snapshot,
                        candidate=candidate,
                        label=int(candidate_index in assignments),
                    )
                    for candidate_index, candidate in enumerate(candidates)
                ]
            )
            unmatched_truths.difference_update(assignments.values())
            continue

        # A later view of an already-supervised crossing is not a negative.
        # Only retain ticks where no candidate corresponds to any truth event.
        contains_true_pair = any(
            _truth_compatible_candidate(
                snapshot,
                candidate,
                truth,
                tolerance_ms=truth_match_tolerance_ms,
            )
            for candidate in candidates
            for truth in truths
        )
        if contains_true_pair:
            continue
        safe_negative_batches.append(
            [
                TrackletPairExample(snapshot=snapshot, candidate=candidate, label=0)
                for candidate in candidates
            ]
        )

    if len(safe_negative_batches) > negative_per_world:
        positions = np.linspace(0, len(safe_negative_batches) - 1, negative_per_world)
        safe_negative_batches = [
            safe_negative_batches[int(round(position))]
            for position in positions
        ]

    examples = tuple(
        example
        for batch in (*positive_batches, *safe_negative_batches)
        for example in batch
    )
    positive_count = sum(example.label for example in examples)
    return PairSupervisionResult(
        examples=examples,
        truth_count=len(truths),
        supervised_truth_count=len(truths) - len(unmatched_truths),
        positive_examples=positive_count,
        negative_examples=len(examples) - positive_count,
        positive_snapshots=len(positive_batches),
        negative_snapshots=len(safe_negative_batches),
    )


def _appearance_statistics(
    snapshot: SceneSnapshot,
    outside_index: int,
    inside_index: int,
) -> tuple[float, float, float, float]:
    outside = snapshot.track_appearance_galleries[outside_index]
    inside = snapshot.track_appearance_galleries[inside_index]
    if not outside or not inside:
        return (0.0, 0.0, 0.0, 0.0)
    first = np.asarray(outside, dtype=np.float32)
    second = np.asarray(inside, dtype=np.float32)
    similarities = (first @ second.T).reshape(-1)
    ordered = np.sort(similarities)[::-1]
    top_count = min(APPEARANCE_TOP_K, len(ordered))
    return (
        float(ordered[0]),
        float(np.mean(ordered[:top_count])),
        float(np.mean(similarities)),
        1.0,
    )


def pair_scalar_features(
    snapshot: SceneSnapshot,
    candidate: TrackletPairCandidate,
    *,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
) -> torch.Tensor:
    """Build fixed pair context using only production-observable evidence."""

    appearance = _appearance_statistics(
        snapshot,
        candidate.outside_index,
        candidate.inside_index,
    )
    scalars = (
        *snapshot.track_meta[candidate.outside_index].tolist(),
        *snapshot.track_meta[candidate.inside_index].tolist(),
        min(1.0, candidate.transition_gap_ms / maximum_transition_ms),
        float(candidate.direction == "entry"),
        *appearance,
    )
    if len(scalars) != PAIR_SCALAR_DIM:
        raise RuntimeError("tracklet-pair scalar feature contract changed")
    return torch.tensor(scalars, dtype=torch.float32)


def collate_pair_examples(
    examples: Sequence[TrackletPairExample],
    *,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
) -> dict[str, torch.Tensor]:
    if not examples:
        raise ValueError("pair batch must not be empty")
    outside_features = []
    outside_lengths = []
    inside_features = []
    inside_lengths = []
    pair_scalars = []
    labels = []
    for example in examples:
        snapshot = example.snapshot
        candidate = example.candidate
        outside_features.append(snapshot.track_features[candidate.outside_index])
        outside_lengths.append(snapshot.track_lengths[candidate.outside_index])
        inside_features.append(snapshot.track_features[candidate.inside_index])
        inside_lengths.append(snapshot.track_lengths[candidate.inside_index])
        pair_scalars.append(
            pair_scalar_features(
                snapshot,
                candidate,
                maximum_transition_ms=maximum_transition_ms,
            )
        )
        labels.append(example.label)
    return {
        "outside_features": torch.stack(outside_features),
        "outside_lengths": torch.stack(outside_lengths),
        "inside_features": torch.stack(inside_features),
        "inside_lengths": torch.stack(inside_lengths),
        "pair_scalars": torch.stack(pair_scalars),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def move_pair_batch(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


class TrackletPairScorer(nn.Module):
    """Small shared-history encoder plus pair compatibility head."""

    def __init__(
        self,
        *,
        feature_dim: int = len(FEATURE_NAMES),
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.history = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4 + PAIR_SCALAR_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )

    def _encode(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(
            features,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _output, hidden = self.history(packed)
        return hidden[-1]

    def forward(
        self,
        outside_features: torch.Tensor,
        outside_lengths: torch.Tensor,
        inside_features: torch.Tensor,
        inside_lengths: torch.Tensor,
        pair_scalars: torch.Tensor,
    ) -> torch.Tensor:
        outside = self._encode(outside_features, outside_lengths)
        inside = self._encode(inside_features, inside_lengths)
        pair = torch.cat(
            (
                outside,
                inside,
                torch.abs(outside - inside),
                outside * inside,
                pair_scalars,
            ),
            dim=-1,
        )
        return self.head(pair)


def pair_logits(model: TrackletPairScorer, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    return model(
        batch["outside_features"],
        batch["outside_lengths"],
        batch["inside_features"],
        batch["inside_lengths"],
        batch["pair_scalars"],
    )


def score_snapshot_pairs(
    model: TrackletPairScorer,
    snapshot: SceneSnapshot,
    *,
    device: torch.device,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
) -> list[ScoredTrackletPair]:
    candidates = causal_tracklet_pair_candidates(
        snapshot,
        maximum_transition_ms=maximum_transition_ms,
    )
    if not candidates:
        return []
    examples = [
        TrackletPairExample(snapshot=snapshot, candidate=candidate, label=0)
        for candidate in candidates
    ]
    batch = move_pair_batch(
        collate_pair_examples(examples, maximum_transition_ms=maximum_transition_ms),
        device,
    )
    with torch.no_grad():
        logits = pair_logits(model, batch)
        probabilities = logits.softmax(-1)[:, 1]
    scored: list[ScoredTrackletPair] = []
    for index, candidate in enumerate(candidates):
        appearance_score = _appearance_gallery_score(
            snapshot.track_appearance_galleries[candidate.outside_index],
            snapshot.track_appearance_galleries[candidate.inside_index],
            top_k=APPEARANCE_TOP_K,
        )
        scored.append(
            ScoredTrackletPair(
                candidate=candidate,
                positive_logit=float(logits[index, 1]),
                negative_logit=float(logits[index, 0]),
                probability=float(probabilities[index]),
                appearance_score=appearance_score,
            )
        )
    return scored


def mutual_unambiguous_positive_pairs(
    scored: Sequence[ScoredTrackletPair],
) -> list[ScoredTrackletPair]:
    """Fail closed unless each local track has exactly one positive partner.

    There is deliberately no fitted probability or margin threshold. The
    learned class must prefer positive over negative, and any second positive
    candidate sharing either local track makes the whole local choice
    ambiguous and therefore ineligible.
    """

    positive = [item for item in scored if item.margin > 0.0]
    by_outside: dict[int, list[ScoredTrackletPair]] = {}
    by_inside: dict[int, list[ScoredTrackletPair]] = {}
    for item in positive:
        by_outside.setdefault(item.candidate.outside_index, []).append(item)
        by_inside.setdefault(item.candidate.inside_index, []).append(item)

    accepted = [
        item
        for item in positive
        if len(by_outside[item.candidate.outside_index]) == 1
        and len(by_inside[item.candidate.inside_index]) == 1
    ]
    return sorted(
        accepted,
        key=lambda item: (
            item.candidate.event_timestamp_ms,
            item.candidate.outside_index,
            item.candidate.inside_index,
        ),
    )


def scored_pairs_to_transfers(
    snapshot: SceneSnapshot,
    scored: Sequence[ScoredTrackletPair],
) -> list[dict[str, Any]]:
    """Apply the fixed causal grammar after learned pair compatibility."""

    transfers: list[dict[str, Any]] = []
    for item in mutual_unambiguous_positive_pairs(scored):
        candidate = item.candidate
        source_actor = snapshot.track_actor_ids[candidate.source_index]
        arrival_actor = snapshot.track_actor_ids[candidate.arrival_index]
        actor_id = source_actor if source_actor is not None and source_actor == arrival_actor else None
        transfers.append(
            {
                "direction": candidate.direction,
                "timestamp_ms": candidate.event_timestamp_ms,
                "decision_timestamp_ms": float(snapshot.cutoff_ms),
                "confidence": item.probability,
                "source_track_key": snapshot.track_keys[candidate.source_index],
                "arrival_track_key": snapshot.track_keys[candidate.arrival_index],
                "appearance_score": item.appearance_score,
                "transition_gap_ms": candidate.transition_gap_ms,
                "pair_margin": item.margin,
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


def without_scorer_actor_ids(snapshot: SceneSnapshot) -> SceneSnapshot:
    """Test helper proving scorer truth is not required by model features."""

    return replace(snapshot, track_actor_ids=tuple(None for _ in snapshot.track_actor_ids))


def flatten_labelled_pairs(
    snapshots: Iterable[SceneSnapshot],
    *,
    maximum_transition_ms: float = MAXIMUM_TRANSITION_MS,
) -> list[TrackletPairExample]:
    return [
        example
        for snapshot in snapshots
        for example in labelled_pair_examples(
            snapshot,
            maximum_transition_ms=maximum_transition_ms,
        )
    ]
