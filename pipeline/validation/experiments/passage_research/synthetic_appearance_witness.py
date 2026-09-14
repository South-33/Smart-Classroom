"""Compact causal PersonViT witness features for anonymous passage learning.

The passage model never receives raw PersonViT embeddings and never chooses a
person. This module turns sparse camera-local appearance galleries into a small
set of cosine/availability statistics that can corroborate an anonymous scene
transition. Absence of appearance remains representable rather than acting as
a hard veto.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.v30_profile import V30_PROFILE

from .synthetic_appearance_sidecar import AppearanceSidecar, ROLE_TO_CODE


WITNESS_FEATURE_NAMES = (
    "inside_track_count",
    "outside_track_count",
    "inside_exemplar_count",
    "outside_exemplar_count",
    "cross_track_pair_count",
    "best_cross_gallery_cosine",
    "second_cross_gallery_cosine",
    "best_cross_gallery_margin",
    "mean_cross_gallery_cosine",
    "inside_gallery_self_consistency",
    "outside_gallery_self_consistency",
    "inside_freshness",
    "outside_freshness",
)
WITNESS_FEATURE_DIM = len(WITNESS_FEATURE_NAMES)


@dataclass(frozen=True, slots=True)
class AppearanceWitnessConfig:
    history_ms: float = float(V30_PROFILE["appearance_gallery"]["source_history_ms"])
    gallery_size: int = int(V30_PROFILE["local_appearance"]["gallery_size"])
    novelty_similarity: float = float(V30_PROFILE["appearance_gallery"]["novelty_similarity"])
    cross_gallery_top_k: int = int(V30_PROFILE["passage_pairing"]["personvit_top_k"])
    count_scale: float = 4.0

    def __post_init__(self) -> None:
        if self.history_ms <= 0.0:
            raise ValueError("history_ms must be positive")
        if self.gallery_size <= 0:
            raise ValueError("gallery_size must be positive")
        if self.cross_gallery_top_k <= 0:
            raise ValueError("cross_gallery_top_k must be positive")
        if self.count_scale <= 0.0:
            raise ValueError("count_scale must be positive")


@dataclass(slots=True)
class _GalleryState:
    exemplars: list[np.ndarray]
    last_seen_ms: float


def _normalized(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        return np.ascontiguousarray(value)
    return np.ascontiguousarray(value / norm)


def _append_gallery(
    state: _GalleryState | None,
    embedding: np.ndarray,
    timestamp_ms: float,
    *,
    config: AppearanceWitnessConfig,
) -> _GalleryState:
    current = _normalized(embedding)
    if state is None:
        return _GalleryState(exemplars=[current], last_seen_ms=float(timestamp_ms))
    if (
        not state.exemplars
        or max(float(np.dot(current, exemplar)) for exemplar in state.exemplars)
        < config.novelty_similarity
    ):
        state.exemplars.append(current)
        if len(state.exemplars) > config.gallery_size:
            del state.exemplars[: len(state.exemplars) - config.gallery_size]
    state.last_seen_ms = float(timestamp_ms)
    return state


def _prune(
    galleries: dict[int, _GalleryState],
    timestamp_ms: float,
    *,
    config: AppearanceWitnessConfig,
) -> None:
    cutoff = float(timestamp_ms) - config.history_ms
    for track_id in list(galleries):
        if galleries[track_id].last_seen_ms < cutoff - 1e-9:
            galleries.pop(track_id, None)


def _gallery_score(
    left: _GalleryState,
    right: _GalleryState,
    *,
    top_k: int,
) -> float:
    scores = sorted(
        (
            float(np.dot(left_value, right_value))
            for left_value in left.exemplars
            for right_value in right.exemplars
        ),
        reverse=True,
    )
    if not scores:
        return 0.0
    return float(np.mean(scores[: min(top_k, len(scores))]))


def _role_self_consistency(galleries: Mapping[int, _GalleryState]) -> float:
    track_scores: list[float] = []
    for state in galleries.values():
        pair_scores = [
            float(np.dot(state.exemplars[left], state.exemplars[right]))
            for left in range(len(state.exemplars))
            for right in range(left + 1, len(state.exemplars))
        ]
        if pair_scores:
            track_scores.append(float(np.mean(pair_scores)))
    return 0.0 if not track_scores else float(np.mean(track_scores))


def _freshness(
    galleries: Mapping[int, _GalleryState],
    timestamp_ms: float,
    *,
    history_ms: float,
) -> float:
    if not galleries:
        return 0.0
    age_ms = max(
        0.0,
        float(timestamp_ms) - max(state.last_seen_ms for state in galleries.values()),
    )
    return max(0.0, 1.0 - min(1.0, age_ms / history_ms))


def witness_vector(
    inside: Mapping[int, _GalleryState],
    outside: Mapping[int, _GalleryState],
    timestamp_ms: float,
    *,
    config: AppearanceWitnessConfig,
) -> np.ndarray:
    pair_scores = sorted(
        (
            _gallery_score(left, right, top_k=config.cross_gallery_top_k)
            for left in inside.values()
            for right in outside.values()
        ),
        reverse=True,
    )
    best = pair_scores[0] if pair_scores else 0.0
    second = pair_scores[1] if len(pair_scores) > 1 else 0.0
    mean_cross = 0.0 if not pair_scores else float(np.mean(pair_scores))
    inside_exemplars = sum(len(state.exemplars) for state in inside.values())
    outside_exemplars = sum(len(state.exemplars) for state in outside.values())
    scale = config.count_scale
    return np.asarray(
        [
            min(1.0, len(inside) / scale),
            min(1.0, len(outside) / scale),
            min(1.0, inside_exemplars / (scale * config.gallery_size)),
            min(1.0, outside_exemplars / (scale * config.gallery_size)),
            min(1.0, len(pair_scores) / (scale * scale)),
            best,
            second,
            best - second if pair_scores else 0.0,
            mean_cross,
            _role_self_consistency(inside),
            _role_self_consistency(outside),
            _freshness(inside, timestamp_ms, history_ms=config.history_ms),
            _freshness(outside, timestamp_ms, history_ms=config.history_ms),
        ],
        dtype=np.float32,
    )


def _sidecar_updates(
    sidecar: AppearanceSidecar,
    sample_index: int,
    role: str,
) -> list[tuple[float, int, np.ndarray]]:
    role_code = ROLE_TO_CODE[role]
    subset = sidecar.sample_slice(sample_index)
    return [
        (
            float(sidecar.timestamps_ms[index]),
            int(sidecar.local_track_ids[index]),
            sidecar.embeddings[index],
        )
        for index in range(subset.start, subset.stop)
        if int(sidecar.slot_codes[index]) == role_code
    ]


def _advance_role(
    updates: Sequence[tuple[float, int, np.ndarray]],
    cursor: int,
    galleries: dict[int, _GalleryState],
    timestamp_ms: float,
    *,
    config: AppearanceWitnessConfig,
) -> int:
    while cursor < len(updates) and updates[cursor][0] <= float(timestamp_ms) + 1e-6:
        update_ms, track_id, embedding = updates[cursor]
        galleries[track_id] = _append_gallery(
            galleries.get(track_id),
            embedding,
            update_ms,
            config=config,
        )
        cursor += 1
    _prune(galleries, timestamp_ms, config=config)
    return cursor


def build_witness_sequence(
    sidecar: AppearanceSidecar,
    sample_index: int,
    timestamps_ms: np.ndarray,
    *,
    config: AppearanceWitnessConfig,
) -> np.ndarray:
    inside_updates = _sidecar_updates(sidecar, sample_index, "inside")
    outside_updates = _sidecar_updates(sidecar, sample_index, "outside")
    inside: dict[int, _GalleryState] = {}
    outside: dict[int, _GalleryState] = {}
    inside_cursor = 0
    outside_cursor = 0
    features = np.zeros((len(timestamps_ms), WITNESS_FEATURE_DIM), dtype=np.float32)
    for step, timestamp_ms in enumerate(timestamps_ms):
        inside_cursor = _advance_role(
            inside_updates,
            inside_cursor,
            inside,
            float(timestamp_ms),
            config=config,
        )
        outside_cursor = _advance_role(
            outside_updates,
            outside_cursor,
            outside,
            float(timestamp_ms),
            config=config,
        )
        features[step] = witness_vector(
            inside,
            outside,
            float(timestamp_ms),
            config=config,
        )
    return features


def build_mismatched_witness_sequence(
    sidecar: AppearanceSidecar,
    primary_index: int,
    donor_index: int,
    primary_timestamps_ms: np.ndarray,
    donor_timestamps_ms: np.ndarray,
    *,
    config: AppearanceWitnessConfig,
) -> np.ndarray:
    """Pair primary Camera A appearance with donor Camera B by scene tick index."""

    inside_updates = _sidecar_updates(sidecar, primary_index, "inside")
    outside_updates = _sidecar_updates(sidecar, donor_index, "outside")
    inside: dict[int, _GalleryState] = {}
    outside: dict[int, _GalleryState] = {}
    inside_cursor = 0
    outside_cursor = 0
    shared_steps = min(len(primary_timestamps_ms), len(donor_timestamps_ms))
    features = np.zeros((len(primary_timestamps_ms), WITNESS_FEATURE_DIM), dtype=np.float32)
    for step, primary_ms in enumerate(primary_timestamps_ms):
        inside_cursor = _advance_role(
            inside_updates,
            inside_cursor,
            inside,
            float(primary_ms),
            config=config,
        )
        if step < shared_steps:
            donor_ms = float(donor_timestamps_ms[step])
            outside_cursor = _advance_role(
                outside_updates,
                outside_cursor,
                outside,
                donor_ms,
                config=config,
            )
            witness_ms = max(float(primary_ms), donor_ms)
        else:
            # This mirrors _mismatch_scene_feature_arrays: when the donor world
            # ends, Camera B becomes absent instead of leaving stale evidence.
            outside.clear()
            witness_ms = float(primary_ms)
        features[step] = witness_vector(
            inside,
            outside,
            witness_ms,
            config=config,
        )
    return features


def assert_sidecar_matches_cache(
    sidecar: AppearanceSidecar,
    runtime_records: Sequence[Mapping[str, object]],
) -> None:
    sample_ids = tuple(str(record["sample_id"]) for record in runtime_records)
    if sidecar.sample_ids != sample_ids:
        raise RuntimeError("appearance sidecar sample order does not match runtime cache")
