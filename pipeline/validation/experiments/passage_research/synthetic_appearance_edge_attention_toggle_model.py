"""Anonymous scene parity with coherent motion+appearance edge attention.

This successor keeps the broad schema-3 scene evidence that is needed when a
person is missing from one camera, but it no longer collapses all appearance
into global best/runner-up statistics. Each current inside/outside camera-local
track pair is represented as one anonymous edge containing motion, timing,
tracker quality, and pair-specific PersonViT gallery evidence. A masked scalar
attention weight is applied to the *whole encoded edge*, so motion from one
candidate cannot be spliced with appearance from another candidate by a
dimension-wise max pool.

Appearance remains optional. An edge with no two-sided appearance still carries
its motion/timing features, and a tick with no cross-camera edge still carries
the full scene grid. Synthetic actor identity is never read by this module.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from .synthetic_appearance_sidecar import AppearanceSidecar, load_appearance_sidecar
from .synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    _GalleryState,
    _advance_role,
    _gallery_score,
    _sidecar_updates,
    assert_sidecar_matches_cache,
)
from .synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
    _match_world_events,
    build_scene_features,
    load_cache,
    runtime_camera_source_pair_complete,
)
from .synthetic_scene_toggle_event_model import (
    STATE_NAMES,
    STATE_TO_INDEX,
    _camera_contract_pairing_name,
    _mismatch_scene_feature_arrays,
    build_toggle_targets,
    decode_toggle_events,
    estimate_transition_matrix,
)


ARCHITECTURE = "stateful_scene_edge_attention_toggle_gru_v1"
TRACK_FEATURE_NAMES = (
    "first_cx",
    "first_cy",
    "last_cx",
    "last_cy",
    "delta_cx",
    "delta_cy",
    "duration_fraction",
    "recency_fraction",
    "observation_density",
    "mean_detection_confidence",
    "last_detection_confidence",
    "mean_association_margin",
    "last_association_margin",
    "association_reciprocal_fraction",
    "last_association_reciprocal",
    "last_bbox_area",
    "last_bbox_height",
    "mean_association_cost",
    "last_association_cost",
)
PAIR_TEMPORAL_FEATURE_NAMES = (
    "outside_minus_inside_first_time",
    "outside_minus_inside_last_time",
    "absolute_last_time_delta",
    "outside_before_inside_gap",
    "inside_before_outside_gap",
    "temporal_overlap",
)
APPEARANCE_EDGE_FEATURE_NAMES = (
    "appearance_available",
    "gallery_cosine",
    "inside_exemplar_fraction",
    "outside_exemplar_fraction",
    "inside_freshness",
    "outside_freshness",
    "inside_self_consistency",
    "outside_self_consistency",
    "appearance_last_seen_delta_fraction",
)
MOTION_PAIR_FEATURE_DIM = len(TRACK_FEATURE_NAMES) * 2 + len(PAIR_TEMPORAL_FEATURE_NAMES)
EDGE_FEATURE_DIM = MOTION_PAIR_FEATURE_DIM + len(APPEARANCE_EDGE_FEATURE_NAMES)
GLOBAL_FEATURE_NAMES = (
    "inside_track_count",
    "outside_track_count",
    "cross_camera_edge_count",
    "appearance_edge_count",
    "appearance_edge_fraction",
)
GLOBAL_FEATURE_DIM = len(GLOBAL_FEATURE_NAMES)


@dataclass(frozen=True, slots=True)
class _TrackSeries:
    track_id: int
    rows: tuple[Mapping[str, Any], ...]
    timestamps_ms: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _TrackWindow:
    track_id: int
    features: np.ndarray
    first_ms: float
    last_ms: float


@dataclass(frozen=True, slots=True)
class EdgeSequence:
    scene_features: np.ndarray
    edge_features: np.ndarray
    edge_mask: np.ndarray
    global_features: np.ndarray
    timestamps_ms: np.ndarray


@dataclass(frozen=True, slots=True)
class EdgeWorldRow:
    normal: EdgeSequence
    mismatch: EdgeSequence
    targets: np.ndarray


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _normalized_box(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(value) for value in row["bbox"])
    width, height = (float(value) for value in row["frame_size"])
    cx = _clip((x1 + x2) * 0.5 / width)
    cy = _clip((y1 + y2) * 0.5 / height)
    area = _clip((x2 - x1) * (y2 - y1) / (width * height))
    box_height = _clip((y2 - y1) / height)
    return cx, cy, area, box_height


def _finite_association_value(row: Mapping[str, Any], key: str) -> float:
    association = row.get("association", {})
    value = association.get(key)
    if value is None or not math.isfinite(float(value)):
        return 0.0
    return _clip(float(value))


def _track_series(runtime_record: Mapping[str, Any], role: str) -> list[_TrackSeries]:
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in runtime_record["runtime"]["observations"]:
        if str(row["camera_role"]) == role:
            grouped[int(row["local_track_id"])].append(row)
    result: list[_TrackSeries] = []
    for track_id in sorted(grouped):
        rows = tuple(
            sorted(
                grouped[track_id],
                key=lambda row: (float(row["timestamp_ms"]), int(row["frame_index"])),
            )
        )
        result.append(
            _TrackSeries(
                track_id=track_id,
                rows=rows,
                timestamps_ms=tuple(float(row["timestamp_ms"]) for row in rows),
            )
        )
    return result


def _track_window(
    series: _TrackSeries,
    *,
    tick_ms: float,
    history_ms: float,
    fps: float,
) -> _TrackWindow | None:
    start = bisect_left(series.timestamps_ms, tick_ms - history_ms)
    stop = bisect_right(series.timestamps_ms, tick_ms)
    if start >= stop:
        return None
    rows = series.rows[start:stop]
    first = rows[0]
    last = rows[-1]
    first_ms = float(first["timestamp_ms"])
    last_ms = float(last["timestamp_ms"])
    first_cx, first_cy, _first_area, _first_height = _normalized_box(first)
    last_cx, last_cy, last_area, last_height = _normalized_box(last)
    confidences = [float(row["detection_confidence"]) for row in rows]
    margins = [_finite_association_value(row, "margin") for row in rows]
    costs = [_finite_association_value(row, "cost") for row in rows]
    reciprocal = [
        1.0 if row.get("association", {}).get("reciprocal") is True else 0.0
        for row in rows
    ]
    expected_rows = max(1.0, history_ms * fps / 1000.0)
    features = np.asarray(
        [
            first_cx,
            first_cy,
            last_cx,
            last_cy,
            _clip(last_cx - first_cx, -1.0, 1.0),
            _clip(last_cy - first_cy, -1.0, 1.0),
            _clip((last_ms - first_ms) / history_ms),
            _clip((tick_ms - last_ms) / history_ms),
            _clip(len(rows) / expected_rows),
            _clip(float(np.mean(confidences))),
            _clip(confidences[-1]),
            _clip(float(np.mean(margins))),
            margins[-1],
            _clip(float(np.mean(reciprocal))),
            reciprocal[-1],
            last_area,
            last_height,
            _clip(float(np.mean(costs))),
            costs[-1],
        ],
        dtype=np.float32,
    )
    return _TrackWindow(
        track_id=series.track_id,
        features=features,
        first_ms=first_ms,
        last_ms=last_ms,
    )


def _motion_pair_features(
    inside: _TrackWindow,
    outside: _TrackWindow,
    *,
    history_ms: float,
) -> np.ndarray:
    overlap_ms = max(
        0.0,
        min(inside.last_ms, outside.last_ms) - max(inside.first_ms, outside.first_ms),
    )
    temporal = np.asarray(
        [
            _clip((outside.first_ms - inside.first_ms) / history_ms, -1.0, 1.0),
            _clip((outside.last_ms - inside.last_ms) / history_ms, -1.0, 1.0),
            _clip(abs(outside.last_ms - inside.last_ms) / history_ms),
            _clip(max(0.0, inside.first_ms - outside.last_ms) / history_ms),
            _clip(max(0.0, outside.first_ms - inside.last_ms) / history_ms),
            _clip(overlap_ms / history_ms),
        ],
        dtype=np.float32,
    )
    return np.concatenate((inside.features, outside.features, temporal)).astype(
        np.float32,
        copy=False,
    )


def _gallery_self_consistency(gallery: _GalleryState) -> float:
    pair_scores = [
        float(np.dot(gallery.exemplars[left], gallery.exemplars[right]))
        for left in range(len(gallery.exemplars))
        for right in range(left + 1, len(gallery.exemplars))
    ]
    return 0.0 if not pair_scores else float(np.mean(pair_scores))


def _appearance_edge_features(
    inside: _GalleryState | None,
    outside: _GalleryState | None,
    *,
    inside_tick_ms: float,
    outside_tick_ms: float,
    config: AppearanceWitnessConfig,
) -> np.ndarray:
    if inside is None or outside is None:
        return np.zeros(len(APPEARANCE_EDGE_FEATURE_NAMES), dtype=np.float32)
    inside_age = max(0.0, float(inside_tick_ms) - float(inside.last_seen_ms))
    outside_age = max(0.0, float(outside_tick_ms) - float(outside.last_seen_ms))
    return np.asarray(
        [
            1.0,
            _gallery_score(inside, outside, top_k=config.cross_gallery_top_k),
            _clip(len(inside.exemplars) / config.gallery_size),
            _clip(len(outside.exemplars) / config.gallery_size),
            1.0 - _clip(inside_age / config.history_ms),
            1.0 - _clip(outside_age / config.history_ms),
            _gallery_self_consistency(inside),
            _gallery_self_consistency(outside),
            _clip(abs(float(inside.last_seen_ms) - float(outside.last_seen_ms)) / config.history_ms),
        ],
        dtype=np.float32,
    )


def _edge_arrays(
    primary_record: Mapping[str, Any],
    outside_record: Mapping[str, Any],
    sidecar: AppearanceSidecar,
    primary_index: int,
    outside_index: int,
    *,
    primary_timestamps_ms: np.ndarray,
    outside_timestamps_ms: np.ndarray,
    config: FeatureConfig,
    appearance_config: AppearanceWitnessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inside_series = _track_series(primary_record, "inside")
    outside_series = _track_series(outside_record, "outside")
    inside_fps = float(primary_record["runtime"]["fps"])
    outside_fps = float(outside_record["runtime"]["fps"])
    inside_updates = _sidecar_updates(sidecar, primary_index, "inside")
    outside_updates = _sidecar_updates(sidecar, outside_index, "outside")
    inside_galleries: dict[int, _GalleryState] = {}
    outside_galleries: dict[int, _GalleryState] = {}
    inside_cursor = 0
    outside_cursor = 0
    edges_by_tick: list[list[np.ndarray]] = []
    globals_by_tick: list[list[float]] = []
    maximum_edges = 1
    shared_steps = min(len(primary_timestamps_ms), len(outside_timestamps_ms))

    for step, inside_tick in enumerate(primary_timestamps_ms.tolist()):
        inside_tick = float(inside_tick)
        inside_cursor = _advance_role(
            inside_updates,
            inside_cursor,
            inside_galleries,
            inside_tick,
            config=appearance_config,
        )
        inside_windows = [
            window
            for series in inside_series
            if (
                window := _track_window(
                    series,
                    tick_ms=inside_tick,
                    history_ms=config.history_ms,
                    fps=inside_fps,
                )
            )
            is not None
        ]
        if step < shared_steps:
            outside_tick = float(outside_timestamps_ms[step])
            outside_cursor = _advance_role(
                outside_updates,
                outside_cursor,
                outside_galleries,
                outside_tick,
                config=appearance_config,
            )
            outside_windows = [
                window
                for series in outside_series
                if (
                    window := _track_window(
                        series,
                        tick_ms=outside_tick,
                        history_ms=config.history_ms,
                        fps=outside_fps,
                    )
                )
                is not None
            ]
        else:
            outside_tick = inside_tick
            outside_galleries.clear()
            outside_windows = []

        edges: list[np.ndarray] = []
        appearance_edges = 0
        for inside_window in inside_windows:
            for outside_window in outside_windows:
                appearance = _appearance_edge_features(
                    inside_galleries.get(inside_window.track_id),
                    outside_galleries.get(outside_window.track_id),
                    inside_tick_ms=inside_tick,
                    outside_tick_ms=outside_tick,
                    config=appearance_config,
                )
                appearance_edges += int(appearance[0] > 0.5)
                edges.append(
                    np.concatenate(
                        (
                            _motion_pair_features(
                                inside_window,
                                outside_window,
                                history_ms=config.history_ms,
                            ),
                            appearance,
                        )
                    ).astype(np.float32, copy=False)
                )
        edges_by_tick.append(edges)
        maximum_edges = max(maximum_edges, len(edges))
        edge_count = len(edges)
        globals_by_tick.append(
            [
                _clip(len(inside_windows) / 4.0),
                _clip(len(outside_windows) / 4.0),
                _clip(edge_count / 16.0),
                _clip(appearance_edges / 16.0),
                appearance_edges / edge_count if edge_count else 0.0,
            ]
        )

    edge_features = np.zeros(
        (len(primary_timestamps_ms), maximum_edges, EDGE_FEATURE_DIM),
        dtype=np.float32,
    )
    edge_mask = np.zeros((len(primary_timestamps_ms), maximum_edges), dtype=bool)
    for tick_index, edges in enumerate(edges_by_tick):
        if edges:
            edge_features[tick_index, : len(edges)] = np.stack(edges)
            edge_mask[tick_index, : len(edges)] = True
    return edge_features, edge_mask, np.asarray(globals_by_tick, dtype=np.float32)


def build_edge_sequence(
    primary_record: Mapping[str, Any],
    sidecar: AppearanceSidecar,
    primary_index: int,
    *,
    config: FeatureConfig,
    appearance_config: AppearanceWitnessConfig,
    outside_record: Mapping[str, Any] | None = None,
    outside_index: int | None = None,
) -> EdgeSequence:
    """Build one causal runtime-only scene plus anonymous edge-set sequence."""

    donor = primary_record if outside_record is None else outside_record
    donor_index = primary_index if outside_index is None else int(outside_index)
    primary_scene, primary_timestamps = build_scene_features(primary_record, config=config)
    if outside_record is None:
        scene_features = primary_scene
        outside_timestamps = primary_timestamps
    else:
        donor_scene, outside_timestamps = build_scene_features(donor, config=config)
        scene_features = _mismatch_scene_feature_arrays(primary_scene, donor_scene)
    edge_features, edge_mask, global_features = _edge_arrays(
        primary_record,
        donor,
        sidecar,
        primary_index,
        donor_index,
        primary_timestamps_ms=primary_timestamps,
        outside_timestamps_ms=outside_timestamps,
        config=config,
        appearance_config=appearance_config,
    )
    return EdgeSequence(
        scene_features=scene_features,
        edge_features=edge_features,
        edge_mask=edge_mask,
        global_features=global_features,
        timestamps_ms=primary_timestamps,
    )


class EdgeAttentionSceneToggleGRU(nn.Module):
    def __init__(
        self,
        *,
        scene_dim: int,
        edge_dim: int = EDGE_FEATURE_DIM,
        edge_hidden_dim: int = 32,
        edge_context_dim: int = 24,
        fusion_dim: int = 64,
        hidden_size: int = 48,
    ) -> None:
        super().__init__()
        self.scene_norm = nn.LayerNorm(scene_dim)
        self.edge_encoder = nn.Sequential(
            nn.LayerNorm(edge_dim),
            nn.Linear(edge_dim, edge_hidden_dim),
            nn.GELU(),
            nn.Linear(edge_hidden_dim, edge_context_dim),
            nn.GELU(),
        )
        self.edge_attention = nn.Linear(edge_context_dim, 1, bias=False)
        fusion_input = scene_dim + edge_context_dim + GLOBAL_FEATURE_DIM
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_input),
            nn.Linear(fusion_input, fusion_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(fusion_dim, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, len(STATE_NAMES))

    def forward(
        self,
        scene_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_mask: torch.Tensor,
        global_features: torch.Tensor,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.edge_encoder(edge_features)
        scores = self.edge_attention(encoded).squeeze(-1)
        masked_scores = scores.masked_fill(~edge_mask, -torch.inf)
        has_edges = edge_mask.any(dim=2)
        safe_scores = torch.where(
            has_edges.unsqueeze(-1),
            masked_scores,
            torch.zeros_like(masked_scores),
        )
        weights = torch.softmax(safe_scores, dim=2)
        weights = torch.where(edge_mask, weights, torch.zeros_like(weights))
        context = (encoded * weights.unsqueeze(-1)).sum(dim=2)
        fused = torch.cat(
            (self.scene_norm(scene_features), context, global_features),
            dim=-1,
        )
        values = self.fusion(fused)
        if lengths is None:
            recurrent, _hidden = self.gru(values)
        else:
            packed = pack_padded_sequence(
                values,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            recurrent_packed, _hidden = self.gru(packed)
            recurrent, _ = pad_packed_sequence(
                recurrent_packed,
                batch_first=True,
                total_length=scene_features.shape[1],
            )
        return self.head(recurrent)


class EdgeAttentionToggleDataset(Dataset[EdgeWorldRow]):
    def __init__(
        self,
        cache: CacheData,
        sidecar: AppearanceSidecar,
        *,
        config: FeatureConfig,
        appearance_config: AppearanceWitnessConfig,
    ) -> None:
        if int(cache.manifest.get("schema_version", 0)) != 3:
            raise RuntimeError("edge-attention model requires a schema-3 cache")
        if len(cache.runtime_records) < 2:
            raise ValueError("edge-attention mismatch training requires at least two worlds")
        assert_sidecar_matches_cache(sidecar, cache.runtime_records)
        self.rows: list[EdgeWorldRow] = []
        state_counts: Counter[str] = Counter()
        maximum_edges = 0
        maximum_appearance_edges = 0
        normal_sequences = [
            build_edge_sequence(
                runtime_record,
                sidecar,
                index,
                config=config,
                appearance_config=appearance_config,
            )
            for index, runtime_record in enumerate(cache.runtime_records)
        ]
        for index, (runtime_record, label_record) in enumerate(
            zip(cache.runtime_records, cache.label_records, strict=True)
        ):
            donor_index = (index + 1) % len(cache.runtime_records)
            normal = normal_sequences[index]
            mismatch = build_edge_sequence(
                runtime_record,
                sidecar,
                index,
                config=config,
                appearance_config=appearance_config,
                outside_record=cache.runtime_records[donor_index],
                outside_index=donor_index,
            )
            targets = build_toggle_targets(normal.timestamps_ms, label_record, config=config)
            self.rows.append(EdgeWorldRow(normal=normal, mismatch=mismatch, targets=targets))
            for sequence in (normal, mismatch):
                maximum_edges = max(maximum_edges, sequence.edge_features.shape[1])
                appearance_slice = sequence.edge_features[..., MOTION_PAIR_FEATURE_DIM]
                maximum_appearance_edges = max(
                    maximum_appearance_edges,
                    int(
                        np.max(
                            np.sum(
                                (appearance_slice > 0.5) & sequence.edge_mask,
                                axis=1,
                            )
                        )
                    ),
                )
            for state_index, count in enumerate(
                np.bincount(targets, minlength=len(STATE_NAMES))
            ):
                state_counts[STATE_NAMES[state_index]] += int(count)
        self.stats = {
            "worlds": len(self.rows),
            "ticks": int(sum(len(row.targets) for row in self.rows)),
            "state_counts": dict(state_counts),
            "maximum_edges_per_tick": int(maximum_edges),
            "maximum_appearance_edges_per_tick": int(maximum_appearance_edges),
            "mismatch_pairing": _camera_contract_pairing_name(cache),
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> EdgeWorldRow:
        return self.rows[index]


def _pad_sequences(
    sequences: Sequence[EdgeSequence],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch = len(sequences)
    max_ticks = max(len(sequence.timestamps_ms) for sequence in sequences)
    max_edges = max(sequence.edge_features.shape[1] for sequence in sequences)
    scene_dim = sequences[0].scene_features.shape[1]
    scene = torch.zeros((batch, max_ticks, scene_dim), dtype=torch.float32)
    edges = torch.zeros((batch, max_ticks, max_edges, EDGE_FEATURE_DIM), dtype=torch.float32)
    mask = torch.zeros((batch, max_ticks, max_edges), dtype=torch.bool)
    globals_ = torch.zeros((batch, max_ticks, GLOBAL_FEATURE_DIM), dtype=torch.float32)
    for index, sequence in enumerate(sequences):
        ticks = len(sequence.timestamps_ms)
        edge_count = sequence.edge_features.shape[1]
        scene[index, :ticks] = torch.from_numpy(sequence.scene_features)
        edges[index, :ticks, :edge_count] = torch.from_numpy(sequence.edge_features)
        mask[index, :ticks, :edge_count] = torch.from_numpy(sequence.edge_mask)
        globals_[index, :ticks] = torch.from_numpy(sequence.global_features)
    return scene, edges, mask, globals_


def _collate_rows(rows: Sequence[EdgeWorldRow]) -> dict[str, torch.Tensor]:
    lengths = torch.tensor([len(row.targets) for row in rows], dtype=torch.int64)
    max_ticks = int(lengths.max())
    targets = torch.full((len(rows), max_ticks), -100, dtype=torch.int64)
    for index, row in enumerate(rows):
        targets[index, : len(row.targets)] = torch.from_numpy(row.targets)
    normal = _pad_sequences([row.normal for row in rows])
    mismatch = _pad_sequences([row.mismatch for row in rows])
    return {
        "normal_scene": normal[0],
        "normal_edges": normal[1],
        "normal_mask": normal[2],
        "normal_globals": normal[3],
        "mismatch_scene": mismatch[0],
        "mismatch_edges": mismatch[1],
        "mismatch_mask": mismatch[2],
        "mismatch_globals": mismatch[3],
        "targets": targets,
        "lengths": lengths,
    }


def _initial_targets_like(targets: torch.Tensor) -> torch.Tensor:
    initial = torch.full_like(targets, STATE_TO_INDEX["initial"])
    return torch.where(targets == -100, targets, initial)


def _model_sequence(
    model: EdgeAttentionSceneToggleGRU,
    sequence: EdgeSequence,
) -> torch.Tensor:
    return model(
        torch.from_numpy(sequence.scene_features).unsqueeze(0),
        torch.from_numpy(sequence.edge_features).unsqueeze(0),
        torch.from_numpy(sequence.edge_mask).unsqueeze(0),
        torch.from_numpy(sequence.global_features).unsqueeze(0),
    )[0]


def train_model(
    cache: CacheData,
    sidecar: AppearanceSidecar,
    *,
    config: FeatureConfig,
    appearance_config: AppearanceWitnessConfig,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int = 48,
) -> tuple[EdgeAttentionSceneToggleGRU, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = EdgeAttentionToggleDataset(
        cache,
        sidecar,
        config=config,
        appearance_config=appearance_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_collate_rows,
    )
    model = EdgeAttentionSceneToggleGRU(
        scene_dim=config.feature_count,
        hidden_size=hidden_size,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_full = 0.0
        total_mismatch = 0.0
        ticks = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            normal_logits = model(
                batch["normal_scene"],
                batch["normal_edges"],
                batch["normal_mask"],
                batch["normal_globals"],
                lengths=batch["lengths"],
            )
            mismatch_logits = model(
                batch["mismatch_scene"],
                batch["mismatch_edges"],
                batch["mismatch_mask"],
                batch["mismatch_globals"],
                lengths=batch["lengths"],
            )
            full_loss = loss_function(
                normal_logits.reshape(-1, len(STATE_NAMES)),
                batch["targets"].reshape(-1),
            )
            mismatch_targets = _initial_targets_like(batch["targets"])
            mismatch_loss = loss_function(
                mismatch_logits.reshape(-1, len(STATE_NAMES)),
                mismatch_targets.reshape(-1),
            )
            loss = 0.5 * full_loss + 0.5 * mismatch_loss
            loss.backward()
            optimizer.step()
            valid_ticks = int(batch["lengths"].sum())
            total_loss += float(loss.detach()) * valid_ticks
            total_full += float(full_loss.detach()) * valid_ticks
            total_mismatch += float(mismatch_loss.detach()) * valid_ticks
            ticks += valid_ticks
        row = {
            "epoch": float(epoch + 1),
            "loss": total_loss / max(1, ticks),
            "full_loss": total_full / max(1, ticks),
            "mismatch_loss": total_mismatch / max(1, ticks),
        }
        history.append(row)
        print(
            f"edge attention epoch {epoch + 1}/{epochs}: loss={row['loss']:.8f} "
            f"full={row['full_loss']:.8f} mismatch={row['mismatch_loss']:.8f}",
            file=sys.stderr,
            flush=True,
        )
    return model, {
        "dataset": dataset.stats,
        "history": history,
        "loss": "half_full_state_cross_entropy_plus_half_unrelated_camera_initial_cross_entropy",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def _score_payload(
    cache: CacheData,
    *,
    predicted_by_world: Sequence[Sequence[Mapping[str, Any]]],
    tolerance_ms: float,
) -> dict[str, Any]:
    totals = Counter()
    family_totals: dict[str, Counter[str]] = defaultdict(Counter)
    world_rows: list[dict[str, Any]] = []
    for runtime_record, label_record, predicted_events in zip(
        cache.runtime_records,
        cache.label_records,
        predicted_by_world,
        strict=True,
    ):
        truth_events = list(label_record["labels"]["events"])
        score = _match_world_events(truth_events, predicted_events, tolerance_ms=tolerance_ms)
        totals.update(score)
        family = str(label_record.get("diagnostics", {}).get("family", "unknown"))
        family_totals[family]["worlds"] += 1
        family_totals[family]["truth"] += len(truth_events)
        for key in ("correct", "missed", "predicted", "wrong_direction", "duplicate", "invented"):
            family_totals[family][key] += int(score[key])
        world_rows.append({"sample_id": runtime_record["sample_id"], **score})
    unsafe = totals["wrong_direction"] + totals["duplicate"] + totals["invented"]
    truth_count = totals["correct"] + totals["missed"]
    predicted_count = totals["predicted"]
    return {
        "worlds": len(cache.runtime_records),
        "events": {
            "truth": truth_count,
            "correct": totals["correct"],
            "missed": totals["missed"],
            "predicted": predicted_count,
            "recall": totals["correct"] / truth_count if truth_count else None,
            "precision": totals["correct"] / predicted_count if predicted_count else None,
        },
        "safety": {
            "wrong_direction_events": totals["wrong_direction"],
            "wrong_person_events": 0,
            "duplicate_events": totals["duplicate"],
            "invented_events": totals["invented"],
            "unsafe_event_count": unsafe,
            "passes_zero_unsafe_event_gate": unsafe == 0,
            "wrong_person_possible_by_model_contract": False,
        },
        "identity_attribution": "none",
        "matching_tolerance_ms": tolerance_ms,
        "decoder": "causal_transition_filtered_parity_change",
        "family_scores": {
            family: dict(sorted(counts.items()))
            for family, counts in sorted(family_totals.items())
        },
        "world_scores": world_rows,
    }


def evaluate_model_and_camera_contract(
    model: EdgeAttentionSceneToggleGRU,
    cache: CacheData,
    sidecar: AppearanceSidecar,
    *,
    config: FeatureConfig,
    appearance_config: AppearanceWitnessConfig,
    transition_matrix: np.ndarray,
    tolerance_ms: float = 1500.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if int(cache.manifest.get("schema_version", 0)) != 3:
        raise RuntimeError("edge-attention evaluator requires a schema-3 cache")
    if len(cache.runtime_records) < 2:
        raise ValueError("camera-contract evaluation requires at least two worlds")
    if not all(runtime_camera_source_pair_complete(row) for row in cache.runtime_records):
        raise RuntimeError("schema-3 evaluation requires complete inside+outside source streams")
    assert_sidecar_matches_cache(sidecar, cache.runtime_records)
    normal_sequences = [
        build_edge_sequence(
            runtime_record,
            sidecar,
            index,
            config=config,
            appearance_config=appearance_config,
        )
        for index, runtime_record in enumerate(cache.runtime_records)
    ]
    predicted_by_world: list[list[dict[str, Any]]] = []
    mismatch_events = 0
    mismatch_worlds = 0
    model.eval()
    with torch.no_grad():
        for index, runtime_record in enumerate(cache.runtime_records):
            donor_index = (index + 1) % len(cache.runtime_records)
            mismatch = build_edge_sequence(
                runtime_record,
                sidecar,
                index,
                config=config,
                appearance_config=appearance_config,
                outside_record=cache.runtime_records[donor_index],
                outside_index=donor_index,
            )
            normal = normal_sequences[index]
            normal_events = decode_toggle_events(
                _model_sequence(model, normal),
                normal.timestamps_ms,
                decision_delay_ms=config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            predicted_by_world.append(normal_events)
            mismatch_predicted = decode_toggle_events(
                _model_sequence(model, mismatch),
                mismatch.timestamps_ms,
                decision_delay_ms=config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            mismatch_events += len(mismatch_predicted)
            mismatch_worlds += int(bool(mismatch_predicted))
    score = _score_payload(
        cache,
        predicted_by_world=predicted_by_world,
        tolerance_ms=tolerance_ms,
    )
    contract = {
        "inside_missing": {"events": 0, "worlds_with_events": 0, "passes_zero_event_gate": True},
        "outside_missing": {"events": 0, "worlds_with_events": 0, "passes_zero_event_gate": True},
        "mismatched_camera_pair": {
            "events": mismatch_events,
            "worlds_with_events": mismatch_worlds,
            "passes_zero_event_gate": mismatch_events == 0,
            "pairing": _camera_contract_pairing_name(cache),
        },
        "missing_camera_enforcement": "structural_complete_source_pair_required",
        "passes": mismatch_events == 0,
    }
    return score, contract


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(f"{model_path.suffix}.json")


def save_model(
    model: EdgeAttentionSceneToggleGRU,
    model_path: Path,
    *,
    config: FeatureConfig,
    appearance_config: AppearanceWitnessConfig,
    train_cache: CacheData,
    sidecar: AppearanceSidecar,
    train_stats: Mapping[str, Any],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int,
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    transition_matrix = estimate_transition_matrix(train_cache, config=config)
    metadata = {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "feature_config": asdict(config),
        "appearance_config": asdict(appearance_config),
        "scene_feature_dim": config.feature_count,
        "edge_feature_dim": EDGE_FEATURE_DIM,
        "motion_track_feature_names": list(TRACK_FEATURE_NAMES),
        "pair_temporal_feature_names": list(PAIR_TEMPORAL_FEATURE_NAMES),
        "appearance_edge_feature_names": list(APPEARANCE_EDGE_FEATURE_NAMES),
        "global_feature_names": list(GLOBAL_FEATURE_NAMES),
        "hidden_size": hidden_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_cache": {
            "split": train_cache.manifest["split"],
            "runtime_content_sha256": train_cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": train_cache.manifest["files"]["labels"]["content_sha256"],
        },
        "appearance_sidecar": {
            "sha256": sidecar.manifest["files"]["npz"]["sha256"],
            "measured_appearance_bank_sha256": sidecar.manifest["measured_appearance_bank"]["sha256"],
            "contains_actor_ids": sidecar.manifest["runtime_boundary"]["contains_actor_ids"],
        },
        "exact_recipe": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "hidden_size": hidden_size,
            "edge_hidden_dim": 32,
            "edge_context_dim": 24,
            "fusion_dim": 64,
            "objective": train_stats["loss"],
            "mismatch_pairing": _camera_contract_pairing_name(train_cache),
            "edge_truncation": "none",
            "edge_aggregation": "single_scalar_masked_softmax_attention_over_whole_encoded_edges",
        },
        "train_stats": dict(train_stats),
        "state_transition_model": {
            "method": "training_label_counts_add_one_on_legal_transitions",
            "matrix": transition_matrix.tolist(),
        },
        "runtime_contract": [
            "exactly two fixed cameras",
            "synthetic actor IDs and measured identity indices are never model inputs",
            "raw 384-D PersonViT coordinates are never passage-model inputs",
            "camera-local raw track IDs are grouping keys only; numeric values are not model features",
            "every current cross-camera motion edge is retained; there is no top-K or score cutoff",
            "pair-specific appearance is fused with motion and timing before permutation-invariant set aggregation",
            "appearance availability is explicit and absence is not a passage veto",
            "scene grids remain available when no cross-camera edge exists",
            "schema-3 camera absence fails structurally before inference",
            "unrelated hash-ordered camera pairs are supervised to remain initial",
            "no score threshold, cooldown, dwell threshold, temporal NMS, or deduplication is used",
        ],
    }
    _metadata_path(model_path).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_model(
    model_path: Path,
) -> tuple[
    EdgeAttentionSceneToggleGRU,
    Mapping[str, Any],
    FeatureConfig,
    AppearanceWitnessConfig,
]:
    metadata = json.loads(_metadata_path(model_path).read_text(encoding="utf-8"))
    if metadata.get("architecture") != ARCHITECTURE:
        raise RuntimeError(f"unexpected model architecture: {metadata.get('architecture')!r}")
    config = FeatureConfig(**metadata["feature_config"])
    appearance_config = AppearanceWitnessConfig(**metadata["appearance_config"])
    model = EdgeAttentionSceneToggleGRU(
        scene_dim=int(metadata["scene_feature_dim"]),
        edge_dim=int(metadata["edge_feature_dim"]),
        hidden_size=int(metadata["hidden_size"]),
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model, metadata, config, appearance_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--cache", type=Path, required=True)
    inspect.add_argument("--appearance-sidecar", type=Path, required=True)
    inspect.add_argument("--appearance-manifest", type=Path, required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--appearance-sidecar", type=Path, required=True)
    train.add_argument("--appearance-manifest", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=20260920)
    train.add_argument("--hidden-size", type=int, default=48)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--appearance-sidecar", type=Path, required=True)
    evaluate.add_argument("--appearance-manifest", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--tolerance-ms", type=float, default=1500.0)
    args = parser.parse_args()

    sidecar = load_appearance_sidecar(args.appearance_sidecar, args.appearance_manifest)
    if args.command == "inspect":
        cache = load_cache(args.cache)
        config = FeatureConfig()
        appearance_config = AppearanceWitnessConfig()
        dataset = EdgeAttentionToggleDataset(
            cache,
            sidecar,
            config=config,
            appearance_config=appearance_config,
        )
        model = EdgeAttentionSceneToggleGRU(scene_dim=config.feature_count)
        print(
            json.dumps(
                {
                    "architecture": ARCHITECTURE,
                    "dataset": dataset.stats,
                    "edge_feature_dim": EDGE_FEATURE_DIM,
                    "global_feature_dim": GLOBAL_FEATURE_DIM,
                    "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                    "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
                    "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
                    "appearance_sidecar_sha256": sidecar.manifest["files"]["npz"]["sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.command == "train":
        cache = load_cache(args.cache)
        config = FeatureConfig()
        appearance_config = AppearanceWitnessConfig()
        model, train_stats = train_model(
            cache,
            sidecar,
            config=config,
            appearance_config=appearance_config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            hidden_size=args.hidden_size,
        )
        metadata = save_model(
            model,
            args.model,
            config=config,
            appearance_config=appearance_config,
            train_cache=cache,
            sidecar=sidecar,
            train_stats=train_stats,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            hidden_size=args.hidden_size,
        )
        print(json.dumps({"model": metadata, "training": train_stats}, indent=2, sort_keys=True))
        return

    model, metadata, config, appearance_config = load_model(args.model)
    cache = load_cache(args.cache)
    transition_matrix = np.asarray(
        metadata["state_transition_model"]["matrix"],
        dtype=np.float64,
    )
    score, camera_contract = evaluate_model_and_camera_contract(
        model,
        cache,
        sidecar,
        config=config,
        appearance_config=appearance_config,
        transition_matrix=transition_matrix,
        tolerance_ms=args.tolerance_ms,
    )
    payload = {
        "model": {
            "path": str(args.model),
            "architecture": metadata["architecture"],
            "train_cache": metadata["train_cache"],
            "appearance_sidecar": metadata["appearance_sidecar"],
            "exact_recipe": metadata["exact_recipe"],
        },
        "score_cache": {
            "split": cache.manifest["split"],
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
            "appearance_sidecar_sha256": sidecar.manifest["files"]["npz"]["sha256"],
        },
        "score": score,
        "camera_contract_safety": camera_contract,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        stdout_payload = dict(payload)
        stdout_payload["score"] = dict(score)
        stdout_payload["score"].pop("world_scores", None)
        stdout_payload["detailed_output"] = str(args.output)
        print(json.dumps(stdout_payload, indent=2, sort_keys=True))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
