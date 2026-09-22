"""Bounded anonymous two-camera context for one target Passage decision."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Literal, Mapping, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    PassageTrackGRU,
    TRACK_STEP_DIM,
)
from smartcampus.passage.training.runtime_tape import CameraSample, LifecycleWindow, RuntimeTape


ContextMode = Literal["both", "target_camera"]
CONTEXT_SAMPLE_HZ = 10.0
CONTEXT_HISTORY_SECONDS = 1.5
CONTEXT_FUTURE_SECONDS = 1.5
CONTEXT_SAMPLE_TOLERANCE_MS = 75.0
CONTEXT_LIFECYCLE_LOOKBACK_SECONDS = 0.75
_ROLES = ("inside", "outside")
_ROLE_FEATURES = (
    "available",
    "sample_age_seconds",
    "person_count",
    "recent_birth_count",
    "recent_retired_count",
    "mean_center_x",
    "min_center_x",
    "max_center_x",
    "mean_center_y",
    "max_bbox_area",
    "mean_detection_confidence",
    "pose_presence_fraction",
    "mean_pose_confidence",
)
CONTEXT_STEP_FEATURES = ("relative_evidence_seconds",) + tuple(
    f"{role}_{name}" for role in _ROLES for name in _ROLE_FEATURES
)
CONTEXT_STEP_DIM = len(CONTEXT_STEP_FEATURES)
_CONTEXT_FEATURE_INDEX = {name: index for index, name in enumerate(CONTEXT_STEP_FEATURES)}


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, float(value)))


def _pose_summary(row: Mapping[str, object]) -> tuple[float, float]:
    value = row.get("pose_keypoints")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return 0.0, 0.0
    confidences: list[float] = []
    for point in value[:17]:
        if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) < 3:
            continue
        try:
            confidence = float(point[2])
        except (TypeError, ValueError):
            continue
        if math.isfinite(confidence) and confidence > 0.0:
            confidences.append(_clip(confidence, 0.0, 1.0))
    return len(confidences) / 17.0, (sum(confidences) / len(confidences) if confidences else 0.0)


def _role_summary(
    *,
    sample: CameraSample | None,
    grid_ms: float,
    rows: Sequence[Mapping[str, object]],
    recent_birth_count: int,
    recent_retired_count: int,
) -> tuple[float, ...]:
    if sample is None:
        return (0.0,) * len(_ROLE_FEATURES)
    centers_x: list[float] = []
    centers_y: list[float] = []
    areas: list[float] = []
    confidences: list[float] = []
    pose_presence: list[float] = []
    pose_confidences: list[float] = []
    for row in rows:
        bbox = row.get("bbox")
        frame_size = row.get("frame_size")
        if (
            not isinstance(bbox, Sequence)
            or isinstance(bbox, (str, bytes))
            or len(bbox) != 4
            or not isinstance(frame_size, Sequence)
            or isinstance(frame_size, (str, bytes))
            or len(frame_size) != 2
        ):
            continue
        width = max(1.0, float(frame_size[0]))
        height = max(1.0, float(frame_size[1]))
        x1, y1, x2, y2 = (float(value) for value in bbox)
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        centers_x.append(_clip((x1 + x2) * 0.5 / width, -0.5, 1.5))
        centers_y.append(_clip((y1 + y2) * 0.5 / height, -0.5, 1.5))
        areas.append(_clip((box_w * box_h) / (width * height), 0.0, 2.0))
        confidence = row.get("detection_confidence")
        confidences.append(
            _clip(float(confidence), 0.0, 1.0) if isinstance(confidence, (int, float)) else 0.0
        )
        present, pose_conf = _pose_summary(row)
        pose_presence.append(present)
        pose_confidences.append(pose_conf)
    count = len(centers_x)
    return (
        1.0,
        _clip((float(sample.timestamp_ms) - grid_ms) / 1000.0, -0.25, 0.25),
        _clip(count / 4.0, 0.0, 1.0),
        _clip(recent_birth_count / 4.0, 0.0, 1.0),
        _clip(recent_retired_count / 4.0, 0.0, 1.0),
        sum(centers_x) / count if count else 0.0,
        min(centers_x) if count else 0.0,
        max(centers_x) if count else 0.0,
        sum(centers_y) / count if count else 0.0,
        max(areas) if areas else 0.0,
        sum(confidences) / count if count else 0.0,
        sum(pose_presence) / count if count else 0.0,
        sum(pose_confidences) / count if count else 0.0,
    )


def build_context_sequence(
    tape: RuntimeTape,
    window: LifecycleWindow,
    *,
    mode: ContextMode = "both",
    sample_hz: float = CONTEXT_SAMPLE_HZ,
    history_seconds: float = CONTEXT_HISTORY_SECONDS,
    future_seconds: float = CONTEXT_FUTURE_SECONDS,
) -> torch.Tensor:
    """Build source-time-aligned anonymous context around one target window.

    The target local track is removed from context. Tracker IDs are used only
    for that exclusion and never enter a numeric feature.
    """

    if mode not in {"both", "target_camera"}:
        raise ValueError(f"unsupported Passage context mode: {mode!r}")
    if sample_hz <= 0.0 or history_seconds < 0.0 or future_seconds < 0.0:
        raise ValueError("Passage context timing must be non-negative with positive sample_hz")
    start_ms = float(window.evidence_timestamp_ms) - history_seconds * 1000.0
    end_ms = min(
        float(window.decision_timestamp_ms),
        float(window.evidence_timestamp_ms) + future_seconds * 1000.0,
    )
    if end_ms < start_ms:
        end_ms = start_ms
    interval_ms = 1000.0 / sample_hz
    steps = max(1, int(math.floor((end_ms - start_ms) / interval_ms)) + 1)

    samples_by_role: dict[str, list[CameraSample]] = defaultdict(list)
    for sample in tape.camera_samples:
        if (
            sample.camera_role in _ROLES
            and start_ms - CONTEXT_SAMPLE_TOLERANCE_MS
            <= sample.timestamp_ms
            <= min(end_ms + CONTEXT_SAMPLE_TOLERANCE_MS, float(window.decision_timestamp_ms))
        ):
            samples_by_role[sample.camera_role].append(sample)
    observations_by_sample: dict[tuple[str, int], list[Mapping[str, object]]] = defaultdict(list)
    first_observation_ms: dict[tuple[str, int], float] = {}
    for row in tape.observations:
        role = str(row.get("camera_role", ""))
        frame_index = row.get("frame_index")
        if role not in _ROLES or not isinstance(frame_index, int):
            continue
        if (
            str(row.get("slot_id", "")) == window.slot_id
            and int(row.get("local_track_id", -1)) == window.local_track_id
        ):
            continue
        observations_by_sample[(role, frame_index)].append(row)
        track_id = row.get("local_track_id")
        timestamp_ms = row.get("timestamp_ms")
        slot_id = str(row.get("slot_id", ""))
        if isinstance(track_id, int) and isinstance(timestamp_ms, (int, float)):
            key = (slot_id, int(track_id))
            if key not in tape.censored_births:
                previous = first_observation_ms.get(key)
                first_observation_ms[key] = (
                    float(timestamp_ms)
                    if previous is None
                    else min(previous, float(timestamp_ms))
                )

    births_by_role: dict[str, list[float]] = defaultdict(list)
    role_by_track: dict[tuple[str, int], str] = {}
    for row in tape.observations:
        slot_id = str(row.get("slot_id", ""))
        role = str(row.get("camera_role", ""))
        track_id = row.get("local_track_id")
        if role in _ROLES and isinstance(track_id, int):
            role_by_track[(slot_id, int(track_id))] = role
    for key, timestamp_ms in first_observation_ms.items():
        role = role_by_track.get(key)
        if role in _ROLES:
            births_by_role[role].append(float(timestamp_ms))

    retired_by_role: dict[str, list[float]] = defaultdict(list)
    for boundary in tape.boundaries:
        if boundary.kind != "retired" or boundary.camera_role not in _ROLES:
            continue
        if boundary.slot_id == window.slot_id and boundary.local_track_id == window.local_track_id:
            continue
        retired_by_role[boundary.camera_role].append(float(boundary.timestamp_ms))

    packed: list[list[float]] = []
    for index in range(steps):
        grid_ms = min(end_ms, start_ms + index * interval_ms)
        row_features: list[float] = [
            _clip(
                (grid_ms - float(window.evidence_timestamp_ms)) / 1000.0,
                -history_seconds,
                future_seconds,
            )
        ]
        for role in _ROLES:
            if mode == "target_camera" and role != window.camera_role:
                row_features.extend((0.0,) * len(_ROLE_FEATURES))
                continue
            candidates = samples_by_role.get(role, ())
            nearest = min(candidates, key=lambda sample: abs(sample.timestamp_ms - grid_ms), default=None)
            if nearest is not None and abs(nearest.timestamp_ms - grid_ms) > CONTEXT_SAMPLE_TOLERANCE_MS:
                nearest = None
            rows = () if nearest is None else observations_by_sample.get((role, nearest.frame_index), ())
            lookback_ms = CONTEXT_LIFECYCLE_LOOKBACK_SECONDS * 1000.0
            recent_birth_count = sum(
                grid_ms - lookback_ms < timestamp_ms <= grid_ms
                for timestamp_ms in births_by_role.get(role, ())
            )
            recent_retired_count = sum(
                grid_ms - lookback_ms < timestamp_ms <= grid_ms
                for timestamp_ms in retired_by_role.get(role, ())
            )
            row_features.extend(
                _role_summary(
                    sample=nearest,
                    grid_ms=grid_ms,
                    rows=rows,
                    recent_birth_count=recent_birth_count,
                    recent_retired_count=recent_retired_count,
                )
            )
        packed.append(row_features)
    result = torch.tensor(packed, dtype=torch.float32)
    if result.ndim != 2 or result.shape[1] != CONTEXT_STEP_DIM:
        raise RuntimeError(f"unexpected Passage context shape: {tuple(result.shape)}")
    return result


def mask_context_sequence(
    features: torch.Tensor,
    *,
    target_camera_role: str,
    mode: ContextMode,
) -> torch.Tensor:
    """Return a model-view of context without changing the cached full context."""

    if features.ndim != 2 or features.shape[1] != CONTEXT_STEP_DIM:
        raise ValueError(f"unexpected Passage context shape: {tuple(features.shape)}")
    if mode == "both":
        return features
    if mode != "target_camera":
        raise ValueError(f"unsupported Passage context mode: {mode!r}")
    if target_camera_role not in _ROLES:
        raise ValueError(f"unsupported Passage camera role: {target_camera_role!r}")
    masked = features.clone()
    peer_role = "outside" if target_camera_role == "inside" else "inside"
    for name in _ROLE_FEATURES:
        masked[:, _CONTEXT_FEATURE_INDEX[f"{peer_role}_{name}"]] = 0.0
    return masked


class PassageContextGRU(nn.Module):
    """Target-track GRU plus a small anonymous synchronized-context encoder."""

    CLASS_NAMES = PassageTrackGRU.CLASS_NAMES

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        context_hidden_size: int = 16,
        context_mode: ContextMode = "both",
    ) -> None:
        super().__init__()
        if hidden_size < 1 or context_hidden_size < 1:
            raise ValueError("Passage hidden sizes must be positive")
        if context_mode not in {"both", "target_camera"}:
            raise ValueError(f"unsupported Passage context mode: {context_mode!r}")
        self.hidden_size = int(hidden_size)
        self.context_hidden_size = int(context_hidden_size)
        self.context_mode = context_mode
        self.local_gru = nn.GRU(
            input_size=TRACK_STEP_DIM,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.context_gru = nn.GRU(
            input_size=CONTEXT_STEP_DIM,
            hidden_size=self.context_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        fused_size = self.hidden_size + self.context_hidden_size
        self.boundary_scale = nn.Linear(DECISION_CONTEXT_DIM, fused_size, bias=False)
        self.boundary_shift = nn.Linear(DECISION_CONTEXT_DIM, fused_size, bias=False)
        self.head = nn.Linear(fused_size, len(self.CLASS_NAMES))

    @staticmethod
    def _encode(
        gru: nn.GRU,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int],
        *,
        input_dim: int,
        name: str,
    ) -> torch.Tensor:
        if sequences.ndim != 3 or sequences.shape[-1] != input_dim:
            raise ValueError(
                f"expected [batch, time, {input_dim}] {name} input, got {tuple(sequences.shape)}"
            )
        if sequences.shape[1] < 1:
            raise ValueError(f"Passage {name} sequence must contain at least one timestep")
        lengths_tensor = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
        if lengths_tensor.ndim != 1 or lengths_tensor.numel() != sequences.shape[0]:
            raise ValueError(f"{name} lengths must contain one value per batch item")
        if bool(torch.any(lengths_tensor < 1)) or bool(
            torch.any(lengths_tensor > sequences.shape[1])
        ):
            raise ValueError(f"Passage {name} sequence lengths are outside the padded tensor")
        packed = pack_padded_sequence(
            sequences,
            lengths_tensor,
            batch_first=True,
            enforce_sorted=False,
        )
        _outputs, hidden = gru(packed)
        return hidden[-1]

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int],
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]],
        context_sequences: torch.Tensor,
        context_lengths: torch.Tensor | Sequence[int],
    ) -> torch.Tensor:
        local_encoded = self._encode(
            self.local_gru,
            sequences,
            lengths,
            input_dim=TRACK_STEP_DIM,
            name="local",
        )
        context_encoded = self._encode(
            self.context_gru,
            context_sequences,
            context_lengths,
            input_dim=CONTEXT_STEP_DIM,
            name="context",
        )
        context = torch.as_tensor(
            decision_context,
            dtype=sequences.dtype,
            device=sequences.device,
        )
        if context.ndim != 2 or context.shape != (sequences.shape[0], DECISION_CONTEXT_DIM):
            raise ValueError(
                f"expected [batch, {DECISION_CONTEXT_DIM}] decision context, got {tuple(context.shape)}"
            )
        valid_context = torch.logical_or(context == 0.0, context == 1.0).all(dim=1)
        one_boundary = torch.isclose(
            context.sum(dim=1),
            torch.ones(sequences.shape[0], dtype=context.dtype, device=context.device),
        )
        if not bool(torch.all(valid_context & one_boundary)):
            raise ValueError("Passage decision context must select exactly one lifecycle boundary")
        encoded = torch.cat((local_encoded, context_encoded), dim=1)
        conditioned = encoded * (1.0 + self.boundary_scale(context))
        conditioned = conditioned + self.boundary_shift(context)
        return self.head(conditioned)


__all__ = [
    "CONTEXT_FUTURE_SECONDS",
    "CONTEXT_HISTORY_SECONDS",
    "CONTEXT_LIFECYCLE_LOOKBACK_SECONDS",
    "CONTEXT_SAMPLE_HZ",
    "CONTEXT_STEP_DIM",
    "CONTEXT_STEP_FEATURES",
    "ContextMode",
    "PassageContextGRU",
    "build_context_sequence",
    "mask_context_sequence",
]
