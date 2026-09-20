"""Small bounded per-track sequence representation for Passage.

This module deliberately knows nothing about cross-camera identity, names,
attendance, pixels, ReID, or event reconciliation. A tracker ID is only an
external dictionary key used by the caller to decide which buffer receives an
observation. It never enters the feature vector.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Literal, Sequence

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..types import PersonTrack


CameraRole = Literal["inside", "outside"]
COCO_KEYPOINT_COUNT = 17
DEFAULT_SAMPLE_HZ = 10.0
DEFAULT_MAX_HISTORY_SECONDS = 5.0
MAX_DELTA_SECONDS = DEFAULT_MAX_HISTORY_SECONDS


@dataclass(frozen=True, slots=True)
class TrackSequenceObservation:
    """One production-shaped observation with no identity-bearing fields."""

    camera_role: CameraRole
    timestamp_ms: float
    bbox: tuple[int, int, int, int]
    frame_size: tuple[int, int]
    detection_confidence: float
    pose_keypoints: tuple[tuple[float, float, float], ...] | None = None

    @classmethod
    def from_person_track(
        cls,
        track: PersonTrack,
        *,
        camera_role: CameraRole,
        timestamp_ms: float,
        frame_size: tuple[int, int],
    ) -> "TrackSequenceObservation":
        return cls(
            camera_role=camera_role,
            timestamp_ms=float(timestamp_ms),
            bbox=tuple(int(value) for value in track.bbox),
            frame_size=(int(frame_size[0]), int(frame_size[1])),
            detection_confidence=float(track.confidence),
            pose_keypoints=(
                None
                if track.pose_keypoints is None
                else tuple(
                    (float(point[0]), float(point[1]), float(point[2]))
                    for point in track.pose_keypoints[:COCO_KEYPOINT_COUNT]
                )
            ),
        )


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, float(value)))


def _bbox_geometry(
    observation: TrackSequenceObservation,
) -> tuple[float, float, float, float, float]:
    frame_width = max(1.0, float(observation.frame_size[0]))
    frame_height = max(1.0, float(observation.frame_size[1]))
    x1, y1, x2, y2 = (float(value) for value in observation.bbox)
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    center_x = (x1 + x2) * 0.5 / frame_width
    center_y = (y1 + y2) * 0.5 / frame_height
    return (
        _clip(center_x, -0.5, 1.5),
        _clip(center_y, -0.5, 1.5),
        _clip(width / frame_width, 0.0, 2.0),
        _clip(height / frame_height, 0.0, 2.0),
        _clip(y2 / frame_height, -0.5, 1.5),
    )


def _pose_features(observation: TrackSequenceObservation) -> list[float]:
    x1, y1, x2, y2 = (float(value) for value in observation.bbox)
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    points = observation.pose_keypoints or ()
    output: list[float] = []
    for index in range(COCO_KEYPOINT_COUNT):
        if index >= len(points):
            output.extend((0.0, 0.0, 0.0, 0.0))
            continue
        x, y, confidence = (float(value) for value in points[index][:3])
        finite = math.isfinite(x) and math.isfinite(y) and math.isfinite(confidence)
        confidence = _clip(confidence, 0.0, 1.0) if finite else 0.0
        present = 1.0 if confidence > 0.0 else 0.0
        if not present:
            output.extend((0.0, 0.0, 0.0, 0.0))
            continue
        output.extend(
            (
                _clip((x - x1) / width, -0.75, 1.75),
                _clip((y - y1) / height, -0.75, 1.75),
                confidence,
                present,
            )
        )
    return output


def pack_track_step(
    observation: TrackSequenceObservation,
    *,
    previous: TrackSequenceObservation | None = None,
) -> tuple[float, ...]:
    """Pack one timestep using only bbox/motion/pose evidence already available."""

    if observation.camera_role not in {"inside", "outside"}:
        raise ValueError(f"unsupported camera role: {observation.camera_role!r}")
    if not math.isfinite(observation.timestamp_ms):
        raise ValueError("track timestamp must be finite")
    if min(observation.frame_size) <= 0:
        raise ValueError("track frame size must be positive")

    geometry = _bbox_geometry(observation)
    delta_seconds = 0.0
    velocity_x = velocity_y = scale_velocity = 0.0
    if previous is not None:
        delta_ms = float(observation.timestamp_ms) - float(previous.timestamp_ms)
        if delta_ms < -1e-6:
            raise ValueError("track sequence timestamps must be monotonic")
        delta_seconds = max(0.0, delta_ms / 1_000.0)
        if delta_seconds > 0.0:
            previous_geometry = _bbox_geometry(previous)
            velocity_x = (geometry[0] - previous_geometry[0]) / delta_seconds
            velocity_y = (geometry[1] - previous_geometry[1]) / delta_seconds
            scale_velocity = (geometry[3] - previous_geometry[3]) / delta_seconds

    role = (1.0, 0.0) if observation.camera_role == "inside" else (0.0, 1.0)
    return tuple(
        role
        + geometry
        + (
            _clip(velocity_x, -4.0, 4.0),
            _clip(velocity_y, -4.0, 4.0),
            _clip(scale_velocity, -4.0, 4.0),
            _clip(observation.detection_confidence, 0.0, 1.0),
            # A long observation hole is itself evidence.  Keep gaps distinct
            # across the whole bounded history instead of aliasing every gap
            # above one second to the same value.
            _clip(delta_seconds, 0.0, MAX_DELTA_SECONDS),
        )
        + tuple(_pose_features(observation))
    )


TRACK_STEP_FEATURES = (
    "role_inside",
    "role_outside",
    "bbox_center_x",
    "bbox_center_y",
    "bbox_width",
    "bbox_height",
    "bbox_bottom",
    "bbox_velocity_x",
    "bbox_velocity_y",
    "bbox_height_velocity",
    "detection_confidence",
    "delta_seconds",
) + tuple(
    value
    for index in range(COCO_KEYPOINT_COUNT)
    for value in (
        f"pose_{index}_x",
        f"pose_{index}_y",
        f"pose_{index}_confidence",
        f"pose_{index}_present",
    )
)
TRACK_STEP_DIM = len(TRACK_STEP_FEATURES)
DECISION_CONTEXT_FEATURES = ("boundary_start", "boundary_end")
DECISION_CONTEXT_DIM = len(DECISION_CONTEXT_FEATURES)


def pack_decision_context(boundary: str) -> tuple[float, float]:
    """Encode causal lifecycle context known when Passage is asked to decide."""

    if boundary == "start":
        return (1.0, 0.0)
    if boundary == "end":
        return (0.0, 1.0)
    raise ValueError(f"unsupported Passage decision boundary: {boundary!r}")


class TrackSequenceBuffer:
    """One fixed-rate, fixed-duration observation history for a local episode.

    The buffer owns observations only. Packed model features are derived on
    demand so passage does not retain a second copy of the same temporal state.
    """

    def __init__(
        self,
        *,
        sample_hz: float = DEFAULT_SAMPLE_HZ,
        max_history_seconds: float = DEFAULT_MAX_HISTORY_SECONDS,
    ) -> None:
        if not math.isfinite(sample_hz) or sample_hz <= 0.0:
            raise ValueError("sample_hz must be positive and finite")
        if not math.isfinite(max_history_seconds) or max_history_seconds <= 0.0:
            raise ValueError("max_history_seconds must be positive and finite")
        self.sample_hz = float(sample_hz)
        self.max_history_seconds = float(max_history_seconds)
        self.sample_interval_ms = 1_000.0 / self.sample_hz
        self.max_history_ms = self.max_history_seconds * 1_000.0
        self.max_samples = max(2, int(math.ceil(self.sample_hz * self.max_history_seconds)) + 2)
        self._observations: deque[TrackSequenceObservation] = deque()
        self._next_sample_ms: float | None = None
        self._last_seen_ms: float | None = None

    def __len__(self) -> int:
        return len(self._observations)

    @property
    def latest_timestamp_ms(self) -> float | None:
        return None if not self._observations else self._observations[-1].timestamp_ms

    @property
    def oldest_timestamp_ms(self) -> float | None:
        return None if not self._observations else self._observations[0].timestamp_ms

    def clear(self) -> None:
        self._observations.clear()
        self._next_sample_ms = None
        self._last_seen_ms = None

    def observe(
        self,
        observation: TrackSequenceObservation,
        *,
        force: bool = False,
    ) -> bool:
        """Sample an observation if due.

        ``force=True`` is for a real track lifecycle boundary where the final
        raw observation is useful even when it lands just before the next
        fixed-rate sample. It does not change normal rolling sampling.
        """

        timestamp_ms = float(observation.timestamp_ms)
        if not math.isfinite(timestamp_ms):
            raise ValueError("track timestamp must be finite")
        if self._last_seen_ms is not None and timestamp_ms < self._last_seen_ms - 1e-6:
            raise ValueError("track sequence timestamps must be monotonic")
        self._last_seen_ms = timestamp_ms
        if (
            not force
            and self._next_sample_ms is not None
            and timestamp_ms < self._next_sample_ms - 1e-6
        ):
            return False
        if self._observations and abs(self._observations[-1].timestamp_ms - timestamp_ms) <= 1e-6:
            return False

        self._observations.append(observation)

        cutoff_ms = timestamp_ms - self.max_history_ms
        while len(self._observations) > 1 and self._observations[0].timestamp_ms < cutoff_ms:
            self._observations.popleft()
        while len(self._observations) > self.max_samples:
            self._observations.popleft()

        if self._next_sample_ms is None:
            self._next_sample_ms = timestamp_ms + self.sample_interval_ms
        else:
            while self._next_sample_ms <= timestamp_ms + 1e-6:
                self._next_sample_ms += self.sample_interval_ms
        return True

    def features(self) -> tuple[tuple[float, ...], ...]:
        output: list[tuple[float, ...]] = []
        previous: TrackSequenceObservation | None = None
        for observation in self._observations:
            features = pack_track_step(observation, previous=previous)
            if len(features) != TRACK_STEP_DIM:
                raise RuntimeError("track feature schema changed unexpectedly")
            output.append(features)
            previous = observation
        return tuple(output)

    def tensor(self, *, device: torch.device | str | None = None) -> torch.Tensor:
        features = self.features()
        if not features:
            return torch.empty((0, TRACK_STEP_DIM), dtype=torch.float32, device=device)
        return torch.tensor(features, dtype=torch.float32, device=device)


class PassageTrackGRU(nn.Module):
    """One shared tiny GRU with explicit causal lifecycle context."""

    CLASS_NAMES = ("not_crossing", "crossing")
    FEATURE_MODES = ("bbox_pose", "bbox_motion")
    SUPPORTED_DECISION_HEADS = (
        "shared_contextual_linear",
        "separate_boundary_linear",
        "boundary_film_linear",
    )

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        decision_head: str = "shared_contextual_linear",
        feature_mode: str = "bbox_pose",
    ) -> None:
        super().__init__()
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if decision_head not in self.SUPPORTED_DECISION_HEADS:
            raise ValueError(f"unsupported passage decision head: {decision_head!r}")
        if feature_mode not in self.FEATURE_MODES:
            raise ValueError(f"unsupported passage feature mode: {feature_mode!r}")
        self.hidden_size = int(hidden_size)
        self.decision_head = str(decision_head)
        self.feature_mode = str(feature_mode)
        feature_mask = torch.ones(TRACK_STEP_DIM, dtype=torch.float32)
        if self.feature_mode == "bbox_motion":
            for index, name in enumerate(TRACK_STEP_FEATURES):
                if name.startswith("pose_"):
                    feature_mask[index] = 0.0
        self.register_buffer("_feature_mask", feature_mask, persistent=False)
        self.gru = nn.GRU(
            input_size=TRACK_STEP_DIM,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        if self.decision_head == "shared_contextual_linear":
            self.head = nn.Linear(
                self.hidden_size + DECISION_CONTEXT_DIM,
                len(self.CLASS_NAMES),
            )
        elif self.decision_head == "separate_boundary_linear":
            # A start/end one-hot appended to one shared linear head can only
            # add a fixed boundary-specific bias. It cannot reinterpret the
            # same trajectory differently at start versus end. Two tiny heads
            # keep one shared sequence encoder while allowing the lifecycle
            # boundary to change the linear decision surface.
            self.start_head = nn.Linear(self.hidden_size, len(self.CLASS_NAMES))
            self.end_head = nn.Linear(self.hidden_size, len(self.CLASS_NAMES))
        else:
            # Keep one shared classifier, but let the causal lifecycle boundary
            # rescale/shift the encoded evidence before that classifier. This is
            # the smallest multiplicative interaction that can make boundary
            # meaning depend on the trajectory instead of acting as one fixed
            # additive logit offset.
            self.context_scale = nn.Linear(
                DECISION_CONTEXT_DIM, self.hidden_size, bias=False
            )
            self.context_shift = nn.Linear(
                DECISION_CONTEXT_DIM, self.hidden_size, bias=False
            )
            self.head = nn.Linear(self.hidden_size, len(self.CLASS_NAMES))

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]] | None = None,
    ) -> torch.Tensor:
        if sequences.ndim != 3 or sequences.shape[-1] != TRACK_STEP_DIM:
            raise ValueError(
                f"expected [batch, time, {TRACK_STEP_DIM}] passage input, got {tuple(sequences.shape)}"
            )
        if sequences.shape[1] < 1:
            raise ValueError("passage sequence must contain at least one timestep")

        if self.feature_mode != "bbox_pose":
            sequences = sequences * self._feature_mask.to(
                dtype=sequences.dtype,
                device=sequences.device,
            )

        if lengths is None:
            _outputs, hidden = self.gru(sequences)
        else:
            lengths_tensor = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
            if lengths_tensor.ndim != 1 or lengths_tensor.numel() != sequences.shape[0]:
                raise ValueError("lengths must contain one value per batch item")
            if bool(torch.any(lengths_tensor < 1)) or bool(
                torch.any(lengths_tensor > sequences.shape[1])
            ):
                raise ValueError("passage sequence lengths are outside the padded tensor")
            packed = pack_padded_sequence(
                sequences,
                lengths_tensor,
                batch_first=True,
                enforce_sorted=False,
            )
            _outputs, hidden = self.gru(packed)

        if decision_context is None:
            raise ValueError("passage lifecycle decision context is required")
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
            raise ValueError("passage decision context must select exactly one lifecycle boundary")

        encoded = hidden[-1]
        if self.decision_head == "shared_contextual_linear":
            return self.head(torch.cat((encoded, context), dim=1))
        if self.decision_head == "separate_boundary_linear":
            start_logits = self.start_head(encoded)
            end_logits = self.end_head(encoded)
            return context[:, 0:1] * start_logits + context[:, 1:2] * end_logits
        conditioned = encoded * (1.0 + self.context_scale(context))
        conditioned = conditioned + self.context_shift(context)
        return self.head(conditioned)


class PassageRoutedTrackGRU(nn.Module):
    """One checkpoint with a narrow inside-start specialist route.

    Both component GRUs consume the exact same anonymous track feature contract.
    Routing uses only camera role already encoded in the sequence plus the causal
    lifecycle boundary already supplied to every Passage decision.
    """

    CLASS_NAMES = PassageTrackGRU.CLASS_NAMES
    ROUTE_CAMERA_ROLE = "inside"
    ROUTE_BOUNDARY = "start"
    DECISION_THRESHOLD = 0.5

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        decision_head: str = "shared_contextual_linear",
        base_feature_mode: str = "bbox_pose",
        inside_start_feature_mode: str = "bbox_pose",
        inside_start_threshold: float = DECISION_THRESHOLD,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.decision_head = str(decision_head)
        self.base_feature_mode = str(base_feature_mode)
        self.inside_start_feature_mode = str(inside_start_feature_mode)
        self.inside_start_threshold = float(inside_start_threshold)
        if not 0.0 < self.inside_start_threshold < 1.0:
            raise ValueError("routed inside-start decision threshold must be within (0, 1)")
        self.base_model = PassageTrackGRU(
            hidden_size=self.hidden_size,
            decision_head=self.decision_head,
            feature_mode=self.base_feature_mode,
        )
        self.inside_start_model = PassageTrackGRU(
            hidden_size=self.hidden_size,
            decision_head=self.decision_head,
            feature_mode=self.inside_start_feature_mode,
        )

    def decision_threshold_for(self, *, camera_role: str, boundary: str) -> float:
        if (
            str(camera_role) == self.ROUTE_CAMERA_ROLE
            and str(boundary) == self.ROUTE_BOUNDARY
        ):
            return self.inside_start_threshold
        return self.DECISION_THRESHOLD

    @staticmethod
    def _subset_lengths(
        lengths: torch.Tensor | Sequence[int] | None,
        indices: torch.Tensor,
    ) -> torch.Tensor | None:
        if lengths is None:
            return None
        lengths_tensor = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
        if lengths_tensor.ndim != 1:
            raise ValueError("lengths must contain one value per batch item")
        return lengths_tensor.index_select(0, indices.to(device="cpu"))

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]] | None = None,
    ) -> torch.Tensor:
        if sequences.ndim != 3 or sequences.shape[-1] != TRACK_STEP_DIM:
            raise ValueError(
                f"expected [batch, time, {TRACK_STEP_DIM}] passage input, got {tuple(sequences.shape)}"
            )
        if sequences.shape[1] < 1:
            raise ValueError("passage sequence must contain at least one timestep")
        if decision_context is None:
            raise ValueError("passage lifecycle decision context is required")
        context = torch.as_tensor(
            decision_context,
            dtype=sequences.dtype,
            device=sequences.device,
        )
        if context.ndim != 2 or context.shape != (sequences.shape[0], DECISION_CONTEXT_DIM):
            raise ValueError(
                f"expected [batch, {DECISION_CONTEXT_DIM}] decision context, got {tuple(context.shape)}"
            )

        role_inside_index = TRACK_STEP_FEATURES.index("role_inside")
        inside = sequences[:, 0, role_inside_index] >= 0.5
        start = context[:, 0] >= 0.5
        specialist_mask = inside & start

        logits = torch.empty(
            (sequences.shape[0], len(self.CLASS_NAMES)),
            dtype=sequences.dtype,
            device=sequences.device,
        )
        for mask, model in (
            (~specialist_mask, self.base_model),
            (specialist_mask, self.inside_start_model),
        ):
            indices = torch.nonzero(mask, as_tuple=False).flatten()
            if indices.numel() == 0:
                continue
            subset_context = context.index_select(0, indices)
            subset_sequences = sequences.index_select(0, indices)
            subset_lengths = self._subset_lengths(lengths, indices)
            subset_logits = model(
                subset_sequences,
                subset_lengths,
                decision_context=subset_context,
            )
            logits.index_copy_(0, indices, subset_logits)
        return logits


def passage_decision_threshold(
    model: nn.Module,
    *,
    camera_role: str,
    boundary: str,
) -> float:
    if isinstance(model, PassageRoutedTrackGRU):
        return model.decision_threshold_for(
            camera_role=camera_role,
            boundary=boundary,
        )
    return PassageRoutedTrackGRU.DECISION_THRESHOLD


def passage_crossing_prediction(
    model: nn.Module,
    crossing_probability: float,
    *,
    camera_role: str,
    boundary: str,
) -> int:
    if not isinstance(model, PassageRoutedTrackGRU):
        # Preserve the original two-class argmax tie: equal logits mean class 0.
        return int(float(crossing_probability) > 0.5)
    return int(
        float(crossing_probability)
        >= passage_decision_threshold(
            model,
            camera_role=camera_role,
            boundary=boundary,
        )
    )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
