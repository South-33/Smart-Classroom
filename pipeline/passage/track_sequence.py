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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from pipeline.production.types import PersonTrack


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
    association_stage: str | None = None
    association_cost: float | None = None
    association_margin: float | None = None
    association_reciprocal: bool | None = None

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
            association_stage=track.association_stage,
            association_cost=(
                None if track.association_cost is None else float(track.association_cost)
            ),
            association_margin=(
                None if track.association_margin is None else float(track.association_margin)
            ),
            association_reciprocal=track.association_reciprocal,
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

    @property
    def observations(self) -> tuple[TrackSequenceObservation, ...]:
        """Return the bounded sampled history without exposing mutable storage."""

        return tuple(self._observations)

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
    FEATURE_MODES = (
        "bbox_pose",
        "bbox_motion",
        "bbox_relative_pose",
        "bbox_relative_x_pose",
        "bbox_factorized_x_pose",
        "bbox_factorized_last_x_pose",
        "bbox_factorized_x_pose_bottleneck",
    )
    SEQUENCE_POOLING_MODES = (
        "last",
        "phase3",
        "phase3_residual",
        "summary3_residual",
    )
    ENCODER_DIRECTIONS = ("forward", "bidirectional")
    ENCODER_BOUNDARY_CONDITIONING_MODES = ("none", "append")
    INPUT_NORMALIZATION_MODES = ("none", "layernorm")
    ENCODED_NORMALIZATION_MODES = ("none", "layernorm")
    FILM_DECISION_HEADS = (
        "boundary_film_linear",
        "boundary_film_mlp",
        "boundary_film_bottleneck_mlp",
        "boundary_scalar_film_mlp",
        "boundary_late_film_mlp",
        "boundary_film_separate_mlp",
    )
    SUPPORTED_DECISION_HEADS = (
        "shared_contextual_linear",
        "separate_boundary_linear",
        *FILM_DECISION_HEADS,
    )

    def __init__(
        self,
        *,
        hidden_size: int = 32,
        decision_head: str = "shared_contextual_linear",
        feature_mode: str = "bbox_pose",
        sequence_pooling: str = "last",
        encoder_direction: str = "forward",
        encoder_boundary_conditioning: str = "none",
        input_normalization: str = "none",
        encoded_normalization: str = "none",
    ) -> None:
        super().__init__()
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if decision_head not in self.SUPPORTED_DECISION_HEADS:
            raise ValueError(f"unsupported passage decision head: {decision_head!r}")
        if feature_mode not in self.FEATURE_MODES:
            raise ValueError(f"unsupported passage feature mode: {feature_mode!r}")
        if sequence_pooling not in self.SEQUENCE_POOLING_MODES:
            raise ValueError(f"unsupported passage sequence pooling: {sequence_pooling!r}")
        if encoder_direction not in self.ENCODER_DIRECTIONS:
            raise ValueError(f"unsupported passage encoder direction: {encoder_direction!r}")
        if encoder_boundary_conditioning not in self.ENCODER_BOUNDARY_CONDITIONING_MODES:
            raise ValueError(
                "unsupported passage encoder boundary conditioning: "
                f"{encoder_boundary_conditioning!r}"
            )
        if input_normalization not in self.INPUT_NORMALIZATION_MODES:
            raise ValueError(
                f"unsupported passage input normalization: {input_normalization!r}"
            )
        if encoded_normalization not in self.ENCODED_NORMALIZATION_MODES:
            raise ValueError(
                f"unsupported passage encoded normalization: {encoded_normalization!r}"
            )
        if encoder_direction == "bidirectional" and sequence_pooling != "last":
            raise ValueError("bidirectional Passage encoding currently requires last pooling")
        if feature_mode in {
            "bbox_factorized_x_pose",
            "bbox_factorized_last_x_pose",
            "bbox_factorized_x_pose_bottleneck",
        } and sequence_pooling != "last":
            raise ValueError("factorized horizontal geometry currently requires last pooling")
        if encoder_boundary_conditioning != "none" and sequence_pooling != "last":
            raise ValueError(
                "encoder boundary conditioning currently requires last pooling"
            )
        self.hidden_size = int(hidden_size)
        self.decision_head = str(decision_head)
        self.feature_mode = str(feature_mode)
        self.sequence_pooling = str(sequence_pooling)
        self.encoder_direction = str(encoder_direction)
        self.encoder_boundary_conditioning = str(encoder_boundary_conditioning)
        self.input_normalization = str(input_normalization)
        self.encoded_normalization = str(encoded_normalization)
        direction_count = 2 if self.encoder_direction == "bidirectional" else 1
        pooling_count = 3 if self.sequence_pooling in {"phase3", "phase3_residual"} else 1
        self.encoded_size = self.hidden_size * direction_count * pooling_count
        feature_mask = torch.ones(TRACK_STEP_DIM, dtype=torch.float32)
        if self.feature_mode == "bbox_motion":
            for index, name in enumerate(TRACK_STEP_FEATURES):
                if name.startswith("pose_"):
                    feature_mask[index] = 0.0
        self.register_buffer("_feature_mask", feature_mask, persistent=False)
        self._pose_start_index = TRACK_STEP_FEATURES.index("pose_0_x")
        self.pose_bottleneck_size = (
            16 if self.feature_mode == "bbox_factorized_x_pose_bottleneck" else 0
        )
        self.pose_encoder: nn.Module | None = (
            nn.Sequential(
                nn.Linear(TRACK_STEP_DIM - self._pose_start_index, self.pose_bottleneck_size),
                nn.SiLU(),
            )
            if self.pose_bottleneck_size
            else None
        )
        recurrent_step_dim = (
            self._pose_start_index + self.pose_bottleneck_size
            if self.pose_bottleneck_size
            else TRACK_STEP_DIM
        )
        self.input_norm: nn.Module = (
            nn.LayerNorm(recurrent_step_dim)
            if self.input_normalization == "layernorm"
            else nn.Identity()
        )
        self._relative_bbox_indices = tuple(
            TRACK_STEP_FEATURES.index(name)
            for name in (
                "bbox_center_x",
                "bbox_center_y",
                "bbox_width",
                "bbox_height",
                "bbox_bottom",
            )
        )
        self._relative_bbox_x_index = TRACK_STEP_FEATURES.index("bbox_center_x")
        encoder_input_dim = recurrent_step_dim + (
            DECISION_CONTEXT_DIM
            if self.encoder_boundary_conditioning == "append"
            else 0
        )
        self.gru = nn.GRU(
            input_size=encoder_input_dim,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=self.encoder_direction == "bidirectional",
        )
        self.summary_encoder: nn.Sequential | None = None
        if self.sequence_pooling == "summary3_residual":
            self.summary_encoder = nn.Sequential(
                nn.Linear(TRACK_STEP_DIM * 3, self.hidden_size),
                nn.Tanh(),
            )
            self.encoded_size = self.hidden_size
            for parameter in self.gru.parameters():
                parameter.requires_grad_(False)
        if self.feature_mode in {
            "bbox_factorized_x_pose",
            "bbox_factorized_last_x_pose",
            "bbox_factorized_x_pose_bottleneck",
        }:
            # Keep one raw absolute horizontal coordinate outside the recurrent
            # state while the GRU receives only horizontal displacement.  This
            # preserves a low-capacity edge/location cue without allowing
            # absolute x placement to dominate temporal representation learning.
            self.encoded_size += 1
        self.encoded_norm: nn.Module = (
            nn.LayerNorm(self.encoded_size)
            if self.encoded_normalization == "layernorm"
            else nn.Identity()
        )
        if self.decision_head == "shared_contextual_linear":
            self.head = nn.Linear(
                self.encoded_size + DECISION_CONTEXT_DIM,
                len(self.CLASS_NAMES),
            )
        elif self.decision_head == "separate_boundary_linear":
            # A start/end one-hot appended to one shared linear head can only
            # add a fixed boundary-specific bias. It cannot reinterpret the
            # same trajectory differently at start versus end. Two tiny heads
            # keep one shared sequence encoder while allowing the lifecycle
            # boundary to change the linear decision surface.
            self.start_head = nn.Linear(self.encoded_size, len(self.CLASS_NAMES))
            self.end_head = nn.Linear(self.encoded_size, len(self.CLASS_NAMES))
        else:
            # Keep one shared classifier, but let the causal lifecycle boundary
            # rescale/shift the encoded evidence before that classifier. This is
            # the smallest multiplicative interaction that can make boundary
            # meaning depend on the trajectory instead of acting as one fixed
            # additive logit offset.
            if self.decision_head == "boundary_film_linear":
                self.context_scale = nn.Linear(
                    DECISION_CONTEXT_DIM, self.encoded_size, bias=False
                )
                self.context_shift = nn.Linear(
                    DECISION_CONTEXT_DIM, self.encoded_size, bias=False
                )
                self.head = nn.Linear(self.encoded_size, len(self.CLASS_NAMES))
            elif self.decision_head in {
                "boundary_film_mlp",
                "boundary_film_bottleneck_mlp",
                "boundary_scalar_film_mlp",
            }:
                conditioner_size = (
                    1
                    if self.decision_head == "boundary_scalar_film_mlp"
                    else self.encoded_size
                )
                self.context_scale = nn.Linear(
                    DECISION_CONTEXT_DIM, conditioner_size, bias=False
                )
                self.context_shift = nn.Linear(
                    DECISION_CONTEXT_DIM, conditioner_size, bias=False
                )
                # Width scaling showed that the local temporal representation
                # still benefits from extra capacity, but the established FiLM
                # head projects that representation through one linear surface.
                # Keep the same causal boundary conditioning and add only one
                # bounded nonlinear readout layer.  The hidden width is derived
                # from the encoder width so checkpoint metadata stays minimal.
                self.head_hidden_size = min(
                    32 if self.decision_head == "boundary_film_bottleneck_mlp" else 128,
                    self.encoded_size,
                )
                self.head = nn.Sequential(
                    nn.Linear(self.encoded_size, self.head_hidden_size),
                    nn.SiLU(),
                    nn.Linear(self.head_hidden_size, len(self.CLASS_NAMES)),
                )
            elif self.decision_head == "boundary_late_film_mlp":
                # Preserve one shared nonlinear evidence projection before the
                # lifecycle boundary is allowed to modify it. The stable-init
                # diagnostic showed that the strongest candidate keeps the
                # 512-D FiLM rewrite small; moving FiLM into the compact readout
                # space makes that restraint structural rather than relying on
                # optimizer luck while keeping start/end reinterpretation.
                self.head_hidden_size = min(128, self.encoded_size)
                self.pre_head = nn.Sequential(
                    nn.Linear(self.encoded_size, self.head_hidden_size),
                    nn.SiLU(),
                )
                self.context_scale = nn.Linear(
                    DECISION_CONTEXT_DIM, self.head_hidden_size, bias=False
                )
                self.context_shift = nn.Linear(
                    DECISION_CONTEXT_DIM, self.head_hidden_size, bias=False
                )
                self.head = nn.Linear(self.head_hidden_size, len(self.CLASS_NAMES))
            else:
                self.context_scale = nn.Linear(
                    DECISION_CONTEXT_DIM, self.encoded_size, bias=False
                )
                self.context_shift = nn.Linear(
                    DECISION_CONTEXT_DIM, self.encoded_size, bias=False
                )
                # Keep the same shared encoder and FiLM conditioner, but let the
                # final nonlinear readout specialize by lifecycle boundary. The
                # two heads begin as exact copies so the initial function is not
                # boundary-specific; any divergence must be learned from data.
                self.head_hidden_size = min(128, self.encoded_size)
                self.start_head = nn.Sequential(
                    nn.Linear(self.encoded_size, self.head_hidden_size),
                    nn.SiLU(),
                    nn.Linear(self.head_hidden_size, len(self.CLASS_NAMES)),
                )
                self.end_head = nn.Sequential(
                    nn.Linear(self.encoded_size, self.head_hidden_size),
                    nn.SiLU(),
                    nn.Linear(self.head_hidden_size, len(self.CLASS_NAMES)),
                )
                self.end_head.load_state_dict(self.start_head.state_dict())

    def encode(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]] | None = None,
    ) -> torch.Tensor:
        """Encode one local track without applying the lifecycle decision head."""

        if sequences.ndim != 3 or sequences.shape[-1] != TRACK_STEP_DIM:
            raise ValueError(
                f"expected [batch, time, {TRACK_STEP_DIM}] passage input, got {tuple(sequences.shape)}"
            )
        if sequences.shape[1] < 1:
            raise ValueError("passage sequence must contain at least one timestep")

        absolute_center_x: torch.Tensor | None = None
        absolute_center_x_sequence: torch.Tensor | None = None
        if self.feature_mode == "bbox_motion":
            sequences = sequences * self._feature_mask.to(
                dtype=sequences.dtype,
                device=sequences.device,
            )
        elif self.feature_mode == "bbox_relative_pose":
            # Keep the production feature schema unchanged, but remove
            # absolute camera geometry from bbox position/size.  The remaining
            # sequence carries within-track displacement and scale change,
            # plus the existing velocities, timing, confidence and
            # bbox-normalized pose evidence.
            sequences = sequences.clone()
            indices = list(self._relative_bbox_indices)
            first_geometry = sequences[:, :1, indices].clone()
            sequences[:, :, indices] = sequences[:, :, indices] - first_geometry
        elif self.feature_mode == "bbox_relative_x_pose":
            # Remove only absolute horizontal placement.  Keep vertical
            # position, scale and bottom because model-free overlap audits show
            # those are strong near-field crossing cues, while horizontal
            # placement is a recurring nuisance separator in the unstable
            # dynamic pass-by families.
            sequences = sequences.clone()
            index = self._relative_bbox_x_index
            first_center_x = sequences[:, :1, index].clone()
            sequences[:, :, index] = sequences[:, :, index] - first_center_x
        elif self.feature_mode in {
            "bbox_factorized_x_pose",
            "bbox_factorized_last_x_pose",
            "bbox_factorized_x_pose_bottleneck",
        }:
            sequences = sequences.clone()
            index = self._relative_bbox_x_index
            if self.feature_mode == "bbox_factorized_last_x_pose":
                absolute_center_x_sequence = sequences[:, :, index].clone()
            else:
                absolute_center_x = sequences[:, 0, index : index + 1].clone()
            first_center_x = sequences[:, :1, index].clone()
            sequences[:, :, index] = sequences[:, :, index] - first_center_x

        if self.pose_encoder is not None:
            non_pose = sequences[:, :, : self._pose_start_index]
            pose = sequences[:, :, self._pose_start_index :]
            pose_encoded = self.pose_encoder(pose)
            sequences = torch.cat((non_pose, pose_encoded), dim=2)

        sequences = self.input_norm(sequences)
        if self.encoder_boundary_conditioning == "append":
            if decision_context is None:
                raise ValueError(
                    "encoder boundary conditioning requires lifecycle decision context"
                )
            encoder_context = torch.as_tensor(
                decision_context,
                dtype=sequences.dtype,
                device=sequences.device,
            )
            if encoder_context.ndim != 2 or encoder_context.shape != (
                sequences.shape[0],
                DECISION_CONTEXT_DIM,
            ):
                raise ValueError(
                    f"expected [batch, {DECISION_CONTEXT_DIM}] decision context, "
                    f"got {tuple(encoder_context.shape)}"
                )
            valid_context = torch.logical_or(
                encoder_context == 0.0, encoder_context == 1.0
            ).all(dim=1)
            one_boundary = torch.isclose(
                encoder_context.sum(dim=1),
                torch.ones(
                    sequences.shape[0],
                    dtype=encoder_context.dtype,
                    device=encoder_context.device,
                ),
            )
            if not bool(torch.all(valid_context & one_boundary)):
                raise ValueError(
                    "passage decision context must select exactly one lifecycle boundary"
                )
            expanded_context = encoder_context[:, None, :].expand(
                -1, sequences.shape[1], -1
            )
            sequences = torch.cat((sequences, expanded_context), dim=2)

        lengths_tensor: torch.Tensor | None = None
        if lengths is not None:
            lengths_tensor = torch.as_tensor(lengths, dtype=torch.long, device="cpu")
            if lengths_tensor.ndim != 1 or lengths_tensor.numel() != sequences.shape[0]:
                raise ValueError("lengths must contain one value per batch item")
            if bool(torch.any(lengths_tensor < 1)) or bool(
                torch.any(lengths_tensor > sequences.shape[1])
            ):
                raise ValueError("passage sequence lengths are outside the padded tensor")
        if self.sequence_pooling == "summary3_residual":
            if lengths_tensor is None:
                lengths_tensor = torch.full(
                    (sequences.shape[0],),
                    sequences.shape[1],
                    dtype=torch.long,
                )
            lengths_device = lengths_tensor.to(device=sequences.device)
            batch_index = torch.arange(sequences.shape[0], device=sequences.device)
            middle_index = torch.div(lengths_device - 1, 2, rounding_mode="floor")
            last_index = lengths_device - 1
            first = sequences[:, 0]
            middle = sequences[batch_index, middle_index]
            last = sequences[batch_index, last_index]
            summary = torch.cat((last, first - last, middle - last), dim=1)
            assert self.summary_encoder is not None
            return self.summary_encoder(summary)
        if lengths_tensor is not None:
            packed = pack_padded_sequence(
                sequences,
                lengths_tensor,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_outputs, hidden = self.gru(packed)
            if self.sequence_pooling in {"phase3", "phase3_residual"}:
                outputs, _ = pad_packed_sequence(
                    packed_outputs,
                    batch_first=True,
                    total_length=sequences.shape[1],
                )
        else:
            outputs, hidden = self.gru(sequences)

        if self.sequence_pooling == "last":
            if self.encoder_direction == "bidirectional":
                encoded = torch.cat((hidden[-2], hidden[-1]), dim=1)
            else:
                encoded = hidden[-1]
            if absolute_center_x_sequence is not None:
                if lengths_tensor is None:
                    absolute_center_x = absolute_center_x_sequence[:, -1:].clone()
                else:
                    last_index = lengths_tensor.to(device=sequences.device) - 1
                    batch_index = torch.arange(
                        sequences.shape[0], device=sequences.device
                    )
                    absolute_center_x = absolute_center_x_sequence[
                        batch_index, last_index
                    ].unsqueeze(1)
            if absolute_center_x is not None:
                encoded = torch.cat((encoded, absolute_center_x), dim=1)
            return encoded

        if lengths_tensor is None:
            lengths_tensor = torch.full(
                (sequences.shape[0],),
                sequences.shape[1],
                dtype=torch.long,
            )
        lengths_device = lengths_tensor.to(device=sequences.device)
        batch_index = torch.arange(sequences.shape[0], device=sequences.device)
        first_index = torch.zeros_like(lengths_device)
        middle_index = torch.div(lengths_device - 1, 2, rounding_mode="floor")
        last_index = lengths_device - 1
        first = outputs[batch_index, first_index]
        middle = outputs[batch_index, middle_index]
        last = outputs[batch_index, last_index]
        if self.sequence_pooling == "phase3_residual":
            return torch.cat((last, first - last, middle - last), dim=1)
        return torch.cat((first, middle, last), dim=1)

    def logits_from_encoded(
        self,
        encoded: torch.Tensor,
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]] | None = None,
    ) -> torch.Tensor:
        """Apply the causal lifecycle head to an already encoded track."""

        if encoded.ndim != 2 or encoded.shape[1] != self.encoded_size:
            raise ValueError(
                f"expected [batch, {self.encoded_size}] encoded passage input, got {tuple(encoded.shape)}"
            )
        encoded = self.encoded_norm(encoded)

        if decision_context is None:
            raise ValueError("passage lifecycle decision context is required")
        context = torch.as_tensor(
            decision_context,
            dtype=encoded.dtype,
            device=encoded.device,
        )
        if context.ndim != 2 or context.shape != (encoded.shape[0], DECISION_CONTEXT_DIM):
            raise ValueError(
                f"expected [batch, {DECISION_CONTEXT_DIM}] decision context, got {tuple(context.shape)}"
            )
        valid_context = torch.logical_or(context == 0.0, context == 1.0).all(dim=1)
        one_boundary = torch.isclose(
            context.sum(dim=1),
            torch.ones(encoded.shape[0], dtype=context.dtype, device=context.device),
        )
        if not bool(torch.all(valid_context & one_boundary)):
            raise ValueError("passage decision context must select exactly one lifecycle boundary")

        if self.decision_head == "shared_contextual_linear":
            return self.head(torch.cat((encoded, context), dim=1))
        if self.decision_head == "separate_boundary_linear":
            start_logits = self.start_head(encoded)
            end_logits = self.end_head(encoded)
            return context[:, 0:1] * start_logits + context[:, 1:2] * end_logits
        if self.decision_head == "boundary_late_film_mlp":
            projected = self.pre_head(encoded)
            conditioned = projected * (1.0 + self.context_scale(context))
            conditioned = conditioned + self.context_shift(context)
            return self.head(conditioned)
        conditioned = encoded * (1.0 + self.context_scale(context))
        conditioned = conditioned + self.context_shift(context)
        if self.decision_head == "boundary_film_separate_mlp":
            start_logits = self.start_head(conditioned)
            end_logits = self.end_head(conditioned)
            return context[:, 0:1] * start_logits + context[:, 1:2] * end_logits
        return self.head(conditioned)

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int] | None = None,
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]] | None = None,
    ) -> torch.Tensor:
        encoded = self.encode(
            sequences,
            lengths,
            decision_context=decision_context,
        )
        return self.logits_from_encoded(encoded, decision_context=decision_context)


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
