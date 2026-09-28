"""Anonymous camera-local event-cardinality evidence for Passage.

This model estimates entry/exit counts from completed scene activity. Each
camera is encoded independently and only count-class probabilities are fused.
It never consumes cross-camera identity or production truth identity.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


PERSON_DIM = 68
MAX_PEOPLE = 8
FRAME_META_DIM = 4
LEGACY_COUNT_CLASSES = 3
V2_COUNT_SEMANTICS = ("0", "1", "2_plus")
COUNT_CLASSES = 4
COUNT_SEMANTICS = ("0", "1", "2", "3_plus")
TOTAL_COUNT_CLASSES = 3
SAMPLE_HZ = 10.0
ACTIVITY_PAD_TICKS = 5
CONFIDENCE_THRESHOLD = 0.90
FUSION = "geomean"
LEGACY_CHECKPOINT_VERSION = "scene-cardinality-partial-lifecycle-v1"
V2_CHECKPOINT_VERSION = "scene-cardinality-partial-lifecycle-v2"
CHECKPOINT_VERSION = "scene-cardinality-partial-lifecycle-v3"
RESCUE_POLICY = "partial_lifecycle_cardinality"
MIXED_PAIR_CHECKPOINT_VERSION = "scene-cardinality-mixed-pair-lifecycle-v2"
MIXED_PAIR_RESCUE_POLICY = "partial_lifecycle_mixed_pair_cardinality"
TOTAL_CHECKPOINT_VERSION = "scene-total-cardinality-lifecycle-v1"
TOTAL_RESCUE_POLICY = "partial_lifecycle_total_cardinality"
HYBRID_CHECKPOINT_VERSION = "scene-cardinality-hybrid-lifecycle-v1"
HYBRID_RESCUE_POLICY = "partial_lifecycle_hybrid_cardinality"
DIRECTIONS = ("entry", "exit")
LEGACY_TEMPORAL_NORMALIZATION = "groupnorm1"
TEMPORAL_NORMALIZATION = "per_timestep_groupnorm1"


class CausalConvBlock(nn.Module):
    """Exact temporal block used by the synthetic cardinality trainer."""

    def __init__(
        self,
        channels: int,
        dilation: int,
        *,
        temporal_normalization: str = TEMPORAL_NORMALIZATION,
    ) -> None:
        super().__init__()
        if temporal_normalization not in {
            LEGACY_TEMPORAL_NORMALIZATION,
            TEMPORAL_NORMALIZATION,
        }:
            raise ValueError(f"unsupported temporal normalization: {temporal_normalization}")
        self.padding = 2 * dilation
        self.temporal_normalization = temporal_normalization
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
        )
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = value
        value = F.pad(value, (self.padding, 0))
        value = self.conv(value)
        if self.temporal_normalization == LEGACY_TEMPORAL_NORMALIZATION:
            value = self.norm(value)
        else:
            batch, channels, steps = value.shape
            value = value.transpose(1, 2).reshape(batch * steps, channels, 1)
            value = self.norm(value)
            value = value.reshape(batch, steps, channels).transpose(1, 2)
        return F.relu(value + residual)


class SceneCardinalityModel(nn.Module):
    """Camera-local anonymous scene encoder for directional count classes."""

    def __init__(
        self,
        *,
        temporal_normalization: str = TEMPORAL_NORMALIZATION,
        count_classes: int = COUNT_CLASSES,
    ) -> None:
        super().__init__()
        if count_classes < 2:
            raise ValueError("count_classes must be at least two")
        self.count_classes = int(count_classes)
        self.person = nn.Sequential(
            nn.Linear(PERSON_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.frame = nn.Sequential(nn.Linear(32 * 3 + FRAME_META_DIM, 64), nn.ReLU())
        self.temporal = nn.Sequential(
            CausalConvBlock(64, 1, temporal_normalization=temporal_normalization),
            CausalConvBlock(64, 2, temporal_normalization=temporal_normalization),
            CausalConvBlock(64, 4, temporal_normalization=temporal_normalization),
            CausalConvBlock(64, 8, temporal_normalization=temporal_normalization),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 3, 96),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 2 * self.count_classes),
        )

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        frame_meta: torch.Tensor,
        valid: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.person(people)
        person_mask = people_mask.unsqueeze(-1)
        masked = encoded * person_mask
        count = people_mask.sum(dim=2, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=2)
        mean = summed / count
        maximum = encoded.masked_fill(~person_mask, -1e4).max(dim=2).values
        maximum = torch.where(
            people_mask.any(dim=2, keepdim=True),
            maximum,
            torch.zeros_like(maximum),
        )
        frame = self.frame(torch.cat((summed, mean, maximum, frame_meta), dim=-1))
        hidden = self.temporal(frame.transpose(1, 2)).transpose(1, 2)
        mask = valid.unsqueeze(-1).to(hidden.dtype)
        pooled_mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled_max = hidden.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values
        final_index = (lengths - 1).clamp(min=0).to(hidden.device)
        final = hidden[
            torch.arange(hidden.shape[0], device=hidden.device),
            final_index,
        ]
        logits = self.head(torch.cat((pooled_mean, pooled_max, final), dim=-1))
        return logits.view(-1, 2, self.count_classes)


class SceneTotalCardinalityModel(nn.Module):
    """Camera-local anonymous encoder for total closed-episode count 0..2."""

    def __init__(self, *, temporal_normalization: str = TEMPORAL_NORMALIZATION) -> None:
        super().__init__()
        self.person = nn.Sequential(
            nn.Linear(PERSON_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.frame = nn.Sequential(nn.Linear(32 * 3 + FRAME_META_DIM, 64), nn.ReLU())
        self.temporal = nn.Sequential(
            CausalConvBlock(64, 1, temporal_normalization=temporal_normalization),
            CausalConvBlock(64, 2, temporal_normalization=temporal_normalization),
            CausalConvBlock(64, 4, temporal_normalization=temporal_normalization),
            CausalConvBlock(64, 8, temporal_normalization=temporal_normalization),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 3, 96),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(96, TOTAL_COUNT_CLASSES),
        )

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        frame_meta: torch.Tensor,
        valid: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.person(people)
        person_mask = people_mask.unsqueeze(-1)
        masked = encoded * person_mask
        count = people_mask.sum(dim=2, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=2)
        mean = summed / count
        maximum = encoded.masked_fill(~person_mask, -1e4).max(dim=2).values
        maximum = torch.where(
            people_mask.any(dim=2, keepdim=True),
            maximum,
            torch.zeros_like(maximum),
        )
        frame = self.frame(torch.cat((summed, mean, maximum, frame_meta), dim=-1))
        hidden = self.temporal(frame.transpose(1, 2)).transpose(1, 2)
        mask = valid.unsqueeze(-1).to(hidden.dtype)
        pooled_mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled_max = hidden.masked_fill(~valid.unsqueeze(-1), -1e4).max(dim=1).values
        final_index = (lengths - 1).clamp(min=0).to(hidden.device)
        final = hidden[
            torch.arange(hidden.shape[0], device=hidden.device),
            final_index,
        ]
        return self.head(torch.cat((pooled_mean, pooled_max, final), dim=-1))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_scene_cardinality_checkpoint(
    path: str | Path,
    *,
    expected_checkpoint_version: str | None = None,
    expected_rescue_policy: str = RESCUE_POLICY,
) -> tuple[SceneCardinalityModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene cardinality checkpoint must be a mapping")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene cardinality checkpoint is missing architecture metadata")
    checkpoint_version = str(payload.get("checkpoint_version") or "")
    if expected_checkpoint_version is None:
        if checkpoint_version not in {
            LEGACY_CHECKPOINT_VERSION,
            V2_CHECKPOINT_VERSION,
            CHECKPOINT_VERSION,
        }:
            raise ValueError(
                "scene cardinality checkpoint contract mismatch: "
                f"{{'checkpoint_version': {{'expected': "
                f"[{LEGACY_CHECKPOINT_VERSION!r}, {V2_CHECKPOINT_VERSION!r}, "
                f"{CHECKPOINT_VERSION!r}], "
                f"'actual': {checkpoint_version!r}}}}}"
            )
    elif checkpoint_version != expected_checkpoint_version:
        raise ValueError(
            "scene cardinality checkpoint contract mismatch: "
            f"{{'checkpoint_version': {{'expected': {expected_checkpoint_version!r}, "
            f"'actual': {checkpoint_version!r}}}}}"
        )
    temporal_normalization = (
        TEMPORAL_NORMALIZATION
        if checkpoint_version in {V2_CHECKPOINT_VERSION, CHECKPOINT_VERSION}
        else LEGACY_TEMPORAL_NORMALIZATION
    )
    count_classes = (
        COUNT_CLASSES
        if checkpoint_version == CHECKPOINT_VERSION
        else LEGACY_COUNT_CLASSES
    )
    expected = {
        "camera_local": True,
        "anonymous_probability_fusion": True,
        "person_dim": PERSON_DIM,
        "max_people": MAX_PEOPLE,
        "frame_meta_dim": FRAME_META_DIM,
        "count_classes": count_classes,
        "sample_hz": SAMPLE_HZ,
        "activity_pad_ticks": ACTIVITY_PAD_TICKS,
        "fusion": FUSION,
        "temporal_normalization": temporal_normalization,
    }
    if checkpoint_version == CHECKPOINT_VERSION:
        expected["count_semantics"] = list(COUNT_SEMANTICS)
    elif checkpoint_version == V2_CHECKPOINT_VERSION:
        expected["count_semantics"] = list(V2_COUNT_SEMANTICS)
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    rescue_policy = str(payload.get("rescue_policy") or "")
    if rescue_policy != expected_rescue_policy:
        mismatches["rescue_policy"] = {
            "expected": expected_rescue_policy,
            "actual": rescue_policy,
        }
    confidence_threshold = float(payload.get("confidence_threshold", 0.0))
    if abs(confidence_threshold - CONFIDENCE_THRESHOLD) > 1e-9:
        mismatches["confidence_threshold"] = {
            "expected": CONFIDENCE_THRESHOLD,
            "actual": confidence_threshold,
        }
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        mismatches["training.data_policy"] = {
            "expected": "synthetic_only",
            "actual": None if not isinstance(training, Mapping) else training.get("data_policy"),
        }
    if mismatches:
        raise ValueError(f"scene cardinality checkpoint contract mismatch: {mismatches}")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("scene cardinality checkpoint is missing state_dict")
    model = SceneCardinalityModel(
        temporal_normalization=temporal_normalization,
        count_classes=count_classes,
    )
    model.load_state_dict(state_dict)
    model.eval()
    metadata = dict(payload)
    metadata["architecture"] = dict(architecture)
    metadata["training"] = dict(training)
    return model, metadata, _sha256(target)


def load_scene_total_cardinality_checkpoint(
    path: str | Path,
) -> tuple[SceneTotalCardinalityModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene total cardinality checkpoint must be a mapping")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene total cardinality checkpoint is missing architecture metadata")
    expected = {
        "camera_local": True,
        "anonymous_probability_fusion": True,
        "person_dim": PERSON_DIM,
        "max_people": MAX_PEOPLE,
        "frame_meta_dim": FRAME_META_DIM,
        "sample_hz": SAMPLE_HZ,
        "activity_pad_ticks": ACTIVITY_PAD_TICKS,
        "fusion": FUSION,
        "temporal_normalization": "groupnorm1",
    }
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    if list(architecture.get("total_count_classes") or ()) != [0, 1, 2]:
        mismatches["total_count_classes"] = {
            "expected": [0, 1, 2],
            "actual": architecture.get("total_count_classes"),
        }
    checkpoint_version = str(payload.get("checkpoint_version") or "")
    if checkpoint_version != TOTAL_CHECKPOINT_VERSION:
        mismatches["checkpoint_version"] = {
            "expected": TOTAL_CHECKPOINT_VERSION,
            "actual": checkpoint_version,
        }
    rescue_policy = str(payload.get("rescue_policy") or "")
    if rescue_policy != TOTAL_RESCUE_POLICY:
        mismatches["rescue_policy"] = {
            "expected": TOTAL_RESCUE_POLICY,
            "actual": rescue_policy,
        }
    confidence_threshold = float(payload.get("confidence_threshold", 0.0))
    if abs(confidence_threshold - CONFIDENCE_THRESHOLD) > 1e-9:
        mismatches["confidence_threshold"] = {
            "expected": CONFIDENCE_THRESHOLD,
            "actual": confidence_threshold,
        }
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        mismatches["training.data_policy"] = {
            "expected": "synthetic_only",
            "actual": None if not isinstance(training, Mapping) else training.get("data_policy"),
        }
    if not isinstance(training, Mapping) or training.get("window_policy") != "production_lifecycle":
        mismatches["training.window_policy"] = {
            "expected": "production_lifecycle",
            "actual": None if not isinstance(training, Mapping) else training.get("window_policy"),
        }
    if mismatches:
        raise ValueError(f"scene total cardinality checkpoint contract mismatch: {mismatches}")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("scene total cardinality checkpoint is missing state_dict")
    model = SceneTotalCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION
    )
    model.load_state_dict(state_dict)
    model.eval()
    metadata = dict(payload)
    metadata["architecture"] = dict(architecture)
    metadata["training"] = dict(training)
    return model, metadata, _sha256(target)


def load_scene_hybrid_cardinality_checkpoint(
    path: str | Path,
) -> tuple[SceneCardinalityModel, SceneTotalCardinalityModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene hybrid cardinality checkpoint must be a mapping")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene hybrid cardinality checkpoint is missing architecture metadata")
    expected = {
        "camera_local": True,
        "anonymous_probability_fusion": True,
        "person_dim": PERSON_DIM,
        "max_people": MAX_PEOPLE,
        "frame_meta_dim": FRAME_META_DIM,
        "count_classes": LEGACY_COUNT_CLASSES,
        "sample_hz": SAMPLE_HZ,
        "activity_pad_ticks": ACTIVITY_PAD_TICKS,
        "fusion": FUSION,
        "directional_temporal_normalization": "groupnorm1",
        "total_temporal_normalization": "groupnorm1",
    }
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    if list(architecture.get("total_count_classes") or ()) != [0, 1, 2]:
        mismatches["total_count_classes"] = {
            "expected": [0, 1, 2],
            "actual": architecture.get("total_count_classes"),
        }
    checkpoint_version = str(payload.get("checkpoint_version") or "")
    if checkpoint_version != HYBRID_CHECKPOINT_VERSION:
        mismatches["checkpoint_version"] = {
            "expected": HYBRID_CHECKPOINT_VERSION,
            "actual": checkpoint_version,
        }
    rescue_policy = str(payload.get("rescue_policy") or "")
    if rescue_policy != HYBRID_RESCUE_POLICY:
        mismatches["rescue_policy"] = {
            "expected": HYBRID_RESCUE_POLICY,
            "actual": rescue_policy,
        }
    confidence_threshold = float(payload.get("confidence_threshold", 0.0))
    if abs(confidence_threshold - CONFIDENCE_THRESHOLD) > 1e-9:
        mismatches["confidence_threshold"] = {
            "expected": CONFIDENCE_THRESHOLD,
            "actual": confidence_threshold,
        }
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        mismatches["training.data_policy"] = {
            "expected": "synthetic_only",
            "actual": None if not isinstance(training, Mapping) else training.get("data_policy"),
        }
    if mismatches:
        raise ValueError(f"scene hybrid cardinality checkpoint contract mismatch: {mismatches}")
    directional_state = payload.get("directional_state_dict")
    total_state = payload.get("total_state_dict")
    if not isinstance(directional_state, Mapping):
        raise ValueError("scene hybrid cardinality checkpoint is missing directional_state_dict")
    if not isinstance(total_state, Mapping):
        raise ValueError("scene hybrid cardinality checkpoint is missing total_state_dict")
    directional_model = SceneCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION,
        count_classes=LEGACY_COUNT_CLASSES,
    )
    directional_model.load_state_dict(directional_state)
    directional_model.eval()
    total_model = SceneTotalCardinalityModel(
        temporal_normalization=LEGACY_TEMPORAL_NORMALIZATION
    )
    total_model.load_state_dict(total_state)
    total_model.eval()
    metadata = dict(payload)
    metadata["architecture"] = dict(architecture)
    metadata["training"] = dict(training) if isinstance(training, Mapping) else {}
    return directional_model, total_model, metadata, _sha256(target)


@dataclass(frozen=True, slots=True)
class SceneCardinalityResult:
    counts: tuple[int, int]
    confidence: tuple[float, float]
    camera_count: int
    probabilities: tuple[tuple[float, ...], tuple[float, ...]]

    def total_score(self, total: int) -> float:
        """Agreement score for an exact anonymous episode total.

        The per-direction rows are geometric means of camera probabilities and are
        intentionally not renormalized.  This therefore preserves production's
        conservative camera-agreement semantics and must not be treated as a
        calibrated probability.
        """

        class_count = len(self.probabilities[0])
        if class_count != len(self.probabilities[1]):
            return 0.0
        if total < 0 or total > 2 * (class_count - 1):
            return 0.0
        return float(
            sum(
                self.probabilities[0][entry_count] * self.probabilities[1][exit_count]
                for entry_count in range(class_count)
                for exit_count in range(class_count)
                if entry_count + exit_count == total
            )
        )


@dataclass(frozen=True, slots=True)
class SceneTotalCardinalityResult:
    total_count: int
    confidence: float
    camera_count: int
    probabilities: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class SceneHybridCardinalityResult:
    counts: tuple[int, int]
    confidence: tuple[float, float]
    total_count: int
    total_confidence: float
    camera_count: int
    probabilities: tuple[tuple[float, ...], tuple[float, ...]]
    total_probabilities: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class SceneCardinalityFrame:
    people: torch.Tensor
    people_mask: torch.Tensor
    frame_meta: torch.Tensor


def crop_cardinality_activity(
    frames: Sequence[SceneCardinalityFrame],
    *,
    pad_ticks: int,
) -> list[SceneCardinalityFrame]:
    if pad_ticks < 0:
        raise ValueError("pad_ticks must be non-negative")
    if not frames:
        return []
    active = [index for index, frame in enumerate(frames) if bool(frame.people_mask.any())]
    if not active:
        return list(frames)
    start = max(0, active[0] - pad_ticks)
    end = min(len(frames), active[-1] + pad_ticks + 1)
    return list(frames[start:end])


class SceneCardinalityRuntime:
    """Closed-episode cardinality inference with anonymous probability fusion."""

    def __init__(self, *, checkpoint_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        header = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(header, Mapping):
            raise ValueError("scene cardinality checkpoint must be a mapping")
        checkpoint_version = str(header.get("checkpoint_version") or "")
        self.total_model: SceneTotalCardinalityModel | None = None
        if checkpoint_version == HYBRID_CHECKPOINT_VERSION:
            self.mode = "hybrid"
            (
                self.model,
                self.total_model,
                self.metadata,
                self.sha256,
            ) = load_scene_hybrid_cardinality_checkpoint(self.checkpoint_path)
        elif checkpoint_version == TOTAL_CHECKPOINT_VERSION:
            self.mode = "total"
            self.model, self.metadata, self.sha256 = load_scene_total_cardinality_checkpoint(
                self.checkpoint_path
            )
        elif checkpoint_version == MIXED_PAIR_CHECKPOINT_VERSION:
            self.mode = "mixed_pair"
            self.model, self.metadata, self.sha256 = load_scene_cardinality_checkpoint(
                self.checkpoint_path,
                expected_checkpoint_version=MIXED_PAIR_CHECKPOINT_VERSION,
                expected_rescue_policy=MIXED_PAIR_RESCUE_POLICY,
            )
        else:
            self.mode = "directional"
            self.model, self.metadata, self.sha256 = load_scene_cardinality_checkpoint(
                self.checkpoint_path
            )
        self.confidence_threshold = float(self.metadata["confidence_threshold"])
        architecture = self.metadata.get("architecture")
        semantics = (
            list(architecture.get("count_semantics") or ())
            if isinstance(architecture, Mapping)
            else []
        )
        self.directional_overflow_class = next(
            (index for index, label in enumerate(semantics) if str(label).endswith("_plus")),
            None,
        )
        self.inference_count = 0
        self.inference_seconds = 0.0

    @torch.inference_mode()
    def predict(
        self,
        camera_frames: Mapping[str, Sequence[SceneCardinalityFrame]],
    ) -> SceneCardinalityResult | SceneTotalCardinalityResult | SceneHybridCardinalityResult | None:
        streams = [
            crop_cardinality_activity(frames, pad_ticks=ACTIVITY_PAD_TICKS)
            for _camera_role, frames in sorted(camera_frames.items())
            if frames
        ]
        streams = [stream for stream in streams if stream]
        if not streams:
            return None
        max_steps = max(len(stream) for stream in streams)
        batch = len(streams)
        people = torch.zeros(
            (batch, max_steps, MAX_PEOPLE, PERSON_DIM),
            dtype=torch.float32,
        )
        people_mask = torch.zeros((batch, max_steps, MAX_PEOPLE), dtype=torch.bool)
        frame_meta = torch.zeros((batch, max_steps, FRAME_META_DIM), dtype=torch.float32)
        valid = torch.zeros((batch, max_steps), dtype=torch.bool)
        lengths = torch.zeros(batch, dtype=torch.long)
        for batch_index, stream in enumerate(streams):
            length = len(stream)
            lengths[batch_index] = length
            valid[batch_index, :length] = True
            for step, frame in enumerate(stream):
                people[batch_index, step] = frame.people
                people_mask[batch_index, step] = frame.people_mask
                frame_meta[batch_index, step] = frame.frame_meta

        started = time.perf_counter()
        logits = self.model(people, people_mask, frame_meta, valid, lengths)
        total_logits = (
            None
            if self.mode != "hybrid" or self.total_model is None
            else self.total_model(people, people_mask, frame_meta, valid, lengths)
        )
        self.inference_seconds += time.perf_counter() - started
        self.inference_count += 1
        probabilities = torch.softmax(logits, dim=-1).clamp(min=1e-9)
        fused = probabilities.log().mean(dim=0).exp()
        if self.mode == "total":
            predicted_total = int(fused.argmax().item())
            probability_row = tuple(float(value) for value in fused.tolist())
            return SceneTotalCardinalityResult(
                total_count=predicted_total,
                confidence=float(fused[predicted_total].item()),
                camera_count=len(streams),
                probabilities=(probability_row[0], probability_row[1], probability_row[2]),
            )
        predicted = tuple(int(value) for value in fused.argmax(dim=-1).tolist())
        confidence = tuple(
            float(fused[direction, predicted[direction]].item())
            for direction in range(2)
        )
        probability_rows = tuple(
            tuple(float(value) for value in fused[direction].tolist())
            for direction in range(2)
        )
        if self.mode == "hybrid":
            if total_logits is None:
                raise RuntimeError("hybrid cardinality runtime is missing total logits")
            total_probabilities = torch.softmax(total_logits, dim=-1).clamp(min=1e-9)
            total_fused = total_probabilities.log().mean(dim=0).exp()
            total_count = int(total_fused.argmax().item())
            total_row = tuple(float(value) for value in total_fused.tolist())
            return SceneHybridCardinalityResult(
                counts=(predicted[0], predicted[1]),
                confidence=(confidence[0], confidence[1]),
                total_count=total_count,
                total_confidence=float(total_fused[total_count].item()),
                camera_count=len(streams),
                probabilities=(probability_rows[0], probability_rows[1]),
                total_probabilities=(total_row[0], total_row[1], total_row[2]),
            )
        return SceneCardinalityResult(
            counts=(predicted[0], predicted[1]),
            confidence=(confidence[0], confidence[1]),
            camera_count=len(streams),
            probabilities=(probability_rows[0], probability_rows[1]),
        )
