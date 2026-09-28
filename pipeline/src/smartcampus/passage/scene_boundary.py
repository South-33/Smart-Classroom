"""Causal camera-local scene boundary residual for Passage.

The primary track lifecycle model remains the owner of normal Passage events.
This module contributes only anonymous paired scene evidence and never performs
cross-camera identity matching.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..types import PersonTrack
from .scene_cardinality import (
    ACTIVITY_PAD_TICKS as CARDINALITY_ACTIVITY_PAD_TICKS,
    SAMPLE_HZ as CARDINALITY_SAMPLE_HZ,
    SceneCardinalityFrame,
    SceneHybridCardinalityResult,
    SceneCardinalityResult,
    SceneCardinalityRuntime,
    SceneTotalCardinalityResult,
)
from .settlement import AnonymousBoundarySettler, BoundaryPrediction, SettledEvent


SCENE_SAMPLE_HZ = 10.0
SCENE_SAMPLE_PERIOD_MS = 1_000.0 / SCENE_SAMPLE_HZ
SCENE_RECEPTIVE_STEPS = 31
# Two extra steps are required to compare the previous sample with both
# neighbours while still giving the oldest compared sample its full receptive
# field.
SCENE_RUNTIME_STEPS = SCENE_RECEPTIVE_STEPS + 2
SCENE_HISTORY_STEPS = 600
MAX_PEOPLE = 8
PERSON_DIM = 68
DECISION_DELAY_MS = 350.0
PEAK_REFRACTORY_MS = 700.0
SETTLEMENT_MS = 3_000.0
DUPLICATE_GUARD_MS = 1_000.0
BOUNDARIES = ("start", "end")
CHECKPOINT_VERSION = "scene-boundary-lifecycle-residual-v1"
RESCUE_POLICY = "lifecycle_residual"
PRODUCTION_THRESHOLD = 0.70
TARGET_MODE = "global_event"


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def scene_person_features(track: PersonTrack, frame_size: tuple[int, int]) -> list[float]:
    """Pack one live person using the exact 68-D synthetic scene contract."""

    x1, y1, x2, y2 = (float(value) for value in track.bbox)
    width = max(1.0, float(frame_size[0]))
    height = max(1.0, float(frame_size[1]))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    nw = bw / width
    nh = bh / height
    features = [
        _clip((x1 + x2) * 0.5 / width, -0.25, 1.25),
        _clip((y1 + y2) * 0.5 / height, -0.25, 1.25),
        _clip(nw, 0.0, 1.5),
        _clip(nh, 0.0, 1.5),
        _clip(nw * nh, 0.0, 1.5),
        _clip((bw / bh) / 2.0, 0.0, 2.0),
        _clip(float(track.confidence), 0.0, 1.0),
    ]

    pose = track.pose_keypoints if track.pose_keypoints is not None else ()
    for index in range(17):
        point = pose[index] if index < len(pose) else None
        if point is not None and len(point) >= 3:
            px, py, confidence = float(point[0]), float(point[1]), float(point[2])
            confidence = _clip(confidence, 0.0, 1.0)
            if confidence > 0.0:
                features.extend(
                    (
                        _clip((px - x1) / bw, -1.0, 2.0),
                        _clip((py - y1) / bh, -1.0, 2.0),
                        confidence,
                    )
                )
                continue
        features.extend((0.0, 0.0, 0.0))

    stage = str(track.association_stage or "")
    features.extend(
        (
            float(stage == "new"),
            float(stage == "high"),
            float(stage == "low"),
        )
    )
    cost = track.association_cost
    features.extend(
        (
            float(cost is not None),
            _clip(float(cost), 0.0, 1.5) if cost is not None else 0.0,
        )
    )
    margin = track.association_margin
    features.extend(
        (
            float(margin is not None),
            _clip(float(margin), -1.0, 2.0) if margin is not None else 0.0,
        )
    )
    reciprocal = track.association_reciprocal
    features.extend(
        (
            float(isinstance(reciprocal, bool)),
            float(reciprocal is True),
            float(reciprocal is False),
        )
    )
    if len(features) != PERSON_DIM:
        raise RuntimeError(f"scene person feature contract changed: {len(features)} != {PERSON_DIM}")
    return features


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm = nn.LayerNorm(channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = value
        value = F.pad(value, (self.padding, 0))
        value = self.conv(value)
        value = self.norm(value.transpose(1, 2)).transpose(1, 2)
        return F.relu(value + residual)


@dataclass(slots=True)
class SceneBoundaryStepState:
    block_inputs: tuple[deque[torch.Tensor], ...]


class SceneBoundaryModel(nn.Module):
    """Anonymous camera-local person-set model for start/end boundary evidence."""

    def __init__(self) -> None:
        super().__init__()
        self.person = nn.Sequential(
            nn.Linear(PERSON_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.frame = nn.Sequential(nn.Linear(32 * 3 + 4, 64), nn.ReLU())
        self.temporal = nn.Sequential(
            CausalConvBlock(64, 1),
            CausalConvBlock(64, 2),
            CausalConvBlock(64, 4),
            CausalConvBlock(64, 8),
        )
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        frame_meta: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.person(people)
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=2, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=2).values
        maximum = torch.where(
            people_mask.any(dim=2, keepdim=True), maximum, torch.zeros_like(maximum)
        )
        frame = self.frame(torch.cat((summed, mean, maximum, frame_meta), dim=-1))
        hidden = self.temporal(frame.transpose(1, 2)).transpose(1, 2)
        return self.head(hidden)

    def new_step_state(self) -> SceneBoundaryStepState:
        return SceneBoundaryStepState(
            tuple(
                deque(maxlen=2 * block.dilation)
                for block in self.temporal
                if isinstance(block, CausalConvBlock)
            )
        )

    def forward_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        frame_meta: torch.Tensor,
        state: SceneBoundaryStepState,
    ) -> torch.Tensor:
        """Evaluate one causal timestep exactly, reusing temporal block history."""

        encoded = self.person(people)
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum().clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=0)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=0).values
        if not bool(people_mask.any()):
            maximum = torch.zeros_like(maximum)
        value = self.frame(torch.cat((summed, mean, maximum, frame_meta), dim=-1))

        blocks = tuple(
            block for block in self.temporal if isinstance(block, CausalConvBlock)
        )
        if len(blocks) != len(state.block_inputs):
            raise RuntimeError("scene boundary step-state block count changed")
        for block, history in zip(blocks, state.block_inputs, strict=True):
            dilation = block.dilation
            previous_one = history[-dilation] if len(history) >= dilation else None
            previous_two = history[-2 * dilation] if len(history) >= 2 * dilation else None
            weight = block.conv.weight
            projected = F.linear(value, weight[:, :, 2], block.conv.bias)
            if previous_one is not None:
                projected = projected + F.linear(previous_one, weight[:, :, 1])
            if previous_two is not None:
                projected = projected + F.linear(previous_two, weight[:, :, 0])
            residual = value
            history.append(value)
            value = F.relu(block.norm(projected) + residual)
        return self.head(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_scene_boundary_checkpoint(
    path: str | Path,
) -> tuple[SceneBoundaryModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene boundary checkpoint must be a mapping")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene boundary checkpoint is missing architecture metadata")
    expected = {
        "camera_local": True,
        "anonymous_scene_boundary_pairing": True,
        "causal_prefix_invariant": True,
        "temporal_normalization": "per_timestep_layernorm",
        "person_dim": PERSON_DIM,
        "max_people": MAX_PEOPLE,
        "sample_hz": SCENE_SAMPLE_HZ,
        "decision_delay_ms": DECISION_DELAY_MS,
        "boundaries": BOUNDARIES,
        "peak_refractory_ms": PEAK_REFRACTORY_MS,
        "settlement_ms": SETTLEMENT_MS,
        "duplicate_guard_ms": DUPLICATE_GUARD_MS,
        "target_mode": TARGET_MODE,
    }
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    if list(architecture.get("accept_scene_settlements") or ()) != ["paired"]:
        mismatches["accept_scene_settlements"] = {
            "expected": ["paired"],
            "actual": architecture.get("accept_scene_settlements"),
        }
    checkpoint_version = str(payload.get("checkpoint_version") or "")
    if checkpoint_version != CHECKPOINT_VERSION:
        mismatches["checkpoint_version"] = {
            "expected": CHECKPOINT_VERSION,
            "actual": checkpoint_version,
        }
    rescue_policy = str(payload.get("rescue_policy") or "")
    if rescue_policy != RESCUE_POLICY:
        mismatches["rescue_policy"] = {
            "expected": RESCUE_POLICY,
            "actual": rescue_policy,
        }
    threshold = float(payload.get("threshold", 0.0))
    if abs(threshold - PRODUCTION_THRESHOLD) > 1e-9:
        mismatches["threshold"] = {
            "expected": PRODUCTION_THRESHOLD,
            "actual": threshold,
        }
    if mismatches:
        raise ValueError(f"scene boundary checkpoint contract mismatch: {mismatches}")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("scene boundary checkpoint is missing state_dict")
    model = SceneBoundaryModel()
    model.load_state_dict(state_dict)
    model.eval()
    metadata = dict(payload)
    metadata["architecture"] = dict(architecture)
    return model, metadata, _sha256(target)


@dataclass(slots=True)
class _SceneFrame:
    timestamp_ms: float
    people: torch.Tensor
    people_mask: torch.Tensor
    frame_meta: torch.Tensor


@dataclass(slots=True)
class _SceneSlotState:
    camera_role: str
    model_state: SceneBoundaryStepState | None = None
    probabilities: deque[tuple[float, torch.Tensor]] = field(
        default_factory=lambda: deque(maxlen=3)
    )
    next_sample_ms: float = -float("inf")
    previous_sample_ms: float | None = None
    last_peak_ms: list[float] = field(default_factory=lambda: [-float("inf"), -float("inf")])
    proposal_count: int = 0
    frame_history: deque[_SceneFrame] = field(
        default_factory=lambda: deque(maxlen=SCENE_HISTORY_STEPS)
    )


class SceneBoundaryResidual:
    """Incremental runtime for the paired scene-boundary residual branch."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        run_id: str,
        cardinality_checkpoint_path: str | Path | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.model, self.metadata, self.sha256 = load_scene_boundary_checkpoint(
            self.checkpoint_path
        )
        self.threshold = float(self.metadata["threshold"])
        self.run_id = str(run_id)
        self.cardinality = (
            None
            if cardinality_checkpoint_path is None
            else SceneCardinalityRuntime(checkpoint_path=cardinality_checkpoint_path)
        )
        self.cardinality_checkpoint_path = (
            None
            if cardinality_checkpoint_path is None
            else Path(cardinality_checkpoint_path).expanduser().resolve()
        )
        self.cardinality_model_sha256 = (
            None if self.cardinality is None else self.cardinality.sha256
        )
        self._settler = AnonymousBoundarySettler(settle_ms=SETTLEMENT_MS)
        self._slots: dict[str, _SceneSlotState] = {}
        self._evidence: dict[str, dict[str, Any]] = {}
        self.prediction_count = 0
        self.paired_event_count = 0
        self.inference_count = 0
        self.inference_seconds = 0.0

    def _pack_frame(
        self,
        *,
        camera_role: str,
        timestamp_ms: float,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        previous_sample_ms: float | None,
    ) -> _SceneFrame:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(max(0, track.bbox[2] - track.bbox[0]) * max(0, track.bbox[3] - track.bbox[1])),
            ),
        )[:MAX_PEOPLE]
        people = torch.zeros((MAX_PEOPLE, PERSON_DIM), dtype=torch.float32)
        people_mask = torch.zeros(MAX_PEOPLE, dtype=torch.bool)
        for index, track in enumerate(ranked):
            people[index] = torch.tensor(scene_person_features(track, frame_size))
            people_mask[index] = True
        delta_ms = (
            0.0
            if previous_sample_ms is None
            else max(0.0, float(timestamp_ms) - float(previous_sample_ms))
        )
        frame_meta = torch.tensor(
            [
                float(camera_role == "inside"),
                float(camera_role == "outside"),
                _clip(delta_ms / 250.0, 0.0, 2.0),
                _clip(len(ranked) / float(MAX_PEOPLE), 0.0, 1.0),
            ],
            dtype=torch.float32,
        )
        return _SceneFrame(float(timestamp_ms), people, people_mask, frame_meta)

    @torch.inference_mode()
    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
    ) -> tuple[SettledEvent, ...]:
        state = self._slots.get(slot_id)
        if state is None:
            state = _SceneSlotState(
                camera_role=str(camera_role),
                model_state=self.model.new_step_state(),
            )
            self._slots[slot_id] = state
        elif state.camera_role != camera_role:
            raise ValueError(
                f"scene boundary slot {slot_id!r} changed role from {state.camera_role!r} to {camera_role!r}"
            )
        now_ms = float(timestamp_ms)
        if now_ms + 1e-9 < state.next_sample_ms:
            return ()
        frame = self._pack_frame(
            camera_role=camera_role,
            timestamp_ms=now_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            previous_sample_ms=state.previous_sample_ms,
        )
        if self.cardinality is not None:
            state.frame_history.append(frame)
        state.previous_sample_ms = now_ms
        state.next_sample_ms = now_ms + SCENE_SAMPLE_PERIOD_MS
        if state.model_state is None:
            raise RuntimeError("scene boundary slot is missing causal model state")
        started = time.perf_counter()
        logits = self.model.forward_step(
            frame.people,
            frame.people_mask,
            frame.frame_meta,
            state.model_state,
        )
        self.inference_seconds += time.perf_counter() - started
        self.inference_count += 1
        state.probabilities.append((frame.timestamp_ms, torch.sigmoid(logits).cpu()))
        if len(state.probabilities) < 3:
            return ()

        previous, middle, current = tuple(state.probabilities)
        timestamps = (previous[0], middle[0], current[0])
        emitted: list[SettledEvent] = []
        for boundary_index, boundary in enumerate(BOUNDARIES):
            peak = float(middle[1][boundary_index].item())
            if peak < self.threshold:
                continue
            if peak < float(previous[1][boundary_index].item()):
                continue
            if peak <= float(current[1][boundary_index].item()):
                continue
            peak_ms = timestamps[1]
            if peak_ms - state.last_peak_ms[boundary_index] <= PEAK_REFRACTORY_MS:
                continue
            state.last_peak_ms[boundary_index] = peak_ms
            proposal_index = state.proposal_count
            state.proposal_count += 1
            evidence_id = (
                f"{self.run_id}:{slot_id}:scene-boundary:{proposal_index}:{boundary}:{peak_ms:.3f}"
            )
            prediction = BoundaryPrediction(
                stream_id=self.run_id,
                evidence_id=evidence_id,
                camera_role=camera_role,  # type: ignore[arg-type]
                local_track_id=-(proposal_index + 1),
                boundary=boundary,  # type: ignore[arg-type]
                evidence_timestamp_ms=peak_ms - DECISION_DELAY_MS,
                decision_timestamp_ms=timestamps[2],
            )
            self._evidence[evidence_id] = {
                "slot_id": slot_id,
                "camera_role": camera_role,
                "boundary": boundary,
                "direction": prediction.direction,
                "endpoint": prediction.endpoint,
                "crossing_probability": peak,
                "evidence_timestamp_ms": prediction.evidence_timestamp_ms,
                "decision_timestamp_ms": prediction.decision_timestamp_ms,
            }
            self.prediction_count += 1
            for event in self._settler.observe(prediction):
                if event.settlement == "paired":
                    self.paired_event_count += 1
                    emitted.append(event)
                else:
                    self._discard_event_evidence(event)
        return tuple(emitted)

    def predict_cardinality(
        self,
        *,
        start_ms: float,
        close_ms: float,
    ) -> SceneCardinalityResult | SceneTotalCardinalityResult | SceneHybridCardinalityResult | None:
        """Estimate completed episode counts without cross-camera identity.

        A small pre-roll is retained so the same five-tick activity crop used
        during synthetic qualification remains available when the production
        lifecycle begins on the first active track sample.
        """

        if self.cardinality is None:
            return None
        by_role = self.cardinality_frames(start_ms=start_ms, close_ms=close_ms)
        if by_role is None:
            return None
        return self.cardinality.predict(by_role)

    def cardinality_frames(
        self,
        *,
        start_ms: float,
        close_ms: float,
    ) -> dict[str, list[SceneCardinalityFrame]] | None:
        """Return the exact camera-local frame windows consumed by cardinality.

        This is intentionally read-only. Synthetic training uses it after replaying
        the real runtime so train and serve cannot drift in sampling or pre-roll.
        """

        if self.cardinality is None:
            return None
        pad_ms = (
            (CARDINALITY_ACTIVITY_PAD_TICKS + 1)
            * (1_000.0 / CARDINALITY_SAMPLE_HZ)
        )
        lower = float(start_ms) - pad_ms
        upper = float(close_ms)
        by_role: dict[str, list[SceneCardinalityFrame]] = {}
        for state in self._slots.values():
            if state.camera_role in by_role:
                # The qualified contract assumes one physical stream per role.
                return None
            selected = [
                SceneCardinalityFrame(
                    people=frame.people,
                    people_mask=frame.people_mask,
                    frame_meta=frame.frame_meta,
                )
                for frame in state.frame_history
                if lower - 1e-9 <= frame.timestamp_ms <= upper + 1e-9
            ]
            if selected:
                by_role[state.camera_role] = selected
        if set(by_role) != {"inside", "outside"}:
            return None
        return by_role

    def advance(self, timestamp_ms: float) -> tuple[SettledEvent, ...]:
        emitted: list[SettledEvent] = []
        for event in self._settler.advance(float(timestamp_ms)):
            if event.settlement == "paired":
                self.paired_event_count += 1
                emitted.append(event)
            else:
                self._discard_event_evidence(event)
        return tuple(emitted)

    def _discard_event_evidence(self, event: SettledEvent) -> None:
        for evidence_id in event.evidence_ids:
            self._evidence.pop(evidence_id, None)
        for evidence_id in event.corroborating_evidence_ids:
            self._evidence.pop(evidence_id, None)

    def pop_event_evidence(self, event: SettledEvent) -> list[dict[str, Any]]:
        evidence = [self._evidence.pop(evidence_id, None) for evidence_id in event.evidence_ids]
        for evidence_id in event.corroborating_evidence_ids:
            self._evidence.pop(evidence_id, None)
        return [item for item in evidence if item is not None]

    @property
    def pending_count(self) -> int:
        return self._settler.pending_count
