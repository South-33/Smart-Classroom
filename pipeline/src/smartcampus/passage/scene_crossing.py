"""Continuous anonymous two-camera Passage event detector.

This candidate treats Passage as causal event detection instead of lifecycle
episode classification. It consumes only the existing camera-local person
observations, pools each camera independently, combines the two camera roles,
and emits entry/exit pulses without cross-camera identity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ..types import PersonTrack
from .scene_boundary import scene_person_features


SAMPLE_HZ = 20.0
SAMPLE_PERIOD_MS = 1_000.0 / SAMPLE_HZ
SAMPLE_POLICY = "phase_locked_latest_only"
MAX_CAMERA_AGE_MS = 300.0
MAX_PEOPLE = 8
BASE_PERSON_DIM = 68
MOTION_HISTORY_MAX_STATES = 48
MOTION_HORIZONS_MS: tuple[float, ...] = (250.0, 750.0, 1_250.0)
MOTION_DIM = 7 + 6 * len(MOTION_HORIZONS_MS)
PERSON_DIM = BASE_PERSON_DIM + MOTION_DIM
MOTION_MAX_GAP_MS = 1_500.0
MAX_TRACK_STATES_PER_SLOT = 32
CAMERA_META_DIM = 4
CAMERA_EMBED_DIM = 64
PERSON_EMBED_DIM = 32
PERSON_SET_SLOTS = 4
JOINT_DIM = 96
DIRECTIONS = ("entry", "exit")
EVENT_LANES = ("primary", "overflow")
CAMERA_ROLES = ("inside", "outside")
DECISION_DELAY_MS = 700.0
EVENT_LANE_REUSE_MS = 600.0
PEAK_REFRACTORY_MS = 150.0
PEAK_PROMINENCE = 0.20
CHECKPOINT_VERSION = "scene-crossing-continuous-v44"
TEMPORAL_NORMALIZATION = "per_timestep_layernorm"
OUTPUT_CONTRACT = "directional_reusable_two_lane_binary_logits"
DECODER_POLICY = "independent_lane_sigmoid_local_peak_with_min_peak_prominence"
PERSON_POOLING = "sum_mean_max_plus_learned_set_slots"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CausalConvBlock(nn.Module):
    """Padding-independent causal temporal block with incremental parity."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.padding = 2 * self.dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, dilation=self.dilation)
        self.norm = nn.LayerNorm(channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = value
        value = F.pad(value, (self.padding, 0))
        value = self.conv(value)
        value = self.norm(value.transpose(1, 2)).transpose(1, 2)
        return F.relu(value + residual)


class AnonymousSetPool(nn.Module):
    """Permutation-invariant learned slots over camera-local person features."""

    def __init__(self, *, dim: int, slots: int) -> None:
        super().__init__()
        if dim < 1 or slots < 1:
            raise ValueError("anonymous set pool dimensions must be positive")
        self.dim = int(dim)
        self.slots = int(slots)
        self.queries = nn.Parameter(torch.empty(self.slots, self.dim))
        nn.init.normal_(self.queries, mean=0.0, std=self.dim ** -0.5)

    def forward(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
    ) -> torch.Tensor:
        masked = encoded * people_mask.unsqueeze(-1)
        scores = torch.einsum("...pd,sd->...ps", encoded, self.queries)
        scores = scores / math.sqrt(float(self.dim))
        scores = scores.masked_fill(~people_mask.unsqueeze(-1), -1e4)
        weights = torch.softmax(scores, dim=-2)
        slots = torch.einsum("...ps,...pd->...sd", weights, masked)
        any_people = people_mask.any(dim=-1, keepdim=True).unsqueeze(-1)
        return torch.where(any_people, slots, torch.zeros_like(slots))


@dataclass(slots=True)
class SceneCrossingStepState:
    block_inputs: tuple[deque[torch.Tensor], ...]


class SceneCrossingModel(nn.Module):
    """Joint anonymous two-camera causal crossing-event model."""

    DILATIONS = (1, 2, 4, 8, 16, 32)

    def __init__(self) -> None:
        super().__init__()
        self.person = nn.Sequential(
            nn.Linear(PERSON_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, PERSON_EMBED_DIM),
            nn.ReLU(),
        )
        self.person_set = AnonymousSetPool(
            dim=PERSON_EMBED_DIM,
            slots=PERSON_SET_SLOTS,
        )
        self.camera = nn.Sequential(
            nn.Linear(
                PERSON_EMBED_DIM * (3 + PERSON_SET_SLOTS) + CAMERA_META_DIM,
                CAMERA_EMBED_DIM,
            ),
            nn.ReLU(),
        )
        self.joint = nn.Sequential(
            nn.Linear(CAMERA_EMBED_DIM * len(CAMERA_ROLES), JOINT_DIM),
            nn.ReLU(),
        )
        self.temporal = nn.ModuleList(
            CausalConvBlock(JOINT_DIM, dilation) for dilation in self.DILATIONS
        )
        self.head = nn.Sequential(
            nn.Linear(JOINT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, len(DIRECTIONS) * len(EVENT_LANES)),
        )

    def _pool_frame(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
        maximum = torch.where(
            people_mask.any(dim=-1, keepdim=True),
            maximum,
            torch.zeros_like(maximum),
        )
        set_slots = self.person_set(encoded, people_mask).flatten(start_dim=-2)
        camera = self.camera(
            torch.cat((summed, mean, maximum, set_slots, camera_meta), dim=-1)
        )
        return self.joint(camera.flatten(start_dim=-2))

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        """Return causal primary/overflow entry/exit logits per timestep."""

        frame = self._pool_frame(self.person(people), people_mask, camera_meta)
        hidden = frame.transpose(1, 2)
        for block in self.temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        logits = self.head(hidden)
        return logits.reshape(*logits.shape[:-1], len(DIRECTIONS), len(EVENT_LANES))

    def new_step_state(self) -> SceneCrossingStepState:
        return SceneCrossingStepState(
            block_inputs=tuple(
                deque(maxlen=2 * block.dilation) for block in self.temporal
            ),
        )

    def forward_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingStepState,
    ) -> torch.Tensor:
        """Evaluate one timestep exactly without replaying the full history."""

        value = self._pool_frame(
            self.person(people).unsqueeze(0),
            people_mask.unsqueeze(0),
            camera_meta.unsqueeze(0),
        )[0]
        if len(state.block_inputs) != len(self.temporal):
            raise ValueError("scene crossing step state does not match model depth")
        for block, history in zip(self.temporal, state.block_inputs, strict=True):
            residual = value
            previous_one = history[-block.dilation] if len(history) >= block.dilation else None
            previous_two = (
                history[-2 * block.dilation]
                if len(history) >= 2 * block.dilation
                else None
            )
            weight = block.conv.weight
            bias = block.conv.bias
            current = F.linear(value, weight[:, :, 2], bias)
            if previous_one is not None:
                current = current + F.linear(previous_one, weight[:, :, 1], None)
            if previous_two is not None:
                current = current + F.linear(previous_two, weight[:, :, 0], None)
            history.append(value.detach())
            value = F.relu(block.norm(current) + residual)
        logits = self.head(value)
        return logits.reshape(len(DIRECTIONS), len(EVENT_LANES))


@dataclass(frozen=True, slots=True)
class SceneCrossingFrame:
    timestamp_ms: float
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor


@dataclass(slots=True)
class _LatestCamera:
    slot_id: str
    timestamp_ms: float
    people: torch.Tensor
    people_mask: torch.Tensor
    last_emitted_source_ms: float | None = None


@dataclass(frozen=True, slots=True)
class _TrackMotionState:
    timestamp_ms: float
    cx: float
    cy: float
    width: float
    height: float
    confidence: float


class SceneCrossingFeatureStream:
    """Exact bounded feature clock shared by training replay and production runtime."""

    def __init__(self) -> None:
        self._latest: dict[str, _LatestCamera] = {}
        self._next_sample_ms: float | None = None
        self._track_motion: dict[
            tuple[str, int], deque[_TrackMotionState]
        ] = {}

    @staticmethod
    def _box_state(
        track: PersonTrack,
        frame_size: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        frame_width = max(1.0, float(frame_size[0]))
        frame_height = max(1.0, float(frame_size[1]))
        x1, y1, x2, y2 = (float(value) for value in track.bbox)
        width = max(1.0, x2 - x1) / frame_width
        height = max(1.0, y2 - y1) / frame_height
        return (
            (x1 + x2) * 0.5 / frame_width,
            (y1 + y2) * 0.5 / frame_height,
            width,
            height,
        )

    @staticmethod
    def _signed_rate(value: float, scale: float) -> float:
        return max(-2.0, min(2.0, float(value) / float(scale)))

    def _motion_features(
        self,
        *,
        slot_id: str,
        timestamp_ms: float,
        track: PersonTrack,
        frame_size: tuple[int, int],
    ) -> tuple[list[float], _TrackMotionState]:
        key = (str(slot_id), int(track.track_id))
        history = self._track_motion.get(key)
        previous = history[-1] if history else None
        cx, cy, width, height = self._box_state(track, frame_size)
        now_ms = float(timestamp_ms)
        dt_ms = 0.0 if previous is None else max(0.0, now_ms - previous.timestamp_ms)
        usable = previous is not None and 1e-6 < dt_ms <= MOTION_MAX_GAP_MS

        def rates(reference: _TrackMotionState, elapsed_ms: float) -> tuple[float, ...]:
            dt_s = elapsed_ms / 1_000.0
            return (
                self._signed_rate((cx - reference.cx) / dt_s, 0.5),
                self._signed_rate((cy - reference.cy) / dt_s, 0.5),
                self._signed_rate(
                    math.log(max(width, 1e-6) / max(reference.width, 1e-6)) / dt_s,
                    2.0,
                ),
                self._signed_rate(
                    math.log(max(height, 1e-6) / max(reference.height, 1e-6)) / dt_s,
                    2.0,
                ),
            )

        if usable and previous is not None:
            dx, dy, dlog_width, dlog_height = rates(previous, dt_ms)
            confidence_delta = max(
                -1.0,
                min(1.0, float(track.confidence) - previous.confidence),
            )
        else:
            dx = dy = dlog_width = dlog_height = confidence_delta = 0.0
        features = [
            float(usable),
            min(2.0, dt_ms / 250.0) if previous is not None else 0.0,
            dx,
            dy,
            dlog_width,
            dlog_height,
            confidence_delta,
        ]
        if history:
            for horizon_ms in MOTION_HORIZONS_MS:
                reference = next(
                    (
                        state
                        for state in reversed(history)
                        if now_ms - state.timestamp_ms >= horizon_ms - 1e-9
                    ),
                    None,
                )
                horizon_dt_ms = (
                    0.0 if reference is None else max(0.0, now_ms - reference.timestamp_ms)
                )
                horizon_usable = (
                    reference is not None
                    and horizon_ms - 1e-9 <= horizon_dt_ms <= MOTION_MAX_GAP_MS
                )
                if horizon_usable and reference is not None:
                    horizon_rates = rates(reference, horizon_dt_ms)
                    features.extend(
                        [
                            1.0,
                            min(2.0, horizon_dt_ms / horizon_ms),
                            *horizon_rates,
                        ]
                    )
                else:
                    features.extend([0.0] * 6)
        else:
            features.extend([0.0] * (6 * len(MOTION_HORIZONS_MS)))
        state = _TrackMotionState(
            timestamp_ms=now_ms,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            confidence=float(track.confidence),
        )
        return features, state

    def _pack_people(
        self,
        *,
        slot_id: str,
        timestamp_ms: float,
        person_tracks: Sequence[PersonTrack],
        frame_size: tuple[int, int],
        tracker_lifecycle: Mapping[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(
                    max(0, track.bbox[2] - track.bbox[0])
                    * max(0, track.bbox[3] - track.bbox[1])
                ),
            ),
        )[:MAX_PEOPLE]
        people = torch.zeros((MAX_PEOPLE, PERSON_DIM), dtype=torch.float32)
        people_mask = torch.zeros(MAX_PEOPLE, dtype=torch.bool)
        motion_by_track: dict[int, list[float]] = {}
        for track in person_tracks:
            motion, state = self._motion_features(
                slot_id=slot_id,
                timestamp_ms=timestamp_ms,
                track=track,
                frame_size=frame_size,
            )
            motion_by_track[int(track.track_id)] = motion
            key = (str(slot_id), int(track.track_id))
            history = self._track_motion.get(key)
            if history is None:
                history = deque(maxlen=MOTION_HISTORY_MAX_STATES)
                self._track_motion[key] = history
            history.append(state)
        for index, track in enumerate(ranked):
            base = scene_person_features(track, frame_size)
            if len(base) != BASE_PERSON_DIM:
                raise RuntimeError(
                    f"scene person feature contract changed: {len(base)} != {BASE_PERSON_DIM}"
                )
            people[index] = torch.tensor(
                [*base, *motion_by_track[int(track.track_id)]],
                dtype=torch.float32,
            )
            people_mask[index] = True
        lifecycle = tracker_lifecycle if isinstance(tracker_lifecycle, Mapping) else {}
        known_ids: set[int] = set()
        for name in ("active_track_ids", "lost_track_ids"):
            values = lifecycle.get(name)
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                known_ids.update(int(value) for value in values)
        slot_keys = [key for key in self._track_motion if key[0] == str(slot_id)]
        if known_ids:
            for key in slot_keys:
                if key[1] not in known_ids:
                    self._track_motion.pop(key, None)
        else:
            for key in slot_keys:
                history = self._track_motion[key]
                if (
                    not history
                    or float(timestamp_ms) - history[-1].timestamp_ms > MOTION_MAX_GAP_MS
                ):
                    self._track_motion.pop(key, None)
        slot_keys = [key for key in self._track_motion if key[0] == str(slot_id)]
        if len(slot_keys) > MAX_TRACK_STATES_PER_SLOT:
            oldest = sorted(
                slot_keys,
                key=lambda key: self._track_motion[key][-1].timestamp_ms,
            )[: len(slot_keys) - MAX_TRACK_STATES_PER_SLOT]
            for key in oldest:
                self._track_motion.pop(key, None)
        return people, people_mask

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any] | None = None,
    ) -> None:
        if camera_role not in CAMERA_ROLES:
            raise ValueError(f"unsupported scene crossing camera role: {camera_role!r}")
        existing = self._latest.get(camera_role)
        if existing is not None and existing.slot_id != slot_id:
            raise ValueError(f"scene crossing role {camera_role!r} changed slots")
        people, people_mask = self._pack_people(
            slot_id=slot_id,
            timestamp_ms=timestamp_ms,
            person_tracks=person_tracks,
            frame_size=frame_size,
            tracker_lifecycle=tracker_lifecycle,
        )
        last_emitted = None if existing is None else existing.last_emitted_source_ms
        self._latest[camera_role] = _LatestCamera(
            slot_id=str(slot_id),
            timestamp_ms=float(timestamp_ms),
            people=people,
            people_mask=people_mask,
            last_emitted_source_ms=last_emitted,
        )

    def advance(self, timestamp_ms: float) -> SceneCrossingFrame | None:
        now_ms = float(timestamp_ms)
        if self._next_sample_ms is None:
            self._next_sample_ms = now_ms
        if now_ms + 1e-9 < self._next_sample_ms:
            return None
        # Preserve the requested sample phase instead of scheduling from the
        # arrival that happened to satisfy it. At 30 FPS, ``now + period``
        # silently turns a 20 Hz clock into about 15 Hz. Skip missed periods
        # after gaps rather than replaying them, so runtime remains latest-only
        # and bounded.
        lateness_ms = max(0.0, now_ms - self._next_sample_ms)
        elapsed_periods = int(math.floor(lateness_ms / SAMPLE_PERIOD_MS + 1e-9)) + 1
        self._next_sample_ms += elapsed_periods * SAMPLE_PERIOD_MS
        people = torch.zeros(
            (len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM), dtype=torch.float32
        )
        people_mask = torch.zeros(
            (len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool
        )
        camera_meta = torch.zeros(
            (len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
        )
        for role_index, role in enumerate(CAMERA_ROLES):
            latest = self._latest.get(role)
            if latest is None:
                camera_meta[role_index, 2] = 2.0
                continue
            age_ms = max(0.0, now_ms - latest.timestamp_ms)
            available = age_ms <= MAX_CAMERA_AGE_MS + 1e-9
            fresh = (
                available
                and (
                    latest.last_emitted_source_ms is None
                    or latest.timestamp_ms > latest.last_emitted_source_ms + 1e-9
                )
            )
            if available:
                people[role_index] = latest.people
                people_mask[role_index] = latest.people_mask
            camera_meta[role_index] = torch.tensor(
                [
                    float(available),
                    float(fresh),
                    min(2.0, age_ms / MAX_CAMERA_AGE_MS),
                    float(latest.people_mask.sum().item()) / float(MAX_PEOPLE)
                    if available
                    else 0.0,
                ],
                dtype=torch.float32,
            )
            if available:
                latest.last_emitted_source_ms = latest.timestamp_ms
        return SceneCrossingFrame(
            timestamp_ms=now_ms,
            people=people,
            people_mask=people_mask,
            camera_meta=camera_meta,
        )


@dataclass(frozen=True, slots=True)
class DecodedCrossing:
    direction: str
    evidence_timestamp_ms: float
    decision_timestamp_ms: float
    confidence: float


class SceneCrossingDecoder:
    def __init__(
        self,
        threshold: float | tuple[float, float],
        *,
        peak_prominence: float = PEAK_PROMINENCE,
    ) -> None:
        self.threshold = threshold
        self.peak_prominence = float(peak_prominence)
        self.probabilities: deque[tuple[float, torch.Tensor]] = deque(maxlen=3)
        self.last_peak_ms = [-float("inf")] * len(DIRECTIONS)
        self.last_peak_score: list[float | None] = [None] * len(DIRECTIONS)
        self.valley_score = [float("inf")] * len(DIRECTIONS)

    def observe(
        self,
        timestamp_ms: float,
        event_logits: torch.Tensor,
    ) -> tuple[DecodedCrossing, ...]:
        probabilities = torch.sigmoid(event_logits.detach().cpu())
        self.probabilities.append((float(timestamp_ms), probabilities))
        if len(self.probabilities) < 3:
            return ()
        left, middle, right = self.probabilities
        output: list[DecodedCrossing] = []
        for direction_index, direction in enumerate(DIRECTIONS):
            threshold = (
                float(self.threshold)
                if isinstance(self.threshold, (int, float))
                else float(self.threshold[direction_index])
            )
            right_score = float(right[1][direction_index].item())
            left_score = float(left[1][direction_index].item())
            peak_score = float(middle[1][direction_index].item())
            local_peak = (
                peak_score >= threshold
                and peak_score >= left_score
                and peak_score > right_score
            )
            accepted = False
            last_score = self.last_peak_score[direction_index]
            if local_peak:
                enough_time = (
                    float(middle[0]) - self.last_peak_ms[direction_index]
                    >= PEAK_REFRACTORY_MS - 1e-9
                )
                enough_prominence = (
                    last_score is None
                    or self.valley_score[direction_index]
                    <= min(last_score, peak_score) - self.peak_prominence + 1e-12
                )
                if enough_time and enough_prominence:
                    output.append(
                        DecodedCrossing(
                            direction=direction,
                            evidence_timestamp_ms=float(middle[0]) - DECISION_DELAY_MS,
                            decision_timestamp_ms=float(right[0]),
                            confidence=peak_score,
                        )
                    )
                    self.last_peak_ms[direction_index] = float(middle[0])
                    self.last_peak_score[direction_index] = peak_score
                    self.valley_score[direction_index] = float("inf")
                    accepted = True
            if not accepted and last_score is not None:
                self.valley_score[direction_index] = min(
                    self.valley_score[direction_index],
                    peak_score,
                )
        return tuple(output)


def load_scene_crossing_checkpoint(
    path: str | Path,
) -> tuple[SceneCrossingModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene crossing checkpoint must be a mapping")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene crossing checkpoint is missing architecture metadata")
    expected = {
        "camera_roles": list(CAMERA_ROLES),
        "base_person_dim": BASE_PERSON_DIM,
        "motion_dim": MOTION_DIM,
        "motion_horizons_ms": list(MOTION_HORIZONS_MS),
        "motion_history_max_states": MOTION_HISTORY_MAX_STATES,
        "person_dim": PERSON_DIM,
        "person_embed_dim": PERSON_EMBED_DIM,
        "person_set_slots": PERSON_SET_SLOTS,
        "person_pooling": PERSON_POOLING,
        "event_lanes": list(EVENT_LANES),
        "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
        "max_people": MAX_PEOPLE,
        "camera_meta_dim": CAMERA_META_DIM,
        "sample_hz": SAMPLE_HZ,
        "sample_policy": SAMPLE_POLICY,
        "max_camera_age_ms": MAX_CAMERA_AGE_MS,
        "decision_delay_ms": DECISION_DELAY_MS,
        "output_contract": OUTPUT_CONTRACT,
        "temporal_normalization": TEMPORAL_NORMALIZATION,
        "decoder_policy": DECODER_POLICY,
        "motion_max_gap_ms": MOTION_MAX_GAP_MS,
        "max_track_states_per_slot": MAX_TRACK_STATES_PER_SLOT,
        "peak_refractory_ms": PEAK_REFRACTORY_MS,
        "dilations": list(SceneCrossingModel.DILATIONS),
    }
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    peak_prominence = architecture.get("peak_prominence")
    if (
        not isinstance(peak_prominence, (int, float))
        or not math.isfinite(float(peak_prominence))
        or not 0.0 <= float(peak_prominence) < 1.0
    ):
        mismatches["peak_prominence"] = {
            "expected": "finite 0..1",
            "actual": peak_prominence,
        }
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        mismatches["checkpoint_version"] = {
            "expected": CHECKPOINT_VERSION,
            "actual": payload.get("checkpoint_version"),
        }
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        mismatches["training.data_policy"] = {
            "expected": "synthetic_only",
            "actual": None if not isinstance(training, Mapping) else training.get("data_policy"),
        }
    thresholds_value = payload.get("thresholds")
    thresholds: tuple[tuple[float, ...], ...] | None = None
    if isinstance(thresholds_value, Sequence) and not isinstance(
        thresholds_value, (str, bytes)
    ):
        rows = []
        for row in thresholds_value:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                rows = []
                break
            rows.append(tuple(row))
        if len(rows) == len(EVENT_LANES):
            thresholds = tuple(rows)
    if (
        thresholds is None
        or any(len(row) != len(DIRECTIONS) for row in thresholds)
        or any(
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 < float(value) < 1.0
            for row in thresholds
            for value in row
        )
    ):
        mismatches["thresholds"] = {
            "expected": (
                f"{len(EVENT_LANES)}x{len(DIRECTIONS)} finite values in 0..1"
            ),
            "actual": thresholds_value,
        }
    if mismatches:
        raise ValueError(f"scene crossing checkpoint contract mismatch: {mismatches}")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("scene crossing checkpoint is missing state_dict")
    model = SceneCrossingModel()
    model.load_state_dict(state_dict)
    model.eval()
    metadata = dict(payload)
    metadata["architecture"] = dict(architecture)
    metadata["training"] = dict(training)
    assert thresholds is not None
    metadata["thresholds"] = [
        [float(value) for value in row] for row in thresholds
    ]
    return model, metadata, _sha256(target)


class SceneCrossingRuntime:
    """Bounded continuous runtime for one anonymous two-camera event model."""

    settle_ms = 0.0

    def __init__(self, *, checkpoint_path: str | Path, run_id: str) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.model, self.metadata, self.model_sha256 = load_scene_crossing_checkpoint(
            self.checkpoint_path
        )
        self.run_id = str(run_id)
        self.thresholds = tuple(
            tuple(float(value) for value in row)
            for row in self.metadata["thresholds"]
        )
        self.peak_prominence = float(self.metadata["architecture"]["peak_prominence"])
        self.features = SceneCrossingFeatureStream()
        self.model_state = self.model.new_step_state()
        self.decoders = tuple(
            SceneCrossingDecoder(
                thresholds,
                peak_prominence=self.peak_prominence,
            )
            for thresholds in self.thresholds
        )
        self._events: deque[dict[str, Any]] = deque(maxlen=256)
        self._event_count = 0
        self.inference_count = 0
        self.inference_seconds = 0.0
        self.sample_count = 0
        self._latest_scores: dict[str, Any] | None = None

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        del frame_index
        self.features.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )

    @torch.inference_mode()
    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(float(timestamp_ms))
        if frame is None:
            return
        self.sample_count += 1
        started = time.perf_counter()
        event_logits = self.model.forward_step(
            frame.people,
            frame.people_mask,
            frame.camera_meta,
            self.model_state,
        )
        self.inference_seconds += time.perf_counter() - started
        self.inference_count += 1
        event_probabilities = torch.sigmoid(event_logits.detach().cpu())
        self._latest_scores = {
            "timestamp_ms": round(float(frame.timestamp_ms), 3),
            "entry_probability": round(float(event_probabilities[0, 0].item()), 6),
            "exit_probability": round(float(event_probabilities[1, 0].item()), 6),
            "entry_overflow_probability": round(
                float(event_probabilities[0, 1].item()), 6
            ),
            "exit_overflow_probability": round(
                float(event_probabilities[1, 1].item()), 6
            ),
            "inside_people": int(frame.people_mask[0].sum().item()),
            "outside_people": int(frame.people_mask[1].sum().item()),
            "inside_available": bool(frame.camera_meta[0, 0].item()),
            "outside_available": bool(frame.camera_meta[1, 0].item()),
        }
        for lane_index, decoder in enumerate(self.decoders):
            for decoded in decoder.observe(
                frame.timestamp_ms,
                event_logits[:, lane_index],
            ):
                payload = {
                    "event_id": f"passage:{self.run_id}:{self._event_count}",
                    "revision": 1,
                    "direction": decoded.direction,
                    "status": "confirmed",
                    "timestamp_ms": round(decoded.evidence_timestamp_ms, 3),
                    "emitted_at_ms": round(decoded.decision_timestamp_ms, 3),
                    "identity_label": None,
                    "confidence": round(decoded.confidence, 6),
                    "reason": "joint_scene_crossing",
                    "settlement": "joint_scene",
                    "corroborating_evidence_ids": [],
                    "source": None,
                    "arrival": None,
                    "evidence_ids": [
                        f"{self.run_id}:joint-scene:{EVENT_LANES[lane_index]}:"
                        f"{self._event_count}:0"
                    ],
                }
                self._events.append(payload)
                self._event_count += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": "scene_crossing",
            "model_sha256": self.model_sha256,
            "thresholds": [list(row) for row in self.thresholds],
            "peak_prominence": self.peak_prominence,
            "events": list(self._events),
            "event_history_total": self._event_count,
            "inference_total": self.inference_count,
            "inference_seconds": self.inference_seconds,
            "sample_total": self.sample_count,
            "active_track_buffers": 0,
            "pending_boundary_evidence": 0,
            "latest_scores": self._latest_scores,
        }
