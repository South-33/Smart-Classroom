"""Continuous anonymous two-camera Passage event detector.

This candidate treats Passage as causal event detection instead of lifecycle
episode classification. It consumes only the existing camera-local person
observations, pools each camera independently, combines the two camera roles,
and emits entry/exit pulses without cross-camera identity.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass
import hashlib
import math
from operator import attrgetter
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.runtime.types import PersonTrack
from pipeline.passage.features import scene_people_features


SAMPLE_HZ = 20.0
SAMPLE_PERIOD_MS = 1_000.0 / SAMPLE_HZ
TEMPORAL_DILATIONS = (1, 2, 4, 8, 16, 32)
TEMPORAL_RECEPTIVE_SPAN_MS = 2.0 * sum(TEMPORAL_DILATIONS) * SAMPLE_PERIOD_MS
SAMPLE_POLICY = "phase_locked_latest_only"
MAX_CAMERA_AGE_MS = 300.0
MAX_PEOPLE = 8
BASE_PERSON_DIM = 68
MOTION_HISTORY_MAX_STATES = 48
MOTION_HORIZONS_MS: tuple[float, ...] = (250.0, 750.0, 1_250.0)
MOTION_DIM = 7 + 6 * len(MOTION_HORIZONS_MS)
PERSON_DIM = BASE_PERSON_DIM + MOTION_DIM
MOTION_MAX_GAP_MS = 1_500.0
_MOTION_TIMESTAMP = attrgetter("timestamp_ms")
MAX_TRACK_STATES_PER_SLOT = 32
LOST_TRACKLET_MAX_AGE_MS = MOTION_MAX_GAP_MS
RETIRED_TRACKLET_MAX_AGE_MS = 2_500.0
# Keep historical SFSORT architecture IDs for frozen checkpoint compatibility.
V46_LOST_TRACKLET_POLICY = "recent_lost_sfsort_tokens_motion_marker"
LOST_TRACKLET_POLICY = V46_LOST_TRACKLET_POLICY
RETIRED_MEMORY_TRACKLET_POLICY = "recent_lost_and_retired_sfsort_tokens_motion_markers"
RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY = "exit_only_entry_masks_retired"
CAMERA_META_DIM = 4
CAMERA_EMBED_DIM = 64
PERSON_EMBED_DIM = 32
PERSON_SET_SLOTS = 4
JOINT_DIM = 96
DIRECTIONS = ("entry", "exit")
EVENT_LANES = ("primary", "overflow")
CAMERA_ROLES = ("inside", "outside")
DECISION_DELAY_MS = 700.0
EVENT_SUPPORT_MAX_DELAY_MS = 3_000.0
EVENT_SUPPORT_LOOKBACK_MS = TEMPORAL_RECEPTIVE_SPAN_MS
EVENT_SUPPORT_ROLE_SLACK_MS = 300.0
EVENT_SUPPORT_ROLE_QUANTIZATION_MS = SAMPLE_PERIOD_MS
EVENT_SUPPORT_EXTENDED_SOURCE_STABILITY_MS = EVENT_SUPPORT_MAX_DELAY_MS
EVENT_SUPPORT_COUNTERFLOW_PAIR_MAX_GAP_MS = EVENT_SUPPORT_ROLE_SLACK_MS
EVENT_SUPPORT_ENDPOINT_MAX_AGE_MS = MAX_CAMERA_AGE_MS + SAMPLE_PERIOD_MS
EVENT_SUPPORT_ENTRY_SOURCE_MAX_ABS_NORMALIZED_VX = 1.5
# Allow causal receptive-span lag (6.3s) while keeping settlement bounded.
EVENT_SUPPORT_POLICY = (
    "directional_count_edges_entry_source_motion_qualified_plus_balanced_counterflow"
)
EVENT_LANE_REUSE_MS = 600.0
PEAK_REFRACTORY_MS = 150.0
PEAK_PROMINENCE = 0.20
LEGACY_CHECKPOINT_VERSION = "scene-crossing-continuous-v44"
V46_CHECKPOINT_VERSION = "scene-crossing-continuous-v46"
RETIRED_MEMORY_CHECKPOINT_VERSION = "scene-crossing-continuous-v56"
HISTORY_SET_CHECKPOINT_VERSION = "scene-crossing-continuous-v57"
HANDOFF_FIFO_CHECKPOINT_VERSION = "scene-crossing-continuous-v58"
HANDOFF_AMBIGUITY_CHECKPOINT_VERSION = "scene-crossing-continuous-v59"
PHYSICAL_TIME_CHECKPOINT_VERSION = "scene-crossing-continuous-v60"
PHYSICAL_TIME_TEMPORAL_INDEXING = "physical_time_linear_v1"
CHECKPOINT_VERSION = V46_CHECKPOINT_VERSION
TEMPORAL_NORMALIZATION = "per_timestep_layernorm"
OUTPUT_CONTRACT = "directional_reusable_two_lane_binary_logits"
DECODER_POLICY = "independent_lane_sigmoid_local_peak_with_min_peak_prominence"
PERSON_POOLING = "sum_mean_max_plus_learned_set_slots"
HISTORY_SET_POLICY = "anonymous_camera_local_fixed_lag_set_slots"
LIFECYCLE_EVENT_KINDS = ("birth", "loss")
LIFECYCLE_EVENT_FEATURE_NAMES = (
    "count",
    "confidence",
    "association_cost",
    "association_margin",
    "normalized_vx_750",
    "vh_750",
)
LIFECYCLE_EVENT_FEATURES_PER_BUCKET = len(LIFECYCLE_EVENT_FEATURE_NAMES)
LIFECYCLE_EVENT_DIM = (
    len(CAMERA_ROLES) * len(LIFECYCLE_EVENT_KINDS) * LIFECYCLE_EVENT_FEATURES_PER_BUCKET
)
HANDOFF_LIFECYCLE_EVENT_FEATURE_NAMES = (
    *LIFECYCLE_EVENT_FEATURE_NAMES,
    "cx",
    "cy",
    "height",
    "observed_span_1500",
)
HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET = len(
    HANDOFF_LIFECYCLE_EVENT_FEATURE_NAMES
)
HANDOFF_LIFECYCLE_EVENT_DIM = (
    len(CAMERA_ROLES)
    * len(LIFECYCLE_EVENT_KINDS)
    * HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET
)
HANDOFF_LIFECYCLE_GEOMETRY_POLICY = "anonymous_endpoint_mean_geometry_v1"
HANDOFF_FIFO_POLICY = "inside_loss_outside_birth_age_fifo_oldest_first_v1"
HANDOFF_AMBIGUITY_GATE_POLICY = (
    "partial_consumption_original_source_batch_fraction_v1"
)
HANDOFF_TRANSITION_MAX_AGE_MS = 3_000.0
HANDOFF_OBSERVED_SPAN_NORMALIZER_MS = 1_500.0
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
    kernel: Any = None
    empty_kernel: Any = None
    adapter_block_inputs: tuple[deque[torch.Tensor], ...] = ()
    timed_block_inputs: tuple[deque[tuple[float, torch.Tensor]], ...] = ()
    direction_state: tuple[torch.Tensor, torch.Tensor] | None = None


class _SceneCrossingStepKernel(nn.Module):
    """Frozen tensor graph for the same learned pooling and causal taps."""

    def __init__(self, model: SceneCrossingModel) -> None:
        super().__init__()
        self.model = model
        self.weights = nn.ParameterList([
            nn.Parameter(
                block.conv.weight.detach().permute(0, 2, 1).flatten(1).contiguous(),
                requires_grad=False,
            )
            for block in model.temporal
        ])

    def forward(self, people, people_mask, camera_meta, taps):
        value = self.model._pool_frame(
            self.model.person(people).unsqueeze(0),
            people_mask.unsqueeze(0), camera_meta.unsqueeze(0),
        )[0]
        inputs = []
        for index, (block, weight) in enumerate(zip(self.model.temporal, self.weights)):
            inputs.append(value)
            current = F.linear(
                torch.cat((taps[index, 0], taps[index, 1], value)),
                weight, block.conv.bias,
            )
            value = F.relu(block.norm(current) + value)
        return value, torch.stack(inputs)


class _SceneCrossingEmptyStepKernel(nn.Module):
    """Evaluate one no-person step without person/set-pool work.

    When ``people_mask`` is empty, summed/mean/max/set person features are all
    exact zeros.  This kernel starts at that proven boundary and keeps the
    camera, temporal and head math identical to the full step kernel.
    """

    def __init__(self, model: "SceneCrossingModel") -> None:
        super().__init__()
        self.camera = model.camera
        self.joint = model.joint
        self.temporal = model.temporal
        self.head = model.head
        self.weights = nn.ParameterList([
            nn.Parameter(
                block.conv.weight.detach().permute(0, 2, 1).flatten(1).contiguous(),
                requires_grad=False,
            )
            for block in model.temporal
        ])
        reference = model.camera[0].weight
        self.register_buffer(
            "empty_person_summary",
            reference.new_zeros(
                (
                    1,
                    len(CAMERA_ROLES),
                    PERSON_EMBED_DIM * (3 + PERSON_SET_SLOTS),
                )
            ),
        )

    def forward(self, camera_meta, taps):
        camera = self.camera(
            torch.cat(
                (self.empty_person_summary, camera_meta.unsqueeze(0)),
                dim=-1,
            )
        )
        value = self.joint(camera.flatten(start_dim=-2))[0]
        inputs = []
        for index, (block, weight) in enumerate(zip(self.temporal, self.weights)):
            inputs.append(value)
            current = F.linear(
                torch.cat((taps[index, 0], taps[index, 1], value)),
                weight,
                block.conv.bias,
            )
            value = F.relu(block.norm(current) + value)
        return value, torch.stack(inputs)


class SceneCrossingModel(nn.Module):
    """Joint anonymous two-camera causal crossing-event model."""

    DILATIONS = TEMPORAL_DILATIONS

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
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return causal primary/overflow entry/exit logits per timestep."""

        del lifecycle_events
        hidden = self._forward_hidden(people, people_mask, camera_meta)
        logits = self.head(hidden)
        return logits.reshape(*logits.shape[:-1], len(DIRECTIONS), len(EVENT_LANES))

    def _forward_hidden(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        """Return the final causal hidden state before the event readout."""

        frame = self._pool_frame(self.person(people), people_mask, camera_meta)
        hidden = frame.transpose(1, 2)
        for block in self.temporal:
            hidden = block(hidden)
        return hidden.transpose(1, 2)

    def new_step_state(self) -> SceneCrossingStepState:
        reference = self.person[0].weight
        with torch.inference_mode():
            kernel = torch.jit.freeze(torch.jit.trace(
                _SceneCrossingStepKernel(self).eval(),
                (
                    reference.new_zeros((len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM)),
                    torch.zeros((len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool, device=reference.device),
                    reference.new_zeros((len(CAMERA_ROLES), CAMERA_META_DIM)),
                    reference.new_zeros((len(self.temporal), 2, JOINT_DIM)),
                ),
                check_trace=False,
            ))
        return SceneCrossingStepState(
            block_inputs=tuple(
                deque(maxlen=2 * block.dilation) for block in self.temporal
            ),
            kernel=kernel,
        )

    def forward_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingStepState,
        lifecycle_events: torch.Tensor | None = None,
        *,
        timestamp_ms: float | None = None,
    ) -> torch.Tensor:
        """Evaluate one timestep exactly without replaying the full history."""

        del lifecycle_events
        value = self._forward_hidden_step(
            people,
            people_mask,
            camera_meta,
            state,
            timestamp_ms=timestamp_ms,
        )
        logits = self.head(value)
        return logits.reshape(len(DIRECTIONS), len(EVENT_LANES))

    def _forward_hidden_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingStepState,
        *,
        timestamp_ms: float | None = None,
    ) -> torch.Tensor:
        """Return one final causal hidden state with exact incremental parity."""

        del timestamp_ms

        if len(state.block_inputs) != len(self.temporal):
            raise ValueError("scene crossing step state does not match model depth")
        zero = people.new_zeros(JOINT_DIM)
        taps = []
        for block, history in zip(self.temporal, state.block_inputs, strict=True):
            taps.extend((
                history[-2 * block.dilation]
                if len(history) >= 2 * block.dilation
                else zero,
                history[-block.dilation] if len(history) >= block.dilation else zero,
            ))
        value, inputs = state.kernel(
            people, people_mask, camera_meta,
            torch.stack(taps).reshape(len(self.temporal), 2, JOINT_DIM),
        )
        for history, layer_input in zip(state.block_inputs, inputs.unbind(), strict=True):
            history.append(layer_input.detach())
        return value


class _SceneCrossingDirectionalStepKernel(nn.Module):
    """Advance both functions and their causal rings in one compiled call."""

    def __init__(self, model: SceneCrossingDirectionalModel) -> None:
        super().__init__()
        self.entry = _SceneCrossingStepKernel(model)
        self.exit = _SceneCrossingStepKernel(model.exit_expert)
        self.entry_excludes_retired_tracklets = bool(
            model.entry_excludes_retired_tracklets
        )
        self.history_size = 2 * max(model.DILATIONS)
        self.register_buffer("layers", torch.arange(len(model.DILATIONS)).unsqueeze(-1))
        self.register_buffer("delays", torch.tensor([(2 * d, d) for d in model.DILATIONS]))

    def forward(self, people, people_mask, camera_meta, history, index):
        taps = history[:, self.layers, (index - self.delays) % self.history_size, :]
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., BASE_PERSON_DIM] != -2.0)
        entry, entry_inputs = self.entry(people, entry_mask, camera_meta, taps[0])
        exit, exit_inputs = self.exit(people, people_mask, camera_meta, taps[1])
        logits = torch.stack((
            self.entry.model.head(entry).reshape(len(DIRECTIONS), len(EVENT_LANES))[0],
            self.exit.model.head(exit).reshape(len(DIRECTIONS), len(EVENT_LANES))[1],
        ))
        history[:, :, index, :] = torch.stack((entry_inputs, exit_inputs))
        return logits, history, (index + 1) % self.history_size


class _SceneCrossingDirectionalEmptyStepKernel(nn.Module):
    """Advance the installed directional model for an exact empty token set."""

    def __init__(self, model: "SceneCrossingDirectionalModel") -> None:
        super().__init__()
        self.entry = _SceneCrossingEmptyStepKernel(model)
        self.exit = _SceneCrossingEmptyStepKernel(model.exit_expert)
        self.history_size = 2 * max(model.DILATIONS)
        self.register_buffer(
            "layers", torch.arange(len(model.DILATIONS)).unsqueeze(-1)
        )
        self.register_buffer(
            "delays", torch.tensor([(2 * d, d) for d in model.DILATIONS])
        )

    def forward(self, camera_meta, history, index):
        taps = history[:, self.layers, (index - self.delays) % self.history_size, :]
        entry, entry_inputs = self.entry(camera_meta, taps[0])
        exit, exit_inputs = self.exit(camera_meta, taps[1])
        logits = torch.stack((
            self.entry.head(entry).reshape(len(DIRECTIONS), len(EVENT_LANES))[0],
            self.exit.head(exit).reshape(len(DIRECTIONS), len(EVENT_LANES))[1],
        ))
        history[:, :, index, :] = torch.stack((entry_inputs, exit_inputs))
        return logits, history, (index + 1) % self.history_size


class SceneCrossingDirectionalModel(SceneCrossingModel):
    """Keep independently learned entry and exit functions in one runtime.

    Both branches see the same paired-camera features and keep bounded causal
    state. Their logits feed the existing single decoder and settlement owner.
    """

    def __init__(self) -> None:
        super().__init__()
        self.exit_expert = SceneCrossingModel()
        self.entry_excludes_retired_tracklets = False

    def forward(
        self, people: torch.Tensor, people_mask: torch.Tensor,
        camera_meta: torch.Tensor, lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., BASE_PERSON_DIM] != -2.0)
        entry = super().forward(people, entry_mask, camera_meta, lifecycle_events)
        exit = self.exit_expert(people, people_mask, camera_meta, lifecycle_events)
        return torch.stack((entry[..., 0, :], exit[..., 1, :]), dim=-2)

    def new_step_state(self) -> SceneCrossingStepState:
        reference = self.person[0].weight
        history = reference.new_zeros((2, len(self.temporal), 2 * max(self.DILATIONS), JOINT_DIM))
        index = torch.zeros((), dtype=torch.long, device=reference.device)
        with torch.inference_mode():
            camera_meta = reference.new_zeros((len(CAMERA_ROLES), CAMERA_META_DIM))
            kernel = torch.jit.freeze(torch.jit.trace(
                _SceneCrossingDirectionalStepKernel(self).eval(),
                (
                    reference.new_zeros((len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM)),
                    torch.zeros((len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool, device=reference.device),
                    camera_meta,
                    history.clone(), index.clone(),
                ),
                check_trace=False,
            ))
            empty_kernel = torch.jit.freeze(torch.jit.trace(
                _SceneCrossingDirectionalEmptyStepKernel(self).eval(),
                (camera_meta, history.clone(), index.clone()),
                check_trace=False,
            ))
            kernel = torch.jit.optimize_for_inference(kernel)
            empty_kernel = torch.jit.optimize_for_inference(empty_kernel)
        return SceneCrossingStepState(
            block_inputs=(),
            kernel=kernel,
            empty_kernel=empty_kernel,
            direction_state=(history, index),
        )

    def forward_step(
        self, people: torch.Tensor, people_mask: torch.Tensor,
        camera_meta: torch.Tensor, state: SceneCrossingStepState,
        lifecycle_events: torch.Tensor | None = None, *,
        timestamp_ms: float | None = None,
    ) -> torch.Tensor:
        del lifecycle_events, timestamp_ms
        if state.direction_state is None:
            raise ValueError("directional scene model requires entry and exit state")
        if state.empty_kernel is not None and not bool(people_mask.any()):
            logits, history, index = state.empty_kernel(
                camera_meta, *state.direction_state
            )
        else:
            logits, history, index = state.kernel(
                people, people_mask, camera_meta, *state.direction_state
            )
        state.direction_state = (history, index)
        return logits


def _physical_time_sample_batch(
    hidden: torch.Tensor,
    timestamps_ms: torch.Tensor,
    lag_ms: float,
) -> torch.Tensor:
    """Causally sample ``hidden`` (B, T, C) at ``timestamps_ms - lag_ms`` via linear interpolation."""

    batch, steps, _ = hidden.shape
    target = timestamps_ms - float(lag_ms)
    valid = target >= timestamps_ms[:, :1] - 1e-6
    hi = torch.searchsorted(timestamps_ms, target, right=False).clamp(0, steps - 1)
    lo = (hi - 1).clamp(min=0)
    t_lo = timestamps_ms.gather(1, lo)
    t_hi = timestamps_ms.gather(1, hi)
    denom = (t_hi - t_lo).clamp(min=1e-6)
    alpha = torch.where(
        hi == lo,
        torch.zeros_like(denom),
        ((target - t_lo) / denom).clamp(0.0, 1.0),
    )
    batch_idx = torch.arange(batch, device=hidden.device).unsqueeze(1)
    x_lo = hidden[batch_idx, lo]
    x_hi = hidden[batch_idx, hi]
    out = (1.0 - alpha).unsqueeze(-1) * x_lo + alpha.unsqueeze(-1) * x_hi
    return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))


def _physical_time_sample_step(
    history: deque[tuple[float, torch.Tensor]],
    now_ms: float,
    current: torch.Tensor,
    lag_ms: float,
    zero: torch.Tensor,
) -> torch.Tensor:
    """Exact streaming equivalent of ``_physical_time_sample_batch`` for one timestep."""

    if not history:
        return zero
    target = now_ms - float(lag_ms)
    if target < history[0][0] - 1e-6:
        return zero
    if target >= history[-1][0]:
        t_lo, x_lo = history[-1]
        if now_ms <= t_lo + 1e-6:
            return x_lo
        alpha = max(0.0, min(1.0, (target - t_lo) / (now_ms - t_lo)))
        return (1.0 - alpha) * x_lo + alpha * current
    lo_i, hi_i = 0, len(history) - 1
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        if history[mid][0] < target:
            lo_i = mid + 1
        else:
            hi_i = mid
    hi = lo_i
    lo = max(0, hi - 1)
    t_lo, x_lo = history[lo]
    t_hi, x_hi = history[hi]
    if hi == lo or t_hi <= t_lo + 1e-6:
        return x_hi
    alpha = max(0.0, min(1.0, (target - t_lo) / (t_hi - t_lo)))
    return (1.0 - alpha) * x_lo + alpha * x_hi


class _SceneCrossingPhysicalTimeStepKernel(nn.Module):
    """Compiled two-branch step kernel for pre-interpolated physical-time taps."""

    def __init__(self, model: "SceneCrossingPhysicalTimeDirectionalModel") -> None:
        super().__init__()
        self.entry_model = model
        self.exit_model = model.exit_expert
        self.entry_weights = nn.ParameterList([
            nn.Parameter(
                block.conv.weight.detach().permute(0, 2, 1).flatten(1).contiguous(),
                requires_grad=False,
            )
            for block in model.temporal
        ])
        self.exit_weights = nn.ParameterList([
            nn.Parameter(
                block.conv.weight.detach().permute(0, 2, 1).flatten(1).contiguous(),
                requires_grad=False,
            )
            for block in model.exit_expert.temporal
        ])
        self.entry_excludes_retired_tracklets = bool(
            model.entry_excludes_retired_tracklets
        )

    def _run_branch(self, branch: SceneCrossingModel, weights: nn.ParameterList, people, people_mask, camera_meta, taps, a0_mid):
        value = branch._pool_frame(
            branch.person(people).unsqueeze(0),
            people_mask.unsqueeze(0),
            camera_meta.unsqueeze(0),
        )[0]
        inputs = []
        for index, (block, weight) in enumerate(zip(branch.temporal, weights)):
            inputs.append(value)
            mid_tap = (1.0 - a0_mid) * taps[index, 1] + a0_mid * value if index == 0 else taps[index, 1]
            current = F.linear(
                torch.cat((taps[index, 0], mid_tap, value)),
                weight,
                block.conv.bias,
            )
            value = F.relu(block.norm(current) + value)
        return value, torch.stack(inputs)

    def forward(self, people, people_mask, camera_meta, taps, a0_mid):
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., BASE_PERSON_DIM] != -2.0)
        entry, entry_inputs = self._run_branch(self.entry_model, self.entry_weights, people, entry_mask, camera_meta, taps[0], a0_mid)
        exit_, exit_inputs = self._run_branch(self.exit_model, self.exit_weights, people, people_mask, camera_meta, taps[1], a0_mid)
        logits = torch.stack((
            self.entry_model.head(entry).reshape(len(DIRECTIONS), len(EVENT_LANES))[0],
            self.exit_model.head(exit_).reshape(len(DIRECTIONS), len(EVENT_LANES))[1],
        ))
        return logits, torch.stack((entry_inputs, exit_inputs))


class _SceneCrossingPhysicalTimeEmptyStepKernel(nn.Module):
    """Compiled no-person step kernel for pre-interpolated physical-time taps."""

    def __init__(self, model: "SceneCrossingPhysicalTimeDirectionalModel") -> None:
        super().__init__()
        self.entry = _SceneCrossingEmptyStepKernel(model)
        self.exit = _SceneCrossingEmptyStepKernel(model.exit_expert)

    def _run_empty(self, k: _SceneCrossingEmptyStepKernel, camera_meta, taps, a0_mid):
        camera = k.camera(torch.cat((k.empty_person_summary, camera_meta.unsqueeze(0)), dim=-1))
        value = k.joint(camera.flatten(start_dim=-2))[0]
        inputs = []
        for index, (block, weight) in enumerate(zip(k.temporal, k.weights)):
            inputs.append(value)
            mid_tap = (1.0 - a0_mid) * taps[index, 1] + a0_mid * value if index == 0 else taps[index, 1]
            current = F.linear(torch.cat((taps[index, 0], mid_tap, value)), weight, block.conv.bias)
            value = F.relu(block.norm(current) + value)
        return value, torch.stack(inputs)

    def forward(self, camera_meta, taps, a0_mid):
        entry, entry_inputs = self._run_empty(self.entry, camera_meta, taps[0], a0_mid)
        exit_, exit_inputs = self._run_empty(self.exit, camera_meta, taps[1], a0_mid)
        logits = torch.stack((
            self.entry.head(entry).reshape(len(DIRECTIONS), len(EVENT_LANES))[0],
            self.exit.head(exit_).reshape(len(DIRECTIONS), len(EVENT_LANES))[1],
        ))
        return logits, torch.stack((entry_inputs, exit_inputs))


_PHYSICAL_TIME_JIT_CACHE: dict[tuple[int, str], tuple[Any, Any]] = {}


class SceneCrossingPhysicalTimeDirectionalModel(SceneCrossingDirectionalModel):
    """Directional V46 model whose causal dilated taps index physical time (ms) instead of steps."""

    supports_timestamps = True

    def __init__(self, *, base_period_ms: float = SAMPLE_PERIOD_MS) -> None:
        super().__init__()
        if not math.isfinite(float(base_period_ms)) or float(base_period_ms) <= 0.0:
            raise ValueError("base_period_ms must be finite and positive")
        self.base_period_ms = float(base_period_ms)
        self._packed_step_weights: dict[int, tuple[tuple[torch.Tensor, torch.Tensor | None], ...]] = {}

    def _step_weights_for(self, branch: SceneCrossingModel) -> tuple[tuple[torch.Tensor, torch.Tensor | None], ...]:
        key = id(branch)
        cached = self._packed_step_weights.get(key)
        if cached is not None:
            return cached
        packed = tuple(
            (
                torch.cat(
                    (
                        block.conv.weight.detach()[:, :, 0],
                        block.conv.weight.detach()[:, :, 1],
                        block.conv.weight.detach()[:, :, 2],
                    ),
                    dim=1,
                ).contiguous(),
                block.conv.bias.detach().contiguous() if block.conv.bias is not None else None,
            )
            for block in branch.temporal
        )
        self._packed_step_weights[key] = packed
        return packed

    def _forward_branch_timed(
        self,
        branch: SceneCrossingModel,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        timestamps_ms: torch.Tensor,
    ) -> torch.Tensor:
        h = branch._pool_frame(branch.person(people), people_mask, camera_meta)
        for block in branch.temporal:
            weight = block.conv.weight
            bias = block.conv.bias
            x_far = _physical_time_sample_batch(
                h, timestamps_ms, 2.0 * block.dilation * self.base_period_ms
            )
            x_mid = _physical_time_sample_batch(
                h, timestamps_ms, 1.0 * block.dilation * self.base_period_ms
            )
            out = (
                F.linear(x_far, weight[:, :, 0])
                + F.linear(x_mid, weight[:, :, 1])
                + F.linear(h, weight[:, :, 2], bias)
            )
            h = F.relu(block.norm(out) + h)
        logits = branch.head(h)
        return logits.reshape(*logits.shape[:-1], len(DIRECTIONS), len(EVENT_LANES))

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
        *,
        timestamps_ms: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del lifecycle_events
        if timestamps_ms is None:
            batch, steps = people.shape[:2]
            timestamps_ms = (
                torch.arange(steps, device=people.device, dtype=torch.float32)
                * self.base_period_ms
            ).unsqueeze(0).expand(batch, -1)
        else:
            timestamps_ms = timestamps_ms.to(device=people.device, dtype=torch.float32)
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., BASE_PERSON_DIM] != -2.0)
        entry = self._forward_branch_timed(self, people, entry_mask, camera_meta, timestamps_ms)
        exit_ = self._forward_branch_timed(
            self.exit_expert, people, people_mask, camera_meta, timestamps_ms
        )
        return torch.stack((entry[..., 0, :], exit_[..., 1, :]), dim=-2)

    def new_step_state(self) -> SceneCrossingStepState:
        reference = self.person[0].weight
        depth = len(self.temporal)
        cache_key = (getattr(self, "_jit_cache_id", id(self)), str(reference.device))
        cached = _PHYSICAL_TIME_JIT_CACHE.get(cache_key)
        if cached is not None:
            kernel, empty_kernel = cached
        else:
            taps_zero = reference.new_zeros((2, depth, 2, JOINT_DIM))
            camera_meta = reference.new_zeros((len(CAMERA_ROLES), CAMERA_META_DIM))
            a0_zero = reference.new_zeros(())
            with torch.inference_mode():
                kernel = torch.jit.optimize_for_inference(
                    torch.jit.freeze(
                        torch.jit.trace(
                            _SceneCrossingPhysicalTimeStepKernel(self).eval(),
                            (
                                reference.new_zeros((len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM)),
                                torch.zeros((len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool, device=reference.device),
                                camera_meta,
                                taps_zero.clone(),
                                a0_zero,
                            ),
                            check_trace=False,
                        )
                    )
                )
                empty_kernel = torch.jit.optimize_for_inference(
                    torch.jit.freeze(
                        torch.jit.trace(
                            _SceneCrossingPhysicalTimeEmptyStepKernel(self).eval(),
                            (camera_meta, taps_zero.clone(), a0_zero),
                            check_trace=False,
                        )
                    )
                )
            _PHYSICAL_TIME_JIT_CACHE[cache_key] = (kernel, empty_kernel)
        cap = 256
        ring = reference.new_zeros((2, depth, cap, JOINT_DIM))
        timed_ring = ([], ring, 0, cap)
        return SceneCrossingStepState(
            block_inputs=(),
            kernel=kernel,
            empty_kernel=empty_kernel,
            timed_block_inputs=(),
            direction_state=timed_ring,  # type: ignore[arg-type]
        )

    def _interp_taps_from_ring(
        self,
        ts_list: list[float],
        ring: torch.Tensor,
        start_slot: int,
        cap: int,
        now_ms: float,
    ) -> torch.Tensor:
        depth = len(self.temporal)
        n = len(ts_list)
        if n == 0:
            return ring.new_zeros((2, depth, 2, JOINT_DIM))
        lo_slots: list[int] = []
        hi_slots: list[int] = []
        alphas: list[float] = []
        valids: list[float] = []
        t0 = ts_list[0]
        t_last = ts_list[-1]
        last_slot = (start_slot + n - 1) % cap
        for block in self.temporal:
            step_ms = block.dilation * self.base_period_ms
            for mult in (2.0, 1.0):
                target = now_ms - mult * step_ms
                if target < t0 - 1e-6:
                    lo_slots.append(0)
                    hi_slots.append(0)
                    alphas.append(0.0)
                    valids.append(0.0)
                elif target >= t_last:
                    lo_slots.append(last_slot)
                    hi_slots.append(last_slot)
                    alphas.append(1.0)
                    valids.append(1.0)
                else:
                    hi = bisect_left(ts_list, target)
                    if hi >= n:
                        hi = n - 1
                    lo = hi - 1 if hi > 0 else 0
                    t_lo = ts_list[lo]
                    t_hi = ts_list[hi]
                    if hi == lo or t_hi <= t_lo + 1e-6:
                        a = 1.0
                    else:
                        a = (target - t_lo) / (t_hi - t_lo)
                        if a < 0.0:
                            a = 0.0
                        elif a > 1.0:
                            a = 1.0
                    lo_slots.append((start_slot + lo) % cap)
                    hi_slots.append((start_slot + hi) % cap)
                    alphas.append(a)
                    valids.append(1.0)
        device = ring.device
        cache_key = (depth, device)
        layer_idx = getattr(self, "_tap_layer_idx_cache", None)
        if layer_idx is None or layer_idx.shape[0] != depth or layer_idx.device != device:
            layer_idx = torch.arange(depth, dtype=torch.long, device=device).unsqueeze(1)
            self._tap_layer_idx_cache = layer_idx
        lo_t = torch.tensor(lo_slots, dtype=torch.long, device=device).view(depth, 2)
        hi_t = torch.tensor(hi_slots, dtype=torch.long, device=device).view(depth, 2)
        a_t = torch.tensor(alphas, dtype=ring.dtype, device=device).view(1, depth, 2, 1)
        v_t = torch.tensor(valids, dtype=ring.dtype, device=device).view(1, depth, 2, 1)
        x_lo = ring[:, layer_idx, lo_t, :]
        x_hi = ring[:, layer_idx, hi_t, :]
        return ((1.0 - a_t) * x_lo + a_t * x_hi) * v_t

    def _forward_branch_step_timed(
        self,
        branch: SceneCrossingModel,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        histories: Sequence[deque[tuple[float, torch.Tensor]]],
        now_ms: float,
    ) -> torch.Tensor:
        if not bool(people_mask.any()):
            empty_people = people.new_zeros((1, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_EMBED_DIM))
            h = branch._pool_frame(
                empty_people,
                people_mask.unsqueeze(0),
                camera_meta.unsqueeze(0),
            )[0]
        else:
            h = branch._pool_frame(
                branch.person(people).unsqueeze(0),
                people_mask.unsqueeze(0),
                camera_meta.unsqueeze(0),
            )[0]
        zero = h.new_zeros(h.shape)
        packed_weights = self._step_weights_for(branch)
        for block, (w_flat, bias), history in zip(branch.temporal, packed_weights, histories, strict=True):
            max_lag = 2.0 * block.dilation * self.base_period_ms
            x_far = _physical_time_sample_step(history, now_ms, h, max_lag, zero)
            x_mid = _physical_time_sample_step(
                history, now_ms, h, 1.0 * block.dilation * self.base_period_ms, zero
            )
            layer_in = h.detach()
            out = F.linear(torch.cat((x_far, x_mid, h), dim=-1), w_flat, bias)
            h = F.relu(block.norm(out) + h)
            history.append((now_ms, layer_in))
            cutoff = now_ms - max_lag - 1e-6
            while len(history) > 2 and history[1][0] <= cutoff:
                history.popleft()
        logits = branch.head(h)
        return logits.reshape(len(DIRECTIONS), len(EVENT_LANES))

    def _sample_ring_for_branch(
        self,
        ts_list: list[float],
        ring_branch_layer: torch.Tensor,
        start_slot: int,
        cap: int,
        now_ms: float,
        current: torch.Tensor,
        lag_ms: float,
        zero: torch.Tensor,
    ) -> torch.Tensor:
        n = len(ts_list)
        if n == 0:
            return zero
        target = now_ms - lag_ms
        if target < ts_list[0] - 1e-6:
            return zero
        if target >= ts_list[-1]:
            t_lo = ts_list[-1]
            x_lo = ring_branch_layer[(start_slot + n - 1) % cap]
            if now_ms <= t_lo + 1e-6:
                return x_lo
            alpha = max(0.0, min(1.0, (target - t_lo) / (now_ms - t_lo)))
            return (1.0 - alpha) * x_lo + alpha * current
        hi = bisect_left(ts_list, target)
        if hi >= n:
            hi = n - 1
        lo = hi - 1 if hi > 0 else 0
        t_lo = ts_list[lo]
        t_hi = ts_list[hi]
        x_hi = ring_branch_layer[(start_slot + hi) % cap]
        if hi == lo or t_hi <= t_lo + 1e-6:
            return x_hi
        x_lo = ring_branch_layer[(start_slot + lo) % cap]
        alpha = max(0.0, min(1.0, (target - t_lo) / (t_hi - t_lo)))
        return (1.0 - alpha) * x_lo + alpha * x_hi

    def _forward_branch_step_ring(
        self,
        branch: SceneCrossingModel,
        branch_idx: int,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        ts_list: list[float],
        ring: torch.Tensor,
        start_slot: int,
        cap: int,
        now_ms: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(people_mask.any()):
            empty_people = people.new_zeros((1, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_EMBED_DIM))
            h = branch._pool_frame(empty_people, people_mask.unsqueeze(0), camera_meta.unsqueeze(0))[0]
        else:
            h = branch._pool_frame(branch.person(people).unsqueeze(0), people_mask.unsqueeze(0), camera_meta.unsqueeze(0))[0]
        zero = h.new_zeros(h.shape)
        packed_weights = self._step_weights_for(branch)
        inputs: list[torch.Tensor] = []
        for bi, (block, (w_flat, bias)) in enumerate(zip(branch.temporal, packed_weights, strict=True)):
            layer_ring = ring[branch_idx, bi]
            x_far = self._sample_ring_for_branch(
                ts_list, layer_ring, start_slot, cap, now_ms, h, 2.0 * block.dilation * self.base_period_ms, zero
            )
            x_mid = self._sample_ring_for_branch(
                ts_list, layer_ring, start_slot, cap, now_ms, h, 1.0 * block.dilation * self.base_period_ms, zero
            )
            inputs.append(h.detach())
            out = F.linear(torch.cat((x_far, x_mid, h), dim=-1), w_flat, bias)
            h = F.relu(block.norm(out) + h)
        logits = branch.head(h).reshape(len(DIRECTIONS), len(EVENT_LANES))
        return logits, torch.stack(inputs)

    def forward_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingStepState,
        lifecycle_events: torch.Tensor | None = None,
        *,
        timestamp_ms: float | None = None,
    ) -> torch.Tensor:
        del lifecycle_events
        if timestamp_ms is None:
            raise ValueError("physical-time directional model requires timestamp_ms")
        depth = len(self.temporal)
        now_ms = float(timestamp_ms)
        if state.kernel is not None and isinstance(state.direction_state, tuple) and len(state.direction_state) == 4:
            ts_list, ring, start_slot, cap = state.direction_state
            first_lag = float(self.temporal[0].dilation) * self.base_period_ms
            second_lag = 2.0 * first_lag
            if not ts_list or (now_ms - ts_list[-1] <= second_lag + 1e-6):
                taps = self._interp_taps_from_ring(ts_list, ring, start_slot, cap, now_ms)
                if ts_list and (now_ms - ts_list[-1] > first_lag + 1e-6):
                    t_lo = ts_list[-1]
                    target0 = now_ms - first_lag
                    a0_val = max(0.0, min(1.0, (target0 - t_lo) / (now_ms - t_lo)))
                    a0_mid = ring.new_tensor(a0_val)
                else:
                    a0_mid = ring.new_zeros(())
                if state.empty_kernel is not None and not bool(people_mask.any()):
                    logits, inputs = state.empty_kernel(camera_meta, taps, a0_mid)
                else:
                    logits, inputs = state.kernel(people, people_mask, camera_meta, taps, a0_mid)
            else:
                entry_mask = people_mask
                if self.entry_excludes_retired_tracklets:
                    entry_mask = people_mask & (people[..., BASE_PERSON_DIM] != -2.0)
                entry, entry_in = self._forward_branch_step_ring(
                    self, 0, people, entry_mask, camera_meta, ts_list, ring, start_slot, cap, now_ms
                )
                exit_, exit_in = self._forward_branch_step_ring(
                    self.exit_expert, 1, people, people_mask, camera_meta, ts_list, ring, start_slot, cap, now_ms
                )
                logits = torch.stack((entry[0], exit_[1]))
                inputs = torch.stack((entry_in, exit_in))
            write_slot = (start_slot + len(ts_list)) % cap
            ring[:, :, write_slot, :] = inputs.detach()
            ts_list.append(now_ms)
            max_lag = 2.0 * float(max(b.dilation for b in self.temporal)) * self.base_period_ms
            cutoff = now_ms - max_lag - 1e-6
            while len(ts_list) > 2 and (len(ts_list) >= cap or ts_list[1] <= cutoff):
                ts_list.pop(0)
                start_slot = (start_slot + 1) % cap
            state.direction_state = (ts_list, ring, start_slot, cap)  # type: ignore[assignment]
            return logits

        if len(state.timed_block_inputs) != 2 * depth:
            raise ValueError("physical-time step state does not match model depth")
        entry_mask = people_mask
        if self.entry_excludes_retired_tracklets:
            entry_mask = people_mask & (people[..., BASE_PERSON_DIM] != -2.0)
        entry = self._forward_branch_step_timed(
            self, people, entry_mask, camera_meta, state.timed_block_inputs[:depth], now_ms
        )
        exit_ = self._forward_branch_step_timed(
            self.exit_expert, people, people_mask, camera_meta, state.timed_block_inputs[depth:], now_ms
        )
        return torch.stack((entry[0], exit_[1]))


@dataclass(slots=True)
class SceneCrossingHandoffFifoStepState:
    """Bounded incremental state for the anonymous handoff FIFO residual."""

    base: SceneCrossingStepState
    pending_count: torch.Tensor
    pending_desc: torch.Tensor
    pending_source_batch_count: torch.Tensor


class SceneCrossingHandoffFifoDirectionalModel(SceneCrossingDirectionalModel):
    """Frozen P065 directional model plus one anonymous handoff FIFO residual."""

    TRANSITION_DIM = 20

    def __init__(
        self,
        *,
        transition_hidden_dim: int = 16,
        transition_max_age_ms: float = HANDOFF_TRANSITION_MAX_AGE_MS,
        ambiguity_gate_policy: str | None = None,
    ) -> None:
        super().__init__()
        self.transition_hidden_dim = int(transition_hidden_dim)
        self.transition_max_age_ms = float(transition_max_age_ms)
        self.ambiguity_gate_policy = ambiguity_gate_policy
        if self.transition_hidden_dim < 1:
            raise ValueError("handoff transition hidden dim must be positive")
        if self.transition_max_age_ms <= 0.0:
            raise ValueError("handoff transition max age must be positive")
        if self.ambiguity_gate_policy not in {None, HANDOFF_AMBIGUITY_GATE_POLICY}:
            raise ValueError(
                f"unsupported handoff ambiguity gate policy: {self.ambiguity_gate_policy}"
            )
        self.transition_input = nn.Linear(
            self.TRANSITION_DIM + len(EVENT_LANES),
            self.transition_hidden_dim,
            bias=False,
        )
        self.transition_head = nn.Linear(
            self.transition_hidden_dim, len(EVENT_LANES), bias=False
        )
        nn.init.zeros_(self.transition_head.weight)

    @property
    def _queue_steps(self) -> int:
        return int(
            math.floor(self.transition_max_age_ms / SAMPLE_PERIOD_MS + 1e-9)
        ) + 1

    @staticmethod
    def _oldest_first_amount(
        counts: torch.Tensor, amount: torch.Tensor
    ) -> torch.Tensor:
        oldest = counts.flip(dims=(-1,))
        before = oldest.cumsum(dim=-1) - oldest
        take = torch.minimum(
            oldest,
            (amount.unsqueeze(-1) - before).clamp(min=0.0),
        )
        return take.flip(dims=(-1,))

    def _transition_tick(
        self,
        current_loss: torch.Tensor,
        current_birth: torch.Tensor,
        pending_count: torch.Tensor,
        pending_desc: torch.Tensor,
        pending_source_batch_count: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        pending_count = torch.cat(
            (pending_count.new_zeros((*pending_count.shape[:-1], 1)), pending_count[..., :-1]),
            dim=-1,
        )
        pending_desc = torch.cat(
            (
                pending_desc.new_zeros((*pending_desc.shape[:-2], 1, pending_desc.shape[-1])),
                pending_desc[..., :-1, :],
            ),
            dim=-2,
        )
        pending_source_batch_count = torch.cat(
            (
                pending_source_batch_count.new_zeros(
                    (*pending_source_batch_count.shape[:-1], 1)
                ),
                pending_source_batch_count[..., :-1],
            ),
            dim=-1,
        )

        loss_count = current_loss[..., 0].clamp(min=0.0)
        pending_count[..., 0] = loss_count
        pending_desc[..., 0, :] = current_loss[..., 1:]
        pending_source_batch_count[..., 0] = loss_count

        overflow = (pending_count.sum(dim=-1) - 1.0).clamp(min=0.0)
        dropped = self._oldest_first_amount(pending_count, overflow)
        pending_count = (pending_count - dropped).clamp(min=0.0)
        pending_desc = torch.where(
            (pending_count > 1e-9).unsqueeze(-1),
            pending_desc,
            torch.zeros_like(pending_desc),
        )
        pending_source_batch_count = torch.where(
            pending_count > 1e-9,
            pending_source_batch_count,
            torch.zeros_like(pending_source_batch_count),
        )

        birth_count = current_birth[..., 0].clamp(min=0.0)
        consumed = self._oldest_first_amount(pending_count, birth_count)
        matched_count = consumed.sum(dim=-1)
        active = matched_count > 1e-9
        safe = matched_count.clamp(min=1e-9)
        source_desc = (pending_desc * consumed.unsqueeze(-1)).sum(dim=-2) / safe.unsqueeze(-1)
        age = (
            torch.arange(
                self._queue_steps,
                device=pending_count.device,
                dtype=pending_count.dtype,
            )
            * SAMPLE_PERIOD_MS
            / self.transition_max_age_ms
        ).clamp(0.0, 1.0)
        matched_age = (consumed * age).sum(dim=-1) / safe
        source_batch_count = (
            pending_source_batch_count * consumed
        ).sum(dim=-1) / safe
        ambiguity_gate = (
            matched_count / source_batch_count.clamp(min=1e-9)
        ).clamp(min=0.0, max=1.0)
        ambiguity_gate = ambiguity_gate * active.to(ambiguity_gate.dtype)
        token = torch.cat(
            (
                matched_count.unsqueeze(-1),
                source_desc,
                current_birth[..., 1:],
                matched_age.unsqueeze(-1),
            ),
            dim=-1,
        )
        token = token * active.unsqueeze(-1).to(token.dtype)

        pending_count = (pending_count - consumed).clamp(min=0.0)
        pending_desc = torch.where(
            (pending_count > 1e-9).unsqueeze(-1),
            pending_desc,
            torch.zeros_like(pending_desc),
        )
        pending_source_batch_count = torch.where(
            pending_count > 1e-9,
            pending_source_batch_count,
            torch.zeros_like(pending_source_batch_count),
        )
        return (
            token,
            ambiguity_gate,
            pending_count,
            pending_desc,
            pending_source_batch_count,
        )

    def _transition_features_and_ambiguity(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if lifecycle_events is None:
            lifecycle_events = reference.new_zeros(
                (*reference.shape[:2], HANDOFF_LIFECYCLE_EVENT_DIM)
            )
        if lifecycle_events.shape[-1] != HANDOFF_LIFECYCLE_EVENT_DIM:
            raise ValueError(
                "handoff lifecycle dim changed: "
                f"{lifecycle_events.shape[-1]} != {HANDOFF_LIFECYCLE_EVENT_DIM}"
            )
        shaped = lifecycle_events.reshape(
            *lifecycle_events.shape[:-1],
            len(CAMERA_ROLES),
            len(LIFECYCLE_EVENT_KINDS),
            HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
        )
        inside = CAMERA_ROLES.index("inside")
        outside = CAMERA_ROLES.index("outside")
        birth = LIFECYCLE_EVENT_KINDS.index("birth")
        loss = LIFECYCLE_EVENT_KINDS.index("loss")
        inside_loss = shaped[..., inside, loss, :]
        outside_birth = shaped[..., outside, birth, :]
        batch = inside_loss.shape[0]
        pending_count = lifecycle_events.new_zeros(batch, self._queue_steps)
        pending_desc = lifecycle_events.new_zeros(
            batch,
            self._queue_steps,
            HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET - 1,
        )
        pending_source_batch_count = lifecycle_events.new_zeros(
            batch, self._queue_steps
        )
        output = []
        ambiguity = []
        for index in range(inside_loss.shape[1]):
            (
                token,
                ambiguity_gate,
                pending_count,
                pending_desc,
                pending_source_batch_count,
            ) = self._transition_tick(
                inside_loss[:, index],
                outside_birth[:, index],
                pending_count,
                pending_desc,
                pending_source_batch_count,
            )
            output.append(token)
            ambiguity.append(ambiguity_gate)
        return torch.stack(output, dim=1), torch.stack(ambiguity, dim=1)

    def _transition_features(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        features, _ambiguity = self._transition_features_and_ambiguity(
            lifecycle_events, reference
        )
        return features

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base_logits = SceneCrossingDirectionalModel.forward(
            self, people, people_mask, camera_meta, lifecycle_events
        )
        transition, ambiguity = self._transition_features_and_ambiguity(
            lifecycle_events, people
        )
        active = (transition[..., :1].abs() > 1e-9).to(base_logits.dtype)
        source_exit = base_logits[..., 1, :]
        features = torch.cat((transition, source_exit * active), dim=-1)
        delta = self.transition_head(torch.relu(self.transition_input(features)))
        if self.ambiguity_gate_policy is not None:
            delta = delta * ambiguity.unsqueeze(-1).to(delta.dtype)
        return torch.stack((base_logits[..., 0, :], source_exit + delta), dim=-2)

    def new_step_state(self) -> SceneCrossingHandoffFifoStepState:
        reference = self.person[0].weight
        return SceneCrossingHandoffFifoStepState(
            base=SceneCrossingDirectionalModel.new_step_state(self),
            pending_count=reference.new_zeros(self._queue_steps),
            pending_desc=reference.new_zeros(
                self._queue_steps, HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET - 1
            ),
            pending_source_batch_count=reference.new_zeros(self._queue_steps),
        )

    def forward_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingHandoffFifoStepState,
        lifecycle_events: torch.Tensor | None = None,
        *,
        timestamp_ms: float | None = None,
    ) -> torch.Tensor:
        base_logits = SceneCrossingDirectionalModel.forward_step(
            self,
            people,
            people_mask,
            camera_meta,
            state.base,
            lifecycle_events,
            timestamp_ms=timestamp_ms,
        )
        if lifecycle_events is None:
            lifecycle_events = people.new_zeros(HANDOFF_LIFECYCLE_EVENT_DIM)
        if lifecycle_events.shape != (HANDOFF_LIFECYCLE_EVENT_DIM,):
            raise ValueError(
                "handoff step lifecycle dim changed: "
                f"{tuple(lifecycle_events.shape)} != ({HANDOFF_LIFECYCLE_EVENT_DIM},)"
            )
        shaped = lifecycle_events.reshape(
            len(CAMERA_ROLES),
            len(LIFECYCLE_EVENT_KINDS),
            HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET,
        )
        (
            token,
            ambiguity,
            state.pending_count,
            state.pending_desc,
            state.pending_source_batch_count,
        ) = self._transition_tick(
            shaped[CAMERA_ROLES.index("inside"), LIFECYCLE_EVENT_KINDS.index("loss")],
            shaped[CAMERA_ROLES.index("outside"), LIFECYCLE_EVENT_KINDS.index("birth")],
            state.pending_count,
            state.pending_desc,
            state.pending_source_batch_count,
        )
        active = (token[:1].abs() > 1e-9).to(base_logits.dtype)
        source_exit = base_logits[1]
        features = torch.cat((token, source_exit * active), dim=-1)
        delta = self.transition_head(torch.relu(self.transition_input(features)))
        if self.ambiguity_gate_policy is not None:
            delta = delta * ambiguity.to(delta.dtype)
        return torch.stack((base_logits[0], source_exit + delta), dim=0)


@dataclass(slots=True)
class SceneCrossingHistorySetStepState:
    """Bounded incremental state for the V57 history-set exit adapter."""

    entry: SceneCrossingStepState
    exit_block_inputs: tuple[deque[torch.Tensor], ...]
    encoded_history: deque[torch.Tensor]
    mask_history: deque[torch.Tensor]


class SceneCrossingHistorySetDirectionalModel(SceneCrossingDirectionalModel):
    """P065 directional model plus anonymous fixed-lag exit history slots.

    The current-frame entry and exit functions are the ordinary directional
    model.  The only new learned path pools prior camera-local person embeddings
    into anonymous set slots and adds their projection before the frozen/current
    exit camera ReLU.  No tracker identity enters this model.
    """

    def __init__(
        self,
        *,
        history_lags_steps: Sequence[int] = (1, 4, 8, 16, 32),
        history_slots_per_lag: int = 2,
    ) -> None:
        super().__init__()
        lags = tuple(int(value) for value in history_lags_steps)
        if not lags or any(value < 1 for value in lags) or tuple(sorted(set(lags))) != lags:
            raise ValueError("history-set lags must be unique positive increasing integers")
        if int(history_slots_per_lag) < 1:
            raise ValueError("history-set slots per lag must be positive")
        self.history_lags_steps = lags
        self.history_slots_per_lag = int(history_slots_per_lag)
        self.history_set = AnonymousSetPool(
            dim=PERSON_EMBED_DIM,
            slots=self.history_slots_per_lag,
        )
        self.history_camera = nn.Linear(
            len(self.history_lags_steps)
            * self.history_slots_per_lag
            * PERSON_EMBED_DIM,
            CAMERA_EMBED_DIM,
            bias=False,
        )
        nn.init.zeros_(self.history_camera.weight)

    @staticmethod
    def _lagged(value: torch.Tensor, lag: int) -> torch.Tensor:
        output = torch.zeros_like(value)
        if lag < value.shape[1]:
            output[:, lag:] = value[:, :-lag]
        return output

    def _history_summary(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
    ) -> torch.Tensor:
        rows = []
        for lag in self.history_lags_steps:
            history = self._lagged(encoded, lag)
            history_mask = self._lagged(people_mask, lag)
            rows.append(
                self.history_set(history, history_mask).flatten(start_dim=-2)
            )
        return torch.cat(rows, dim=-1)

    def _exit_pool_frame(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        history_summary: torch.Tensor,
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
        current_slots = self.exit_expert.person_set(
            encoded, people_mask
        ).flatten(start_dim=-2)
        current = torch.cat(
            (summed, mean, maximum, current_slots, camera_meta), dim=-1
        )
        camera = torch.relu(
            self.exit_expert.camera[0](current)
            + self.history_camera(history_summary)
        )
        return self.exit_expert.joint(camera.flatten(start_dim=-2))

    def _exit_hidden(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.exit_expert.person(people)
        history_summary = self._history_summary(encoded, people_mask)
        hidden = self._exit_pool_frame(
            encoded, people_mask, camera_meta, history_summary
        ).transpose(1, 2)
        for block in self.exit_expert.temporal:
            hidden = block(hidden)
        return hidden.transpose(1, 2)

    def forward(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        lifecycle_events: torch.Tensor | None = None,
    ) -> torch.Tensor:
        entry = SceneCrossingModel.forward(
            self, people, people_mask, camera_meta, lifecycle_events
        )[..., 0, :]
        exit_hidden = self._exit_hidden(people, people_mask, camera_meta)
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            *exit_hidden.shape[:-1], len(DIRECTIONS), len(EVENT_LANES)
        )[..., 1, :]
        return torch.stack((entry, exit_logits), dim=-2)

    def new_step_state(self) -> SceneCrossingHistorySetStepState:
        return SceneCrossingHistorySetStepState(
            entry=SceneCrossingModel.new_step_state(self),
            exit_block_inputs=tuple(
                deque(maxlen=2 * block.dilation)
                for block in self.exit_expert.temporal
            ),
            encoded_history=deque(maxlen=max(self.history_lags_steps)),
            mask_history=deque(maxlen=max(self.history_lags_steps)),
        )

    def _history_summary_step(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
        state: SceneCrossingHistorySetStepState,
    ) -> torch.Tensor:
        zero_encoded = torch.zeros_like(encoded)
        zero_mask = torch.zeros_like(people_mask)
        rows = []
        for lag in self.history_lags_steps:
            if len(state.encoded_history) >= lag:
                history = state.encoded_history[-lag]
                history_mask = state.mask_history[-lag]
            else:
                history = zero_encoded
                history_mask = zero_mask
            rows.append(
                self.history_set(history, history_mask).flatten(start_dim=-2)
            )
        return torch.cat(rows, dim=-1)

    def _exit_hidden_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingHistorySetStepState,
    ) -> torch.Tensor:
        encoded = self.exit_expert.person(people)
        history_summary = self._history_summary_step(encoded, people_mask, state)
        value = self._exit_pool_frame(
            encoded, people_mask, camera_meta, history_summary
        )
        zero = value.new_zeros(JOINT_DIM)
        for block, history in zip(
            self.exit_expert.temporal, state.exit_block_inputs, strict=True
        ):
            layer_input = value
            far = (
                history[-2 * block.dilation]
                if len(history) >= 2 * block.dilation
                else zero
            )
            near = (
                history[-block.dilation]
                if len(history) >= block.dilation
                else zero
            )
            weight = block.conv.weight.permute(0, 2, 1).flatten(1)
            current = F.linear(
                torch.cat((far, near, value)), weight, block.conv.bias
            )
            value = F.relu(block.norm(current) + value)
            history.append(layer_input.detach())
        state.encoded_history.append(encoded.detach())
        state.mask_history.append(people_mask.detach())
        return value

    def forward_step(
        self,
        people: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        state: SceneCrossingHistorySetStepState,
        lifecycle_events: torch.Tensor | None = None,
        *,
        timestamp_ms: float | None = None,
    ) -> torch.Tensor:
        entry_logits = SceneCrossingModel.forward_step(
            self,
            people,
            people_mask,
            camera_meta,
            state.entry,
            lifecycle_events,
            timestamp_ms=timestamp_ms,
        )[0]
        exit_hidden = self._exit_hidden_step(
            people, people_mask, camera_meta, state
        )
        exit_logits = self.exit_expert.head(exit_hidden).reshape(
            len(DIRECTIONS), len(EVENT_LANES)
        )[1]
        return torch.stack((entry_logits, exit_logits), dim=0)






@dataclass(frozen=True, slots=True)
class SceneCrossingFrame:
    timestamp_ms: float
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    lifecycle_events: torch.Tensor | None = None
    live_counts: tuple[int, ...] | None = None


@dataclass(slots=True)
class _LatestCamera:
    slot_id: str
    timestamp_ms: float
    people: torch.Tensor
    people_mask: torch.Tensor
    active_people: int
    population: int
    last_emitted_source_ms: float | None = None


@dataclass(frozen=True, slots=True)
class _TrackMotionState:
    timestamp_ms: float
    cx: float
    cy: float
    width: float
    height: float
    confidence: float
    association_cost: float | None
    association_margin: float | None


@dataclass(frozen=True, slots=True)
class _EndpointTrackSnapshot:
    timestamp_ms: float
    cx: float
    cy: float
    height: float
    confidence: float
    association_cost: float | None
    association_margin: float | None
    vx_750: float
    vh_750: float
    observed_span_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class _EndpointLifecycleEdge:
    kind: str
    slot_id: str
    camera_role: str
    local_track_id: int
    timestamp_ms: float
    snapshot: _EndpointTrackSnapshot


class SceneCrossingFeatureStream:
    """Exact bounded feature clock shared by training replay and production runtime."""

    def __init__(
        self,
        *,
        retain_lost_tracklets: bool = True,
        retain_retired_tracklets: bool = False,
        capture_endpoint_lifecycle: bool = False,
        endpoint_lifecycle_geometry: bool = False,
        lost_tracklet_max_age_ms: float = LOST_TRACKLET_MAX_AGE_MS,
        retired_tracklet_max_age_ms: float = RETIRED_TRACKLET_MAX_AGE_MS,
    ) -> None:
        self.retain_lost_tracklets = bool(retain_lost_tracklets)
        self.retain_retired_tracklets = bool(retain_retired_tracklets)
        self.capture_endpoint_lifecycle = bool(capture_endpoint_lifecycle)
        self.endpoint_lifecycle_geometry = bool(endpoint_lifecycle_geometry)
        self.lost_tracklet_max_age_ms = float(lost_tracklet_max_age_ms)
        self.retired_tracklet_max_age_ms = float(retired_tracklet_max_age_ms)
        self._latest: dict[str, _LatestCamera] = {}
        self._next_sample_ms: float | None = None
        self._track_motion: dict[
            tuple[str, int], deque[_TrackMotionState]
        ] = {}
        self._track_motion_ts: dict[tuple[str, int], deque[float]] = {}
        self._track_last_token: dict[tuple[str, int], np.ndarray] = {}
        self._track_last_raw: dict[tuple[str, int], tuple[PersonTrack, tuple[int, int], float]] = {}
        self._track_seen_lost: set[tuple[str, int]] = set()
        self._endpoint_initialized_slots: set[str] = set()
        self._endpoint_seen_active: dict[str, set[int]] = {}
        self._endpoint_previous_active: dict[str, set[int]] = {}
        self._pending_endpoint_lifecycle: deque[_EndpointLifecycleEdge] = deque(maxlen=128)

    @staticmethod
    def _box_state(
        track: PersonTrack,
        frame_size: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        frame_width = float(frame_size[0])
        if frame_width < 1.0:
            frame_width = 1.0
        frame_height = float(frame_size[1])
        if frame_height < 1.0:
            frame_height = 1.0
        bbox = track.bbox
        x1 = float(bbox[0])
        y1 = float(bbox[1])
        x2 = float(bbox[2])
        y2 = float(bbox[3])
        bw = x2 - x1
        if bw < 1.0:
            bw = 1.0
        bh = y2 - y1
        if bh < 1.0:
            bh = 1.0
        return (
            (x1 + x2) * 0.5 / frame_width,
            (y1 + y2) * 0.5 / frame_height,
            bw / frame_width,
            bh / frame_height,
        )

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
        dt_ms = 0.0 if previous is None else (now_ms - previous.timestamp_ms if now_ms > previous.timestamp_ms else 0.0)
        usable = previous is not None and 1e-6 < dt_ms <= MOTION_MAX_GAP_MS
        safe_width = width if width > 1e-6 else 1e-6
        safe_height = height if height > 1e-6 else 1e-6
        features = [0.0] * MOTION_DIM
        if previous is not None:
            dt_norm = dt_ms * 0.004
            features[1] = 2.0 if dt_norm > 2.0 else dt_norm
            if usable:
                features[0] = 1.0
                inv_dt_s = 1_000.0 / dt_ms
                v = (cx - previous.cx) * inv_dt_s * 2.0
                features[2] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                v = (cy - previous.cy) * inv_dt_s * 2.0
                features[3] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                rw = previous.width if previous.width > 1e-6 else 1e-6
                v = math.log(safe_width / rw) * inv_dt_s * 0.5
                features[4] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                rh = previous.height if previous.height > 1e-6 else 1e-6
                v = math.log(safe_height / rh) * inv_dt_s * 0.5
                features[5] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                cd = float(track.confidence) - previous.confidence
                features[6] = -1.0 if cd < -1.0 else (1.0 if cd > 1.0 else cd)
        if history:
            ts_history = self._track_motion_ts.get(key)
            base_idx = 7
            for horizon_ms in MOTION_HORIZONS_MS:
                cutoff_ms = now_ms - horizon_ms + 1e-9
                reference_index = (
                    bisect_right(ts_history, cutoff_ms) - 1
                    if ts_history is not None
                    else bisect_right(history, cutoff_ms, key=_MOTION_TIMESTAMP) - 1
                )
                if reference_index >= 0:
                    reference = history[reference_index]
                    horizon_dt_ms = now_ms - reference.timestamp_ms
                    if horizon_ms - 1e-9 <= horizon_dt_ms <= MOTION_MAX_GAP_MS:
                        features[base_idx] = 1.0
                        hr = horizon_dt_ms / horizon_ms
                        features[base_idx + 1] = 2.0 if hr > 2.0 else hr
                        inv_dt_s = 1_000.0 / horizon_dt_ms
                        v = (cx - reference.cx) * inv_dt_s * 2.0
                        features[base_idx + 2] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                        v = (cy - reference.cy) * inv_dt_s * 2.0
                        features[base_idx + 3] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                        rw = reference.width if reference.width > 1e-6 else 1e-6
                        v = math.log(safe_width / rw) * inv_dt_s * 0.5
                        features[base_idx + 4] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                        rh = reference.height if reference.height > 1e-6 else 1e-6
                        v = math.log(safe_height / rh) * inv_dt_s * 0.5
                        features[base_idx + 5] = -2.0 if v < -2.0 else (2.0 if v > 2.0 else v)
                base_idx += 6
        state = _TrackMotionState(
            timestamp_ms=now_ms,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            confidence=float(track.confidence),
            association_cost=(
                None
                if track.association_cost is None
                else float(track.association_cost)
            ),
            association_margin=(
                None
                if track.association_margin is None
                else float(track.association_margin)
            ),
        )
        return features, state

    def _append_motion_state_only(
        self,
        *,
        slot_id: str,
        timestamp_ms: float,
        track: PersonTrack,
        frame_size: tuple[int, int],
    ) -> None:
        cx, cy, width, height = self._box_state(track, frame_size)
        now_ms = float(timestamp_ms)
        state = _TrackMotionState(
            timestamp_ms=now_ms,
            cx=cx,
            cy=cy,
            width=width,
            height=height,
            confidence=float(track.confidence),
            association_cost=(
                None if track.association_cost is None else float(track.association_cost)
            ),
            association_margin=(
                None if track.association_margin is None else float(track.association_margin)
            ),
        )
        key = (slot_id, int(track.track_id))
        history = self._track_motion.get(key)
        if history is None:
            history = deque(maxlen=MOTION_HISTORY_MAX_STATES)
            self._track_motion[key] = history
            ts_history = deque(maxlen=MOTION_HISTORY_MAX_STATES)
            self._track_motion_ts[key] = ts_history
        else:
            ts_history = self._track_motion_ts[key]
        history.append(state)
        ts_history.append(now_ms)
        self._track_last_raw[key] = (track, frame_size, now_ms)
        self._track_last_token.pop(key, None)

    def _resolve_last_token(self, key: tuple[str, int]) -> np.ndarray | None:
        cached = self._track_last_token.get(key)
        if cached is not None:
            return cached
        raw = self._track_last_raw.pop(key, None)
        if raw is None:
            return None
        track, frame_size, ts_ms = raw
        history = self._track_motion.get(key)
        ts_history = self._track_motion_ts.get(key)
        popped_state = history.pop() if history else None
        popped_ts = ts_history.pop() if ts_history else None
        try:
            motion, _state = self._motion_features(
                slot_id=key[0],
                timestamp_ms=ts_ms,
                track=track,
                frame_size=frame_size,
            )
        finally:
            if popped_state is not None and history is not None:
                history.append(popped_state)
            if popped_ts is not None and ts_history is not None:
                ts_history.append(popped_ts)
        tok = np.empty(PERSON_DIM, dtype=np.float32)
        tok[:BASE_PERSON_DIM] = scene_people_features((track,), frame_size)[0]
        tok[BASE_PERSON_DIM:] = motion
        self._track_last_token[key] = tok
        return tok

    def endpoint_snapshot(
        self,
        *,
        slot_id: str,
        local_track_id: int,
        at_or_before_ms: float | None = None,
    ) -> _EndpointTrackSnapshot | None:
        """Return one anonymous local endpoint summary from existing motion history."""

        history = self._track_motion.get((str(slot_id), int(local_track_id)))
        if not history:
            return None
        if at_or_before_ms is None:
            eligible = tuple(history)
        else:
            upper_ms = float(at_or_before_ms)
            eligible = tuple(
                state for state in history if state.timestamp_ms <= upper_ms + 1e-9
            )
        if not eligible:
            return None
        latest = eligible[-1]
        target_ms = latest.timestamp_ms - 750.0
        reference = next(
            (
                state
                for state in reversed(eligible[:-1])
                if state.timestamp_ms <= target_ms + 1e-9
            ),
            eligible[0],
        )
        dt_s = max(0.0, latest.timestamp_ms - reference.timestamp_ms) / 1_000.0
        if dt_s <= 1e-9:
            vx_750 = 0.0
            vh_750 = 0.0
        else:
            vx_750 = (latest.cx - reference.cx) / dt_s
            vh_750 = math.log(
                max(latest.height, 1e-6) / max(reference.height, 1e-6)
            ) / dt_s
        return _EndpointTrackSnapshot(
            timestamp_ms=latest.timestamp_ms,
            cx=latest.cx,
            cy=latest.cy,
            height=latest.height,
            confidence=latest.confidence,
            association_cost=latest.association_cost,
            association_margin=latest.association_margin,
            vx_750=vx_750,
            vh_750=vh_750,
            observed_span_ms=max(
                0.0,
                float(latest.timestamp_ms) - float(eligible[0].timestamp_ms),
            ),
        )

    @staticmethod
    def _lifecycle_ids(
        tracker_lifecycle: Mapping[str, Any] | None,
    ) -> tuple[set[int], set[int]]:
        if type(tracker_lifecycle) is dict:
            lifecycle = tracker_lifecycle
        elif isinstance(tracker_lifecycle, Mapping):
            lifecycle = tracker_lifecycle
        else:
            return set(), set()
        active_ids: set[int] = set()
        lost_ids: set[int] = set()
        for name, target in (
            ("active_track_ids", active_ids),
            ("lost_track_ids", lost_ids),
        ):
            values = lifecycle.get(name)
            if type(values) in (list, tuple) or (
                isinstance(values, Sequence) and not isinstance(values, (str, bytes))
            ):
                target.update(int(value) for value in values)
        return active_ids, lost_ids

    def _endpoint_lifecycle_edges(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        tracker_lifecycle: Mapping[str, Any] | None,
        lifecycle_ids: tuple[set[int], set[int]] | None = None,
    ) -> tuple[_EndpointLifecycleEdge, ...]:
        if not self.capture_endpoint_lifecycle:
            return ()
        slot = str(slot_id)
        active_ids, lost_ids = (
            self._lifecycle_ids(tracker_lifecycle)
            if lifecycle_ids is None
            else lifecycle_ids
        )
        if slot not in self._endpoint_initialized_slots:
            self._endpoint_initialized_slots.add(slot)
            self._endpoint_seen_active[slot] = set(active_ids)
            self._endpoint_previous_active[slot] = set(active_ids)
            return ()

        seen = self._endpoint_seen_active.setdefault(slot, set())
        previous_active = self._endpoint_previous_active.setdefault(slot, set())
        events: list[_EndpointLifecycleEdge] = []
        for kind, track_ids in (
            ("birth", sorted(active_ids - seen)),
            ("loss", sorted(lost_ids & previous_active)),
        ):
            for track_id in track_ids:
                snapshot = self.endpoint_snapshot(
                    slot_id=slot,
                    local_track_id=track_id,
                    at_or_before_ms=timestamp_ms,
                )
                if snapshot is None:
                    continue
                events.append(
                    _EndpointLifecycleEdge(
                        kind=kind,
                        slot_id=slot,
                        camera_role=str(camera_role),
                        local_track_id=int(track_id),
                        timestamp_ms=float(timestamp_ms),
                        snapshot=snapshot,
                    )
                )
        seen.update(active_ids)
        self._endpoint_previous_active[slot] = set(active_ids)
        return tuple(events)

    def _pack_endpoint_lifecycle(self, timestamp_ms: float) -> torch.Tensor:
        """Pack sparse local lifecycle edges onto one anonymous causal feature tick."""

        features_per_bucket = (
            HANDOFF_LIFECYCLE_EVENT_FEATURES_PER_BUCKET
            if self.endpoint_lifecycle_geometry
            else LIFECYCLE_EVENT_FEATURES_PER_BUCKET
        )
        output = torch.zeros(
            (
                len(CAMERA_ROLES),
                len(LIFECYCLE_EVENT_KINDS),
                features_per_bucket,
            ),
            dtype=torch.float32,
        )
        grouped: dict[tuple[int, int], list[_EndpointTrackSnapshot]] = {}
        retained: deque[_EndpointLifecycleEdge] = deque(maxlen=128)
        while self._pending_endpoint_lifecycle:
            edge = self._pending_endpoint_lifecycle.popleft()
            if edge.timestamp_ms > float(timestamp_ms) + 1e-9:
                retained.append(edge)
                continue
            role_index = CAMERA_ROLES.index(edge.camera_role)
            kind_index = LIFECYCLE_EVENT_KINDS.index(edge.kind)
            grouped.setdefault((role_index, kind_index), []).append(edge.snapshot)
        self._pending_endpoint_lifecycle = retained

        for (role_index, kind_index), snapshots in grouped.items():
            count = len(snapshots)
            features = []
            for snapshot in snapshots:
                normalized_vx = snapshot.vx_750 / max(float(snapshot.height), 0.05)
                features.append(
                    [
                        float(snapshot.confidence),
                        math.tanh(float(snapshot.association_cost or 0.0)),
                        math.tanh(float(snapshot.association_margin or 0.0)),
                        math.tanh(normalized_vx),
                        math.tanh(float(snapshot.vh_750)),
                    ]
                )
                if self.endpoint_lifecycle_geometry:
                    features[-1].extend((
                        max(-0.25, min(1.25, float(snapshot.cx))),
                        max(-0.25, min(1.25, float(snapshot.cy))),
                        max(0.0, min(1.5, float(snapshot.height))),
                        max(
                            0.0,
                            min(
                                1.0,
                                float(snapshot.observed_span_ms)
                                / HANDOFF_OBSERVED_SPAN_NORMALIZER_MS,
                            ),
                        ),
                    ))
            means = torch.tensor(features, dtype=torch.float32).mean(dim=0)
            output[role_index, kind_index, 0] = min(1.0, count / float(MAX_PEOPLE))
            output[role_index, kind_index, 1:] = means
        return output.flatten()

    def _pack_people(
        self,
        *,
        slot_id: str,
        timestamp_ms: float,
        person_tracks: Sequence[PersonTrack],
        frame_size: tuple[int, int],
        tracker_lifecycle: Mapping[str, Any] | None,
        lifecycle_ids: tuple[set[int], set[int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        active_ids, lost_ids = (
            self._lifecycle_ids(tracker_lifecycle)
            if lifecycle_ids is None
            else lifecycle_ids
        )
        known_ids = active_ids | lost_ids
        slot = str(slot_id)
        if self.retain_retired_tracklets:
            live_keys = {(slot, int(track.track_id)) for track in person_tracks}
            for key in live_keys:
                self._track_seen_lost.discard(key)
            for track_id in lost_ids:
                self._track_seen_lost.add((slot, int(track_id)))

        people = np.zeros((MAX_PEOPLE, PERSON_DIM), dtype=np.float32)
        people_mask = np.zeros(MAX_PEOPLE, dtype=np.bool_)
        if not person_tracks:
            ranked: list[PersonTrack] = []
            active_people = 0
        else:
            if len(person_tracks) > MAX_PEOPLE:
                # Inside doorway is cx->0, outside is cx->1; prioritize the 8 closest when crowded.
                is_inside = slot == "A"
                ranked = sorted(
                    person_tracks,
                    key=lambda track: (
                        (track.bbox[0] + track.bbox[2]) * (0.5 if is_inside else -0.5),
                        -float(track.confidence),
                    ),
                )[:MAX_PEOPLE]
            else:
                ranked = sorted(
                    person_tracks,
                    key=lambda track: (
                        -float(track.confidence),
                        -float(
                            max(0, track.bbox[2] - track.bbox[0])
                            * max(0, track.bbox[3] - track.bbox[1])
                        ),
                    ),
                )
            active_people = len(ranked)
            ranked_ids = (
                {int(track.track_id) for track in ranked}
                if len(person_tracks) > active_people
                else None
            )
            if ranked_ids is not None:
                for track in person_tracks:
                    if int(track.track_id) not in ranked_ids:
                        self._append_motion_state_only(
                            slot_id=slot,
                            timestamp_ms=timestamp_ms,
                            track=track,
                            frame_size=frame_size,
                        )
            motion_rows: list[list[float]] = []
            for track in ranked:
                motion, state = self._motion_features(
                    slot_id=slot,
                    timestamp_ms=timestamp_ms,
                    track=track,
                    frame_size=frame_size,
                )
                key = (slot, int(track.track_id))
                history = self._track_motion.get(key)
                if history is None:
                    history = deque(maxlen=MOTION_HISTORY_MAX_STATES)
                    self._track_motion[key] = history
                    ts_history = deque(maxlen=MOTION_HISTORY_MAX_STATES)
                    self._track_motion_ts[key] = ts_history
                else:
                    ts_history = self._track_motion_ts[key]
                history.append(state)
                ts_history.append(state.timestamp_ms)
                motion_rows.append(motion)
            people[:active_people, :BASE_PERSON_DIM] = scene_people_features(ranked, frame_size)
            people[:active_people, BASE_PERSON_DIM:] = motion_rows
            for idx, track in enumerate(ranked):
                key = (slot, int(track.track_id))
                self._track_last_token[key] = people[idx].copy()
                self._track_last_raw.pop(key, None)
            people_mask[:active_people] = True

        if not self.retain_retired_tracklets:
            if self.retain_lost_tracklets and len(ranked) < MAX_PEOPLE and lost_ids:
                lost_candidates: list[tuple[float, tuple[str, int]]] = []
                for track_id in lost_ids:
                    key = (str(slot_id), int(track_id))
                    history = self._track_motion.get(key)
                    if not history or (key not in self._track_last_token and key not in self._track_last_raw):
                        continue
                    missing_age_ms = max(
                        0.0, float(timestamp_ms) - history[-1].timestamp_ms
                    )
                    if missing_age_ms <= self.lost_tracklet_max_age_ms + 1e-9:
                        lost_candidates.append((missing_age_ms, key))
                lost_candidates.sort(key=lambda row: (row[0], row[1][1]))
                for missing_age_ms, key in lost_candidates[
                    : MAX_PEOPLE - len(ranked)
                ]:
                    resolved = self._resolve_last_token(key)
                    if resolved is None:
                        continue
                    token = resolved.copy()
                    token[BASE_PERSON_DIM] = -1.0
                    token[BASE_PERSON_DIM + 1] = min(
                        2.0, missing_age_ms / 250.0
                    )
                    index = int(np.count_nonzero(people_mask))
                    people[index] = token
                    people_mask[index] = True

            slot_keys = [
                key for key in self._track_motion if key[0] == str(slot_id)
            ]
            if known_ids:
                for key in slot_keys:
                    if key[1] not in known_ids:
                        self._track_motion.pop(key, None)
                        self._track_motion_ts.pop(key, None)
                        self._track_last_token.pop(key, None)
                        self._track_last_raw.pop(key, None)
            else:
                for key in slot_keys:
                    history = self._track_motion[key]
                    if (
                        not history
                        or float(timestamp_ms) - history[-1].timestamp_ms
                        > MOTION_MAX_GAP_MS
                    ):
                        self._track_motion.pop(key, None)
                        self._track_motion_ts.pop(key, None)
                        self._track_last_token.pop(key, None)
                        self._track_last_raw.pop(key, None)
            slot_keys = [
                key for key in self._track_motion if key[0] == str(slot_id)
            ]
            if len(slot_keys) > MAX_TRACK_STATES_PER_SLOT:
                oldest = sorted(
                    slot_keys,
                    key=lambda key: self._track_motion[key][-1].timestamp_ms,
                )[: len(slot_keys) - MAX_TRACK_STATES_PER_SLOT]
                for key in oldest:
                    self._track_motion.pop(key, None)
                    self._track_motion_ts.pop(key, None)
                    self._track_last_token.pop(key, None)
                    self._track_last_raw.pop(key, None)
            return torch.from_numpy(people), torch.from_numpy(people_mask), active_people

        lost_candidates: list[tuple[float, tuple[str, int]]] = []
        if self.retain_lost_tracklets and lost_ids:
            for track_id in lost_ids:
                key = (str(slot_id), int(track_id))
                history = self._track_motion.get(key)
                if not history or (key not in self._track_last_token and key not in self._track_last_raw):
                    continue
                missing_age_ms = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if missing_age_ms <= self.lost_tracklet_max_age_ms + 1e-9:
                    lost_candidates.append((missing_age_ms, key))
        lost_candidates.sort(key=lambda row: (row[0], row[1][1]))

        retired_candidates: list[tuple[float, tuple[str, int]]] = []
        if self.retain_retired_tracklets:
            for key in tuple(self._track_seen_lost):
                if key[0] != slot or key[1] in known_ids:
                    continue
                history = self._track_motion.get(key)
                if not history or (key not in self._track_last_token and key not in self._track_last_raw):
                    self._track_seen_lost.discard(key)
                    continue
                missing_age_ms = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if missing_age_ms <= self.retired_tracklet_max_age_ms + 1e-9:
                    retired_candidates.append((missing_age_ms, key))
                else:
                    self._track_seen_lost.discard(key)
        retired_candidates.sort(key=lambda row: (row[0], row[1][1]))

        retained_keys: set[tuple[str, int]] = set()
        available = MAX_PEOPLE - len(ranked)
        if available > 0:
            for missing_age_ms, key in lost_candidates[:available]:
                resolved = self._resolve_last_token(key)
                if resolved is None:
                    continue
                token = resolved.copy()
                token[BASE_PERSON_DIM] = -1.0
                token[BASE_PERSON_DIM + 1] = min(2.0, missing_age_ms / 250.0)
                index = int(np.count_nonzero(people_mask))
                people[index] = token
                people_mask[index] = True
                retained_keys.add(key)
            available = MAX_PEOPLE - int(np.count_nonzero(people_mask))
        if available > 0:
            for missing_age_ms, key in retired_candidates[:available]:
                resolved = self._resolve_last_token(key)
                if resolved is None:
                    continue
                token = resolved.copy()
                # Motion usability: 0/1 live, -1 tracker-lost, -2 recently retired fragment.
                token[BASE_PERSON_DIM] = -2.0
                token[BASE_PERSON_DIM + 1] = min(2.0, missing_age_ms / 250.0)
                index = int(np.count_nonzero(people_mask))
                people[index] = token
                people_mask[index] = True
                retained_keys.add(key)

        slot_keys = [key for key in self._track_motion if key[0] == str(slot_id)]
        if known_ids:
            for key in slot_keys:
                if key[1] not in known_ids and key not in retained_keys:
                    self._track_motion.pop(key, None)
                    self._track_motion_ts.pop(key, None)
                    self._track_last_token.pop(key, None)
                    self._track_last_raw.pop(key, None)
                    self._track_seen_lost.discard(key)
        else:
            for key in slot_keys:
                history = self._track_motion[key]
                if (
                    key not in retained_keys
                    and
                    not history
                    or key not in retained_keys
                    and float(timestamp_ms) - history[-1].timestamp_ms > MOTION_MAX_GAP_MS
                ):
                    self._track_motion.pop(key, None)
                    self._track_motion_ts.pop(key, None)
                    self._track_last_token.pop(key, None)
                    self._track_last_raw.pop(key, None)
                    self._track_seen_lost.discard(key)
        slot_keys = [key for key in self._track_motion if key[0] == str(slot_id)]
        if len(slot_keys) > MAX_TRACK_STATES_PER_SLOT:
            oldest = sorted(
                slot_keys,
                key=lambda key: self._track_motion[key][-1].timestamp_ms,
            )[: len(slot_keys) - MAX_TRACK_STATES_PER_SLOT]
            for key in oldest:
                self._track_motion.pop(key, None)
                self._track_motion_ts.pop(key, None)
                self._track_last_token.pop(key, None)
                self._track_last_raw.pop(key, None)
                self._track_seen_lost.discard(key)
        return torch.from_numpy(people), torch.from_numpy(people_mask), active_people

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any] | None = None,
    ) -> tuple[_EndpointLifecycleEdge, ...]:
        if camera_role not in CAMERA_ROLES:
            raise ValueError(f"unsupported scene crossing camera role: {camera_role!r}")
        existing = self._latest.get(camera_role)
        if existing is not None and existing.slot_id != slot_id:
            raise ValueError(f"scene crossing role {camera_role!r} changed slots")
        lifecycle_ids = self._lifecycle_ids(tracker_lifecycle)
        people, people_mask, active_people = self._pack_people(
            slot_id=slot_id,
            timestamp_ms=timestamp_ms,
            person_tracks=person_tracks,
            frame_size=frame_size,
            tracker_lifecycle=tracker_lifecycle,
            lifecycle_ids=lifecycle_ids,
        )
        last_emitted = None if existing is None else existing.last_emitted_source_ms
        self._latest[camera_role] = _LatestCamera(
            slot_id=str(slot_id),
            timestamp_ms=float(timestamp_ms),
            people=people,
            people_mask=people_mask,
            active_people=active_people,
            population=len(person_tracks),
            last_emitted_source_ms=last_emitted,
        )
        lifecycle_edges = self._endpoint_lifecycle_edges(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            tracker_lifecycle=tracker_lifecycle,
            lifecycle_ids=lifecycle_ids,
        )
        self._pending_endpoint_lifecycle.extend(lifecycle_edges)
        return lifecycle_edges

    def advance(self, timestamp_ms: float) -> SceneCrossingFrame | None:
        now_ms = float(timestamp_ms)
        if self._next_sample_ms is None:
            self._next_sample_ms = now_ms
        if now_ms + 1e-9 < self._next_sample_ms:
            return None
        # Anchor to requested sample phase so 30 FPS arrival jitter does not drift a 20 Hz clock.
        lateness_ms = max(0.0, now_ms - self._next_sample_ms)
        elapsed_periods = int(math.floor(lateness_ms / SAMPLE_PERIOD_MS + 1e-9)) + 1
        self._next_sample_ms += elapsed_periods * SAMPLE_PERIOD_MS
        people = np.zeros(
            (len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM), dtype=np.float32
        )
        people_mask = np.zeros(
            (len(CAMERA_ROLES), MAX_PEOPLE), dtype=np.bool_
        )
        camera_meta = np.zeros(
            (len(CAMERA_ROLES), CAMERA_META_DIM), dtype=np.float32
        )
        live_counts = [0] * len(CAMERA_ROLES)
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
                people[role_index] = latest.people.numpy()
                people_mask[role_index] = latest.people_mask.numpy()
                live_counts[role_index] = latest.population
            camera_meta[role_index] = (
                [
                    float(available),
                    float(fresh),
                    min(2.0, age_ms / MAX_CAMERA_AGE_MS),
                    float(latest.active_people) / float(MAX_PEOPLE)
                    if available
                    else 0.0,
                ]
            )
            if available:
                latest.last_emitted_source_ms = latest.timestamp_ms
        return SceneCrossingFrame(
            timestamp_ms=now_ms,
            people=torch.from_numpy(people),
            people_mask=torch.from_numpy(people_mask),
            camera_meta=torch.from_numpy(camera_meta),
            lifecycle_events=(
                self._pack_endpoint_lifecycle(now_ms)
                if self.capture_endpoint_lifecycle
                else torch.zeros(
                    HANDOFF_LIFECYCLE_EVENT_DIM
                    if self.endpoint_lifecycle_geometry
                    else LIFECYCLE_EVENT_DIM,
                    dtype=torch.float32,
                )
            ),
            live_counts=tuple(live_counts),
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
        self.probabilities: deque[
            tuple[float, tuple[float, ...], float | tuple[float, float]]
        ] = deque(maxlen=3)
        self.last_peak_ms = [-float("inf")] * len(DIRECTIONS)
        self.last_peak_score: list[float | None] = [None] * len(DIRECTIONS)
        self.valley_score = [float("inf")] * len(DIRECTIONS)

    def observe(
        self,
        timestamp_ms: float,
        event_logits: torch.Tensor,
        *,
        threshold_override: float | tuple[float, float] | None = None,
    ) -> tuple[DecodedCrossing, ...]:
        return self.observe_probabilities(
            timestamp_ms, torch.sigmoid(event_logits.detach().cpu()).tolist(),
            threshold_override=threshold_override,
        )

    def observe_probabilities(
        self,
        timestamp_ms: float,
        probabilities: Sequence[float],
        *,
        threshold_override: float | tuple[float, float] | None = None,
    ) -> tuple[DecodedCrossing, ...]:
        threshold_value = self.threshold if threshold_override is None else threshold_override
        self.probabilities.append((float(timestamp_ms), tuple(probabilities), threshold_value))
        if len(self.probabilities) < 3:
            return ()
        left, middle, right = self.probabilities
        output: list[DecodedCrossing] = []
        for direction_index, direction in enumerate(DIRECTIONS):
            threshold = (
                float(middle[2])
                if isinstance(middle[2], (int, float))
                else float(middle[2][direction_index])
            )
            right_score = float(right[1][direction_index])
            left_score = float(left[1][direction_index])
            peak_score = float(middle[1][direction_index])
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


def _model_for_checkpoint(architecture: Mapping[str, Any], checkpoint_version: str) -> SceneCrossingModel:
    if architecture.get("residual_adapter_kind") is not None:
        raise ValueError("Residual adapter checkpoints are retired")
    experts = architecture.get("direction_experts")
    if experts is None:
        return SceneCrossingModel()
    if checkpoint_version == HISTORY_SET_CHECKPOINT_VERSION:
        if type(experts) is not int or experts != 2:
            raise ValueError("history-set directional checkpoint requires two experts")
        lags = architecture.get("history_set_lags_steps")
        slots = architecture.get("history_set_slots_per_lag")
        if (
            not isinstance(lags, Sequence)
            or isinstance(lags, (str, bytes))
            or type(slots) is not int
        ):
            raise ValueError("history-set directional checkpoint metadata is incomplete")
        return SceneCrossingHistorySetDirectionalModel(
            history_lags_steps=tuple(int(value) for value in lags),
            history_slots_per_lag=int(slots),
        )
    if checkpoint_version in {
        HANDOFF_FIFO_CHECKPOINT_VERSION,
        HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
    }:
        if type(experts) is not int or experts != 2:
            raise ValueError("handoff FIFO directional checkpoint requires two experts")
        return SceneCrossingHandoffFifoDirectionalModel(
            transition_hidden_dim=int(architecture["handoff_transition_hidden_dim"]),
            transition_max_age_ms=float(architecture["handoff_transition_max_age_ms"]),
            ambiguity_gate_policy=(
                HANDOFF_AMBIGUITY_GATE_POLICY
                if checkpoint_version == HANDOFF_AMBIGUITY_CHECKPOINT_VERSION
                else None
            ),
        )
    if checkpoint_version == PHYSICAL_TIME_CHECKPOINT_VERSION:
        if type(experts) is not int or experts != 2:
            raise ValueError("physical-time directional checkpoint requires two experts")
        return SceneCrossingPhysicalTimeDirectionalModel(
            base_period_ms=float(
                architecture.get("temporal_base_period_ms", SAMPLE_PERIOD_MS)
            ),
        )
    if (
        type(experts) is not int
        or experts != 2
        or checkpoint_version not in {
            V46_CHECKPOINT_VERSION,
            RETIRED_MEMORY_CHECKPOINT_VERSION,
        }
    ):
        raise ValueError("directional scene checkpoint requires two V46/V56 experts")
    return SceneCrossingDirectionalModel()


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
    checkpoint_version = payload.get("checkpoint_version")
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
    if checkpoint_version in {
        V46_CHECKPOINT_VERSION,
        PHYSICAL_TIME_CHECKPOINT_VERSION,
        HISTORY_SET_CHECKPOINT_VERSION,
        HANDOFF_FIFO_CHECKPOINT_VERSION,
        HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
    }:
        expected.update({
            "lost_tracklet_policy": V46_LOST_TRACKLET_POLICY,
            "lost_tracklet_max_age_ms": LOST_TRACKLET_MAX_AGE_MS,
        })
    elif checkpoint_version == RETIRED_MEMORY_CHECKPOINT_VERSION:
        expected.update({
            "lost_tracklet_policy": RETIRED_MEMORY_TRACKLET_POLICY,
            "lost_tracklet_max_age_ms": LOST_TRACKLET_MAX_AGE_MS,
            "retired_tracklet_max_age_ms": RETIRED_TRACKLET_MAX_AGE_MS,
        })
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
    retired_direction_policy = architecture.get("retired_memory_direction_policy")
    if retired_direction_policy is not None and (
        checkpoint_version != RETIRED_MEMORY_CHECKPOINT_VERSION
        or architecture.get("direction_experts") != 2
        or retired_direction_policy != RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY
    ):
        mismatches["retired_memory_direction_policy"] = {
            "expected": (
                RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY
                if checkpoint_version == RETIRED_MEMORY_CHECKPOINT_VERSION
                and architecture.get("direction_experts") == 2
                else None
            ),
            "actual": retired_direction_policy,
        }
    if checkpoint_version not in {
        V46_CHECKPOINT_VERSION,
        PHYSICAL_TIME_CHECKPOINT_VERSION,
        RETIRED_MEMORY_CHECKPOINT_VERSION,
        HISTORY_SET_CHECKPOINT_VERSION,
        HANDOFF_FIFO_CHECKPOINT_VERSION,
        HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
        LEGACY_CHECKPOINT_VERSION,
    }:
        mismatches["checkpoint_version"] = {
            "expected": [
                LEGACY_CHECKPOINT_VERSION,
                V46_CHECKPOINT_VERSION,
                PHYSICAL_TIME_CHECKPOINT_VERSION,
                RETIRED_MEMORY_CHECKPOINT_VERSION,
                HISTORY_SET_CHECKPOINT_VERSION,
                HANDOFF_FIFO_CHECKPOINT_VERSION,
                HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
            ],
            "actual": checkpoint_version,
        }
    if checkpoint_version == PHYSICAL_TIME_CHECKPOINT_VERSION:
        if architecture.get("temporal_indexing") != PHYSICAL_TIME_TEMPORAL_INDEXING:
            mismatches["temporal_indexing"] = {
                "expected": PHYSICAL_TIME_TEMPORAL_INDEXING,
                "actual": architecture.get("temporal_indexing"),
            }
        base_period = architecture.get("temporal_base_period_ms")
        if (
            not isinstance(base_period, (int, float))
            or not math.isfinite(float(base_period))
            or float(base_period) <= 0.0
        ):
            mismatches["temporal_base_period_ms"] = {
                "expected": "positive finite float",
                "actual": base_period,
            }
    if checkpoint_version == HISTORY_SET_CHECKPOINT_VERSION:
        history_expected = {
            "history_set_policy": HISTORY_SET_POLICY,
        }
        history_mismatches = {
            key: {"expected": value, "actual": architecture.get(key)}
            for key, value in history_expected.items()
            if architecture.get(key) != value
        }
        lags = architecture.get("history_set_lags_steps")
        slots = architecture.get("history_set_slots_per_lag")
        if (
            not isinstance(lags, Sequence)
            or isinstance(lags, (str, bytes))
            or not lags
            or any(type(value) is not int or value < 1 for value in lags)
            or list(sorted(set(lags))) != list(lags)
        ):
            history_mismatches["history_set_lags_steps"] = {
                "expected": "unique positive increasing integers",
                "actual": lags,
            }
        if type(slots) is not int or slots < 1:
            history_mismatches["history_set_slots_per_lag"] = {
                "expected": "positive integer",
                "actual": slots,
            }
        mismatches.update(history_mismatches)
    if checkpoint_version in {
        HANDOFF_FIFO_CHECKPOINT_VERSION,
        HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
    }:
        handoff_expected = {
            "handoff_fifo_policy": HANDOFF_FIFO_POLICY,
            "handoff_lifecycle_geometry_policy": HANDOFF_LIFECYCLE_GEOMETRY_POLICY,
            "handoff_lifecycle_event_dim": HANDOFF_LIFECYCLE_EVENT_DIM,
            "handoff_transition_max_age_ms": HANDOFF_TRANSITION_MAX_AGE_MS,
            "handoff_ambiguity_gate_policy": (
                HANDOFF_AMBIGUITY_GATE_POLICY
                if checkpoint_version == HANDOFF_AMBIGUITY_CHECKPOINT_VERSION
                else None
            ),
        }
        handoff_mismatches = {
            key: {"expected": value, "actual": architecture.get(key)}
            for key, value in handoff_expected.items()
            if architecture.get(key) != value
        }
        hidden = architecture.get("handoff_transition_hidden_dim")
        if type(hidden) is not int or hidden < 1:
            handoff_mismatches["handoff_transition_hidden_dim"] = {
                "expected": "positive integer",
                "actual": hidden,
            }
        mismatches.update(handoff_mismatches)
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
    model = _model_for_checkpoint(architecture, checkpoint_version)
    model.load_state_dict(state_dict)
    if (
        isinstance(model, SceneCrossingDirectionalModel)
        and retired_direction_policy == RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY
    ):
        model.entry_excludes_retired_tracklets = True
    model.eval()
    metadata = dict(payload)
    metadata["architecture"] = dict(architecture)
    metadata["training"] = dict(training)
    assert thresholds is not None
    metadata["thresholds"] = [
        [float(value) for value in row] for row in thresholds
    ]
    return model, metadata, _sha256(target)


class SceneCrossingSettlement:
    """The same bounded event counting for live inference and calibration."""

    settle_ms = EVENT_SUPPORT_MAX_DELAY_MS

    def __init__(self, *, run_id: str, thresholds: tuple[tuple[float, float], ...], peak_prominence: float) -> None:
        self.run_id = str(run_id)
        self.thresholds = thresholds
        self.peak_prominence = float(peak_prominence)
        self.decoders = tuple(
            SceneCrossingDecoder(
                thresholds,
                peak_prominence=self.peak_prominence,
            )
            for thresholds in self.thresholds
        )
        self._events: deque[dict[str, Any]] = deque(maxlen=256)
        self._last_live_count = [0] * len(CAMERA_ROLES)
        self._next_support_edge_id = 0
        self._support_arrival_edges: list[deque[tuple[int, float, int]]] = [
            deque(maxlen=128) for _ in CAMERA_ROLES
        ]
        self._support_departure_edges: list[deque[tuple[int, float, int]]] = [
            deque(maxlen=128) for _ in CAMERA_ROLES
        ]
        self._masked_replacement_departure_edges: list[
            deque[tuple[int, float, int]]
        ] = [deque(maxlen=128) for _ in CAMERA_ROLES]
        self._masked_replacement_edge_ids: set[int] = set()
        self._birth_backed_arrival_edge_ids: set[int] = set()
        self._pending_support_endpoint_edges: dict[
            tuple[int, str], deque[_EndpointLifecycleEdge]
        ] = {
            (role_index, kind): deque(maxlen=64)
            for role_index in range(len(CAMERA_ROLES))
            for kind in ("arrival", "departure")
        }
        self._support_edge_endpoint: dict[int, _EndpointTrackSnapshot] = {}
        self._support_edge_lifecycle: dict[int, _EndpointLifecycleEdge] = {}
        self._support_edge_history: deque[dict[str, Any]] = deque(maxlen=64)
        self._consumed_support_edge_count = [dict() for _ in DIRECTIONS]
        self._pending_support_events: deque[tuple[int, DecodedCrossing]] = deque()
        self._support_deferred_total = 0
        self._support_confirmed_total = 0
        self._support_expired_total = 0
        self._counterflow_confirmed_total = 0
        self._support_decision_history: deque[dict[str, Any]] = deque(maxlen=32)
        self._event_count = 0

    def _append_support_edge(
        self,
        *,
        role_index: int,
        kind: str,
        timestamp_ms: float,
        capacity: int,
        endpoint_snapshot: _EndpointTrackSnapshot | None = None,
        endpoint_edge: _EndpointLifecycleEdge | None = None,
        masked_replacement: bool = False,
        birth_backed: bool = False,
    ) -> None:
        if capacity <= 0:
            return
        if birth_backed and kind != "arrival":
            raise ValueError("birth-backed support is destination-arrival only")
        if masked_replacement:
            if kind != "departure":
                raise ValueError("masked replacement support is source-departure only")
            edges = self._masked_replacement_departure_edges[role_index]
        elif kind == "arrival":
            edges = self._support_arrival_edges[role_index]
        elif kind == "departure":
            edges = self._support_departure_edges[role_index]
        else:
            raise ValueError(f"unsupported support edge kind: {kind!r}")

        stale_edge_id = edges[0][0] if len(edges) == edges.maxlen else None
        edge_id = self._next_support_edge_id
        self._next_support_edge_id += 1
        edges.append((edge_id, float(timestamp_ms), int(capacity)))
        row: dict[str, Any] = {
            "edge_id": int(edge_id),
            "role": CAMERA_ROLES[int(role_index)],
            "kind": str(kind),
            "timestamp_ms": round(float(timestamp_ms), 3),
            "capacity": int(capacity),
        }
        if masked_replacement:
            self._masked_replacement_edge_ids.add(int(edge_id))
            row["origin"] = "masked_one_for_one_local_replacement"
        if birth_backed:
            self._birth_backed_arrival_edge_ids.add(int(edge_id))
            row["birth_backed"] = True
        if endpoint_edge is not None:
            endpoint_snapshot = endpoint_edge.snapshot
            self._support_edge_lifecycle[int(edge_id)] = endpoint_edge
            row["endpoint_slot_id"] = endpoint_edge.slot_id
            row["endpoint_track_id"] = int(endpoint_edge.local_track_id)
        if endpoint_snapshot is not None:
            self._support_edge_endpoint[int(edge_id)] = endpoint_snapshot
            row["endpoint_observed_span_ms"] = round(
                float(endpoint_snapshot.observed_span_ms),
                3,
            )
            row["endpoint_abs_normalized_vx_750"] = round(
                abs(float(endpoint_snapshot.vx_750))
                / max(float(endpoint_snapshot.height), 0.05),
                6,
            )
            row["endpoint_vh_750"] = round(float(endpoint_snapshot.vh_750), 6)
        self._support_edge_history.append(row)
        if stale_edge_id is not None:
            self._masked_replacement_edge_ids.discard(int(stale_edge_id))
            self._birth_backed_arrival_edge_ids.discard(int(stale_edge_id))
            self._support_edge_endpoint.pop(int(stale_edge_id), None)
            self._support_edge_lifecycle.pop(int(stale_edge_id), None)
            for consumed in self._consumed_support_edge_count:
                consumed.pop(int(stale_edge_id), None)

    def _record_support_endpoint_lifecycle(
        self,
        edges: Sequence[_EndpointLifecycleEdge],
    ) -> None:
        for edge in edges:
            role_index = CAMERA_ROLES.index(edge.camera_role)
            if edge.kind == "birth":
                kind = "arrival"
            elif edge.kind == "loss":
                kind = "departure"
            else:
                continue
            self._pending_support_endpoint_edges[(role_index, kind)].append(edge)

    def _drain_support_endpoint_lifecycle(
        self,
        *,
        role_index: int,
        timestamp_ms: float,
    ) -> tuple[tuple[_EndpointLifecycleEdge, ...], tuple[_EndpointLifecycleEdge, ...]]:
        """Consume local lifecycle edges reflected by one sampled live count.

        Count support remains anonymous. Endpoint motion is attached only when
        a sampled count delta has one unambiguous matching local transition.
        Older/multi-transition cases intentionally fall back to count-only
        support instead of guessing which local track caused the delta.
        """

        upper_ms = float(timestamp_ms)
        lower_ms = upper_ms - EVENT_SUPPORT_ENDPOINT_MAX_AGE_MS
        drained: dict[str, tuple[_EndpointLifecycleEdge, ...]] = {}
        for kind in ("arrival", "departure"):
            queue = self._pending_support_endpoint_edges[(int(role_index), kind)]
            eligible: list[_EndpointLifecycleEdge] = []
            retained: deque[_EndpointLifecycleEdge] = deque(maxlen=queue.maxlen)
            while queue:
                edge = queue.popleft()
                if edge.timestamp_ms > upper_ms + 1e-9:
                    retained.append(edge)
                elif edge.timestamp_ms >= lower_ms - 1e-9:
                    eligible.append(edge)
            queue.extend(retained)
            drained[kind] = tuple(eligible)
        return drained["arrival"], drained["departure"]

    @staticmethod
    def _unambiguous_support_edge(
        *,
        capacity: int,
        matching: Sequence[_EndpointLifecycleEdge],
        opposing: Sequence[_EndpointLifecycleEdge],
    ) -> _EndpointLifecycleEdge | None:
        if int(capacity) != 1 or len(matching) != 1 or opposing:
            return None
        return matching[0]

    def _record_support(self, frame: SceneCrossingFrame) -> None:
        """Record anonymous live-count transitions, not persistent occupancy.

        A crossing settlement needs a source-camera departure and a
        destination-camera arrival. Persistent occupancy is intentionally not
        reusable support: after one person exits while another person remains
        inside, the outside person merely staying visible cannot later confirm
        a false entry when the unrelated inside track reacquires.
        """

        timestamp_ms = float(frame.timestamp_ms)
        counts = (tuple(min(MAX_PEOPLE, value) for value in frame.live_counts)
                  if frame.live_counts is not None else
                  tuple(round(value * MAX_PEOPLE) for value in frame.camera_meta[:, 3].tolist()))
        for role_index in range(len(CAMERA_ROLES)):
            arrivals, departures = self._drain_support_endpoint_lifecycle(
                role_index=role_index,
                timestamp_ms=timestamp_ms,
            )
            live_count = counts[role_index]
            previous_count = int(self._last_live_count[role_index])
            delta = live_count - previous_count
            if delta > 0:
                self._append_support_edge(
                    role_index=role_index,
                    kind="arrival",
                    timestamp_ms=timestamp_ms,
                    capacity=delta,
                    birth_backed=(len(arrivals) == int(delta) and not departures),
                    endpoint_edge=self._unambiguous_support_edge(
                        capacity=delta,
                        matching=arrivals,
                        opposing=departures,
                    ),
                )
            elif delta < 0:
                self._append_support_edge(
                    role_index=role_index,
                    kind="departure",
                    timestamp_ms=timestamp_ms,
                    capacity=-delta,
                    endpoint_edge=self._unambiguous_support_edge(
                        capacity=-delta,
                        matching=departures,
                        opposing=arrivals,
                    ),
                )
            elif len(arrivals) == 1 and len(departures) == 1:
                # Track simultaneous track loss+birth even when net occupancy stays flat.
                self._append_support_edge(
                    role_index=role_index,
                    kind="departure",
                    timestamp_ms=timestamp_ms,
                    capacity=1,
                    endpoint_edge=departures[0],
                    masked_replacement=True,
                )
            self._last_live_count[role_index] = live_count

    def _source_support_motion_compatible(
        self,
        *,
        direction: str,
        source_edge_id: int,
    ) -> bool:
        if direction != "entry":
            return True
        endpoint = self._support_edge_endpoint.get(int(source_edge_id))
        if endpoint is None:
            return True
        abs_normalized_vx = abs(float(endpoint.vx_750)) / max(
            float(endpoint.height), 0.05
        )
        return (
            abs_normalized_vx
            < EVENT_SUPPORT_ENTRY_SOURCE_MAX_ABS_NORMALIZED_VX - 1e-9
        )

    def _support_role_quantization_compatible(
        self,
        *,
        evidence_timestamp_ms: float,
        source_ms: float,
        destination_ms: float,
        destination_edge_id: int,
    ) -> bool:
        """Use extra clock slack only with a genuine destination birth.

        The normal semantic role slack remains count-based. The extra one-model-
        sample tolerance exists only for independent clock quantization, so it
        needs stronger causal evidence than a bare count increase. This keeps a
        destination reacquisition from pairing with an unrelated source loss.
        """
        evidence_ms = float(evidence_timestamp_ms)
        uses_extra_slack = (
            float(source_ms)
            > evidence_ms + EVENT_SUPPORT_ROLE_SLACK_MS + 1e-9
            or float(destination_ms)
            < evidence_ms - EVENT_SUPPORT_ROLE_SLACK_MS - 1e-9
        )
        return (
            not uses_extra_slack
            or int(destination_edge_id) in self._birth_backed_arrival_edge_ids
        )

    @staticmethod
    def _support_roles(direction: str) -> tuple[int, int]:
        if direction == "entry":
            return 1, 0
        if direction == "exit":
            return 0, 1
        raise ValueError(f"unsupported scene crossing direction: {direction!r}")

    def _cross_camera_support_pair(
        self,
        *,
        direction: str,
        evidence_timestamp_ms: float,
        confidence: float,
        now_ms: float,
    ) -> tuple[float, int, float, int] | None:
        start_ms = float(evidence_timestamp_ms) - EVENT_SUPPORT_LOOKBACK_MS
        end_ms = float(evidence_timestamp_ms) + EVENT_SUPPORT_MAX_DELAY_MS
        if now_ms > end_ms + 1e-9:
            return None
        source_role, destination_role = self._support_roles(direction)
        upper_ms = min(float(now_ms), end_ms)
        role_slack_ms = (
            EVENT_SUPPORT_ROLE_SLACK_MS + EVENT_SUPPORT_ROLE_QUANTIZATION_MS
        )
        source_upper_ms = min(
            upper_ms,
            float(evidence_timestamp_ms) + role_slack_ms,
        )
        destination_lower_ms = max(
            start_ms,
            float(evidence_timestamp_ms) - role_slack_ms,
        )
        direction_index = DIRECTIONS.index(direction)

        consumed = self._consumed_support_edge_count[direction_index]

        def available_edges(
            edges: Sequence[tuple[int, float, int]],
            *,
            lower_ms: float,
            upper_ms: float,
        ) -> list[tuple[float, int]]:
            available: list[tuple[float, int]] = []
            for edge_id, timestamp_ms, capacity in edges:
                if not (lower_ms - 1e-9 <= timestamp_ms <= upper_ms + 1e-9):
                    continue
                remaining = int(capacity) - int(consumed.get(int(edge_id), 0))
                if remaining > 0:
                    available.append((float(timestamp_ms), int(edge_id)))
            return available

        source_events = available_edges(
            self._support_departure_edges[source_role],
            lower_ms=start_ms,
            upper_ms=source_upper_ms,
        )
        destination_events = available_edges(
            self._support_arrival_edges[destination_role],
            lower_ms=destination_lower_ms,
            upper_ms=upper_ms,
        )
        if not destination_events:
            return None
        if not source_events:
            source_events = available_edges(
                self._masked_replacement_departure_edges[source_role],
                lower_ms=start_ms,
                upper_ms=source_upper_ms,
            )
        if not source_events:
            return None
        for destination_ms, destination_edge_id in destination_events:
            eligible_sources = [
                (source_ms, source_edge_id)
                for source_ms, source_edge_id in source_events
                if source_ms <= destination_ms + 1e-9
            ]
            if eligible_sources:
                source_ms, source_edge_id = max(
                    eligible_sources, key=lambda event: event[0]
                )
                if not self._source_support_motion_compatible(
                    direction=direction,
                    source_edge_id=source_edge_id,
                ):
                    continue
                if not self._support_role_quantization_compatible(
                    evidence_timestamp_ms=evidence_timestamp_ms,
                    source_ms=source_ms,
                    destination_ms=destination_ms,
                    destination_edge_id=destination_edge_id,
                ):
                    continue
                if (
                    float(evidence_timestamp_ms) - source_ms
                    > EVENT_SUPPORT_MAX_DELAY_MS + 1e-9
                ):
                    prior_source_departure = any(
                        int(edge_id) != int(source_edge_id)
                        and source_ms - EVENT_SUPPORT_EXTENDED_SOURCE_STABILITY_MS - 1e-9
                        <= departure_ms
                        < source_ms - 1e-9
                        for edge_id, departure_ms, _capacity in self._support_departure_edges[
                            source_role
                        ]
                    )
                    if prior_source_departure:
                        continue
                return (
                    source_ms,
                    source_edge_id,
                    destination_ms,
                    destination_edge_id,
                )
        return None

    def _consume_support_pair(
        self,
        *,
        direction: str,
        source_ms: float,
        source_edge_id: int,
        destination_ms: float,
        destination_edge_id: int,
    ) -> None:
        direction_index = DIRECTIONS.index(direction)
        del source_ms, destination_ms
        consumed = self._consumed_support_edge_count[direction_index]
        for edge_id in (int(source_edge_id), int(destination_edge_id)):
            consumed[edge_id] = int(consumed.get(edge_id, 0)) + 1

    def _emit_decoded(
        self,
        *,
        lane_index: int,
        decoded: DecodedCrossing,
        emitted_at_ms: float,
        event_timestamp_ms: float | None = None,
        support_pair: tuple[float, int, float, int] | None = None,
    ) -> None:
        resolved_timestamp_ms = (
            float(decoded.evidence_timestamp_ms)
            if event_timestamp_ms is None
            else float(event_timestamp_ms)
        )
        source: dict[str, Any] | None = None
        arrival: dict[str, Any] | None = None
        if support_pair is not None:
            source_role, destination_role = self._support_roles(decoded.direction)
            source = self._support_endpoint_payload(
                role_index=source_role,
                edge_id=int(support_pair[1]),
                timestamp_ms=float(support_pair[0]),
            )
            arrival = self._support_endpoint_payload(
                role_index=destination_role,
                edge_id=int(support_pair[3]),
                timestamp_ms=float(support_pair[2]),
            )
        payload = {
            "event_id": f"passage:{self.run_id}:{self._event_count}",
            "revision": 1,
            "direction": decoded.direction,
            "status": "confirmed",
            "timestamp_ms": round(resolved_timestamp_ms, 3),
            "emitted_at_ms": round(float(emitted_at_ms), 3),
            "identity_label": None,
            "confidence": round(decoded.confidence, 6),
            "reason": "joint_scene_crossing",
            "settlement": "joint_scene",
            "corroborating_evidence_ids": [],
            "source": source,
            "arrival": arrival,
            "evidence_ids": [
                f"{self.run_id}:joint-scene:{EVENT_LANES[lane_index]}:"
                f"{self._event_count}:0"
            ],
        }
        self._events.append(payload)
        self._event_count += 1

    def _support_endpoint_payload(
        self,
        *,
        role_index: int,
        edge_id: int,
        timestamp_ms: float,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "camera_role": CAMERA_ROLES[int(role_index)],
            "evidence_timestamp_ms": round(float(timestamp_ms), 3),
        }
        lifecycle = self._support_edge_lifecycle.get(int(edge_id))
        if lifecycle is not None:
            payload["slot_id"] = lifecycle.slot_id
            payload["track_id"] = int(lifecycle.local_track_id)
        return payload

    @staticmethod
    def _support_event_timestamp_ms(
        decoded: DecodedCrossing,
        support_pair: tuple[float, int, float, int],
    ) -> float:
        """Keep a plausible neural time, otherwise place it inside the handoff.

        A deferred neural peak can precede the physical handoff because it is
        allowed to wait for later corroborating camera-local count edges. If its
        timestamp already falls between the observed source departure and
        destination arrival, preserve it. Otherwise use the handoff midpoint so
        the final confirmed event cannot predate or postdate its physical support.
        """

        source_ms = float(support_pair[0])
        destination_ms = float(support_pair[2])
        lower_ms = min(source_ms, destination_ms)
        upper_ms = max(source_ms, destination_ms)
        evidence_ms = float(decoded.evidence_timestamp_ms)
        if lower_ms - 1e-9 <= evidence_ms <= upper_ms + 1e-9:
            return evidence_ms
        return 0.5 * (source_ms + destination_ms)

    def _record_support_decision(
        self,
        *,
        status: str,
        lane_index: int,
        decoded: DecodedCrossing,
        now_ms: float,
        support_pair: tuple[float, int, float, int] | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "status": str(status),
            "lane": EVENT_LANES[int(lane_index)],
            "direction": decoded.direction,
            "confidence": round(float(decoded.confidence), 6),
            "evidence_timestamp_ms": round(float(decoded.evidence_timestamp_ms), 3),
            "decision_timestamp_ms": round(float(decoded.decision_timestamp_ms), 3),
            "observed_at_ms": round(float(now_ms), 3),
        }
        if support_pair is not None:
            source_gap_ms = max(
                0.0,
                float(decoded.evidence_timestamp_ms) - float(support_pair[0]),
            )
            row["source_departure_ms"] = round(float(support_pair[0]), 3)
            row["destination_arrival_ms"] = round(float(support_pair[2]), 3)
            row["source_to_evidence_gap_ms"] = round(source_gap_ms, 3)
            row["extended_source_history"] = (
                source_gap_ms > EVENT_SUPPORT_MAX_DELAY_MS + 1e-9
            )
            if int(support_pair[1]) in self._masked_replacement_edge_ids:
                row["support_origin"] = "masked_one_for_one_local_replacement_source"
        self._support_decision_history.append(row)

    def _settle_pending_support(self, now_ms: float) -> None:
        if not self._pending_support_events:
            return
        retained: deque[tuple[int, DecodedCrossing]] = deque()
        while self._pending_support_events:
            lane_index, decoded = self._pending_support_events.popleft()
            deadline_ms = decoded.evidence_timestamp_ms + EVENT_SUPPORT_MAX_DELAY_MS
            if now_ms > deadline_ms + 1e-9:
                self._support_expired_total += 1
                self._record_support_decision(
                    status="expired",
                    lane_index=lane_index,
                    decoded=decoded,
                    now_ms=now_ms,
                )
                continue
            support_pair = self._cross_camera_support_pair(
                direction=decoded.direction,
                evidence_timestamp_ms=decoded.evidence_timestamp_ms,
                confidence=decoded.confidence,
                now_ms=now_ms,
            )
            if support_pair is not None:
                self._emit_decoded(
                    lane_index=lane_index,
                    decoded=decoded,
                    emitted_at_ms=now_ms,
                    event_timestamp_ms=self._support_event_timestamp_ms(
                        decoded, support_pair
                    ),
                    support_pair=support_pair,
                )
                self._consume_support_pair(
                    direction=decoded.direction,
                    source_ms=support_pair[0],
                    source_edge_id=support_pair[1],
                    destination_ms=support_pair[2],
                    destination_edge_id=support_pair[3],
                )
                self._support_confirmed_total += 1
                self._record_support_decision(
                    status="confirmed_after_defer",
                    lane_index=lane_index,
                    decoded=decoded,
                    now_ms=now_ms,
                    support_pair=support_pair,
                )
                continue
            retained.append((lane_index, decoded))
        self._pending_support_events = retained

    def _pop_counterflow_peer(
        self,
        *,
        lane_index: int,
        decoded: DecodedCrossing,
        now_ms: float,
    ) -> DecodedCrossing | None:
        """Consume one unsupported opposite peak representing net-zero flow.

        Count edges encode occupancy change. They are intentionally absent when
        one anonymous person enters while another exits and camera occupancy is
        conserved. In that specific case, near-simultaneous opposite decoded
        peaks can corroborate each other without introducing identity.
        """

        retained: deque[tuple[int, DecodedCrossing]] = deque()
        peer: DecodedCrossing | None = None
        while self._pending_support_events:
            pending_lane, pending = self._pending_support_events.popleft()
            is_candidate = (
                peer is None
                and int(pending_lane) == int(lane_index)
                and pending.direction != decoded.direction
                and abs(
                    float(pending.evidence_timestamp_ms)
                    - float(decoded.evidence_timestamp_ms)
                )
                <= EVENT_SUPPORT_COUNTERFLOW_PAIR_MAX_GAP_MS + 1e-9
            )
            if is_candidate:
                pending_support = self._cross_camera_support_pair(
                    direction=pending.direction,
                    evidence_timestamp_ms=pending.evidence_timestamp_ms,
                    confidence=pending.confidence,
                    now_ms=now_ms,
                )
                if pending_support is None:
                    peer = pending
                    continue
            retained.append((pending_lane, pending))
        self._pending_support_events = retained
        return peer

    def _emit_counterflow_pair(
        self,
        *,
        lane_index: int,
        first: DecodedCrossing,
        second: DecodedCrossing,
        now_ms: float,
    ) -> None:
        for decoded, status in (
            (first, "confirmed_counterflow_after_defer"),
            (second, "confirmed_counterflow_pair"),
        ):
            self._emit_decoded(
                lane_index=lane_index,
                decoded=decoded,
                emitted_at_ms=now_ms,
            )
            self._record_support_decision(
                status=status,
                lane_index=lane_index,
                decoded=decoded,
                now_ms=now_ms,
            )
        self._counterflow_confirmed_total += 2

    def _accept_or_defer(
        self,
        *,
        lane_index: int,
        decoded: DecodedCrossing,
        now_ms: float,
    ) -> None:
        support_pair = self._cross_camera_support_pair(
            direction=decoded.direction,
            evidence_timestamp_ms=decoded.evidence_timestamp_ms,
            confidence=decoded.confidence,
            now_ms=now_ms,
        )
        if support_pair is not None:
            self._emit_decoded(
                lane_index=lane_index,
                decoded=decoded,
                emitted_at_ms=decoded.decision_timestamp_ms,
                support_pair=support_pair,
            )
            self._consume_support_pair(
                direction=decoded.direction,
                source_ms=support_pair[0],
                source_edge_id=support_pair[1],
                destination_ms=support_pair[2],
                destination_edge_id=support_pair[3],
            )
            self._support_confirmed_total += 1
            self._record_support_decision(
                status="confirmed",
                lane_index=lane_index,
                decoded=decoded,
                now_ms=now_ms,
                support_pair=support_pair,
            )
            return
        peer = self._pop_counterflow_peer(
            lane_index=lane_index,
            decoded=decoded,
            now_ms=now_ms,
        )
        if peer is not None:
            self._emit_counterflow_pair(
                lane_index=lane_index,
                first=peer,
                second=decoded,
                now_ms=now_ms,
            )
            return
        self._pending_support_events.append((lane_index, decoded))
        self._support_deferred_total += 1
        self._record_support_decision(
            status="deferred",
            lane_index=lane_index,
            decoded=decoded,
            now_ms=now_ms,
        )

    def settle_frame(self, frame: SceneCrossingFrame, probabilities: Sequence[Sequence[float]]) -> None:
        self._record_support(frame)
        self._settle_pending_support(float(frame.timestamp_ms))
        for lane_index, decoder in enumerate(self.decoders):
            for decoded in decoder.observe_probabilities(
                frame.timestamp_ms,
                tuple(row[lane_index] for row in probabilities),
            ):
                self._accept_or_defer(
                    lane_index=lane_index,
                    decoded=decoded,
                    now_ms=float(frame.timestamp_ms),
                )

    def flush(self, timestamp_ms: float) -> None:
        """Advance bounded settlement state without fabricating a model frame."""

        self._settle_pending_support(float(timestamp_ms))

class SceneCrossingRuntime(SceneCrossingSettlement):
    """Bounded continuous runtime for one anonymous two-camera event model."""

    settle_ms = EVENT_SUPPORT_MAX_DELAY_MS

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        checkpoint_path = kwargs.get("checkpoint_path")
        if checkpoint_path is not None and cls is SceneCrossingRuntime:
            try:
                header = torch.load(
                    Path(checkpoint_path).expanduser().resolve(),
                    map_location="cpu",
                    weights_only=True,
                )
                if (
                    isinstance(header, Mapping)
                    and header.get("checkpoint_version") == "track-pair-v1"
                ):
                    from pipeline.passage.track_pair import TrackPairRuntime

                    return TrackPairRuntime(
                        checkpoint_path=checkpoint_path,
                        run_id=str(kwargs.get("run_id", "track-pair")),
                        candidate_id=kwargs.get("candidate_id"),
                    )
                if (
                    isinstance(header, Mapping)
                    and header.get("checkpoint_version") == "dual-passage-v1"
                ):
                    from pipeline.passage.dual_passage import DualPassageRuntime

                    return DualPassageRuntime(
                        checkpoint_path=checkpoint_path,
                        run_id=str(kwargs.get("run_id", "dual-passage")),
                        candidate_id=kwargs.get("candidate_id"),
                    )
                if (
                    isinstance(header, Mapping)
                    and header.get("checkpoint_version") == "doorway-flow-v1"
                ):
                    from pipeline.passage.doorway_flow import DoorwayFlowRuntime

                    return DoorwayFlowRuntime(
                        checkpoint_path=checkpoint_path,
                        run_id=str(kwargs.get("run_id", "doorway-flow")),
                        candidate_id=kwargs.get("candidate_id"),
                    )
            except Exception:
                pass
        return super().__new__(cls)

    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        run_id: str,
        candidate_id: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        self.model, self.metadata, self.model_sha256 = load_scene_crossing_checkpoint(
            self.checkpoint_path
        )
        self.model._jit_cache_id = self.model_sha256
        self.run_id = str(run_id)
        self.candidate_id = str(
            candidate_id or f"scene-crossing-{self.model_sha256[:12]}"
        )
        self.thresholds = tuple(
            tuple(float(value) for value in row)
            for row in self.metadata["thresholds"]
        )
        self.peak_prominence = float(self.metadata["architecture"]["peak_prominence"])
        checkpoint_version = self.metadata["checkpoint_version"]
        architecture = self.metadata["architecture"]
        self.features = SceneCrossingFeatureStream(
            retain_lost_tracklets=checkpoint_version in {
                V46_CHECKPOINT_VERSION,
                PHYSICAL_TIME_CHECKPOINT_VERSION,
                RETIRED_MEMORY_CHECKPOINT_VERSION,
                HISTORY_SET_CHECKPOINT_VERSION,
                HANDOFF_FIFO_CHECKPOINT_VERSION,
                HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
            },
            retain_retired_tracklets=(
                checkpoint_version == RETIRED_MEMORY_CHECKPOINT_VERSION
            ),
            lost_tracklet_max_age_ms=float(
                architecture.get("lost_tracklet_max_age_ms", LOST_TRACKLET_MAX_AGE_MS)
            ),
            retired_tracklet_max_age_ms=float(
                architecture.get(
                    "retired_tracklet_max_age_ms", RETIRED_TRACKLET_MAX_AGE_MS
                )
            ),
            capture_endpoint_lifecycle=True,
            endpoint_lifecycle_geometry=(
                checkpoint_version
                in {
                    HANDOFF_FIFO_CHECKPOINT_VERSION,
                    HANDOFF_AMBIGUITY_CHECKPOINT_VERSION,
                }
            ),
        )
        self.model_state = self.model.new_step_state()
        super().__init__(run_id=run_id, thresholds=self.thresholds, peak_prominence=self.peak_prominence)
        self.inference_count = 0
        self.inference_seconds = 0.0
        self.sample_count = 0
        self._latest_scores: dict[str, Any] | None = None
        self._idle_empty_steps = 0
        self._idle_meta_key: tuple[float, ...] | None = None
        self._idle_probabilities: list[list[float]] | None = None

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
        lifecycle_edges = self.features.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )
        self._record_support_endpoint_lifecycle(lifecycle_edges)

    @torch.inference_mode()
    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(float(timestamp_ms))
        if frame is None:
            return
        self.sample_count += 1
        is_empty = (
            not bool(frame.people_mask.any())
            and (frame.lifecycle_events is None or not bool(frame.lifecycle_events.any()))
        )
        if is_empty:
            meta_key = tuple(
                (bool(row[0] > 0.5), bool(row[1] > 0.5), bool(row[2] < 0.25))
                for row in frame.camera_meta.tolist()
            )
            if meta_key == self._idle_meta_key:
                self._idle_empty_steps += 1
            else:
                self._idle_meta_key = meta_key
                self._idle_empty_steps = 1
                self._idle_probabilities = None
        else:
            self._idle_empty_steps = 0
            self._idle_meta_key = None

        if is_empty and self._idle_probabilities is not None and self._idle_empty_steps > 75:
            event_probabilities = self._idle_probabilities
            ds = getattr(self.model_state, "direction_state", None)
            if isinstance(ds, tuple) and len(ds) == 4 and ds[0]:
                ts_list = ds[0]
                shift = float(frame.timestamp_ms) - ts_list[-1]
                if shift > 0.0:
                    for idx in range(len(ts_list)):
                        ts_list[idx] += shift
        else:
            started = time.perf_counter()
            event_logits = self.model.forward_step(
                frame.people,
                frame.people_mask,
                frame.camera_meta,
                self.model_state,
                frame.lifecycle_events,
                timestamp_ms=float(frame.timestamp_ms),
            )
            self.inference_seconds += time.perf_counter() - started
            self.inference_count += 1
            event_probabilities = torch.sigmoid(event_logits.detach().cpu()).tolist()
            if is_empty and self._idle_empty_steps == 75:
                self._idle_probabilities = event_probabilities
        self.settle_frame(frame, event_probabilities)

    def settle_frame(self, frame: SceneCrossingFrame, probabilities: Sequence[Sequence[float]]) -> None:
        """Keep score diagnostics and event settlement shared with batch evaluation."""

        meta = frame.camera_meta.tolist()
        token_counts = frame.people_mask.sum(dim=1).tolist()
        self._latest_scores = {
            "timestamp_ms": round(float(frame.timestamp_ms), 3),
            "entry_probability": round(float(probabilities[0][0]), 6),
            "exit_probability": round(float(probabilities[1][0]), 6),
            "entry_overflow_probability": round(
                float(probabilities[0][1]), 6
            ),
            "exit_overflow_probability": round(
                float(probabilities[1][1]), 6
            ),
            "inside_people": int(
                round(meta[0][3] * MAX_PEOPLE)
            ),
            "outside_people": int(
                round(meta[1][3] * MAX_PEOPLE)
            ),
            "inside_population": frame.live_counts[0] if frame.live_counts is not None else None,
            "outside_population": frame.live_counts[1] if frame.live_counts is not None else None,
            "inside_tokens": int(token_counts[0]),
            "outside_tokens": int(token_counts[1]),
            "inside_available": bool(meta[0][0]),
            "outside_available": bool(meta[1][0]),
        }
        super().settle_frame(frame, probabilities)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "scene_crossing",
            "candidate_id": self.candidate_id,
            "model_sha256": self.model_sha256,
            "run_id": self.run_id,
            "thresholds": [list(row) for row in self.thresholds],
            "peak_prominence": self.peak_prominence,
            "event_support_policy": EVENT_SUPPORT_POLICY,
            "event_support_population": "capped_model_input",
            "event_support_lookback_ms": EVENT_SUPPORT_LOOKBACK_MS,
            "event_support_max_delay_ms": EVENT_SUPPORT_MAX_DELAY_MS,
            "event_support_role_slack_ms": EVENT_SUPPORT_ROLE_SLACK_MS,
            "event_support_role_quantization_ms": EVENT_SUPPORT_ROLE_QUANTIZATION_MS,
            "event_support_extended_source_stability_ms": (
                EVENT_SUPPORT_EXTENDED_SOURCE_STABILITY_MS
            ),
            "event_support_counterflow_pair_max_gap_ms": (
                EVENT_SUPPORT_COUNTERFLOW_PAIR_MAX_GAP_MS
            ),
            "event_support_endpoint_max_age_ms": EVENT_SUPPORT_ENDPOINT_MAX_AGE_MS,
            "event_support_entry_source_max_abs_normalized_vx": (
                EVENT_SUPPORT_ENTRY_SOURCE_MAX_ABS_NORMALIZED_VX
            ),
            "events": list(self._events),
            "event_history_total": self._event_count,
            "support_deferred_total": self._support_deferred_total,
            "support_confirmed_total": self._support_confirmed_total,
            "support_expired_total": self._support_expired_total,
            "counterflow_confirmed_total": self._counterflow_confirmed_total,
            "recent_support_decisions": list(self._support_decision_history),
            "recent_support_edges": list(self._support_edge_history),
            "inference_total": self.inference_count,
            "inference_seconds": self.inference_seconds,
            "sample_total": self.sample_count,
            "active_track_buffers": 0,
            "pending_boundary_evidence": len(self._pending_support_events),
            "latest_scores": self._latest_scores,
        }
