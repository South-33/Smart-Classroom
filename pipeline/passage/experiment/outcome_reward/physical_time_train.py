"""Gradient-based mixed-cadence training comparing step-index vs physical-time causal taps."""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from pipeline.passage.benchmark.experiment_receipt import _check_inputs
from pipeline.passage.experiment.outcome_reward import inputs as data
from pipeline.passage.scene_crossing import (
    DIRECTIONS,
    EVENT_LANES,
    PHYSICAL_TIME_CHECKPOINT_VERSION,
    PHYSICAL_TIME_TEMPORAL_INDEXING,
    SAMPLE_PERIOD_MS,
    SceneCrossingDirectionalModel,
    SceneCrossingPhysicalTimeDirectionalModel,
    SceneCrossingRuntime,
    V46_CHECKPOINT_VERSION,
    load_scene_crossing_checkpoint,
)
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.failure_reconstruction import generate_family, load_family_specs
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import TruthEvent, _match_events_to_truth
from pipeline.passage.training.worlds import Actor


def eligible(metrics: dict[str, Any], baseline: dict[str, Any]) -> bool:
    return (
        metrics["negative_fp"] == 0
        and metrics["tp"] >= baseline["tp"]
        and metrics["fp"] <= baseline["fp"]
        and (metrics["tp"] >= baseline["tp"] + 3 or metrics["fp"] <= baseline["fp"] - 3)
        and all(
            metrics["cadence"][rate]["tp"] >= row["tp"]
            and metrics["cadence"][rate]["fp"] <= row["fp"]
            for rate, row in baseline["cadence"].items()
        )
    )


def rank_key(mixed_dev: dict[str, Any], proc_dev: dict[str, Any]) -> tuple[int, int, int, int, int]:
    return (
        1 if int(mixed_dev.get("cadence", {}).get("15.0", {}).get("fp", 0)) == 0 else 0,
        int(mixed_dev["tp"]) - 3 * int(mixed_dev["fp"]),
        int(mixed_dev["tp"]),
        -int(mixed_dev["fp"]),
        int(proc_dev["tp"]) - 2 * int(proc_dev["fp"]),
    )


def apply_input_exclusions(model: torch.nn.Module, exclusions: dict[str, list[int]]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, (start, end) in exclusions.items():
            params[name][:, start:end].zero_()


def zero_channel_peak_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    topk: int = 3,
    negative_scene_boost: float = 2.0,
    margin: float = 0.0,
    negative_scenes_only: bool = False,
    primary_lane_only: bool = False,
) -> torch.Tensor:
    """Undiluted sequence-max BCE loss on (batch, direction, lane) channels with zero truth."""
    valid_4d = valid.unsqueeze(-1).unsqueeze(-1)
    channel_has_pos = ((targets >= 0.5) & valid_4d).any(dim=1)
    zero_channel = ~channel_has_pos
    pure_negative_scene = zero_channel.all(dim=(-1, -2)).unsqueeze(-1).unsqueeze(-1)
    if negative_scenes_only:
        zero_channel = zero_channel & pure_negative_scene
    if primary_lane_only and zero_channel.shape[-1] > 1:
        lane_mask = torch.zeros_like(zero_channel)
        lane_mask[..., 0] = True
        zero_channel = zero_channel & lane_mask
    if not bool(zero_channel.any()):
        return logits.new_zeros(())
    masked = logits.masked_fill(~valid_4d, -1e4)
    k = max(1, min(int(topk), int(logits.shape[1])))
    if k == 1:
        per_channel = F.softplus(masked.amax(dim=1) + float(margin))
    else:
        top_vals = masked.topk(k, dim=1).values
        per_channel = F.softplus(top_vals + float(margin)).mean(dim=1)
    ch_weight = torch.where(
        pure_negative_scene,
        torch.full_like(per_channel, float(negative_scene_boost)),
        torch.ones_like(per_channel),
    ) * zero_channel.to(logits.dtype)
    return (per_channel * ch_weight).sum() / ch_weight.sum().clamp(min=1.0)


def pairwise_peak_margin_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    """Pairwise ranking margin between positive-scene primary-lane peaks and pure-negative-scene peaks per direction."""
    valid_4d = valid.unsqueeze(-1).unsqueeze(-1)
    pos_window = (targets >= 0.5) & valid_4d
    channel_has_pos = pos_window.any(dim=1)
    pure_neg_scene = (~channel_has_pos).all(dim=(-1, -2))
    if not bool(pure_neg_scene.any()):
        return logits.new_zeros(())
    masked_valid = logits.masked_fill(~valid_4d, -1e4)
    masked_pos = logits.masked_fill(~pos_window, -1e4)
    total = logits.new_zeros(())
    count = 0
    for d in range(logits.shape[2]):
        pos_mask = channel_has_pos[:, d, 0]
        if not bool(pos_mask.any()):
            continue
        pos_peaks = masked_pos[pos_mask, :, d, 0].amax(dim=1)
        neg_peaks = masked_valid[pure_neg_scene, :, d, 0].amax(dim=1)
        diff = neg_peaks.unsqueeze(0) - pos_peaks.unsqueeze(1) + float(margin)
        total = total + F.softplus(diff).mean()
        count += 1
    return total / max(1, count)


def augment_training_batch(
    people: torch.Tensor,
    people_mask: torch.Tensor,
    timestamps_ms: torch.Tensor,
    valid: torch.Tensor,
    *,
    feature_jitter_std: float = 0.0,
    time_jitter_ms: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply lightweight, physically faithful box/pose jitter and monotonic timestamp jitter."""
    p_out = people
    ts_out = timestamps_ms
    if feature_jitter_std > 0.0:
        p_out = people.clone()
        mask = people_mask.unsqueeze(-1)
        # Jitter bbox spatial dims [0:6] on active person slots
        bbox_noise = torch.randn_like(p_out[..., :6]) * float(feature_jitter_std)
        p_out[..., :6] = p_out[..., :6] + bbox_noise * mask.to(p_out.dtype)
        # Jitter visible pose x/y coords [7:58] (every 3rd entry is confidence, leave conf untouched)
        pose = p_out[..., 7:58].view(*p_out.shape[:-1], 17, 3)
        vis = (pose[..., 2:3] > 0.0) & mask.unsqueeze(-1)
        xy_noise = torch.randn_like(pose[..., :2]) * float(feature_jitter_std)
        pose[..., :2] = pose[..., :2] + xy_noise * vis.to(p_out.dtype)
        p_out[..., 7:58] = pose.reshape(*p_out.shape[:-1], 51)
    if time_jitter_ms > 0.0 and ts_out.shape[1] > 1:
        noise = (torch.rand_like(ts_out) * 2.0 - 1.0) * float(time_jitter_ms)
        noise[:, 0] = 0.0
        jittered = (ts_out + noise * valid.to(ts_out.dtype)).clamp(min=0.0)
        # Enforce strict monotonicity on valid steps
        ts_out = torch.cummax(jittered, dim=1).values
    return p_out, ts_out


def build_bilateral_retreat_negatives(
    *,
    count_per_fps: int,
    fps_values: Sequence[float],
    base_seed: int,
) -> list[training.SceneCrossingExample]:
    """Generate purely synthetic multi-FPS simultaneous bilateral-retreat + passby negative worlds."""
    if count_per_fps < 1:
        return []
    examples: list[training.SceneCrossingExample] = []
    for fps in fps_values:
        spec = {
            "schema_version": 2,
            "mode": "passage-real-failure-reconstruction",
            "case_id": f"synthetic-bilateral-retreat-passby-fps{int(round(float(fps)))}",
            "real_evidence": {
                "source": "synthetic_control",
                "camera_role": "both",
                "interval_ms": {"start": 0.0, "end": 11000.0},
                "truth": "synthetic_no_crossing_control",
                "failure_type": "matched_control",
                "notes": "Purely synthetic simultaneous bilateral retreat + passby negative control.",
            },
            "observation_contract": {
                "inspect": ["person bbox/confidence", "pose keypoints/confidence/missingness"],
                "runtime_inputs_must_not_include": ["real truth label", "synthetic actor id"],
            },
            "synthetic_family": {
                "status": "ready",
                "mechanism": "simultaneous outside hall_retreat and inside inside_retreat near doorway with passby distractors",
                "generator": {
                    "actors": [
                        {
                            "scenario": "hall_retreat",
                            "x": [1.95, 2.75],
                            "height_m": [1.38, 1.92],
                            "start_ms": [200.0, 1500.0],
                            "speed_m_s": [0.75, 1.45],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "inside_retreat",
                            "x": [1.95, 2.75],
                            "height_m": [1.38, 1.92],
                            "start_ms": [200.0, 1500.0],
                            "speed_m_s": [0.75, 1.45],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "hall_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.45, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                        {
                            "scenario": "inside_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.45, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                    ],
                    "pose": {},
                    "cadence": {},
                    "camera": {},
                    "visibility": {},
                    "detector_artifacts": {},
                    "detector": {},
                    "fps": float(fps),
                },
                "variation_axes": ["actor x", "start_ms", "speed", "height", "fps"],
                "acceptance": ["zero crossing truth"],
            },
            "next_steps": ["train on synthetic train seeds only"],
        }
        for item in generate_family(spec, count=int(count_per_fps), split="train", base_seed=int(base_seed)):
            ex = training._example_for_item(
                item,
                supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
                retain_retired_tracklets=False,
            )
            if ex.truth_events:
                raise ValueError(f"bilateral retreat negative produced truth events: {ex.world_id}")
            examples.append(ex)
    return examples


def _deep_retreat_trajectory(
    x: float,
    y_far: float,
    y_apex: float,
    *,
    apex_frac: float = 0.50,
    pause_frac: float = 0.04,
    dx: float = 0.0,
    stand_prefix_frac: float = 0.0,
    stand_suffix_frac: float = 0.0,
) -> tuple[tuple[float, float, float], ...]:
    f0 = max(0.0, min(0.45, float(stand_prefix_frac)))
    f3 = max(0.55, min(1.0, 1.0 - float(stand_suffix_frac)))
    f1 = max(f0 + 0.08, min(f3 - 0.09, apex_frac - pause_frac * 0.5))
    f2 = max(f1 + 0.01, min(f3 - 0.06, apex_frac + pause_frac * 0.5))
    pts: list[tuple[float, float, float]] = [(0.0, x, y_far)]
    if f0 > 0.0:
        pts.append((f0, x, y_far))
    pts.extend([
        ((f0 + f1) * 0.5, x + dx * 0.5, (y_far + y_apex) * 0.5),
        (f1, x + dx, y_apex),
        (f2, x + dx, y_apex),
        ((f2 + f3) * 0.5, x + dx * 0.5, (y_far + y_apex) * 0.5),
    ])
    if f3 < 1.0:
        pts.append((f3, x, y_far))
    pts.append((1.0, x, y_far))
    return tuple(pts)


def _crossing_trajectory(
    x: float,
    y_start: float,
    y_end: float,
    *,
    cross_frac: float = 0.62,
    walk_span_frac: float = 0.28,
    dx: float = 0.0,
) -> tuple[tuple[float, float, float], ...]:
    f0 = max(0.08, min(0.74, cross_frac - walk_span_frac * 0.5))
    fc = max(f0 + 0.04, min(0.86, cross_frac))
    f1 = max(fc + 0.04, min(0.95, cross_frac + walk_span_frac * 0.5))
    return (
        (0.0, x, y_start),
        (f0, x, y_start),
        (fc, x + dx * 0.5, 0.0),
        (f1, x + dx, y_end),
        (1.0, x + dx, y_end),
    )


def build_deep_retreat_negatives(
    *,
    count_per_fps: int,
    fps_values: Sequence[float],
    base_seed: int,
) -> list[training.SceneCrossingExample]:
    """Generate purely synthetic multi-FPS deep-threshold (+/-0.06..0.22m) retreat negatives with full domain randomization."""
    if count_per_fps < 1:
        return []
    examples: list[training.SceneCrossingExample] = []
    for fps_idx, fps in enumerate(fps_values):
        spec = {
            "schema_version": 2,
            "mode": "passage-real-failure-reconstruction",
            "case_id": f"synthetic-deep-retreat-passby-fps{int(round(float(fps)))}",
            "real_evidence": {
                "source": "synthetic_control",
                "camera_role": "both",
                "interval_ms": {"start": 0.0, "end": 11000.0},
                "truth": "synthetic_no_crossing_control",
                "failure_type": "matched_control",
                "notes": "Purely synthetic deep-threshold simultaneous/staggered bilateral retreat + passby negative control.",
            },
            "observation_contract": {
                "inspect": ["person bbox/confidence", "pose keypoints/confidence/missingness"],
                "runtime_inputs_must_not_include": ["real truth label", "synthetic actor id"],
            },
            "synthetic_family": {
                "status": "ready",
                "mechanism": "deep-threshold outside hall_retreat and inside inside_retreat near doorway with passby distractors",
                "generator": {
                    "actors": [
                        {
                            "scenario": "hall_retreat",
                            "x": [1.88, 2.82],
                            "height_m": [1.38, 1.92],
                            "start_ms": [200.0, 1500.0],
                            "speed_m_s": [0.75, 1.45],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "inside_retreat",
                            "x": [1.88, 2.82],
                            "height_m": [1.38, 1.92],
                            "start_ms": [200.0, 1500.0],
                            "speed_m_s": [0.75, 1.45],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "hall_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.45, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                        {
                            "scenario": "inside_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.45, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                    ],
                    "pose": {},
                    "cadence": {},
                    "camera": {},
                    "visibility": {},
                    "detector_artifacts": {},
                    "detector": {},
                    "fps": float(fps),
                },
                "variation_axes": ["actor x", "start_ms", "speed", "height", "fps", "apex_y"],
                "acceptance": ["zero crossing truth"],
            },
            "next_steps": ["train on synthetic train seeds only"],
        }
        rng = random.Random(int(base_seed) + fps_idx * 9973 + int(round(float(fps) * 100)))
        for idx, base_item in enumerate(
            generate_family(spec, count=int(count_per_fps), split="train", base_seed=int(base_seed) + fps_idx * 31)
        ):
            x1 = rng.uniform(1.96, 2.12)
            x2 = rng.uniform(2.60, 2.76)
            if rng.random() < 0.5:
                x1, x2 = x2, x1
            y_out = rng.uniform(-1.45, -1.24)
            y_in = rng.uniform(1.85, 2.42)
            base_apex = rng.uniform(0.54, 0.68)
            stagger = rng.uniform(0.04, 0.13) * (1.0 if idx % 2 == 0 else -1.0)
            hall_apex = max(0.46, min(0.76, base_apex - stagger * 0.5))
            in_apex = max(0.48, min(0.80, base_apex + stagger * 0.5))
            new_actors: list[Actor] = []
            for actor in base_item.world.actors:
                if actor.scenario == "hall_retreat":
                    y_apex = rng.uniform(-0.22, -0.06)
                    traj = _deep_retreat_trajectory(
                        x1, y_out, y_apex,
                        apex_frac=hall_apex,
                        pause_frac=rng.uniform(0.01, 0.07),
                        dx=rng.uniform(-0.05, 0.05),
                        stand_prefix_frac=rng.uniform(0.32, 0.46),
                        stand_suffix_frac=rng.uniform(0.12, 0.24),
                    )
                    new_actors.append(replace(actor, x=x1, start_ms=0.0, end_ms=7500.0, scenario="goal_walk", floor_trajectory=traj))
                elif actor.scenario == "inside_retreat":
                    y_apex = rng.uniform(0.06, 0.22)
                    traj = _deep_retreat_trajectory(
                        x2, y_in, y_apex,
                        apex_frac=in_apex,
                        pause_frac=rng.uniform(0.01, 0.07),
                        dx=rng.uniform(-0.05, 0.05),
                        stand_prefix_frac=rng.uniform(0.24, 0.38),
                        stand_suffix_frac=rng.uniform(0.04, 0.14),
                    )
                    new_actors.append(replace(actor, x=x2, start_ms=0.0, end_ms=7500.0, scenario="goal_walk", floor_trajectory=traj))
                else:
                    new_actors.append(actor)
            item = replace(base_item, world=replace(base_item.world, actors=tuple(new_actors)))
            ex = training._example_for_item(
                item,
                supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
                retain_retired_tracklets=False,
            )
            if ex.truth_events:
                raise ValueError(f"deep retreat negative produced truth events: {ex.world_id}")
            examples.append(ex)
    return examples


def build_co_occurring_exit_positives(
    *,
    count_per_fps: int,
    fps_values: Sequence[float],
    base_seed: int,
) -> list[training.SceneCrossingExample]:
    """Generate purely synthetic multi-FPS positive exit crossings paired with simultaneous deep inside/hall retreats or counterflow entries."""
    if count_per_fps < 1:
        return []
    examples: list[training.SceneCrossingExample] = []
    for fps_idx, fps in enumerate(fps_values):
        spec = {
            "schema_version": 2,
            "mode": "passage-real-failure-reconstruction",
            "case_id": f"synthetic-cooccurring-exit-positive-fps{int(round(float(fps)))}",
            "real_evidence": {
                "source": "synthetic_control",
                "camera_role": "both",
                "interval_ms": {"start": 0.0, "end": 11000.0},
                "truth": "exit_crossing",
                "failure_type": "false_negative",
                "notes": "Purely synthetic positive exit crossing paired with simultaneous deep retreat or counterflow entry.",
            },
            "observation_contract": {
                "inspect": ["person bbox/confidence", "pose keypoints/confidence/missingness"],
                "runtime_inputs_must_not_include": ["real truth label", "synthetic actor id"],
            },
            "synthetic_family": {
                "status": "ready",
                "mechanism": "true exit crossing paired with simultaneous deep inside/hall retreat or counterflow entry",
                "generator": {
                    "actors": [
                        {
                            "scenario": "exit",
                            "x": [1.94, 2.78],
                            "height_m": [1.38, 1.92],
                            "start_ms": [400.0, 2200.0],
                            "speed_m_s": [0.85, 1.50],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "inside_retreat",
                            "x": [1.94, 2.78],
                            "height_m": [1.38, 1.92],
                            "start_ms": [400.0, 2200.0],
                            "speed_m_s": [0.85, 1.50],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "hall_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.40, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                        {
                            "scenario": "inside_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.40, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                    ],
                    "pose": {},
                    "cadence": {},
                    "camera": {},
                    "visibility": {},
                    "detector_artifacts": {},
                    "detector": {},
                    "fps": float(fps),
                },
                "variation_axes": ["actor x", "start_ms", "speed", "height", "fps", "second_mode"],
                "acceptance": ["at least one exit crossing truth"],
            },
            "next_steps": ["train on synthetic train seeds only"],
        }
        rng = random.Random(int(base_seed) + fps_idx * 7919 + int(round(float(fps) * 100)))
        for idx, base_item in enumerate(
            generate_family(spec, count=int(count_per_fps), split="train", base_seed=int(base_seed) + fps_idx * 43)
        ):
            apex_frac = rng.uniform(0.54, 0.66)
            mode = idx % 4  # 0: exit+deep inside retreat, 1: exit+deep hall retreat, 2: counterflow exit+entry, 3: staggered 2-person exit
            x1 = rng.uniform(1.96, 2.12)
            x2 = rng.uniform(2.60, 2.76)
            if rng.random() < 0.5:
                x1, x2 = x2, x1
            y_in = rng.uniform(1.85, 2.42)
            y_out = rng.uniform(-1.45, -1.24)
            walk_span = rng.uniform(0.24, 0.34)
            gap_frac = rng.uniform(0.05, 0.12)
            exit_first = ((idx // 4) % 2 == 0)
            new_actors: list[Actor] = []
            for actor in base_item.world.actors:
                if actor.scenario == "exit":
                    if mode in (0, 1):
                        t0 = _crossing_trajectory(
                            x1, y_in, y_out,
                            cross_frac=apex_frac if exit_first else min(0.80, apex_frac + gap_frac),
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    elif mode == 2:
                        t0 = _crossing_trajectory(
                            x1, y_in, y_out,
                            cross_frac=apex_frac if exit_first else min(0.80, apex_frac + gap_frac),
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    else:
                        t0 = _crossing_trajectory(
                            x1, y_in, y_out,
                            cross_frac=apex_frac,
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    new_actors.append(replace(actor, x=x1, start_ms=0.0, end_ms=7500.0, scenario="goal_walk", floor_trajectory=t0))
                elif actor.scenario == "inside_retreat":
                    if mode == 0:
                        t1 = _deep_retreat_trajectory(
                            x2, y_in, rng.uniform(0.08, 0.20),
                            apex_frac=min(0.80, apex_frac + gap_frac) if exit_first else apex_frac,
                            pause_frac=rng.uniform(0.01, 0.06), dx=rng.uniform(-0.05, 0.05),
                            stand_prefix_frac=rng.uniform(0.24, 0.36), stand_suffix_frac=rng.uniform(0.08, 0.16),
                        )
                    elif mode == 1:
                        t1 = _deep_retreat_trajectory(
                            x2, y_out, rng.uniform(-0.20, -0.08),
                            apex_frac=min(0.80, apex_frac + gap_frac) if exit_first else apex_frac,
                            pause_frac=rng.uniform(0.01, 0.06), dx=rng.uniform(-0.05, 0.05),
                            stand_prefix_frac=rng.uniform(0.32, 0.44), stand_suffix_frac=rng.uniform(0.12, 0.22),
                        )
                    elif mode == 2:
                        t1 = _crossing_trajectory(
                            x2, y_out, y_in,
                            cross_frac=min(0.80, apex_frac + gap_frac) if exit_first else apex_frac,
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    else:
                        t1 = _crossing_trajectory(
                            x2, y_in, y_out,
                            cross_frac=min(0.80, apex_frac + gap_frac),
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    new_actors.append(replace(actor, x=x2, start_ms=0.0, end_ms=7500.0, scenario="goal_walk", floor_trajectory=t1))
                else:
                    new_actors.append(actor)
            item = replace(base_item, world=replace(base_item.world, actors=tuple(new_actors)))
            ex = training._example_for_item(
                item,
                supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
                retain_retired_tracklets=False,
            )
            if not any(t.direction == "exit" for t in ex.truth_events):
                continue
            examples.append(ex)
    return examples


def build_co_occurring_entry_positives(
    *,
    count_per_fps: int,
    fps_values: Sequence[float],
    base_seed: int,
) -> list[training.SceneCrossingExample]:
    """Generate purely synthetic multi-FPS positive entry crossings paired with simultaneous deep hall/inside retreats, counterflow exits, or staggered 2-person entries."""
    if count_per_fps < 1:
        return []
    examples: list[training.SceneCrossingExample] = []
    for fps_idx, fps in enumerate(fps_values):
        spec = {
            "schema_version": 2,
            "mode": "passage-real-failure-reconstruction",
            "case_id": f"synthetic-cooccurring-entry-positive-fps{int(round(float(fps)))}",
            "real_evidence": {
                "source": "synthetic_control",
                "camera_role": "both",
                "interval_ms": {"start": 0.0, "end": 11000.0},
                "truth": "entry_crossing",
                "failure_type": "false_negative",
                "notes": "Purely synthetic positive entry crossing paired with simultaneous deep retreat, counterflow exit, or staggered 2-person entry.",
            },
            "observation_contract": {
                "inspect": ["person bbox/confidence", "pose keypoints/confidence/missingness"],
                "runtime_inputs_must_not_include": ["real truth label", "synthetic actor id"],
            },
            "synthetic_family": {
                "status": "ready",
                "mechanism": "true entry crossing paired with simultaneous deep hall/inside retreat, counterflow exit, or staggered 2-person entry",
                "generator": {
                    "actors": [
                        {
                            "scenario": "entry",
                            "x": [1.94, 2.78],
                            "height_m": [1.38, 1.92],
                            "start_ms": [400.0, 2200.0],
                            "speed_m_s": [0.85, 1.50],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "hall_retreat",
                            "x": [1.94, 2.78],
                            "height_m": [1.38, 1.92],
                            "start_ms": [400.0, 2200.0],
                            "speed_m_s": [0.85, 1.50],
                            "motion_style": ["normal", "wide_stride"],
                        },
                        {
                            "scenario": "hall_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.40, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                        {
                            "scenario": "inside_passby",
                            "x": [1.5, 3.0],
                            "height_m": [1.40, 1.90],
                            "start_ms": [0.0, 2000.0],
                            "speed_m_s": [0.8, 1.6],
                            "motion_style": ["normal"],
                        },
                    ],
                    "pose": {},
                    "cadence": {},
                    "camera": {},
                    "visibility": {},
                    "detector_artifacts": {},
                    "detector": {},
                    "fps": float(fps),
                },
                "variation_axes": ["actor x", "start_ms", "speed", "height", "fps", "second_mode"],
                "acceptance": ["at least one entry crossing truth"],
            },
            "next_steps": ["train on synthetic train seeds only"],
        }
        rng = random.Random(int(base_seed) + fps_idx * 8191 + int(round(float(fps) * 100)))
        for idx, base_item in enumerate(
            generate_family(spec, count=int(count_per_fps), split="train", base_seed=int(base_seed) + fps_idx * 53)
        ):
            apex_frac = rng.uniform(0.54, 0.66)
            mode = idx % 4  # 0: entry+deep hall retreat, 1: entry+deep inside retreat, 2: counterflow entry+exit, 3: staggered 2-person entry
            x1 = rng.uniform(1.96, 2.12)
            x2 = rng.uniform(2.60, 2.76)
            if rng.random() < 0.5:
                x1, x2 = x2, x1
            y_in = rng.uniform(1.85, 2.42)
            y_out = rng.uniform(-1.45, -1.24)
            walk_span = rng.uniform(0.24, 0.34)
            gap_frac = rng.uniform(0.05, 0.12)
            entry_first = ((idx // 4) % 2 == 0)
            new_actors: list[Actor] = []
            for actor in base_item.world.actors:
                if actor.scenario == "entry":
                    t0 = _crossing_trajectory(
                        x1, y_out, y_in,
                        cross_frac=apex_frac if (mode == 3 or entry_first) else min(0.80, apex_frac + gap_frac),
                        walk_span_frac=walk_span,
                        dx=rng.uniform(-0.04, 0.04),
                    )
                    new_actors.append(replace(actor, x=x1, start_ms=0.0, end_ms=7500.0, scenario="goal_walk", floor_trajectory=t0))
                elif actor.scenario == "hall_retreat":
                    if mode == 0:
                        t1 = _deep_retreat_trajectory(
                            x2, y_out, rng.uniform(-0.20, -0.08),
                            apex_frac=min(0.80, apex_frac + gap_frac) if entry_first else apex_frac,
                            pause_frac=rng.uniform(0.01, 0.06), dx=rng.uniform(-0.05, 0.05),
                            stand_prefix_frac=rng.uniform(0.32, 0.44), stand_suffix_frac=rng.uniform(0.12, 0.22),
                        )
                    elif mode == 1:
                        t1 = _deep_retreat_trajectory(
                            x2, y_in, rng.uniform(0.08, 0.20),
                            apex_frac=min(0.80, apex_frac + gap_frac) if entry_first else apex_frac,
                            pause_frac=rng.uniform(0.01, 0.06), dx=rng.uniform(-0.05, 0.05),
                            stand_prefix_frac=rng.uniform(0.24, 0.36), stand_suffix_frac=rng.uniform(0.08, 0.16),
                        )
                    elif mode == 2:
                        t1 = _crossing_trajectory(
                            x2, y_in, y_out,
                            cross_frac=min(0.80, apex_frac + gap_frac) if entry_first else apex_frac,
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    else:
                        t1 = _crossing_trajectory(
                            x2, y_out, y_in,
                            cross_frac=min(0.80, apex_frac + gap_frac),
                            walk_span_frac=walk_span,
                            dx=rng.uniform(-0.04, 0.04),
                        )
                    new_actors.append(replace(actor, x=x2, start_ms=0.0, end_ms=7500.0, scenario="goal_walk", floor_trajectory=t1))
                else:
                    new_actors.append(actor)
            item = replace(base_item, world=replace(base_item.world, actors=tuple(new_actors)))
            ex = training._example_for_item(
                item,
                supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
                retain_retired_tracklets=False,
            )
            if not any(t.direction == "entry" for t in ex.truth_events):
                continue
            examples.append(ex)
    return examples


def negative_max_probabilities(
    examples: Sequence[training.SceneCrossingExample],
    logits_rows: Sequence[torch.Tensor],
    rates: Sequence[str],
) -> dict[str, dict[str, float]]:
    by_rate: dict[str, dict[str, float]] = {}
    for ex, lg, rate in zip(examples, logits_rows, rates, strict=True):
        if ex.truth_events:
            continue
        probs = torch.sigmoid(lg)
        entry_p = float(probs[:, 0, :].max().item()) if lg.numel() else 0.0
        exit_p = float(probs[:, 1, :].max().item()) if lg.numel() else 0.0
        cur = by_rate.setdefault(rate, {"entry": 0.0, "exit": 0.0})
        cur["entry"] = round(max(cur["entry"], entry_p), 4)
        cur["exit"] = round(max(cur["exit"], exit_p), 4)
    return by_rate


def collate_timed(
    examples: Sequence[training.SceneCrossingExample],
    neg_weight: float,
    is_proc: Sequence[bool] | None = None,
):
    batch = len(examples)
    max_steps = max(len(ex.timestamps_ms) for ex in examples)
    sample = examples[0]
    people = torch.zeros((batch, max_steps, *sample.people.shape[1:]), dtype=torch.float32)
    people_mask = torch.zeros((batch, max_steps, *sample.people_mask.shape[1:]), dtype=torch.bool)
    camera_meta = torch.zeros((batch, max_steps, *sample.camera_meta.shape[1:]), dtype=torch.float32)
    labels = torch.zeros((batch, max_steps, len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float32)
    sup_mask = torch.zeros((batch, max_steps, len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float32)
    valid = torch.zeros((batch, max_steps), dtype=torch.bool)
    weights = torch.ones((batch, max_steps), dtype=torch.float32)
    timestamps = torch.zeros((batch, max_steps), dtype=torch.float32)
    proc_mask = torch.zeros((batch, max_steps), dtype=torch.bool)

    for i, ex in enumerate(examples):
        length = len(ex.timestamps_ms)
        people[i, :length] = ex.people
        people_mask[i, :length] = ex.people_mask
        camera_meta[i, :length] = ex.camera_meta
        labels[i, :length] = ex.event_labels
        sup_mask[i, :length] = ex.event_supervision_mask
        valid[i, :length] = True
        if not ex.truth_events:
            weights[i, :length] = float(neg_weight)
        ts = ex.timestamps_ms.to(dtype=torch.float32)
        timestamps[i, :length] = ts
        if length < max_steps:
            pad = torch.arange(1, max_steps - length + 1, dtype=torch.float32) * 1000.0
            timestamps[i, length:] = ts[-1] + pad
        if is_proc is not None and is_proc[i] and bool(ex.truth_events):
            proc_mask[i, :length] = True
    return people, people_mask, camera_meta, labels, sup_mask, valid, weights, timestamps, proc_mask


@torch.inference_mode()
def compute_logits(
    model: torch.nn.Module,
    examples: Sequence[training.SceneCrossingExample],
    device: torch.device,
) -> list[torch.Tensor]:
    model.eval()
    supports_ts = bool(getattr(model, "supports_timestamps", False))
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        buckets[len(ex.timestamps_ms)].append(i)
    logits_map: dict[int, torch.Tensor] = {}
    for indices in buckets.values():
        for start in range(0, len(indices), 32):
            chunk = indices[start : start + 32]
            p = torch.stack([examples[i].people for i in chunk]).to(device)
            pm = torch.stack([examples[i].people_mask for i in chunk]).to(device)
            cm = torch.stack([examples[i].camera_meta for i in chunk]).to(device)
            if supports_ts:
                ts = torch.stack([examples[i].timestamps_ms for i in chunk]).to(device=device, dtype=torch.float32)
                out = model(p, pm, cm, timestamps_ms=ts).cpu()
            else:
                out = model(p, pm, cm).cpu()
            for i, row in zip(chunk, out.unbind(), strict=True):
                logits_map[i] = row
    return [logits_map[i] for i in range(len(examples))]


def score_logits(
    examples: Sequence[training.SceneCrossingExample],
    logits_rows: Sequence[torch.Tensor],
    frames: Sequence[Any],
    steps: Sequence[Any],
    rates: Sequence[str] | None,
    thresholds: tuple[tuple[float, ...], ...],
    prominence: float,
) -> dict[str, Any]:
    if rates is None:
        raw = training._evaluate_logits(
            examples,
            logits_rows,
            thresholds=thresholds,
            peak_prominence=prominence,
            frames_rows=frames,
            support_steps_rows=steps,
        )
        c = raw["confusion"]
        neg_fp = sum(v["fp"] for v in raw["by_family"].values() if v["tp"] + v["fn"] == 0)
        return dict(tp=int(c["tp"]), fp=int(c["fp"]), fn=int(c["fn"]), negative_fp=int(neg_fp))
    result: dict[str, Any] = dict(cadence={})
    for rate in sorted(set(rates)):
        sub = [i for i, r in enumerate(rates) if r == rate]
        raw = training._evaluate_logits(
            [examples[i] for i in sub],
            [logits_rows[i] for i in sub],
            thresholds=thresholds,
            peak_prominence=prominence,
            frames_rows=[frames[i] for i in sub],
            support_steps_rows=[steps[i] for i in sub],
        )
        c = raw["confusion"]
        neg_fp = sum(v["fp"] for v in raw["by_family"].values() if v["tp"] + v["fn"] == 0)
        result["cadence"][rate] = dict(
            tp=int(c["tp"]), fp=int(c["fp"]), fn=int(c["fn"]), negative_fp=int(neg_fp)
        )
    for key in ("tp", "fp", "fn", "negative_fp"):
        result[key] = sum(row[key] for row in result["cadence"].values())
    return result


@torch.inference_mode()
def score_examples(
    model: torch.nn.Module,
    examples: Sequence[training.SceneCrossingExample],
    frames: Sequence[Any],
    steps: Sequence[Any],
    rates: Sequence[str] | None,
    thresholds: tuple[tuple[float, ...], ...],
    prominence: float,
    device: torch.device,
) -> dict[str, Any]:
    logits_rows = compute_logits(model, examples, device)
    return score_logits(examples, logits_rows, frames, steps, rates, thresholds, prominence)


def calibrate_synthetic_dev_thresholds(
    rendered_dev: Sequence[training.SceneCrossingExample],
    rendered_logits: Sequence[torch.Tensor],
    rendered_frames: Sequence[Any],
    rendered_steps: Sequence[Any],
    rendered_rates: Sequence[str],
    proc_dev: Sequence[training.SceneCrossingExample],
    proc_logits: Sequence[torch.Tensor],
    proc_frames: Sequence[Any],
    proc_steps: Sequence[Any],
    *,
    grid: Sequence[float],
    overflow_deltas: Sequence[float] = (0.0,),
    prominence: float,
    baseline_mixed: dict[str, Any],
    baseline_proc: dict[str, Any],
    enforce_proc_tp_floor: bool = False,
) -> tuple[tuple[tuple[float, float], tuple[float, float]], dict[str, Any], dict[str, Any]] | None:
    """Two-stage synthetic dev threshold calibration: primary lane first, then overflow offsets on eligible pairs."""
    best_choice = None
    best_key = None
    candidate_primary: list[tuple[float, float]] = []
    for t_entry in grid:
        for t_exit in grid:
            te, tx = float(t_entry), float(t_exit)
            th0 = ((te, tx), (te, tx))
            m_dev = score_logits(
                rendered_dev, rendered_logits, rendered_frames, rendered_steps,
                rendered_rates, th0, prominence,
            )
            if (
                m_dev["negative_fp"] == 0
                and m_dev["fp"] <= baseline_mixed["fp"]
                and m_dev["tp"] >= baseline_mixed["tp"] - 10
                and all(
                    m_dev["cadence"][rate]["fp"] <= row["fp"]
                    and m_dev["cadence"][rate]["negative_fp"] == 0
                    and m_dev["cadence"][rate]["tp"] >= max(1, row["tp"] - 6)
                    for rate, row in baseline_mixed["cadence"].items()
                )
            ):
                candidate_primary.append((te, tx))
            if not eligible(m_dev, baseline_mixed):
                continue
            p_dev = score_logits(
                proc_dev, proc_logits, proc_frames, proc_steps,
                None, th0, prominence,
            )
            if p_dev["fp"] > baseline_proc["fp"]:
                continue
            if enforce_proc_tp_floor and p_dev["tp"] < baseline_proc["tp"]:
                continue
            key = (
                1 if p_dev["tp"] >= baseline_proc["tp"] else 0,
                1 if m_dev["cadence"].get("15.0", {}).get("fp", 0) == 0 else 0,
                m_dev["tp"] - m_dev["fp"] * 3 - m_dev["negative_fp"] * 4,
                p_dev["tp"] - p_dev["fp"] * 2,
                m_dev["tp"] + p_dev["tp"],
                -m_dev["fp"] - p_dev["fp"],
            )
            if best_key is None or key > best_key:
                best_key = key
                best_choice = (th0, m_dev, p_dev)
    non_zero_deltas = [float(d) for d in overflow_deltas]
    if candidate_primary and any(d != 0.0 for d in non_zero_deltas):
        for te, tx in candidate_primary:
            for de in non_zero_deltas:
                for dx in non_zero_deltas:
                    if de == 0.0 and dx == 0.0:
                        continue
                    te1 = round(max(0.40, min(0.85, te + de)), 4)
                    tx1 = round(max(0.35, min(0.85, tx + dx)), 4)
                    th = ((te, tx), (te1, tx1))
                    m_dev = score_logits(
                        rendered_dev, rendered_logits, rendered_frames, rendered_steps,
                        rendered_rates, th, prominence,
                    )
                    if not eligible(m_dev, baseline_mixed):
                        continue
                    p_dev = score_logits(
                        proc_dev, proc_logits, proc_frames, proc_steps,
                        None, th, prominence,
                    )
                    if p_dev["fp"] > baseline_proc["fp"]:
                        continue
                    if enforce_proc_tp_floor and p_dev["tp"] < baseline_proc["tp"]:
                        continue
                    key = (
                        1 if p_dev["tp"] >= baseline_proc["tp"] else 0,
                        1 if m_dev["cadence"].get("15.0", {}).get("fp", 0) == 0 else 0,
                        m_dev["tp"] - m_dev["fp"] * 3 - m_dev["negative_fp"] * 4,
                        p_dev["tp"] - p_dev["fp"] * 2,
                        m_dev["tp"] + p_dev["tp"],
                        -m_dev["fp"] - p_dev["fp"],
                    )
                    if best_key is None or key > best_key:
                        best_key = key
                        best_choice = (th, m_dev, p_dev)
    return best_choice


def extract_direction_state(model: torch.nn.Module, direction: str) -> dict[str, torch.Tensor]:
    """Clone the disjoint parameter subset belonging to entry or exit."""
    if direction == "entry":
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if not k.startswith("exit_expert.")}
    if direction == "exit":
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith("exit_expert.")}
    raise ValueError(f"unsupported direction: {direction}")


def slice_direction_logits(logits: Sequence[torch.Tensor], direction: str) -> list[torch.Tensor]:
    """Clone the single-direction slice [..., T, 1, L] on CPU for fast Cartesian composition."""
    idx = 0 if direction == "entry" else 1
    return [lg[..., idx : idx + 1, :].detach().cpu().clone() for lg in logits]


def combine_direction_logits(
    entry_logits: Sequence[torch.Tensor],
    exit_logits: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Concatenate cached entry and exit logit slices along dim=-2 into [..., T, 2, L]."""
    return [
        torch.cat([e_lg, x_lg], dim=-2)
        for e_lg, x_lg in zip(entry_logits, exit_logits, strict=True)
    ]


def strip_direction_candidate(cand: dict[str, Any] | None) -> dict[str, Any] | None:
    if cand is None:
        return None
    return {k: v for k, v in cand.items() if k not in ("state", "r_dir_logits", "p_dir_logits")}


def score_single_direction(
    rendered_dev: Sequence[training.SceneCrossingExample],
    rendered_logits: Sequence[torch.Tensor],
    rendered_frames: Sequence[Any],
    rendered_steps: Sequence[Any],
    rendered_rates: Sequence[str],
    proc_dev: Sequence[training.SceneCrossingExample],
    proc_logits: Sequence[torch.Tensor],
    proc_frames: Sequence[Any],
    proc_steps: Sequence[Any],
    *,
    direction: str,
    grid: Sequence[float],
    prominence: float,
    neg_max_prob: dict[str, dict[str, float]],
    min_proc_tp: int = 0,
) -> dict[str, Any]:
    """Find the best synthetic-dev threshold and score for a single independent direction head."""
    best_row: dict[str, Any] | None = None
    best_key: tuple[int, int, int, int, int, int, float] | None = None
    worst_neg = max(float(v.get(direction, 1.0)) for v in neg_max_prob.values()) if neg_max_prob else 1.0
    for t in grid:
        tf = float(t)
        if direction == "entry":
            te1 = round(max(0.40, tf), 4)
            th = ((tf, 1.01), (te1, 1.01))
        else:
            tx1 = round(max(0.35, min(tf, tf - 0.20)), 4)
            th = ((1.01, tf), (1.01, tx1))
        m_dev = score_logits(
            rendered_dev, rendered_logits, rendered_frames, rendered_steps,
            rendered_rates, th, prominence,
        )
        p_dev = score_logits(
            proc_dev, proc_logits, proc_frames, proc_steps,
            None, th, prominence,
        )
        key = (
            1 if m_dev["negative_fp"] == 0 else 0,
            1 if m_dev.get("cadence", {}).get("15.0", {}).get("fp", 0) == 0 else 0,
            1 if p_dev["tp"] >= int(min_proc_tp) else 0,
            -m_dev["negative_fp"],
            m_dev["tp"] - m_dev["fp"] * 3,
            p_dev["tp"] - p_dev["fp"],
            m_dev["tp"] + p_dev["tp"],
            -worst_neg,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_row = dict(threshold=tf, mixed_dev=m_dev, proc_dev=p_dev, worst_neg_prob=round(worst_neg, 4), rank_key=list(key))
    assert best_row is not None
    return best_row


def save_checkpoint(
    path: Path,
    base_metadata: dict[str, Any],
    model: torch.nn.Module,
    *,
    physical_time: bool,
    freeze_sha: str,
    stage: dict[str, Any],
    thresholds: tuple[tuple[float, ...], ...] | None = None,
) -> None:
    payload = deepcopy(base_metadata)
    if thresholds is not None:
        payload["thresholds"] = [[float(v) for v in row] for row in thresholds]
    if physical_time:
        payload["checkpoint_version"] = PHYSICAL_TIME_CHECKPOINT_VERSION
        payload["architecture"]["temporal_indexing"] = PHYSICAL_TIME_TEMPORAL_INDEXING
        payload["architecture"]["temporal_base_period_ms"] = SAMPLE_PERIOD_MS
    else:
        payload["checkpoint_version"] = V46_CHECKPOINT_VERSION
    payload["state_dict"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload["training"] = {
        "data_policy": "synthetic_only",
        "window_policy": "production_joint_feature_clock",
        "freeze_sha256": freeze_sha,
        "stage": stage,
    }
    payload["training_data_policy"] = "synthetic_only"
    training._atomic_torch_save(payload, path)


def verify_runtime_parity(
    ckpt_path: Path,
    dev_cases: Sequence[dict[str, Any]],
    expected_dev: dict[str, Any],
) -> int:
    totals = dict(tp=0, fp=0, fn=0)
    for case in dev_cases:
        family, arm = case["binding"]["key"]
        stream = f"{family}/{arm}"
        tape = data.read_tape(Path(case["tape_path"]), case["tape_sha256"])
        runtime = SceneCrossingRuntime(checkpoint_path=ckpt_path, run_id=stream)
        snapshot = replay_runtime_tape(runtime, tape)
        events = settled_events_from_snapshot(snapshot, stream_id=stream)
        targets = [
            TruthEvent(stream, family, r["actor_id"], r["direction"], r["timestamp_ms"])
            for r in case["truth"]
        ]
        pairs, _, matched = _match_events_to_truth(events, targets, event_association_ms=3000)
        totals["tp"] += len(pairs)
        totals["fp"] += len(events) - len(pairs)
        totals["fn"] += len(targets) - len(matched)
    if any(totals[k] != expected_dev[k] for k in ("tp", "fp", "fn")):
        raise ValueError(f"runtime replay parity mismatch: runtime={totals} vs batch={expected_dev}")
    return len(dev_cases)


def train_arm(
    arm: dict[str, Any],
    f: dict[str, Any],
    out: Path,
    freeze_sha: str,
    *,
    rendered_fit: Sequence[training.SceneCrossingExample],
    rendered_fit_rates: Sequence[str],
    rendered_dev: Sequence[training.SceneCrossingExample],
    rendered_dev_frames: Sequence[Any],
    rendered_dev_steps: Sequence[Any],
    rendered_dev_rates: Sequence[str],
    proc_train: Sequence[training.SceneCrossingExample],
    proc_dev: Sequence[training.SceneCrossingExample],
    proc_dev_frames: Sequence[Any],
    proc_dev_steps: Sequence[Any],
    p065_model: SceneCrossingDirectionalModel,
    base_metadata: dict[str, Any],
    baseline_dev: dict[str, Any],
    baseline_proc: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    seed = int(arm["seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    physical_time = bool(arm["physical_time"])
    model: SceneCrossingDirectionalModel = (
        SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS)
        if physical_time
        else SceneCrossingDirectionalModel()
    )
    if arm.get("init") == "p065" or arm.get("warm_start_p065", False):
        model.load_state_dict(p065_model.state_dict())
    exclusions = arm.get("input_exclusions", f["input_exclusions"])
    apply_input_exclusions(model, exclusions)
    model = model.to(device)

    # Build epoch pool: upsample 15 FPS rendered scenes so 8 FPS and 15 FPS have balanced weight
    r8 = [ex for ex, r in zip(rendered_fit, rendered_fit_rates, strict=True) if r == "8.0"]
    r15 = [ex for ex, r in zip(rendered_fit, rendered_fit_rates, strict=True) if r == "15.0"]
    repeat_15 = max(1, round(len(r8) / max(1, len(r15))))
    neg_upsample = int(arm.get("rendered_negative_upsample", 1))
    r8_neg = [ex for ex in r8 if not ex.truth_events]
    r15_neg = [ex for ex in r15 if not ex.truth_events]
    rendered_balanced = [
        *r8,
        *(r8_neg * max(0, neg_upsample - 1)),
        *(r15 * repeat_15),
        *(r15_neg * repeat_15 * max(0, neg_upsample - 1)),
    ]
    if arm.get("include_procedural"):
        pool: list[tuple[training.SceneCrossingExample, bool]] = [
            *((ex, False) for ex in rendered_balanced),
            *((ex, True) for ex in proc_train),
        ]
        bilat_per_fps = int(arm.get("bilateral_retreat_per_fps", 0))
        if bilat_per_fps > 0:
            bilat_fps = tuple(float(v) for v in arm.get("bilateral_retreat_fps", (8.0, 12.0, 15.0, 20.0, 30.0)))
            bilat_examples = build_bilateral_retreat_negatives(
                count_per_fps=bilat_per_fps,
                fps_values=bilat_fps,
                base_seed=seed + 101,
            )
            pool.extend((ex, False) for ex in bilat_examples)
        deep_per_fps = int(arm.get("deep_retreat_per_fps", 0))
        if deep_per_fps > 0:
            deep_fps = tuple(float(v) for v in arm.get("deep_retreat_fps", (8.0, 12.0, 15.0, 20.0, 30.0)))
            deep_examples = build_deep_retreat_negatives(
                count_per_fps=deep_per_fps,
                fps_values=deep_fps,
                base_seed=seed + 307,
            )
            pool.extend((ex, False) for ex in deep_examples)
        coexit_per_fps = int(arm.get("co_occurring_exit_per_fps", 0))
        if coexit_per_fps > 0:
            coexit_fps = tuple(float(v) for v in arm.get("co_occurring_exit_fps", (8.0, 12.0, 15.0, 20.0, 30.0)))
            coexit_examples = build_co_occurring_exit_positives(
                count_per_fps=coexit_per_fps,
                fps_values=coexit_fps,
                base_seed=seed + 509,
            )
            pool.extend((ex, False) for ex in coexit_examples)
        coentry_per_fps = int(arm.get("co_occurring_entry_per_fps", 0))
        if coentry_per_fps > 0:
            coentry_fps = tuple(float(v) for v in arm.get("co_occurring_entry_fps", (8.0, 12.0, 15.0, 20.0, 30.0)))
            coentry_examples = build_co_occurring_entry_positives(
                count_per_fps=coentry_per_fps,
                fps_values=coentry_fps,
                base_seed=seed + 709,
            )
            pool.extend((ex, False) for ex in coentry_examples)
    else:
        pool = [(ex, False) for ex in rendered_balanced]

    max_pw = float(arm.get("max_pos_weight", 18.0))
    pos_weights = training._event_positive_weights([ex for ex, _ in pool]).clamp(max=max_pw).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(arm["lr"]),
        weight_decay=float(arm.get("weight_decay", 1e-4)),
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(arm["epochs"]), eta_min=float(arm["lr"]) * 0.1
        )
        if arm.get("cosine_lr", False)
        else None
    )
    kl_weight = float(arm.get("kl_weight", 0.0))
    teacher = None
    if kl_weight > 0.0:
        teacher = SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS)
        teacher.load_state_dict(p065_model.state_dict())
        teacher = teacher.to(device).eval()
        teacher.requires_grad_(False)

    thresholds = tuple(tuple(float(v) for v in row) for row in base_metadata["thresholds"])
    prominence = float(base_metadata["architecture"]["peak_prominence"])
    neg_weight = float(arm.get("negative_sequence_weight", 4.0))
    peak_loss_weight = float(arm.get("peak_loss_weight", 0.0))
    peak_topk = int(arm.get("peak_topk", 3))
    peak_neg_boost = float(arm.get("peak_negative_scene_boost", 2.0))
    peak_margin = float(arm.get("peak_margin", 0.0))
    peak_neg_scenes_only = bool(arm.get("peak_negative_scenes_only", False))
    peak_primary_lane_only = bool(arm.get("peak_primary_lane_only", False))
    pairwise_margin_weight = float(arm.get("pairwise_margin_weight", 0.0))
    pairwise_margin = float(arm.get("pairwise_margin", 1.0))
    feature_jitter_std = float(arm.get("feature_jitter_std", 0.0))
    time_jitter_ms = float(arm.get("time_jitter_ms", 0.0))
    batch_size = int(arm.get("batch_size", 16))
    eval_every = int(arm.get("eval_every", 2))
    epochs = int(arm["epochs"])
    track_heads = bool(arm.get("track_direction_heads", False)) and physical_time
    top_k_heads = int(arm.get("top_k_direction_heads", 4))

    best: dict[str, Any] | None = None
    best_heads: dict[str, dict[str, Any] | None] = {"entry": None, "exit": None}
    head_pools: dict[str, list[dict[str, Any]]] = {"entry": [], "exit": []}
    history: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(pool)))
        rng.shuffle(order)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            chunk = [pool[idx] for idx in order[start : start + batch_size]]
            ex_chunk = [item[0] for item in chunk]
            proc_flags = [item[1] for item in chunk]
            p, pm, cm, y, sm, valid, w, ts, proc_mask = collate_timed(ex_chunk, neg_weight, proc_flags)
            p = p.to(device)
            pm = pm.to(device)
            cm = cm.to(device)
            y = y.to(device)
            sm = sm.to(device)
            valid = valid.to(device)
            w = w.to(device)
            ts = ts.to(device)
            proc_mask = proc_mask.to(device)
            if feature_jitter_std > 0.0 or time_jitter_ms > 0.0:
                p, ts = augment_training_batch(
                    p, pm, ts, valid,
                    feature_jitter_std=feature_jitter_std,
                    time_jitter_ms=time_jitter_ms,
                )

            optimizer.zero_grad(set_to_none=True)
            logits = model(p, pm, cm, timestamps_ms=ts) if physical_time else model(p, pm, cm)
            loss = training._event_focal_loss(
                logits,
                y,
                positive_weights=pos_weights,
                sample_weights=(w * valid.to(logits.dtype)).unsqueeze(-1).unsqueeze(-1),
                supervision_mask=sm * valid.unsqueeze(-1).unsqueeze(-1).to(logits.dtype),
            )
            if peak_loss_weight > 0.0:
                loss = loss + peak_loss_weight * zero_channel_peak_loss(
                    logits,
                    y,
                    valid,
                    topk=peak_topk,
                    negative_scene_boost=peak_neg_boost,
                    margin=peak_margin,
                    negative_scenes_only=peak_neg_scenes_only,
                    primary_lane_only=peak_primary_lane_only,
                )
            if pairwise_margin_weight > 0.0:
                loss = loss + pairwise_margin_weight * pairwise_peak_margin_loss(
                    logits,
                    y,
                    valid,
                    margin=pairwise_margin,
                )
            if teacher is not None and bool(proc_mask.any()):
                with torch.no_grad():
                    t_logits = teacher(p, pm, cm, timestamps_ms=ts)
                t_prob = torch.sigmoid(t_logits)
                kl = F.binary_cross_entropy_with_logits(logits, t_prob, reduction="none") - F.binary_cross_entropy_with_logits(t_logits, t_prob, reduction="none")
                pm_mask = proc_mask.unsqueeze(-1).unsqueeze(-1).to(logits.dtype)
                if arm.get("kl_positive_channels_only", False):
                    pos_ch = ((y >= 0.5) & valid.unsqueeze(-1).unsqueeze(-1)).any(dim=1, keepdim=True)
                    pm_mask = pm_mask * pos_ch.to(logits.dtype)
                loss = loss + kl_weight * (kl * pm_mask).sum() / pm_mask.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            apply_input_exclusions(model, exclusions)
            total_loss += float(loss.item())
            batches += 1
        if scheduler is not None:
            scheduler.step()

        if epoch % eval_every == 0 or epoch == epochs:
            r_logits = compute_logits(model, rendered_dev, device)
            p_logits = compute_logits(model, proc_dev, device)
            mixed_dev = score_logits(
                rendered_dev, r_logits, rendered_dev_frames, rendered_dev_steps,
                rendered_dev_rates, thresholds, prominence,
            )
            proc_dev_m = score_logits(
                proc_dev, p_logits, proc_dev_frames, proc_dev_steps,
                None, thresholds, prominence,
            )
            used_thresholds = thresholds
            cal_grid = arm.get("threshold_grid")
            if cal_grid:
                ov_deltas = arm.get("overflow_threshold_deltas", (0.0,)) if (epoch >= 4 or epoch == epochs) else (0.0,)
                cal = calibrate_synthetic_dev_thresholds(
                    rendered_dev, r_logits, rendered_dev_frames, rendered_dev_steps, rendered_dev_rates,
                    proc_dev, p_logits, proc_dev_frames, proc_dev_steps,
                    grid=cal_grid, overflow_deltas=ov_deltas, prominence=prominence,
                    baseline_mixed=baseline_dev, baseline_proc=baseline_proc,
                )
                if cal is not None:
                    used_thresholds, mixed_dev, proc_dev_m = cal
            neg_max_p = negative_max_probabilities(rendered_dev, r_logits, rendered_dev_rates)
            if track_heads and cal_grid:
                min_proc_by_dir = {"entry": int(arm.get("min_entry_proc_tp", 62)), "exit": int(arm.get("min_exit_proc_tp", 68))}
                for direction in ("entry", "exit"):
                    d_score = score_single_direction(
                        rendered_dev, r_logits, rendered_dev_frames, rendered_dev_steps, rendered_dev_rates,
                        proc_dev, p_logits, proc_dev_frames, proc_dev_steps,
                        direction=direction, grid=cal_grid, prominence=prominence, neg_max_prob=neg_max_p,
                        min_proc_tp=min_proc_by_dir[direction],
                    )
                    cand = dict(
                        arm=arm["name"],
                        epoch=epoch,
                        direction=direction,
                        exclusions=exclusions,
                        state=extract_direction_state(model, direction),
                        r_dir_logits=slice_direction_logits(r_logits, direction),
                        p_dir_logits=slice_direction_logits(p_logits, direction),
                        **d_score,
                    )
                    pool_d = head_pools[direction]
                    pool_d.append(cand)
                    pool_d.sort(key=lambda r: tuple(r["rank_key"]), reverse=True)
                    del pool_d[top_k_heads:]
                    best_heads[direction] = pool_d[0]
            row = dict(
                epoch=epoch,
                mean_loss=round(total_loss / max(1, batches), 6),
                thresholds=[list(r) for r in used_thresholds],
                neg_max_prob=neg_max_p,
                mixed_dev=mixed_dev,
                proc_dev=proc_dev_m,
            )
            history.append(row)
            is_elig = eligible(mixed_dev, baseline_dev) and proc_dev_m["fp"] <= baseline_proc["fp"]
            if is_elig and (
                best is None
                or rank_key(mixed_dev, proc_dev_m) > rank_key(best["mixed_dev"], best["proc_dev"])
            ):
                ckpt_path = out / f"{arm['name']}-best.pt"
                data.input_mask(model, exclusions)
                save_checkpoint(
                    ckpt_path, base_metadata, model,
                    physical_time=physical_time, freeze_sha=freeze_sha,
                    stage=dict(arm=arm["name"], epoch=epoch),
                    thresholds=used_thresholds,
                )
                best = dict(
                    arm=arm["name"],
                    epoch=epoch,
                    physical_time=physical_time,
                    thresholds=[list(r) for r in used_thresholds],
                    mixed_dev=mixed_dev,
                    proc_dev=proc_dev_m,
                    model_path=ckpt_path.as_posix(),
                    model_sha256=sha256_file(ckpt_path),
                )
            print(
                json.dumps(dict(phase="epoch", arm=arm["name"], eligible=is_elig, **row)),
                flush=True,
            )

    return dict(
        arm=arm,
        seconds=round(time.perf_counter() - started, 2),
        best=best,
        best_heads=best_heads,
        head_pools=head_pools,
        history=history,
    )


def run(freeze_path: Path) -> None:
    f = json.loads(freeze_path.read_bytes())
    freeze_sha = sha256_file(freeze_path)
    _check_inputs(Path.cwd(), f)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device, hardware = data.laptop_device(f["compute"])
    out = Path(f["result_path"]).parent
    out.mkdir(parents=True, exist_ok=True)
    if Path(f["result_path"]).exists():
        raise FileExistsError(f["result_path"])

    plan = json.loads(Path(f["source_plan"]).read_bytes())
    role_audit = data.audit_roles(
        plan["rows"], json.loads(Path(f["final_plan"]).read_bytes())["rows"]
    )
    cases = json.loads(Path(f["prepared"]).read_bytes())["rows"]
    examples, frames, steps = data.prepare_examples(cases)
    fit_idx = [i for i, c in enumerate(cases) if c["role"] == "fit"]
    dev_idx = [i for i, c in enumerate(cases) if c["role"] == "development"]
    rendered_fit = [examples[i] for i in fit_idx]
    rendered_fit_rates = [str(cases[i]["fps"]) for i in fit_idx]
    rendered_dev = [examples[i] for i in dev_idx]
    rendered_dev_frames = [frames[i] for i in dev_idx]
    rendered_dev_steps = [steps[i] for i in dev_idx]
    rendered_dev_rates = [str(cases[i]["fps"]) for i in dev_idx]
    dev_cases = [cases[i] for i in dev_idx]

    # Procedural multi-FPS train & dev splits (cached by training.build_examples)
    pc = f["procedural"]
    specs = load_family_specs(sorted(Path("pipeline/passage/training/reconstructions").glob("*.json")))
    proc_train = training.build_examples(
        split="train",
        scale=float(pc["train_scale"]),
        seed=int(pc["train_seed"]),
        multi_crossing=int(pc["train_multi_crossing"]),
        continuous_stream=int(pc["train_continuous_stream"]),
        local_multiplicity=int(pc["train_local_multiplicity"]),
        handoff_robustness=int(pc["train_handoff_robustness"]),
        dense_crowd=int(pc["train_dense_crowd"]),
        dataset_workers=int(pc.get("workers", 4)),
        source_fps_values=tuple(float(v) for v in pc["source_fps_values"]),
        family_specs=specs,
        family_count=int(pc["train_family_count"]),
    )
    proc_dev = training.build_examples(
        split="dev",
        scale=float(pc["dev_scale"]),
        seed=int(pc["dev_seed"]),
        multi_crossing=int(pc["dev_multi_crossing"]),
        continuous_stream=int(pc["dev_continuous_stream"]),
        local_multiplicity=int(pc["dev_local_multiplicity"]),
        handoff_robustness=int(pc["dev_handoff_robustness"]),
        dense_crowd=int(pc["dev_dense_crowd"]),
        dataset_workers=int(pc.get("workers", 4)),
        source_fps_values=tuple(float(v) for v in pc["source_fps_values"]),
        family_specs=specs,
        family_count=int(pc["dev_family_count"]),
    )
    proc_dev_frames = [training._calibration_frames(ex) for ex in proc_dev]
    proc_dev_steps = [
        training._calibration_support_steps(ex, ff)
        for ex, ff in zip(proc_dev, proc_dev_frames, strict=True)
    ]

    p065_model, base_metadata, _ = load_scene_crossing_checkpoint(f["control"])
    p065_model = p065_model.to(device).eval()
    thresholds = tuple(tuple(float(v) for v in row) for row in base_metadata["thresholds"])
    prominence = float(base_metadata["architecture"]["peak_prominence"])

    baseline = dict(
        p065=dict(
            mixed_dev=score_examples(
                p065_model, rendered_dev, rendered_dev_frames, rendered_dev_steps,
                rendered_dev_rates, thresholds, prominence, device,
            ),
            proc_dev=score_examples(
                p065_model, proc_dev, proc_dev_frames, proc_dev_steps,
                None, thresholds, prominence, device,
            ),
        )
    )
    print(
        json.dumps(
            dict(
                phase="baseline",
                baseline=baseline,
                proc_train_count=len(proc_train),
                proc_dev_count=len(proc_dev),
                compute=hardware,
            )
        ),
        flush=True,
    )

    arms = [
        train_arm(
            arm, f, out, freeze_sha,
            rendered_fit=rendered_fit,
            rendered_fit_rates=rendered_fit_rates,
            rendered_dev=rendered_dev,
            rendered_dev_frames=rendered_dev_frames,
            rendered_dev_steps=rendered_dev_steps,
            rendered_dev_rates=rendered_dev_rates,
            proc_train=proc_train,
            proc_dev=proc_dev,
            proc_dev_frames=proc_dev_frames,
            proc_dev_steps=proc_dev_steps,
            p065_model=p065_model,
            base_metadata=base_metadata,
            baseline_dev=baseline["p065"]["mixed_dev"],
            baseline_proc=baseline["p065"]["proc_dev"],
            device=device,
        )
        for arm in f["arms"]
    ]
    choices = [a["best"] for a in arms if a["best"]]
    composed_summary: dict[str, Any] | None = None
    if f.get("compose_direction_heads", False):
        entry_cands = [
            c
            for a in arms
            for c in (a.get("head_pools", {}).get("entry") or ([a["best_heads"]["entry"]] if a.get("best_heads", {}).get("entry") else []))
            if c is not None
        ]
        exit_cands = [
            c
            for a in arms
            for c in (a.get("head_pools", {}).get("exit") or ([a["best_heads"]["exit"]] if a.get("best_heads", {}).get("exit") else []))
            if c is not None
        ]
        entry_cands.sort(key=lambda r: tuple(r["rank_key"]), reverse=True)
        exit_cands.sort(key=lambda r: tuple(r["rank_key"]), reverse=True)
        max_pair_cands = int(f.get("compose_top_k_per_direction", 6))
        entry_cands = entry_cands[:max_pair_cands]
        exit_cands = exit_cands[:max_pair_cands]
        if entry_cands and exit_cands:
            cal_grid = f.get("compose_threshold_grid", [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
            ov_deltas = f.get("compose_overflow_threshold_deltas", (0.0,))
            best_pair: tuple[dict[str, Any], dict[str, Any], Any, dict[str, Any]] | None = None
            best_pair_key: tuple[int, int, int, int, int] | None = None
            for e_cand in entry_cands:
                for x_cand in exit_cands:
                    r_pair = combine_direction_logits(e_cand["r_dir_logits"], x_cand["r_dir_logits"])
                    p_pair = combine_direction_logits(e_cand["p_dir_logits"], x_cand["p_dir_logits"])
                    cal_pair = calibrate_synthetic_dev_thresholds(
                        rendered_dev, r_pair, rendered_dev_frames, rendered_dev_steps, rendered_dev_rates,
                        proc_dev, p_pair, proc_dev_frames, proc_dev_steps,
                        grid=cal_grid, overflow_deltas=ov_deltas, prominence=prominence,
                        baseline_mixed=baseline["p065"]["mixed_dev"], baseline_proc=baseline["p065"]["proc_dev"],
                    )
                    if cal_pair is None:
                        continue
                    _, cm_dev, cp_dev = cal_pair
                    p_key = (
                        1 if cp_dev["tp"] >= baseline["p065"]["proc_dev"]["tp"] else 0,
                        1 if cm_dev["cadence"].get("15.0", {}).get("fp", 0) == 0 else 0,
                        cm_dev["tp"] - cm_dev["fp"] * 3 - cm_dev["negative_fp"] * 4,
                        cp_dev["tp"] - cp_dev["fp"] * 2,
                        cm_dev["tp"] + cp_dev["tp"],
                        -cm_dev["fp"] - cp_dev["fp"],
                    )
                    if best_pair_key is None or p_key > best_pair_key:
                        best_pair_key = p_key
                        neg_p = negative_max_probabilities(rendered_dev, r_pair, rendered_dev_rates)
                        best_pair = (e_cand, x_cand, cal_pair, neg_p)
            if best_pair is not None:
                best_entry, best_exit, cal, c_neg_max = best_pair
                c_th, c_mixed, c_proc = cal
                composed_model = SceneCrossingPhysicalTimeDirectionalModel(base_period_ms=SAMPLE_PERIOD_MS)
                merged_state = {**best_entry["state"], **best_exit["state"]}
                composed_model.load_state_dict(merged_state)
                composed_model = composed_model.to(device).eval()
                ckpt_path = out / "composed-direction-heads-best.pt"
                save_checkpoint(
                    ckpt_path, base_metadata, composed_model,
                    physical_time=True, freeze_sha=freeze_sha,
                    stage=dict(
                        arm="composed-direction-heads",
                        entry_source=f"{best_entry['arm']}@ep{best_entry['epoch']}",
                        exit_source=f"{best_exit['arm']}@ep{best_exit['epoch']}",
                    ),
                    thresholds=c_th,
                )
                composed_choice = dict(
                    arm="composed-direction-heads",
                    epoch=0,
                    entry_source=dict(arm=best_entry["arm"], epoch=best_entry["epoch"], threshold=best_entry["threshold"]),
                    exit_source=dict(arm=best_exit["arm"], epoch=best_exit["epoch"], threshold=best_exit["threshold"]),
                    physical_time=True,
                    thresholds=[list(r) for r in c_th],
                    neg_max_prob=c_neg_max,
                    mixed_dev=c_mixed,
                    proc_dev=c_proc,
                    model_path=ckpt_path.as_posix(),
                    model_sha256=sha256_file(ckpt_path),
                )
                choices.append(composed_choice)
                composed_summary = dict(eligible=True, **composed_choice)
            else:
                best_entry = entry_cands[0]
                best_exit = exit_cands[0]
                r_logits = combine_direction_logits(best_entry["r_dir_logits"], best_exit["r_dir_logits"])
                p_logits = combine_direction_logits(best_entry["p_dir_logits"], best_exit["p_dir_logits"])
                c_neg_max = negative_max_probabilities(rendered_dev, r_logits, rendered_dev_rates)
                te, tx = float(best_entry["threshold"]), float(best_exit["threshold"])
                c_th = ((te, tx), (te, tx))
                composed_summary = dict(
                    eligible=False,
                    entry_source=dict(arm=best_entry["arm"], epoch=best_entry["epoch"], threshold=best_entry["threshold"], mixed_dev=best_entry["mixed_dev"], proc_dev=best_entry["proc_dev"]),
                    exit_source=dict(arm=best_exit["arm"], epoch=best_exit["epoch"], threshold=best_exit["threshold"], mixed_dev=best_exit["mixed_dev"], proc_dev=best_exit["proc_dev"]),
                    thresholds=[list(r) for r in c_th],
                    neg_max_prob=c_neg_max,
                    mixed_dev=score_logits(rendered_dev, r_logits, rendered_dev_frames, rendered_dev_steps, rendered_dev_rates, c_th, prominence),
                    proc_dev=score_logits(proc_dev, p_logits, proc_dev_frames, proc_dev_steps, None, c_th, prominence),
                )
    for a in arms:
        if "best_heads" in a:
            a["best_heads"] = {
                d: strip_direction_candidate(h)
                for d, h in a["best_heads"].items()
            }
        if "head_pools" in a:
            a["head_pools"] = {
                d: [strip_direction_candidate(c) for c in pool]
                for d, pool in a["head_pools"].items()
            }
    selected = (
        max(choices, key=lambda r: rank_key(r["mixed_dev"], r["proc_dev"]))
        if choices
        else None
    )
    runtime_parity_scenes = 0
    if selected:
        runtime_parity_scenes = verify_runtime_parity(
            Path(selected["model_path"]), dev_cases, selected["mixed_dev"]
        )
    result = dict(
        freeze_sha256=freeze_sha,
        bindings=f["bindings"],
        baseline=baseline,
        arms=arms,
        composed=composed_summary,
        selected=selected,
        decision="development_gate_passed" if selected else "no_development_winner",
        compute=hardware,
        model_device=str(device),
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        runtime_parity_scenes=runtime_parity_scenes,
        role_audit=role_audit,
        limits=f["limits"],
    )
    data.publish(Path(f["result_path"]), result)
    print(
        json.dumps(dict(phase="complete", decision=result["decision"], selected=selected)),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    run(parser.parse_args().freeze)


if __name__ == "__main__":
    main()
