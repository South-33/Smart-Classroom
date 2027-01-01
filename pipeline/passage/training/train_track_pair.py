"""Train and calibrate TrackPairCrossingModel strictly on synthetic worlds.

Zero real footage or real labels ever enter training or threshold selection.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from pipeline.passage.training.source_binding import synthetic_cache_binding, require_cache_binding, artifact_binding

from pipeline.passage.track_pair import (
    END_CONFIRM_MS,
    END_WINDOW_MS,
    PAIR_MAX_GAP_MS,
    PAIR_MIN_GAP_MS,
    START_WINDOW_MS,
    TrackObs,
    TrackPairCrossingModel,
    TrackPairEnsembleModel,
    TrackPairRuntime,
    normalize_bbox,
    pack_pair_extra,
    pack_tracklet,
    save_track_pair_checkpoint,
)
from pipeline.passage.training.curriculum import (
    CurriculumCounts,
    CurriculumWorld,
    build_curriculum,
)
from pipeline.passage.training.general_world import (
    GeneralWorldConfig,
    general_world_to_tape,
    generate_general_world,
)
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    initialize_cpu_worker,
)
from pipeline.passage.training.runtime_replay import (
    replay_runtime_tape,
    settled_events_from_snapshot,
)
from pipeline.passage.training.train import samples_for_world
from pipeline.passage.training.worlds import (
    World,
    truth_for_crowded_world,
    truth_for_world,
)


@dataclass(slots=True)
class PairSample:
    src_steps: np.ndarray
    src_mask: np.ndarray
    src_summary: np.ndarray
    dst_steps: np.ndarray
    dst_mask: np.ndarray
    dst_summary: np.ndarray
    pair_extra: np.ndarray
    y_pair: float
    y_src: float
    y_dst: float
    direction: str
    world_id: str


def _world_truth(item: CurriculumWorld) -> list[Any]:
    if isinstance(item.world, World):
        return truth_for_world(item.world)
    return truth_for_crowded_world(item.world)


def _pairs_from_build(
    item: CurriculumWorld,
    build: Any,
    *,
    pair_min_gap_ms: float = PAIR_MIN_GAP_MS,
    pair_max_gap_ms: float = PAIR_MAX_GAP_MS,
    truths_override: list[Any] | None = None,
    max_neg_per_pos: int = 0,
) -> tuple[list[PairSample], dict[str, Any]]:
    tape = build.tape
    if tape is None:
        return [], {"world_id": str(item.world.world_id), "skipped": True}

    actor_by_track: dict[tuple[str, int], list[tuple[float, str]]] = defaultdict(list)
    for row in build.scorer_labels or ():
        aid = row.get("actor_id")
        if aid is not None:
            actor_by_track[(str(row["camera_role"]), int(row["local_track_id"]))].append(
                (float(row["timestamp_ms"]), str(aid))
            )

    cam_frames: dict[str, list[float]] = {"inside": [], "outside": []}
    for cs in tape.camera_samples:
        cam_frames[str(cs.camera_role)].append(float(cs.timestamp_ms))
    for role in cam_frames:
        cam_frames[role].sort()

    first_frame_ms = {role: (ts[0] if ts else 0.0) for role, ts in cam_frames.items()}
    last_frame_ms = {role: (ts[-1] if ts else 0.0) for role, ts in cam_frames.items()}

    track_obs: dict[tuple[str, int], list[TrackObs]] = defaultdict(list)
    for obs in tape.observations:
        role = str(obs["camera_role"])
        tid = int(obs["local_track_id"])
        ts = float(obs["timestamp_ms"])
        cx, cy, w, h, yb = normalize_bbox(obs["bbox"], tuple(obs["frame_size"]))
        track_obs[(role, tid)].append(
            TrackObs(timestamp_ms=ts, cx=cx, cy=cy, w=w, h=h, y_bottom=yb)
        )
    for key in track_obs:
        track_obs[key].sort(key=lambda o: o.timestamp_ms)

    def track_actor_near(role: str, tid: int, anchor_ms: float) -> str | None:
        rows = actor_by_track.get((role, tid))
        if not rows:
            return None
        near = [aid for ts, aid in rows if abs(ts - anchor_ms) <= 1_000.0]
        if not near:
            near = [aid for _, aid in rows]
        return Counter(near).most_common(1)[0][0]

    src_endpoints: list[dict[str, Any]] = []
    dst_endpoints: list[dict[str, Any]] = []
    for (role, tid), obs_list in track_obs.items():
        if not obs_list:
            continue
        t_first = obs_list[0].timestamp_ms
        t_last = obs_list[-1].timestamp_ms
        censored_birth = abs(t_first - first_frame_ms[role]) <= 1e-3
        if last_frame_ms[role] - t_last >= END_CONFIRM_MS - 1e-6:
            win = [o for o in obs_list if o.timestamp_ms >= t_last - END_WINDOW_MS - 1e-6]
            steps, mask, summary = pack_tracklet(
                win,
                anchor_ms=t_last,
                track_first_ms=t_first,
                camera_role=role,
                is_start=False,
            )
            src_endpoints.append(
                {
                    "role": role,
                    "tid": tid,
                    "anchor_ms": t_last,
                    "anchor_obs": win[-1],
                    "actor_id": track_actor_near(role, tid, t_last),
                    "steps": steps,
                    "mask": mask,
                    "summary": summary,
                }
            )
        if not censored_birth:
            win = [o for o in obs_list if o.timestamp_ms <= t_first + START_WINDOW_MS + 1e-6]
            steps, mask, summary = pack_tracklet(
                win,
                anchor_ms=t_first,
                track_first_ms=t_first,
                camera_role=role,
                is_start=True,
            )
            dst_endpoints.append(
                {
                    "role": role,
                    "tid": tid,
                    "anchor_ms": t_first,
                    "anchor_obs": win[0],
                    "actor_id": track_actor_near(role, tid, t_first),
                    "steps": steps,
                    "mask": mask,
                    "summary": summary,
                }
            )

    truths = truths_override if truths_override is not None else _world_truth(item)
    truth_by_actor_dir: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for idx, ev in enumerate(truths):
        truth_by_actor_dir[(str(ev.actor_id), str(ev.direction))].append(
            (idx, float(ev.timestamp_ms))
        )

    candidates: list[dict[str, Any]] = []
    best_for_truth: dict[int, tuple[float, int]] = {}
    for src in src_endpoints:
        for dst in dst_endpoints:
            if src["role"] == "outside" and dst["role"] == "inside":
                direction = "entry"
            elif src["role"] == "inside" and dst["role"] == "outside":
                direction = "exit"
            else:
                continue
            gap_ms = dst["anchor_ms"] - src["anchor_ms"]
            if gap_ms < pair_min_gap_ms - 1e-6 or gap_ms > pair_max_gap_ms + 1e-6:
                continue
            s_aid = src["actor_id"]
            d_aid = dst["actor_id"]
            y_src = 0.0
            if s_aid is not None:
                for _, t_ev in truth_by_actor_dir.get((s_aid, direction), ()):
                    if t_ev - 2_500.0 <= src["anchor_ms"] <= t_ev + 1_500.0:
                        y_src = 1.0
                        break
            y_dst = 0.0
            if d_aid is not None:
                for _, t_ev in truth_by_actor_dir.get((d_aid, direction), ()):
                    if t_ev - 1_500.0 <= dst["anchor_ms"] <= t_ev + 3_500.0:
                        y_dst = 1.0
                        break
            matched_truth_idx: int | None = None
            matched_err = float("inf")
            if s_aid is not None and s_aid == d_aid:
                lo_t = min(src["anchor_ms"], dst["anchor_ms"]) - 1_500.0
                hi_t = max(src["anchor_ms"], dst["anchor_ms"]) + 1_500.0
                mid_t = 0.5 * (src["anchor_ms"] + dst["anchor_ms"])
                for t_idx, t_ev in truth_by_actor_dir.get((s_aid, direction), ()):
                    if lo_t <= t_ev <= hi_t:
                        err = abs(t_ev - mid_t)
                        if err < matched_err:
                            matched_err = err
                            matched_truth_idx = t_idx
            cand_idx = len(candidates)
            candidates.append(
                {
                    "src": src,
                    "dst": dst,
                    "direction": direction,
                    "gap_ms": gap_ms,
                    "y_src": y_src,
                    "y_dst": y_dst,
                    "matched_truth_idx": matched_truth_idx,
                }
            )
            if matched_truth_idx is not None:
                prev = best_for_truth.get(matched_truth_idx)
                if prev is None or matched_err < prev[0]:
                    best_for_truth[matched_truth_idx] = (matched_err, cand_idx)

    winner_cand_indices = {cand_idx for _, cand_idx in best_for_truth.values()}
    samples: list[PairSample] = []
    pos_samples: list[PairSample] = []
    neg_with_gap: list[tuple[float, PairSample]] = []
    for idx, c in enumerate(candidates):
        src, dst = c["src"], c["dst"]
        pair_extra = pack_pair_extra(
            src_obs=src["anchor_obs"],
            dst_obs=dst["anchor_obs"],
            dt_gap_ms=c["gap_ms"],
            direction=c["direction"],
        )
        sample = PairSample(
            src_steps=src["steps"],
            src_mask=src["mask"],
            src_summary=src["summary"],
            dst_steps=dst["steps"],
            dst_mask=dst["mask"],
            dst_summary=dst["summary"],
            pair_extra=pair_extra,
            y_pair=1.0 if idx in winner_cand_indices else 0.0,
            y_src=c["y_src"],
            y_dst=c["y_dst"],
            direction=c["direction"],
            world_id=str(item.world.world_id),
        )
        if max_neg_per_pos > 0:
            if sample.y_pair > 0.5:
                pos_samples.append(sample)
            else:
                neg_with_gap.append((abs(float(c["gap_ms"])), sample))
        else:
            samples.append(sample)
    if max_neg_per_pos > 0:
        neg_with_gap.sort(key=lambda t: t[0])
        cap = max(8, max_neg_per_pos * len(pos_samples))
        samples = pos_samples + [s for _, s in neg_with_gap[:cap]]
    meta = {
        "world_id": str(item.world.world_id),
        "family": str(item.family),
        "truths": len(truths),
        "pairs": len(samples),
        "pos_pairs": sum(1 for s in samples if s.y_pair > 0.5),
    }
    return samples, meta


def _extract_world_pairs(
    task: CurriculumWorld | tuple[Any, ...],
) -> tuple[list[PairSample], dict[str, Any]]:
    """Simulate one synthetic world and extract exact candidate pairs + labels."""
    if isinstance(task, tuple):
        item, min_gap, max_gap = task
    else:
        item, min_gap, max_gap = task, PAIR_MIN_GAP_MS, PAIR_MAX_GAP_MS
    build = samples_for_world(
        item,
        start_observe_seconds=1.0,
        include_pose=False,
        retain_scorer_labels=True,
    )
    return _pairs_from_build(
        item, build, pair_min_gap_ms=min_gap, pair_max_gap_ms=max_gap
    )


def _extract_dev_world(
    task: CurriculumWorld | tuple[Any, ...],
) -> tuple[list[PairSample], Any, list[Any], str]:
    """Build both pairs and retained tape/truth for streaming dev calibration."""
    if isinstance(task, tuple):
        item, min_gap, max_gap = task
    else:
        item, min_gap, max_gap = task, PAIR_MIN_GAP_MS, PAIR_MAX_GAP_MS
    build = samples_for_world(
        item,
        start_observe_seconds=1.0,
        include_pose=False,
        retain_scorer_labels=True,
    )
    samples, _ = _pairs_from_build(
        item, build, pair_min_gap_ms=min_gap, pair_max_gap_ms=max_gap
    )
    truths = _world_truth(item)
    return samples, build.tape, truths, str(item.world.world_id)


def _extract_general_world_task(
    task: tuple[int, float, str, str, float, float, int, bool],
) -> tuple[list[PairSample], Any, list[Any], str]:
    """Generate and track one general_world.py scene and extract TrackPair samples."""
    from types import SimpleNamespace

    seed, fps, density, tracker_yaml, min_gap, max_gap, max_neg_mult, keep_tape = task
    w = generate_general_world(
        GeneralWorldConfig(
            seed=seed,
            duration_ms=10_000.0,
            fps=fps,
            crowd_density=density,
        )
    )
    bundle = general_world_to_tape(w, tracker_yaml=tracker_yaml)
    stub = SimpleNamespace(
        world=SimpleNamespace(world_id=bundle.world_id),
        family=f"general_{density}",
    )
    samples, _ = _pairs_from_build(
        stub,  # type: ignore[arg-type]
        bundle,
        pair_min_gap_ms=min_gap,
        pair_max_gap_ms=max_gap,
        truths_override=bundle.truths,
        max_neg_per_pos=max_neg_mult,
    )
    return samples, (bundle.tape if keep_tape else None), bundle.truths, bundle.world_id


def _with_domain_randomization(items: Sequence[CurriculumWorld], *, seed_salt: str) -> list[CurriculumWorld]:
    fps_choices = (8.0, 12.0, 15.0, 20.0, 30.0)
    varied: list[CurriculumWorld] = []
    for idx, item in enumerate(items):
        opts = dict(item.observation_options or {})
        rng = random.Random(f"{seed_salt}:{item.world.seed}:{idx}")
        if "fps" not in opts:
            opts["fps"] = fps_choices[rng.randrange(len(fps_choices))]
        if "cadence" not in opts and item.family != "handoff_robustness" and rng.random() < 0.6:
            opts["cadence"] = {
                "gap_start_probability": rng.uniform(0.01, 0.07),
                "gap_min_ms": 66.0,
                "gap_max_ms": 267.0,
            }
        if "camera" not in opts and item.family != "handoff_robustness":
            opts["camera"] = {
                "inside_hfov_deg": rng.uniform(86.0, 126.0),
                "outside_hfov_deg": rng.uniform(80.0, 122.0),
                "inside_pitch_deg": rng.uniform(-16.0, 4.0),
                "outside_pitch_deg": rng.uniform(-16.0, 5.0),
                "inside_yaw_offset_deg": rng.uniform(-12.0, 12.0),
                "outside_yaw_offset_deg": rng.uniform(-14.0, 14.0),
            }
        varied.append(replace(item, observation_options=opts))
    return varied


class PairDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[PairSample],
        *,
        augment: bool = False,
        hard_neg_prob: float = 0.0,
        half_neg_mix_prob: float = 0.0,
        linger_floor_hn_prob: float = 0.0,
        linger_only: bool = False,
        brief_src_prob: float = 0.0,
    ) -> None:
        self.samples = list(samples)
        self.augment = augment
        self.hard_neg_prob = float(hard_neg_prob)
        self.half_neg_mix_prob = float(half_neg_mix_prob)
        self.linger_floor_hn_prob = float(linger_floor_hn_prob)
        self.linger_only = bool(linger_only)
        self.brief_src_prob = float(brief_src_prob)
        # Index authentic positive endpoints by direction for cross-world half-negative mixing
        # (upgrades easy (0,0) double-negatives into hard authentic 3D (1,0)/(0,1) half-negatives
        # without removing a single positive example or distorting class priors).
        self._pos_by_dir: dict[int, list[int]] = {0: [], 1: []}
        for i, item in enumerate(self.samples):
            if item.y_pair > 0.5 or (item.y_src > 0.5 and item.y_dst > 0.5):
                d_key = 1 if float(item.pair_extra[2]) > 0.5 else 0
                self._pos_by_dir[d_key].append(i)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        src_steps = s.src_steps.copy()
        src_mask = s.src_mask.copy()
        src_summary = s.src_summary.copy()
        dst_steps = s.dst_steps.copy()
        dst_mask = s.dst_mask.copy()
        dst_summary = s.dst_summary.copy()
        pair_extra = s.pair_extra.copy()
        y_pair = float(s.y_pair)
        y_src = float(s.y_src)
        y_dst = float(s.y_dst)
        # Enforce sim-to-real shortcut removal even when loading cached v1 tensors
        src_summary[0] = 0.0
        src_summary[5] = 0.0
        dst_summary[0] = 0.0
        dst_summary[5] = 0.0
        pair_extra[0] = 0.0
        pair_extra[1] = 0.0

        if self.augment:
            # 0a. Authentic cross-world half-negative mixing on (0,0) double-negatives:
            # replaces one negative side with an authentic 3D positive endpoint from the same
            # direction so PairScorer learns strict AND(src_crossing, dst_crossing).
            if (
                y_pair < 0.5
                and y_src < 0.5
                and y_dst < 0.5
                and self.half_neg_mix_prob > 0.0
                and random.random() < self.half_neg_mix_prob
            ):
                d_key = 1 if float(pair_extra[2]) > 0.5 else 0
                pos_pool = self._pos_by_dir.get(d_key)
                if pos_pool:
                    donor = self.samples[pos_pool[random.randrange(len(pos_pool))]]
                    if random.random() < 0.5:
                        src_steps = donor.src_steps.copy()
                        src_mask = donor.src_mask.copy()
                        src_summary = donor.src_summary.copy()
                        src_summary[0] = 0.0
                        src_summary[5] = 0.0
                        pair_extra[3] = float(donor.pair_extra[3])
                        pair_extra[4] = float(donor.pair_extra[4])
                        pair_extra[5] = float(donor.pair_extra[5])
                        y_src = 1.0
                    else:
                        dst_steps = donor.dst_steps.copy()
                        dst_mask = donor.dst_mask.copy()
                        dst_summary = donor.dst_summary.copy()
                        dst_summary[0] = 0.0
                        dst_summary[5] = 0.0
                        pair_extra[6] = float(donor.pair_extra[6])
                        pair_extra[7] = float(donor.pair_extra[7])
                        pair_extra[8] = float(donor.pair_extra[8])
                        y_dst = 1.0
                    pair_extra[9] = max(
                        -2.5,
                        min(2.5, math.log(max(float(pair_extra[8]), 1e-4) / max(float(pair_extra[5]), 1e-4))),
                    )
                    y_pair = 0.0
            elif (
                y_pair < 0.5
                and self.linger_floor_hn_prob > 0.0
                and random.random() < self.linger_floor_hn_prob
            ):
                d_key = 1 if float(pair_extra[2]) > 0.5 else 0
                pos_pool = self._pos_by_dir.get(d_key)
                if pos_pool:
                    donor = self.samples[pos_pool[random.randrange(len(pos_pool))]]
                    src_steps = donor.src_steps.copy()
                    src_mask = donor.src_mask.copy()
                    src_summary = donor.src_summary.copy()
                    dst_steps = donor.dst_steps.copy()
                    dst_mask = donor.dst_mask.copy()
                    dst_summary = donor.dst_summary.copy()
                    pair_extra = donor.pair_extra.copy()
                    src_summary[0] = 0.0
                    src_summary[5] = 0.0
                    dst_summary[0] = 0.0
                    dst_summary[5] = 0.0
                    pair_extra[0] = 0.0
                    pair_extra[1] = 0.0
                    valid_d = np.flatnonzero(dst_mask)
                    if len(valid_d) >= 2:
                        if (not self.linger_only) and d_key == 1 and random.random() < 0.5:
                            h0 = random.uniform(0.12, 0.24)
                            cy0 = random.uniform(max(0.88, 1.0 - 0.5 * h0 - 0.04), min(0.95, 1.0 - 0.5 * h0))
                            w0 = h0 * random.uniform(0.45, 0.90)
                            dst_steps[valid_d, 1] = cy0 + np.random.normal(0.0, 0.004, size=len(valid_d))
                            dst_steps[valid_d, 2] = w0
                            dst_steps[valid_d, 3] = h0
                            dst_steps[valid_d, 4] = np.clip(dst_steps[valid_d, 1] + 0.5 * h0, 0.0, 1.0)
                            dst_steps[valid_d, 5] = (w0 / max(h0, 1e-3)) / 2.0
                            dst_summary[3] = 0.0
                            dst_summary[4] = 0.0
                            pair_extra[7] = float(cy0)
                            pair_extra[8] = float(h0)
                        else:
                            cx0 = float(dst_steps[valid_d[0], 0])
                            cy0 = random.uniform(0.48, 0.56)
                            h0 = random.uniform(0.88, 0.99)
                            w0 = h0 * random.uniform(0.40, 0.70)
                            dst_steps[valid_d, 0] = cx0 + np.random.normal(0.0, 0.004, size=len(valid_d))
                            dst_steps[valid_d, 1] = cy0 + np.random.normal(0.0, 0.004, size=len(valid_d))
                            dst_steps[valid_d, 2] = w0
                            dst_steps[valid_d, 3] = h0
                            dst_steps[valid_d, 4] = np.clip(cy0 + 0.5 * h0, 0.0, 1.0)
                            dst_steps[valid_d, 5] = (w0 / max(h0, 1e-3)) / 2.0
                            dst_steps[valid_d, 6:10] = np.random.normal(0.0, 0.008, size=(len(valid_d), 4))
                            dst_summary[2] = 0.0
                            dst_summary[3] = 0.0
                            dst_summary[4] = 0.0
                            pair_extra[6] = float(cx0)
                            pair_extra[7] = float(cy0)
                            pair_extra[8] = float(h0)
                        pair_extra[9] = max(
                            -2.5,
                            min(2.5, math.log(max(float(pair_extra[8]), 1e-4) / max(float(pair_extra[5]), 1e-4))),
                        )
                    y_pair = 0.0
                    y_src = 1.0
                    y_dst = 0.0
            if (y_pair > 0.5 or (y_src > 0.5 and y_dst > 0.5)) and self.hard_neg_prob > 0.0 and random.random() < self.hard_neg_prob:
                kind = random.randrange(3)
                corrupt_src = random.random() < 0.5
                steps = src_steps if corrupt_src else dst_steps
                mask = src_mask if corrupt_src else dst_mask
                summ = src_summary if corrupt_src else dst_summary
                valid_idx = np.flatnonzero(mask)
                if len(valid_idx) >= 2:
                    if kind == 0:
                        is_inside_cam = float(steps[valid_idx[0], 12]) > 0.5
                        target_cx = random.uniform(0.60, 0.96) if is_inside_cam else random.uniform(0.02, 0.44)
                        anchor_cx = float(steps[valid_idx[-1 if corrupt_src else 0], 0])
                        shift = target_cx - anchor_cx
                        steps[valid_idx, 0] = np.clip(steps[valid_idx, 0] + shift, -0.2, 1.2)
                    elif kind == 1:
                        cx0 = random.uniform(0.05, 0.95)
                        cy0 = random.uniform(0.72, 0.94)
                        h0 = random.uniform(0.10, 0.45)
                        w0 = h0 * random.uniform(0.35, 0.75)
                        steps[valid_idx, 0] = cx0 + np.random.normal(0.0, 0.002, size=len(valid_idx))
                        steps[valid_idx, 1] = cy0 + np.random.normal(0.0, 0.002, size=len(valid_idx))
                        steps[valid_idx, 2] = w0
                        steps[valid_idx, 3] = h0
                        steps[valid_idx, 4] = np.clip(cy0 + 0.5 * h0, 0.0, 1.0)
                        steps[valid_idx, 5] = (w0 / max(h0, 1e-3)) / 2.0
                        steps[valid_idx, 6:10] = np.random.normal(0.0, 0.008, size=(len(valid_idx), 4))
                        summ[2] = 0.0
                        summ[3] = 0.0
                        summ[4] = 0.0
                    else:
                        rev_vals = steps[valid_idx][::-1].copy()
                        steps[valid_idx, 0:6] = rev_vals[:, 0:6]
                        steps[valid_idx, 6:10] = -rev_vals[:, 6:10]
                        summ[2] = -summ[2]
                        summ[3] = -summ[3]
                        summ[4] = -summ[4]
                    if corrupt_src:
                        a_i = int(valid_idx[-1])
                        pair_extra[3] = float(steps[a_i, 0])
                        pair_extra[4] = float(steps[a_i, 1])
                        pair_extra[5] = float(steps[a_i, 3])
                        y_src = 0.0
                    else:
                        a_i = int(valid_idx[0])
                        pair_extra[6] = float(steps[a_i, 0])
                        pair_extra[7] = float(steps[a_i, 1])
                        pair_extra[8] = float(steps[a_i, 3])
                        y_dst = 0.0
                    pair_extra[9] = max(-2.5, min(2.5, math.log(max(float(pair_extra[8]), 1e-4) / max(float(pair_extra[5]), 1e-4))))
                    y_pair = 0.0
            elif y_pair > 0.5 or (y_src > 0.5 and y_dst > 0.5):
                for is_src_side, steps, mask, summ in (
                    (True, src_steps, src_mask, src_summary),
                    (False, dst_steps, dst_mask, dst_summary),
                ):
                    valid_idx = np.flatnonzero(mask)
                    if len(valid_idx) < 2:
                        continue
                    r_aug = random.random()
                    if r_aug < 0.18:
                        scale_h = random.uniform(0.28, 0.62)
                        old_h = steps[valid_idx, 3].copy()
                        new_h = np.clip(old_h * scale_h, 0.09, 0.99)
                        crop_bottom = random.random() < 0.7
                        if crop_bottom:
                            y_top = steps[valid_idx, 1] - 0.5 * old_h
                            new_cy = np.clip(y_top + 0.5 * new_h, 0.05, 0.95)
                        else:
                            y_bot = steps[valid_idx, 4]
                            new_cy = np.clip(y_bot - 0.5 * new_h, 0.05, 0.95)
                        steps[valid_idx, 1] = new_cy
                        steps[valid_idx, 2] = np.clip(steps[valid_idx, 2] * random.uniform(0.65, 1.0), 0.03, 1.0)
                        steps[valid_idx, 3] = new_h
                        steps[valid_idx, 4] = np.clip(new_cy + 0.5 * new_h, 0.0, 1.0)
                        steps[valid_idx, 5] = np.clip((steps[valid_idx, 2] / np.maximum(new_h, 1e-3)) / 2.0, 0.0, 2.0)
                        a_i = int(valid_idx[-1 if is_src_side else 0])
                        if is_src_side:
                            pair_extra[4] = float(steps[a_i, 1])
                            pair_extra[5] = float(steps[a_i, 3])
                        else:
                            pair_extra[7] = float(steps[a_i, 1])
                            pair_extra[8] = float(steps[a_i, 3])
                        pair_extra[9] = max(-2.5, min(2.5, math.log(max(float(pair_extra[8]), 1e-4) / max(float(pair_extra[5]), 1e-4))))
                    elif r_aug < 0.30:
                        scale_up = random.uniform(1.25, 1.85)
                        new_h = np.clip(steps[valid_idx, 3] * scale_up, 0.15, 0.99)
                        new_w = np.clip(steps[valid_idx, 2] * scale_up, 0.05, 0.95)
                        new_cy = np.clip(steps[valid_idx, 1], 0.5 * new_h, 1.0 - 0.5 * new_h)
                        steps[valid_idx, 1] = new_cy
                        steps[valid_idx, 2] = new_w
                        steps[valid_idx, 3] = new_h
                        steps[valid_idx, 4] = np.clip(new_cy + 0.5 * new_h, 0.0, 1.0)
                        steps[valid_idx, 5] = np.clip((new_w / np.maximum(new_h, 1e-3)) / 2.0, 0.0, 2.0)
                        a_i = int(valid_idx[-1 if is_src_side else 0])
                        if is_src_side:
                            pair_extra[4] = float(steps[a_i, 1])
                            pair_extra[5] = float(steps[a_i, 3])
                        else:
                            pair_extra[7] = float(steps[a_i, 1])
                            pair_extra[8] = float(steps[a_i, 3])
                        pair_extra[9] = max(-2.5, min(2.5, math.log(max(float(pair_extra[8]), 1e-4) / max(float(pair_extra[5]), 1e-4))))

            if random.random() < 0.40:
                valid_d = np.flatnonzero(dst_mask)
                if len(valid_d) > 3:
                    t_cut = random.uniform(0.50, 1.45)
                    keep = dst_mask & (dst_steps[:, 10] <= t_cut + 1e-4)
                    if int(keep.sum()) >= 2:
                        dst_steps[~keep] = 0.0
                        dst_mask[:] = keep
                        v_idx = np.flatnonzero(keep)
                        i0, i1 = int(v_idx[0]), int(v_idx[-1])
                        dst_summary[0] = 0.0
                        dst_summary[1] = min(3.0, max(0.0, float(dst_steps[i1, 10] - dst_steps[i0, 10])))
                        dst_summary[2] = max(-1.5, min(1.5, float(dst_steps[i1, 0] - dst_steps[i0, 0])))
                        dst_summary[3] = max(-1.5, min(1.5, float(dst_steps[i1, 1] - dst_steps[i0, 1])))
                        dst_summary[4] = max(
                            -2.5,
                            min(2.5, math.log(max(float(dst_steps[i1, 3]), 1e-4) / max(float(dst_steps[i0, 3]), 1e-4))),
                        )
                        dst_summary[5] = 0.0

            if self.brief_src_prob > 0.0 and random.random() < self.brief_src_prob:
                valid_s = np.flatnonzero(src_mask)
                if len(valid_s) > 4:
                    keep_n = random.randint(2, 4)
                    keep_idx = valid_s[-keep_n:]
                    keep = np.zeros_like(src_mask, dtype=bool)
                    keep[keep_idx] = True
                    src_steps[~keep] = 0.0
                    src_mask[:] = keep
                    i0, i1 = int(keep_idx[0]), int(keep_idx[-1])
                    src_summary[0] = 0.0
                    src_summary[1] = min(3.0, max(0.0, float(src_steps[i1, 10] - src_steps[i0, 10])))
                    src_summary[2] = max(-1.5, min(1.5, float(src_steps[i1, 0] - src_steps[i0, 0])))
                    src_summary[3] = max(-1.5, min(1.5, float(src_steps[i1, 1] - src_steps[i0, 1])))
                    src_summary[4] = max(
                        -2.5,
                        min(2.5, math.log(max(float(src_steps[i1, 3]), 1e-4) / max(float(src_steps[i0, 3]), 1e-4))),
                    )
                    src_summary[5] = 0.0

            for steps, mask in ((src_steps, src_mask), (dst_steps, dst_mask)):
                valid_idx = np.flatnonzero(mask)
                if len(valid_idx) > 3 and random.random() < 0.35:
                    interior = valid_idx[1:-1]
                    drop_n = max(1, int(len(interior) * random.uniform(0.05, 0.20)))
                    drop = np.random.choice(interior, size=min(drop_n, len(interior)), replace=False)
                    mask[drop] = False
                    steps[drop] = 0.0
                noise = np.random.normal(0.0, 0.004, size=(steps.shape[0], 5)).astype(np.float32)
                steps[:, :5] += noise * mask[:, None]

        return {
            "src_steps": torch.from_numpy(src_steps),
            "src_mask": torch.from_numpy(src_mask),
            "src_summary": torch.from_numpy(src_summary),
            "dst_steps": torch.from_numpy(dst_steps),
            "dst_mask": torch.from_numpy(dst_mask),
            "dst_summary": torch.from_numpy(dst_summary),
            "pair_extra": torch.from_numpy(pair_extra),
            "y_pair": torch.tensor(y_pair, dtype=torch.float32),
            "y_src": torch.tensor(y_src, dtype=torch.float32),
            "y_dst": torch.tensor(y_dst, dtype=torch.float32),
        }


def _match_events_to_truth(
    events: Sequence[Any],
    truths: Sequence[Any],
    *,
    tolerance_ms: float = 3_000.0,
) -> tuple[int, int, int]:
    pairs: list[tuple[float, int, int]] = []
    for ei, ev in enumerate(events):
        ev_t = float(ev.evidence_timestamps_ms[0])
        for ti, tr in enumerate(truths):
            if str(ev.direction) != str(tr.direction):
                continue
            err = abs(ev_t - float(tr.timestamp_ms))
            if err <= tolerance_ms:
                pairs.append((err, ei, ti))
    pairs.sort(key=lambda row: row[0])
    used_e: set[int] = set()
    used_t: set[int] = set()
    for _, ei, ti in pairs:
        if ei in used_e or ti in used_t:
            continue
        used_e.add(ei)
        used_t.add(ti)
    tp = len(used_t)
    fp = len(events) - tp
    fn = len(truths) - tp
    return tp, fp, fn


def _eval_one_threshold_worker(
    task: tuple[Any, ...],
) -> dict[str, Any]:
    state_dict, dev_worlds, entry_th, exit_th, h_dim, e_dim, p_dim, factorized, rich_enc, ens_size, min_gap, max_gap = task
    if ens_size > 1:
        model: TrackPairCrossingModel | TrackPairEnsembleModel = TrackPairEnsembleModel(
            [
                TrackPairCrossingModel(
                    hidden_dim=h_dim,
                    embed_dim=e_dim,
                    pair_hidden_dim=p_dim,
                    dropout=0.0,
                    factorized=factorized,
                    rich_encoder=rich_enc,
                )
                for _ in range(ens_size)
            ]
        )
    else:
        model = TrackPairCrossingModel(
            hidden_dim=h_dim,
            embed_dim=e_dim,
            pair_hidden_dim=p_dim,
            dropout=0.0,
            factorized=factorized,
            rich_encoder=rich_enc,
        )
    model.load_state_dict(state_dict)
    model.eval()
    tp_e = fp_e = fn_e = 0
    tp_x = fp_x = fn_x = 0
    for tape, truths, world_id in dev_worlds:
        if tape is None:
            continue
        rt = TrackPairRuntime(
            model=model,
            entry_threshold=entry_th,
            exit_threshold=exit_th,
            run_id=world_id,
            device="cpu",
            cache_key=f"sweep-{id(model)}",
        )
        rt.pair_min_gap_ms = float(min_gap)
        rt.exit_pair_min_gap_ms = float(min_gap)
        rt.pair_max_gap_ms = float(max_gap)
        rt.exit_pair_max_gap_ms = float(max_gap)
        snap = replay_runtime_tape(rt, tape)
        events = settled_events_from_snapshot(snap, stream_id=world_id)
        ev_e = [e for e in events if e.direction == "entry"]
        tr_e = [t for t in truths if str(t.direction) == "entry"]
        a, b, c = _match_events_to_truth(ev_e, tr_e)
        tp_e += a
        fp_e += b
        fn_e += c
        ev_x = [e for e in events if e.direction == "exit"]
        tr_x = [t for t in truths if str(t.direction) == "exit"]
        a, b, c = _match_events_to_truth(ev_x, tr_x)
        tp_x += a
        fp_x += b
        fn_x += c
    tp = tp_e + tp_x
    fp = fp_e + fp_x
    fn = fn_e + fn_x
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "th": entry_th,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "entry": {"tp": tp_e, "fp": fp_e, "fn": fn_e},
        "exit": {"tp": tp_x, "fp": fp_x, "fn": fn_x},
    }


def main(argv: Sequence[str] | None = None) -> None:
    configure_development_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sweep-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--embed-dim", type=int, default=96)
    parser.add_argument("--pair-hidden-dim", type=int, default=192)
    parser.add_argument("--factorized", action="store_true")
    parser.add_argument("--clean-joint", action="store_true")
    parser.add_argument("--select-beta", type=float, default=0.7)
    parser.add_argument("--ensemble", type=int, default=1)
    parser.add_argument("--rich-encoder", action="store_true")
    parser.add_argument("--hard-neg-prob", type=float, default=0.0)
    parser.add_argument("--half-neg-mix-prob", type=float, default=0.0)
    parser.add_argument("--linger-floor-hn-prob", type=float, default=0.0)
    parser.add_argument("--linger-only", action="store_true")
    parser.add_argument("--brief-src-prob", type=float, default=0.0)
    parser.add_argument("--pair-min-gap-ms", type=float, default=PAIR_MIN_GAP_MS)
    parser.add_argument("--pair-max-gap-ms", type=float, default=PAIR_MAX_GAP_MS)
    parser.add_argument(
        "--clean-pause-gap-ms",
        type=float,
        default=0.0,
        help="If > pair-max-gap-ms, use this wider gap ONLY on doorway_pause_crossing / long_gap_unrelated worlds (avoiding crowded cross-actor poisoning) and as runtime max gap.",
    )
    parser.add_argument("--doorway-pause-count", type=int, default=0)
    parser.add_argument("--long-gap-neg-count", type=int, default=0)
    parser.add_argument("--general-world-count", type=int, default=0)
    parser.add_argument("--general-world-dev-count", type=int, default=0)
    parser.add_argument("--general-world-neg-mult", type=int, default=4)
    parser.add_argument(
        "--base-cache-path",
        type=Path,
        default=None,
        help="Optional existing synthetic dataset cache to extend with --general-world-count worlds.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("pipeline/passage/output/track_pair_v1"))
    parser.add_argument("--cache-path", type=Path, default=None)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "track_pair_v1.pt"
    report_path = args.out_dir / "train_report.json"
    cache_path = args.cache_path or (args.out_dir / f"dataset_cache_s{args.scale}_seed{args.seed}.pt")

    def s(n: int) -> int:
        return max(4, int(round(n * args.scale)))

    dev_scale = min(float(args.scale), 2.0)

    def sd(n: int) -> int:
        return max(4, int(round(n * dev_scale)))

    train_counts = CurriculumCounts(
        ordinary=s(200),
        crowded=s(160),
        mirrored_crowded=s(160),
        reverse_edge_negative=s(100),
        slow_out_and_back=s(80),
        archive_failure_per_pattern=s(24),
        near_jamb_transfer=s(80),
        inside_edge_entry_transfer=s(80),
        multi_crossing=s(120),
        local_multiplicity=s(80),
        handoff_robustness=s(64),
        dense_crowd=s(320),
        tangential_edge_transfer=s(64),
        doorway_pause_crossing=(s(args.doorway_pause_count) if args.doorway_pause_count > 0 else 0),
        long_gap_unrelated=(s(args.long_gap_neg_count) if args.long_gap_neg_count > 0 else 0),
    )
    dev_counts = CurriculumCounts(
        ordinary=sd(40),
        crowded=sd(32),
        mirrored_crowded=sd(32),
        reverse_edge_negative=sd(24),
        slow_out_and_back=sd(16),
        archive_failure_per_pattern=sd(6),
        near_jamb_transfer=sd(16),
        inside_edge_entry_transfer=sd(16),
        multi_crossing=sd(24),
        local_multiplicity=sd(16),
        handoff_robustness=sd(16),
        dense_crowd=sd(64),
        tangential_edge_transfer=sd(16),
        doorway_pause_crossing=(sd(max(4, args.doorway_pause_count // 5)) if args.doorway_pause_count > 0 else 0),
        long_gap_unrelated=(sd(max(4, args.long_gap_neg_count // 5)) if args.long_gap_neg_count > 0 else 0),
    )

    cache_binding = synthetic_cache_binding(
        {
            key: getattr(args, key)
            for key in (
                'scale', 'seed', 'pair_min_gap_ms', 'pair_max_gap_ms', 'clean_pause_gap_ms',
                'doorway_pause_count', 'long_gap_neg_count', 'general_world_count',
                'general_world_dev_count', 'general_world_neg_mult',
            )
        }
    )

    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        require_cache_binding(cached, cache_binding)
        train_samples = cached["train_samples"]
        dev_samples = cached["dev_samples"]
        dev_worlds = cached["dev_worlds"]
        train_world_count = int(cached.get("train_world_count", 0))
        dev_world_count = len(dev_worlds)
        print(
            json.dumps(
                {
                    "phase": "cache_loaded",
                    "train_pairs": len(train_samples),
                    "dev_pairs": len(dev_samples),
                    "dev_worlds": len(dev_worlds),
                }
            ),
            flush=True,
        )
    else:
        min_gap = float(args.pair_min_gap_ms)
        max_gap = float(args.pair_max_gap_ms)
        pause_gap = max(max_gap, float(args.clean_pause_gap_ms))
        if args.base_cache_path is not None and args.base_cache_path.is_file():
            base_cached = torch.load(args.base_cache_path, map_location="cpu", weights_only=False)
            train_samples = list(base_cached["train_samples"])
            dev_samples = list(base_cached["dev_samples"])
            dev_worlds = list(base_cached["dev_worlds"])
            train_world_count = int(base_cached.get("train_world_count", 0))
            dev_world_count = len(dev_worlds)
            print(
                json.dumps(
                    {
                        "phase": "base_cache_loaded",
                        "base_cache": str(args.base_cache_path),
                        "train_pairs": len(train_samples),
                        "dev_pairs": len(dev_samples),
                        "dev_worlds": dev_world_count,
                    }
                ),
                flush=True,
            )
        else:
            t0 = time.perf_counter()
            train_items = _with_domain_randomization(
                build_curriculum(split="tp-v1-train", counts=train_counts, base_seed=args.seed + 100),
                seed_salt="tp-v1-train",
            )
            dev_items = _with_domain_randomization(
                build_curriculum(split="tp-v1-dev", counts=dev_counts, base_seed=args.seed + 9001),
                seed_salt="tp-v1-dev",
            )
            train_world_count = len(train_items)
            dev_world_count = len(dev_items)
            print(
                json.dumps(
                    {
                        "phase": "curriculum_built",
                        "train_worlds": train_world_count,
                        "dev_worlds": dev_world_count,
                        "seconds": round(time.perf_counter() - t0, 2),
                    }
                ),
                flush=True,
            )
            t1 = time.perf_counter()
            train_samples = []
            _pause_fams = {"doorway_pause_crossing", "long_gap_unrelated"}
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                for idx, (samples, _) in enumerate(
                    pool.map(
                        _extract_world_pairs,
                        [(w, min_gap, (pause_gap if w.family in _pause_fams else max_gap)) for w in train_items],
                        chunksize=4,
                    ),
                    1,
                ):
                    train_samples.extend(samples)
                    if idx % 200 == 0 or idx == len(train_items):
                        print(
                            json.dumps(
                                {
                                    "phase": "train_extract",
                                    "worlds": idx,
                                    "total": len(train_items),
                                    "pairs": len(train_samples),
                                    "pos": sum(1 for x in train_samples if x.y_pair > 0.5),
                                    "seconds": round(time.perf_counter() - t1, 2),
                                }
                            ),
                            flush=True,
                        )

            t2 = time.perf_counter()
            dev_samples = []
            dev_worlds = []
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                for samples, tape, truths, wid in pool.map(
                    _extract_dev_world,
                    [(w, min_gap, (pause_gap if w.family in _pause_fams else max_gap)) for w in dev_items],
                    chunksize=4,
                ):
                    dev_samples.extend(samples)
                    dev_worlds.append((tape, truths, wid))
            print(
                json.dumps(
                    {
                        "phase": "dev_extract",
                        "worlds": len(dev_worlds),
                        "pairs": len(dev_samples),
                        "pos": sum(1 for x in dev_samples if x.y_pair > 0.5),
                        "seconds": round(time.perf_counter() - t2, 2),
                    }
                ),
                flush=True,
            )

        if args.general_world_count > 0:
            t_gw = time.perf_counter()
            densities = ("sparse", "medium", "crowded", "burst")
            fps_choices = (15.0, 20.0, 24.0, 30.0)
            trackers = (
                "pipeline/tracking/tracktrack.yaml",
                "pipeline/tracking/hybrid_tracktrack.yaml",
            )
            gw_tasks = [
                (
                    args.seed + 100_000 + i,
                    fps_choices[i % len(fps_choices)],
                    densities[i % len(densities)],
                    trackers[i % len(trackers)],
                    min_gap,
                    pause_gap,
                    int(args.general_world_neg_mult),
                    False,
                )
                for i in range(int(args.general_world_count))
            ]
            gw_pos = 0
            gw_total = 0
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                for samples, _, _, _ in pool.map(_extract_general_world_task, gw_tasks, chunksize=2):
                    train_samples.extend(samples)
                    gw_total += len(samples)
                    gw_pos += sum(1 for x in samples if x.y_pair > 0.5)
            train_world_count += int(args.general_world_count)
            print(
                json.dumps(
                    {
                        "phase": "general_world_train_extract",
                        "worlds": int(args.general_world_count),
                        "gw_pairs": gw_total,
                        "gw_pos": gw_pos,
                        "total_train_pairs": len(train_samples),
                        "seconds": round(time.perf_counter() - t_gw, 2),
                    }
                ),
                flush=True,
            )

        if args.general_world_dev_count > 0:
            t_gwd = time.perf_counter()
            densities = ("sparse", "medium", "crowded", "burst")
            fps_choices = (15.0, 20.0, 24.0, 30.0)
            trackers = (
                "pipeline/tracking/tracktrack.yaml",
                "pipeline/tracking/hybrid_tracktrack.yaml",
            )
            gwd_tasks = [
                (
                    args.seed + 200_000 + i,
                    fps_choices[i % len(fps_choices)],
                    densities[i % len(densities)],
                    trackers[i % len(trackers)],
                    min_gap,
                    pause_gap,
                    int(args.general_world_neg_mult),
                    True,
                )
                for i in range(int(args.general_world_dev_count))
            ]
            gwd_pos = 0
            gwd_total = 0
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                for samples, tape, truths, wid in pool.map(_extract_general_world_task, gwd_tasks, chunksize=2):
                    dev_samples.extend(samples)
                    dev_worlds.append((tape, truths, wid))
                    gwd_total += len(samples)
                    gwd_pos += sum(1 for x in samples if x.y_pair > 0.5)
            dev_world_count = len(dev_worlds)
            print(
                json.dumps(
                    {
                        "phase": "general_world_dev_extract",
                        "worlds": int(args.general_world_dev_count),
                        "gwd_pairs": gwd_total,
                        "gwd_pos": gwd_pos,
                        "total_dev_pairs": len(dev_samples),
                        "total_dev_worlds": dev_world_count,
                        "seconds": round(time.perf_counter() - t_gwd, 2),
                    }
                ),
                flush=True,
            )
        torch.save(
            {
                "binding": cache_binding,
                "train_world_count": train_world_count,
                "train_samples": train_samples,
                "dev_samples": dev_samples,
                "dev_worlds": dev_worlds,
            },
            cache_path,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_loader = DataLoader(
        PairDataset(dev_samples, augment=False),
        batch_size=512,
        shuffle=False,
    )

    pos_count = max(1, sum(1 for x in train_samples if x.y_pair > 0.5))
    neg_count = max(1, len(train_samples) - pos_count)
    pos_weight = torch.tensor([min(3.0, math.sqrt(neg_count / pos_count))], device=device)

    ens_size = max(1, int(args.ensemble))
    trained_members: list[TrackPairCrossingModel] = []
    member_best_epochs: list[int] = []
    member_best_losses: list[float] = []
    history: list[dict[str, Any]] = []

    for member_idx in range(ens_size):
        m_seed = args.seed + 1009 * member_idx
        random.seed(m_seed)
        np.random.seed(m_seed)
        torch.manual_seed(m_seed)
        member = TrackPairCrossingModel(
            hidden_dim=args.hidden_dim,
            embed_dim=args.embed_dim,
            pair_hidden_dim=args.pair_hidden_dim,
            dropout=0.15,
            factorized=bool(args.factorized),
            rich_encoder=bool(args.rich_encoder),
        ).to(device)
        train_loader = DataLoader(
            PairDataset(
                train_samples,
                augment=True,
                hard_neg_prob=args.hard_neg_prob,
                half_neg_mix_prob=args.half_neg_mix_prob,
                linger_floor_hn_prob=args.linger_floor_hn_prob,
                linger_only=args.linger_only,
                brief_src_prob=args.brief_src_prob,
            ),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.AdamW(member.parameters(), lr=args.lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

        best_dev_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0

        for epoch in range(1, args.epochs + 1):
            member.train()
            tr_loss = 0.0
            tr_n = 0
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                p_log, s_log, d_log = member(
                    batch["src_steps"], batch["src_mask"], batch["src_summary"],
                    batch["dst_steps"], batch["dst_mask"], batch["dst_summary"],
                    batch["pair_extra"],
                )
                y_src = torch.maximum(batch["y_src"], batch["y_pair"])
                y_dst = torch.maximum(batch["y_dst"], batch["y_pair"])
                y_target = (
                    torch.maximum(batch["y_pair"], y_src * y_dst)
                    if args.clean_joint
                    else batch["y_pair"]
                )
                if args.factorized:
                    loss = F.binary_cross_entropy_with_logits(s_log, y_src) + F.binary_cross_entropy_with_logits(d_log, y_dst)
                else:
                    loss_pair = F.binary_cross_entropy_with_logits(p_log, y_target, pos_weight=pos_weight)
                    loss_src = F.binary_cross_entropy_with_logits(s_log, y_src)
                    loss_dst = F.binary_cross_entropy_with_logits(d_log, y_dst)
                    loss = loss_pair + 0.25 * (loss_src + loss_dst)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                optimizer.step()
                bs = batch["y_pair"].shape[0]
                tr_loss += float(loss.item()) * bs
                tr_n += bs
            scheduler.step()

            member.eval()
            dv_loss = 0.0
            dv_n = 0
            tp = fp = fn = 0
            with torch.inference_mode():
                for batch in dev_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    p_log, s_log, d_log = member(
                        batch["src_steps"], batch["src_mask"], batch["src_summary"],
                        batch["dst_steps"], batch["dst_mask"], batch["dst_summary"],
                        batch["pair_extra"],
                    )
                    y_src = torch.maximum(batch["y_src"], batch["y_pair"])
                    y_dst = torch.maximum(batch["y_dst"], batch["y_pair"])
                    y_target = (
                        torch.maximum(batch["y_pair"], y_src * y_dst)
                        if args.clean_joint
                        else batch["y_pair"]
                    )
                    if args.factorized:
                        loss_pair = F.binary_cross_entropy_with_logits(s_log, y_src) + F.binary_cross_entropy_with_logits(d_log, y_dst)
                    else:
                        loss_pair = F.binary_cross_entropy_with_logits(p_log, y_target)
                    bs = batch["y_pair"].shape[0]
                    dv_loss += float(loss_pair.item()) * bs
                    dv_n += bs
                    if args.factorized:
                        preds = (torch.sigmoid(s_log) * torch.sigmoid(d_log)) >= 0.5
                        y = (y_src > 0.5) & (y_dst > 0.5)
                    else:
                        preds = torch.sigmoid(p_log) >= 0.5
                        y = y_target > 0.5
                    tp += int((preds & y).sum().item())
                    fp += int((preds & ~y).sum().item())
                    fn += int((~preds & y).sum().item())
            tr_loss /= max(1, tr_n)
            dv_loss /= max(1, dv_n)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            row = {
                "member": member_idx,
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "dev_pair_bce": round(dv_loss, 5),
                "dev_pair_prec": round(prec, 4),
                "dev_pair_rec": round(rec, 4),
            }
            history.append(row)
            if dv_loss < best_dev_loss:
                best_dev_loss = dv_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in member.state_dict().items()}
            if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
                print(json.dumps({"phase": "epoch", **row}), flush=True)
        assert best_state is not None
        member.load_state_dict(best_state)
        member.cpu().eval()
        trained_members.append(member)
        member_best_epochs.append(best_epoch)
        member_best_losses.append(best_dev_loss)

    model: TrackPairCrossingModel | TrackPairEnsembleModel = (
        TrackPairEnsembleModel(trained_members) if ens_size > 1 else trained_members[0]
    )
    model.cpu().eval()
    param_count = sum(p.numel() for p in model.parameters())
    full_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(
        json.dumps(
            {
                "phase": "ensemble_ready",
                "members": ens_size,
                "params": param_count,
                "best_epochs": member_best_epochs,
                "best_losses": [round(x, 5) for x in member_best_losses],
            }
        ),
        flush=True,
    )

    grid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    sweep_tasks = [
        (
            full_state,
            dev_worlds,
            th,
            th,
            args.hidden_dim,
            args.embed_dim,
            args.pair_hidden_dim,
            bool(args.factorized),
            bool(args.rich_encoder),
            ens_size,
            float(args.pair_min_gap_ms),
            max(float(args.pair_max_gap_ms), float(args.clean_pause_gap_ms)),
        )
        for th in grid
    ]
    sweep_workers = max(1, int(args.sweep_workers))
    if sweep_workers <= 1:
        sweep = [_eval_one_threshold_worker(task) for task in sweep_tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=min(len(grid), sweep_workers), initializer=initialize_cpu_worker
        ) as pool:
            sweep = list(pool.map(_eval_one_threshold_worker, sweep_tasks))

    best_e_th = 0.50
    best_e_score = (-1.0, -1.0)
    best_x_th = 0.50
    best_x_score = (-1.0, -1.0)
    beta2 = float(args.select_beta) ** 2
    for m in sweep:
        th = float(m["th"])
        for side, cur_best in (("entry", "e"), ("exit", "x")):
            sd = m[side]
            p = sd["tp"] / max(1, sd["tp"] + sd["fp"])
            r = sd["tp"] / max(1, sd["tp"] + sd["fn"])
            fb = (1.0 + beta2) * p * r / max(1e-9, beta2 * p + r)
            key = (round(fb, 6), round(p, 6))
            if cur_best == "e" and key > best_e_score:
                best_e_score = key
                best_e_th = th
            elif cur_best == "x" and key > best_x_score:
                best_x_score = key
                best_x_th = th
        print(json.dumps({"phase": "dev_stream_sweep", **m}), flush=True)

    if abs(best_e_th - best_x_th) < 1e-9:
        final_dev = next(m for m in sweep if abs(float(m["th"]) - best_e_th) < 1e-9)
    else:
        torch.set_num_threads(1)
        final_dev = _eval_one_threshold_worker(
            (
                full_state,
                dev_worlds,
                best_e_th,
                best_x_th,
                args.hidden_dim,
                args.embed_dim,
                args.pair_hidden_dim,
                bool(args.factorized),
                bool(args.rich_encoder),
                ens_size,
                float(args.pair_min_gap_ms),
                max(float(args.pair_max_gap_ms), float(args.clean_pause_gap_ms)),
            )
        )
    sha = save_track_pair_checkpoint(
        ckpt_path,
        model=model,
        entry_threshold=best_e_th,
        exit_threshold=best_x_th,
        pair_min_gap_ms=float(args.pair_min_gap_ms),
        pair_max_gap_ms=max(float(args.pair_max_gap_ms), float(args.clean_pause_gap_ms)),
        training_metadata={
            "dataset_cache": artifact_binding(cache_path),
            "seed": args.seed,
            "scale": args.scale,
            "ensemble": ens_size,
            "train_worlds": train_world_count,
            "dev_worlds": dev_world_count,
            "train_pairs": len(train_samples),
            "dev_pairs": len(dev_samples),
            "best_epochs": member_best_epochs,
            "best_dev_pair_bce": round(float(np.mean(member_best_losses)), 6),
            "synthetic_dev_streaming": final_dev,
        },
    )
    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha,
        "params": param_count,
        "best_epochs": member_best_epochs,
        "entry_threshold": best_e_th,
        "exit_threshold": best_x_th,
        "synthetic_dev_streaming": final_dev,
        "sweep": sweep,
        "history": history,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": "complete",
                "checkpoint": str(ckpt_path),
                "entry_threshold": best_e_th,
                "exit_threshold": best_x_th,
                "synthetic_dev_streaming": final_dev,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
