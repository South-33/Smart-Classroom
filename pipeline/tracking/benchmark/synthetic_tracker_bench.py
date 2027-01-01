"""Synthetic 3D crowded-doorway tracker benchmark (zero real-data leakage).

Evaluates any tracker implementing `update(det_rows_nx6) -> pred_rows_mx8`
(where pred_rows[:, :4] is xyxy and pred_rows[:, 4] is track_id) across a
diverse suite of seeded general 3D worlds (walks, runs, jumps, spins, backward,
sidesteps, pauses, doorway bursts, 2..22 people, 15/20/30 FPS).

Computes MOTA, IDF1, IDSW, Frag, HOTA@0.5, Recall, Precision, and latency.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from pipeline.passage.training.general_world import (
    GeneralWorldConfig,
    generate_general_world,
)


@dataclass(frozen=True, slots=True)
class TrackerBenchSuite:
    worlds: tuple[dict[str, Any], ...]


def build_synthetic_tracker_suite(
    *,
    base_seed: int = 50000,
    num_worlds: int = 24,
    duration_ms: float = 10000.0,
) -> TrackerBenchSuite:
    """Generate a deterministic, diverse multi-density multi-FPS 3D test suite."""
    densities = ("light", "medium", "dense", "dense")
    fps_list = (15.0, 20.0, 24.0, 30.0)
    worlds = []
    for i in range(num_worlds):
        cfg = GeneralWorldConfig(
            seed=base_seed + i * 17,
            duration_ms=duration_ms,
            fps=fps_list[i % len(fps_list)],
            crowd_density=densities[i % len(densities)],
            randomize_cameras=True,
            enable_dynamic_behaviors=True,
        )
        worlds.append(generate_general_world(cfg))
    return TrackerBenchSuite(worlds=tuple(worlds))


def _iou_matrix(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.empty((len(gt_boxes), len(pred_boxes)), dtype=np.float64)
    ix1 = np.maximum(gt_boxes[:, None, 0], pred_boxes[None, :, 0])
    iy1 = np.maximum(gt_boxes[:, None, 1], pred_boxes[None, :, 1])
    ix2 = np.minimum(gt_boxes[:, None, 2], pred_boxes[None, :, 2])
    iy2 = np.minimum(gt_boxes[:, None, 3], pred_boxes[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    ga = np.maximum(0.0, (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]))
    pa = np.maximum(0.0, (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1]))
    union = np.maximum(1e-6, ga[:, None] + pa[None, :] - inter)
    return inter / union


def evaluate_tracker_on_suite(
    suite: TrackerBenchSuite,
    tracker_factory: Callable[[float], Any],
    *,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """Run tracker across every (world, camera) sequence and aggregate MOT metrics."""
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    total_frag = 0
    idtp_total = 0
    assa_sum = 0.0
    assa_count = 0
    frame_times_ms: list[float] = []

    for w_idx, world in enumerate(suite.worlds):
        fps = float(world["fps"])
        for role in ("inside", "outside"):
            tracker = tracker_factory(fps)
            last_matched_pred: dict[int, int] = {}
            was_tracked: dict[int, bool] = {}
            # Global sequence co-occurrence counts for IDF1 & AssA
            pair_counts: dict[tuple[int, int], int] = defaultdict(int)
            gt_counts: dict[int, int] = defaultdict(int)
            pred_counts: dict[int, int] = defaultdict(int)
            matched_pairs_seq: list[tuple[int, int]] = []

            for fr in world["frames"]:
                cam_fr = fr[role]
                det_rows = cam_fr["det_rows"]
                gt_list = cam_fr["gt_tracks"]

                t0 = time.perf_counter()
                pred_rows = tracker.update(det_rows)
                frame_times_ms.append((time.perf_counter() - t0) * 1000.0)

                if pred_rows is None or len(pred_rows) == 0:
                    pred_arr = np.empty((0, 8), dtype=np.float32)
                else:
                    pred_arr = np.asarray(pred_rows, dtype=np.float32)

                gt_ids = [int(g["int_id"]) for g in gt_list]
                gt_boxes = (
                    np.asarray([g["bbox_visible"] for g in gt_list], dtype=np.float64)
                    if gt_list
                    else np.empty((0, 4), dtype=np.float64)
                )
                pred_ids = [int(round(float(r[4]))) for r in pred_arr]
                pred_boxes = pred_arr[:, :4].astype(np.float64) if len(pred_arr) else np.empty((0, 4), dtype=np.float64)

                for gid in gt_ids:
                    gt_counts[gid] += 1
                for pid in pred_ids:
                    pred_counts[pid] += 1

                total_gt += len(gt_ids)
                total_pred += len(pred_ids)

                matched_gt_set: set[int] = set()
                if len(gt_ids) > 0 and len(pred_ids) > 0:
                    ious = _iou_matrix(gt_boxes, pred_boxes)
                    # Prefer keeping existing IDs on near-ties (standard CLEAR-MOT)
                    cost = 1.0 - ious
                    r_idx, c_idx = linear_sum_assignment(cost)
                    tp_frame = 0
                    for r, c in zip(r_idx, c_idx):
                        if ious[r, c] >= iou_thresh:
                            tp_frame += 1
                            gid = gt_ids[r]
                            pid = pred_ids[c]
                            matched_gt_set.add(gid)
                            pair_counts[(gid, pid)] += 1
                            matched_pairs_seq.append((gid, pid))
                            prev_pid = last_matched_pred.get(gid)
                            if prev_pid is not None and prev_pid != pid:
                                total_idsw += 1
                            if gid in was_tracked and not was_tracked[gid]:
                                total_frag += 1
                            last_matched_pred[gid] = pid
                            was_tracked[gid] = True
                    total_tp += tp_frame
                    total_fn += len(gt_ids) - tp_frame
                    total_fp += len(pred_ids) - tp_frame
                else:
                    total_fn += len(gt_ids)
                    total_fp += len(pred_ids)

                for gid in gt_ids:
                    if gid not in matched_gt_set and gid in was_tracked:
                        was_tracked[gid] = False

            # Sequence IDF1 via optimal bipartite assignment between GT IDs and Pred IDs
            unique_g = sorted(gt_counts.keys())
            unique_p = sorted(pred_counts.keys())
            if unique_g and unique_p:
                mat = np.zeros((len(unique_g), len(unique_p)), dtype=np.float64)
                g_map = {g: i for i, g in enumerate(unique_g)}
                p_map = {p: j for j, p in enumerate(unique_p)}
                for (g, p), cnt in pair_counts.items():
                    mat[g_map[g], p_map[p]] = cnt
                ri, ci = linear_sum_assignment(-mat)
                idtp_total += int(sum(mat[r, c] for r, c in zip(ri, ci)))

            # Sequence AssA@0.5 (HOTA association score)
            for gid, pid in matched_pairs_seq:
                tpa = pair_counts[(gid, pid)]
                fna = gt_counts[gid] - tpa
                fpa = pred_counts[pid] - tpa
                assa_sum += tpa / max(1, tpa + fna + fpa)
                assa_count += 1

    mota = 1.0 - (total_fn + total_fp + total_idsw) / max(1, total_gt)
    idf1 = (2.0 * idtp_total) / max(1, total_gt + total_pred)
    deta = total_tp / max(1, total_tp + total_fn + total_fp)
    assa = assa_sum / max(1, assa_count)
    hota = math.sqrt(max(0.0, deta * assa))
    prec = total_tp / max(1, total_tp + total_fp)
    rec = total_tp / max(1, total_tp + total_fn)

    ft_sorted = sorted(frame_times_ms)
    mean_ms = float(np.mean(ft_sorted)) if ft_sorted else 0.0
    p95_ms = ft_sorted[min(len(ft_sorted) - 1, int(0.95 * len(ft_sorted)))] if ft_sorted else 0.0

    return {
        "HOTA": round(hota * 100.0, 2),
        "IDF1": round(idf1 * 100.0, 2),
        "MOTA": round(mota * 100.0, 2),
        "DetA": round(deta * 100.0, 2),
        "AssA": round(assa * 100.0, 2),
        "Prec": round(prec * 100.0, 2),
        "Rec": round(rec * 100.0, 2),
        "IDSW": int(total_idsw),
        "Frag": int(total_frag),
        "GT": int(total_gt),
        "TP": int(total_tp),
        "FP": int(total_fp),
        "FN": int(total_fn),
        "mean_ms": round(mean_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "frames": len(frame_times_ms),
    }
