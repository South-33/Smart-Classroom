"""Zero-GPU, non-biometric clothing color descriptor for cross-camera passage matching.

Extracts compact CIE Lab median/std statistics from the upper torso (shirt/jacket)
and lower body (pants/skirt) using pose-guided crops with bbox fallback.
Strictly non-biometric: no faces, no embeddings, purely coarse quantized clothing color.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from pipeline.pose.body_pose import PoseKeypoints
from pipeline.runtime.native_appearance import (
    extract_lab_stats_batch,
    warm_native_appearance,
)
from pipeline.runtime.types import PersonTrack

# COCO-17 keypoint indices for torso / lower body
_L_SHOULDER = 5
_R_SHOULDER = 6
_L_HIP = 11
_R_HIP = 12
_L_KNEE = 13
_R_KNEE = 14
_KP_CONF_MIN = 0.30
_MIN_CROP_PX = 6
_TARGET_SAMPLE_GRID = 10


def _kp_xy(kps: PoseKeypoints | None, idx: int) -> tuple[float, float] | None:
    if kps is None or len(kps) <= idx:
        return None
    kp = kps[idx]
    if len(kp) < 3 or float(kp[2]) < _KP_CONF_MIN:
        return None
    return (float(kp[0]), float(kp[1]))


def _clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    ix1 = max(0, min(frame_w, int(round(x1))))
    iy1 = max(0, min(frame_h, int(round(y1))))
    ix2 = max(0, min(frame_w, int(round(x2))))
    iy2 = max(0, min(frame_h, int(round(y2))))
    if (ix2 - ix1) < _MIN_CROP_PX or (iy2 - iy1) < _MIN_CROP_PX:
        return None
    return (ix1, iy1, ix2, iy2)


def _region_boxes(
    bbox: tuple[int, int, int, int],
    pose_keypoints: PoseKeypoints | None,
    frame_w: int,
    frame_h: int,
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    bx1, by1, bx2, by2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < _MIN_CROP_PX or bh < _MIN_CROP_PX:
        return None, None

    ls = _kp_xy(pose_keypoints, _L_SHOULDER)
    rs = _kp_xy(pose_keypoints, _R_SHOULDER)
    lh = _kp_xy(pose_keypoints, _L_HIP)
    rh = _kp_xy(pose_keypoints, _R_HIP)
    lk = _kp_xy(pose_keypoints, _L_KNEE)
    rk = _kp_xy(pose_keypoints, _R_KNEE)

    # Upper torso: inner 60% between shoulders and hips when pose is confident
    upper_box: tuple[int, int, int, int] | None = None
    if ls is not None and rs is not None and (lh is not None or rh is not None):
        sx_lo, sx_hi = (min(ls[0], rs[0]), max(ls[0], rs[0]))
        sy = 0.5 * (ls[1] + rs[1])
        hips = [p for p in (lh, rh) if p is not None]
        hy = sum(p[1] for p in hips) / len(hips)
        torso_h = hy - sy
        torso_w = sx_hi - sx_lo
        if torso_h >= _MIN_CROP_PX and torso_w >= _MIN_CROP_PX:
            pad_x = 0.20 * torso_w
            upper_box = _clamp_box(
                sx_lo + pad_x,
                sy + 0.15 * torso_h,
                sx_hi - pad_x,
                hy - 0.10 * torso_h,
                frame_w,
                frame_h,
            )
    if upper_box is None:
        upper_box = _clamp_box(
            bx1 + 0.28 * bw,
            by1 + 0.22 * bh,
            bx1 + 0.72 * bw,
            by1 + 0.52 * bh,
            frame_w,
            frame_h,
        )

    # Lower body: hips to knees when pose is confident, else lower bbox
    lower_box: tuple[int, int, int, int] | None = None
    if lh is not None and rh is not None and (lk is not None or rk is not None):
        hx_lo, hx_hi = (min(lh[0], rh[0]), max(lh[0], rh[0]))
        hy = 0.5 * (lh[1] + rh[1])
        knees = [p for p in (lk, rk) if p is not None]
        ky = sum(p[1] for p in knees) / len(knees)
        leg_h = ky - hy
        leg_w = max(hx_hi - hx_lo, 0.24 * bw)
        cx = 0.5 * (hx_lo + hx_hi)
        if leg_h >= _MIN_CROP_PX:
            lower_box = _clamp_box(
                cx - 0.35 * leg_w,
                hy + 0.15 * leg_h,
                cx + 0.35 * leg_w,
                ky - 0.10 * leg_h,
                frame_w,
                frame_h,
            )
    if lower_box is None:
        lower_box = _clamp_box(
            bx1 + 0.28 * bw,
            by1 + 0.56 * bh,
            bx1 + 0.72 * bw,
            by1 + 0.84 * bh,
            frame_w,
            frame_h,
        )

    return upper_box, lower_box


def _lab_stats(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    include_std: bool = False,
) -> tuple[list[int], list[int] | None]:
    x1, y1, x2, y2 = box
    step_y = max(1, (y2 - y1) // _TARGET_SAMPLE_GRID)
    step_x = max(1, (x2 - x1) // _TARGET_SAMPLE_GRID)
    patch = np.ascontiguousarray(frame_bgr[y1:y2:step_y, x1:x2:step_x])
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    med = np.median(lab, axis=0)
    med_ints = [int(round(float(v))) for v in med]
    if not include_std:
        return med_ints, None
    std = np.std(lab.astype(np.float32), axis=0)
    std_ints = [int(round(float(v))) for v in std]
    return med_ints, std_ints


def extract_clothing_appearance(
    frame_bgr: np.ndarray | None,
    bbox: tuple[int, int, int, int],
    pose_keypoints: PoseKeypoints | None = None,
) -> dict[str, list[int]] | None:
    """Return a compact CIE Lab clothing color summary: {'u': [L,a,b], 'l': [L,a,b], 's': [sL,sa,sb]}."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return None
    frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if frame_h < _MIN_CROP_PX or frame_w < _MIN_CROP_PX:
        return None
    upper_box, lower_box = _region_boxes(bbox, pose_keypoints, frame_w, frame_h)
    if upper_box is None and lower_box is None:
        return None
    out: dict[str, list[int]] = {}
    if upper_box is not None:
        u_med, u_std = _lab_stats(frame_bgr, upper_box, include_std=True)
        out["u"] = u_med
        if u_std is not None:
            out["s"] = u_std
    if lower_box is not None:
        l_med, _ = _lab_stats(frame_bgr, lower_box, include_std=False)
        out["l"] = l_med
    return out or None


def attach_track_appearance(
    frame_bgr: np.ndarray | None,
    person_tracks: Sequence[PersonTrack],
) -> None:
    """Populate track.appearance in-place for all person tracks in a frame."""
    if frame_bgr is None or not person_tracks:
        return
    if _attach_track_appearance_native(frame_bgr, person_tracks):
        return
    for track in person_tracks:
        track.appearance = extract_clothing_appearance(
            frame_bgr,
            track.bbox,
            track.pose_keypoints,
        )


def _attach_track_appearance_native(
    frame_bgr: np.ndarray,
    person_tracks: Sequence[PersonTrack],
) -> bool:
    if not warm_native_appearance() or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return False
    frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if frame_h < _MIN_CROP_PX or frame_w < _MIN_CROP_PX:
        for track in person_tracks:
            track.appearance = None
        return True

    boxes: list[tuple[int, int, int, int]] = []
    include_std: list[int] = []
    mapping: list[tuple[int, int]] = []
    for track in person_tracks:
        upper_box, lower_box = _region_boxes(
            track.bbox, track.pose_keypoints, frame_w, frame_h
        )
        u_idx = -1
        l_idx = -1
        if upper_box is not None:
            u_idx = len(boxes)
            boxes.append(upper_box)
            include_std.append(1)
        if lower_box is not None:
            l_idx = len(boxes)
            boxes.append(lower_box)
            include_std.append(0)
        mapping.append((u_idx, l_idx))

    if not boxes:
        for track in person_tracks:
            track.appearance = None
        return True

    solved = extract_lab_stats_batch(
        frame_bgr,
        np.asarray(boxes, dtype=np.int32),
        np.asarray(include_std, dtype=np.uint8),
    )
    if solved is None:
        return False
    out_med, out_std = solved
    med_list = out_med.tolist()
    std_list = out_std.tolist()
    for track, (u_idx, l_idx) in zip(person_tracks, mapping, strict=True):
        if u_idx < 0 and l_idx < 0:
            track.appearance = None
            continue
        out: dict[str, list[int]] = {}
        if u_idx >= 0:
            out["u"] = med_list[u_idx]
            out["s"] = std_list[u_idx]
        if l_idx >= 0:
            out["l"] = med_list[l_idx]
        track.appearance = out
    return True
