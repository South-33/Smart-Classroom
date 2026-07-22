from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from typing import Iterable, Sequence

import numpy as np


BASE_FEATURE_NAMES: tuple[str, ...] = (
    "visible_ratio",
    "duration_frames",
    "duration_ms",
    "first_cx",
    "last_cx",
    "min_cx",
    "max_cx",
    "x_progress",
    "x_range",
    "first_cy",
    "last_cy",
    "min_cy",
    "max_cy",
    "y_progress",
    "y_range",
    "first_area",
    "last_area",
    "max_area",
    "mean_area",
    "area_growth",
    "area_peak_to_last",
    "last_visible_fraction",
    "edge_touch_ratio",
    "last_edge_touch",
    "missing_ratio",
    "track_id_changes",
)

SEQUENCE_SAMPLE_POINTS: tuple[float, ...] = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
SEQUENCE_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{name}_{int(point * 1000):04d}"
    for point in SEQUENCE_SAMPLE_POINTS
    for name in ("seq_cx", "seq_cy", "seq_area", "seq_visible")
)

SHAPE_FEATURE_NAMES: tuple[str, ...] = (
    "area_peak_index",
    "area_peak_cx",
    "area_peak_cy",
    "area_pre_peak_growth",
    "area_post_peak_retention",
    "area_tail_mean",
    "area_head_mean",
    "area_tail_over_head",
    "cx_tail_mean",
    "cy_tail_mean",
    "visible_tail_ratio",
    "visible_head_ratio",
    "last_left_edge",
    "last_right_edge",
    "last_top_edge",
    "last_bottom_edge",
)

GEOMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "floor_valid_ratio",
    "lower_ray_bottom_clipped_ratio",
    "floor_first_x",
    "floor_last_x",
    "floor_min_x",
    "floor_max_x",
    "floor_x_progress",
    "floor_x_range",
    "floor_first_y",
    "floor_last_y",
    "floor_min_y",
    "floor_max_y",
    "floor_y_progress",
    "floor_y_range",
    "floor_head_x_mean",
    "floor_tail_x_mean",
    "floor_head_y_mean",
    "floor_tail_y_mean",
    "floor_tail_inside_door_ratio",
    "floor_tail_commit_ratio",
    "floor_peak_y_index",
    "floor_last_commit_margin",
    "floor_max_commit_margin",
    "floor_last_inside_door",
    "floor_last_committed",
)

MOTION_FEATURE_NAMES: tuple[str, ...] = (
    "cx_path_length",
    "cy_path_length",
    "area_path_length",
    "cx_net_over_path",
    "cy_net_over_path",
    "area_net_over_path",
    "cx_reversal_rate",
    "cy_reversal_rate",
    "area_reversal_rate",
    "head_cx_slope",
    "head_cy_slope",
    "head_area_slope",
    "tail_cx_slope",
    "tail_cy_slope",
    "tail_area_slope",
    "visible_run_count_norm",
    "longest_visible_run_ratio",
    "tail_missing_ratio",
    "head_missing_ratio",
)

POSE_FEATURE_NAMES: tuple[str, ...] = (
    "mean_torso_yaw",
    "yaw_progress",
    "eye_visibility_ratio",
    "facing_motion_alignment",
)

FEATURE_NAMES: tuple[str, ...] = BASE_FEATURE_NAMES + SEQUENCE_FEATURE_NAMES + SHAPE_FEATURE_NAMES + GEOMETRY_FEATURE_NAMES + MOTION_FEATURE_NAMES + POSE_FEATURE_NAMES

CONFIDENCE_BANDS: tuple[tuple[float, float], ...] = (
    (0.95, 0.05),
    (0.97, 0.03),
    (0.98, 0.02),
    (0.99, 0.01),
    (0.992, 0.008),
    (0.995, 0.005),
)

RECOMMENDED_ENTRY_THRESHOLD = 0.99
RECOMMENDED_NOT_ENTRY_THRESHOLD = 0.03
RECOMMENDED_MIN_VISIBLE_RATIO = 0.20
RECOMMENDED_ENTRY_MIN_VISIBLE_TAIL_RATIO = 0.20
RECOMMENDED_ENTRY_MIN_PEAK_AREA = 0.04
RECOMMENDED_ENTRY_MIN_FLOOR_COMMIT_MARGIN = -1.20
RECOMMENDED_NOT_ENTRY_VISIBLE_RATIO = 0.95
RECOMMENDED_NOT_ENTRY_TAIL_AREA = 0.05
RECOMMENDED_NOT_ENTRY_PEAK_RETENTION = 0.85

POLICY_PARAM_NAMES: tuple[str, ...] = (
    "entry_threshold",
    "not_entry_threshold",
    "min_visible_ratio",
    "entry_min_visible_tail_ratio",
    "entry_min_peak_area",
    "entry_min_floor_commit_margin",
    "not_entry_visible_ratio",
    "not_entry_tail_area",
    "not_entry_peak_retention",
)


@dataclass(slots=True)
class EntryClassifierResult:
    model_path: Path
    report_path: Path
    accuracy: float
    confusion: list[list[int]]
    feature_importance: list[dict[str, float]]


@dataclass(slots=True)
class EntryPrediction:
    probability: float
    label: str
    threshold: float
    visible_ratio: float
    reason: str


@dataclass(slots=True)
class InsideEntryConfirmation:
    confirmed: bool
    probability: float
    model_with_persistent_presence: bool
    stable_geometry_commit: bool
    size_committed: bool
    peak_area: float
    visible_tail_ratio: float
    floor_last_commit_margin: float
    reason: str


def evaluate_inside_entry_confirmation(
    probability: float,
    features: Sequence[float] | np.ndarray,
    *,
    probability_threshold: float = 0.5,
    min_visible_tail_ratio: float = 0.2,
    min_peak_area_fraction: float = RECOMMENDED_ENTRY_MIN_PEAK_AREA,
    stable_tail_commit_ratio: float = 0.9,
    stable_visible_tail_ratio: float = 0.8,
    min_floor_commit_margin: float = 0.0,
) -> InsideEntryConfirmation:
    values = np.asarray(features, dtype=np.float32).reshape(-1)
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    visible_tail = float(values[feature_index["visible_tail_ratio"]])
    peak_area = float(values[feature_index["max_area"]])
    floor_last_committed = float(values[feature_index["floor_last_committed"]])
    floor_tail_commit_ratio = float(values[feature_index["floor_tail_commit_ratio"]])
    floor_last_commit_margin = float(values[feature_index["floor_last_commit_margin"]])
    size_committed = peak_area >= min_peak_area_fraction
    model_with_persistent_presence = (
        probability >= probability_threshold
        and visible_tail >= min_visible_tail_ratio
        and size_committed
    )
    stable_geometry_commit = (
        floor_last_committed >= 1.0
        and floor_tail_commit_ratio >= stable_tail_commit_ratio
        and floor_last_commit_margin >= min_floor_commit_margin
        and visible_tail >= stable_visible_tail_ratio
        and size_committed
    )
    confirmed = model_with_persistent_presence or stable_geometry_commit
    reason = (
        "model, near-camera size, and persistent inside presence"
        if model_with_persistent_presence
        else "stable calibrated floor commit"
        if stable_geometry_commit
        else "inside evidence remains ambiguous"
    )
    return InsideEntryConfirmation(
        confirmed=confirmed,
        probability=float(probability),
        model_with_persistent_presence=bool(model_with_persistent_presence),
        stable_geometry_commit=bool(stable_geometry_commit),
        size_committed=bool(size_committed),
        peak_area=peak_area,
        visible_tail_ratio=visible_tail,
        floor_last_commit_margin=floor_last_commit_margin,
        reason=reason,
    )


def load_samples_jsonl(path: Path) -> list[dict]:
    samples = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            clean = line.strip()
            if clean:
                samples.append(json.loads(clean))
    return samples


def features_from_sample(sample: dict, *, frame_width: int = 1280, frame_height: int = 720) -> np.ndarray:
    params = _sample_params(sample)
    frame_width = int(params.get("frame_width") or frame_width)
    frame_height = int(params.get("frame_height") or frame_height)
    frames = _sample_frames(sample)
    boxes = []
    frame_series = []
    visible_fractions = []
    track_ids = []
    frame_indices = []
    timestamps = []
    edge_touches = []
    for frame in frames:
        bbox = _frame_get(frame, "bbox_xyxy")
        if bbox is None:
            frame_series.append(
                {
                    "x1": 0.0,
                    "y1": 0.0,
                    "x2": 0.0,
                    "y2": 0.0,
                    "cx": 0.0,
                    "cy": 0.0,
                    "area": 0.0,
                    "visible": 0.0,
                    "edge": False,
                }
            )
            continue
        x1, y1, x2, y2 = [float(value) for value in bbox]
        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        box = (
            {
                "cx": ((x1 + x2) / 2.0) / frame_width,
                "cy": ((y1 + y2) / 2.0) / frame_height,
                "area": (width * height) / max(1.0, float(frame_width * frame_height)),
            }
        )
        boxes.append(box)
        visible_fractions.append(float(_frame_get(frame, "visible_fraction") or 0.0))
        track_ids.append(int(_frame_get(frame, "track_id") or 0))
        frame_indices.append(int(_frame_get(frame, "frame_index") or 0))
        timestamps.append(float(_frame_get(frame, "timestamp_ms") or 0.0))
        edge_touch = (
            x1 <= frame_width * 0.03
            or y1 <= frame_height * 0.03
            or x2 >= frame_width * 0.97
            or y2 >= frame_height * 0.97
        )
        edge_touches.append(edge_touch)
        frame_series.append(
            {
                "x1": x1 / frame_width,
                "y1": y1 / frame_height,
                "x2": x2 / frame_width,
                "y2": y2 / frame_height,
                "cx": box["cx"],
                "cy": box["cy"],
                "area": box["area"],
                "visible": float(_frame_get(frame, "visible_fraction") or 0.0),
                "edge": edge_touch,
                "left_edge": 1.0 if x1 <= frame_width * 0.03 else 0.0,
                "right_edge": 1.0 if x2 >= frame_width * 0.97 else 0.0,
                "top_edge": 1.0 if y1 <= frame_height * 0.03 else 0.0,
                "bottom_edge": 1.0 if y2 >= frame_height * 0.97 else 0.0,
                "keypoints": _frame_get(frame, "keypoints"),
            }
        )

    total_frames = max(1, len(frames))
    if not boxes:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    cxs = [box["cx"] for box in boxes]
    cys = [box["cy"] for box in boxes]
    areas = [box["area"] for box in boxes]
    duration_frames = (frame_indices[-1] - frame_indices[0] + 1) if frame_indices else 0
    duration_ms = (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
    track_id_changes = sum(1 for left, right in zip(track_ids, track_ids[1:]) if left != right)

    base_values = (
        len(boxes) / total_frames,
        duration_frames / 120.0,
        duration_ms / 4000.0,
        cxs[0],
        cxs[-1],
        min(cxs),
        max(cxs),
        cxs[-1] - cxs[0],
        max(cxs) - min(cxs),
        cys[0],
        cys[-1],
        min(cys),
        max(cys),
        cys[-1] - cys[0],
        max(cys) - min(cys),
        areas[0],
        areas[-1],
        max(areas),
        mean(areas),
        areas[-1] / max(areas[0], 1e-6),
        areas[-1] / max(max(areas), 1e-6),
        visible_fractions[-1] if visible_fractions else 0.0,
        sum(1 for value in edge_touches if value) / max(1, len(edge_touches)),
        1.0 if edge_touches and edge_touches[-1] else 0.0,
        1.0 - (len(boxes) / total_frames),
        track_id_changes / max(1, len(track_ids) - 1),
    )
    sequence_values = _sequence_values(frame_series, total_frames)
    shape_values = _shape_values(frame_series, boxes)
    geometry_values = _geometry_values(frame_series, params, frame_width, frame_height)
    motion_values = _motion_values(frame_series)
    pose_values = _pose_values(frame_series)
    return np.asarray(base_values + sequence_values + shape_values + geometry_values + motion_values + pose_values, dtype=np.float32)


def _pose_values(frame_series: list[dict[str, float | bool]]) -> tuple[float, ...]:
    if not frame_series:
        return (0.0,) * len(POSE_FEATURE_NAMES)

    yaws = []
    eye_vis_count = 0
    total_valid = 0

    for row in frame_series:
        kpts = row.get("keypoints")
        if kpts is None:
            continue
        kpts = np.asarray(kpts, dtype=np.float32)
        if kpts.ndim < 2 or kpts.shape[0] < 7:
            continue
        total_valid += 1

        leye_c, reye_c = float(kpts[1][2]), float(kpts[2][2])
        if leye_c >= 0.30 and reye_c >= 0.30:
            eye_vis_count += 1

        lsh, rsh = kpts[5][:2], kpts[6][:2]
        lsh_c, rsh_c = float(kpts[5][2]), float(kpts[6][2])
        if lsh_c >= 0.30 and rsh_c >= 0.30:
            sh_dx = rsh[0] - lsh[0]
            sh_dy = rsh[1] - lsh[1]
            yaw_deg = math.degrees(math.atan2(sh_dy, sh_dx)) % 360.0
            yaws.append(yaw_deg)

    if not yaws:
        return (0.0, 0.0, 0.0, 0.0)

    mean_yaw = float(np.mean(yaws)) / 360.0
    yaw_progress = float(abs(yaws[-1] - yaws[0])) / 360.0
    eye_vis_ratio = eye_vis_count / max(1, total_valid)

    first_cx = float(frame_series[0].get("cx", 0.5))
    last_cx = float(frame_series[-1].get("cx", 0.5))
    first_cy = float(frame_series[0].get("cy", 0.5))
    last_cy = float(frame_series[-1].get("cy", 0.5))

    motion_dx = last_cx - first_cx
    motion_dy = last_cy - first_cy
    motion_len = math.hypot(motion_dx, motion_dy)

    if motion_len > 0.05:
        motion_angle = math.degrees(math.atan2(motion_dy, motion_dx)) % 360.0
        facing_diff = abs(yaws[-1] - motion_angle) % 360.0
        facing_alignment = float(math.cos(math.radians(facing_diff)))
    else:
        facing_alignment = 0.0

    return (mean_yaw, yaw_progress, eye_vis_ratio, facing_alignment)


def _sequence_values(frame_series: list[dict[str, float | bool]], total_frames: int) -> tuple[float, ...]:
    if not frame_series:
        return (0.0,) * len(SEQUENCE_FEATURE_NAMES)

    values: list[float] = []
    last_index = max(0, min(len(frame_series), total_frames) - 1)
    for point in SEQUENCE_SAMPLE_POINTS:
        index = int(round(point * last_index))
        row = frame_series[min(index, len(frame_series) - 1)]
        values.extend(
            (
                float(row.get("cx", 0.0)),
                float(row.get("cy", 0.0)),
                float(row.get("area", 0.0)),
                float(row.get("visible", 0.0)),
            )
        )
    return tuple(values)


def _shape_values(frame_series: list[dict[str, float | bool]], boxes: list[dict[str, float]]) -> tuple[float, ...]:
    if not frame_series or not boxes:
        return (0.0,) * len(SHAPE_FEATURE_NAMES)

    areas = [float(row.get("area", 0.0)) for row in frame_series]
    peak_index = max(range(len(areas)), key=areas.__getitem__)
    peak_area = max(areas[peak_index], 0.0)
    peak_row = frame_series[peak_index]
    first_area = max(float(next((row.get("area", 0.0) for row in frame_series if float(row.get("area", 0.0)) > 0.0), 0.0)), 0.0)
    last_area = max(float(next((row.get("area", 0.0) for row in reversed(frame_series) if float(row.get("area", 0.0)) > 0.0), 0.0)), 0.0)
    window = max(1, int(round(len(frame_series) * 0.2)))
    head = frame_series[:window]
    tail = frame_series[-window:]
    head_area_mean = _row_mean(head, "area")
    tail_area_mean = _row_mean(tail, "area")
    last_visible = next((row for row in reversed(frame_series) if float(row.get("visible", 0.0)) > 0.0), frame_series[-1])

    values = (
        peak_index / max(1, len(frame_series) - 1),
        float(peak_row.get("cx", 0.0)),
        float(peak_row.get("cy", 0.0)),
        peak_area / max(first_area, 1e-6),
        last_area / max(peak_area, 1e-6),
        tail_area_mean,
        head_area_mean,
        tail_area_mean / max(head_area_mean, 1e-6),
        _row_mean(tail, "cx"),
        _row_mean(tail, "cy"),
        _row_mean(tail, "visible"),
        _row_mean(head, "visible"),
        float(last_visible.get("left_edge", 0.0)),
        float(last_visible.get("right_edge", 0.0)),
        float(last_visible.get("top_edge", 0.0)),
        float(last_visible.get("bottom_edge", 0.0)),
    )
    return values


def _geometry_values(frame_series: list[dict[str, float | bool]], params: dict, frame_width: int, frame_height: int) -> tuple[float, ...]:
    floor_points: list[tuple[float, float] | None] = []
    for row in frame_series:
        floor_points.append(_floor_point_from_bbox_row(row, params, frame_width, frame_height))
    valid_points = [point for point in floor_points if point is not None]
    if not frame_series or not valid_points:
        return (0.0,) * len(GEOMETRY_FEATURE_NAMES)

    xs = [point[0] for point in valid_points]
    ys = [point[1] for point in valid_points]
    window = max(1, int(round(len(floor_points) * 0.2)))
    head_points = [point for point in floor_points[:window] if point is not None]
    tail_points = [point for point in floor_points[-window:] if point is not None]
    tail_points = tail_points or [valid_points[-1]]
    head_points = head_points or [valid_points[0]]

    door_center_val = params.get("door_center_x")
    door_width_val = params.get("door_width")
    commit_y_val = params.get("entry_commit_y")
    door_center_x = float(door_center_val if door_center_val is not None else 0.0)
    door_half_width = float(door_width_val if door_width_val is not None else 1.05) * 0.5
    entry_commit_y = float(commit_y_val if commit_y_val is not None else -0.18)
    peak_y_index = max(range(len(floor_points)), key=lambda index: floor_points[index][1] if floor_points[index] is not None else -1e9)
    last_x, last_y = valid_points[-1]
    max_y = max(ys)

    values = (
        len(valid_points) / max(1, len(frame_series)),
        _row_mean(frame_series, "bottom_edge"),
        xs[0],
        xs[-1],
        min(xs),
        max(xs),
        xs[-1] - xs[0],
        max(xs) - min(xs),
        ys[0],
        ys[-1],
        min(ys),
        max_y,
        ys[-1] - ys[0],
        max_y - min(ys),
        _point_mean(head_points, 0),
        _point_mean(tail_points, 0),
        _point_mean(head_points, 1),
        _point_mean(tail_points, 1),
        _inside_door_ratio(tail_points, door_center_x, door_half_width),
        sum(1 for _, y in tail_points if y >= entry_commit_y) / max(1, len(tail_points)),
        peak_y_index / max(1, len(floor_points) - 1),
        last_y - entry_commit_y,
        max_y - entry_commit_y,
        1.0 if abs(last_x - door_center_x) <= door_half_width else 0.0,
        1.0 if (last_y >= entry_commit_y and abs(last_x - door_center_x) <= door_half_width) else 0.0,
    )
    return values


def _floor_point_from_bbox_row(
    row: dict[str, float | bool],
    params: dict,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float] | None:
    if float(row.get("visible", 0.0)) <= 0.0:
        return None

    sx = float(row.get("cx", 0.0)) * frame_width
    sy = float(row.get("y2", 0.0)) * frame_height
    camera_height_val = params.get("camera_height")
    camera_x_val = params.get("camera_x")
    camera_y_val = params.get("camera_y")
    yaw_val = params.get("camera_yaw_deg")
    pitch_val = params.get("camera_pitch_deg")
    fov_val = params.get("fov_deg")

    camera_height = float(camera_height_val if camera_height_val is not None else 1.35)
    camera_x = float(camera_x_val if camera_x_val is not None else 0.72)
    camera_y = float(camera_y_val if camera_y_val is not None else -0.05)
    yaw = math.radians(float(yaw_val if yaw_val is not None else 180.0))
    pitch = math.radians(float(pitch_val if pitch_val is not None else -5.0))
    fov = float(fov_val if fov_val is not None else 80.0)
    focal = (frame_width / 2.0) / math.tan(math.radians(fov) / 2.0)
    if focal <= 0:
        return None

    ray_x1 = (sx - (frame_width / 2.0)) / focal
    ray_y2 = 1.0
    ray_z2 = -((sy - (frame_height / 2.0)) / focal)
    cos_pitch = math.cos(pitch)
    sin_pitch = math.sin(pitch)
    ray_y1 = (ray_y2 * cos_pitch) - (ray_z2 * sin_pitch)
    ray_z = (ray_y2 * sin_pitch) + (ray_z2 * cos_pitch)
    if abs(ray_z) < 1e-6:
        return None
    scale = -camera_height / ray_z
    if scale <= 0.0:
        return None

    local_x1 = ray_x1 * scale
    local_y1 = ray_y1 * scale
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    rel_x = (local_x1 * cos_yaw) - (local_y1 * sin_yaw)
    rel_y = (local_x1 * sin_yaw) + (local_y1 * cos_yaw)
    return camera_x + rel_x, camera_y + rel_y


def _point_mean(points: Sequence[tuple[float, float]], index: int) -> float:
    if not points:
        return 0.0
    return float(sum(point[index] for point in points) / len(points))


def _inside_door_ratio(points: Sequence[tuple[float, float]], door_center_x: float, door_half_width: float) -> float:
    if not points:
        return 0.0
    return sum(1 for x, _ in points if abs(x - door_center_x) <= door_half_width) / len(points)


def _row_mean(rows: Sequence[dict[str, float | bool]], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(row.get(key, 0.0)) for row in rows) / len(rows))


def _motion_values(frame_series: list[dict[str, float | bool]]) -> tuple[float, ...]:
    if not frame_series:
        return (0.0,) * len(MOTION_FEATURE_NAMES)
    cxs = np.asarray([float(row.get("cx", 0.0)) for row in frame_series], dtype=np.float32)
    cys = np.asarray([float(row.get("cy", 0.0)) for row in frame_series], dtype=np.float32)
    areas = np.asarray([float(row.get("area", 0.0)) for row in frame_series], dtype=np.float32)
    visible = np.asarray([float(row.get("visible", 0.0)) > 0.0 for row in frame_series], dtype=bool)

    window = max(2, min(len(frame_series), int(round(len(frame_series) * 0.25))))
    visible_runs = _visible_runs(visible)
    longest_run = max(visible_runs) if visible_runs else 0
    values = (
        _path_length(cxs),
        _path_length(cys),
        _path_length(areas),
        _net_over_path(cxs),
        _net_over_path(cys),
        _net_over_path(areas),
        _reversal_rate(cxs),
        _reversal_rate(cys),
        _reversal_rate(areas),
        _slope(cxs[:window]),
        _slope(cys[:window]),
        _slope(areas[:window]),
        _slope(cxs[-window:]),
        _slope(cys[-window:]),
        _slope(areas[-window:]),
        len(visible_runs) / max(1, len(frame_series)),
        longest_run / max(1, len(frame_series)),
        1.0 - float(visible[-window:].mean()) if visible.size else 0.0,
        1.0 - float(visible[:window].mean()) if visible.size else 0.0,
    )
    return values


def _path_length(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float(np.abs(np.diff(values)).sum())


def _net_over_path(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float((values[-1] - values[0]) / max(_path_length(values), 1e-6))


def _reversal_rate(values: np.ndarray) -> float:
    if values.size < 3:
        return 0.0
    deltas = np.diff(values)
    deltas = deltas[np.abs(deltas) > 1e-5]
    if deltas.size < 2:
        return 0.0
    reversals = int((np.sign(deltas[1:]) != np.sign(deltas[:-1])).sum())
    return reversals / max(1, int(deltas.size - 1))


def _slope(values: np.ndarray) -> float:
    if values.size < 2:
        return 0.0
    return float((values[-1] - values[0]) / max(1, int(values.size - 1)))


def _visible_runs(visible: np.ndarray) -> list[int]:
    runs: list[int] = []
    current = 0
    for is_visible in visible:
        if is_visible:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def matrix_from_samples(samples: Iterable[dict], *, frame_width: int = 1280, frame_height: int = 720) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    labels = []
    for sample in samples:
        rows.append(features_from_sample(sample, frame_width=frame_width, frame_height=frame_height))
        labels.append(1 if _sample_label(sample) == "entry" else 0)
    return np.vstack(rows).astype(np.float32), np.asarray(labels, dtype=np.int64)


def default_hybrid_policy() -> dict[str, float]:
    return {
        "entry_threshold": RECOMMENDED_ENTRY_THRESHOLD,
        "not_entry_threshold": RECOMMENDED_NOT_ENTRY_THRESHOLD,
        "min_visible_ratio": RECOMMENDED_MIN_VISIBLE_RATIO,
        "entry_min_visible_tail_ratio": RECOMMENDED_ENTRY_MIN_VISIBLE_TAIL_RATIO,
        "entry_min_peak_area": RECOMMENDED_ENTRY_MIN_PEAK_AREA,
        "entry_min_floor_commit_margin": RECOMMENDED_ENTRY_MIN_FLOOR_COMMIT_MARGIN,
        "not_entry_visible_ratio": RECOMMENDED_NOT_ENTRY_VISIBLE_RATIO,
        "not_entry_tail_area": RECOMMENDED_NOT_ENTRY_TAIL_AREA,
        "not_entry_peak_retention": RECOMMENDED_NOT_ENTRY_PEAK_RETENTION,
    }


def policy_from_payload(model_payload: dict) -> dict[str, float]:
    defaults = default_hybrid_policy()
    return {
        name: float(model_payload.get(f"recommended_{name}", defaults[name]))
        for name in POLICY_PARAM_NAMES
    }


def train_entry_classifier(
    samples: list[dict],
    *,
    model_path: Path,
    report_path: Path,
    seed: int = 11,
    frame_width: int = 1280,
    frame_height: int = 720,
    model_family: str = "voting",
    fit_all_for_artifact: bool = False,
) -> EntryClassifierResult:
    import joblib
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split

    x, y = matrix_from_samples(samples, frame_width=frame_width, frame_height=frame_height)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=seed, stratify=y)
    model = _build_entry_model(model_family, seed=seed)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(np.int64)
    accuracy = float((predictions == y_test).mean())
    confusion = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    importance_result = permutation_importance(model, x_test, y_test, n_repeats=8, random_state=seed, n_jobs=-1)
    importances = sorted(
        (
            {"feature": name, "importance": round(float(score), 6)}
            for name, score in zip(FEATURE_NAMES, importance_result.importances_mean)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )
    report = {
        "accuracy": round(accuracy, 4),
        "labels": {"0": "not_entry", "1": "entry"},
        "confusion_matrix_not_entry_entry": confusion,
        "classification_report": classification_report(y_test, predictions, target_names=["not_entry", "entry"], output_dict=True, zero_division=0),
        "confidence_band_report": confidence_band_report(y_test, probabilities),
        "strict_threshold_scan": strict_threshold_scan(y_test, probabilities),
        "recommended_policy": {
            **default_hybrid_policy(),
            "behavior": "emit entry/not_entry only outside the confidence band; otherwise return unknown",
        },
        "hybrid_policy_report": hybrid_policy_report(y_test, probabilities, x_test),
        "feature_importance": importances,
        "model_family": model_family,
        "train_count": int(len(y_train)),
        "test_count": int(len(y_test)),
        "fit_all_for_artifact": bool(fit_all_for_artifact),
        "training_seed": int(seed),
        "sample_distribution": _sample_distribution(samples),
        "feature_names": list(FEATURE_NAMES),
    }
    artifact_model = model
    if fit_all_for_artifact:
        artifact_model = _build_entry_model(model_family, seed=seed)
        artifact_model.fit(x, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": artifact_model,
            "model_family": model_family,
            "feature_names": FEATURE_NAMES,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "training_seed": int(seed),
            "fit_all_for_artifact": bool(fit_all_for_artifact),
            **{f"recommended_{name}": value for name, value in default_hybrid_policy().items()},
        },
        model_path,
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return EntryClassifierResult(
        model_path=model_path,
        report_path=report_path,
        accuracy=accuracy,
        confusion=confusion,
        feature_importance=importances,
    )


def _build_entry_model(model_family: str, *, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if model_family == "voting":
        return Pipeline(
            steps=[
                ("scale", StandardScaler()),
                (
                    "vote",
                    VotingClassifier(
                        estimators=[
                            (
                                "hgb",
                                HistGradientBoostingClassifier(max_iter=220, learning_rate=0.055, max_leaf_nodes=17, random_state=seed),
                            ),
                            ("rf", RandomForestClassifier(n_estimators=220, min_samples_leaf=4, random_state=seed, n_jobs=-1)),
                        ],
                        voting="soft",
                    ),
                ),
            ]
        )
    if model_family == "hgb_fast":
        return HistGradientBoostingClassifier(
            max_iter=90,
            learning_rate=0.065,
            max_leaf_nodes=31,
            random_state=seed,
        )
    raise ValueError(f"unknown entry classifier model_family: {model_family}")


def confidence_band_report(
    y_true: Sequence[int] | np.ndarray,
    entry_probabilities: Sequence[float] | np.ndarray,
    *,
    bands: Sequence[tuple[float, float]] = CONFIDENCE_BANDS,
) -> list[dict[str, float | int | None]]:
    labels = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(entry_probabilities, dtype=np.float32)
    rows: list[dict[str, float | int | None]] = []
    total = int(labels.shape[0])
    for entry_threshold, not_entry_threshold in bands:
        entry_mask = probabilities >= float(entry_threshold)
        not_entry_mask = probabilities <= float(not_entry_threshold)
        decided_mask = entry_mask | not_entry_mask
        entry_total = int(entry_mask.sum())
        not_entry_total = int(not_entry_mask.sum())
        entry_correct = int(((labels == 1) & entry_mask).sum())
        not_entry_correct = int(((labels == 0) & not_entry_mask).sum())
        decided_correct = entry_correct + not_entry_correct
        decided_total = entry_total + not_entry_total
        rows.append(
            {
                "entry_threshold": float(entry_threshold),
                "not_entry_threshold": float(not_entry_threshold),
                "coverage": _ratio(decided_total, total),
                "decided_accuracy": _ratio(decided_correct, decided_total),
                "entry_predictions": entry_total,
                "entry_precision": _ratio(entry_correct, entry_total),
                "entry_false": entry_total - entry_correct,
                "not_entry_predictions": not_entry_total,
                "not_entry_precision": _ratio(not_entry_correct, not_entry_total),
                "not_entry_false": not_entry_total - not_entry_correct,
                "unknown": total - decided_total,
            }
        )
    return rows


def strict_threshold_scan(
    y_true: Sequence[int] | np.ndarray,
    entry_probabilities: Sequence[float] | np.ndarray,
    *,
    thresholds: Sequence[float] = (0.99, 0.992, 0.995, 0.997, 0.998, 0.999, 0.9995),
) -> list[dict[str, float | int]]:
    labels = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(entry_probabilities, dtype=np.float32)
    rows: list[dict[str, float | int]] = []
    total = int(labels.shape[0])
    for entry_threshold in thresholds:
        not_entry_threshold = 1.0 - float(entry_threshold)
        entry_mask = probabilities >= float(entry_threshold)
        not_entry_mask = probabilities <= not_entry_threshold
        decided_mask = entry_mask | not_entry_mask
        entry_false = int(((labels == 0) & entry_mask).sum())
        not_entry_false = int(((labels == 1) & not_entry_mask).sum())
        decided_total = int(decided_mask.sum())
        errors = entry_false + not_entry_false
        rows.append(
            {
                "entry_threshold": float(entry_threshold),
                "not_entry_threshold": not_entry_threshold,
                "coverage": round(decided_total / max(1, total), 6),
                "errors": errors,
                "entry_predictions": int(entry_mask.sum()),
                "entry_false": entry_false,
                "not_entry_predictions": int(not_entry_mask.sum()),
                "not_entry_false": not_entry_false,
                "unknown": total - decided_total,
            }
        )
    return rows


def hybrid_policy_predictions(
    features: np.ndarray,
    entry_probabilities: Sequence[float] | np.ndarray,
    *,
    entry_threshold: float = RECOMMENDED_ENTRY_THRESHOLD,
    not_entry_threshold: float = RECOMMENDED_NOT_ENTRY_THRESHOLD,
    min_visible_ratio: float = RECOMMENDED_MIN_VISIBLE_RATIO,
    entry_min_visible_tail_ratio: float = RECOMMENDED_ENTRY_MIN_VISIBLE_TAIL_RATIO,
    entry_min_peak_area: float = RECOMMENDED_ENTRY_MIN_PEAK_AREA,
    entry_min_floor_commit_margin: float = RECOMMENDED_ENTRY_MIN_FLOOR_COMMIT_MARGIN,
    not_entry_visible_ratio: float = RECOMMENDED_NOT_ENTRY_VISIBLE_RATIO,
    not_entry_tail_area: float = RECOMMENDED_NOT_ENTRY_TAIL_AREA,
    not_entry_peak_retention: float = RECOMMENDED_NOT_ENTRY_PEAK_RETENTION,
) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    probabilities = np.asarray(entry_probabilities, dtype=np.float32)
    if probabilities.ndim == 0:
        probabilities = probabilities.reshape(1)
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    visible = matrix[:, feature_index["visible_ratio"]]
    enough_visible = visible >= float(min_visible_ratio)
    entry_mask = (
        (probabilities >= float(entry_threshold))
        & (matrix[:, feature_index["visible_tail_ratio"]] >= float(entry_min_visible_tail_ratio))
        & (matrix[:, feature_index["max_area"]] >= float(entry_min_peak_area))
        & (matrix[:, feature_index["floor_max_commit_margin"]] > float(entry_min_floor_commit_margin))
    )
    not_entry_domain_mask = (
        (visible >= float(not_entry_visible_ratio))
        & (matrix[:, feature_index["floor_tail_commit_ratio"]] <= 0.0)
        & (matrix[:, feature_index["floor_last_committed"]] <= 0.0)
        & (
            (matrix[:, feature_index["area_tail_mean"]] >= float(not_entry_tail_area))
            | (matrix[:, feature_index["area_peak_to_last"]] <= float(not_entry_peak_retention))
        )
    )
    not_entry_mask = (probabilities <= float(not_entry_threshold)) | not_entry_domain_mask
    conflict = entry_mask & not_entry_mask
    predictions = np.full(probabilities.shape[0], -1, dtype=np.int64)
    predictions[enough_visible & entry_mask & ~conflict] = 1
    predictions[enough_visible & not_entry_mask & ~conflict] = 0
    return predictions


def hybrid_policy_report(
    y_true: Sequence[int] | np.ndarray,
    entry_probabilities: Sequence[float] | np.ndarray,
    features: np.ndarray,
    *,
    entry_threshold: float = RECOMMENDED_ENTRY_THRESHOLD,
    not_entry_threshold: float = RECOMMENDED_NOT_ENTRY_THRESHOLD,
    min_visible_ratio: float = RECOMMENDED_MIN_VISIBLE_RATIO,
    entry_min_visible_tail_ratio: float = RECOMMENDED_ENTRY_MIN_VISIBLE_TAIL_RATIO,
    entry_min_peak_area: float = RECOMMENDED_ENTRY_MIN_PEAK_AREA,
    entry_min_floor_commit_margin: float = RECOMMENDED_ENTRY_MIN_FLOOR_COMMIT_MARGIN,
    not_entry_visible_ratio: float = RECOMMENDED_NOT_ENTRY_VISIBLE_RATIO,
    not_entry_tail_area: float = RECOMMENDED_NOT_ENTRY_TAIL_AREA,
    not_entry_peak_retention: float = RECOMMENDED_NOT_ENTRY_PEAK_RETENTION,
) -> dict[str, float | int]:
    labels = np.asarray(y_true, dtype=np.int64)
    predictions = hybrid_policy_predictions(
        features,
        entry_probabilities,
        entry_threshold=entry_threshold,
        not_entry_threshold=not_entry_threshold,
        min_visible_ratio=min_visible_ratio,
        entry_min_visible_tail_ratio=entry_min_visible_tail_ratio,
        entry_min_peak_area=entry_min_peak_area,
        entry_min_floor_commit_margin=entry_min_floor_commit_margin,
        not_entry_visible_ratio=not_entry_visible_ratio,
        not_entry_tail_area=not_entry_tail_area,
        not_entry_peak_retention=not_entry_peak_retention,
    )
    decided_mask = predictions >= 0
    entry_mask = predictions == 1
    not_entry_mask = predictions == 0
    errors = int((decided_mask & (predictions != labels)).sum())
    return {
        "coverage": round(float(decided_mask.mean()), 6) if labels.size else 0.0,
        "errors": errors,
        "entry_predictions": int(entry_mask.sum()),
        "entry_false": int((entry_mask & (labels == 0)).sum()),
        "not_entry_predictions": int(not_entry_mask.sum()),
        "not_entry_false": int((not_entry_mask & (labels == 1)).sum()),
        "unknown": int((~decided_mask).sum()),
    }


def predict_entry_probability(model_payload: dict, sample: dict) -> float:
    model = model_payload["model"]
    frame_width = int(model_payload.get("frame_width") or 1280)
    frame_height = int(model_payload.get("frame_height") or 720)
    features = features_from_sample(sample, frame_width=frame_width, frame_height=frame_height).reshape(1, -1)
    return float(model.predict_proba(features)[0][1])


def predict_track_boxes(
    model_payload: dict,
    boxes: Sequence[tuple[int, int, int, int] | None],
    *,
    frame_width: int,
    frame_height: int,
    fps: float,
    entry_threshold: float | None = None,
    not_entry_threshold: float | None = None,
    min_visible_ratio: float | None = None,
    track_id: int = 1,
    params: dict | None = None,
) -> EntryPrediction:
    policy = policy_from_payload(model_payload)
    entry_threshold = float(policy["entry_threshold"] if entry_threshold is None else entry_threshold)
    not_entry_threshold = float(policy["not_entry_threshold"] if not_entry_threshold is None else not_entry_threshold)
    min_visible_ratio = float(policy["min_visible_ratio"] if min_visible_ratio is None else min_visible_ratio)
    sample = sample_from_track_boxes(
        boxes,
        frame_width=frame_width,
        frame_height=frame_height,
        fps=fps,
        track_id=track_id,
        params=params,
    )
    features = features_from_sample(sample, frame_width=frame_width, frame_height=frame_height)
    visible_ratio = float(features[FEATURE_NAMES.index("visible_ratio")])
    probability = float(model_payload["model"].predict_proba(features.reshape(1, -1))[0][1])
    prediction = int(
        hybrid_policy_predictions(
            features,
            [probability],
            entry_threshold=entry_threshold,
            not_entry_threshold=not_entry_threshold,
            min_visible_ratio=min_visible_ratio,
            entry_min_visible_tail_ratio=policy["entry_min_visible_tail_ratio"],
            entry_min_peak_area=policy["entry_min_peak_area"],
            entry_min_floor_commit_margin=policy["entry_min_floor_commit_margin"],
            not_entry_visible_ratio=policy["not_entry_visible_ratio"],
            not_entry_tail_area=policy["not_entry_tail_area"],
            not_entry_peak_retention=policy["not_entry_peak_retention"],
        )[0]
    )
    if prediction < 0 and visible_ratio < min_visible_ratio:
        label = "unknown"
        reason = "insufficient visible track evidence"
    elif prediction == 1:
        label = "entry"
        reason = "high-confidence entry"
    elif prediction == 0:
        label = "not_entry"
        reason = "high-confidence not-entry"
    else:
        label = "unknown"
        reason = "ambiguous probability band"
    return EntryPrediction(
        probability=probability,
        label=label,
        threshold=entry_threshold,
        visible_ratio=visible_ratio,
        reason=reason,
    )


def sample_from_track_boxes(
    boxes: Sequence[tuple[int, int, int, int] | None],
    *,
    frame_width: int,
    frame_height: int,
    fps: float,
    track_id: int = 1,
    params: dict | None = None,
) -> dict:
    frames = []
    for frame_index, bbox in enumerate(boxes):
        frames.append(
            {
                "frame_index": frame_index,
                "timestamp_ms": (frame_index / max(fps, 1e-6)) * 1000.0,
                "track_id": track_id,
                "bbox_xyxy": None if bbox is None else list(bbox),
                "visible_fraction": 0.0 if bbox is None else 1.0,
            }
        )
    sample_params = dict(params or {})
    sample_params.update(
        {
            "frame_width": frame_width,
            "frame_height": frame_height,
            "fps": fps,
        }
    )
    return {
        "label": "unknown",
        "params": sample_params,
        "frames": frames,
    }


def _sample_label(sample: object) -> str:
    if isinstance(sample, dict):
        return str(sample.get("label") or "")
    return str(getattr(sample, "label", ""))


def _sample_frames(sample: object) -> list:
    if isinstance(sample, dict):
        return list(sample.get("frames") or [])
    return list(getattr(sample, "frames", []) or [])


def _sample_params(sample: object) -> dict:
    if isinstance(sample, dict):
        return dict(sample.get("params") or {})
    return dict(getattr(sample, "params", {}) or {})


def _visible_ratio(sample: object) -> float:
    frames = _sample_frames(sample)
    if not frames:
        return 0.0
    visible = sum(1 for frame in frames if _frame_get(frame, "bbox_xyxy") is not None)
    return visible / max(1, len(frames))


def _sample_distribution(samples: Iterable[dict]) -> dict[str, dict[str, int]]:
    counters = {
        "label": Counter(),
        "path_type": Counter(),
        "camera_profile": Counter(),
        "camera_slot": Counter(),
    }
    for sample in samples:
        params = _sample_params(sample)
        counters["label"][str(_sample_label(sample) or "unknown")] += 1
        for key in ("path_type", "camera_profile", "camera_slot"):
            counters[key][str(params.get(key) or "unknown")] += 1
    return {key: dict(sorted(counter.items())) for key, counter in counters.items()}


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(float(numerator) / float(denominator), 6)


def _frame_get(frame: object, key: str, default: object = None) -> object:
    if isinstance(frame, dict):
        return frame.get(key, default)
    return getattr(frame, key, default)
