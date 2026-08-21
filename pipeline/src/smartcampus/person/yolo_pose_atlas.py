from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .body_pose import PoseKeypoints
from ..timing_trace import stage_marker


ATLAS_CONTEXT_RATIO = 0.05
ATLAS_GUTTER_PX = 6
ATLAS_MAX_PEOPLE = 16
ATLAS_PERSON_CONFIDENCE = 0.01
ATLAS_MAX_DETECTIONS = 50


@dataclass(slots=True)
class AtlasTileTransform:
    tile_index: int
    atlas_rect: tuple[int, int, int, int]
    crop_origin: tuple[float, float]
    scale: float
    offset: tuple[float, float]
    source_box: tuple[float, float, float, float]
    expected_atlas_box: tuple[float, float, float, float]


def _grid_for_count(count: int) -> tuple[int, int]:
    if count <= 0 or count > ATLAS_MAX_PEOPLE:
        raise ValueError(f"atlas chunk must contain 1..{ATLAS_MAX_PEOPLE} people")
    if count == 1:
        return 1, 1
    if count == 2:
        return 1, 2
    if count == 3:
        return 1, 3
    if count == 4:
        return 2, 2
    if count <= 6:
        return 2, 3
    if count <= 8:
        return 2, 4
    if count == 9:
        return 3, 3
    if count <= 12:
        return 3, 4
    return 4, 4


def _context_crop(
    frame: np.ndarray,
    box: tuple[float, float, float, float],
    context: float,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_width = max(2.0, x2 - x1)
    box_height = max(2.0, y2 - y1)
    pad_x = box_width * context
    pad_y = box_height * context
    crop_x1 = max(0, int(math.floor(x1 - pad_x)))
    crop_y1 = max(0, int(math.floor(y1 - pad_y)))
    crop_x2 = min(width, int(math.ceil(x2 + pad_x)))
    crop_y2 = min(height, int(math.ceil(y2 + pad_y)))
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        raise ValueError(f"invalid pose crop for box {box}")
    return (
        frame[crop_y1:crop_y2, crop_x1:crop_x2],
        (float(crop_x1), float(crop_y1), float(crop_x2), float(crop_y2)),
    )


def build_pose_atlas(
    samples: Sequence[tuple[np.ndarray, tuple[float, float, float, float]]],
    *,
    atlas_size: int,
    atlas: np.ndarray | None = None,
) -> tuple[np.ndarray, list[AtlasTileTransform]]:
    """Pack known-person crops from one or more camera frames into one square atlas."""
    count = len(samples)
    rows, cols = _grid_for_count(count)
    if atlas is None:
        atlas = np.empty((atlas_size, atlas_size, 3), dtype=np.uint8)
    elif atlas.shape != (atlas_size, atlas_size, 3) or atlas.dtype != np.uint8:
        raise ValueError("atlas buffer must be uint8 HxWx3 at the requested atlas size")
    atlas.fill(114)
    cell_width = atlas_size // cols
    cell_height = atlas_size // rows
    transforms: list[AtlasTileTransform] = []

    for index, (frame, box) in enumerate(samples):
        row = index // cols
        col = index % cols
        tile_x1 = col * cell_width + ATLAS_GUTTER_PX
        tile_y1 = row * cell_height + ATLAS_GUTTER_PX
        tile_x2 = (
            (col + 1) * cell_width - ATLAS_GUTTER_PX
            if col + 1 < cols
            else atlas_size - ATLAS_GUTTER_PX
        )
        tile_y2 = (
            (row + 1) * cell_height - ATLAS_GUTTER_PX
            if row + 1 < rows
            else atlas_size - ATLAS_GUTTER_PX
        )
        tile_width = max(8, tile_x2 - tile_x1)
        tile_height = max(8, tile_y2 - tile_y1)

        crop, crop_box = _context_crop(frame, box, ATLAS_CONTEXT_RATIO)
        crop_height, crop_width = crop.shape[:2]
        scale = min(
            tile_width / max(1, crop_width),
            tile_height / max(1, crop_height),
        )
        resized_width = max(1, min(tile_width, int(round(crop_width * scale))))
        resized_height = max(1, min(tile_height, int(round(crop_height * scale))))
        offset_x = tile_x1 + (tile_width - resized_width) // 2
        offset_y = tile_y1 + (tile_height - resized_height) // 2
        destination = atlas[
            offset_y : offset_y + resized_height,
            offset_x : offset_x + resized_width,
        ]
        cv2.resize(
            crop,
            (resized_width, resized_height),
            dst=destination,
            interpolation=cv2.INTER_LINEAR,
        )

        transforms.append(
            AtlasTileTransform(
                tile_index=index,
                atlas_rect=(tile_x1, tile_y1, tile_x2, tile_y2),
                crop_origin=(crop_box[0], crop_box[1]),
                scale=scale,
                offset=(float(offset_x), float(offset_y)),
                source_box=box,
                expected_atlas_box=(
                    float(offset_x) + (box[0] - crop_box[0]) * scale,
                    float(offset_y) + (box[1] - crop_box[1]) * scale,
                    float(offset_x) + (box[2] - crop_box[0]) * scale,
                    float(offset_y) + (box[3] - crop_box[1]) * scale,
                ),
            )
        )
    return atlas, transforms


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2] - left[0])) * max(
        0.0, float(left[3] - left[1])
    )
    right_area = max(0.0, float(right[2] - right[0])) * max(
        0.0, float(right[3] - right[1])
    )
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def map_pose_atlas_keypoints(
    result: Any,
    transforms: Sequence[AtlasTileTransform],
) -> list[PoseKeypoints | None]:
    """Map the best pose candidate in each known-person tile back to source pixels."""
    mapped: list[PoseKeypoints | None] = [None] * len(transforms)
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    keypoint_data = getattr(keypoints, "data", None)
    if boxes is None or keypoint_data is None or len(boxes) == 0:
        return mapped

    # Synchronize/copy the small result object once; doing three separate GPU→CPU
    # conversions measurably costs more on Jetson.
    cpu_result = result.cpu() if hasattr(result, "cpu") else result
    cpu_boxes = cpu_result.boxes
    cpu_keypoints = cpu_result.keypoints
    box_xyxy = np.asarray(cpu_boxes.xyxy.numpy(), dtype=np.float32)
    box_conf = np.asarray(cpu_boxes.conf.numpy(), dtype=np.float32).reshape(-1)
    points = np.asarray(cpu_keypoints.data.numpy(), dtype=np.float32)
    best: dict[int, tuple[float, int]] = {}

    for candidate_index, candidate_box in enumerate(box_xyxy):
        center_x = float(candidate_box[0] + candidate_box[2]) * 0.5
        center_y = float(candidate_box[1] + candidate_box[3]) * 0.5
        for transform in transforms:
            tile_x1, tile_y1, tile_x2, tile_y2 = transform.atlas_rect
            if not (tile_x1 <= center_x < tile_x2 and tile_y1 <= center_y < tile_y2):
                continue

            expected = np.asarray(transform.expected_atlas_box, dtype=np.float32)
            overlap = _iou(candidate_box, expected)
            expected_center_x = float(expected[0] + expected[2]) * 0.5
            expected_center_y = float(expected[1] + expected[3]) * 0.5
            expected_width = max(1.0, float(expected[2] - expected[0]))
            expected_height = max(1.0, float(expected[3] - expected[1]))
            center_distance = math.hypot(
                (center_x - expected_center_x) / expected_width,
                (center_y - expected_center_y) / expected_height,
            )
            # The detector/tracker already owns person identity. IoU to its transformed
            # box is the primary match; pose confidence only breaks close ties.
            score = (
                overlap * 4.0
                - center_distance
                + float(box_conf[candidate_index]) * 0.05
            )
            if transform.tile_index not in best or score > best[transform.tile_index][0]:
                best[transform.tile_index] = (score, candidate_index)

    for tile_index, (_score, candidate_index) in best.items():
        transform = transforms[tile_index]
        restored: list[tuple[float, float, float]] = []
        for point in points[candidate_index]:
            x = (
                (float(point[0]) - transform.offset[0]) / max(transform.scale, 1e-9)
                + transform.crop_origin[0]
            )
            y = (
                (float(point[1]) - transform.offset[1]) / max(transform.scale, 1e-9)
                + transform.crop_origin[1]
            )
            restored.append(
                (
                    x,
                    y,
                    float(point[2]) if len(point) >= 3 else 1.0,
                )
            )
        mapped[tile_index] = tuple(restored)
    return mapped


class YoloPoseAtlasRunner:
    """Pack up to 16 known tracks into one fixed-size YOLO-pose forward."""

    backend_name = "yolo_atlas"

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is required for YOLO pose atlas inference") from exc

        width, height = (int(input_size[0]), int(input_size[1]))
        if width != height:
            raise ValueError("YOLO pose atlas input must be square")

        self.model_path = str(model_path)
        self.input_size = (width, height)
        self.model = YOLO(self.model_path, task="pose")
        self._atlas = np.empty((height, width, 3), dtype=np.uint8)
        self.forensic_trace_enabled = False
        self.last_timeline: dict[str, dict[str, object]] | None = None
        self.last_preprocess_worker_timelines: list[dict[str, dict[str, object]]] = []

        # Warm the exact static shape once so the first live crowd does not pay
        # TensorRT context allocation or Ultralytics predictor initialization.
        warm = np.full((height, width, 3), 114, dtype=np.uint8)
        self.model.predict(
            warm,
            imgsz=width,
            conf=ATLAS_PERSON_CONFIDENCE,
            classes=[0],
            max_det=ATLAS_MAX_DETECTIONS,
            verbose=False,
        )

    @property
    def runtime_artifact(self) -> str:
        return self.model_path

    @property
    def runtime(self) -> str:
        return "tensorrt" if Path(self.model_path).suffix.lower() == ".engine" else "pytorch"

    def close(self) -> None:
        self.model = None

    def infer_many(
        self,
        samples: list[tuple[np.ndarray, tuple[float, float, float, float]]],
    ) -> tuple[list[PoseKeypoints | None], float, float, float]:
        if not samples:
            self.last_timeline = None
            self.last_preprocess_worker_timelines = []
            return [], 0.0, 0.0, 0.0
        if self.model is None:
            raise RuntimeError("YOLO pose atlas runner is closed")

        timeline: dict[str, dict[str, object]] | None = (
            {} if self.forensic_trace_enabled else None
        )

        def mark(name: str) -> None:
            if timeline is not None:
                timeline[name] = stage_marker(scheduler_detail=True)

        mark("pose_start")
        output: list[PoseKeypoints | None] = []
        preprocess_ms = 0.0
        inference_ms = 0.0
        postprocess_ms = 0.0

        for chunk_index, start in enumerate(range(0, len(samples), ATLAS_MAX_PEOPLE)):
            chunk = samples[start : start + ATLAS_MAX_PEOPLE]
            build_started = time.perf_counter()
            atlas, transforms = build_pose_atlas(
                chunk,
                atlas_size=self.input_size[0],
                atlas=self._atlas,
            )
            preprocess_ms += (time.perf_counter() - build_started) * 1000.0
            mark(f"chunk{chunk_index}_atlas_end")

            call_started = time.perf_counter()
            result = self.model.predict(
                atlas,
                imgsz=self.input_size[0],
                conf=ATLAS_PERSON_CONFIDENCE,
                classes=[0],
                max_det=ATLAS_MAX_DETECTIONS,
                verbose=False,
            )[0]
            call_ms = (time.perf_counter() - call_started) * 1000.0
            speed = getattr(result, "speed", {}) or {}
            model_pre_ms = float(speed.get("preprocess", 0.0) or 0.0)
            model_post_ms = float(speed.get("postprocess", 0.0) or 0.0)
            preprocess_ms += model_pre_ms
            postprocess_ms += model_post_ms
            # Keep timing accounting conservative: everything inside the model
            # call that is not explicitly Ultralytics pre/post remains pose work.
            inference_ms += max(0.0, call_ms - model_pre_ms - model_post_ms)
            mark(f"chunk{chunk_index}_inference_end")

            map_started = time.perf_counter()
            mapped = map_pose_atlas_keypoints(result, transforms)
            postprocess_ms += (time.perf_counter() - map_started) * 1000.0
            output.extend(mapped)
            mark(f"chunk{chunk_index}_postprocess_end")

        mark("pose_end")
        self.last_timeline = timeline
        self.last_preprocess_worker_timelines = []
        return output, preprocess_ms, inference_ms, postprocess_ms
