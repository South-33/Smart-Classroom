from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import math
import time
from typing import Any, Sequence

import cv2
import numpy as np

from .body_pose import PoseKeypoints
from ..timing_trace import stage_marker


GRID_CONTEXT_RATIO = 0.05
GRID_GUTTER_PX = 6
GRID_MAX_PEOPLE = 16
GRID_PERSON_CONFIDENCE = 0.01
GRID_MAX_DETECTIONS = 50
GRID_RESIZE_WORKERS = 4


@dataclass(slots=True)
class PoseGridTileTransform:
    tile_index: int
    grid_rect: tuple[int, int, int, int]
    crop_origin: tuple[float, float]
    scale: float
    offset: tuple[float, float]
    source_box: tuple[float, float, float, float]
    expected_grid_box: tuple[float, float, float, float]


def _grid_for_count(count: int) -> tuple[int, int]:
    if count <= 0 or count > GRID_MAX_PEOPLE:
        raise ValueError(f"pose grid chunk must contain 1..{GRID_MAX_PEOPLE} people")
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


def build_pose_grid(
    samples: Sequence[tuple[np.ndarray, tuple[float, float, float, float]]],
    *,
    grid_size: int,
    grid: np.ndarray | None = None,
    resize_executor: Executor | None = None,
) -> tuple[np.ndarray, list[PoseGridTileTransform]]:
    """Pack known-person crops from one or more camera frames into one square grid image."""
    count = len(samples)
    rows, cols = _grid_for_count(count)
    if grid is None:
        grid = np.empty((grid_size, grid_size, 3), dtype=np.uint8)
    elif grid.shape != (grid_size, grid_size, 3) or grid.dtype != np.uint8:
        raise ValueError("grid buffer must be uint8 HxWx3 at the requested grid size")
    grid.fill(114)
    cell_width = grid_size // cols
    cell_height = grid_size // rows
    transforms: list[PoseGridTileTransform] = []
    resize_jobs: list[tuple[np.ndarray, tuple[int, int], np.ndarray]] = []

    for index, (frame, box) in enumerate(samples):
        row = index // cols
        col = index % cols
        tile_x1 = col * cell_width + GRID_GUTTER_PX
        tile_y1 = row * cell_height + GRID_GUTTER_PX
        tile_x2 = (
            (col + 1) * cell_width - GRID_GUTTER_PX
            if col + 1 < cols
            else grid_size - GRID_GUTTER_PX
        )
        tile_y2 = (
            (row + 1) * cell_height - GRID_GUTTER_PX
            if row + 1 < rows
            else grid_size - GRID_GUTTER_PX
        )
        tile_width = max(8, tile_x2 - tile_x1)
        tile_height = max(8, tile_y2 - tile_y1)

        crop, crop_box = _context_crop(frame, box, GRID_CONTEXT_RATIO)
        crop_height, crop_width = crop.shape[:2]
        scale = min(
            tile_width / max(1, crop_width),
            tile_height / max(1, crop_height),
        )
        resized_width = max(1, min(tile_width, int(round(crop_width * scale))))
        resized_height = max(1, min(tile_height, int(round(crop_height * scale))))
        offset_x = tile_x1 + (tile_width - resized_width) // 2
        offset_y = tile_y1 + (tile_height - resized_height) // 2
        destination = grid[
            offset_y : offset_y + resized_height,
            offset_x : offset_x + resized_width,
        ]
        resize_jobs.append((crop, (resized_width, resized_height), destination))

        transforms.append(
            PoseGridTileTransform(
                tile_index=index,
                grid_rect=(tile_x1, tile_y1, tile_x2, tile_y2),
                crop_origin=(crop_box[0], crop_box[1]),
                scale=scale,
                offset=(float(offset_x), float(offset_y)),
                source_box=box,
                expected_grid_box=(
                    float(offset_x) + (box[0] - crop_box[0]) * scale,
                    float(offset_y) + (box[1] - crop_box[1]) * scale,
                    float(offset_x) + (box[2] - crop_box[0]) * scale,
                    float(offset_y) + (box[3] - crop_box[1]) * scale,
                ),
            )
        )

    def resize(job: tuple[np.ndarray, tuple[int, int], np.ndarray]) -> None:
        crop, size, destination = job
        cv2.resize(
            crop,
            size,
            dst=destination,
            interpolation=cv2.INTER_LINEAR,
        )

    if resize_executor is not None and len(resize_jobs) > 1:
        # Tiles occupy disjoint grid regions, so their identical INTER_LINEAR
        # resizes can run independently without changing pixels or geometry.
        tuple(resize_executor.map(resize, resize_jobs))
    else:
        for job in resize_jobs:
            resize(job)
    return grid, transforms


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


def map_pose_grid_arrays(
    box_xyxy: np.ndarray,
    box_conf: np.ndarray,
    points: np.ndarray,
    transforms: Sequence[PoseGridTileTransform],
) -> list[PoseKeypoints | None]:
    """Map decoded grid-space pose candidates back to source pixels."""
    mapped: list[PoseKeypoints | None] = [None] * len(transforms)
    if len(box_xyxy) == 0 or points.size == 0:
        return mapped

    best: dict[int, tuple[float, int]] = {}
    for candidate_index, candidate_box in enumerate(box_xyxy):
        center_x = float(candidate_box[0] + candidate_box[2]) * 0.5
        center_y = float(candidate_box[1] + candidate_box[3]) * 0.5
        for transform in transforms:
            tile_x1, tile_y1, tile_x2, tile_y2 = transform.grid_rect
            if not (tile_x1 <= center_x < tile_x2 and tile_y1 <= center_y < tile_y2):
                continue

            expected = np.asarray(transform.expected_grid_box, dtype=np.float32)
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


def map_pose_grid_keypoints(
    result: Any,
    transforms: Sequence[PoseGridTileTransform],
) -> list[PoseKeypoints | None]:
    """Map the best pose candidate in each known-person tile back to source pixels."""
    boxes = getattr(result, "boxes", None)
    keypoints = getattr(result, "keypoints", None)
    keypoint_data = getattr(keypoints, "data", None)
    if boxes is None or keypoint_data is None or len(boxes) == 0:
        return [None] * len(transforms)

    # Synchronize/copy the small result object once; doing three separate GPU→CPU
    # conversions measurably costs more on Jetson.
    cpu_result = result.cpu() if hasattr(result, "cpu") else result
    cpu_boxes = cpu_result.boxes
    cpu_keypoints = cpu_result.keypoints
    box_xyxy = np.asarray(cpu_boxes.xyxy.numpy(), dtype=np.float32)
    box_conf = np.asarray(cpu_boxes.conf.numpy(), dtype=np.float32).reshape(-1)
    points = np.asarray(cpu_keypoints.data.numpy(), dtype=np.float32)
    return map_pose_grid_arrays(box_xyxy, box_conf, points, transforms)


def decode_end2end_pose_rows(
    rows: np.ndarray,
    *,
    confidence: float,
    max_detections: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter one end-to-end pose prediction to compact detection arrays.

    ``rows`` is an ``(N, 57)`` array of ``(xyxy, confidence, class, 17x3
    keypoints)`` rows in grid pixel space. The result mirrors what the
    Ultralytics postprocess would expose, without constructing Results objects.
    """
    if rows.ndim != 2 or rows.shape[-1] < 7 or (rows.shape[-1] - 6) % 3 != 0:
        raise ValueError(f"unsupported end-to-end pose row shape: {rows.shape}")
    confident = rows[rows[:, 4] > float(confidence)]
    confident = confident[confident[:, 5] == 0.0]
    if confident.shape[0] > max_detections:
        # Deterministic top-k by confidence, matching max_det semantics.
        order = np.argsort(-confident[:, 4], kind="stable")[:max_detections]
        confident = confident[order]
    box_xyxy = np.ascontiguousarray(confident[:, :4], dtype=np.float32)
    box_conf = np.ascontiguousarray(confident[:, 4], dtype=np.float32)
    points = np.ascontiguousarray(confident[:, 6:].reshape(-1, (rows.shape[-1] - 6) // 3, 3), dtype=np.float32)
    return box_xyxy, box_conf, points


class YoloPoseGridRunner:
    """Pack up to 16 known tracks into one fixed-size YOLO-pose forward."""

    backend_name = "yolo_pose_grid"

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is required for YOLO pose grid inference") from exc

        width, height = (int(input_size[0]), int(input_size[1]))
        if width != height:
            raise ValueError("YOLO pose grid input must be square")

        self.model_path = str(model_path)
        self.input_size = (width, height)
        self.model = YOLO(self.model_path, task="pose")
        self._grid = np.empty((height, width, 3), dtype=np.uint8)
        self._pinned_grid_tensor: Any | None = None
        self._resize_executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=GRID_RESIZE_WORKERS,
            thread_name_prefix="pose-grid",
        )
        self.forensic_trace_enabled = False
        self.last_timeline: dict[str, dict[str, object]] | None = None
        self.last_preprocess_worker_timelines: list[dict[str, dict[str, object]]] = []
        # Persistent CUDA slots for the qualified end-to-end TensorRT pose
        # engine. The grid is one fixed-shape image, so the whole Ultralytics
        # host-side preprocess (letterbox checks, transpose, float conversion,
        # pageable H2D) collapses into one uint8 upload plus GPU-side channel
        # and range conversion. ``None`` keeps the generic predict path.
        self._prepared: dict[str, Any] | None = None
        self._prepare_prepared_path()

        # Warm the exact static shape once so the first live crowd does not pay
        # TensorRT context allocation or Ultralytics predictor initialization.
        warm = np.full((height, width, 3), 114, dtype=np.uint8)
        self.model.predict(
            warm,
            imgsz=width,
            conf=GRID_PERSON_CONFIDENCE,
            classes=[0],
            max_det=GRID_MAX_DETECTIONS,
            verbose=False,
        )
        if self._prepared is None:
            self._prepare_prepared_path()

    @property
    def runtime_artifact(self) -> str:
        return self.model_path

    @property
    def runtime(self) -> str:
        return "tensorrt" if Path(self.model_path).suffix.lower() == ".engine" else "pytorch"

    @property
    def prepared_input_active(self) -> bool:
        return self._prepared is not None

    def _prepare_prepared_path(self) -> None:
        """Bind persistent CUDA input slots when the backend is the qualified end-to-end engine."""
        predictor = getattr(self.model, "predictor", None)
        backend = getattr(predictor, "model", None)
        device = getattr(predictor, "device", None)
        if (
            predictor is None
            or backend is None
            or device is None
            or not bool(getattr(backend, "end2end", False))
        ):
            return
        try:
            import torch

            height, width = self.input_size
            input_dtype = torch.float16 if bool(getattr(backend, "fp16", False)) else torch.float32
            prepared = {
                "uint8": torch.empty((1, height, width, 3), dtype=torch.uint8, device=device),
                "rgb": torch.empty((1, 3, height, width), dtype=torch.uint8, device=device),
                "input": torch.empty((1, 3, height, width), dtype=input_dtype, device=device),
                "index": torch.tensor([2, 1, 0], dtype=torch.long, device=device),
            }
        except Exception:
            # Any setup failure keeps production on the generic predict path.
            self._prepared = None
            return
        self._prepared = prepared
        self._try_bind_pinned_grid(torch)

    def _try_bind_pinned_grid(self, torch_module: Any) -> None:
        """Use page-locked host memory for the fixed pose grid when available."""
        if self._pinned_grid_tensor is not None:
            return
        height, width = self.input_size
        try:
            host = torch_module.empty(
                (1, height, width, 3),
                dtype=torch_module.uint8,
                pin_memory=True,
            )
            grid = host.numpy()[0]
        except Exception:
            # Pinned allocation is an optimization only. Keep the existing
            # NumPy buffer and the prepared TensorRT path if it is unavailable.
            return
        self._pinned_grid_tensor = host
        self._grid = grid

    def _prepared_model_input(self) -> Any:
        prepared = self._prepared
        assert prepared is not None
        import torch

        cuda_uint8 = prepared["uint8"]
        host_grid = self._pinned_grid_tensor
        if host_grid is None:
            host_grid = torch.from_numpy(self._grid).unsqueeze(0)
        cuda_uint8.copy_(host_grid, non_blocking=True)
        torch.index_select(
            cuda_uint8.permute(0, 3, 1, 2),
            1,
            prepared["index"],
            out=prepared["rgb"],
        )
        model_input = prepared["input"]
        model_input.copy_(prepared["rgb"])
        model_input.mul_(1.0 / 255.0)
        return model_input

    def _predict_prepared(
        self,
    ) -> Any | None:
        """Run and synchronize one qualified end-to-end pose forward.

        Returns ``None`` when the loaded backend stops matching the qualified
        contract so callers can permanently fall back to ``model.predict``.
        """
        prepared = self._prepared
        assert prepared is not None
        import torch

        predictor = self.model.predictor
        prediction = predictor.inference(prepared["input"])
        if isinstance(prediction, (list, tuple)):
            if len(prediction) != 1:
                return None
            prediction = prediction[0]
        if (
            not isinstance(prediction, torch.Tensor)
            or prediction.ndim != 3
            or prediction.shape[0] != 1
        ):
            return None
        torch.cuda.synchronize(prediction.device)
        return prediction

    def close(self) -> None:
        if self._resize_executor is not None:
            self._resize_executor.shutdown(wait=True, cancel_futures=True)
            self._resize_executor = None
        self._prepared = None
        self._grid = np.empty((0, 0, 3), dtype=np.uint8)
        self._pinned_grid_tensor = None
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
            raise RuntimeError("YOLO pose grid runner is closed")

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

        for chunk_index, start in enumerate(range(0, len(samples), GRID_MAX_PEOPLE)):
            chunk = samples[start : start + GRID_MAX_PEOPLE]
            build_started = time.perf_counter()
            grid, transforms = build_pose_grid(
                chunk,
                grid_size=self.input_size[0],
                grid=self._grid,
                resize_executor=self._resize_executor,
            )
            preprocess_ms += (time.perf_counter() - build_started) * 1000.0
            mark(f"chunk{chunk_index}_grid_end")

            if self._prepared is not None:
                upload_started = time.perf_counter()
                self._prepared_model_input()
                preprocess_ms += (time.perf_counter() - upload_started) * 1000.0
                call_started = time.perf_counter()
                prediction = self._predict_prepared()
                call_ms = (time.perf_counter() - call_started) * 1000.0
                if prediction is not None:
                    inference_ms += call_ms
                    mark(f"chunk{chunk_index}_inference_end")
                    map_started = time.perf_counter()
                    try:
                        rows = prediction.detach().cpu().numpy()[0]
                        box_xyxy, box_conf, points = decode_end2end_pose_rows(
                            rows,
                            confidence=GRID_PERSON_CONFIDENCE,
                            max_detections=GRID_MAX_DETECTIONS,
                        )
                    except ValueError:
                        self._prepared = None
                    else:
                        mapped = map_pose_grid_arrays(
                            box_xyxy,
                            box_conf,
                            points,
                            transforms,
                        )
                        postprocess_ms += (time.perf_counter() - map_started) * 1000.0
                        output.extend(mapped)
                        mark(f"chunk{chunk_index}_postprocess_end")
                        continue
                # The backend stopped matching the qualified end-to-end
                # contract; drop the prepared slots and use generic predict.
                self._prepared = None

            call_started = time.perf_counter()
            result = self.model.predict(
                grid,
                imgsz=self.input_size[0],
                conf=GRID_PERSON_CONFIDENCE,
                classes=[0],
                max_det=GRID_MAX_DETECTIONS,
                verbose=False,
            )[0]
            speed = getattr(result, "speed", {}) or {}
            model_pre_ms = float(speed.get("preprocess", 0.0) or 0.0)
            model_post_ms = float(speed.get("postprocess", 0.0) or 0.0)
            preprocess_ms += model_pre_ms
            postprocess_ms += model_post_ms
            # Keep timing accounting conservative: everything inside the model
            # call that is not explicitly Ultralytics pre/post remains pose work.
            inference_ms += max(0.0, (time.perf_counter() - call_started) * 1000.0 - model_pre_ms - model_post_ms)
            mark(f"chunk{chunk_index}_inference_end")

            map_started = time.perf_counter()
            mapped = map_pose_grid_keypoints(result, transforms)
            postprocess_ms += (time.perf_counter() - map_started) * 1000.0
            output.extend(mapped)
            mark(f"chunk{chunk_index}_postprocess_end")

        mark("pose_end")
        self.last_timeline = timeline
        self.last_preprocess_worker_timelines = []
        return output, preprocess_ms, inference_ms, postprocess_ms
