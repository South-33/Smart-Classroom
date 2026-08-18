from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..types import PersonTrack, SceneDetection


PERSON_CLASS_ID = 0
PERSON_CLASS_NAME = "person"
DETECTOR_STRIDE = 32


def _round_up_to_stride(value: int, stride: int = DETECTOR_STRIDE) -> int:
    return max(stride, ((int(value) + stride - 1) // stride) * stride)


def detector_imgsz_for_shape(frame_shape: tuple[int, ...], max_side: int | None) -> tuple[int, int] | None:
    if max_side is None or max_side <= 0 or len(frame_shape) < 2:
        return None
    frame_height = int(frame_shape[0])
    frame_width = int(frame_shape[1])
    longest_side = max(frame_height, frame_width)
    if longest_side <= max_side:
        return (frame_height, frame_width)
    scale = float(max_side) / float(longest_side)
    resized_height = _round_up_to_stride(int(round(frame_height * scale)))
    resized_width = _round_up_to_stride(int(round(frame_width * scale)))
    return (resized_height, resized_width)


def prepare_detector_frame(frame: np.ndarray, max_side: int | None) -> np.ndarray:
    """Apply the same centered Ultralytics letterbox before the inference thread.

    Live capture can run this in each camera worker while the previous batch is
    on the GPU.  ``model.predict`` then receives an already-sized BGR image and
    only has to perform channel/layout conversion and normalization.
    """

    target = detector_imgsz_for_shape(frame.shape, max_side)
    if target is None or tuple(frame.shape[:2]) == tuple(target):
        return frame
    source_height, source_width = (int(value) for value in frame.shape[:2])
    target_height, target_width = (int(value) for value in target)
    gain = min(target_height / source_height, target_width / source_width)
    resized_width = int(round(source_width * gain))
    resized_height = int(round(source_height * gain))
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    pad_width = target_width - resized_width
    pad_height = target_height - resized_height
    left = int(round(pad_width / 2.0 - 0.1))
    right = int(round(pad_width / 2.0 + 0.1))
    top = int(round(pad_height / 2.0 - 0.1))
    bottom = int(round(pad_height / 2.0 + 0.1))
    return cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )


def detector_to_original_xyxy(
    box: tuple[float, float, float, float] | list[float] | np.ndarray,
    detector_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Undo centered letterboxing for one detector-space box."""

    detector_height, detector_width = (float(value) for value in detector_shape)
    original_height, original_width = (float(value) for value in original_shape)
    gain = min(detector_height / original_height, detector_width / original_width)
    resized_width = round(original_width * gain)
    resized_height = round(original_height * gain)
    pad_x = (detector_width - resized_width) / 2.0
    pad_y = (detector_height - resized_height) / 2.0
    x1, y1, x2, y2 = (float(value) for value in box[:4])
    x1 = max(0.0, min(original_width, (x1 - pad_x) / gain))
    y1 = max(0.0, min(original_height, (y1 - pad_y) / gain))
    x2 = max(0.0, min(original_width, (x2 - pad_x) / gain))
    y2 = max(0.0, min(original_height, (y2 - pad_y) / gain))
    return x1, y1, x2, y2


def detector_to_original_points(
    points: np.ndarray,
    detector_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> np.ndarray:
    """Undo centered letterboxing for detector-space keypoints."""

    restored = np.asarray(points, dtype=np.float32).copy()
    if restored.size == 0:
        return restored
    detector_height, detector_width = (float(value) for value in detector_shape)
    original_height, original_width = (float(value) for value in original_shape)
    gain = min(detector_height / original_height, detector_width / original_width)
    resized_width = round(original_width * gain)
    resized_height = round(original_height * gain)
    pad_x = (detector_width - resized_width) / 2.0
    pad_y = (detector_height - resized_height) / 2.0
    restored[..., 0] = np.clip((restored[..., 0] - pad_x) / gain, 0.0, original_width)
    restored[..., 1] = np.clip((restored[..., 1] - pad_y) / gain, 0.0, original_height)
    return restored


def warmup_tensorrt_detector(
    model: Any,
    model_name: str,
    detector_max_side: int | None,
    *,
    batch_size: int = 1,
) -> None:
    """Create an engine's execution context before other GPU models claim memory."""
    if Path(str(model_name)).suffix.lower() != ".engine":
        return

    image_size = max(DETECTOR_STRIDE, int(detector_max_side or 640))
    frame = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    source: np.ndarray | list[np.ndarray]
    if batch_size <= 1:
        source = frame
    else:
        source = [frame.copy() for _ in range(int(batch_size))]

    try:
        model.predict(source, imgsz=image_size, verbose=False)
    except Exception as exc:
        raise RuntimeError(
            f"TensorRT detector failed to initialize from '{model_name}'. "
            "Close other GPU workloads or rebuild the engine on this machine with "
            "'python jetson/tools/jetson_prepare_yolo_engine.py --force --write-config'. "
            f"Original error: {exc}"
        ) from exc


class UltralyticsTrackerBackend:
    def __init__(
        self,
        model_name: str,
        tracker_name: str,
        confidence: float,
        detector_max_side: int | None = None,
        detector_iou: float | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
            from ultralytics.trackers.byte_tracker import BYTETracker
            from ultralytics.trackers.track import YAML, check_yaml
            from ultralytics.utils import IterableSimpleNamespace
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

        self.model = YOLO(model_name, task="detect")
        warmup_tensorrt_detector(self.model, model_name, detector_max_side)
        self.tracker_name = tracker_name
        tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_name)))
        try:
            self.tracker = BYTETracker(args=tracker_cfg)
        except TypeError:
            self.tracker = BYTETracker(args=tracker_cfg, frame_rate=30)
        self.confidence = confidence
        self.detector_max_side = detector_max_side
        self.detector_iou = detector_iou
        self.last_non_person_detections: list[SceneDetection] = []

    def track(self, frame: np.ndarray) -> list[PersonTrack]:
        self.last_non_person_detections = []
        predict_kwargs = {
            "conf": self.confidence,
            "verbose": False,
        }
        if self.detector_iou is not None:
            predict_kwargs["iou"] = float(self.detector_iou)
        detector_imgsz = detector_imgsz_for_shape(frame.shape, self.detector_max_side)
        if detector_imgsz is not None:
            predict_kwargs["imgsz"] = detector_imgsz
        result = self.model.predict(frame, **predict_kwargs)[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        tracked = self.tracker.update(boxes.cpu(), img=frame)
        names = getattr(result, "names", None)
        active_track_ids = {
            int(t.track_id)
            for t in getattr(self.tracker, "tracked_stracks", [])
            if getattr(t, "is_activated", True)
        }

        output: list[PersonTrack] = []
        for row in tracked:
            x1, y1, x2, y2, track_id, score, class_id = row[:7]
            if active_track_ids and int(track_id) not in active_track_ids:
                continue
            class_id = int(class_id)
            class_name = self._class_name(names, class_id)
            bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
            if not self._is_person(class_id, class_name):
                self.last_non_person_detections.append(
                    SceneDetection(
                        bbox=bbox,
                        confidence=float(score),
                        class_id=class_id,
                        class_name=class_name,
                        track_id=int(track_id),
                    )
                )
                continue
            output.append(
                PersonTrack(
                    track_id=int(track_id),
                    bbox=bbox,
                    confidence=float(score),
                    class_id=class_id,
                    class_name=class_name,
                )
            )
        return output

    def _class_name(self, names: object, class_id: int | None) -> str | None:
        if class_id is None or names is None:
            return None
        if isinstance(names, dict):
            value = names.get(class_id)
            return str(value) if value is not None else None
        if isinstance(names, list | tuple) and 0 <= class_id < len(names):
            return str(names[class_id])
        return None

    def _is_person(self, class_id: int | None, class_name: str | None) -> bool:
        if class_name is not None:
            return class_name.lower() == PERSON_CLASS_NAME
        return class_id == PERSON_CLASS_ID
