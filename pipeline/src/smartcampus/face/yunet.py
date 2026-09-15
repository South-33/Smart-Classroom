from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detection import FaceDetection
from ..utils import clamp_box


DEFAULT_YUNET_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
# OpenCV documents YuNet rows anatomically as subject-right eye, subject-left
# eye, nose, subject-right mouth, subject-left mouth. On an ordinary frontal
# image those are already image-left, image-right, nose, image-left mouth,
# image-right mouth, which is the ArcFace template order used by AdaFace.
# Do not swap them merely because the anatomical labels read "right, left".


def decode_yunet_rows(
    rows: np.ndarray | None,
    *,
    source_size: tuple[int, int],
    detector_size: tuple[int, int],
) -> list[FaceDetection]:
    """Decode YuNet output and scale it back to the source crop."""

    if rows is None:
        return []
    values = np.asarray(rows, dtype=np.float32)
    if values.size == 0:
        return []
    values = values.reshape(-1, 15)
    source_width, source_height = source_size
    detector_width, detector_height = detector_size
    if min(source_width, source_height, detector_width, detector_height) <= 0:
        raise ValueError("source and detector dimensions must be positive")
    scale_x = float(source_width) / float(detector_width)
    scale_y = float(source_height) / float(detector_height)
    detections: list[FaceDetection] = []
    for row in values:
        x, y, width, height = (float(value) for value in row[:4])
        bbox = clamp_box(
            (
                round(x * scale_x),
                round(y * scale_y),
                round((x + width) * scale_x),
                round((y + height) * scale_y),
            ),
            source_width,
            source_height,
        )
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        yunet_points = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
        yunet_points[:, 0] *= scale_x
        yunet_points[:, 1] *= scale_y
        landmarks = yunet_points
        detections.append(
            FaceDetection(
                bbox=bbox,
                landmarks=landmarks,
                score=float(row[14]),
            )
        )
    detections.sort(key=lambda detection: detection.score, reverse=True)
    return detections


class YuNetFaceDetector:
    """CPU-only OpenCV YuNet detector behind the generic FaceDetector seam."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_YUNET_MODEL_PATH,
        *,
        max_input_edge: int = 320,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        detector: Any | None = None,
    ) -> None:
        self.max_input_edge = int(max_input_edge)
        if self.max_input_edge <= 0:
            raise ValueError("YuNet max_input_edge must be positive")
        self.model_path = Path(model_path)
        initial_size = (self.max_input_edge, self.max_input_edge)
        if detector is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"YuNet model not found: {self.model_path}")
            detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                initial_size,
                float(score_threshold),
                float(nms_threshold),
                int(top_k),
                cv2.dnn.DNN_BACKEND_OPENCV,
                cv2.dnn.DNN_TARGET_CPU,
            )
        self._detector = detector

    def _input_size_for(self, source_width: int, source_height: int) -> tuple[int, int]:
        longest = max(source_width, source_height)
        if longest <= self.max_input_edge:
            return source_width, source_height
        scale = float(self.max_input_edge) / float(longest)
        return (
            max(1, int(round(source_width * scale))),
            max(1, int(round(source_height * scale))),
        )

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("YuNet expects a BGR HxWx3 image")
        source_height, source_width = frame.shape[:2]
        input_size = self._input_size_for(source_width, source_height)
        self._detector.setInputSize(input_size)
        detector_frame = (
            frame
            if (source_width, source_height) == input_size
            else cv2.resize(frame, input_size, interpolation=cv2.INTER_AREA)
        )
        _retval, rows = self._detector.detect(detector_frame)
        return decode_yunet_rows(
            rows,
            source_size=(source_width, source_height),
            detector_size=input_size,
        )
