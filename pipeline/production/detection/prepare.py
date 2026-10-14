from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

PERSON_CLASS_NAME = "person"
DETECTOR_STRIDE = 32
_QUALIFIED_1080P_DETECTOR_SHAPE = (384, 640)
_QUALIFIED_1080P_SOURCE_SHAPE = (1080, 1920, 3)
_QUALIFIED_1080P_TO_640 = np.asarray(
    ((3.0, 0.0, 1.0), (0.0, 3.0, 1.0)),
    dtype=np.float32,
)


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
    return prepare_detector_frame_for_shape(frame, target)


def prepare_detector_frame_for_shape(
    frame: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Letterbox one BGR frame onto an explicit detector canvas."""

    target_height, target_width = (int(value) for value in target_shape)
    if target_height <= 0 or target_width <= 0:
        raise ValueError("detector target shape must be positive")
    if tuple(frame.shape[:2]) == (target_height, target_width):
        return frame
    if (
        tuple(frame.shape) == _QUALIFIED_1080P_SOURCE_SHAPE
        and frame.dtype == np.uint8
        and (target_height, target_width) == _QUALIFIED_1080P_DETECTOR_SHAPE
    ):
        # For the installed 1920x1080 -> 640x360 content scale, OpenCV
        # INTER_LINEAR maps every destination center to the exact integer
        # source coordinate (3*x+1, 3*y+1). Sample those same pixels directly
        # through OpenCV's optimized affine path. This preserves the canonical
        # letterbox bytes while avoiding the generic bilinear resize work.
        prepared = np.empty((target_height, target_width, 3), dtype=np.uint8)
        prepared[:12].fill(114)
        prepared[372:].fill(114)
        cv2.warpAffine(
            frame,
            _QUALIFIED_1080P_TO_640,
            (640, 360),
            dst=prepared[12:372],
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        )
        return prepared
    source_height, source_width = (int(value) for value in frame.shape[:2])
    gain = min(target_height / source_height, target_width / source_width)
    resized_width = int(round(source_width * gain))
    resized_height = int(round(source_height * gain))
    pad_width = target_width - resized_width
    pad_height = target_height - resized_height
    left = int(round(pad_width / 2.0 - 0.1))
    right = int(round(pad_width / 2.0 + 0.1))
    top = int(round(pad_height / 2.0 - 0.1))
    bottom = int(round(pad_height / 2.0 + 0.1))
    # Build the final letterbox once and resize directly into its content ROI.
    # The previous path allocated an intermediate resized frame and then copied
    # the whole image again through copyMakeBorder. This produces byte-identical
    # Ultralytics letterbox pixels with one less full-frame allocation/copy.
    prepared = np.empty(
        (target_height, target_width, frame.shape[2]),
        dtype=frame.dtype,
    )
    if top:
        prepared[:top].fill(114)
    if bottom:
        prepared[target_height - bottom :].fill(114)
    if left:
        prepared[top : target_height - bottom, :left].fill(114)
    if right:
        prepared[top : target_height - bottom, target_width - right :].fill(114)
    content = prepared[
        top : target_height - bottom,
        left : target_width - right,
    ]
    cv2.resize(
        frame,
        (resized_width, resized_height),
        dst=content,
        interpolation=cv2.INTER_LINEAR,
    )
    return prepared


@lru_cache(maxsize=32)
def _original_box_geometry(
    detector_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> tuple[float, float, float, float, float]:
    """Keep the unchanged letterbox transform for recurring camera sizes."""
    detector_height, detector_width = (float(value) for value in detector_shape)
    original_height, original_width = (float(value) for value in original_shape)
    gain = min(detector_height / original_height, detector_width / original_width)
    resized_width = round(original_width * gain)
    resized_height = round(original_height * gain)
    pad_x = (detector_width - resized_width) / 2.0
    pad_y = (detector_height - resized_height) / 2.0
    return original_height, original_width, gain, pad_x, pad_y


def detector_to_original_xyxy(
    box: tuple[float, float, float, float] | list[float] | np.ndarray,
    detector_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> tuple[float, float, float, float]:
    """Undo centered letterboxing for one detector-space box."""

    original_height, original_width, gain, pad_x, pad_y = _original_box_geometry(
        tuple(detector_shape), tuple(original_shape),
    )
    x1, y1, x2, y2 = (float(value) for value in box[:4])
    x1 = max(0.0, min(original_width, (x1 - pad_x) / gain))
    y1 = max(0.0, min(original_height, (y1 - pad_y) / gain))
    x2 = max(0.0, min(original_width, (x2 - pad_x) / gain))
    y2 = max(0.0, min(original_height, (y2 - pad_y) / gain))
    return x1, y1, x2, y2


def detector_to_original_xyxy_batch(
    boxes: np.ndarray,
    detector_shape: tuple[int, int],
    original_shape: tuple[int, int],
) -> np.ndarray:
    """Undo centered letterboxing for a dense detector-space box batch.

    Float64 preserves the scalar helper's Python-float arithmetic exactly.
    Callers keep tiny batches on :func:`detector_to_original_xyxy` because
    NumPy's fixed dispatch cost is larger than a few scalar boxes.
    """

    values = np.asarray(boxes)
    if values.ndim != 2 or values.shape[1] < 4:
        raise ValueError(f"detector boxes must be Nx4+, got {values.shape}")
    original_height, original_width, gain, pad_x, pad_y = _original_box_geometry(
        tuple(detector_shape), tuple(original_shape),
    )
    restored = np.array(values[:, :4], dtype=np.float64, copy=True, order="C")
    restored -= (pad_x, pad_y, pad_x, pad_y)
    restored /= gain
    np.maximum(restored, 0.0, out=restored)
    np.minimum(
        restored,
        (original_width, original_height, original_width, original_height),
        out=restored,
    )
    return restored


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
            "'python pipeline/production/detection/build.py --force'. "
            f"Original error: {exc}"
        ) from exc
