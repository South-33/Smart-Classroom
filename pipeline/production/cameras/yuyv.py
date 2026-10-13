"""Exact Camera B YUYV derivations used by the Jetson native-ingest path."""
from __future__ import annotations

import cv2
import numpy as np


_QUALIFIED_SOURCE_SHAPE = (1080, 1920, 2)
_QUALIFIED_DETECTOR_SIDE = 640


def is_yuyv_frame(frame: np.ndarray) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 2
    )


def yuyv_to_bgr(frame: np.ndarray) -> np.ndarray:
    if not is_yuyv_frame(frame):
        raise ValueError("YUYV frame must be uint8 HxWx2")
    return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUY2)


def materialize_region_bgr(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Convert one source-space rectangle exactly as full-frame YUYV->BGR."""

    if not is_yuyv_frame(frame):
        raise ValueError("YUYV frame must be uint8 HxWx2")
    x1, y1, x2, y2 = (int(value) for value in bbox)
    if not (0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]):
        raise ValueError("YUYV region bbox must be inside the source frame")
    # Chroma is shared by each horizontal YUYV pixel pair. Include complete
    # pairs at the rectangle edges, convert only that rectangle, then trim back
    # to the requested source pixels. This is byte-identical to slicing a full
    # cv2.COLOR_YUV2BGR_YUY2 conversion.
    left = x1 & ~1
    right = min(frame.shape[1], (x2 + 1) & ~1)
    packed = np.ascontiguousarray(frame[y1:y2, left:right])
    converted = cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_YUY2)
    return converted[:, x1 - left : x2 - left]


def sample_region_bgr(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Return the exact BGR sparse grid used by exposure ROI sampling."""

    if not is_yuyv_frame(frame):
        raise ValueError("YUYV frame must be uint8 HxWx2")
    x1, y1, x2, y2 = (int(value) for value in bbox)
    if not (0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]):
        raise ValueError("YUYV sample bbox must be inside the source frame")
    stride_y = max(1, (y2 - y1) // 48)
    stride_x = max(1, (x2 - x1) // 48)
    rows = np.arange(y1, y2, stride_y, dtype=np.intp)
    columns = np.arange(x1, x2, stride_x, dtype=np.intp)

    # YUYV shares U/V across each horizontal pixel pair. Include complete pairs
    # around the sparse columns, convert only the requested rows, then select
    # the exact columns the existing BGR path samples.
    left = x1 & ~1
    right = min(frame.shape[1], ((x2 + 1) // 2) * 2)
    packed_rows = np.ascontiguousarray(frame[rows, left:right])
    converted_rows = cv2.cvtColor(packed_rows, cv2.COLOR_YUV2BGR_YUY2)
    return converted_rows[:, columns - left]


def prepare_qualified_detector_frame(frame: np.ndarray, max_side: int) -> np.ndarray:
    """Reproduce the current 1080p-BGR -> 640x384 detector canvas exactly."""

    if tuple(frame.shape) != _QUALIFIED_SOURCE_SHAPE or int(max_side) != _QUALIFIED_DETECTOR_SIDE:
        raise ValueError(
            "native YUYV detector preparation is qualified only for 1920x1080 -> 640"
        )
    from pipeline.production.cameras.native_yuyv import prepare_detector_frame_native

    native = prepare_detector_frame_native(frame, max_side)
    if native is not None:
        return native
    # OpenCV INTER_LINEAR maps an exact 3:1 resize destination coordinate to
    # source (3*x+1, 3*y+1). Convert only those source rows, then select the
    # matching converted columns. Physical Camera B evidence is byte-exact with
    # full YUYV->BGR followed by prepare_detector_frame().
    rows = np.ascontiguousarray(frame[1::3])
    converted_rows = cv2.cvtColor(rows, cv2.COLOR_YUV2BGR_YUY2)
    content = converted_rows[:, 1::3]
    prepared = np.empty((384, 640, 3), dtype=np.uint8)
    prepared[:12].fill(114)
    prepared[372:].fill(114)
    np.copyto(prepared[12:372], content)
    return prepared
