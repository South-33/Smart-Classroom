"""Face-only fallback for close-up phone enrollments without visible shoulders.

The normal Jetson path uses top-down body pose for an AdaFace crop. That
detector can return zero *people* for a clear, tightly framed selfie. Only in
that case, detect faces independently with a tiny CPU YuNet model. Never pick
one face from multiple results.
"""

from __future__ import annotations

from pathlib import Path
import threading

import cv2
import numpy as np

from pipeline.pose.pose import estimate_face_pose
from pipeline.recognition.adaface_embedder import _FaceDetection
from pipeline.recognition.face_diagnostics import measure_face_luma_blur
from pipeline.recognition.pose_face_crop import ADAFACE_LANDMARKS
from pipeline.runtime.config import FaceConfig

# OpenCV Zoo's MIT-licensed 232,589-byte CPU model is shipped with the source.
# https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
_MODEL = Path(__file__).with_name("assets") / "face_detection_yunet_2023mar.onnx"
_SIDE = 320
_SCORE = 0.70
_THREAD = threading.local()


def detect_single_phone_face(
    frame: np.ndarray,
    face_config: FaceConfig,
) -> tuple[_FaceDetection | None, str | None]:
    """Return one independently detected, aligned face or a precise rejection."""
    if not _MODEL.is_file():
        return None, "Phone face detector model unavailable"
    if not hasattr(cv2, "FaceDetectorYN"):
        return None, "Phone face detector unavailable"
    detector = getattr(_THREAD, "detector", None)
    if detector is None:
        detector = cv2.FaceDetectorYN.create(
            str(_MODEL), "", (_SIDE, _SIDE),
            score_threshold=_SCORE, nms_threshold=0.3, top_k=5000,
        )
        _THREAD.detector = detector

    height, width = frame.shape[:2]
    if min(height, width) < 48:
        return None, "Enrollment face image too small"
    ratio = _SIDE / max(height, width)
    resized = cv2.resize(
        frame, (max(1, round(width * ratio)), max(1, round(height * ratio))),
        interpolation=cv2.INTER_AREA,
    )
    left = (_SIDE - resized.shape[1]) // 2
    top = (_SIDE - resized.shape[0]) // 2
    canvas = np.zeros((_SIDE, _SIDE, 3), dtype=np.uint8)
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    _unused, found = detector.detect(canvas)
    if found is None or len(found) == 0:
        return None, "No face detected in enrollment image"
    if len(found) > 1:
        return None, "Multiple faces detected in enrollment image"

    detected = found[0]
    if not np.isfinite(detected).all():
        return None, "Enrollment face geometry invalid"
    box_x, box_y, box_w, box_h = [float(x) for x in detected[:4]]
    x1 = max(0, min(width, round((box_x - left) / ratio)))
    y1 = max(0, min(height, round((box_y - top) / ratio)))
    x2 = max(0, min(width, round((box_x + box_w - left) / ratio)))
    y2 = max(0, min(height, round((box_y + box_h - top) / ratio)))
    if min(x2 - x1, y2 - y1) < face_config.min_face_size:
        return None, "Enrollment face too small"
    # YuNet returns [right eye, left eye, nose, right mouth, left mouth].
    raw = detected[4:14].reshape(5, 2).astype(np.float32)
    raw[:, 0] = (raw[:, 0] - left) / ratio
    raw[:, 1] = (raw[:, 1] - top) / ratio
    eyes = raw[:2][np.argsort(raw[:2, 0])]
    mouth = raw[3:5][np.argsort(raw[3:5, 0])]
    landmarks = np.vstack((eyes, raw[2:3], mouth))
    affine, _inliers = cv2.estimateAffinePartial2D(
        landmarks, ADAFACE_LANDMARKS, method=cv2.LMEDS,
    )
    if affine is None or not np.isfinite(affine).all():
        return None, "Enrollment face alignment unavailable"
    crop = frame[y1:y2, x1:x2].copy()
    aligned = cv2.warpAffine(
        frame, affine, (112, 112), borderMode=cv2.BORDER_CONSTANT,
    )
    metrics = measure_face_luma_blur(crop)
    pose = estimate_face_pose(
        landmarks, (height, width), min(x2 - x1, y2 - y1),
        face_config.enrollment_pose,
    )
    return _FaceDetection(
        bbox=(x1, y1, x2, y2),
        confidence=float(detected[14]),
        blur_score=float(metrics["laplacian_var"]),
        brightness_score=float(metrics["mean_luma"]),
        crop=crop,
        aligned=aligned,
        pose=pose,
        landmarks=landmarks,
        source_landmarks=landmarks,
        metrics=metrics,
    ), None
