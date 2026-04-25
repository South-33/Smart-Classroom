from __future__ import annotations

import cv2
import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


def blur_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def motion_anisotropy_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    total = jxx + jyy
    if total <= 1e-9:
        return 0.0

    tensor = np.array(((jxx, jxy), (jxy, jyy)), dtype=np.float64)
    eigenvalues = np.linalg.eigvalsh(tensor)
    dominant = float(eigenvalues[-1])
    minor = float(eigenvalues[0])
    return max(0.0, min(1.0, (dominant - minor) / max(1e-9, dominant + minor)))


def brightness_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def clamp_box(bbox: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2, y2


def pad_bbox_from_landmarks(
    landmarks: np.ndarray,
    frame_shape: tuple[int, int],
    *,
    x_pad_ratio: float = 0.25,
    top_pad_ratio: float = 0.60,
    bottom_pad_ratio: float = 0.40,
) -> tuple[int, int, int, int]:
    points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    min_x = float(points[:, 0].min())
    max_x = float(points[:, 0].max())
    min_y = float(points[:, 1].min())
    max_y = float(points[:, 1].max())
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    bbox = (
        int(round(min_x - span_x * x_pad_ratio)),
        int(round(min_y - span_y * top_pad_ratio)),
        int(round(max_x + span_x * x_pad_ratio)),
        int(round(max_y + span_y * bottom_pad_ratio)),
    )
    frame_height, frame_width = frame_shape
    return clamp_box(bbox, frame_width, frame_height)


def normalized_axis_position(
    bbox: tuple[int, int, int, int], frame_width: int, frame_height: int, axis: str
) -> float:
    x1, y1, x2, y2 = bbox
    if axis == "y":
        center = (y1 + y2) / 2.0
        return center / max(1, frame_height)
    center = (x1 + x2) / 2.0
    return center / max(1, frame_width)


def json_ready_float_list(embedding: np.ndarray) -> list[float]:
    return [float(value) for value in embedding.tolist()]


def l2_normalize(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm
