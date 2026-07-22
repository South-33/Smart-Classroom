from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..utils import clamp_box
from .ultralytics_tracker import detector_imgsz_for_shape, warmup_tensorrt_detector


@dataclass(slots=True)
class PosePersonTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    score: float
    keypoints: np.ndarray  # Shape (17, 3): [x, y, conf]
    class_id: int = 0
    label: str = "person"


# Standard 5-point face landmark reference for 112x112 AdaFace crops
ADA_FACE_LANDMARK_REFERENCE = np.array(
    [
        [38.2946, 51.6963],  # Left Eye
        [73.5318, 51.5014],  # Right Eye
        [56.0252, 71.7366],  # Nose Tip
        [41.5493, 92.3655],  # Left Mouth Corner / Ear
        [70.7299, 92.2041],  # Right Mouth Corner / Ear
    ],
    dtype=np.float32,
)


def is_facing_camera(keypoints: np.ndarray, min_keypoint_conf: float = 0.30) -> tuple[bool, str | None]:
    """Fast <0.01 ms pre-gate to check if a person is facing towards the camera.

    Keypoint indices:
      0: Nose, 1: Left Eye, 2: Right Eye, 3: Left Ear, 4: Right Ear,
      5: Left Shoulder, 6: Right Shoulder
    """
    if keypoints.shape[0] < 7:
        return False, "Insufficient keypoints"

    nose_x, nose_y, nose_c = keypoints[0]
    leye_x, leye_y, leye_c = keypoints[1]
    reye_x, reye_y, reye_c = keypoints[2]
    lear_x, lear_y, lear_c = keypoints[3]
    rear_x, rear_y, rear_c = keypoints[4]
    lsh_x, lsh_y, lsh_c = keypoints[5]
    rsh_x, rsh_y, rsh_c = keypoints[6]

    # Rule 1: At least one eye + nose must be visible
    if nose_c < min_keypoint_conf:
        return False, "Nose occluded"

    if leye_c < min_keypoint_conf and reye_c < min_keypoint_conf:
        return False, "Eyes occluded"

    # Rule 2: If both eyes visible, check nose symmetry (face yaw angle)
    if leye_c >= min_keypoint_conf and reye_c >= min_keypoint_conf:
        eye_dist = abs(reye_x - leye_x)
        if eye_dist < 8.0:
            return False, "Inter-eye distance too small"

        # Nose position relative to eye midpoint
        eye_midpoint_x = (leye_x + reye_x) / 2.0
        nose_offset = abs(nose_x - eye_midpoint_x) / eye_dist
        if nose_offset > 0.45:
            return False, "Face turned sideways (profile view)"

    # Rule 3: Check shoulder alignment if both shoulders visible
    if lsh_c >= min_keypoint_conf and rsh_c >= min_keypoint_conf:
        shoulder_dist = abs(rsh_x - lsh_x)
        if shoulder_dist < 15.0:
            return False, "Body turned sideways"

    return True, None


def extract_pose_face_crop(
    frame: np.ndarray,
    keypoints: np.ndarray,
    target_size: tuple[int, int] = (112, 112),
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None, np.ndarray | None]:
    """Extract aligned 112x112 face crop directly from pose keypoints without SCRFD.

    Uses Keypoints #0..#4 (Nose, Left Eye, Right Eye, Left Ear, Right Ear).
    """
    if keypoints.shape[0] < 5:
        return None, None, None

    nose = keypoints[0][:2]
    leye = keypoints[1][:2]
    reye = keypoints[2][:2]
    lear = keypoints[3][:2]
    rear = keypoints[4][:2]

    # Synthesize 5-point face landmarks for AdaFace alignment
    # Map: [Left Eye, Right Eye, Nose Tip, Left Ear/Mouth, Right Ear/Mouth]
    landmarks_5 = np.array([leye, reye, nose, lear, rear], dtype=np.float32)

    # Compute similarity transform matrix to 112x112 reference
    try:
        matrix, _ = cv2.estimateAffinePartial2D(landmarks_5, ADA_FACE_LANDMARK_REFERENCE)
        if matrix is None:
            return None, None, None
        face_crop = cv2.warpAffine(frame, matrix, target_size, flags=cv2.INTER_LINEAR)

        # Compute approximate face bounding box in frame space
        min_x = int(min(leye[0], reye[0], nose[0], lear[0], rear[0])) - 10
        max_x = int(max(leye[0], reye[0], nose[0], lear[0], rear[0])) + 10
        min_y = int(min(leye[1], reye[1], nose[1], lear[1], rear[1])) - 15
        max_y = int(max(leye[1], reye[1], nose[1], lear[1], rear[1])) + 25

        h, w = frame.shape[:2]
        face_bbox = clamp_box((min_x, min_y, max_x, max_y), w, h)
        return face_crop, face_bbox, landmarks_5
    except Exception:
        return None, None, None


class UltralyticsPoseTrackerBackend:
    def __init__(
        self,
        model_name: str = "yolo26n-pose.pt",
        tracker_name: str = "configs/bytetrack_live.yaml",
        confidence: float = 0.35,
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

        self.model = YOLO(model_name, task="pose")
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

    def track(self, frame: np.ndarray) -> list[PosePersonTrack]:
        predict_kwargs = {
            "conf": self.confidence,
            "verbose": False,
        }
        if self.detector_iou is not None:
            predict_kwargs["iou"] = float(self.detector_iou)
        detector_imgsz = detector_imgsz_for_shape(frame.shape, self.detector_max_side)
        if detector_imgsz is not None:
            predict_kwargs["imgsz"] = detector_imgsz

        results = self.model.predict(frame, **predict_kwargs)[0]
        boxes = getattr(results, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        tracked = self.tracker.update(boxes.cpu(), img=frame)
        if len(tracked) == 0:
            return []

        keypoints_raw = getattr(results, "keypoints", None)
        keypoints_data = keypoints_raw.data.cpu().numpy() if keypoints_raw is not None else None

        tracks: list[PosePersonTrack] = []
        for index, item in enumerate(tracked):
            x1, y1, x2, y2, track_id, conf, cls_id, _ = item
            bbox = (int(x1), int(y1), int(x2), int(y2))

            kpts = np.zeros((17, 3), dtype=np.float32)
            if keypoints_data is not None and index < len(keypoints_data):
                kpts = keypoints_data[index]

            tracks.append(
                PosePersonTrack(
                    track_id=int(track_id),
                    bbox=bbox,
                    score=float(conf),
                    keypoints=kpts,
                    class_id=int(cls_id),
                    label="person",
                )
            )
        return tracks
