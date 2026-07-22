import numpy as np
import pytest

from smartcampus.backends.ultralytics_pose import (
    PosePersonTrack,
    extract_pose_face_crop,
    is_facing_camera,
)


def test_is_facing_camera_passes_forward_face() -> None:
    # 17 keypoints: [x, y, conf]
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [100, 100, 0.9]  # Nose
    kpts[1] = [80, 80, 0.9]   # Left Eye
    kpts[2] = [120, 80, 0.9]  # Right Eye
    kpts[3] = [60, 85, 0.8]   # Left Ear
    kpts[4] = [140, 85, 0.8]  # Right Ear
    kpts[5] = [50, 150, 0.9]  # Left Shoulder
    kpts[6] = [150, 150, 0.9] # Right Shoulder

    facing, reason = is_facing_camera(kpts)
    assert facing is True
    assert reason is None


def test_is_facing_camera_gates_sideways_face() -> None:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [135, 100, 0.9]  # Nose offset far to the right (profile view)
    kpts[1] = [80, 80, 0.9]   # Left Eye
    kpts[2] = [120, 80, 0.9]  # Right Eye

    facing, reason = is_facing_camera(kpts)
    assert facing is False
    assert reason == "Face turned sideways (profile view)"


def test_extract_pose_face_crop_generates_aligned_112x112_crop() -> None:
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [320, 240, 0.9]  # Nose
    kpts[1] = [280, 200, 0.9]  # Left Eye
    kpts[2] = [360, 200, 0.9]  # Right Eye
    kpts[3] = [250, 210, 0.8]  # Left Ear
    kpts[4] = [390, 210, 0.8]  # Right Ear

    crop, bbox, landmarks = extract_pose_face_crop(frame, kpts)
    assert crop is not None
    assert crop.shape == (112, 112, 3)
    assert bbox is not None
    assert landmarks is not None
    assert landmarks.shape == (3, 2)
