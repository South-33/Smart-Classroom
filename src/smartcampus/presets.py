from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT_DIR / "data" / "models"
YUNET_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
DEFAULT_ENROLLMENT_POSE = {
    "enabled": True,
    "frontal_yaw_max_deg": 12.0,
    "frontal_pitch_max_deg": 10.0,
    "frontal_roll_max_deg": 12.0,
    "side_yaw_min_deg": 18.0,
    "side_pitch_max_deg": 14.0,
    "side_roll_max_deg": 15.0,
    "vertical_pitch_min_deg": 12.0,
    "vertical_roll_max_deg": 16.0,
    "depth_face_size_delta_ratio": 0.12,
    "pose_stability_frames": 2
}


@dataclass(frozen=True, slots=True)
class ModelPreset:
    id: str
    label: str
    description: str
    config: dict


PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="yolo-bytetrack-insightface",
        label="YOLO11n + ByteTrack + InsightFace",
        description="Fast prototype baseline using YOLO tracking and InsightFace embeddings.",
        config={
            "model": {
                "preset_id": "yolo-bytetrack-insightface",
                "preset_label": "YOLO11n + ByteTrack + InsightFace",
                "yolo_model": "yolo11n.pt",
                "tracker": "bytetrack.yaml",
                "person_confidence": 0.3,
                "face_backend": "insightface",
                "face_det_size": [640, 640],
                "face_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "opencv_face_detector": None,
                "opencv_face_recognizer": None
            },
            "face": {
                "min_face_size": 70,
                "min_det_score": 0.6,
                "min_blur_score": 20.0,
                "hold_threshold": 0.42,
                "match_threshold": 0.5,
                "match_margin": 0.06,
                "min_track_face_hits": 2,
                "max_face_checks_per_track": None,
                "face_check_interval": 3,
                "enrollment_pose": dict(DEFAULT_ENROLLMENT_POSE)
            },
            "camera": {
                "room_id": "",
                "camera_role": "standalone",
                "camera_name": "",
                "calibration_profile": ""
            }
        }
    ),
    ModelPreset(
        id="yolo-botsort-insightface",
        label="YOLO11n + BoT-SORT + InsightFace",
        description="Tracker variant using the Ultralytics BoT-SORT configuration.",
        config={
            "model": {
                "preset_id": "yolo-botsort-insightface",
                "preset_label": "YOLO11n + BoT-SORT + InsightFace",
                "yolo_model": "yolo11n.pt",
                "tracker": "botsort.yaml",
                "person_confidence": 0.3,
                "face_backend": "insightface",
                "face_det_size": [640, 640],
                "face_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "opencv_face_detector": None,
                "opencv_face_recognizer": None
            },
            "face": {
                "min_face_size": 70,
                "min_det_score": 0.6,
                "min_blur_score": 20.0,
                "hold_threshold": 0.42,
                "match_threshold": 0.5,
                "match_margin": 0.06,
                "min_track_face_hits": 2,
                "max_face_checks_per_track": None,
                "face_check_interval": 3,
                "enrollment_pose": dict(DEFAULT_ENROLLMENT_POSE)
            },
            "camera": {
                "room_id": "",
                "camera_role": "standalone",
                "camera_name": "",
                "calibration_profile": ""
            }
        }
    ),
    ModelPreset(
        id="yolo-bytetrack-opencv-sface",
        label="YOLO11n + ByteTrack + OpenCV SFace",
        description="Cleaner-license face baseline using YuNet for detection and SFace for embeddings.",
        config={
            "model": {
                "preset_id": "yolo-bytetrack-opencv-sface",
                "preset_label": "YOLO11n + ByteTrack + OpenCV SFace",
                "yolo_model": "yolo11n.pt",
                "tracker": "bytetrack.yaml",
                "person_confidence": 0.3,
                "face_backend": "opencv_sface",
                "face_det_size": [640, 640],
                "face_providers": ["CPUExecutionProvider"],
                "opencv_face_detector": str(YUNET_MODEL),
                "opencv_face_recognizer": str(SFACE_MODEL)
            },
            "face": {
                "min_face_size": 70,
                "min_det_score": 0.6,
                "min_blur_score": 20.0,
                "hold_threshold": 0.3,
                "match_threshold": 0.363,
                "match_margin": 0.04,
                "min_track_face_hits": 2,
                "max_face_checks_per_track": None,
                "face_check_interval": 3,
                "enrollment_pose": dict(DEFAULT_ENROLLMENT_POSE)
            },
            "camera": {
                "room_id": "",
                "camera_role": "standalone",
                "camera_name": "",
                "calibration_profile": ""
            }
        }
    )
)


def list_model_presets() -> list[dict]:
    return [serialize_preset(preset) for preset in PRESETS]


def get_model_preset(preset_id: str) -> ModelPreset | None:
    for preset in PRESETS:
        if preset.id == preset_id:
            return preset
    return None


def serialize_preset(preset: ModelPreset) -> dict:
    available, reason = preset_availability(preset)
    return {
        "id": preset.id,
        "label": preset.label,
        "description": preset.description,
        "available": available,
        "reason": reason,
        "config": preset.config
    }


def preset_availability(preset: ModelPreset) -> tuple[bool, str | None]:
    model_config = preset.config["model"]
    yolo_path = ROOT_DIR / model_config["yolo_model"]
    if not yolo_path.exists():
        return False, f"Missing person detector model: {yolo_path.name}"

    if model_config["face_backend"] == "opencv_sface":
        if not hasattr(cv2, "FaceDetectorYN_create") or not hasattr(cv2, "FaceRecognizerSF_create"):
            return False, "OpenCV FaceDetectorYN/FaceRecognizerSF is unavailable in this Python build"
        detector_path = Path(model_config["opencv_face_detector"])
        recognizer_path = Path(model_config["opencv_face_recognizer"])
        if not detector_path.exists():
            return False, f"Missing YuNet detector model: {detector_path.name}"
        if not recognizer_path.exists():
            return False, f"Missing SFace recognizer model: {recognizer_path.name}"

    return True, None
