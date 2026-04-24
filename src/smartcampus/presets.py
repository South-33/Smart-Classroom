from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from .config import default_config_payload

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT_DIR / "data" / "models"
ADAFACE_MODEL = MODEL_DIR / "adaface_ir101_ms1mv2.pt"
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


DEFAULT_FACE_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


def _build_model_config(
    *,
    preset_id: str,
    preset_label: str,
    yolo_model: str,
    face_backend: str,
    adaface_model_path: str | None,
    opencv_face_detector: str | None = None,
    opencv_face_recognizer: str | None = None
) -> dict:
    return {
        "preset_id": preset_id,
        "preset_label": preset_label,
        "yolo_model": yolo_model,
        "tracker": "bytetrack.yaml",
        "person_confidence": 0.3,
        "face_backend": face_backend,
        "face_det_size": [640, 640],
        "face_providers": list(DEFAULT_FACE_PROVIDERS),
        "adaface_model_path": adaface_model_path,
        "opencv_face_detector": opencv_face_detector,
        "opencv_face_recognizer": opencv_face_recognizer
    }


def _build_face_config(
    *,
    min_face_size: int,
    min_det_score: float,
    min_blur_score: float,
    face_check_interval: int
) -> dict:
    return {
        "min_face_size": min_face_size,
        "min_det_score": min_det_score,
        "min_blur_score": min_blur_score,
        "hold_threshold": 0.42,
        "match_threshold": 0.62,
        "match_margin": 0.08,
        "min_track_face_hits": 3,
        "max_face_checks_per_track": None,
        "face_check_interval": face_check_interval,
        "enrollment_pose": dict(DEFAULT_ENROLLMENT_POSE)
    }


def _build_camera_config() -> dict:
    return dict(default_config_payload()["camera"])


MAIN_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="yolo26s-bytetrack-adaface-efficient",
        label="YOLO26s + ByteTrack + AdaFace Efficient",
        description="Default live-doorway preset: keep YOLO26s detector quality but run face/PAD/AdaFace every other frame for smoother real-time throughput.",
        config={
            "model": _build_model_config(
                preset_id="yolo26s-bytetrack-adaface-efficient",
                preset_label="YOLO26s + ByteTrack + AdaFace Efficient",
                yolo_model="yolo26s.pt",
                face_backend="adaface",
                adaface_model_path=str(ADAFACE_MODEL)
            ),
            "face": _build_face_config(
                min_face_size=50,
                min_det_score=0.3,
                min_blur_score=3.0,
                face_check_interval=2
            ),
            "camera": _build_camera_config()
        }
    ),
    ModelPreset(
        id="yolo26s-bytetrack-adaface",
        label="YOLO26s + ByteTrack + AdaFace",
        description="Primary doorway stack: YOLO26s person detection with SCRFD and AdaFace IR101, tuned for live-friendly face gating.",
        config={
            "model": _build_model_config(
                preset_id="yolo26s-bytetrack-adaface",
                preset_label="YOLO26s + ByteTrack + AdaFace",
                yolo_model="yolo26s.pt",
                face_backend="adaface",
                adaface_model_path=str(ADAFACE_MODEL)
            ),
            "face": _build_face_config(
                min_face_size=50,
                min_det_score=0.3,
                min_blur_score=3.0,
                face_check_interval=1
            ),
            "camera": _build_camera_config()
        }
    ),
    ModelPreset(
        id="yolo26s-bytetrack-adaface-plus",
        label="YOLO26s + ByteTrack + AdaFace+",
        description="Same YOLO26s + AdaFace stack with relaxed face gates and per-frame checks to test whether filtering is starving recognition.",
        config={
            "model": _build_model_config(
                preset_id="yolo26s-bytetrack-adaface-plus",
                preset_label="YOLO26s + ByteTrack + AdaFace+",
                yolo_model="yolo26s.pt",
                face_backend="adaface",
                adaface_model_path=str(ADAFACE_MODEL)
            ),
            "face": _build_face_config(
                min_face_size=32,
                min_det_score=0.0,
                min_blur_score=0.0,
                face_check_interval=1
            ),
            "camera": _build_camera_config()
        }
    ),
    ModelPreset(
        id="yolo26s-bytetrack-insightface",
        label="YOLO26s + ByteTrack + InsightFace",
        description="Legacy ArcFace control on the new YOLO26s detector stack.",
        config={
            "model": _build_model_config(
                preset_id="yolo26s-bytetrack-insightface",
                preset_label="YOLO26s + ByteTrack + InsightFace",
                yolo_model="yolo26s.pt",
                face_backend="insightface",
                adaface_model_path=None
            ),
            "face": _build_face_config(
                min_face_size=70,
                min_det_score=0.6,
                min_blur_score=20.0,
                face_check_interval=3
            ),
            "camera": _build_camera_config()
        }
    ),
)


LEGACY_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        id="yolo-bytetrack-adaface",
        label="YOLO11n + ByteTrack + AdaFace (Legacy)",
        description="Legacy baseline kept for historical comparison and older saved benchmark cases.",
        config={
            "model": _build_model_config(
                preset_id="yolo-bytetrack-adaface",
                preset_label="YOLO11n + ByteTrack + AdaFace",
                yolo_model="yolo11n.pt",
                face_backend="adaface",
                adaface_model_path=str(ADAFACE_MODEL)
            ),
            "face": _build_face_config(
                min_face_size=50,
                min_det_score=0.3,
                min_blur_score=3.0,
                face_check_interval=1
            ),
            "camera": _build_camera_config()
        }
    ),
    ModelPreset(
        id="yolo-bytetrack-adaface-plus",
        label="YOLO11n + ByteTrack + AdaFace+ (Legacy)",
        description="Legacy loose-gate debug preset kept for historical comparison.",
        config={
            "model": _build_model_config(
                preset_id="yolo-bytetrack-adaface-plus",
                preset_label="YOLO11n + ByteTrack + AdaFace+",
                yolo_model="yolo11n.pt",
                face_backend="adaface",
                adaface_model_path=str(ADAFACE_MODEL)
            ),
            "face": _build_face_config(
                min_face_size=32,
                min_det_score=0.0,
                min_blur_score=0.0,
                face_check_interval=1
            ),
            "camera": _build_camera_config()
        }
    ),
    ModelPreset(
        id="yolo-bytetrack-insightface",
        label="YOLO11n + ByteTrack + InsightFace (Legacy)",
        description="Legacy YOLO11n + InsightFace control kept for older comparisons.",
        config={
            "model": _build_model_config(
                preset_id="yolo-bytetrack-insightface",
                preset_label="YOLO11n + ByteTrack + InsightFace",
                yolo_model="yolo11n.pt",
                face_backend="insightface",
                adaface_model_path=None
            ),
            "face": _build_face_config(
                min_face_size=70,
                min_det_score=0.6,
                min_blur_score=20.0,
                face_check_interval=3
            ),
            "camera": _build_camera_config()
        }
    ),
    ModelPreset(
        id="yolo11s-bytetrack-adaface",
        label="YOLO11s + ByteTrack + AdaFace (Legacy)",
        description="Legacy YOLO11s detector A/B kept for historical comparison.",
        config={
            "model": _build_model_config(
                preset_id="yolo11s-bytetrack-adaface",
                preset_label="YOLO11s + ByteTrack + AdaFace",
                yolo_model="yolo11s.pt",
                face_backend="adaface",
                adaface_model_path=str(ADAFACE_MODEL)
            ),
            "face": _build_face_config(
                min_face_size=50,
                min_det_score=0.3,
                min_blur_score=3.0,
                face_check_interval=1
            ),
            "camera": _build_camera_config()
        }
    )
)


def list_model_presets() -> list[dict]:
    return [serialize_preset(preset) for preset in MAIN_PRESETS]


def get_model_preset(preset_id: str) -> ModelPreset | None:
    for preset in MAIN_PRESETS + LEGACY_PRESETS:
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


def _is_builtin_ultralytics_weight(model_name: str) -> bool:
    candidate = Path(model_name)
    return candidate.suffix == ".pt" and candidate.parent == Path(".") and candidate.stem.lower().startswith("yolo")


def preset_availability(preset: ModelPreset) -> tuple[bool, str | None]:
    model_config = preset.config["model"]
    try:
        import ultralytics  # noqa: F401
    except Exception as exc:
        return False, f"Ultralytics runtime dependency missing: {exc}"

    yolo_model = str(model_config["yolo_model"])
    yolo_path = ROOT_DIR / yolo_model
    if not yolo_path.exists() and not _is_builtin_ultralytics_weight(yolo_model):
        return False, f"Missing person detector model: {yolo_path.name}"

    if model_config["face_backend"] == "adaface":
        try:
            import insightface  # noqa: F401
            import torch  # noqa: F401
        except Exception as exc:
            return False, f"AdaFace runtime dependency missing: {exc}"
        return True, None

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
