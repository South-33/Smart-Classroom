from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass(slots=True)
class ModelConfig:
    preset_id: str = "yolo26s-bytetrack-adaface"
    preset_label: str = "YOLO26s + ByteTrack + AdaFace"
    yolo_model: str = "yolo26s.pt"
    tracker: str = "bytetrack.yaml"
    person_confidence: float = 0.3
    face_backend: str = "adaface"
    face_det_size: tuple[int, int] = (640, 640)
    face_providers: tuple[str, ...] = ("CUDAExecutionProvider", "CPUExecutionProvider")
    adaface_model_path: str | None = None
    opencv_face_detector: str | None = None
    opencv_face_recognizer: str | None = None


@dataclass(slots=True)
class DoorwayConfig:
    axis: str = "x"
    outside_max: float = 0.4
    inside_min: float = 0.6
    stable_frames: int = 3


@dataclass(slots=True)
class FaceConfig:
    min_face_size: int = 70
    min_det_score: float = 0.3
    min_blur_score: float = 5.0
    hold_threshold: float = 0.42
    match_threshold: float = 0.52
    match_margin: float = 0.06
    min_track_face_hits: int = 3
    max_face_checks_per_track: int | None = None
    face_check_interval: int = 3
    enrollment_pose: "EnrollmentPoseConfig" = field(default_factory=lambda: EnrollmentPoseConfig())


@dataclass(slots=True)
class EnrollmentPoseConfig:
    enabled: bool = True
    frontal_yaw_max_deg: float = 12.0
    frontal_pitch_max_deg: float = 10.0
    frontal_roll_max_deg: float = 12.0
    side_yaw_min_deg: float = 18.0
    side_pitch_max_deg: float = 14.0
    side_roll_max_deg: float = 15.0
    vertical_pitch_min_deg: float = 12.0
    vertical_roll_max_deg: float = 16.0
    depth_face_size_delta_ratio: float = 0.12
    pose_stability_frames: int = 2


@dataclass(slots=True)
class CameraConfig:
    room_id: str = ""
    camera_role: str = "standalone"
    camera_name: str = ""
    calibration_profile: str = ""


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig
    doorway: DoorwayConfig
    face: FaceConfig
    camera: CameraConfig


def _parse_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _validate_config(config: AppConfig) -> AppConfig:
    if config.doorway.axis not in {"x", "y"}:
        raise ValueError("doorway.axis must be 'x' or 'y'")
    if not 0.0 < config.doorway.outside_max < config.doorway.inside_min < 1.0:
        raise ValueError("doorway boundaries must satisfy 0 < outside_max < inside_min < 1")
    if config.doorway.stable_frames < 1:
        raise ValueError("doorway.stable_frames must be >= 1")
    if not 0.0 < config.model.person_confidence <= 1.0:
        raise ValueError("model.person_confidence must be between 0 and 1")
    if config.model.face_backend not in {"insightface", "adaface", "opencv_sface"}:
        raise ValueError("model.face_backend must be 'insightface', 'adaface', or 'opencv_sface'")
    if config.face.min_face_size < 1:
        raise ValueError("face.min_face_size must be >= 1")
    if not 0.0 <= config.face.min_det_score <= 1.0:
        raise ValueError("face.min_det_score must be between 0 and 1")
    if config.face.min_blur_score < 0.0:
        raise ValueError("face.min_blur_score must be >= 0")
    if not 0.0 <= config.face.hold_threshold <= 1.0:
        raise ValueError("face.hold_threshold must be between 0 and 1")
    if not 0.0 <= config.face.match_threshold <= 1.0:
        raise ValueError("face.match_threshold must be between 0 and 1")
    if config.face.hold_threshold > config.face.match_threshold:
        raise ValueError("face.hold_threshold must be <= face.match_threshold")
    if config.face.match_margin < 0.0:
        raise ValueError("face.match_margin must be >= 0")
    if config.face.min_track_face_hits < 1:
        raise ValueError("face.min_track_face_hits must be >= 1")
    if config.face.max_face_checks_per_track is not None and config.face.max_face_checks_per_track < 1:
        raise ValueError("face.max_face_checks_per_track must be null or >= 1")
    if config.face.face_check_interval < 1:
        raise ValueError("face.face_check_interval must be >= 1")
    if not isinstance(config.face.enrollment_pose, EnrollmentPoseConfig):
        raise ValueError("face.enrollment_pose must be an EnrollmentPoseConfig")
    if not 0.0 <= config.face.enrollment_pose.frontal_yaw_max_deg <= 90.0:
        raise ValueError("face.enrollment_pose.frontal_yaw_max_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.frontal_pitch_max_deg <= 90.0:
        raise ValueError("face.enrollment_pose.frontal_pitch_max_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.frontal_roll_max_deg <= 90.0:
        raise ValueError("face.enrollment_pose.frontal_roll_max_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.side_yaw_min_deg <= 90.0:
        raise ValueError("face.enrollment_pose.side_yaw_min_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.side_pitch_max_deg <= 90.0:
        raise ValueError("face.enrollment_pose.side_pitch_max_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.side_roll_max_deg <= 90.0:
        raise ValueError("face.enrollment_pose.side_roll_max_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.vertical_pitch_min_deg <= 90.0:
        raise ValueError("face.enrollment_pose.vertical_pitch_min_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.vertical_roll_max_deg <= 90.0:
        raise ValueError("face.enrollment_pose.vertical_roll_max_deg must be between 0 and 90")
    if not 0.0 <= config.face.enrollment_pose.depth_face_size_delta_ratio <= 1.0:
        raise ValueError("face.enrollment_pose.depth_face_size_delta_ratio must be between 0 and 1")
    if config.face.enrollment_pose.pose_stability_frames < 1:
        raise ValueError("face.enrollment_pose.pose_stability_frames must be >= 1")
    if config.camera.camera_role not in {"standalone", "inside_cam", "outside_cam"}:
        raise ValueError("camera.camera_role must be standalone, inside_cam, or outside_cam")
    if len(config.model.face_det_size) != 2 or any(value < 32 for value in config.model.face_det_size):
        raise ValueError("model.face_det_size must contain two integers >= 32")
    return config


def load_config_payload(payload: dict | None) -> AppConfig:
    if payload is None:
        return AppConfig(model=ModelConfig(), doorway=DoorwayConfig(), face=FaceConfig(), camera=CameraConfig())

    model = payload.get("model", {})
    doorway = payload.get("doorway", {})
    face = payload.get("face", {})
    camera = payload.get("camera", {})
    face_enrollment_pose = face.get("enrollment_pose") or {}
    if not isinstance(face_enrollment_pose, dict):
        face_enrollment_pose = {}

    config = AppConfig(
        model=ModelConfig(
            preset_id=str(model.get("preset_id", "yolo26s-bytetrack-adaface")),
            preset_label=str(model.get("preset_label", "YOLO26s + ByteTrack + AdaFace")),
            yolo_model=model.get("yolo_model", "yolo26s.pt"),
            tracker=model.get("tracker", "bytetrack.yaml"),
            person_confidence=float(model.get("person_confidence", 0.3)),
            face_backend=str(model.get("face_backend", "adaface")),
            face_det_size=tuple(model.get("face_det_size", [640, 640])),
            face_providers=tuple(model.get("face_providers", ["CUDAExecutionProvider", "CPUExecutionProvider"])),
            adaface_model_path=model.get("adaface_model_path"),
            opencv_face_detector=model.get("opencv_face_detector"),
            opencv_face_recognizer=model.get("opencv_face_recognizer")
        ),
        doorway=DoorwayConfig(
            axis=doorway.get("axis", "x"),
            outside_max=float(doorway.get("outside_max", 0.4)),
            inside_min=float(doorway.get("inside_min", 0.6)),
            stable_frames=int(doorway.get("stable_frames", 3))
        ),
        face=FaceConfig(
            min_face_size=int(face.get("min_face_size", 70)),
            min_det_score=float(face.get("min_det_score", 0.3)),
            min_blur_score=float(face.get("min_blur_score", 5.0)),
            hold_threshold=float(face.get("hold_threshold", 0.42)),
            match_threshold=float(face.get("match_threshold", 0.5)),
            match_margin=float(face.get("match_margin", 0.06)),
            min_track_face_hits=int(face.get("min_track_face_hits", 2)),
            max_face_checks_per_track=_parse_optional_int(face.get("max_face_checks_per_track")),
            face_check_interval=max(1, int(face.get("face_check_interval", 1))),
            enrollment_pose=EnrollmentPoseConfig(
                enabled=bool(face_enrollment_pose.get("enabled", True)),
                frontal_yaw_max_deg=float(face_enrollment_pose.get("frontal_yaw_max_deg", 12.0)),
                frontal_pitch_max_deg=float(face_enrollment_pose.get("frontal_pitch_max_deg", 10.0)),
                frontal_roll_max_deg=float(face_enrollment_pose.get("frontal_roll_max_deg", 12.0)),
                side_yaw_min_deg=float(face_enrollment_pose.get("side_yaw_min_deg", 18.0)),
                side_pitch_max_deg=float(face_enrollment_pose.get("side_pitch_max_deg", 14.0)),
                side_roll_max_deg=float(face_enrollment_pose.get("side_roll_max_deg", 15.0)),
                vertical_pitch_min_deg=float(face_enrollment_pose.get("vertical_pitch_min_deg", 12.0)),
                vertical_roll_max_deg=float(face_enrollment_pose.get("vertical_roll_max_deg", 16.0)),
                depth_face_size_delta_ratio=float(face_enrollment_pose.get("depth_face_size_delta_ratio", 0.12)),
                pose_stability_frames=max(1, int(face_enrollment_pose.get("pose_stability_frames", 2)))
            )
        ),
        camera=CameraConfig(
            room_id=str(camera.get("room_id", "")),
            camera_role=str(camera.get("camera_role", "standalone")),
            camera_name=str(camera.get("camera_name", "")),
            calibration_profile=str(camera.get("calibration_profile", ""))
        )
    )
    return _validate_config(config)


def load_config(path: str | Path | None) -> AppConfig:
    if path is None:
        return load_config_payload(None)

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return load_config_payload(payload)
