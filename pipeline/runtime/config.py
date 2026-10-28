from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping

from pipeline.recognition.enrollment_pose_targets import BACKEND_VERTICAL_PITCH_MIN_DEG
# The selected model defaults come from the same policy used at startup.
PRODUCTION_CONFIG_PATH = Path(__file__).with_name("config.json")
_SELECTED_POLICY = json.loads(PRODUCTION_CONFIG_PATH.read_text(encoding="utf-8"))
_SELECTED_MODEL = _SELECTED_POLICY["model"]


def _selected_path(section: str, name: str) -> str:
    return str((PRODUCTION_CONFIG_PATH.parent / _SELECTED_POLICY[section][name]).resolve())


DEFAULT_DETECTOR_MAX_SIDE = _SELECTED_MODEL["detector_max_side"]
DEFAULT_DETECTOR_SOURCE = _selected_path("model", "yolo_model")
DEFAULT_YOLO_TASK = "detect"
DEFAULT_TRACKER_CONFIG = _selected_path("model", "tracker")
DEFAULT_TOPDOWN_POSE_MODEL_SOURCE = _selected_path("model", "topdown_pose_model")
DEFAULT_TOPDOWN_POSE_ENGINE = _selected_path("model", "topdown_pose_engine_path")
DEFAULT_TOPDOWN_POSE_INPUT = tuple(_SELECTED_MODEL["topdown_pose_input"])
DEFAULT_TOPDOWN_POSE_CACHE_FRAMES = _SELECTED_MODEL["topdown_pose_cache_frames"]
DEFAULT_ADAFACE_MODEL_SOURCE = _selected_path("model", "adaface_model_path")
DEFAULT_DETECTOR_NMS = False
DEFAULT_YOLO_EXPORT_IMGSZ = _SELECTED_MODEL["detector_max_side"]
DEFAULT_YOLO_ENGINE_BATCH = 2
DEFAULT_TOPDOWN_POSE_ENGINE_BATCH = 4


DEFAULT_CAMERA_BACKEND_ORDER = ("MSMF", "DEFAULT", "DSHOW")
DEFAULT_CAMERA_PREFERRED_RESOLUTIONS = (
    (1920, 1080),
    (1280, 720),
    (960, 540),
    (640, 480),
)
DEFAULT_CAMERA_PREFERRED_FPS = (30.0, 25.0, 20.0, 15.0)


@dataclass(slots=True)
class ModelConfig:
    yolo_model: str = DEFAULT_DETECTOR_SOURCE
    yolo_engine_path: str | None = None
    yolo_task: str = DEFAULT_YOLO_TASK
    tracker: str = DEFAULT_TRACKER_CONFIG
    person_confidence: float = 0.18
    detector_iou: float = 0.78
    detector_max_side: int = DEFAULT_DETECTOR_MAX_SIDE
    topdown_pose_model: str | None = DEFAULT_TOPDOWN_POSE_MODEL_SOURCE
    topdown_pose_engine_path: str | None = DEFAULT_TOPDOWN_POSE_ENGINE
    topdown_pose_input: tuple[int, int] = DEFAULT_TOPDOWN_POSE_INPUT
    topdown_pose_cache_frames: int = DEFAULT_TOPDOWN_POSE_CACHE_FRAMES
    adaface_model_path: str | None = None
    adaface_engine_path: str | None = None


@dataclass(slots=True)
class EnrollmentPoseConfig:
    enabled: bool = True
    frontal_yaw_max_deg: float = 12.0
    frontal_pitch_max_deg: float = 10.0
    frontal_roll_max_deg: float = 12.0
    side_yaw_min_deg: float = 18.0
    side_pitch_max_deg: float = 14.0
    side_roll_max_deg: float = 15.0
    vertical_pitch_min_deg: float = BACKEND_VERTICAL_PITCH_MIN_DEG
    vertical_roll_max_deg: float = 16.0
    depth_face_size_delta_ratio: float = 0.12
    pose_stability_frames: int = 2


@dataclass(slots=True)
class FaceConfig:
    min_face_size: int = 50
    hold_threshold: float = 0.42
    match_threshold: float = 0.62
    match_margin: float = 0.08
    min_track_face_hits: int = 3
    enrollment_pose: EnrollmentPoseConfig = field(default_factory=EnrollmentPoseConfig)


@dataclass(slots=True)
class AdaptiveExposureConfig:
    available: bool = False
    enabled: bool = False
    control_name: str = "exposure_time_absolute"
    initial_exposure: int = 150
    min_exposure: int = 20
    max_exposure: int = 400
    shutter_control_name: str | None = "exposure_time_absolute"
    min_shutter_exposure: int | None = None
    target_shutter_exposure: int | None = None
    # Optional middle shutter bound for dual-control cameras. When set, the
    # controller spends this extra motion-tolerated shutter range before
    # touching gain; the range above it stays reserved until gain is exhausted.
    extended_shutter_exposure: int | None = None
    max_shutter_exposure: int | None = None
    immediate_subject_shutter_restore: bool = True
    metering_mode: str = "subject_priority"
    face_target_luma: float = 115.0
    close_face_highlight_target_luma: float = 200.0
    close_face_height_ratio: float = 0.10
    person_target_luma: float = 110.0
    scene_target_luma: float = 105.0
    deadband_luma: float = 10.0
    update_interval_seconds: float = 0.5
    subject_hold_seconds: float = 1.25
    filter_speed: float = 0.40
    min_step_ratio: float = 0.80
    max_step_ratio: float = 1.22
    min_change_ratio: float = 0.04
    clipped_fraction_limit: float = 0.12
    clipped_step_ratio: float = 0.82
    subject_clip_hard_fraction: float = 0.06
    subject_highlight_target_luma: float = 232.0
    darken_filter_speed: float = 0.80
    direction_hold_seconds: float = 0.45
    subject_scene_clip_soft_limit: float = 0.12
    subject_scene_clip_hard_limit: float = 0.28
    subject_scene_clip_step_ratio: float = 1.05
    multi_subject_quantile: float = 0.35
    face_meter_percentile: float = 45.0
    person_meter_percentile: float = 45.0
    scene_meter_percentile: float = 55.0
    firmware_low_light_available: bool = False
    firmware_low_light_backlight_control: str = "backlight_compensation"
    firmware_low_light_auto_control: str = "auto_exposure"
    firmware_low_light_normal_backlight_value: int = 0
    firmware_low_light_enabled_backlight_value: int = 1
    firmware_low_light_manual_exposure_value: int = 1
    firmware_low_light_auto_exposure_value: int = 0
    firmware_low_light_enable_scene_luma: float = 45.0
    firmware_low_light_disable_scene_luma: float = 170.0
    firmware_low_light_exit_exposure: int = 100
    firmware_low_light_probe_interval_seconds: float = 0.5
    firmware_low_light_min_dwell_seconds: float = 2.0
    firmware_low_light_entry_hold_seconds: float = 0.75
    exposure_response_power: float = 1.0
    control_response_offset: float = 0.0
    # Fixed indoor cameras can care about useful room/subject detail while
    # allowing windows and other background highlights to clip completely.
    ignore_scene_clipping: bool = False
    post_write_settle_seconds: float = 0.35
    face_meter_inset_ratio: float = 0.20
    # Normalized [x1, y1, x2, y2] region used by the fixed inside camera.
    # It intentionally covers the useful lower room rather than the bright
    # windows/doorway in the upper background.
    room_meter_region: tuple[float, float, float, float] = (0.05, 0.55, 0.90, 0.95)
    head_width_ratio: float = 0.62
    head_height_ratio: float = 0.38


@dataclass(slots=True)
class CameraProfile:
    role: str = ""
    preferred_backend_order: tuple[str, ...] = DEFAULT_CAMERA_BACKEND_ORDER
    preferred_resolutions: tuple[tuple[int, int], ...] = DEFAULT_CAMERA_PREFERRED_RESOLUTIONS
    preferred_fps: tuple[float, ...] = DEFAULT_CAMERA_PREFERRED_FPS
    prefer_mjpeg: bool = False
    gstreamer_mjpeg_decode: bool = False
    fps: float | None = 30.0
    forced_fps: float | None = None
    exposure: float | None = None
    backlight_compensation: float | None = None
    uvc_controls: dict[str, int | float | bool] = field(default_factory=dict)
    adaptive_exposure: AdaptiveExposureConfig = field(default_factory=AdaptiveExposureConfig)
    flip_vertical: bool = False
    flip_horizontal: bool = False


@dataclass(slots=True)
class CameraConfig(CameraProfile):
    camera_role: str = "standalone"
    profile_id: str = "default"
    profiles: dict[str, CameraProfile] = field(default_factory=dict)
    device_profiles: dict[str, str] = field(default_factory=dict)

    def resolved_profile_id(self, device_name: str | None = None) -> str:
        if device_name:
            normalized = device_name.casefold().strip()
            matches = [
                (len(pattern), profile_id)
                for pattern, profile_id in self.device_profiles.items()
                if pattern.casefold().strip() in normalized
            ]
            if matches:
                return max(matches)[1]
        return self.profile_id

    def active_profile(self, device_name: str | None = None) -> CameraProfile:
        profile_id = self.resolved_profile_id(device_name)
        if profile_id == "default":
            values = {item.name: getattr(self, item.name) for item in fields(CameraProfile)}
            values["uvc_controls"] = dict(self.uvc_controls)
            values["adaptive_exposure"] = replace(self.adaptive_exposure)
            return CameraProfile(**values)
        try:
            return self.profiles[profile_id]
        except KeyError as exc:
            raise ValueError(f"camera profile '{profile_id}' was not found") from exc

    def resolved_for_device(self, device_name: str | None = None) -> "CameraConfig":
        return replace(self, profile_id=self.resolved_profile_id(device_name))


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _convert_scalar(current: Any, raw: Any, annotation: str) -> Any:
    if is_dataclass(current):
        return _scalar_dataclass(current, _mapping(raw))
    if raw is None:
        return None
    converter = type(current) if current is not None else {
        "int | None": int, "float | None": float,
    }.get(annotation, str)
    return converter(raw)


def _scalar_dataclass(default: Any, payload: Mapping[str, Any]) -> Any:
    settings = fields(default)
    unknown = set(payload) - {item.name for item in settings}
    if unknown:
        raise ValueError(f"Unknown {type(default).__name__} settings: {', '.join(sorted(unknown))}")
    return type(default)(**{
        item.name: _convert_scalar(
            getattr(default, item.name),
            payload.get(item.name, getattr(default, item.name)),
            item.type,
        )
        for item in settings
    })


def _parse_resolutions(value: object, default: tuple[tuple[int, int], ...]):
    if not isinstance(value, (list, tuple)) or not value:
        return default
    parsed = [
        (int(item[0]), int(item[1]))
        for item in value
        if isinstance(item, (list, tuple)) and len(item) == 2
    ]
    return tuple(parsed) or default


def _parse_controls(value: object, default: dict[str, int | float | bool]):
    if not isinstance(value, Mapping):
        return dict(default)
    controls: dict[str, int | float | bool] = {}
    for raw_name, raw_value in value.items():
        name = str(raw_name).strip()
        if not name or not isinstance(raw_value, (bool, int, float)):
            continue
        controls[name] = raw_value
    return controls


def _parse_model(payload: Mapping[str, Any]) -> ModelConfig:
    values = dict(payload)
    values["yolo_task"] = str(values.get("yolo_task", DEFAULT_YOLO_TASK)).strip().lower()
    if values["yolo_task"] != "detect":
        values.setdefault("topdown_pose_model", None)
        values.setdefault("topdown_pose_engine_path", None)
    return _scalar_dataclass(ModelConfig(), values)


def _parse_profile(value: object, default: CameraProfile) -> CameraProfile:
    payload = _mapping(value)
    payload["role"] = str(payload.get("role", default.role)).strip()
    payload["preferred_backend_order"] = tuple(
        str(item).upper() for item in payload.get("preferred_backend_order", default.preferred_backend_order)
    )
    payload["preferred_resolutions"] = _parse_resolutions(
        payload.get("preferred_resolutions"), default.preferred_resolutions,
    )
    payload["preferred_fps"] = tuple(float(item) for item in payload.get("preferred_fps", default.preferred_fps))
    payload["uvc_controls"] = _parse_controls(payload.get("uvc_controls"), default.uvc_controls)
    return _scalar_dataclass(default, payload)


def _parse_camera(payload: Mapping[str, Any]) -> CameraConfig:
    default = CameraConfig()
    default_profile = _parse_profile(
        {item.name: payload[item.name] for item in fields(CameraProfile) if item.name in payload},
        CameraProfile(),
    )
    profiles = {
        str(profile_id): _parse_profile(profile, default_profile)
        for profile_id, profile in _mapping(payload.get("profiles")).items()
        if str(profile_id).strip()
    }
    device_profiles = {
        str(name).strip(): str(profile_id).strip()
        for name, profile_id in _mapping(payload.get("device_profiles")).items()
        if str(name).strip() and str(profile_id).strip()
    }
    return CameraConfig(
        camera_role=str(payload.get("camera_role", default.camera_role)),
        profile_id=str(payload.get("profile_id", default.profile_id)),
        **{item.name: getattr(default_profile, item.name) for item in fields(CameraProfile)},
        profiles=profiles,
        device_profiles=device_profiles,
    )


def load_config_payload(
    payload: dict[str, Any] | None,
    *,
    base_dir: str | Path | None = None,
) -> AppConfig:
    source = payload or {}
    config = AppConfig(
        model=_parse_model(_mapping(source.get("model"))),
        face=_scalar_dataclass(FaceConfig(), _mapping(source.get("face"))),
        camera=_parse_camera(_mapping(source.get("camera"))),
    )
    _validate(config)
    if base_dir is not None:
        _resolve_paths(config, Path(base_dir).expanduser().resolve())
    return config


def load_config(path: str | Path | None) -> AppConfig:
    if path is None:
        return load_config_payload(None)
    config_path = Path(path).expanduser().resolve()
    return load_config_payload(
        json.loads(config_path.read_text(encoding="utf-8")),
        base_dir=config_path.parent,
    )


def preferred_runtime_artifact(source_path: str, optimized_path: str | None) -> str:
    """Use a built runtime artifact when it exists, otherwise the portable source.

    This keeps one tracked config valid on both a development laptop and the
    Jetson: model preparation creates artifacts, but never mutates production
    policy or generates a second runtime config.
    """
    if optimized_path and Path(optimized_path).is_file():
        return str(Path(optimized_path))
    return str(source_path)


def available_runtime_artifact(path: str | None) -> str | None:
    """Return an optional optimized artifact only when it is actually present."""
    return path if path and Path(path).is_file() else None


def _resolve_path(value: str | None, base_dir: Path, *, preserve_alias: bool = False):
    if not value:
        return value
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    resolved = (base_dir / path).resolve()
    return value if preserve_alias and not resolved.exists() else str(resolved)


def _resolve_paths(config: AppConfig, base_dir: Path) -> None:
    config.model.yolo_model = _resolve_path(
        config.model.yolo_model,
        base_dir,
        preserve_alias=True,
    )
    config.model.yolo_engine_path = _resolve_path(
        config.model.yolo_engine_path,
        base_dir,
    )
    config.model.tracker = _resolve_path(
        config.model.tracker,
        base_dir,
        preserve_alias=True,
    )
    config.model.topdown_pose_model = _resolve_path(
        config.model.topdown_pose_model,
        base_dir,
        preserve_alias=True,
    )
    config.model.topdown_pose_engine_path = _resolve_path(
        config.model.topdown_pose_engine_path,
        base_dir,
    )
    config.model.adaface_model_path = _resolve_path(
        config.model.adaface_model_path,
        base_dir,
    )
    config.model.adaface_engine_path = _resolve_path(
        config.model.adaface_engine_path,
        base_dir,
    )


def _validate(config: AppConfig) -> None:
    model = config.model
    if model.yolo_task not in {"detect", "pose"}:
        raise ValueError("model.yolo_task must be 'detect' or 'pose'")
    if not 0.0 < model.person_confidence <= 1.0:
        raise ValueError("model.person_confidence must be in (0, 1]")
    if not 0.0 < model.detector_iou <= 1.0:
        raise ValueError("model.detector_iou must be in (0, 1]")
    if model.detector_max_side < 32:
        raise ValueError("model.detector_max_side must be >= 32")
    if len(model.topdown_pose_input) != 2 or min(model.topdown_pose_input) < 32:
        raise ValueError("model.topdown_pose_input must contain two values >= 32")
    if model.topdown_pose_cache_frames < 0:
        raise ValueError("model.topdown_pose_cache_frames must be >= 0")
    if model.yolo_task == "detect" and model.topdown_pose_model is None:
        raise ValueError("model.topdown_pose_model is required for yolo_pose_frame")
    if model.topdown_pose_model is not None and model.yolo_task != "detect":
        raise ValueError("model.topdown_pose_model requires model.yolo_task='detect'")
    face = config.face
    if face.min_face_size < 1:
        raise ValueError("face detector thresholds are invalid")
    if not 0.0 <= face.hold_threshold <= face.match_threshold <= 1.0:
        raise ValueError("face thresholds must satisfy 0 <= hold <= match <= 1")
    if face.match_margin < 0.0 or face.min_track_face_hits < 1:
        raise ValueError("face match policy is invalid")
    pose = face.enrollment_pose
    if pose.pose_stability_frames < 1 or min(
        pose.frontal_yaw_max_deg,
        pose.frontal_pitch_max_deg,
        pose.frontal_roll_max_deg,
        pose.side_yaw_min_deg,
        pose.side_pitch_max_deg,
        pose.side_roll_max_deg,
        pose.vertical_pitch_min_deg,
        pose.vertical_roll_max_deg,
        pose.depth_face_size_delta_ratio,
    ) < 0:
        raise ValueError("face.enrollment_pose thresholds are invalid")

    camera = config.camera
    if camera.profile_id != "default" and camera.profile_id not in camera.profiles:
        raise ValueError(f"camera profile '{camera.profile_id}' does not exist")
    for name, profile_id in camera.device_profiles.items():
        if profile_id != "default" and profile_id not in camera.profiles:
            raise ValueError(
                f"camera.device_profiles['{name}'] references unknown profile '{profile_id}'"
            )
    for profile in [camera.active_profile(), *camera.profiles.values()]:
        if not profile.preferred_backend_order or not profile.preferred_resolutions:
            raise ValueError("camera capture preferences must not be empty")
        if any(min(size) < 32 for size in profile.preferred_resolutions):
            raise ValueError("camera resolutions must be at least 32x32")
        if not profile.preferred_fps or min(profile.preferred_fps) <= 0:
            raise ValueError("camera FPS values must be positive")
        if profile.fps is not None and profile.fps <= 0:
            raise ValueError("camera fps must be positive")
        _validate_exposure(profile.adaptive_exposure)


def _validate_exposure(config: AdaptiveExposureConfig) -> None:
    if config.metering_mode not in {"subject_priority", "subject_hold", "scene"}:
        raise ValueError(
            "adaptive metering_mode must be 'subject_priority', 'subject_hold', or 'scene'"
        )
    if config.min_exposure < 0 or config.max_exposure < max(1, config.min_exposure):
        raise ValueError("adaptive exposure bounds are invalid")
    if not config.min_exposure <= config.initial_exposure <= config.max_exposure:
        raise ValueError("adaptive initial exposure is outside its bounds")
    if not 0 < config.filter_speed <= 1 or not 0 < config.darken_filter_speed <= 1:
        raise ValueError("adaptive filter speeds are invalid")
    if not 0 < config.min_step_ratio <= 1 <= config.max_step_ratio:
        raise ValueError("adaptive step ratios must straddle 1")
    if not 0 <= config.subject_clip_hard_fraction <= 1:
        raise ValueError("adaptive subject clip limit is invalid")
    if not 0 <= config.subject_scene_clip_soft_limit < config.subject_scene_clip_hard_limit <= 1:
        raise ValueError("adaptive scene clip limits are invalid")
    if not config.min_step_ratio <= config.subject_scene_clip_step_ratio <= config.max_step_ratio:
        raise ValueError("adaptive scene clip step is outside step bounds")
    if not 0 <= config.face_meter_inset_ratio <= 0.35:
        raise ValueError("adaptive face meter inset must be in [0, 0.35]")
    if not 0 < config.close_face_height_ratio < 1:
        raise ValueError("adaptive close face height ratio must be in (0, 1)")
    if not 0 <= config.close_face_highlight_target_luma <= 255:
        raise ValueError("adaptive close face highlight target must be in [0, 255]")
    if len(config.room_meter_region) != 4:
        raise ValueError("adaptive room meter region must contain four normalized values")
    rx1, ry1, rx2, ry2 = (float(value) for value in config.room_meter_region)
    if not (0 <= rx1 < rx2 <= 1 and 0 <= ry1 < ry2 <= 1):
        raise ValueError("adaptive room meter region must be ordered within [0, 1]")


# Production policy lives here with the shared camera/model schema so there is
# one configuration implementation.
PRODUCTION_CONFIG_VERSION = 1
PRODUCTION_SECTIONS = frozenset(
    {
        "version",
        "model",
        "face",
        "camera",
        "recognition",
        "anti_spoof",
        "engine",
        "preview",
        "enrollment",
        "face_gallery",
        "passage",
        "resources",
        "recording",
    }
)


@dataclass(frozen=True, slots=True)
class EnginePolicy:
    camera_stale_seconds: float = 0.25
    inside_detector_reject_luma: float = 36.0
    inside_detector_resume_luma: float = 44.0
    inside_detector_signal_frames: int = 3

    def __post_init__(self) -> None:
        if not 0.1 <= self.camera_stale_seconds <= 5.0:
            raise ValueError("engine.camera_stale_seconds must be between 0.1 and 5")
        if not 0 <= self.inside_detector_reject_luma < self.inside_detector_resume_luma <= 255:
            raise ValueError("engine.inside_detector_resume_luma must exceed reject_luma within [0, 255]")
        if not 1 <= self.inside_detector_signal_frames <= 30:
            raise ValueError("engine.inside_detector_signal_frames must be between 1 and 30")


@dataclass(frozen=True, slots=True)
class RecognitionPolicy:
    pose_calibration_path: str | None = None
    pose_min_keypoint_confidence: float = 0.45
    pose_min_eye_span_ratio: float = 0.025
    pose_max_nose_offset_ratio: float | None = 0.58
    pose_max_calibration_disagreement_ratio: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.pose_min_keypoint_confidence <= 1.0:
            raise ValueError("recognition pose keypoint confidence must be in (0, 1]")
        if self.pose_min_eye_span_ratio < 0.0:
            raise ValueError("recognition pose eye span ratio must be non-negative")
        for name, value in (
            ("pose_max_nose_offset_ratio", self.pose_max_nose_offset_ratio),
            (
                "pose_max_calibration_disagreement_ratio",
                self.pose_max_calibration_disagreement_ratio,
            ),
        ):
            if value is not None and value < 0.0:
                raise ValueError(f"recognition {name} must be non-negative")


@dataclass(frozen=True, slots=True)
class AntiSpoofPolicy:
    enabled: bool = False
    model_path: str | None = None
    runtime: str = "tensorrt"
    engine_path: str | None = None
    crop_scale: float = 2.7
    max_batch_size: int = 6
    live_threshold: float = 0.95
    spoof_threshold: float = 0.995

    def __post_init__(self) -> None:
        if self.runtime not in {"cpu", "tensorrt"}:
            raise ValueError("anti_spoof.runtime must be 'cpu' or 'tensorrt'")
        if self.enabled and not self.model_path:
            raise ValueError("enabled anti-spoof requires anti_spoof.model_path")
        if self.enabled and self.runtime == "tensorrt" and not self.engine_path:
            raise ValueError("MiniFAS TensorRT anti-spoof requires anti_spoof.engine_path")
        if self.crop_scale < 1.0:
            raise ValueError("anti_spoof.crop_scale must be >= 1")
        if not 1 <= self.max_batch_size <= 6:
            raise ValueError("anti_spoof.max_batch_size must be between 1 and 6")
        if not 0.5 <= self.live_threshold <= 1.0:
            raise ValueError("anti_spoof.live_threshold must be in [0.5, 1]")
        if not 0.5 <= self.spoof_threshold <= 1.0:
            raise ValueError("anti_spoof.spoof_threshold must be in [0.5, 1]")


@dataclass(frozen=True, slots=True)
class PreviewPolicy:
    fps: float = 15.0
    video_bitrate_kbps: int = 900
    max_width: int = 640
    max_height: int = 360
    bbox_smoothing_beta: float = 0.45

    def __post_init__(self) -> None:
        if not 1 <= self.fps <= 30 or not 256 <= self.video_bitrate_kbps <= 4_000:
            raise ValueError(
                "preview fps must be in [1, 30] and video_bitrate_kbps in [256, 4000]"
            )
        if not 320 <= self.max_width <= 1920 or not 180 <= self.max_height <= 1080:
            raise ValueError("preview dimensions must fit 320x180 through 1920x1080")
        if not 0.05 <= self.bbox_smoothing_beta <= 1:
            raise ValueError("preview.bbox_smoothing_beta must be in [0.05, 1]")


@dataclass(frozen=True, slots=True)
class EnrollmentPolicy:
    retry_seconds: float = 2.0

    def __post_init__(self) -> None:
        if not 0.5 <= self.retry_seconds <= 60:
            raise ValueError("enrollment.retry_seconds must be between 0.5 and 60")


@dataclass(frozen=True, slots=True)
class FaceGalleryPolicy:
    """Bounded anonymous face collection for known and unknown people alike."""

    mode: str = "off"
    min_interval_seconds: float = 0.35
    max_captures: int = 1_500
    max_captures_per_encounter: int = 5

    def __post_init__(self) -> None:
        if self.mode not in {"off", "capture"}:
            raise ValueError("face_gallery.mode must be 'off' or 'capture'")
        if not 0.25 <= self.min_interval_seconds <= 60.0:
            raise ValueError("face_gallery.min_interval_seconds must be between 0.25 and 60")
        if not 100 <= self.max_captures <= 10_000:
            raise ValueError("face_gallery.max_captures must be between 100 and 10000")
        if not 1 <= self.max_captures_per_encounter <= 8:
            raise ValueError(
                "face_gallery.max_captures_per_encounter must be between 1 and 8"
            )

    @property
    def enabled(self) -> bool:
        return self.mode == "capture"


@dataclass(frozen=True, slots=True)
class PassagePolicy:
    enabled: bool = False
    model_path: str | None = None

    def __post_init__(self) -> None:
        if self.enabled and not self.model_path:
            raise ValueError("enabled passage runtime requires passage.model_path")


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    memory_warning_mib: int = 1024
    memory_critical_mib: int = 512

    def __post_init__(self) -> None:
        if not 256 <= self.memory_warning_mib <= 4096 or not 128 <= self.memory_critical_mib <= 2048:
            raise ValueError("resource memory limits must fit warning [256, 4096] and critical [128, 2048] MiB")


@dataclass(frozen=True, slots=True)
class ProductionConfig:
    app: AppConfig
    raw: dict[str, Any]
    recognition: RecognitionPolicy
    anti_spoof: AntiSpoofPolicy
    engine: EnginePolicy
    preview: PreviewPolicy
    enrollment: EnrollmentPolicy
    face_gallery: FaceGalleryPolicy
    passage: PassagePolicy
    resources: ResourcePolicy


def _production_section(payload: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = payload.get(name) or {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def load_production_config(path: str | Path = PRODUCTION_CONFIG_PATH) -> ProductionConfig:
    config_path = Path(path).expanduser().resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Production config must be a JSON object")
    version = int(payload.get("version") or 0)
    if version != PRODUCTION_CONFIG_VERSION:
        raise ValueError(
            f"Production config version must be {PRODUCTION_CONFIG_VERSION}"
        )
    unknown = sorted(set(payload) - PRODUCTION_SECTIONS)
    if unknown:
        raise ValueError(f"Unsupported production config section(s): {', '.join(unknown)}")

    app_payload = {
        name: _production_section(payload, name)
        for name in ("model", "face", "camera")
    }
    app = load_config_payload(app_payload, base_dir=config_path.parent)
    if app.model.yolo_task != "detect":
        raise ValueError("the live engine requires a detect model")

    policies = {}
    for name, default in (
        ("engine", EnginePolicy()),
        ("recognition", RecognitionPolicy()),
        ("anti_spoof", AntiSpoofPolicy()),
        ("preview", PreviewPolicy()),
        ("enrollment", EnrollmentPolicy()),
        ("face_gallery", FaceGalleryPolicy()),
        ("passage", PassagePolicy()),
        ("resources", ResourcePolicy()),
    ):
        section = _production_section(payload, name)
        for setting in fields(default):
            if setting.name.endswith("_path") and setting.name in section:
                section[setting.name] = _optional_config_path(config_path, section[setting.name])
        policies[name] = _scalar_dataclass(default, section)
    calibration = policies["recognition"].pose_calibration_path
    if calibration is not None and not Path(calibration).is_file():
        raise ValueError(f"recognition.pose_calibration_path does not exist: {calibration}")
    return ProductionConfig(app=app, raw=payload, **policies)


def _optional_config_path(config_path: Path, value: object) -> str | None:
    raw = "" if value is None else str(value).strip()
    return None if not raw else str((config_path.parent / raw).resolve())


def main() -> int:
    import argparse
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description="Show the resolved production settings.")
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    args = parser.parse_args()
    config = load_production_config(args.config)
    print(json.dumps(asdict(config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
