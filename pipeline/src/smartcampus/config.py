from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
from pathlib import Path
from typing import Any, Mapping

from .enrollment_pose_targets import BACKEND_VERTICAL_PITCH_MIN_DEG
from .pipeline_contract import (
    CANONICAL_DETECTOR_MAX_SIDE,
    CANONICAL_DETECTOR_SOURCE,
    CANONICAL_FACE_DET_SIZE,
    CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM,
    CANONICAL_TOPDOWN_DETECT_EVERY,
    CANONICAL_TOPDOWN_POSE_CACHE_FRAMES,
    CANONICAL_TOPDOWN_POSE_INPUT,
    CANONICAL_TOPDOWN_POSE_MODEL_SOURCE,
    CANONICAL_TOPDOWN_POSE_SCHEDULE,
    CANONICAL_TRACKER_CONFIG,
    CANONICAL_YOLO_TASK,
)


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
    yolo_model: str = CANONICAL_DETECTOR_SOURCE
    yolo_task: str = CANONICAL_YOLO_TASK
    tracker: str = CANONICAL_TRACKER_CONFIG
    person_confidence: float = 0.18
    detector_iou: float = 0.78
    detector_max_side: int = CANONICAL_DETECTOR_MAX_SIDE
    track_bbox_smoothing_beta: float = 0.45
    topdown_pose_model: str | None = CANONICAL_TOPDOWN_POSE_MODEL_SOURCE
    topdown_pose_input: tuple[int, int] = CANONICAL_TOPDOWN_POSE_INPUT
    topdown_detect_every: int = CANONICAL_TOPDOWN_DETECT_EVERY
    topdown_pose_schedule: str = CANONICAL_TOPDOWN_POSE_SCHEDULE
    topdown_pose_cache_frames: int = CANONICAL_TOPDOWN_POSE_CACHE_FRAMES
    topdown_adaptive_confirm: bool = CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM
    face_backend: str = "adaface"
    face_det_size: tuple[int, int] = CANONICAL_FACE_DET_SIZE
    face_providers: tuple[str, ...] = ("CUDAExecutionProvider", "CPUExecutionProvider")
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
    min_det_score: float = 0.3
    min_blur_score: float = 3.0
    hold_threshold: float = 0.42
    match_threshold: float = 0.62
    match_margin: float = 0.08
    min_track_face_hits: int = 3
    max_face_checks_per_track: int | None = None
    face_check_interval: int = 3
    face_check_backoff_after: int = 3
    face_check_max_interval: int = 24
    enrollment_pose: EnrollmentPoseConfig = field(default_factory=EnrollmentPoseConfig)


@dataclass(slots=True)
class FaceQualityConfig:
    enabled: bool = True
    min_face_box_px: int = 42
    min_inter_eye_distance_px: float = 24.0
    max_nose_offset_ratio: float = 0.58
    max_crop_edge_touch_ratio: float = 0.08
    blur_laplacian_reject_below: float = 3.0
    blur_laplacian_good_above: float = 45.0
    mean_luma_reject_below: float = 28.0
    mean_luma_reject_above: float = 242.0
    contrast_std_reject_below: float = 12.0
    contrast_std_good_above: float = 38.0
    black_clip_ratio_reject_above: float = 0.55
    white_clip_ratio_reject_above: float = 0.45
    entropy_reject_below: float = 2.4
    entropy_good_above: float = 5.0
    min_quality_score_for_face_id: float = 0.60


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
    max_shutter_exposure: int | None = None
    immediate_subject_shutter_restore: bool = True
    metering_mode: str = "subject_priority"
    face_target_luma: float = 115.0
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
    subject_clip_soft_fraction: float = 0.015
    subject_clip_hard_fraction: float = 0.06
    subject_highlight_luma_limit: float = 244.0
    subject_highlight_target_luma: float = 232.0
    darken_filter_speed: float = 0.80
    direction_hold_seconds: float = 0.45
    head_fallback_weight: float = 0.45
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
    post_write_settle_seconds: float = 0.35
    face_meter_inset_ratio: float = 0.20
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
class CameraConfig:
    camera_role: str = "standalone"
    camera_name: str = ""
    profile_id: str = "default"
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
            return CameraProfile(
                preferred_backend_order=self.preferred_backend_order,
                preferred_resolutions=self.preferred_resolutions,
                preferred_fps=self.preferred_fps,
                prefer_mjpeg=self.prefer_mjpeg,
                gstreamer_mjpeg_decode=self.gstreamer_mjpeg_decode,
                fps=self.fps,
                forced_fps=self.forced_fps,
                exposure=self.exposure,
                backlight_compensation=self.backlight_compensation,
                uvc_controls=dict(self.uvc_controls),
                adaptive_exposure=replace(self.adaptive_exposure),
                flip_vertical=self.flip_vertical,
                flip_horizontal=self.flip_horizontal,
            )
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
    face_quality: FaceQualityConfig = field(default_factory=FaceQualityConfig)


def default_app_config() -> AppConfig:
    return AppConfig()


def default_config_payload() -> dict[str, Any]:
    return asdict(default_app_config())


def _mapping(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _convert_scalar(current: Any, raw: Any, *, name: str) -> Any:
    if raw is None:
        return None if current is None or name.endswith("_path") else current
    if current is None:
        if name in {
            "min_shutter_exposure",
            "target_shutter_exposure",
            "max_shutter_exposure",
            "max_face_checks_per_track",
        }:
            return int(raw)
        return str(raw)
    return type(current)(raw)


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def _scalar_dataclass(default: Any, payload: Mapping[str, Any]) -> Any:
    values = {
        item.name: _convert_scalar(
            getattr(default, item.name),
            payload.get(item.name, getattr(default, item.name)),
            name=item.name,
        )
        for item in fields(default)
    }
    return type(default)(**values)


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
    default = ModelConfig()
    yolo_task = str(payload.get("yolo_task", default.yolo_task)).strip().lower()
    if "topdown_pose_model" in payload:
        raw_topdown_pose_model = payload["topdown_pose_model"]
    else:
        raw_topdown_pose_model = default.topdown_pose_model if yolo_task == "detect" else None
    return ModelConfig(
        yolo_model=str(payload.get("yolo_model", default.yolo_model)),
        yolo_task=yolo_task,
        tracker=str(payload.get("tracker", default.tracker)),
        person_confidence=float(payload.get("person_confidence", default.person_confidence)),
        detector_iou=float(payload.get("detector_iou", default.detector_iou)),
        detector_max_side=int(payload.get("detector_max_side", default.detector_max_side)),
        track_bbox_smoothing_beta=float(
            payload.get("track_bbox_smoothing_beta", default.track_bbox_smoothing_beta)
        ),
        topdown_pose_model=(
            None if raw_topdown_pose_model is None else str(raw_topdown_pose_model)
        ),
        topdown_pose_input=tuple(
            int(value)
            for value in payload.get("topdown_pose_input", default.topdown_pose_input)
        ),
        topdown_detect_every=int(
            payload.get("topdown_detect_every", default.topdown_detect_every)
        ),
        topdown_pose_schedule=str(
            payload.get("topdown_pose_schedule", default.topdown_pose_schedule)
        ).strip().lower(),
        topdown_pose_cache_frames=int(
            payload.get("topdown_pose_cache_frames", default.topdown_pose_cache_frames)
        ),
        topdown_adaptive_confirm=bool(
            payload.get("topdown_adaptive_confirm", default.topdown_adaptive_confirm)
        ),
        face_backend=str(payload.get("face_backend", default.face_backend)),
        face_det_size=tuple(int(value) for value in payload.get("face_det_size", default.face_det_size)),
        face_providers=tuple(str(value) for value in payload.get("face_providers", default.face_providers)),
        adaface_model_path=(
            None
            if payload.get("adaface_model_path") is None
            else str(payload["adaface_model_path"])
        ),
        adaface_engine_path=(
            None
            if payload.get("adaface_engine_path") is None
            else str(payload["adaface_engine_path"])
        ),
    )


def _parse_face(payload: Mapping[str, Any]) -> FaceConfig:
    default = FaceConfig()
    pose = _scalar_dataclass(
        default.enrollment_pose,
        _mapping(payload.get("enrollment_pose")),
    )
    return FaceConfig(
        min_face_size=int(payload.get("min_face_size", default.min_face_size)),
        min_det_score=float(payload.get("min_det_score", default.min_det_score)),
        min_blur_score=float(payload.get("min_blur_score", default.min_blur_score)),
        hold_threshold=float(payload.get("hold_threshold", default.hold_threshold)),
        match_threshold=float(payload.get("match_threshold", default.match_threshold)),
        match_margin=float(payload.get("match_margin", default.match_margin)),
        min_track_face_hits=int(
            payload.get("min_track_face_hits", default.min_track_face_hits)
        ),
        max_face_checks_per_track=(
            None
            if payload.get("max_face_checks_per_track") is None
            else int(payload["max_face_checks_per_track"])
        ),
        face_check_interval=int(
            payload.get("face_check_interval", default.face_check_interval)
        ),
        face_check_backoff_after=int(
            payload.get(
                "face_check_backoff_after",
                default.face_check_backoff_after,
            )
        ),
        face_check_max_interval=int(
            payload.get(
                "face_check_max_interval",
                default.face_check_max_interval,
            )
        ),
        enrollment_pose=pose,
    )


def _parse_profile(value: object, default: CameraProfile) -> CameraProfile:
    payload = _mapping(value)
    return CameraProfile(
        role=str(payload.get("role", default.role)).strip(),
        preferred_backend_order=tuple(
            str(item).upper()
            for item in payload.get(
                "preferred_backend_order",
                default.preferred_backend_order,
            )
        ),
        preferred_resolutions=_parse_resolutions(
            payload.get("preferred_resolutions"),
            default.preferred_resolutions,
        ),
        preferred_fps=tuple(
            float(item)
            for item in payload.get("preferred_fps", default.preferred_fps)
        ),
        prefer_mjpeg=bool(payload.get("prefer_mjpeg", default.prefer_mjpeg)),
        gstreamer_mjpeg_decode=bool(
            payload.get("gstreamer_mjpeg_decode", default.gstreamer_mjpeg_decode)
        ),
        fps=_optional_float(payload.get("fps", default.fps)),
        forced_fps=_optional_float(payload.get("forced_fps", default.forced_fps)),
        exposure=_optional_float(payload.get("exposure", default.exposure)),
        backlight_compensation=_optional_float(
            payload.get("backlight_compensation", default.backlight_compensation)
        ),
        uvc_controls=_parse_controls(payload.get("uvc_controls"), default.uvc_controls),
        adaptive_exposure=_scalar_dataclass(
            default.adaptive_exposure,
            _mapping(payload.get("adaptive_exposure")),
        ),
        flip_vertical=bool(payload.get("flip_vertical", default.flip_vertical)),
        flip_horizontal=bool(payload.get("flip_horizontal", default.flip_horizontal)),
    )


def _parse_camera(payload: Mapping[str, Any]) -> CameraConfig:
    default = CameraConfig()
    default_profile = _parse_profile(payload, CameraProfile())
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
        camera_name=str(payload.get("camera_name", default.camera_name)),
        profile_id=str(payload.get("profile_id", default.profile_id)),
        preferred_backend_order=default_profile.preferred_backend_order,
        preferred_resolutions=default_profile.preferred_resolutions,
        preferred_fps=default_profile.preferred_fps,
        prefer_mjpeg=default_profile.prefer_mjpeg,
        gstreamer_mjpeg_decode=default_profile.gstreamer_mjpeg_decode,
        fps=default_profile.fps,
        forced_fps=default_profile.forced_fps,
        exposure=default_profile.exposure,
        backlight_compensation=default_profile.backlight_compensation,
        uvc_controls=default_profile.uvc_controls,
        adaptive_exposure=default_profile.adaptive_exposure,
        flip_vertical=default_profile.flip_vertical,
        flip_horizontal=default_profile.flip_horizontal,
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
        face=_parse_face(_mapping(source.get("face"))),
        camera=_parse_camera(_mapping(source.get("camera"))),
        face_quality=_scalar_dataclass(
            FaceQualityConfig(),
            _mapping(source.get("face_quality")),
        ),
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
    if not 0.0 < model.track_bbox_smoothing_beta <= 1.0:
        raise ValueError("model.track_bbox_smoothing_beta must be in (0, 1]")
    if len(model.topdown_pose_input) != 2 or min(model.topdown_pose_input) < 32:
        raise ValueError("model.topdown_pose_input must contain two values >= 32")
    if model.topdown_detect_every < 1:
        raise ValueError("model.topdown_detect_every must be >= 1")
    if model.topdown_pose_schedule not in {"all", "skip"}:
        raise ValueError("model.topdown_pose_schedule must be 'all' or 'skip'")
    if model.topdown_pose_cache_frames < 0:
        raise ValueError("model.topdown_pose_cache_frames must be >= 0")
    if model.topdown_pose_model is not None and model.yolo_task != "detect":
        raise ValueError("model.topdown_pose_model requires model.yolo_task='detect'")
    if model.face_backend != "adaface":
        raise ValueError("model.face_backend must be 'adaface'")
    if len(model.face_det_size) != 2 or min(model.face_det_size) < 32:
        raise ValueError("model.face_det_size must contain two values >= 32")

    face = config.face
    if face.min_face_size < 1 or not 0.0 <= face.min_det_score <= 1.0:
        raise ValueError("face detector thresholds are invalid")
    if not 0.0 <= face.hold_threshold <= face.match_threshold <= 1.0:
        raise ValueError("face thresholds must satisfy 0 <= hold <= match <= 1")
    if face.match_margin < 0.0 or face.min_track_face_hits < 1:
        raise ValueError("face match policy is invalid")
    if face.face_check_interval < 1:
        raise ValueError("face.face_check_interval must be >= 1")
    if face.face_check_backoff_after < 1:
        raise ValueError("face.face_check_backoff_after must be >= 1")
    if face.face_check_max_interval < face.face_check_interval:
        raise ValueError(
            "face.face_check_max_interval must be >= face.face_check_interval"
        )
    if (
        face.max_face_checks_per_track is not None
        and face.max_face_checks_per_track < 1
    ):
        raise ValueError("face.max_face_checks_per_track must be null or >= 1")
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

    quality = config.face_quality
    if quality.min_face_box_px < 1 or quality.min_inter_eye_distance_px < 1:
        raise ValueError("face quality geometry thresholds are invalid")
    if not 0 <= quality.mean_luma_reject_below < quality.mean_luma_reject_above <= 255:
        raise ValueError("face quality luma thresholds are invalid")
    if not 0 <= quality.min_quality_score_for_face_id <= 1:
        raise ValueError("face quality score threshold must be in [0, 1]")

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
    if not 0 < config.filter_speed <= config.darken_filter_speed <= 1:
        raise ValueError("adaptive filter speeds are invalid")
    if not 0 < config.min_step_ratio <= 1 <= config.max_step_ratio:
        raise ValueError("adaptive step ratios must straddle 1")
    if not 0 <= config.subject_clip_soft_fraction < config.subject_clip_hard_fraction <= 1:
        raise ValueError("adaptive subject clip limits are invalid")
    if not 0 <= config.subject_scene_clip_soft_limit < config.subject_scene_clip_hard_limit <= 1:
        raise ValueError("adaptive scene clip limits are invalid")
    if not config.min_step_ratio <= config.subject_scene_clip_step_ratio <= config.max_step_ratio:
        raise ValueError("adaptive scene clip step is outside step bounds")
    if not 0 <= config.face_meter_inset_ratio <= 0.35:
        raise ValueError("adaptive face meter inset must be in [0, 0.35]")
