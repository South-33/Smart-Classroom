from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path


DEFAULT_CAMERA_BACKEND_ORDER: tuple[str, ...] = ("MSMF", "DEFAULT", "DSHOW")
DEFAULT_CAMERA_PREFERRED_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (1280, 720),
    (960, 540),
    (640, 480),
)
DEFAULT_CAMERA_PREFERRED_FPS: tuple[float, ...] = (30.0, 25.0, 20.0, 15.0)


@dataclass(slots=True)
class ModelConfig:
    preset_id: str = "yolo26s-bytetrack-adaface-efficient"
    preset_label: str = "YOLO26s + ByteTrack + AdaFace Efficient"
    yolo_model: str = "yolo26s.pt"
    tracker: str = "configs/bytetrack_live.yaml"
    person_confidence: float = 0.1
    detector_iou: float = 0.7
    detector_max_side: int = 800
    track_bbox_smoothing_beta: float = 0.45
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
    passage_direction: str = "auto"
    passage_min_track_frames: int = 8
    passage_lost_frames: int = 8
    passage_edge_margin: float = 0.08
    passage_near_area_fraction: float = 0.08
    passage_min_final_area_fraction: float = 0.10
    passage_growth_ratio: float = 1.7
    passage_reversal_tolerance: float = 0.75
    passage_min_progress_ratio: float = 0.08
    passage_min_secondary_progress_ratio: float = 0.08
    passage_stable_window_fraction: float = 0.25
    entry_shadow_enabled: bool = False
    entry_classifier_model_path: str | None = None
    entry_scene_path: str | None = None
    entry_classifier_interval_frames: int = 5
    entry_probability_threshold: float = 0.5
    entry_min_visible_tail_ratio: float = 0.2
    entry_min_peak_area_fraction: float = 0.04
    entry_provisional_settlement_ms: float = 10_000.0
    motion_classifier_enabled: bool = True
    outside_motion_model_path: str | None = "data/models/doorway_motion_outside_v1.onnx"
    inside_motion_model_path: str | None = "data/models/doorway_motion_inside_v1.onnx"
    motion_scene_path: str | None = "configs/doorway_scene.json"
    motion_classifier_interval_frames: int = 3
    motion_handoff_window_ms: float = 8_000.0


@dataclass(slots=True)
class FaceConfig:
    min_face_size: int = 50
    min_det_score: float = 0.3
    min_blur_score: float = 3.0
    hold_threshold: float = 0.42
    match_threshold: float = 0.62
    match_margin: float = 0.08
    use_enrollment_memory: bool = True
    min_track_face_hits: int = 3
    max_face_checks_per_track: int | None = None
    face_check_interval: int = 3
    enrollment_pose: "EnrollmentPoseConfig" = field(default_factory=lambda: EnrollmentPoseConfig())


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
    min_quality_score_for_liveness: float = 0.45
    min_quality_score_for_face_id: float = 0.60
    allow_liveness_when_face_id_borderline: bool = False


@dataclass(slots=True)
class GuestMemoryConfig:
    enabled: bool = False
    retention_minutes: float = 60.0
    min_sample_usefulness: float = 0.65
    stable_sample_usefulness: float = 0.72
    assign_threshold: float = 0.54
    update_threshold: float = 0.58
    match_margin: float = 0.08
    duplicate_similarity: float = 0.985
    outlier_similarity: float = 0.84
    max_samples_per_profile: int = 10
    usable_min_samples: int = 3
    usable_strength: float = 60.0
    stable_strength: float = 80.0
    student_guard_margin: float = 0.03
    recheck_interval_frames: int = 30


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
    face_target_luma: float = 115.0
    person_target_luma: float = 110.0
    scene_target_luma: float = 105.0
    scene_max_exposure: int | None = None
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
    post_write_settle_seconds: float = 0.35
    face_meter_inset_ratio: float = 0.20
    head_width_ratio: float = 0.62
    head_height_ratio: float = 0.38


@dataclass(slots=True)
class CameraProfile:
    doorway_role: str = ""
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
    low_light_denoise_enabled: bool = False
    low_light_denoise_strategy: str = "temporal_iir"
    low_light_denoise_iir_alpha: float = 0.4
    low_light_denoise_trigger_on: float = 2.0
    low_light_denoise_trigger_off: float = 1.0
    low_light_denoise_ema_alpha: float = 0.2
    low_light_denoise_dark_luma_threshold: int = 45
    low_light_denoise_kernel_size: int = 7
    low_light_denoise_processing_size: tuple[int, int] = (320, 180)
    low_light_denoise_metric_interval: int = 1
    low_light_denoise_use_gpu: bool = False


@dataclass(slots=True)
class CameraConfig:
    # --- Identity / deployment metadata ---
    room_id: str = ""
    camera_role: str = "standalone"
    camera_name: str = ""
    calibration_profile: str = ""
    profile_id: str = "default"

    # --- Capture / format negotiation ---
    # Backends are tried in order; the first opened backend wins.
    preferred_backend_order: tuple[str, ...] = DEFAULT_CAMERA_BACKEND_ORDER
    # Resolutions tried in order; first one the driver actually delivers wins.
    # Override in config to lock a specific resolution or add custom modes.
    preferred_resolutions: tuple[tuple[int, int], ...] = DEFAULT_CAMERA_PREFERRED_RESOLUTIONS
    # FPS values tried in order for live cameras. Use forced_fps to skip
    # negotiation and lock a known-good value (for RTSP/IP streams, etc.).
    preferred_fps: tuple[float, ...] = DEFAULT_CAMERA_PREFERRED_FPS
    # Request MJPEG fourcc before setting resolution.
    # Keep this off for the generic default path; enable it only for known-good
    # devices (for example the tuned 16MP USB profile) that need MJPG to reach
    # their intended mode.
    prefer_mjpeg: bool = False
    # On Linux, route MJPEG capture through a bounded GStreamer appsink. This
    # pipelines USB intake and JPEG decode instead of blocking OpenCV's V4L2
    # read path. Enable only on a measured device profile.
    gstreamer_mjpeg_decode: bool = False
    # Optional UVC controls reapplied whenever OpenCV or DirectShow opens a
    # native camera. Cheap UVC cameras often reset these between applications.
    fps: float | None = 30.0
    # Force a specific FPS value instead of auto-measuring from the live stream.
    # Useful when the camera is an IP stream or when the burst measurement is
    # unreliable (e.g. a camera with a very slow startup handshake).
    # None = measure actual FPS automatically for live sources.
    forced_fps: float | None = None
    exposure: float | None = None
    backlight_compensation: float | None = None
    uvc_controls: dict[str, int | float | bool] = field(default_factory=dict)
    adaptive_exposure: AdaptiveExposureConfig = field(default_factory=AdaptiveExposureConfig)
    # Flip native camera frames vertically after read(); useful when the module
    # is mounted upside down in the terminal enclosure.
    flip_vertical: bool = False
    # Mirror native camera frames horizontally after read(); useful for laptop
    # or integrated webcams used for operator-facing preview/enrollment.
    flip_horizontal: bool = False
    # Optional low-light RGB speckle reducer. Defaults off globally; known noisy
    # camera profiles can opt in without affecting integrated/virtual cameras.
    low_light_denoise_enabled: bool = False
    low_light_denoise_strategy: str = "temporal_iir"
    low_light_denoise_iir_alpha: float = 0.4
    low_light_denoise_trigger_on: float = 2.0
    low_light_denoise_trigger_off: float = 1.0
    low_light_denoise_ema_alpha: float = 0.2
    low_light_denoise_dark_luma_threshold: int = 45
    low_light_denoise_kernel_size: int = 7
    low_light_denoise_processing_size: tuple[int, int] = (320, 180)
    low_light_denoise_metric_interval: int = 1
    low_light_denoise_use_gpu: bool = False
    # Optional named capture profiles. The active profile is selected by
    # profile_id and fully replaces the capture preferences above.
    profiles: dict[str, CameraProfile] = field(default_factory=dict)
    # Optional name-pattern overrides for native cameras. The first longest
    # case-insensitive substring match wins; unmatched devices fall back to
    # profile_id/default capture settings.
    device_profiles: dict[str, str] = field(default_factory=dict)

    def resolved_profile_id(self, device_name: str | None = None) -> str:
        if device_name:
            normalized_name = device_name.casefold().strip()
            matched_profile_id: str | None = None
            matched_length = -1
            for pattern, profile_id in self.device_profiles.items():
                normalized_pattern = str(pattern).casefold().strip()
                if not normalized_pattern or normalized_pattern not in normalized_name:
                    continue
                if len(normalized_pattern) > matched_length:
                    matched_profile_id = str(profile_id)
                    matched_length = len(normalized_pattern)
            if matched_profile_id:
                return matched_profile_id
        return self.profile_id

    def active_profile(self, device_name: str | None = None) -> CameraProfile:
        resolved_profile_id = self.resolved_profile_id(device_name)
        if resolved_profile_id == "default":
            return CameraProfile(
                doorway_role="",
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
                low_light_denoise_enabled=self.low_light_denoise_enabled,
                low_light_denoise_strategy=self.low_light_denoise_strategy,
                low_light_denoise_iir_alpha=self.low_light_denoise_iir_alpha,
                low_light_denoise_trigger_on=self.low_light_denoise_trigger_on,
                low_light_denoise_trigger_off=self.low_light_denoise_trigger_off,
                low_light_denoise_ema_alpha=self.low_light_denoise_ema_alpha,
                low_light_denoise_dark_luma_threshold=self.low_light_denoise_dark_luma_threshold,
                low_light_denoise_kernel_size=self.low_light_denoise_kernel_size,
                low_light_denoise_processing_size=self.low_light_denoise_processing_size,
                low_light_denoise_metric_interval=self.low_light_denoise_metric_interval,
                low_light_denoise_use_gpu=self.low_light_denoise_use_gpu,
            )
        profile = self.profiles.get(resolved_profile_id)
        if profile is None:
            raise ValueError(f"camera.profile_id '{resolved_profile_id}' was not found in camera.profiles")
        return profile

    def resolved_for_device(self, device_name: str | None = None) -> "CameraConfig":
        return replace(self, profile_id=self.resolved_profile_id(device_name))


@dataclass(slots=True)
class LivenessConfig:
    """Presentation Attack Detection (liveness) settings.

    The anti-spoof model is model-agnostic: set antispoof_model_path to any
    ONNX file whose input is (1,3,H,W) float32 RGB and output is (1,2) scores.
    Default (when antispoof_model_path is None) auto-downloads FaceNox
    MiniFASNetV2-SE float ONNX (`best_model.onnx`).
    For MobileNetV3 (better cross-domain): run tools/export_antispoof_mn3.py
    and point antispoof_model_path at the exported ONNX.

    NOTE: adapter-specific preprocessing overrides these generic defaults for
    known model families. FaceNox uses `/255` only; MN3 uses CelebA-Spoof
    mean/std; GenericAdapter reads the values below.
    """
    enabled: bool = True
    # Passive CNN PAD is benchmark/telemetry-only by default. The local RGB
    # model is too unreliable to run in the live doorway path unless enabled
    # deliberately for evaluation.
    antispoof_enabled: bool = False
    antispoof_model_path: str | None = None  # None = auto-download default model
    antispoof_input_size: int = 128
    # GenericAdapter normalization: (pixel/255 - mean) / std applied per-channel
    # in RGB order. FaceNoxAdapter ignores these and uses /255 only.
    antispoof_mean: tuple[float, float, float] = (0.5931, 0.4690, 0.4229)
    antispoof_std:  tuple[float, float, float] = (0.2471, 0.2214, 0.2157)
    # GenericAdapter live-class index (0 or 1). Known adapters override this.
    # FaceNox and MN3 both use index 0 = real/live.
    antispoof_live_index: int = 0
    antispoof_threshold: float = 0.55      # live-score >= this → passes
    # The current live product treats PAD as advisory by default because the
    # model is too noisy to be the authority for identity matching.
    antispoof_blocks_identity: bool = False
    # Scores below this are confirmed spoof; scores between this value and
    # antispoof_threshold are uncertain/deferred, not accepted as live.
    antispoof_defer_enabled: bool = True
    antispoof_defer_threshold: float = 0.10
    antispoof_bbox_expand: float = 1.5     # wide context crop multiplier
    antispoof_smoothing_window: int = 5    # median-vote over N frames
    antispoof_providers: tuple[str, ...] = ("CPUExecutionProvider",)
    # Debug mode: save per-frame crops + log raw ONNX output vectors.
    # Enable via config JSON { "liveness": { "antispoof_debug": true } }
    # or environment variable ANTISPOOF_DEBUG=1.
    # Crops are saved to output/antispoof_debug/. Disable for production.
    antispoof_debug: bool = False
    # Embedding variance gate
    variance_enabled: bool = True
    variance_window: int = 10          # rolling window size (frames)
    variance_min_samples: int = 5      # frames needed before gating
    variance_spoof_threshold: float = 0.003  # mean pairwise dissimilarity; below = static/spoof


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig
    doorway: DoorwayConfig
    face: FaceConfig
    camera: CameraConfig
    face_quality: FaceQualityConfig = field(default_factory=FaceQualityConfig)
    guest_memory: GuestMemoryConfig = field(default_factory=GuestMemoryConfig)
    liveness: LivenessConfig = field(default_factory=LivenessConfig)


def default_app_config() -> AppConfig:
    return AppConfig(
        model=ModelConfig(),
        doorway=DoorwayConfig(),
        face=FaceConfig(),
        face_quality=FaceQualityConfig(),
        guest_memory=GuestMemoryConfig(),
        camera=CameraConfig(),
        liveness=LivenessConfig(),
    )


def default_config_payload() -> dict:
    return asdict(default_app_config())


def _parse_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _parse_resolution_list(
    value: object,
    default: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, (list, tuple)) or not value:
        return default
    parsed: list[tuple[int, int]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        parsed.append((int(item[0]), int(item[1])))
    return tuple(parsed) or default


def _parse_float_tuple(
    value: object,
    default: tuple[float, ...],
) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        return default
    parsed = tuple(float(item) for item in value)
    return parsed or default


def _parse_str_tuple(
    value: object,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        return default
    parsed = tuple(str(item).strip().upper() for item in value if str(item).strip())
    return parsed or default


def _parse_uvc_controls(value: object, default: dict[str, int | float | bool]) -> dict[str, int | float | bool]:
    if not isinstance(value, dict):
        return dict(default)
    parsed: dict[str, int | float | bool] = {}
    for key, raw in value.items():
        control_name = str(key).strip()
        if not control_name or raw is None:
            continue
        if isinstance(raw, bool):
            parsed[control_name] = raw
            continue
        if isinstance(raw, int):
            parsed[control_name] = raw
            continue
        if isinstance(raw, float):
            parsed[control_name] = raw
            continue
        parsed_value = raw
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                continue
            try:
                parsed_value = float(text) if "." in text else int(text)
            except ValueError:
                continue
        if isinstance(parsed_value, (int, float)) and not isinstance(parsed_value, bool):
            parsed[control_name] = parsed_value
    return parsed


def _parse_adaptive_exposure(
    value: object,
    default: AdaptiveExposureConfig,
) -> AdaptiveExposureConfig:
    if not isinstance(value, dict):
        return replace(default)
    return AdaptiveExposureConfig(
        available=bool(value.get("available", default.available)),
        enabled=bool(value.get("enabled", default.enabled)),
        control_name=str(value.get("control_name", default.control_name)),
        initial_exposure=int(value.get("initial_exposure", default.initial_exposure)),
        min_exposure=int(value.get("min_exposure", default.min_exposure)),
        max_exposure=int(value.get("max_exposure", default.max_exposure)),
        shutter_control_name=str(value.get("shutter_control_name", default.shutter_control_name)),
        min_shutter_exposure=None if value.get("min_shutter_exposure") is None else int(value["min_shutter_exposure"]),
        target_shutter_exposure=None if value.get("target_shutter_exposure") is None else int(value["target_shutter_exposure"]),
        max_shutter_exposure=None if value.get("max_shutter_exposure") is None else int(value["max_shutter_exposure"]),
        immediate_subject_shutter_restore=bool(
            value.get(
                "immediate_subject_shutter_restore",
                default.immediate_subject_shutter_restore,
            )
        ),
        face_target_luma=float(value.get("face_target_luma", default.face_target_luma)),
        person_target_luma=float(value.get("person_target_luma", default.person_target_luma)),
        scene_target_luma=float(value.get("scene_target_luma", default.scene_target_luma)),
        scene_max_exposure=(
            default.scene_max_exposure
            if value.get("scene_max_exposure") is None
            else int(value["scene_max_exposure"])
        ),
        deadband_luma=float(value.get("deadband_luma", default.deadband_luma)),
        update_interval_seconds=float(
            value.get("update_interval_seconds", default.update_interval_seconds)
        ),
        subject_hold_seconds=float(value.get("subject_hold_seconds", default.subject_hold_seconds)),
        filter_speed=float(value.get("filter_speed", default.filter_speed)),
        min_step_ratio=float(value.get("min_step_ratio", default.min_step_ratio)),
        max_step_ratio=float(value.get("max_step_ratio", default.max_step_ratio)),
        min_change_ratio=float(value.get("min_change_ratio", default.min_change_ratio)),
        clipped_fraction_limit=float(
            value.get("clipped_fraction_limit", default.clipped_fraction_limit)
        ),
        clipped_step_ratio=float(value.get("clipped_step_ratio", default.clipped_step_ratio)),
        subject_clip_soft_fraction=float(
            value.get("subject_clip_soft_fraction", default.subject_clip_soft_fraction)
        ),
        subject_clip_hard_fraction=float(
            value.get("subject_clip_hard_fraction", default.subject_clip_hard_fraction)
        ),
        subject_highlight_luma_limit=float(
            value.get("subject_highlight_luma_limit", default.subject_highlight_luma_limit)
        ),
        subject_highlight_target_luma=float(
            value.get("subject_highlight_target_luma", default.subject_highlight_target_luma)
        ),
        darken_filter_speed=float(
            value.get("darken_filter_speed", default.darken_filter_speed)
        ),
        direction_hold_seconds=float(
            value.get("direction_hold_seconds", default.direction_hold_seconds)
        ),
        head_fallback_weight=float(
            value.get("head_fallback_weight", default.head_fallback_weight)
        ),
        subject_scene_clip_soft_limit=float(
            value.get("subject_scene_clip_soft_limit", default.subject_scene_clip_soft_limit)
        ),
        subject_scene_clip_hard_limit=float(
            value.get("subject_scene_clip_hard_limit", default.subject_scene_clip_hard_limit)
        ),
        subject_scene_clip_step_ratio=float(
            value.get("subject_scene_clip_step_ratio", default.subject_scene_clip_step_ratio)
        ),
        multi_subject_quantile=float(
            value.get("multi_subject_quantile", default.multi_subject_quantile)
        ),
        face_meter_percentile=float(
            value.get("face_meter_percentile", default.face_meter_percentile)
        ),
        person_meter_percentile=float(
            value.get("person_meter_percentile", default.person_meter_percentile)
        ),
        scene_meter_percentile=float(
            value.get("scene_meter_percentile", default.scene_meter_percentile)
        ),
        firmware_low_light_available=bool(
            value.get("firmware_low_light_available", default.firmware_low_light_available)
        ),
        firmware_low_light_backlight_control=str(
            value.get(
                "firmware_low_light_backlight_control",
                default.firmware_low_light_backlight_control,
            )
        ),
        firmware_low_light_auto_control=str(
            value.get("firmware_low_light_auto_control", default.firmware_low_light_auto_control)
        ),
        firmware_low_light_normal_backlight_value=int(
            value.get(
                "firmware_low_light_normal_backlight_value",
                default.firmware_low_light_normal_backlight_value,
            )
        ),
        firmware_low_light_enabled_backlight_value=int(
            value.get(
                "firmware_low_light_enabled_backlight_value",
                default.firmware_low_light_enabled_backlight_value,
            )
        ),
        firmware_low_light_manual_exposure_value=int(
            value.get(
                "firmware_low_light_manual_exposure_value",
                default.firmware_low_light_manual_exposure_value,
            )
        ),
        firmware_low_light_auto_exposure_value=int(
            value.get(
                "firmware_low_light_auto_exposure_value",
                default.firmware_low_light_auto_exposure_value,
            )
        ),
        firmware_low_light_enable_scene_luma=float(
            value.get(
                "firmware_low_light_enable_scene_luma",
                default.firmware_low_light_enable_scene_luma,
            )
        ),
        firmware_low_light_disable_scene_luma=float(
            value.get(
                "firmware_low_light_disable_scene_luma",
                default.firmware_low_light_disable_scene_luma,
            )
        ),
        firmware_low_light_exit_exposure=int(
            value.get(
                "firmware_low_light_exit_exposure",
                default.firmware_low_light_exit_exposure,
            )
        ),
        firmware_low_light_probe_interval_seconds=float(
            value.get(
                "firmware_low_light_probe_interval_seconds",
                default.firmware_low_light_probe_interval_seconds,
            )
        ),
        firmware_low_light_min_dwell_seconds=float(
            value.get(
                "firmware_low_light_min_dwell_seconds",
                default.firmware_low_light_min_dwell_seconds,
            )
        ),
        firmware_low_light_entry_hold_seconds=float(
            value.get(
                "firmware_low_light_entry_hold_seconds",
                default.firmware_low_light_entry_hold_seconds,
            )
        ),
        exposure_response_power=float(
            value.get("exposure_response_power", default.exposure_response_power)
        ),
        post_write_settle_seconds=float(
            value.get("post_write_settle_seconds", default.post_write_settle_seconds)
        ),
        face_meter_inset_ratio=float(
            value.get("face_meter_inset_ratio", default.face_meter_inset_ratio)
        ),
        head_width_ratio=float(value.get("head_width_ratio", default.head_width_ratio)),
        head_height_ratio=float(value.get("head_height_ratio", default.head_height_ratio)),
    )


def _parse_camera_profile(
    value: object,
    default: CameraProfile,
) -> CameraProfile:
    if not isinstance(value, dict):
        return default
    return CameraProfile(
        doorway_role=str(value.get("doorway_role", default.doorway_role)).strip(),
        preferred_backend_order=_parse_str_tuple(
            value.get("preferred_backend_order"),
            default.preferred_backend_order,
        ),
        preferred_resolutions=_parse_resolution_list(
            value.get("preferred_resolutions"),
            default.preferred_resolutions,
        ),
        preferred_fps=_parse_float_tuple(
            value.get("preferred_fps"),
            default.preferred_fps,
        ),
        prefer_mjpeg=bool(value.get("prefer_mjpeg", default.prefer_mjpeg)),
        gstreamer_mjpeg_decode=bool(
            value.get("gstreamer_mjpeg_decode", default.gstreamer_mjpeg_decode)
        ),
        fps=default.fps if "fps" not in value else (float(value["fps"]) if value["fps"] is not None else None),
        forced_fps=default.forced_fps if "forced_fps" not in value else (
            float(value["forced_fps"]) if value["forced_fps"] is not None else None
        ),
        exposure=default.exposure if "exposure" not in value else (
            float(value["exposure"]) if value["exposure"] is not None else None
        ),
        backlight_compensation=default.backlight_compensation if "backlight_compensation" not in value else (
            float(value["backlight_compensation"]) if value["backlight_compensation"] is not None else None
        ),
        uvc_controls=_parse_uvc_controls(value.get("uvc_controls"), default.uvc_controls),
        adaptive_exposure=_parse_adaptive_exposure(
            value.get("adaptive_exposure"), default.adaptive_exposure
        ),
        flip_vertical=default.flip_vertical if "flip_vertical" not in value else bool(value["flip_vertical"]),
        flip_horizontal=default.flip_horizontal if "flip_horizontal" not in value else bool(value["flip_horizontal"]),
        low_light_denoise_enabled=(
            default.low_light_denoise_enabled
            if "low_light_denoise_enabled" not in value
            else bool(value["low_light_denoise_enabled"])
        ),
        low_light_denoise_strategy=(
            default.low_light_denoise_strategy
            if "low_light_denoise_strategy" not in value
            else str(value["low_light_denoise_strategy"])
        ),
        low_light_denoise_iir_alpha=(
            default.low_light_denoise_iir_alpha
            if "low_light_denoise_iir_alpha" not in value
            else float(value["low_light_denoise_iir_alpha"])
        ),
        low_light_denoise_trigger_on=(
            default.low_light_denoise_trigger_on
            if "low_light_denoise_trigger_on" not in value
            else float(value["low_light_denoise_trigger_on"])
        ),
        low_light_denoise_trigger_off=(
            default.low_light_denoise_trigger_off
            if "low_light_denoise_trigger_off" not in value
            else float(value["low_light_denoise_trigger_off"])
        ),
        low_light_denoise_ema_alpha=(
            default.low_light_denoise_ema_alpha
            if "low_light_denoise_ema_alpha" not in value
            else float(value["low_light_denoise_ema_alpha"])
        ),
        low_light_denoise_dark_luma_threshold=(
            default.low_light_denoise_dark_luma_threshold
            if "low_light_denoise_dark_luma_threshold" not in value
            else int(value["low_light_denoise_dark_luma_threshold"])
        ),
        low_light_denoise_kernel_size=(
            default.low_light_denoise_kernel_size
            if "low_light_denoise_kernel_size" not in value
            else int(value["low_light_denoise_kernel_size"])
        ),
        low_light_denoise_processing_size=_parse_resolution_list(
            [value["low_light_denoise_processing_size"]]
            if "low_light_denoise_processing_size" in value
            else None,
            (default.low_light_denoise_processing_size,),
        )[0],
        low_light_denoise_metric_interval=(
            default.low_light_denoise_metric_interval
            if "low_light_denoise_metric_interval" not in value
            else max(1, int(value["low_light_denoise_metric_interval"]))
        ),
        low_light_denoise_use_gpu=(
            default.low_light_denoise_use_gpu
            if "low_light_denoise_use_gpu" not in value
            else bool(value["low_light_denoise_use_gpu"])
        ),
    )


def _validate_config(config: AppConfig) -> AppConfig:
    if config.doorway.axis not in {"x", "y"}:
        raise ValueError("doorway.axis must be 'x' or 'y'")
    if not 0.0 < config.doorway.outside_max < config.doorway.inside_min < 1.0:
        raise ValueError("doorway boundaries must satisfy 0 < outside_max < inside_min < 1")
    if config.doorway.stable_frames < 1:
        raise ValueError("doorway.stable_frames must be >= 1")
    if config.doorway.passage_direction not in {"auto", "entry", "exit"}:
        raise ValueError("doorway.passage_direction must be 'auto', 'entry', or 'exit'")
    if config.doorway.passage_min_track_frames < 1:
        raise ValueError("doorway.passage_min_track_frames must be >= 1")
    if config.doorway.passage_lost_frames < 1:
        raise ValueError("doorway.passage_lost_frames must be >= 1")
    if not 0.0 <= config.doorway.passage_edge_margin < 0.5:
        raise ValueError("doorway.passage_edge_margin must be between 0 and 0.5")
    if config.doorway.passage_near_area_fraction <= 0.0:
        raise ValueError("doorway.passage_near_area_fraction must be > 0")
    if config.doorway.passage_min_final_area_fraction <= 0.0:
        raise ValueError("doorway.passage_min_final_area_fraction must be > 0")
    if config.doorway.passage_growth_ratio <= 1.0:
        raise ValueError("doorway.passage_growth_ratio must be > 1")
    if not 0.0 <= config.doorway.passage_reversal_tolerance <= 1.0:
        raise ValueError("doorway.passage_reversal_tolerance must be between 0 and 1")
    if config.doorway.passage_min_progress_ratio < 0.0:
        raise ValueError("doorway.passage_min_progress_ratio must be >= 0")
    if config.doorway.passage_min_secondary_progress_ratio < 0.0:
        raise ValueError("doorway.passage_min_secondary_progress_ratio must be >= 0")
    if not 0.0 < config.doorway.passage_stable_window_fraction <= 1.0:
        raise ValueError("doorway.passage_stable_window_fraction must be in (0, 1]")
    if not 0.0 < config.model.person_confidence <= 1.0:
        raise ValueError("model.person_confidence must be between 0 and 1")
    if not 0.0 < config.model.detector_iou <= 1.0:
        raise ValueError("model.detector_iou must be between 0 and 1")
    if config.model.detector_max_side < 32:
        raise ValueError("model.detector_max_side must be >= 32")
    if not 0.0 < config.model.track_bbox_smoothing_beta <= 1.0:
        raise ValueError("model track_bbox_smoothing_beta must be in (0, 1]")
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
    fq = config.face_quality
    if fq.min_face_box_px < 1:
        raise ValueError("face_quality.min_face_box_px must be >= 1")
    if fq.min_inter_eye_distance_px < 1.0:
        raise ValueError("face_quality.min_inter_eye_distance_px must be >= 1")
    if fq.max_nose_offset_ratio <= 0.0:
        raise ValueError("face_quality.max_nose_offset_ratio must be > 0")
    if not 0.0 <= fq.max_crop_edge_touch_ratio <= 1.0:
        raise ValueError("face_quality.max_crop_edge_touch_ratio must be between 0 and 1")
    if fq.blur_laplacian_reject_below < 0.0 or fq.blur_laplacian_good_above < fq.blur_laplacian_reject_below:
        raise ValueError("face_quality blur thresholds must satisfy 0 <= reject <= good")
    if not 0.0 <= fq.mean_luma_reject_below <= 255.0:
        raise ValueError("face_quality.mean_luma_reject_below must be between 0 and 255")
    if not 0.0 <= fq.mean_luma_reject_above <= 255.0:
        raise ValueError("face_quality.mean_luma_reject_above must be between 0 and 255")
    if fq.mean_luma_reject_below >= fq.mean_luma_reject_above:
        raise ValueError("face_quality luma thresholds must satisfy low < high")
    if fq.contrast_std_reject_below < 0.0 or fq.contrast_std_good_above < fq.contrast_std_reject_below:
        raise ValueError("face_quality contrast thresholds must satisfy 0 <= reject <= good")
    if not 0.0 <= fq.black_clip_ratio_reject_above <= 1.0:
        raise ValueError("face_quality.black_clip_ratio_reject_above must be between 0 and 1")
    if not 0.0 <= fq.white_clip_ratio_reject_above <= 1.0:
        raise ValueError("face_quality.white_clip_ratio_reject_above must be between 0 and 1")
    if fq.entropy_reject_below < 0.0 or fq.entropy_good_above < fq.entropy_reject_below:
        raise ValueError("face_quality entropy thresholds must satisfy 0 <= reject <= good")
    if not 0.0 <= fq.min_quality_score_for_liveness <= 1.0:
        raise ValueError("face_quality.min_quality_score_for_liveness must be between 0 and 1")
    if not 0.0 <= fq.min_quality_score_for_face_id <= 1.0:
        raise ValueError("face_quality.min_quality_score_for_face_id must be between 0 and 1")
    gm = config.guest_memory
    if gm.retention_minutes < 0.0:
        raise ValueError("guest_memory.retention_minutes must be >= 0")
    if not 0.0 <= gm.min_sample_usefulness <= 1.0:
        raise ValueError("guest_memory.min_sample_usefulness must be between 0 and 1")
    if not 0.0 <= gm.stable_sample_usefulness <= 1.0:
        raise ValueError("guest_memory.stable_sample_usefulness must be between 0 and 1")
    if not 0.0 <= gm.assign_threshold <= 1.0:
        raise ValueError("guest_memory.assign_threshold must be between 0 and 1")
    if not 0.0 <= gm.update_threshold <= 1.0:
        raise ValueError("guest_memory.update_threshold must be between 0 and 1")
    if gm.update_threshold < gm.assign_threshold:
        raise ValueError("guest_memory.update_threshold must be >= assign_threshold")
    if gm.match_margin < 0.0:
        raise ValueError("guest_memory.match_margin must be >= 0")
    if not 0.0 <= gm.duplicate_similarity <= 1.0:
        raise ValueError("guest_memory.duplicate_similarity must be between 0 and 1")
    if not 0.0 <= gm.outlier_similarity <= 1.0:
        raise ValueError("guest_memory.outlier_similarity must be between 0 and 1")
    if gm.max_samples_per_profile < 1:
        raise ValueError("guest_memory.max_samples_per_profile must be >= 1")
    if gm.usable_min_samples < 1:
        raise ValueError("guest_memory.usable_min_samples must be >= 1")
    if not 0.0 <= gm.usable_strength <= 100.0:
        raise ValueError("guest_memory.usable_strength must be between 0 and 100")
    if not 0.0 <= gm.stable_strength <= 100.0:
        raise ValueError("guest_memory.stable_strength must be between 0 and 100")
    if gm.stable_strength < gm.usable_strength:
        raise ValueError("guest_memory.stable_strength must be >= usable_strength")
    if gm.student_guard_margin < 0.0:
        raise ValueError("guest_memory.student_guard_margin must be >= 0")
    if gm.recheck_interval_frames < 1:
        raise ValueError("guest_memory.recheck_interval_frames must be >= 1")
    doorway = config.doorway
    if doorway.entry_classifier_interval_frames < 1:
        raise ValueError("doorway.entry_classifier_interval_frames must be >= 1")
    if not 0.0 <= doorway.entry_probability_threshold <= 1.0:
        raise ValueError("doorway.entry_probability_threshold must be between 0 and 1")
    if not 0.0 <= doorway.entry_min_visible_tail_ratio <= 1.0:
        raise ValueError("doorway.entry_min_visible_tail_ratio must be between 0 and 1")
    if not 0.0 <= doorway.entry_min_peak_area_fraction <= 1.0:
        raise ValueError("doorway.entry_min_peak_area_fraction must be between 0 and 1")
    if doorway.entry_provisional_settlement_ms < 0.0:
        raise ValueError("doorway.entry_provisional_settlement_ms must be >= 0")
    if doorway.entry_shadow_enabled and (
        not doorway.entry_classifier_model_path or not doorway.entry_scene_path
    ):
        raise ValueError("entry shadow mode requires classifier model and scene paths")
    if doorway.motion_classifier_interval_frames < 1:
        raise ValueError("doorway.motion_classifier_interval_frames must be >= 1")
    if doorway.motion_handoff_window_ms <= 0.0:
        raise ValueError("doorway.motion_handoff_window_ms must be > 0")
    if doorway.motion_classifier_enabled and (
        not doorway.outside_motion_model_path
        or not doorway.inside_motion_model_path
        or not doorway.motion_scene_path
    ):
        raise ValueError("doorway motion classification requires both role models and motion_scene_path")
    if config.camera.camera_role not in {"standalone", "inside_cam", "outside_cam"}:
        raise ValueError("camera.camera_role must be standalone, inside_cam, or outside_cam")
    if not config.camera.profile_id.strip():
        raise ValueError("camera.profile_id must not be empty")
    if config.camera.profile_id != "default" and config.camera.profile_id not in config.camera.profiles:
        raise ValueError(f"camera.profile_id '{config.camera.profile_id}' must exist in camera.profiles")
    for pattern, profile_id in config.camera.device_profiles.items():
        if not pattern.strip():
            raise ValueError("camera.device_profiles keys must not be empty")
        if profile_id != "default" and profile_id not in config.camera.profiles:
            raise ValueError(f"camera.device_profiles['{pattern}'] references unknown profile '{profile_id}'")
    for profile_id, profile in config.camera.profiles.items():
        if profile.doorway_role not in {"", "standalone", "inside_cam", "outside_cam"}:
            raise ValueError(
                f"camera.profiles['{profile_id}'].doorway_role must be standalone, inside_cam, or outside_cam"
            )
    active_camera_profile = config.camera.active_profile()
    if not active_camera_profile.preferred_backend_order:
        raise ValueError("camera preferred_backend_order must not be empty")
    for backend_name in active_camera_profile.preferred_backend_order:
        if backend_name not in {"MSMF", "DSHOW", "V4L2", "DEFAULT"}:
            raise ValueError("camera preferred_backend_order entries must be MSMF, DSHOW, V4L2, or DEFAULT")
    if not active_camera_profile.preferred_resolutions:
        raise ValueError("camera preferred_resolutions must not be empty")
    for width, height in active_camera_profile.preferred_resolutions:
        if width < 32 or height < 32:
            raise ValueError("camera preferred_resolutions entries must be >= 32x32")
    if not active_camera_profile.preferred_fps:
        raise ValueError("camera preferred_fps must not be empty")
    for fps in active_camera_profile.preferred_fps:
        if fps <= 0.0:
            raise ValueError("camera preferred_fps entries must be > 0")
    if active_camera_profile.fps is not None and active_camera_profile.fps <= 0.0:
        raise ValueError("camera fps must be > 0 when set")
    if active_camera_profile.forced_fps is not None and active_camera_profile.forced_fps <= 0.0:
        raise ValueError("camera forced_fps must be > 0 when set")
    if active_camera_profile.low_light_denoise_trigger_on <= active_camera_profile.low_light_denoise_trigger_off:
        raise ValueError("camera low-light denoise thresholds must satisfy trigger_on > trigger_off")
    if active_camera_profile.low_light_denoise_strategy not in {"temporal_iir", "dark_chroma"}:
        raise ValueError("camera low_light_denoise_strategy must be 'temporal_iir' or 'dark_chroma'")
    if not 0.0 < active_camera_profile.low_light_denoise_iir_alpha <= 1.0:
        raise ValueError("camera low_light_denoise_iir_alpha must be in (0, 1]")
    if not 0.0 < active_camera_profile.low_light_denoise_ema_alpha <= 1.0:
        raise ValueError("camera low_light_denoise_ema_alpha must be in (0, 1]")
    if not 0 <= active_camera_profile.low_light_denoise_dark_luma_threshold <= 255:
        raise ValueError("camera low_light_denoise_dark_luma_threshold must be between 0 and 255")
    if active_camera_profile.low_light_denoise_kernel_size < 3 or active_camera_profile.low_light_denoise_kernel_size % 2 == 0:
        raise ValueError("camera low_light_denoise_kernel_size must be an odd integer >= 3")
    denoise_width, denoise_height = active_camera_profile.low_light_denoise_processing_size
    if denoise_width < 32 or denoise_height < 32:
        raise ValueError("camera low_light_denoise_processing_size must be >= 32x32")
    if active_camera_profile.low_light_denoise_metric_interval < 1:
        raise ValueError("camera low_light_denoise_metric_interval must be >= 1")
    ae = active_camera_profile.adaptive_exposure
    # UVC gain controls commonly expose zero as their real hardware minimum.
    # The controller deliberately uses a one-unit seed for multiplicative
    # corrections at zero, so rejecting that valid bound only makes resolved
    # camera profiles impossible to serialize and reconstruct in workers.
    if ae.min_exposure < 0 or ae.max_exposure < max(1, ae.min_exposure):
        raise ValueError("camera adaptive exposure bounds must satisfy 0 <= min_exposure <= max_exposure and max_exposure >= 1")
    if not ae.min_exposure <= ae.initial_exposure <= ae.max_exposure:
        raise ValueError("camera adaptive initial_exposure must be within its exposure bounds")
    if ae.scene_max_exposure is not None and not ae.min_exposure <= ae.scene_max_exposure <= ae.max_exposure:
        raise ValueError("camera adaptive scene_max_exposure must be within its exposure bounds")
    if not 0.0 < ae.filter_speed <= 1.0:
        raise ValueError("camera adaptive filter_speed must be in (0, 1]")
    if not ae.filter_speed <= ae.darken_filter_speed <= 1.0:
        raise ValueError("camera adaptive darken_filter_speed must be within [filter_speed, 1]")
    if not 0.0 < ae.min_step_ratio <= 1.0 <= ae.max_step_ratio:
        raise ValueError("camera adaptive step ratios must straddle 1.0")
    if not 0.0 <= ae.subject_scene_clip_soft_limit < ae.subject_scene_clip_hard_limit <= 1.0:
        raise ValueError("camera adaptive subject scene clip limits must satisfy 0 <= soft < hard <= 1")
    if not 0.0 <= ae.subject_clip_soft_fraction < ae.subject_clip_hard_fraction <= 1.0:
        raise ValueError("camera adaptive subject clip limits must satisfy 0 <= soft < hard <= 1")
    if not 0.0 <= ae.subject_highlight_target_luma < ae.subject_highlight_luma_limit <= 255.0:
        raise ValueError("camera adaptive subject highlight values must satisfy 0 <= target < limit <= 255")
    if ae.direction_hold_seconds < 0.0:
        raise ValueError("camera adaptive direction_hold_seconds must be >= 0")
    if not 0.0 <= ae.head_fallback_weight <= 1.0:
        raise ValueError("camera adaptive head_fallback_weight must be between 0 and 1")
    if not 1.0 <= ae.subject_scene_clip_step_ratio <= ae.max_step_ratio:
        raise ValueError("camera adaptive subject scene clip step ratio must be within [1, max_step_ratio]")
    if not 0.0 <= ae.face_meter_inset_ratio <= 0.35:
        raise ValueError("camera adaptive face_meter_inset_ratio must be between 0 and 0.35")
    if ae.update_interval_seconds < 0.0 or ae.subject_hold_seconds < 0.0:
        raise ValueError("camera adaptive exposure timing values must be >= 0")
    if not 0.0 <= ae.multi_subject_quantile <= 1.0:
        raise ValueError("camera adaptive multi_subject_quantile must be between 0 and 1")
    if len(config.model.face_det_size) != 2 or any(value < 32 for value in config.model.face_det_size):
        raise ValueError("model.face_det_size must contain two integers >= 32")
    lv = config.liveness
    if not 0.0 <= lv.antispoof_threshold <= 1.0:
        raise ValueError("liveness.antispoof_threshold must be between 0 and 1")
    if not 0.0 <= lv.antispoof_defer_threshold <= 1.0:
        raise ValueError("liveness.antispoof_defer_threshold must be between 0 and 1")
    if lv.antispoof_defer_threshold > lv.antispoof_threshold:
        raise ValueError("liveness.antispoof_defer_threshold must be <= liveness.antispoof_threshold")
    if lv.antispoof_input_size < 32:
        raise ValueError("liveness.antispoof_input_size must be >= 32")
    if lv.antispoof_bbox_expand < 1.0:
        raise ValueError("liveness.antispoof_bbox_expand must be >= 1.0")
    if lv.antispoof_smoothing_window < 1:
        raise ValueError("liveness.antispoof_smoothing_window must be >= 1")
    if lv.antispoof_live_index not in {0, 1}:
        raise ValueError("liveness.antispoof_live_index must be 0 or 1")
    if lv.variance_window < 1:
        raise ValueError("liveness.variance_window must be >= 1")
    if lv.variance_min_samples < 2:
        raise ValueError("liveness.variance_min_samples must be >= 2")
    if lv.variance_spoof_threshold < 0.0:
        raise ValueError("liveness.variance_spoof_threshold must be >= 0")
    return config


def _parse_float3(value: object, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return (float(value[0]), float(value[1]), float(value[2]))
    return default


def _resolve_config_resource_path(
    value: str | None,
    base_dir: Path,
    *,
    preserve_missing_alias: bool = False,
) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return text
    path = Path(text).expanduser()
    if path.is_absolute():
        return str(path)
    resolved = (base_dir / path).resolve()
    if preserve_missing_alias and not resolved.exists():
        return text
    return str(resolved)


def _resolve_config_resource_paths(config: AppConfig, base_dir: Path) -> AppConfig:
    """Anchor config-owned artifacts to the config file, not the process CWD."""
    model = replace(
        config.model,
        yolo_model=_resolve_config_resource_path(config.model.yolo_model, base_dir) or config.model.yolo_model,
        tracker=_resolve_config_resource_path(
            config.model.tracker,
            base_dir,
            preserve_missing_alias=True,
        )
        or config.model.tracker,
        adaface_model_path=_resolve_config_resource_path(config.model.adaface_model_path, base_dir),
        opencv_face_detector=_resolve_config_resource_path(config.model.opencv_face_detector, base_dir),
        opencv_face_recognizer=_resolve_config_resource_path(config.model.opencv_face_recognizer, base_dir),
    )
    doorway = replace(
        config.doorway,
        entry_classifier_model_path=_resolve_config_resource_path(
            config.doorway.entry_classifier_model_path,
            base_dir,
        ),
        entry_scene_path=_resolve_config_resource_path(config.doorway.entry_scene_path, base_dir),
        outside_motion_model_path=_resolve_config_resource_path(
            config.doorway.outside_motion_model_path,
            base_dir,
        ),
        inside_motion_model_path=_resolve_config_resource_path(
            config.doorway.inside_motion_model_path,
            base_dir,
        ),
        motion_scene_path=_resolve_config_resource_path(config.doorway.motion_scene_path, base_dir),
    )
    liveness = replace(
        config.liveness,
        antispoof_model_path=_resolve_config_resource_path(config.liveness.antispoof_model_path, base_dir),
    )
    return replace(config, model=model, doorway=doorway, liveness=liveness)


def load_config_payload(payload: dict | None, *, base_dir: str | Path | None = None) -> AppConfig:
    defaults = default_app_config()

    if payload is None:
        return defaults

    model = payload.get("model", {})
    doorway = payload.get("doorway", {})
    face = payload.get("face", {})
    face_quality = payload.get("face_quality", {})
    guest_memory = payload.get("guest_memory", {})
    camera = payload.get("camera", {})
    lv_raw = payload.get("liveness") or {}
    lv: dict = lv_raw if isinstance(lv_raw, dict) else {}
    face_enrollment_pose = face.get("enrollment_pose") or {}
    if not isinstance(face_enrollment_pose, dict):
        face_enrollment_pose = {}
    if not isinstance(face_quality, dict):
        face_quality = {}
    if not isinstance(guest_memory, dict):
        guest_memory = {}
    camera_profiles_raw = camera.get("profiles") or {}
    if not isinstance(camera_profiles_raw, dict):
        camera_profiles_raw = {}
    camera_device_profiles_raw = camera.get("device_profiles") or {}
    if not isinstance(camera_device_profiles_raw, dict):
        camera_device_profiles_raw = {}
    camera_preferred_backend_order = _parse_str_tuple(
        camera.get("preferred_backend_order"),
        defaults.camera.preferred_backend_order,
    )
    camera_preferred_resolutions = _parse_resolution_list(
        camera.get("preferred_resolutions"),
        defaults.camera.preferred_resolutions,
    )
    camera_preferred_fps = _parse_float_tuple(
        camera.get("preferred_fps"),
        defaults.camera.preferred_fps,
    )
    camera_prefer_mjpeg = bool(camera.get("prefer_mjpeg", defaults.camera.prefer_mjpeg))
    camera_gstreamer_mjpeg_decode = bool(
        camera.get("gstreamer_mjpeg_decode", defaults.camera.gstreamer_mjpeg_decode)
    )
    camera_fps = float(camera["fps"]) if camera.get("fps") is not None else defaults.camera.fps
    camera_forced_fps = float(camera["forced_fps"]) if camera.get("forced_fps") is not None else None
    camera_exposure = float(camera["exposure"]) if camera.get("exposure") is not None else defaults.camera.exposure
    camera_backlight_compensation = (
        float(camera["backlight_compensation"])
        if camera.get("backlight_compensation") is not None
        else defaults.camera.backlight_compensation
    )
    camera_uvc_controls = _parse_uvc_controls(camera.get("uvc_controls"), defaults.camera.uvc_controls)
    camera_flip_vertical = bool(camera.get("flip_vertical", defaults.camera.flip_vertical))
    camera_flip_horizontal = bool(camera.get("flip_horizontal", defaults.camera.flip_horizontal))
    camera_low_light_denoise_processing_size = _parse_resolution_list(
        [camera["low_light_denoise_processing_size"]]
        if "low_light_denoise_processing_size" in camera
        else None,
        (defaults.camera.low_light_denoise_processing_size,),
    )[0]

    default_camera_profile = CameraProfile(
        doorway_role="",
        preferred_backend_order=camera_preferred_backend_order,
        preferred_resolutions=camera_preferred_resolutions,
        preferred_fps=camera_preferred_fps,
        prefer_mjpeg=camera_prefer_mjpeg,
        gstreamer_mjpeg_decode=camera_gstreamer_mjpeg_decode,
        fps=camera_fps,
        forced_fps=camera_forced_fps,
        exposure=camera_exposure,
        backlight_compensation=camera_backlight_compensation,
        uvc_controls=camera_uvc_controls,
        adaptive_exposure=_parse_adaptive_exposure(
            camera.get("adaptive_exposure"), defaults.camera.adaptive_exposure
        ),
        flip_vertical=camera_flip_vertical,
        flip_horizontal=camera_flip_horizontal,
        low_light_denoise_enabled=bool(
            camera.get("low_light_denoise_enabled", defaults.camera.low_light_denoise_enabled)
        ),
        low_light_denoise_strategy=str(
            camera.get("low_light_denoise_strategy", defaults.camera.low_light_denoise_strategy)
        ),
        low_light_denoise_iir_alpha=float(
            camera.get("low_light_denoise_iir_alpha", defaults.camera.low_light_denoise_iir_alpha)
        ),
        low_light_denoise_trigger_on=float(
            camera.get("low_light_denoise_trigger_on", defaults.camera.low_light_denoise_trigger_on)
        ),
        low_light_denoise_trigger_off=float(
            camera.get("low_light_denoise_trigger_off", defaults.camera.low_light_denoise_trigger_off)
        ),
        low_light_denoise_ema_alpha=float(
            camera.get("low_light_denoise_ema_alpha", defaults.camera.low_light_denoise_ema_alpha)
        ),
        low_light_denoise_dark_luma_threshold=int(
            camera.get(
                "low_light_denoise_dark_luma_threshold",
                defaults.camera.low_light_denoise_dark_luma_threshold,
            )
        ),
        low_light_denoise_kernel_size=int(
            camera.get("low_light_denoise_kernel_size", defaults.camera.low_light_denoise_kernel_size)
        ),
        low_light_denoise_processing_size=camera_low_light_denoise_processing_size,
        low_light_denoise_metric_interval=max(
            1,
            int(
                camera.get(
                    "low_light_denoise_metric_interval",
                    defaults.camera.low_light_denoise_metric_interval,
                )
            ),
        ),
        low_light_denoise_use_gpu=bool(
            camera.get("low_light_denoise_use_gpu", defaults.camera.low_light_denoise_use_gpu)
        ),
    )
    camera_profiles = {
        str(profile_id): _parse_camera_profile(profile_payload, default_camera_profile)
        for profile_id, profile_payload in camera_profiles_raw.items()
        if str(profile_id).strip()
    }
    camera_device_profiles = {
        str(device_name).strip(): str(profile_id).strip()
        for device_name, profile_id in camera_device_profiles_raw.items()
        if str(device_name).strip() and str(profile_id).strip()
    }

    config = AppConfig(
        model=ModelConfig(
            preset_id=str(model.get("preset_id", defaults.model.preset_id)),
            preset_label=str(model.get("preset_label", defaults.model.preset_label)),
            yolo_model=model.get("yolo_model", defaults.model.yolo_model),
            tracker=model.get("tracker", defaults.model.tracker),
            person_confidence=float(model.get("person_confidence", defaults.model.person_confidence)),
            detector_iou=float(model.get("detector_iou", defaults.model.detector_iou)),
            detector_max_side=int(model.get("detector_max_side", defaults.model.detector_max_side)),
            track_bbox_smoothing_beta=float(
                model.get("track_bbox_smoothing_beta", defaults.model.track_bbox_smoothing_beta)
            ),
            face_backend=str(model.get("face_backend", defaults.model.face_backend)),
            face_det_size=tuple(model.get("face_det_size", defaults.model.face_det_size)),
            face_providers=tuple(model.get("face_providers", defaults.model.face_providers)),
            adaface_model_path=model.get("adaface_model_path", defaults.model.adaface_model_path),
            opencv_face_detector=model.get("opencv_face_detector", defaults.model.opencv_face_detector),
            opencv_face_recognizer=model.get("opencv_face_recognizer", defaults.model.opencv_face_recognizer)
        ),
        doorway=DoorwayConfig(
            axis=doorway.get("axis", defaults.doorway.axis),
            outside_max=float(doorway.get("outside_max", defaults.doorway.outside_max)),
            inside_min=float(doorway.get("inside_min", defaults.doorway.inside_min)),
            stable_frames=int(doorway.get("stable_frames", defaults.doorway.stable_frames)),
            passage_direction=str(doorway.get("passage_direction", defaults.doorway.passage_direction)),
            passage_min_track_frames=int(
                doorway.get("passage_min_track_frames", defaults.doorway.passage_min_track_frames)
            ),
            passage_lost_frames=int(doorway.get("passage_lost_frames", defaults.doorway.passage_lost_frames)),
            passage_edge_margin=float(doorway.get("passage_edge_margin", defaults.doorway.passage_edge_margin)),
            passage_near_area_fraction=float(
                doorway.get("passage_near_area_fraction", defaults.doorway.passage_near_area_fraction)
            ),
            passage_min_final_area_fraction=float(
                doorway.get("passage_min_final_area_fraction", defaults.doorway.passage_min_final_area_fraction)
            ),
            passage_growth_ratio=float(doorway.get("passage_growth_ratio", defaults.doorway.passage_growth_ratio)),
            passage_reversal_tolerance=float(
                doorway.get("passage_reversal_tolerance", defaults.doorway.passage_reversal_tolerance)
            ),
            passage_min_progress_ratio=float(
                doorway.get("passage_min_progress_ratio", defaults.doorway.passage_min_progress_ratio)
            ),
            passage_min_secondary_progress_ratio=float(
                doorway.get(
                    "passage_min_secondary_progress_ratio",
                    defaults.doorway.passage_min_secondary_progress_ratio,
                )
            ),
            passage_stable_window_fraction=float(
                doorway.get("passage_stable_window_fraction", defaults.doorway.passage_stable_window_fraction)
            ),
            entry_shadow_enabled=bool(doorway.get("entry_shadow_enabled", defaults.doorway.entry_shadow_enabled)),
            entry_classifier_model_path=doorway.get(
                "entry_classifier_model_path", defaults.doorway.entry_classifier_model_path
            ) or None,
            entry_scene_path=doorway.get("entry_scene_path", defaults.doorway.entry_scene_path) or None,
            entry_classifier_interval_frames=max(
                1,
                int(doorway.get("entry_classifier_interval_frames", defaults.doorway.entry_classifier_interval_frames)),
            ),
            entry_probability_threshold=float(
                doorway.get("entry_probability_threshold", defaults.doorway.entry_probability_threshold)
            ),
            entry_min_visible_tail_ratio=float(
                doorway.get("entry_min_visible_tail_ratio", defaults.doorway.entry_min_visible_tail_ratio)
            ),
            entry_min_peak_area_fraction=float(
                doorway.get("entry_min_peak_area_fraction", defaults.doorway.entry_min_peak_area_fraction)
            ),
            entry_provisional_settlement_ms=float(
                doorway.get("entry_provisional_settlement_ms", defaults.doorway.entry_provisional_settlement_ms)
            ),
            motion_classifier_enabled=bool(
                doorway.get("motion_classifier_enabled", defaults.doorway.motion_classifier_enabled)
            ),
            outside_motion_model_path=doorway.get(
                "outside_motion_model_path", defaults.doorway.outside_motion_model_path
            ) or None,
            inside_motion_model_path=doorway.get(
                "inside_motion_model_path", defaults.doorway.inside_motion_model_path
            ) or None,
            motion_scene_path=doorway.get("motion_scene_path", defaults.doorway.motion_scene_path) or None,
            motion_classifier_interval_frames=max(
                1,
                int(
                    doorway.get(
                        "motion_classifier_interval_frames",
                        defaults.doorway.motion_classifier_interval_frames,
                    )
                ),
            ),
            motion_handoff_window_ms=float(
                doorway.get("motion_handoff_window_ms", defaults.doorway.motion_handoff_window_ms)
            ),
        ),
        face=FaceConfig(
            min_face_size=int(face.get("min_face_size", defaults.face.min_face_size)),
            min_det_score=float(face.get("min_det_score", defaults.face.min_det_score)),
            min_blur_score=float(face.get("min_blur_score", defaults.face.min_blur_score)),
            hold_threshold=float(face.get("hold_threshold", defaults.face.hold_threshold)),
            match_threshold=float(face.get("match_threshold", defaults.face.match_threshold)),
            match_margin=float(face.get("match_margin", defaults.face.match_margin)),
            use_enrollment_memory=bool(face.get("use_enrollment_memory", defaults.face.use_enrollment_memory)),
            min_track_face_hits=int(face.get("min_track_face_hits", defaults.face.min_track_face_hits)),
            max_face_checks_per_track=_parse_optional_int(face.get("max_face_checks_per_track")),
            face_check_interval=max(1, int(face.get("face_check_interval", defaults.face.face_check_interval))),
            enrollment_pose=EnrollmentPoseConfig(
                enabled=bool(face_enrollment_pose.get("enabled", defaults.face.enrollment_pose.enabled)),
                frontal_yaw_max_deg=float(face_enrollment_pose.get("frontal_yaw_max_deg", defaults.face.enrollment_pose.frontal_yaw_max_deg)),
                frontal_pitch_max_deg=float(face_enrollment_pose.get("frontal_pitch_max_deg", defaults.face.enrollment_pose.frontal_pitch_max_deg)),
                frontal_roll_max_deg=float(face_enrollment_pose.get("frontal_roll_max_deg", defaults.face.enrollment_pose.frontal_roll_max_deg)),
                side_yaw_min_deg=float(face_enrollment_pose.get("side_yaw_min_deg", defaults.face.enrollment_pose.side_yaw_min_deg)),
                side_pitch_max_deg=float(face_enrollment_pose.get("side_pitch_max_deg", defaults.face.enrollment_pose.side_pitch_max_deg)),
                side_roll_max_deg=float(face_enrollment_pose.get("side_roll_max_deg", defaults.face.enrollment_pose.side_roll_max_deg)),
                vertical_pitch_min_deg=float(face_enrollment_pose.get("vertical_pitch_min_deg", defaults.face.enrollment_pose.vertical_pitch_min_deg)),
                vertical_roll_max_deg=float(face_enrollment_pose.get("vertical_roll_max_deg", defaults.face.enrollment_pose.vertical_roll_max_deg)),
                depth_face_size_delta_ratio=float(face_enrollment_pose.get("depth_face_size_delta_ratio", defaults.face.enrollment_pose.depth_face_size_delta_ratio)),
                pose_stability_frames=max(1, int(face_enrollment_pose.get("pose_stability_frames", defaults.face.enrollment_pose.pose_stability_frames)))
            )
        ),
        face_quality=FaceQualityConfig(
            enabled=bool(face_quality.get("enabled", defaults.face_quality.enabled)),
            min_face_box_px=int(face_quality.get("min_face_box_px", defaults.face_quality.min_face_box_px)),
            min_inter_eye_distance_px=float(face_quality.get("min_inter_eye_distance_px", defaults.face_quality.min_inter_eye_distance_px)),
            max_nose_offset_ratio=float(face_quality.get("max_nose_offset_ratio", defaults.face_quality.max_nose_offset_ratio)),
            max_crop_edge_touch_ratio=float(face_quality.get("max_crop_edge_touch_ratio", defaults.face_quality.max_crop_edge_touch_ratio)),
            blur_laplacian_reject_below=float(face_quality.get("blur_laplacian_reject_below", defaults.face_quality.blur_laplacian_reject_below)),
            blur_laplacian_good_above=float(face_quality.get("blur_laplacian_good_above", defaults.face_quality.blur_laplacian_good_above)),
            mean_luma_reject_below=float(face_quality.get("mean_luma_reject_below", defaults.face_quality.mean_luma_reject_below)),
            mean_luma_reject_above=float(face_quality.get("mean_luma_reject_above", defaults.face_quality.mean_luma_reject_above)),
            contrast_std_reject_below=float(face_quality.get("contrast_std_reject_below", defaults.face_quality.contrast_std_reject_below)),
            contrast_std_good_above=float(face_quality.get("contrast_std_good_above", defaults.face_quality.contrast_std_good_above)),
            black_clip_ratio_reject_above=float(face_quality.get("black_clip_ratio_reject_above", defaults.face_quality.black_clip_ratio_reject_above)),
            white_clip_ratio_reject_above=float(face_quality.get("white_clip_ratio_reject_above", defaults.face_quality.white_clip_ratio_reject_above)),
            entropy_reject_below=float(face_quality.get("entropy_reject_below", defaults.face_quality.entropy_reject_below)),
            entropy_good_above=float(face_quality.get("entropy_good_above", defaults.face_quality.entropy_good_above)),
            min_quality_score_for_liveness=float(face_quality.get("min_quality_score_for_liveness", defaults.face_quality.min_quality_score_for_liveness)),
            min_quality_score_for_face_id=float(face_quality.get("min_quality_score_for_face_id", defaults.face_quality.min_quality_score_for_face_id)),
            allow_liveness_when_face_id_borderline=bool(face_quality.get("allow_liveness_when_face_id_borderline", defaults.face_quality.allow_liveness_when_face_id_borderline)),
        ),
        guest_memory=GuestMemoryConfig(
            enabled=bool(guest_memory.get("enabled", defaults.guest_memory.enabled)),
            retention_minutes=float(guest_memory.get("retention_minutes", defaults.guest_memory.retention_minutes)),
            min_sample_usefulness=float(guest_memory.get("min_sample_usefulness", defaults.guest_memory.min_sample_usefulness)),
            stable_sample_usefulness=float(guest_memory.get("stable_sample_usefulness", defaults.guest_memory.stable_sample_usefulness)),
            assign_threshold=float(guest_memory.get("assign_threshold", defaults.guest_memory.assign_threshold)),
            update_threshold=float(guest_memory.get("update_threshold", defaults.guest_memory.update_threshold)),
            match_margin=float(guest_memory.get("match_margin", defaults.guest_memory.match_margin)),
            duplicate_similarity=float(guest_memory.get("duplicate_similarity", defaults.guest_memory.duplicate_similarity)),
            outlier_similarity=float(guest_memory.get("outlier_similarity", defaults.guest_memory.outlier_similarity)),
            max_samples_per_profile=max(1, int(guest_memory.get("max_samples_per_profile", defaults.guest_memory.max_samples_per_profile))),
            usable_min_samples=max(1, int(guest_memory.get("usable_min_samples", defaults.guest_memory.usable_min_samples))),
            usable_strength=float(guest_memory.get("usable_strength", defaults.guest_memory.usable_strength)),
            stable_strength=float(guest_memory.get("stable_strength", defaults.guest_memory.stable_strength)),
            student_guard_margin=float(guest_memory.get("student_guard_margin", defaults.guest_memory.student_guard_margin)),
            recheck_interval_frames=max(1, int(guest_memory.get("recheck_interval_frames", defaults.guest_memory.recheck_interval_frames))),
        ),
        camera=CameraConfig(
            room_id=str(camera.get("room_id", defaults.camera.room_id)),
            camera_role=str(camera.get("camera_role", defaults.camera.camera_role)),
            camera_name=str(camera.get("camera_name", defaults.camera.camera_name)),
            calibration_profile=str(camera.get("calibration_profile", defaults.camera.calibration_profile)),
            profile_id=str(camera.get("profile_id", defaults.camera.profile_id)),
            preferred_backend_order=camera_preferred_backend_order,
            preferred_resolutions=camera_preferred_resolutions,
            preferred_fps=camera_preferred_fps,
            prefer_mjpeg=camera_prefer_mjpeg,
            gstreamer_mjpeg_decode=camera_gstreamer_mjpeg_decode,
            fps=camera_fps,
            forced_fps=camera_forced_fps,
            exposure=camera_exposure,
            backlight_compensation=camera_backlight_compensation,
            uvc_controls=camera_uvc_controls,
            adaptive_exposure=replace(default_camera_profile.adaptive_exposure),
            flip_vertical=camera_flip_vertical,
            flip_horizontal=camera_flip_horizontal,
            low_light_denoise_enabled=default_camera_profile.low_light_denoise_enabled,
            low_light_denoise_strategy=default_camera_profile.low_light_denoise_strategy,
            low_light_denoise_iir_alpha=default_camera_profile.low_light_denoise_iir_alpha,
            low_light_denoise_trigger_on=default_camera_profile.low_light_denoise_trigger_on,
            low_light_denoise_trigger_off=default_camera_profile.low_light_denoise_trigger_off,
            low_light_denoise_ema_alpha=default_camera_profile.low_light_denoise_ema_alpha,
            low_light_denoise_dark_luma_threshold=default_camera_profile.low_light_denoise_dark_luma_threshold,
            low_light_denoise_kernel_size=default_camera_profile.low_light_denoise_kernel_size,
            low_light_denoise_processing_size=default_camera_profile.low_light_denoise_processing_size,
            low_light_denoise_metric_interval=default_camera_profile.low_light_denoise_metric_interval,
            low_light_denoise_use_gpu=default_camera_profile.low_light_denoise_use_gpu,
            profiles=camera_profiles,
            device_profiles=camera_device_profiles,
        ),
        liveness=LivenessConfig(
            enabled=bool(lv.get("enabled", defaults.liveness.enabled)),
            antispoof_enabled=bool(lv.get("antispoof_enabled", defaults.liveness.antispoof_enabled)),
            antispoof_model_path=lv.get("antispoof_model_path", defaults.liveness.antispoof_model_path) or None,
            antispoof_input_size=int(lv.get("antispoof_input_size", defaults.liveness.antispoof_input_size)),
            antispoof_mean=_parse_float3(
                lv.get("antispoof_mean"), defaults.liveness.antispoof_mean
            ),
            antispoof_std=_parse_float3(
                lv.get("antispoof_std"), defaults.liveness.antispoof_std
            ),
            antispoof_live_index=int(lv.get("antispoof_live_index", defaults.liveness.antispoof_live_index)),
            antispoof_threshold=float(lv.get("antispoof_threshold", defaults.liveness.antispoof_threshold)),
            antispoof_blocks_identity=bool(lv.get("antispoof_blocks_identity", defaults.liveness.antispoof_blocks_identity)),
            antispoof_defer_enabled=bool(lv.get("antispoof_defer_enabled", defaults.liveness.antispoof_defer_enabled)),
            antispoof_defer_threshold=float(lv.get("antispoof_defer_threshold", defaults.liveness.antispoof_defer_threshold)),
            antispoof_bbox_expand=float(lv.get("antispoof_bbox_expand", defaults.liveness.antispoof_bbox_expand)),
            antispoof_smoothing_window=max(1, int(lv.get("antispoof_smoothing_window", defaults.liveness.antispoof_smoothing_window))),
            antispoof_providers=tuple(
                lv.get("antispoof_providers",
                        list(defaults.liveness.antispoof_providers))
            ),
            antispoof_debug=bool(lv.get("antispoof_debug", defaults.liveness.antispoof_debug)),
            variance_enabled=bool(lv.get("variance_enabled", defaults.liveness.variance_enabled)),
            variance_window=max(1, int(lv.get("variance_window", defaults.liveness.variance_window))),
            variance_min_samples=max(2, int(lv.get("variance_min_samples", defaults.liveness.variance_min_samples))),
            variance_spoof_threshold=float(lv.get("variance_spoof_threshold", defaults.liveness.variance_spoof_threshold)),
        )
    )
    validated = _validate_config(config)
    if base_dir is None:
        return validated
    return _resolve_config_resource_paths(validated, Path(base_dir).expanduser().resolve())


def load_config(path: str | Path | None) -> AppConfig:
    if path is None:
        return load_config_payload(None)

    config_path = Path(path).expanduser().resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return load_config_payload(payload, base_dir=config_path.parent)
