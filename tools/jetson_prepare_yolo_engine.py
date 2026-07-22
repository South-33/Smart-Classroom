from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import warnings
from typing import Any


warnings.filterwarnings(
    "ignore",
    message="Unable to import Axes3D.*",
    category=UserWarning,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_CONFIG_PATH = ROOT_DIR / ".codex" / "jetson_runtime_config.json"
JETSON_CAMERA_DEVICE_PROFILES = {
    "16MP USB Camera": "jetson_16mp_usb_720p25_mjpg",
    "Arducam B0497": "jetson_arducam_b0497_1080p60_yuyv",
}
JETSON_CAMERA_PROFILES = {
    "jetson_16mp_usb_720p25_mjpg": {
        "doorway_role": "inside_cam",
        "preferred_backend_order": ["V4L2", "DEFAULT"],
        "preferred_resolutions": [[2320, 1744], [2048, 1536], [1920, 1080], [1280, 720], [640, 480]],
        # The full dual pipeline tops out below the camera's 30 FPS wire rate.
        # Requesting 15 FPS prevents software MJPEG decode of frames the AI can
        # never consume, leaving CPU headroom for YOLO letterboxing/tracking.
        "preferred_fps": [15, 20, 25, 30, 10],
        "prefer_mjpeg": True,
        # The ELP's 2320x1744 JPEG stream reaches its full 30 FPS through a
        # bounded GStreamer decode pipeline; direct OpenCV V4L2 decode measured
        # only ~19 FPS on the same device.
        "gstreamer_mjpeg_decode": True,
        "fps": 15,
        "forced_fps": 15,
        "exposure": None,
        "backlight_compensation": 0,
        "uvc_controls": {
            "auto_exposure": 1,
            "exposure_dynamic_framerate": 0,
            # Keep the indoor shutter motion-safe and recover the remaining
            # brightness with a small amount of gain.
            # Start dark-biased. Clipped frames lose face detail; a dark frame
            # is recoverable and the luma controller can raise shutter/gain.
            "exposure_time_absolute": 20,
            "brightness": 0,
            "contrast": 32,
            "saturation": 100,
            "hue": 0,
            "gamma": 100,
            "white_balance_automatic": 1,
            # 250/12 passed the sweep but looked slightly blown out on the
            # installed display. Start lower and let face metering add only
            # the gain the current subject needs.
            "gain": 0,
            "power_line_frequency": 1,
            "sharpness": 3,
            "backlight_compensation": 0,
            "zoom_absolute": 0,
            "pan_absolute": 0,
            "tilt_absolute": 0,
        },
        "adaptive_exposure": {
            "available": True,
            "enabled": True,
            "control_name": "gain",
            "initial_exposure": 0,
            "min_exposure": 0,
            "max_exposure": 100,
            "shutter_control_name": "exposure_time_absolute",
            # This is the driver's physical minimum, not a preferred value.
            "min_shutter_exposure": 1,
            "target_shutter_exposure": 250,
            # 250 is the normal motion-safe shutter. Only after gain reaches
            # its ceiling may sustained low light extend shutter to 313.
            "max_shutter_exposure": 313,
            # The ELP applies shutter changes several frames late. Jumping a
            # newly seen person directly from a short empty-scene shutter to
            # 250 caused the observed dark/white pumping cycle.
            "immediate_subject_shutter_restore": False,
            # The reviewed physical sweep selected 105 as the best face
            # midtone for this sensor. Shutter/gain remain actuators, not the
            # learned objective.
            "face_target_luma": 105,
            "person_target_luma": 95,
            "scene_target_luma": 95,
            "deadband_luma": 8,
            "update_interval_seconds": 0.2,
            "subject_hold_seconds": 1.25,
            "filter_speed": 0.40,
            "min_step_ratio": 0.75,
            "max_step_ratio": 1.22,
            # White walls naturally occupy about 10-15% of the frame. Do not
            # reverse a needed face correction for that background; reserve
            # the scene brake for the genuinely washed-out 35%+ condition.
            "subject_scene_clip_soft_limit": 0.35,
            "subject_scene_clip_hard_limit": 0.55,
            # Facial highlight/clipping guards remain much stricter. This
            # scene-wide brake handles only severe whole-room overexposure.
            "subject_scene_clip_step_ratio": 0.82,
            "multi_subject_quantile": 0.5,
            "face_meter_percentile": 45.0,
            "person_meter_percentile": 50.0,
            "scene_meter_percentile": 55.0,
            "firmware_low_light_available": False,
            "firmware_low_light_backlight_control": "backlight_compensation",
            "firmware_low_light_auto_control": "auto_exposure",
            "firmware_low_light_normal_backlight_value": 0,
            "firmware_low_light_enabled_backlight_value": 1,
            "firmware_low_light_manual_exposure_value": 1,
            "firmware_low_light_auto_exposure_value": 0,
            "firmware_low_light_enable_scene_luma": 45.0,
            "firmware_low_light_disable_scene_luma": 170.0,
            "firmware_low_light_exit_exposure": 100,
            "firmware_low_light_probe_interval_seconds": 0.5,
            "firmware_low_light_min_dwell_seconds": 2.0,
            "firmware_low_light_entry_hold_seconds": 0.75,
            "exposure_response_power": 1.0,
            # Physical traces show the ELP response arriving roughly 0.6-0.8s
            # after a UVC shutter write. Wait through that delayed feedback.
            "post_write_settle_seconds": 0.80,
            # A face ROI can move abruptly as SCRFD hands off to the projected
            # ByteTrack prior. Require sustained evidence before reversing an
            # ELP shutter correction; facial clipping may still darken at once.
            "direction_hold_seconds": 2.50,
            "face_meter_inset_ratio": 0.15,
        },
        "low_light_denoise_enabled": False,
        "flip_vertical": False,
        "flip_horizontal": False,
    },
    "jetson_arducam_b0497_1080p60_yuyv": {
        "doorway_role": "outside_cam",
        "preferred_backend_order": ["V4L2", "DEFAULT"],
        "preferred_resolutions": [[1920, 1080], [1280, 720], [3840, 2160]],
        "preferred_fps": [30, 60, 90, 15],
        "prefer_mjpeg": False,
        "fps": 30,
        "forced_fps": 30,
        "exposure": None,
        "backlight_compensation": 0,
        "uvc_controls": {
            "auto_exposure": 1,
            "exposure_time_absolute": 15,
            "brightness": 0,
            "contrast": 10,
            "saturation": 10,
            "white_balance_automatic": 1,
            "gain": 100,
            "power_line_frequency": 1,
            "backlight_compensation": 0,
        },
        "adaptive_exposure": {
            "available": True,
            "enabled": True,
            "control_name": "gain",
            "initial_exposure": 100,
            "min_exposure": 100,
            "max_exposure": 16000,
            "shutter_control_name": "exposure_time_absolute",
            "min_shutter_exposure": 5,
            "target_shutter_exposure": 15,
            "max_shutter_exposure": 30,
            # A newly detected dark face must not jump directly from a short
            # daylight shutter to the ceiling and visibly flash overexposed.
            # Walk toward the comfortable 10..15 range while re-metering;
            # 30 remains an emergency ceiling for genuinely dark scenes.
            "immediate_subject_shutter_restore": False,
            # The reviewed physical sweep strongly preferred a face midtone
            # near 70; higher shutter samples clipped highlights and reduced
            # identity quality. Use the same target for the pre-face fallback
            # so a newly detected face is not already overexposed.
            "face_target_luma": 70,
            "person_target_luma": 70,
            "scene_target_luma": 70,
            "deadband_luma": 8,
            "update_interval_seconds": 0.2,
            "subject_hold_seconds": 1.25,
            "filter_speed": 0.40,
            "min_step_ratio": 0.75,
            "max_step_ratio": 1.25,
            # Outdoor identity wins over a clipped sky/window. Only extreme
            # whole-frame clipping brakes a genuinely dark face correction.
            "subject_scene_clip_soft_limit": 0.60,
            "subject_scene_clip_hard_limit": 0.85,
            "subject_scene_clip_step_ratio": 1.05,
            "multi_subject_quantile": 0.5,
            "face_meter_percentile": 38.0,
            "person_meter_percentile": 50.0,
            "scene_meter_percentile": 55.0,
            "firmware_low_light_available": False,
            "firmware_low_light_backlight_control": "backlight_compensation",
            "firmware_low_light_auto_control": "auto_exposure",
            "firmware_low_light_normal_backlight_value": 0,
            "firmware_low_light_enabled_backlight_value": 1,
            "firmware_low_light_manual_exposure_value": 1,
            "firmware_low_light_auto_exposure_value": 0,
            "firmware_low_light_enable_scene_luma": 45.0,
            "firmware_low_light_disable_scene_luma": 170.0,
            "firmware_low_light_exit_exposure": 100,
            "firmware_low_light_probe_interval_seconds": 0.5,
            "firmware_low_light_min_dwell_seconds": 2.0,
            "firmware_low_light_entry_hold_seconds": 0.75,
            "exposure_response_power": 1.0,
            "post_write_settle_seconds": 0.20,
            "face_meter_inset_ratio": 0.15,
        },
        "flip_vertical": False,
        "flip_horizontal": False,
        # Keep the calibrated denoise implementation available for explicit
        # diagnostics, but never enable it by default in a camera profile.
        "low_light_denoise_enabled": False,
        "low_light_denoise_strategy": "temporal_iir",
        "low_light_denoise_iir_alpha": 0.15,
        "low_light_denoise_trigger_on": 3.5,
        "low_light_denoise_trigger_off": 2.5,
        "low_light_denoise_ema_alpha": 0.2,
        "low_light_denoise_dark_luma_threshold": 45,
        "low_light_denoise_kernel_size": 7,
        "low_light_denoise_processing_size": [160, 90],
        "low_light_denoise_metric_interval": 6,
        "low_light_denoise_use_gpu": False,
    },
}

JETSON_ADAPTIVE_EXPOSURE_POLICY_KEYS = (
    "control_name",
    "shutter_control_name",
    "min_shutter_exposure",
    "target_shutter_exposure",
    "max_shutter_exposure",
    "immediate_subject_shutter_restore",
    "face_target_luma",
    "person_target_luma",
    "scene_target_luma",
    "deadband_luma",
    "update_interval_seconds",
    "filter_speed",
    "min_step_ratio",
    "max_step_ratio",
    "subject_scene_clip_soft_limit",
    "subject_scene_clip_hard_limit",
    "subject_scene_clip_step_ratio",
    "multi_subject_quantile",
    "face_meter_percentile",
    "person_meter_percentile",
    "scene_meter_percentile",
    "post_write_settle_seconds",
    "face_meter_inset_ratio",
)

JETSON_ADAPTIVE_EXPOSURE_CALIBRATION_KEYS = (
    "initial_exposure",
    "min_exposure",
    "max_exposure",
    "exposure_response_power",
)

# Deploy also removes retired policy fields from the ignored runtime config.
# Unknown JSON keys are harmless to the parser but misleading to operators.
JETSON_ADAPTIVE_EXPOSURE_REMOVED_KEYS = ("scene_max_exposure",)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def _export_engine(args: argparse.Namespace) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Activate the SmartCampus Jetson venv first.") from exc

    model_path = Path(args.model)
    output_path = Path(args.output) if args.output else model_path.with_suffix(".engine")
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    if output_path.exists() and not args.force:
        print(f"engine already exists: {output_path}")
        print("pass --force to rebuild it")
        return output_path

    model = YOLO(str(model_path), task="detect")
    export_kwargs: dict[str, Any] = {
        "format": "engine",
        "dynamic": bool(args.dynamic),
        "batch": int(args.batch),
        "imgsz": int(args.imgsz),
        "workspace": float(args.workspace),
        "verbose": bool(args.verbose),
    }
    try:
        exported = Path(model.export(**export_kwargs, quantize=16))
    except (TypeError, SyntaxError, ValueError):
        exported = Path(model.export(**export_kwargs, half=True))

    if not exported.is_absolute():
        exported = ROOT_DIR / exported
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output_path.resolve():
        if output_path.exists():
            output_path.unlink()
        shutil.move(str(exported), str(output_path))
    print(f"engine ready: {output_path}")
    return output_path


def write_runtime_config(
    *,
    base_config_path: Path,
    output_config_path: Path,
    engine_path: Path,
    face_det_size: int,
    jetson_camera_profiles: bool = True,
) -> Path:
    existing_payload: dict[str, Any] = {}
    if output_config_path.exists():
        try:
            existing_payload = json.loads(output_config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing_payload = {}
    payload = json.loads(base_config_path.read_text(encoding="utf-8"))
    base_dir = base_config_path.resolve().parent

    # The generated config lives under .codex/, while its model and scene paths
    # originate in the repository config. Preserve their original ownership
    # instead of accidentally resolving them below .codex/ at runtime.
    for section_name, keys in {
        "model": ("adaface_model_path", "opencv_face_detector", "opencv_face_recognizer"),
        "doorway": (
            "entry_classifier_model_path",
            "entry_scene_path",
            "outside_motion_model_path",
            "inside_motion_model_path",
            "motion_scene_path",
        ),
        "liveness": ("antispoof_model_path",),
    }.items():
        section = payload.get(section_name)
        if not isinstance(section, dict):
            continue
        for key in keys:
            value = section.get(key)
            if not value:
                continue
            path = Path(str(value)).expanduser()
            if not path.is_absolute():
                section[key] = str((base_dir / path).resolve())

    model = payload.setdefault("model", {})
    model["yolo_model"] = str(engine_path)
    model["face_det_size"] = [int(face_det_size), int(face_det_size)]
    model["face_providers"] = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    if jetson_camera_profiles:
        camera = payload.setdefault("camera", {})
        camera["preferred_backend_order"] = ["V4L2", "DEFAULT"]
        device_profiles = camera.setdefault("device_profiles", {})
        device_profiles.update(copy.deepcopy(JETSON_CAMERA_DEVICE_PROFILES))
        profiles = camera.setdefault("profiles", {})
        profiles.update(copy.deepcopy(JETSON_CAMERA_PROFILES))
        existing_profiles = dict((existing_payload.get("camera") or {}).get("profiles") or {})
        for profile_id in JETSON_CAMERA_PROFILES:
            existing_profile = dict(existing_profiles.get(profile_id) or {})
            if not existing_profile:
                continue
            generated_profile = profiles[profile_id]
            generated_profile["uvc_controls"] = {
                **dict(generated_profile.get("uvc_controls") or {}),
                **dict(existing_profile.get("uvc_controls") or {}),
            }
            generated_profile["adaptive_exposure"] = {
                **dict(generated_profile.get("adaptive_exposure") or {}),
                **dict(existing_profile.get("adaptive_exposure") or {}),
            }
            adaptive = generated_profile["adaptive_exposure"]
            generated_adaptive = JETSON_CAMERA_PROFILES[profile_id]["adaptive_exposure"]
            existing_adaptive = dict(existing_profile.get("adaptive_exposure") or {})
            controller_changed = (
                existing_adaptive.get("control_name") is not None
                and existing_adaptive.get("control_name") != generated_adaptive.get("control_name")
            )
            if controller_changed:
                for key in JETSON_ADAPTIVE_EXPOSURE_CALIBRATION_KEYS:
                    if key in generated_adaptive:
                        adaptive[key] = generated_adaptive[key]
            existing_controls = dict(existing_profile.get("uvc_controls") or {})
            stale_elp_startup = (
                profile_id == "jetson_16mp_usb_720p25_mjpg"
                and (
                    existing_adaptive.get("initial_exposure") in {5, 12, 25, 100}
                    or existing_controls.get("exposure_time_absolute") == 250
                    or existing_adaptive.get("scene_target_luma") != 95
                    or existing_adaptive.get("face_target_luma") != 105
                )
            )
            if stale_elp_startup:
                adaptive["initial_exposure"] = generated_adaptive["initial_exposure"]
                for control_name in ("gain", "exposure_time_absolute"):
                    generated_profile["uvc_controls"][control_name] = JETSON_CAMERA_PROFILES[
                        profile_id
                    ]["uvc_controls"][control_name]
            manual_test_shutter = existing_controls.get("exposure_time_absolute")
            stale_arducam_manual_test = (
                profile_id == "jetson_arducam_b0497_1080p60_yuyv"
                and existing_adaptive.get("enabled") is False
                and "immediate_subject_shutter_restore" not in existing_adaptive
                and existing_controls.get("gain") == 100
                and isinstance(manual_test_shutter, (int, float))
                and 5 <= int(manual_test_shutter) <= 35
            )
            if stale_arducam_manual_test:
                # The first 5..35 physical experiment explicitly disabled the
                # old controller. Promote the newly requested gradual policy
                # once; subsequent user toggles retain the new policy marker.
                adaptive["enabled"] = True
            for key in JETSON_ADAPTIVE_EXPOSURE_POLICY_KEYS:
                if key in generated_adaptive:
                    adaptive[key] = generated_adaptive[key]
            for key in JETSON_ADAPTIVE_EXPOSURE_REMOVED_KEYS:
                adaptive.pop(key, None)
            adaptive["firmware_low_light_available"] = bool(
                generated_adaptive["firmware_low_light_available"]
            )
            if adaptive.get("enabled"):
                controls = generated_profile["uvc_controls"]
                controls[str(adaptive["firmware_low_light_auto_control"])] = int(
                    adaptive["firmware_low_light_manual_exposure_value"]
                )
                controls[str(adaptive["firmware_low_light_backlight_control"])] = int(
                    adaptive["firmware_low_light_normal_backlight_value"]
                )
                control_name = str(adaptive["control_name"])
                generated_controls = JETSON_CAMERA_PROFILES[profile_id]["uvc_controls"]
                controls["power_line_frequency"] = int(
                    generated_controls["power_line_frequency"]
                )
                if profile_id == "jetson_16mp_usb_720p25_mjpg":
                    # Saturation is a physical-camera baseline, not a learned
                    # exposure calibration. Apply it deterministically when
                    # regenerating an existing Jetson runtime config.
                    controls["saturation"] = int(generated_controls["saturation"])
                if control_name != "exposure_time_absolute":
                    controls["exposure_time_absolute"] = int(
                        generated_controls["exposure_time_absolute"]
                    )
                control_value = int(controls.get(control_name, adaptive["initial_exposure"]))
                if not int(adaptive["min_exposure"]) <= control_value <= int(adaptive["max_exposure"]):
                    control_value = int(adaptive["initial_exposure"])
                controls[control_name] = control_value
            for key in ("flip_vertical", "flip_horizontal"):
                if key in existing_profile:
                    generated_profile[key] = bool(existing_profile[key])
    output_config_path.parent.mkdir(parents=True, exist_ok=True)
    output_config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_config_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Jetson-local TensorRT engine for the YOLO detector.")
    parser.add_argument("--model", default="yolo26n.pt", help="Source YOLO .pt model path.")
    parser.add_argument("--output", help="Destination .engine path. Defaults beside the source model.")
    parser.add_argument("--imgsz", type=_positive_int, default=800, help="Export image size.")
    parser.add_argument("--batch", type=_positive_int, default=2, help="Maximum TensorRT batch size.")
    parser.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace size in GiB.")
    parser.add_argument("--static", dest="dynamic", action="store_false", help="Build a static-shape engine.")
    parser.add_argument("--force", action="store_true", help="Rebuild even when the output engine already exists.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose export logging.")
    parser.add_argument("--write-config", action="store_true", help="Write an ignored Jetson runtime config.")
    parser.add_argument("--base-config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--config-output", type=Path, default=DEFAULT_LOCAL_CONFIG_PATH)
    parser.add_argument("--face-det-size", type=_positive_int, default=320)
    parser.add_argument(
        "--no-jetson-camera-profiles",
        dest="jetson_camera_profiles",
        action="store_false",
        help="Do not add Jetson V4L2 camera profiles to the generated runtime config.",
    )
    parser.set_defaults(dynamic=True)
    parser.set_defaults(jetson_camera_profiles=True)
    return parser.parse_args()


def main() -> int:
    try:
        args = parse_args()
        engine_path = _export_engine(args)
        if args.write_config:
            config_path = write_runtime_config(
                base_config_path=args.base_config,
                output_config_path=args.config_output,
                engine_path=engine_path,
                face_det_size=args.face_det_size,
                jetson_camera_profiles=bool(args.jetson_camera_profiles),
            )
            print(f"runtime config ready: {config_path}")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
