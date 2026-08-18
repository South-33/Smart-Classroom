from __future__ import annotations

import argparse
import copy
import json
import os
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


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.pipeline_contract import (  # noqa: E402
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

DEFAULT_LOCAL_CONFIG_PATH = ROOT_DIR / ".codex" / "jetson_production_config.json"
DEFAULT_ADAFACE_ENGINE_PATH = ROOT_DIR / "adaface_ir101_webface12m_fp16.engine"
JETSON_DETECTOR_MAX_SIDE = CANONICAL_DETECTOR_MAX_SIDE
JETSON_CAMERA_DEVICE_PROFILES = {
    "16MP USB Camera": "jetson_16mp_usb_720p25_mjpg",
    "Arducam B0497": "jetson_arducam_b0497_1080p60_yuyv",
}
JETSON_CAMERA_PROFILES = {
    "jetson_16mp_usb_720p25_mjpg": {
        "role": "inside_cam",
        "preferred_backend_order": ["V4L2", "DEFAULT"],
        "preferred_resolutions": [[1920, 1080], [1280, 720], [2320, 1744], [640, 480]],
        "preferred_fps": [30, 25, 20, 15],
        "prefer_mjpeg": True,
        "gstreamer_mjpeg_decode": True,
        "fps": 30,
        "forced_fps": 30,
        "exposure": None,
        "backlight_compensation": 0,
        "uvc_controls": {
            "auto_exposure": 1,
            "exposure_dynamic_framerate": 0,
            # Start at the sensor's zero-gain baseline and let the controller
            # spend shutter before adding gain. The installed-room sweep found
            # materially lower temporal noise at gain zero.
            "exposure_time_absolute": 20,
            "brightness": 0,
            "contrast": 32,
            "saturation": 100,
            "hue": 0,
            "gamma": 100,
            "white_balance_automatic": 1,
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
            # At 30 FPS, a 10 ms shutter is substantially sharper than the
            # old 25/31.3 ms policy and aligns with the 50 Hz indoor lighting
            # half-cycle. Spend the calibrated gain range after reaching it;
            # only at maximum gain may darkness extend toward the 20 ms
            # emergency ceiling, which also stays aligned to 50 Hz lighting.
            "target_shutter_exposure": 100,
            "max_shutter_exposure": 200,
            # The ELP applies shutter changes several frames late. Jumping a
            # newly seen person directly from a short empty-scene shutter to
            # 250 caused the observed dark/white pumping cycle.
            "immediate_subject_shutter_restore": False,
            # Meter people while present, then return to the room after a
            # short dropout hold. Indefinite subject_hold kept a bright-doorway
            # correction after the person left and stranded the empty room dark.
            "metering_mode": "subject_priority",
            # The reviewed physical sweep selected 105 as the best face
            # midtone for this sensor. Shutter/gain remain actuators, not the
            # learned objective.
            "face_target_luma": 105,
            "person_target_luma": 95,
            # Keep the darker occupied part of the empty room visible enough
            # for YOLO to acquire a person. A detected face/person switches to
            # the subject targets above, where highlight protection remains
            # authoritative.
            "scene_target_luma": 115,
            "deadband_luma": 8,
            "update_interval_seconds": 0.2,
            # Ride through brief detector/tracker gaps without switching the
            # metering objective and visibly pumping exposure.
            "subject_hold_seconds": 2.0,
            "filter_speed": 0.40,
            # Ordinary brightening and darkening use the same damped response.
            # Facial clipping still bypasses this filter for immediate safety.
            "darken_filter_speed": 0.40,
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
            # The bright windows dominate the upper half of this view. Meter
            # its darker quartile so the seating area cannot remain too dark
            # for YOLO merely because the windows are already bright.
            "scene_meter_percentile": 25.0,
            # Window clipping is acceptable while acquiring a subject. Face
            # clipping has its own stricter guard once a person is available.
            "clipped_fraction_limit": 0.25,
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
            # Live 8 ms sweep: p45 luma = 0.9874 * gain + 62.075
            # (R^2 0.99996). Gain zero is therefore the sensor's 1x baseline,
            # equivalent to about 63 gain-control steps for ratio updates.
            "control_response_offset": 63.0,
            # Physical traces show the ELP response arriving roughly 0.7-0.8s
            # after a UVC shutter write. Leave margin for the transition itself
            # to finish before treating another captured frame as feedback.
            "post_write_settle_seconds": 1.20,
            # A face ROI can move abruptly as SCRFD hands off to the projected
            # ByteTrack prior. Require sustained evidence before reversing an
            # ELP shutter correction; facial clipping may still darken at once.
            "direction_hold_seconds": 2.50,
            "face_meter_inset_ratio": 0.15,
        },
        "flip_vertical": False,
        "flip_horizontal": False,
    },
    "jetson_arducam_b0497_1080p60_yuyv": {
        "role": "outside_cam",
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
            # Freeze walking faces with an 8 ms normal shutter, then spend
            # gain. Only after gain reaches its ceiling may darkness extend
            # toward 18 ms; genuinely darker scenes may still use the
            # explicitly degraded firmware low-light fallback below.
            "target_shutter_exposure": 80,
            "max_shutter_exposure": 180,
            # A newly detected dark face walks toward the normal target while
            # re-metering instead of flashing straight to the ceiling.
            "immediate_subject_shutter_restore": False,
            # Outside faces are backlit by the sky. Meter the background only
            # and exclude tracked people so a dark silhouette cannot brighten
            # an already clipped scene.
            "metering_mode": "scene",
            # Outdoor faces are much darker than the sky. The reviewed
            # exposure-130/150 frames kept faces usable while deliberately
            # clipping the background. Anchor the darker quarter of the
            # background near that reference instead of protecting the sky.
            "face_target_luma": 70,
            "person_target_luma": 70,
            # The first live target settled around p25 195. Raising the
            # objective to 225 makes the accepted face-first result about 15%
            # brighter without pinning the darker-quarter statistic at white.
            "scene_target_luma": 225,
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
            "scene_meter_percentile": 25.0,
            # The accepted reference clips roughly 45-58% of background
            # pixels. Only a more severe washout should override the midtone
            # objective and force the camera darker.
            "clipped_fraction_limit": 0.68,
            "clipped_step_ratio": 0.90,
            # Manual gain/shutter remains the normal path. At its physical
            # ceiling, a persistently dark scene may hand control to the
            # Arducam firmware's verified auto+BLC low-light mode; ambient
            # recovery hands control back to this controller.
            "firmware_low_light_available": True,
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
            # Live gain sweep at 8 ms: fitted gamma 0.610, inverse response
            # 1.639372 with R^2 0.993683. Gain 300 produced p25 luma 224 for
            # the unchanged production target of 225.
            "exposure_response_power": 1.639372,
            "post_write_settle_seconds": 0.20,
            "face_meter_inset_ratio": 0.15,
        },
        "flip_vertical": False,
        "flip_horizontal": False,
    },
}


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

    default_model = (
        CANONICAL_DETECTOR_SOURCE
        if args.task == CANONICAL_YOLO_TASK
        else "pipeline/models/person/yolo26n-pose.pt"
    )
    model_path = Path(args.model or default_model)
    output_path = Path(args.output) if args.output else model_path.with_suffix(".engine")
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    if output_path.exists() and not args.force:
        print(f"engine already exists: {output_path}")
        print("pass --force to rebuild it")
        return output_path

    model = YOLO(str(model_path), task=args.task)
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
    yolo_task: str,
    face_det_size: int,
    detector_max_side: int = JETSON_DETECTOR_MAX_SIDE,
    jetson_camera_profiles: bool = True,
) -> Path:
    payload = json.loads(base_config_path.read_text(encoding="utf-8"))
    if int(payload.get("version") or 0) != 1:
        raise ValueError(
            f"{base_config_path} is not a production config; "
            "run pipeline/migrate_config.py once"
        )
    existing_payload: dict[str, Any] = {}
    if output_config_path.exists():
        try:
            candidate = json.loads(output_config_path.read_text(encoding="utf-8"))
            if int(candidate.get("version") or 0) == 1:
                existing_payload = candidate
        except (OSError, ValueError, TypeError):
            pass

    base_dir = base_config_path.resolve().parent
    model = payload.setdefault("model", {})
    adaface_path = model.get("adaface_model_path")
    if adaface_path:
        path = Path(str(adaface_path)).expanduser()
        if not path.is_absolute():
            model["adaface_model_path"] = str((base_dir / path).resolve())
    adaface_manifest = DEFAULT_ADAFACE_ENGINE_PATH.with_suffix(
        DEFAULT_ADAFACE_ENGINE_PATH.suffix + ".json"
    )
    model["adaface_engine_path"] = (
        str(DEFAULT_ADAFACE_ENGINE_PATH.resolve())
        if DEFAULT_ADAFACE_ENGINE_PATH.is_file() and adaface_manifest.is_file()
        else None
    )
    model["yolo_model"] = str(engine_path)
    model["yolo_task"] = yolo_task
    model["detector_max_side"] = int(detector_max_side)
    if yolo_task == CANONICAL_YOLO_TASK:
        model["tracker"] = str((ROOT_DIR / CANONICAL_TRACKER_CONFIG).resolve())
        model["topdown_pose_model"] = str(
            (ROOT_DIR / CANONICAL_TOPDOWN_POSE_MODEL_SOURCE).resolve()
        )
        model["topdown_pose_input"] = list(CANONICAL_TOPDOWN_POSE_INPUT)
        model["topdown_detect_every"] = CANONICAL_TOPDOWN_DETECT_EVERY
        model["topdown_pose_schedule"] = CANONICAL_TOPDOWN_POSE_SCHEDULE
        model["topdown_pose_cache_frames"] = CANONICAL_TOPDOWN_POSE_CACHE_FRAMES
        model["topdown_adaptive_confirm"] = CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM
    else:
        # Explicit pose-task builds are rollback artifacts; never leave the
        # top-down wrapper enabled around a pose detector.
        model["topdown_pose_model"] = None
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
            # Device-local UVC calibration belongs to the Jetson. Preserve it
            # across source deploys while code-owned policy remains current.
            generated_controls = dict(generated_profile.get("uvc_controls") or {})
            existing_controls = dict(existing_profile.get("uvc_controls") or {})
            generated_adaptive = dict(generated_profile.get("adaptive_exposure") or {})
            # Exposure mode and BLC are policy controls, not calibration.  An
            # older Jetson config may contain the values used while firmware
            # low-light mode was active; carrying those values forward starts
            # the controller with a contradictory shadow state.  Preserve
            # physical tuning, but always regenerate these two mode controls
            # from the current production profile.
            policy_controls = {
                str(generated_adaptive.get("firmware_low_light_auto_control") or ""),
                str(generated_adaptive.get("firmware_low_light_backlight_control") or ""),
            }
            generated_profile["uvc_controls"] = {
                **generated_controls,
                **{
                    name: value
                    for name, value in existing_controls.items()
                    if name not in policy_controls
                },
            }
            existing_adaptive = dict(existing_profile.get("adaptive_exposure") or {})
            adaptive = generated_profile["adaptive_exposure"]
            for key in (
                "initial_exposure",
                "min_exposure",
                "max_exposure",
                "exposure_response_power",
            ):
                if key in existing_adaptive:
                    adaptive[key] = existing_adaptive[key]
            if profile_id == "jetson_16mp_usb_720p25_mjpg":
                # Gain floor and startup value are current low-noise policy,
                # not device calibration. Do not let an older generated file
                # preserve the retired gain-25 floor across deployment.
                adaptive["initial_exposure"] = generated_adaptive["initial_exposure"]
                adaptive["min_exposure"] = generated_adaptive["min_exposure"]
                generated_profile["uvc_controls"]["gain"] = int(
                    generated_controls["gain"]
                )
            # Persisted physical calibration must not bypass current safety
            # bounds. This is especially important for shutter: an older
            # saved value of 25 otherwise survives after the production
            # policy tightens the motion-safe ceiling to 15.
            controls = generated_profile["uvc_controls"]
            for control_key, minimum_key, maximum_key in (
                (
                    adaptive.get("control_name"),
                    "min_exposure",
                    "max_exposure",
                ),
                (
                    adaptive.get("shutter_control_name"),
                    "min_shutter_exposure",
                    "max_shutter_exposure",
                ),
            ):
                if (
                    control_key
                    and control_key in controls
                    and adaptive.get(minimum_key) is not None
                    and adaptive.get(maximum_key) is not None
                ):
                    controls[control_key] = max(
                        int(adaptive[minimum_key]),
                        min(int(adaptive[maximum_key]), int(controls[control_key])),
                    )
            for key in ("flip_vertical", "flip_horizontal"):
                if key in existing_profile:
                    generated_profile[key] = bool(existing_profile[key])

    output_config_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_config_path.with_suffix(
        output_config_path.suffix + f".{os.getpid()}.tmp"
    )
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output_config_path)
    return output_config_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a Jetson-local TensorRT engine for YOLO detect or pose."
    )
    parser.add_argument(
        "--task",
        choices=("detect", "pose"),
        default=CANONICAL_YOLO_TASK,
        help="Ultralytics task. Defaults to the canonical detect + RTMPose pipeline; pose is a rollback/ablation build.",
    )
    parser.add_argument(
        "--model",
        help="Source YOLO .pt model path. Defaults from --task.",
    )
    parser.add_argument("--output", help="Destination .engine path. Defaults beside the source model.")
    parser.add_argument("--imgsz", type=_positive_int, default=800, help="Export image size.")
    parser.add_argument("--batch", type=_positive_int, default=2, help="Maximum TensorRT batch size.")
    parser.add_argument("--workspace", type=float, default=2.0, help="TensorRT workspace size in GiB.")
    parser.add_argument("--static", dest="dynamic", action="store_false", help="Build a static-shape engine.")
    parser.add_argument("--force", action="store_true", help="Rebuild even when the output engine already exists.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose export logging.")
    parser.add_argument("--write-config", action="store_true", help="Write the ignored Jetson production config.")
    parser.add_argument("--base-config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--config-output", type=Path, default=DEFAULT_LOCAL_CONFIG_PATH)
    parser.add_argument("--face-det-size", type=_positive_int, default=CANONICAL_FACE_DET_SIZE[0])
    parser.add_argument(
        "--detector-max-side",
        type=_positive_int,
        default=JETSON_DETECTOR_MAX_SIDE,
        help="Maximum runtime detector side length; 640 is the validated Jetson setting.",
    )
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
                yolo_task=args.task,
                face_det_size=args.face_det_size,
                detector_max_side=args.detector_max_side,
                jetson_camera_profiles=bool(args.jetson_camera_profiles),
            )
            print(f"production config ready: {config_path}")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
