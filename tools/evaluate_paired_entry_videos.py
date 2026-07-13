from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smartcampus.config import default_app_config  # noqa: E402
from smartcampus.doorway_sim import load_scene  # noqa: E402
from smartcampus.entry_classifier import FEATURE_NAMES  # noqa: E402
from tools.evaluate_entry_classifier_video import evaluate_clip  # noqa: E402


def parse_args() -> argparse.Namespace:
    defaults = default_app_config()
    parser = argparse.ArgumentParser(description="Shadow-evaluate one synchronized outside/inside doorway recording pair.")
    parser.add_argument("--outside", type=Path, required=True)
    parser.add_argument("--inside", type=Path, required=True)
    parser.add_argument("--expected", choices=("entry", "not_entry"), required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output" / "entry_classifier" / "paired_real_video_report.json")
    parser.add_argument("--yolo-model", default=defaults.model.yolo_model)
    parser.add_argument("--tracker", default=defaults.model.tracker)
    parser.add_argument("--conf", type=float, default=defaults.model.person_confidence)
    parser.add_argument("--detector-iou", type=float, default=defaults.model.detector_iou)
    parser.add_argument("--detector-max-side", type=int, default=defaults.model.detector_max_side)
    parser.add_argument("--lost-tail-frames", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene = load_scene(args.scene)
    model = joblib.load(args.model)
    feature_index = {name: index for index, name in enumerate(FEATURE_NAMES)}
    outside_camera = next(camera for camera in scene.cameras if camera.role == "hall_facing")
    inside_camera = next(camera for camera in scene.cameras if camera.role == "inside_facing")
    shared = {
        "model_payload": model,
        "yolo_model": args.yolo_model,
        "tracker_name": args.tracker,
        "confidence": args.conf,
        "detector_iou": args.detector_iou,
        "detector_max_side": args.detector_max_side,
        "feature_index": feature_index,
        "lost_tail_frames": args.lost_tail_frames,
    }
    outside = evaluate_clip(
        name="outside",
        path=args.outside,
        expected=args.expected,
        sample_params=_camera_params(scene, outside_camera, fov_deg=88.0),
        **shared,
    )
    inside = evaluate_clip(
        name="inside",
        path=args.inside,
        expected=args.expected,
        sample_params=_camera_params(scene, inside_camera, fov_deg=80.0),
        **shared,
    )
    pending = outside["classifier_main_probability"] is not None
    confirmation = inside["classifier_main_inside_confirmation"] or {}
    confirmed = pending and bool(confirmation.get("confirmed"))
    expected_confirmed = args.expected == "entry"
    report = {
        "mode": "shadow_only",
        "limitations": [
            "clips must be synchronized views of the same physical episode",
            "this replay checks bbox episode evidence but not cross-camera face identity handoff",
            "no attendance state is modified",
        ],
        "expected": args.expected,
        "outside_pending": pending,
        "inside_confirmation": confirmation,
        "confirmed_entry": confirmed,
        "correct": confirmed == expected_confirmed,
        "outside": outside,
        "inside": inside,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"expected={args.expected} pending={pending} confirmed={confirmed} "
        f"correct={report['correct']} report={args.output}"
    )


def _camera_params(scene, camera, *, fov_deg: float) -> dict:
    return {
        "fov_deg": fov_deg,
        "camera_x": camera.position[0],
        "camera_y": camera.position[1],
        "camera_height": camera.position[2],
        "camera_yaw_deg": camera.yaw_deg,
        "camera_pitch_deg": camera.pitch_deg,
        "door_center_x": scene.door.center[0],
        "door_width": scene.door.width,
        "entry_commit_y": scene.entry_commit_y,
    }


if __name__ == "__main__":
    main()
