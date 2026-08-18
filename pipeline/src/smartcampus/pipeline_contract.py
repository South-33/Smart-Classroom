from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


CANONICAL_DETECTOR_MODEL_STEM = "yolo26n"
CANONICAL_DETECTOR_SOURCE = "pipeline/models/person/yolo26n.pt"
CANONICAL_YOLO_TASK = "detect"
CANONICAL_DETECTOR_MAX_SIDE = 640
CANONICAL_TRACKER_CONFIG = "pipeline/config/fasttrack_live.yaml"
CANONICAL_TOPDOWN_POSE_MODEL_NAME = "rtmpose-t-body7-256x192.onnx"
CANONICAL_TOPDOWN_POSE_MODEL_SOURCE = (
    f"pipeline/models/person/{CANONICAL_TOPDOWN_POSE_MODEL_NAME}"
)
CANONICAL_TOPDOWN_POSE_INPUT = (192, 256)
CANONICAL_TOPDOWN_DETECT_EVERY = 2
CANONICAL_TOPDOWN_POSE_SCHEDULE = "skip"
CANONICAL_TOPDOWN_POSE_CACHE_FRAMES = 2
CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM = True
CANONICAL_ADAFACE_MODEL_NAME = "adaface_ir101_webface12m.pt"
CANONICAL_ADAFACE_MODEL_SOURCE = f"pipeline/models/face/{CANONICAL_ADAFACE_MODEL_NAME}"
CANONICAL_FACE_DET_SIZE = (320, 320)
CANONICAL_FACE_PATH_MODE = "pose"


def detector_model_matches_contract(model_path: str | Path | None) -> bool:
    """Accept the portable detector and its same-stem Jetson TensorRT engine."""
    if model_path is None:
        return False
    return Path(str(model_path)).stem.lower() == CANONICAL_DETECTOR_MODEL_STEM


def tracker_config_matches_contract(tracker_path: str | Path | None) -> bool:
    if tracker_path is None:
        return False
    return Path(str(tracker_path)).name.lower() == Path(CANONICAL_TRACKER_CONFIG).name.lower()


def topdown_pose_model_matches_contract(model_path: str | Path | None) -> bool:
    if model_path is None:
        return False
    return Path(str(model_path)).name.lower() == CANONICAL_TOPDOWN_POSE_MODEL_NAME.lower()


def adaface_model_matches_contract(model_path: str | Path | None) -> bool:
    if model_path is None:
        return False
    return Path(str(model_path)).name.lower() == CANONICAL_ADAFACE_MODEL_NAME


def canonical_pipeline_issues(
    *,
    yolo_model: str | Path | None,
    yolo_task: str | None,
    detector_max_side: int | None,
    tracker: str | Path | None,
    topdown_pose_model: str | Path | None,
    topdown_pose_input: tuple[int, int] | list[int] | None,
    topdown_detect_every: int | None,
    topdown_pose_schedule: str | None,
    topdown_pose_cache_frames: int | None,
    topdown_adaptive_confirm: bool | None,
    adaface_model_path: str | Path | None,
    face_det_size: tuple[int, int] | list[int] | None = None,
    face_path_mode: str | None = None,
) -> list[str]:
    issues: list[str] = []
    if not detector_model_matches_contract(yolo_model):
        issues.append(
            f"detector model must be the {CANONICAL_DETECTOR_MODEL_STEM} family "
            "(.pt locally or same-stem .engine on Jetson)"
        )
    if str(yolo_task or "").strip().lower() != CANONICAL_YOLO_TASK:
        issues.append(f"yolo task must be {CANONICAL_YOLO_TASK!r}")
    if int(detector_max_side or 0) != CANONICAL_DETECTOR_MAX_SIDE:
        issues.append(f"detector_max_side must be {CANONICAL_DETECTOR_MAX_SIDE}")
    if not tracker_config_matches_contract(tracker):
        issues.append(f"tracker must be {CANONICAL_TRACKER_CONFIG!r}")
    if not topdown_pose_model_matches_contract(topdown_pose_model):
        issues.append(f"topdown pose model must be {CANONICAL_TOPDOWN_POSE_MODEL_NAME!r}")
    if tuple(int(value) for value in (topdown_pose_input or ())) != CANONICAL_TOPDOWN_POSE_INPUT:
        issues.append(f"topdown_pose_input must be {list(CANONICAL_TOPDOWN_POSE_INPUT)}")
    if int(topdown_detect_every or 0) != CANONICAL_TOPDOWN_DETECT_EVERY:
        issues.append(f"topdown_detect_every must be {CANONICAL_TOPDOWN_DETECT_EVERY}")
    if str(topdown_pose_schedule or "").strip().lower() != CANONICAL_TOPDOWN_POSE_SCHEDULE:
        issues.append(f"topdown_pose_schedule must be {CANONICAL_TOPDOWN_POSE_SCHEDULE!r}")
    if int(topdown_pose_cache_frames if topdown_pose_cache_frames is not None else -1) != CANONICAL_TOPDOWN_POSE_CACHE_FRAMES:
        issues.append(f"topdown_pose_cache_frames must be {CANONICAL_TOPDOWN_POSE_CACHE_FRAMES}")
    if bool(topdown_adaptive_confirm) is not CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM:
        issues.append(f"topdown_adaptive_confirm must be {CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM}")
    if not adaface_model_matches_contract(adaface_model_path):
        issues.append(f"AdaFace model must be {CANONICAL_ADAFACE_MODEL_NAME!r}")
    if face_det_size is not None and tuple(int(value) for value in face_det_size) != CANONICAL_FACE_DET_SIZE:
        issues.append(f"face_det_size must be {list(CANONICAL_FACE_DET_SIZE)}")
    if face_path_mode is not None and str(face_path_mode).strip().lower() != CANONICAL_FACE_PATH_MODE:
        issues.append(f"recognition face_path_mode must be {CANONICAL_FACE_PATH_MODE!r}")
    return issues


def assert_canonical_pipeline(
    *,
    yolo_model: str | Path | None,
    yolo_task: str | None,
    detector_max_side: int | None,
    tracker: str | Path | None,
    topdown_pose_model: str | Path | None,
    topdown_pose_input: tuple[int, int] | list[int] | None,
    topdown_detect_every: int | None,
    topdown_pose_schedule: str | None,
    topdown_pose_cache_frames: int | None,
    topdown_adaptive_confirm: bool | None,
    adaface_model_path: str | Path | None,
    face_det_size: tuple[int, int] | list[int] | None = None,
    face_path_mode: str | None = None,
) -> None:
    issues = canonical_pipeline_issues(
        yolo_model=yolo_model,
        yolo_task=yolo_task,
        detector_max_side=detector_max_side,
        tracker=tracker,
        topdown_pose_model=topdown_pose_model,
        topdown_pose_input=topdown_pose_input,
        topdown_detect_every=topdown_detect_every,
        topdown_pose_schedule=topdown_pose_schedule,
        topdown_pose_cache_frames=topdown_pose_cache_frames,
        topdown_adaptive_confirm=topdown_adaptive_confirm,
        adaface_model_path=adaface_model_path,
        face_det_size=face_det_size,
        face_path_mode=face_path_mode,
    )
    if issues:
        raise ValueError("Non-canonical SmartCampus pipeline: " + "; ".join(issues))


def contract_payload() -> dict[str, Any]:
    return {
        "detector": {
            "model_family": CANONICAL_DETECTOR_MODEL_STEM,
            "portable_model": CANONICAL_DETECTOR_SOURCE,
            "task": CANONICAL_YOLO_TASK,
            "detector_max_side": CANONICAL_DETECTOR_MAX_SIDE,
        },
        "tracking_pose": {
            "tracker": CANONICAL_TRACKER_CONFIG,
            "pose_model": CANONICAL_TOPDOWN_POSE_MODEL_SOURCE,
            "pose_input": list(CANONICAL_TOPDOWN_POSE_INPUT),
            "detect_every": CANONICAL_TOPDOWN_DETECT_EVERY,
            "pose_schedule": CANONICAL_TOPDOWN_POSE_SCHEDULE,
            "pose_cache_frames": CANONICAL_TOPDOWN_POSE_CACHE_FRAMES,
            "adaptive_confirm": CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM,
        },
        "face": {
            "det_size": list(CANONICAL_FACE_DET_SIZE),
        },
        "recognition": {
            "embedding_model": CANONICAL_ADAFACE_MODEL_SOURCE,
            "face_path_mode": CANONICAL_FACE_PATH_MODE,
            "note": "RTMPose supplies the production face crop; SCRFD is reserved for guided enrollment.",
        },
    }


def _read_config(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("config must contain a JSON object")
    return payload


def check_config_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    model = payload.get("model") if isinstance(payload.get("model"), Mapping) else {}
    recognition = payload.get("recognition") if isinstance(payload.get("recognition"), Mapping) else {}
    face_path_mode = recognition.get("face_path_mode", CANONICAL_FACE_PATH_MODE)
    issues = canonical_pipeline_issues(
        yolo_model=model.get("yolo_model"),
        yolo_task=model.get("yolo_task"),
        detector_max_side=model.get("detector_max_side"),
        tracker=model.get("tracker"),
        topdown_pose_model=model.get("topdown_pose_model"),
        topdown_pose_input=model.get("topdown_pose_input"),
        topdown_detect_every=model.get("topdown_detect_every"),
        topdown_pose_schedule=model.get("topdown_pose_schedule"),
        topdown_pose_cache_frames=model.get("topdown_pose_cache_frames"),
        topdown_adaptive_confirm=model.get("topdown_adaptive_confirm"),
        adaface_model_path=model.get("adaface_model_path"),
        face_det_size=model.get("face_det_size"),
        face_path_mode=face_path_mode,
    )
    return {
        "canonical": not issues,
        "issues": issues,
        "effective": {
            "yolo_model": model.get("yolo_model"),
            "yolo_task": model.get("yolo_task"),
            "detector_max_side": model.get("detector_max_side"),
            "tracker": model.get("tracker"),
            "topdown_pose_model": model.get("topdown_pose_model"),
            "topdown_pose_input": model.get("topdown_pose_input"),
            "topdown_detect_every": model.get("topdown_detect_every"),
            "topdown_pose_schedule": model.get("topdown_pose_schedule"),
            "topdown_pose_cache_frames": model.get("topdown_pose_cache_frames"),
            "topdown_adaptive_confirm": model.get("topdown_adaptive_confirm"),
            "adaface_model_path": model.get("adaface_model_path"),
            "face_det_size": model.get("face_det_size"),
            "face_path_mode": face_path_mode,
        },
        "expected": contract_payload(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Show and validate the canonical SmartCampus detector/recognition pipeline contract."
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    result = check_config_payload(_read_config(args.config))
    print(json.dumps(result, indent=2))
    return 0 if result["canonical"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
