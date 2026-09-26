from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


CANONICAL_DETECTOR_MODEL_STEM = "yolo26n"
CANONICAL_DETECTOR_SOURCE = "pipeline/src/smartcampus/person/models/yolo26n.pt"
CANONICAL_YOLO_TASK = "detect"
CANONICAL_DETECTOR_MAX_SIDE = 640
CANONICAL_TRACKER_CONFIG = "pipeline/src/smartcampus/person/sfsort.yaml"
CANONICAL_TOPDOWN_POSE_BACKEND = "yolo_pose_frame"
CANONICAL_TOPDOWN_POSE_MODEL_NAME = "yolo26n-pose.pt"
CANONICAL_TOPDOWN_POSE_MODEL_SOURCE = (
    f"pipeline/src/smartcampus/person/models/{CANONICAL_TOPDOWN_POSE_MODEL_NAME}"
)
CANONICAL_TOPDOWN_POSE_ENGINE = "yolo26n-pose.engine"
CANONICAL_TOPDOWN_POSE_INPUT = (640, 384)
CANONICAL_TOPDOWN_POSE_ENGINE_BATCH = 2
CANONICAL_TOPDOWN_POSE_ENGINE_DYNAMIC = True
CANONICAL_TOPDOWN_DETECT_EVERY = 1
CANONICAL_TOPDOWN_POSE_SCHEDULE = "all"
CANONICAL_TOPDOWN_POSE_CACHE_FRAMES = 2
CANONICAL_TOPDOWN_ADAPTIVE_CONFIRM = True
CANONICAL_ADAFACE_MODEL_NAME = "adaface_ir101_webface12m.pt"
CANONICAL_ADAFACE_MODEL_SOURCE = (
    f"pipeline/src/smartcampus/face/models/{CANONICAL_ADAFACE_MODEL_NAME}"
)
CANONICAL_FACE_DET_SIZE = (320, 320)
CANONICAL_FACE_PATH_MODE = "pose"
CANONICAL_ANTI_SPOOF_ENABLED = True
CANONICAL_ANTI_SPOOF_MODE = "enforce"
CANONICAL_ANTI_SPOOF_MODEL = "minifas_v2"
CANONICAL_ANTI_SPOOF_MODEL_SOURCE = (
    "pipeline/src/smartcampus/face/models/minifasnetv2.onnx"
)
CANONICAL_ANTI_SPOOF_RUNTIME = "tensorrt"
CANONICAL_ANTI_SPOOF_ENGINE = "minifasnetv2_fp16.engine"
CANONICAL_ANTI_SPOOF_CROP_SCALE = 2.7
CANONICAL_ANTI_SPOOF_INPUT_SIZE = (80, 80)
CANONICAL_ANTI_SPOOF_MAX_BATCH = 6
CANONICAL_ANTI_SPOOF_LIVE_THRESHOLD = 0.95
CANONICAL_ANTI_SPOOF_SPOOF_THRESHOLD = 0.995
CANONICAL_ANTI_SPOOF_CONFIRM_HITS = 2
CANONICAL_ANTI_SPOOF_RETRY_MS = 150.0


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


def topdown_pose_engine_matches_contract(engine_path: str | Path | None) -> bool:
    if engine_path is None:
        return False
    return Path(str(engine_path)).name.lower() == CANONICAL_TOPDOWN_POSE_ENGINE.lower()


def adaface_model_matches_contract(model_path: str | Path | None) -> bool:
    if model_path is None:
        return False
    return Path(str(model_path)).name.lower() == CANONICAL_ADAFACE_MODEL_NAME


def anti_spoof_model_matches_contract(model_path: str | Path | None) -> bool:
    if model_path is None:
        return False
    return Path(str(model_path)).name.lower() == Path(
        CANONICAL_ANTI_SPOOF_MODEL_SOURCE
    ).name.lower()


def anti_spoof_engine_matches_contract(engine_path: str | Path | None) -> bool:
    if engine_path is None:
        return False
    return Path(str(engine_path)).name.lower() == CANONICAL_ANTI_SPOOF_ENGINE.lower()


def canonical_anti_spoof_issues(section: Mapping[str, Any]) -> list[str]:
    """Validate the enforced production PAD contract."""

    issues: list[str] = []
    if bool(section.get("enabled", CANONICAL_ANTI_SPOOF_ENABLED)) is not CANONICAL_ANTI_SPOOF_ENABLED:
        issues.append(f"anti_spoof.enabled must be {CANONICAL_ANTI_SPOOF_ENABLED}")
    if str(section.get("mode", CANONICAL_ANTI_SPOOF_MODE)).strip().lower() != CANONICAL_ANTI_SPOOF_MODE:
        issues.append(f"anti_spoof.mode must be {CANONICAL_ANTI_SPOOF_MODE!r}")
    if str(section.get("model", CANONICAL_ANTI_SPOOF_MODEL)).strip().lower() != CANONICAL_ANTI_SPOOF_MODEL:
        issues.append(f"anti_spoof.model must be {CANONICAL_ANTI_SPOOF_MODEL!r}")
    if not anti_spoof_model_matches_contract(
        section.get("model_path", CANONICAL_ANTI_SPOOF_MODEL_SOURCE)
    ):
        issues.append(
            f"anti-spoof model must be {Path(CANONICAL_ANTI_SPOOF_MODEL_SOURCE).name!r}"
        )
    if str(section.get("runtime", CANONICAL_ANTI_SPOOF_RUNTIME)).strip().lower() != CANONICAL_ANTI_SPOOF_RUNTIME:
        issues.append(f"anti_spoof.runtime must be {CANONICAL_ANTI_SPOOF_RUNTIME!r}")
    if not anti_spoof_engine_matches_contract(
        section.get("engine_path", CANONICAL_ANTI_SPOOF_ENGINE)
    ):
        issues.append(f"anti-spoof engine must be {CANONICAL_ANTI_SPOOF_ENGINE!r}")
    if float(section.get("crop_scale", CANONICAL_ANTI_SPOOF_CROP_SCALE)) != CANONICAL_ANTI_SPOOF_CROP_SCALE:
        issues.append(f"anti_spoof.crop_scale must be {CANONICAL_ANTI_SPOOF_CROP_SCALE}")
    if tuple(int(value) for value in section.get("input_size", CANONICAL_ANTI_SPOOF_INPUT_SIZE)) != CANONICAL_ANTI_SPOOF_INPUT_SIZE:
        issues.append(f"anti_spoof.input_size must be {list(CANONICAL_ANTI_SPOOF_INPUT_SIZE)}")
    if int(section.get("max_batch_size", CANONICAL_ANTI_SPOOF_MAX_BATCH)) != CANONICAL_ANTI_SPOOF_MAX_BATCH:
        issues.append(f"anti_spoof.max_batch_size must be {CANONICAL_ANTI_SPOOF_MAX_BATCH}")
    if float(section.get("live_threshold", CANONICAL_ANTI_SPOOF_LIVE_THRESHOLD)) != CANONICAL_ANTI_SPOOF_LIVE_THRESHOLD:
        issues.append(f"anti_spoof.live_threshold must be {CANONICAL_ANTI_SPOOF_LIVE_THRESHOLD}")
    if float(section.get("spoof_threshold", CANONICAL_ANTI_SPOOF_SPOOF_THRESHOLD)) != CANONICAL_ANTI_SPOOF_SPOOF_THRESHOLD:
        issues.append(f"anti_spoof.spoof_threshold must be {CANONICAL_ANTI_SPOOF_SPOOF_THRESHOLD}")
    if int(section.get("confirm_spoof_hits", CANONICAL_ANTI_SPOOF_CONFIRM_HITS)) != CANONICAL_ANTI_SPOOF_CONFIRM_HITS:
        issues.append(f"anti_spoof.confirm_spoof_hits must be {CANONICAL_ANTI_SPOOF_CONFIRM_HITS}")
    if float(section.get("retry_ms", CANONICAL_ANTI_SPOOF_RETRY_MS)) != CANONICAL_ANTI_SPOOF_RETRY_MS:
        issues.append(f"anti_spoof.retry_ms must be {CANONICAL_ANTI_SPOOF_RETRY_MS}")
    return issues


def canonical_pipeline_issues(
    *,
    yolo_model: str | Path | None,
    yolo_task: str | None,
    detector_max_side: int | None,
    tracker: str | Path | None,
    topdown_pose_backend: str | None,
    topdown_pose_model: str | Path | None,
    topdown_pose_engine_path: str | Path | None,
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
    if str(topdown_pose_backend or "").strip().lower() != CANONICAL_TOPDOWN_POSE_BACKEND:
        issues.append(f"topdown_pose_backend must be {CANONICAL_TOPDOWN_POSE_BACKEND!r}")
    if not topdown_pose_model_matches_contract(topdown_pose_model):
        issues.append(f"topdown pose model must be {CANONICAL_TOPDOWN_POSE_MODEL_NAME!r}")
    if not topdown_pose_engine_matches_contract(topdown_pose_engine_path):
        issues.append(f"topdown pose engine must be {CANONICAL_TOPDOWN_POSE_ENGINE!r}")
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
            "pose_backend": CANONICAL_TOPDOWN_POSE_BACKEND,
            "pose_model": CANONICAL_TOPDOWN_POSE_MODEL_SOURCE,
            "pose_engine": CANONICAL_TOPDOWN_POSE_ENGINE,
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
            "note": "YOLO-pose reuses the detector's 384x640 camera tensor and only decorates detector-owned tracks with landmarks; SCRFD is reserved for guided enrollment.",
        },
        "anti_spoof": {
            "enabled": CANONICAL_ANTI_SPOOF_ENABLED,
            "mode": CANONICAL_ANTI_SPOOF_MODE,
            "model": CANONICAL_ANTI_SPOOF_MODEL,
            "model_path": CANONICAL_ANTI_SPOOF_MODEL_SOURCE,
            "runtime": CANONICAL_ANTI_SPOOF_RUNTIME,
            "engine_path": CANONICAL_ANTI_SPOOF_ENGINE,
            "crop_scale": CANONICAL_ANTI_SPOOF_CROP_SCALE,
            "input_size": list(CANONICAL_ANTI_SPOOF_INPUT_SIZE),
            "max_batch_size": CANONICAL_ANTI_SPOOF_MAX_BATCH,
            "live_threshold": CANONICAL_ANTI_SPOOF_LIVE_THRESHOLD,
            "spoof_threshold": CANONICAL_ANTI_SPOOF_SPOOF_THRESHOLD,
            "confirm_spoof_hits": CANONICAL_ANTI_SPOOF_CONFIRM_HITS,
            "retry_ms": CANONICAL_ANTI_SPOOF_RETRY_MS,
            "note": "PAD is enforced before identity: confirmed two-hit spoofs are blocked, while ambiguous or unavailable evidence fails open. Scores and decisions remain visible in diagnostics.",
        },
        "optional_perception": {
            "passage_enabled": True,
            "passage_mode": "pilot",
            "note": "The anonymous bbox+pose track-sequence Passage successor is the only optional perception path in production.",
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
    anti_spoof = payload.get("anti_spoof") if isinstance(payload.get("anti_spoof"), Mapping) else {}
    passage = payload.get("passage") if isinstance(payload.get("passage"), Mapping) else {}
    face_path_mode = recognition.get("face_path_mode", CANONICAL_FACE_PATH_MODE)
    issues = canonical_pipeline_issues(
        yolo_model=model.get("yolo_model"),
        yolo_task=model.get("yolo_task"),
        detector_max_side=model.get("detector_max_side"),
        tracker=model.get("tracker"),
        topdown_pose_backend=model.get("topdown_pose_backend"),
        topdown_pose_model=model.get("topdown_pose_model"),
        topdown_pose_engine_path=model.get("topdown_pose_engine_path"),
        topdown_pose_input=model.get("topdown_pose_input"),
        topdown_detect_every=model.get("topdown_detect_every"),
        topdown_pose_schedule=model.get("topdown_pose_schedule"),
        topdown_pose_cache_frames=model.get("topdown_pose_cache_frames"),
        topdown_adaptive_confirm=model.get("topdown_adaptive_confirm"),
        adaface_model_path=model.get("adaface_model_path"),
        face_det_size=model.get("face_det_size"),
        face_path_mode=face_path_mode,
    )
    issues.extend(canonical_anti_spoof_issues(anti_spoof))
    if not bool(passage.get("enabled", False)):
        issues.append("passage.enabled must be true for the production Passage pilot")
    if str(passage.get("mode", "")).strip().lower() != "pilot":
        issues.append("passage.mode must be 'pilot'")
    if not str(passage.get("model_path") or "").strip():
        issues.append("passage.model_path must name the live pilot checkpoint")
    return {
        "canonical": not issues,
        "issues": issues,
        "effective": {
            "yolo_model": model.get("yolo_model"),
            "yolo_task": model.get("yolo_task"),
            "detector_max_side": model.get("detector_max_side"),
            "tracker": model.get("tracker"),
            "topdown_pose_backend": model.get("topdown_pose_backend"),
            "topdown_pose_model": model.get("topdown_pose_model"),
            "topdown_pose_engine_path": model.get("topdown_pose_engine_path"),
            "topdown_pose_input": model.get("topdown_pose_input"),
            "topdown_detect_every": model.get("topdown_detect_every"),
            "topdown_pose_schedule": model.get("topdown_pose_schedule"),
            "topdown_pose_cache_frames": model.get("topdown_pose_cache_frames"),
            "topdown_adaptive_confirm": model.get("topdown_adaptive_confirm"),
            "adaface_model_path": model.get("adaface_model_path"),
            "face_det_size": model.get("face_det_size"),
            "face_path_mode": face_path_mode,
            "anti_spoof": dict(anti_spoof),
            "passage_enabled": bool(passage.get("enabled", False)),
            "passage_mode": str(passage.get("mode", "")).strip().lower(),
            "passage_model_path": passage.get("model_path"),
        },
        "expected": contract_payload(),
    }


def check_engine_deploy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an engine-only deploy without promoting Passage qualification.

    Full production remains canonical only in ``pilot`` mode. Engine maintenance
    may also operate on an explicitly fenced ``active_residual`` qualification so
    runtime fixes can be deployed without changing or promoting the candidate.
    """
    result = check_config_payload(payload)
    passage = payload.get("passage") if isinstance(payload.get("passage"), Mapping) else {}
    mode = str(passage.get("mode", "")).strip().lower()
    deployment_issues = list(result["issues"])

    if mode == "active_residual":
        deployment_issues = [
            issue for issue in deployment_issues if issue != "passage.mode must be 'pilot'"
        ]
        if passage.get("qualification_only") is not True:
            deployment_issues.append(
                "active_residual engine deploy requires passage.qualification_only=true"
            )
        for field in (
            "model_path",
            "proposer_model_path",
            "scorer_path",
            "candidate_id",
        ):
            if not str(passage.get(field) or "").strip():
                deployment_issues.append(
                    f"active_residual engine deploy requires passage.{field}"
                )

    return {
        **result,
        "deployable": not deployment_issues,
        "deployment_issues": deployment_issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Show and validate the canonical SmartCampus detector/recognition pipeline contract."
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--allow-passage-qualification",
        action="store_true",
        help=(
            "Allow an explicit qualification_only active_residual Passage state for "
            "engine-only maintenance without treating it as canonical production."
        ),
    )
    args = parser.parse_args()
    payload = _read_config(args.config)
    result = (
        check_engine_deploy_payload(payload)
        if args.allow_passage_qualification
        else check_config_payload(payload)
    )
    print(json.dumps(result, indent=2))
    accepted = result.get("deployable", result["canonical"])
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
