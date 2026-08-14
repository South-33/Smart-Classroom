"""Measure controlled track recovery after detector-dropout gaps.

This is a benchmark-only experiment.  It uses the production detector adapter
and the production tracker adapter, but withholds detections during a
requested interval so every tracker sees the same detector input.  The
forced dropout is a repeatable proxy for an occlusion/missed-detection
interval; it is not a claim that it reproduces a particular real occluder.

The benchmark intentionally records only compact aggregate evidence.  It does
not write frames, embeddings, passage events, or telemetry-service data.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.backends.ultralytics_batched import (  # noqa: E402
    UltralyticsBatchedByteTracker,
)
from smartcampus.backends.personvit_encoder import PersonViTEncoder  # noqa: E402
from smartcampus.config import load_config  # noqa: E402
from pipeline.evaluation.profile import _EngineGuard  # noqa: E402


@dataclass(frozen=True)
class Variant:
    name: str
    tracker: Path


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return round(float(ordered[max(0, min(len(ordered) - 1, index))]), 3)


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "mean": round(statistics.fmean(values), 3) if values else None,
    }


def _parse_variant(raw: str) -> Variant:
    name, separator, tracker = raw.partition("=")
    name = name.strip()
    tracker = tracker.strip()
    if not separator or not name or not tracker:
        raise argparse.ArgumentTypeError(
            "variant must be NAME=TRACKER_YAML, for example baseline=pipeline/config/bytetrack_live.yaml"
        )
    if any(character.isspace() for character in name):
        raise argparse.ArgumentTypeError("variant name cannot contain whitespace")
    return Variant(name=name, tracker=Path(tracker).expanduser())


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare canonical ByteTrack and appearance-assisted trackers after "
            "controlled detector-dropout gaps."
        )
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        type=_parse_variant,
        required=True,
        help="Repeat as NAME=TRACKER_YAML; all variants use the same detector and frames.",
    )
    parser.add_argument(
        "--appearance-model",
        type=Path,
        help=(
            "Optional PersonViT ONNX model injected into BoT-SORT variants; "
            "ByteTrack variants do not construct the encoder."
        ),
    )
    parser.add_argument("--gaps", nargs="+", type=float, default=[0.5, 1.0, 2.0, 5.0])
    parser.add_argument("--gap-start-seconds", type=float, default=3.0)
    parser.add_argument("--tail-seconds", type=float, default=0.5)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--detections-output",
        type=Path,
        help="Optional compact JSON path for the one-time canonical detector outputs.",
    )
    parser.add_argument(
        "--detections-input",
        type=Path,
        help="Reuse a prior compact detector-output JSON so variants share byte-for-byte boxes.",
    )
    parser.add_argument(
        "--manage-engine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Temporarily stop and restore the production engine when running on a Jetson.",
    )
    parser.add_argument(
        "--no-dropout-validation",
        action="store_true",
        help="Do not mark a gap inconclusive when the forced dropout interval produces a detector hit.",
    )
    args = parser.parse_args()
    if not args.gaps or any(gap <= 0.0 for gap in args.gaps):
        parser.error("--gaps must contain positive durations")
    if args.gap_start_seconds < 0.0 or args.tail_seconds <= 0.0:
        parser.error("gap start must be non-negative and tail must be positive")
    if args.sample_fps <= 0.0:
        parser.error("--sample-fps must be positive")
    names = [variant.name for variant in args.variant]
    if len(names) != len(set(names)):
        parser.error("variant names must be unique")
    if args.detections_output is None:
        args.detections_output = args.output.with_suffix(".detections.json")
    return args


def _tracker_metadata(tracker: UltralyticsBatchedByteTracker, tracker_path: Path) -> dict[str, object]:
    cfg = getattr(tracker, "_tracker_cfg", None)
    fields = (
        "tracker_type",
        "track_high_thresh",
        "track_low_thresh",
        "new_track_thresh",
        "track_buffer",
        "match_thresh",
        "fuse_score",
        "gmc_method",
        "proximity_thresh",
        "appearance_thresh",
        "with_reid",
        "model",
    )
    settings = {
        field: getattr(cfg, field)
        for field in fields
        if cfg is not None and hasattr(cfg, field)
    }
    model_value = settings.get("model")
    resolved_model = None
    if isinstance(model_value, str) and model_value not in {"auto", "None", "none"}:
        model_path = Path(model_value).expanduser()
        candidates = [model_path, ROOT / model_path, Path.cwd() / model_path]
        resolved_model = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
    return {
        "path": str(tracker_path.resolve()),
        "sha256": _sha256(tracker_path),
        "settings": settings,
        "reid_model_resolved_path": None if resolved_model is None else str(resolved_model),
        "reid_model_sha256": None if resolved_model is None else _sha256(resolved_model),
        "appearance_encoder": (
            None
            if getattr(tracker, "appearance_encoder", None) is None
            else tracker.appearance_encoder.metadata
        ),
    }


def _runtime_metadata() -> dict[str, object]:
    metadata: dict[str, object] = {
        "python": sys.version,
        "platform": platform.platform(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "ultralytics": _package_version("ultralytics"),
        "torch": _package_version("torch"),
        "onnxruntime": _package_version("onnxruntime"),
        "onnxruntime-gpu": _package_version("onnxruntime-gpu"),
    }
    try:
        import torch

        metadata["torch_cuda"] = torch.version.cuda
        metadata["cuda_available"] = bool(torch.cuda.is_available())
        metadata["cuda_device"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except Exception:
        metadata["torch_cuda"] = None
        metadata["cuda_available"] = False
        metadata["cuda_device"] = None
    try:
        import onnxruntime as ort

        metadata["onnxruntime_providers"] = ort.get_available_providers()
    except Exception:
        metadata["onnxruntime_providers"] = []
    return metadata


def _open_video(path: Path) -> tuple[cv2.VideoCapture, float, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {path}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return capture, native_fps, frame_count


def _new_tracker(args: argparse.Namespace, tracker_path: Path, native_fps: float):
    config = load_config(args.config)
    appearance_encoder = None
    if args.appearance_model is not None:
        from ultralytics.trackers.track import YAML, check_yaml

        tracker_yaml = YAML.load(check_yaml(str(tracker_path)))
        if str(tracker_yaml.get("tracker_type", "bytetrack")).strip().lower() == "botsort":
            appearance_encoder = PersonViTEncoder(args.appearance_model.expanduser().resolve())
    return UltralyticsBatchedByteTracker(
        model_name=config.model.yolo_model,
        tracker_name=str(tracker_path),
        confidence=config.model.person_confidence,
        task=config.model.yolo_task,
        detector_max_side=config.model.detector_max_side,
        detector_iou=config.model.detector_iou,
        stream_count=1,
        frame_rate=max(1, round(min(native_fps, args.sample_fps))),
        appearance_encoder=appearance_encoder,
    )


def _evaluate_gap(
    *,
    args: argparse.Namespace,
    tracker: UltralyticsBatchedByteTracker,
    gap_seconds: float,
    native_fps: float,
    frame_count: int,
    saved_detections: dict[int, list[list[float]]],
) -> dict[str, object]:
    gap_start_frame = max(0, round(args.gap_start_seconds * native_fps))
    gap_frames = max(1, round(gap_seconds * native_fps))
    gap_end_frame = gap_start_frame + gap_frames
    tail_frames = max(1, round(args.tail_seconds * native_fps))
    end_frame = gap_end_frame + tail_frames
    if frame_count and end_frame > frame_count:
        return {
            "status": "not_run",
            "reason": "requested gap and tail exceed the recording",
            "gap_seconds_requested": gap_seconds,
            "gap_start_frame": gap_start_frame,
            "gap_frames": gap_frames,
            "gap_end_frame_exclusive": gap_end_frame,
            "frame_count": frame_count,
        }

    capture, _unused_fps, _unused_count = _open_video(args.video)
    wall_started = time.perf_counter()
    frame_latencies: list[float] = []
    predict_latencies: list[float] = []
    tracking_latencies: list[float] = []
    pre_ids: list[int] = []
    post_ids: list[int] = []
    dropout_detection_counts: list[int] = []
    post_active_counts: list[int] = []
    post_unique_ids: set[int] = set()
    source_frames = 0
    sampled_frames = 0
    first_post_observation_frame: int | None = None
    try:
        while source_frames < end_frame:
            ok, frame = capture.read()
            if not ok:
                break
            current_frame = source_frames
            source_frames += 1
            if (current_frame % max(1, round(native_fps / args.sample_fps))) != 0:
                continue
            suppress_detections = gap_start_frame <= current_frame < gap_end_frame
            frame_detections = (
                [] if suppress_detections else saved_detections.get(current_frame, [])
            )
            started = time.perf_counter()
            result = tracker.track_frames(
                [frame], [0], saved_detections=[frame_detections]
            )[0]
            frame_latencies.append((time.perf_counter() - started) * 1000.0)
            predict_latencies.append(float(tracker.last_predict_ms))
            tracking_latencies.append(float(tracker.last_tracking_ms))
            sampled_frames += 1
            ids = [int(track.track_id) for track in result.person_tracks]
            if current_frame < gap_start_frame:
                if ids:
                    pre_ids = ids
            elif current_frame < gap_end_frame:
                dropout_detection_counts.append(
                    int(tracker.last_detection_counts[0])
                    if tracker.last_detection_counts
                    else 0
                )
            else:
                if ids and first_post_observation_frame is None:
                    first_post_observation_frame = current_frame
                post_ids.extend(ids)
                post_unique_ids.update(ids)
                post_active_counts.append(len(ids))
    finally:
        capture.release()
        tracker.reset()
    wall_seconds = max(1e-9, time.perf_counter() - wall_started)
    post_first_id = post_ids[0] if post_ids else None
    pre_last_id = pre_ids[-1] if pre_ids else None
    dropout_detection_free = not any(dropout_detection_counts)
    valid = bool(pre_ids and post_ids) and (
        dropout_detection_free or args.no_dropout_validation
    )
    return {
        "status": "valid" if valid else "inconclusive",
        "reason": (
            None
            if valid
            else (
                "missing pre-gap or post-gap person observation"
                if not pre_ids or not post_ids
                else "dropout interval still produced detector detections"
            )
        ),
        "gap_seconds_requested": gap_seconds,
        "gap_seconds_observed": round(gap_frames / native_fps, 6),
        "gap_start_frame": gap_start_frame,
        "gap_frames": gap_frames,
        "gap_end_frame_exclusive": gap_end_frame,
        "tail_frames": tail_frames,
        "source_frames_read": source_frames,
        "sampled_frames": sampled_frames,
        "pre_gap_track_id": pre_last_id,
        "first_post_gap_track_id": post_first_id,
        "same_id_recovered": (
            valid and pre_last_id is not None and post_first_id == pre_last_id
        ),
        "dropout_detection_free": dropout_detection_free,
        "dropout_detection_counts": dropout_detection_counts,
        "first_post_observation_frame": first_post_observation_frame,
        "first_post_observation_latency_s": (
            None
            if first_post_observation_frame is None
            else round((first_post_observation_frame - gap_end_frame) / native_fps, 6)
        ),
        "post_window_unique_track_ids": len(post_unique_ids),
        "post_window_peak_active_tracks": max(post_active_counts, default=0),
        "post_window_duplicate_active_frames": sum(
            count > 1 for count in post_active_counts
        ),
        "timing_ms": {
            "frame": _summary(frame_latencies),
            "detector_predict": _summary(predict_latencies),
            "tracker": _summary(tracking_latencies),
        },
        "throughput_fps": round(sampled_frames / wall_seconds, 3),
        "wall_seconds": round(wall_seconds, 3),
    }


def _collect_saved_detections(
    *,
    args: argparse.Namespace,
    video: Path,
    native_fps: float,
    frame_count: int,
    end_frame: int,
) -> tuple[dict[int, list[list[float]]], dict[str, object]]:
    """Run the canonical detector once and retain only compact box records."""
    del frame_count
    capture, _unused_fps, _unused_count = _open_video(video)
    detector_tracker_path = ROOT / "pipeline" / "config" / "bytetrack_live.yaml"
    detector_tracker = _new_tracker(args, detector_tracker_path, native_fps)
    sample_every = max(1, round(native_fps / args.sample_fps))
    detections: dict[int, list[list[float]]] = {}
    frame_latencies: list[float] = []
    source_frames = 0
    try:
        while source_frames < end_frame:
            ok, frame = capture.read()
            if not ok:
                break
            current_frame = source_frames
            source_frames += 1
            if current_frame % sample_every != 0:
                continue
            started = time.perf_counter()
            detector_tracker.track_frames([frame], [0])
            frame_latencies.append((time.perf_counter() - started) * 1000.0)
            records = (
                detector_tracker.last_detection_records[0]
                if detector_tracker.last_detection_records
                else []
            )
            detections[current_frame] = records
    finally:
        capture.release()
        detector_tracker.reset()
    wall_seconds = max(1e-9, sum(frame_latencies) / 1000.0)
    return detections, {
        "tracker_config": str(detector_tracker_path.resolve()),
        "source_frames_read": source_frames,
        "sampled_frames": len(detections),
        "sample_every": sample_every,
        "end_frame_exclusive": end_frame,
        "timing_ms": _summary(frame_latencies),
        "throughput_fps": round(len(detections) / wall_seconds, 3),
        "detector_only": True,
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    video = args.video.expanduser().resolve()
    config_path = args.config.expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    appearance_model = (
        None
        if args.appearance_model is None
        else args.appearance_model.expanduser().resolve()
    )
    if appearance_model is not None and not appearance_model.is_file():
        raise FileNotFoundError(appearance_model)
    variants = [
        Variant(name=variant.name, tracker=variant.tracker.expanduser().resolve())
        for variant in args.variant
    ]
    for variant in variants:
        if not variant.tracker.is_file():
            raise FileNotFoundError(variant.tracker)

    _probe, native_fps, frame_count = _open_video(video)
    _probe.release()
    max_end_frame = max(
        round((args.gap_start_seconds + gap + args.tail_seconds) * native_fps)
        for gap in args.gaps
    )
    detections_input = (
        None
        if args.detections_input is None
        else args.detections_input.expanduser().resolve()
    )
    if detections_input is not None and not detections_input.is_file():
        raise FileNotFoundError(detections_input)
    detections_output = (
        detections_input
        if detections_input is not None
        else args.detections_output.expanduser().resolve()
    )
    config = load_config(config_path)
    results: list[dict[str, object]] = []
    with _EngineGuard(manage_engine=bool(args.manage_engine)) as engine_guard:
        if detections_input is None:
            saved_detections, detector_pass = _collect_saved_detections(
                args=args,
                video=video,
                native_fps=native_fps,
                frame_count=frame_count,
                end_frame=max_end_frame,
            )
            detections_output.parent.mkdir(parents=True, exist_ok=True)
            detections_output.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "video": {"path": str(video), "sha256": _sha256(video)},
                        "native_fps": native_fps,
                        "sample_fps": args.sample_fps,
                        "sample_every": detector_pass["sample_every"],
                        "frames": {
                            str(frame): boxes
                            for frame, boxes in saved_detections.items()
                        },
                    },
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            payload = json.loads(detections_input.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("frames"), dict):
                raise ValueError(f"Invalid saved detections file: {detections_input}")
            payload_video = payload.get("video")
            if isinstance(payload_video, dict) and payload_video.get("sha256"):
                current_video_sha256 = _sha256(video)
                if payload_video["sha256"] != current_video_sha256:
                    raise ValueError(
                        "saved detections belong to a different video: "
                        f"{payload_video['sha256']} != {current_video_sha256}"
                    )
            payload_fps = payload.get("native_fps")
            if payload_fps is not None and abs(float(payload_fps) - native_fps) > 1e-6:
                raise ValueError(
                    f"saved detections FPS {payload_fps} does not match video FPS {native_fps}"
                )
            saved_detections = {
                int(frame): boxes
                for frame, boxes in payload["frames"].items()
            }
            detector_pass = {
                "external_input": str(detections_input),
                "external_input_sha256": _sha256(detections_input),
                "sampled_frames": len(saved_detections),
                "detector_only": False,
            }
        for variant in variants:
            tracker = _new_tracker(args, variant.tracker, native_fps)
            tracker_metadata = _tracker_metadata(tracker, variant.tracker)
            tracker.reset()
            gaps = [
                _evaluate_gap(
                    args=args,
                    tracker=tracker,
                    gap_seconds=gap,
                    native_fps=native_fps,
                    frame_count=frame_count,
                    saved_detections=saved_detections,
                )
                for gap in args.gaps
            ]
            results.append(
                {
                    "name": variant.name,
                    "tracker": tracker_metadata,
                    "gaps": gaps,
                }
            )
    return {
        "schema_version": 2,
        "benchmark": "controlled_saved_detection_dropout_track_recovery",
        "video": {
            "path": str(video),
            "sha256": _sha256(video),
            "native_fps": native_fps,
            "frame_count": frame_count,
            "duration_seconds": round(frame_count / native_fps, 6) if frame_count else None,
        },
        "config": {
            "path": str(config_path),
            "sha256": _sha256(config_path),
            "detector_model": str(config.model.yolo_model),
            "detector_model_sha256": _sha256(
                Path(config.model.yolo_model)
                if Path(config.model.yolo_model).is_absolute()
                else ROOT / Path(config.model.yolo_model)
            ),
            "detector_task": config.model.yolo_task,
            "detector_max_side": config.model.detector_max_side,
            "person_confidence": config.model.person_confidence,
            "detector_iou": config.model.detector_iou,
        },
        "appearance_model": (
            None
            if appearance_model is None
            else {"path": str(appearance_model), "sha256": _sha256(appearance_model)}
        ),
        "saved_detections": {
            "path": str(detections_output),
            "sha256": _sha256(detections_output),
            "frame_count": len(saved_detections),
            "detector_pass": detector_pass,
        },
        "protocol": {
            "gap_start_seconds": args.gap_start_seconds,
            "tail_seconds": args.tail_seconds,
            "gaps_seconds": args.gaps,
            "sample_fps": args.sample_fps,
            "dropout_input": "saved canonical detector boxes are replaced with an empty set during each gap; decoded BGR frame unchanged",
            "same_detector_model_and_inputs": True,
            "same_saved_detections_and_gap_frames": True,
            "same_stream_count": 1,
            "false_merge_ground_truth": False,
            "limitations": [
                "A forced detector dropout is a repeatable occlusion proxy, not a real occluder or independently labeled miss.",
                "This recording has one visible person in the tested camera view; false-merge rejection requires multi-person labeled footage.",
                "Track continuity is a single-subject proxy and does not prove identity continuity or passage correctness.",
            ],
        },
        "runtime": _runtime_metadata(),
        "service": {
            "was_active": engine_guard.was_active,
            "restored_and_verified": engine_guard.restored,
        },
        "variants": results,
    }


def main() -> None:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
