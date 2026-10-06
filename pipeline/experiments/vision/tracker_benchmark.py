"""Fixed-detection SmartCampus tracker benchmark.

The cache phase runs the production YOLO person detector once and stores its
detections. The replay phase feeds those exact detections to each tracker so
association behavior is compared on identical detector input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.runtime_env import configure_inference_process_environment

# Tracker replay is tiny-matrix CPU work. Match the production process policy
# before NumPy/OpenCV/Torch load so Jetson results are not distorted by BLAS
# thread fan-out.
configure_inference_process_environment()

import cv2
import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def timing_summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None}

    ordered = sorted(values)

    def percentile(q: float) -> float:
        index = min(len(ordered) - 1, int(round((len(ordered) - 1) * q)))
        return ordered[index]

    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 4),
        "p50": round(percentile(0.50), 4),
        "p95": round(percentile(0.95), 4),
    }


def benchmark_video_path(source_root: Path, clip: dict[str, Any]) -> Path:
    """Resolve either a pulled flat clip set or the Jetson session archive."""
    flat_video = source_root / (
        f"{clip['session']}_camera_{clip['camera']}.mp4"
    )
    archive_video = (
        source_root
        / clip["session"]
        / f"camera_{clip['camera']}.mp4"
    )
    video_path = flat_video if flat_video.is_file() else archive_video
    if not video_path.is_file():
        raise FileNotFoundError(
            f"missing benchmark video: tried {flat_video} and {archive_video}"
        )
    return video_path


def load_tracker_config(path: Path):
    from ultralytics.trackers.track import YAML, check_yaml
    from ultralytics.utils import IterableSimpleNamespace

    config = IterableSimpleNamespace(**YAML.load(check_yaml(str(path))))
    config.device = torch.device("cpu")
    return config


def new_tracker(path: Path, fps: float):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.oc_sort import OCSORT
    from ultralytics.trackers.track_tracker import TRACKTRACK

    config = load_tracker_config(path)
    tracker_type = str(config.tracker_type).lower()
    tracker_class = {
        "bytetrack": BYTETracker,
        "ocsort": OCSORT,
        "tracktrack": TRACKTRACK,
    }[tracker_type]

    try:
        tracker = tracker_class(args=config)
    except TypeError:
        tracker = tracker_class(args=config, frame_rate=max(1, round(fps)))

    return tracker_type, tracker, config


def tracker_settings(config: object) -> dict[str, object]:
    names = (
        "track_high_thresh",
        "track_low_thresh",
        "new_track_thresh",
        "track_buffer",
        "match_thresh",
        "fuse_score",
        "delta_t",
        "inertia",
        "use_byte",
        "lost_match_thr",
        "iou_weight",
        "reid_weight",
        "conf_weight",
        "angle_weight",
        "penalty_p",
        "penalty_q",
        "reduce_step",
        "tai_thr",
        "min_track_len",
        "gmc_method",
        "with_reid",
        "model",
    )
    return {name: getattr(config, name) for name in names if hasattr(config, name)}


def cache_detections(args: argparse.Namespace) -> int:
    from smartcampus.person.ultralytics_batched import BatchedPersonTracker
    from smartcampus.person.ultralytics_tracker import prepare_detector_frame_for_shape

    manifest = json.loads(args.manifest.read_text())
    detector = manifest["detector"]
    detector_shape = tuple(int(value) for value in detector["input_shape"])
    model_path = args.model or (ROOT / detector["model"])
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    tracker_path = (
        ROOT / "pipeline" / "src" / "smartcampus" / "person" / "tracktrack.yaml"
    )

    backend = BatchedPersonTracker(
        model_name=str(model_path),
        tracker_name=str(tracker_path),
        confidence=float(detector["confidence_floor"]),
        detector_max_side=int(detector["max_side"]),
        detector_iou=float(detector["person_iou"]),
        stream_count=1,
        frame_rate=15,
    )
    backend.set_forensic_trace(True)

    output = {
        "schema_version": 1,
        "manifest": {
            "path": str(args.manifest),
            "sha256": sha256(args.manifest),
        },
        "model": {
            "path": str(model_path),
            "sha256": sha256(model_path),
        },
        "detector": detector,
        "clips": {},
    }

    for index, clip in enumerate(manifest["clips"], start=1):
        video_path = benchmark_video_path(args.source_root, clip)

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"could not open {video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 15.0)
        start_frame = max(0, round(float(clip["start_s"]) * fps))
        end_frame = max(start_frame + 1, round(float(clip["end_s"]) * fps))
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames: dict[str, list[list[float]]] = {}
        detector_ms: list[float] = []
        frame_index = start_frame

        while frame_index < end_frame:
            ok, frame = capture.read()
            if not ok:
                break

            detector_frame = prepare_detector_frame_for_shape(frame, detector_shape)
            backend.track_frames(
                [frame],
                stream_indices=[0],
                detector_frames=[detector_frame],
            )
            detector_ms.append(float(backend.last_predict_ms))
            records = (
                backend.last_detection_records[0]
                if backend.last_detection_records
                else []
            )
            frames[str(frame_index)] = [
                [round(float(value), 6) for value in row[:6]]
                for row in records
            ]
            frame_index += 1

        capture.release()
        backend.reset()

        output["clips"][clip["name"]] = {
            **clip,
            "video": {
                "path": str(video_path),
                "sha256": sha256(video_path),
            },
            "fps": fps,
            "start_frame": start_frame,
            "end_frame_exclusive": frame_index,
            "frames": frames,
            "detector_ms": timing_summary(detector_ms),
        }

        print(
            json.dumps(
                {
                    "phase": "cache",
                    "clip": clip["name"],
                    "index": index,
                    "total": len(manifest["clips"]),
                    "frames": len(frames),
                    "detections": sum(map(len, frames.values())),
                }
            ),
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return 0


def make_boxes(records: list[list[float]], shape: tuple[int, int]):
    from ultralytics.engine.results import Boxes

    array = torch.as_tensor(records, dtype=torch.float32).reshape(-1, 6)
    return Boxes(array, orig_shape=shape).cpu().numpy()


def group_summary(
    clips: dict[str, dict[str, object]],
    role: str,
) -> dict[str, int | float | None]:
    selected = [clip for clip in clips.values() if clip["role"] == role]
    rows = [row for clip in selected for row in clip["records"]]
    detections = sum(int(clip["detections"]) for clip in selected)
    outputs = sum(int(clip["outputs"]) for clip in selected)

    return {
        "clips": len(selected),
        "frames": sum(int(clip["frames"]) for clip in selected),
        "detections": detections,
        "outputs": outputs,
        "coverage": round(outputs / detections, 6) if detections else None,
        "zero_detection_frames": sum(row["detections"] == 0 for row in rows),
        "ghost_output_frames": sum(
            row["detections"] == 0 and bool(row["tracks"]) for row in rows
        ),
        "sum_excess_unique_ids": sum(
            int(clip["excess_unique_ids"]) for clip in selected
        ),
    }


def replay(args: argparse.Namespace) -> int:
    import ultralytics

    cache = json.loads(args.cache.read_text())
    variants = []

    for config_path in args.tracker:
        config_path = config_path.resolve()
        variant = {
            "config": str(config_path),
            "config_sha256": sha256(config_path),
            "clips": {},
        }
        all_tracker_ms: list[float] = []
        total_detections = 0
        total_outputs = 0

        for clip_name, clip in cache["clips"].items():
            tracker_type, tracker, config = new_tracker(
                config_path,
                float(clip["fps"]),
            )
            needs_image = bool(getattr(config, "with_reid", False)) or (
                str(getattr(config, "gmc_method", "none")).strip().lower() != "none"
            )
            video_path = (
                benchmark_video_path(args.source_root, clip)
                if args.source_root is not None
                else Path(clip["video"]["path"])
            )
            capture = cv2.VideoCapture(str(video_path))
            frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_shape = (frame_height, frame_width)
            if needs_image:
                capture.set(cv2.CAP_PROP_POS_FRAMES, int(clip["start_frame"]))
            else:
                capture.release()

            tracker_ms: list[float] = []
            track_ids: set[int] = set()
            records = []
            detection_count = 0
            output_count = 0

            for frame_key, detections in clip["frames"].items():
                frame = None
                if needs_image:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(
                            f"could not read frame {frame_key} from {video_path}"
                        )
                detection_count += len(detections)
                boxes = make_boxes(detections, frame_shape)

                started = time.perf_counter()
                tracked = tracker.update(boxes, img=frame if needs_image else None)
                tracker_ms.append((time.perf_counter() - started) * 1000.0)

                array = np.asarray(tracked, dtype=np.float32)
                if array.size == 0:
                    array = np.empty((0, 8), dtype=np.float32)
                else:
                    array = array.reshape(-1, array.shape[-1])

                tracks = []
                for row in array:
                    if len(row) < 7:
                        continue

                    track_id = int(round(float(row[4])))
                    track_ids.add(track_id)
                    tracks.append(
                        {
                            "id": track_id,
                            "bbox": [
                                round(float(value), 2)
                                for value in row[:4]
                            ],
                            "confidence": round(float(row[5]), 5),
                            "detection_index": (
                                int(round(float(row[7])))
                                if len(row) >= 8
                                else None
                            ),
                        }
                    )

                output_count += len(tracks)
                records.append(
                    {
                        "frame": int(frame_key),
                        "detections": len(detections),
                        "tracks": tracks,
                    }
                )

            if needs_image:
                capture.release()

            if hasattr(tracker, "reset"):
                tracker.reset()

            peak_detections = max(
                (record["detections"] for record in records),
                default=0,
            )
            variant["clips"][clip_name] = {
                "role": clip.get("role", "stress"),
                "tracker_type": tracker_type,
                "settings": tracker_settings(config),
                "frames": len(records),
                "detections": detection_count,
                "outputs": output_count,
                "coverage": (
                    round(output_count / detection_count, 6)
                    if detection_count
                    else None
                ),
                "unique_ids": len(track_ids),
                "peak_detections": peak_detections,
                "excess_unique_ids": max(
                    0,
                    len(track_ids) - peak_detections,
                ),
                "tracker_ms": timing_summary(tracker_ms),
                "records": records,
            }

            all_tracker_ms.extend(tracker_ms)
            total_detections += detection_count
            total_outputs += output_count

        clips = variant["clips"]
        tracker_type = (
            next(iter(clips.values()))["tracker_type"]
            if clips
            else None
        )
        variant["summary"] = {
            "tracker_type": tracker_type,
            "detections": total_detections,
            "outputs": total_outputs,
            "coverage": (
                round(total_outputs / total_detections, 6)
                if total_detections
                else None
            ),
            "tracker_ms": timing_summary(all_tracker_ms),
            "sum_excess_unique_ids": sum(
                clip["excess_unique_ids"] for clip in clips.values()
            ),
        }
        variant["summary_by_role"] = {
            role: group_summary(clips, role)
            for role in ("stress", "control")
        }
        variants.append(variant)

        print(
            json.dumps(
                {
                    "phase": "replay",
                    "config": config_path.name,
                    **variant["summary"],
                }
            ),
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "benchmark": "smartcampus_fixed_detection_tracker_replay",
        "cache": {
            "path": str(args.cache),
            "sha256": sha256(args.cache),
        },
        "ultralytics_version": ultralytics.__version__,
        "variants": variants,
        "metric_warning": (
            "Coverage and ID churn are screening metrics, not "
            "physical-person identity truth. Final ID-switch decisions "
            "require visual/manual continuity review."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    cache_parser = commands.add_parser("cache")
    cache_parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).with_name("tracker_benchmark_manifest.json"),
    )
    cache_parser.add_argument("--source-root", type=Path, required=True)
    cache_parser.add_argument(
        "--model",
        type=Path,
        help="Optional detector artifact override, e.g. the Jetson TensorRT engine.",
    )
    cache_parser.add_argument("--output", type=Path, required=True)
    cache_parser.set_defaults(func=cache_detections)

    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--cache", type=Path, required=True)
    replay_parser.add_argument(
        "--source-root",
        type=Path,
        help="Optional local media root when replaying a cache captured elsewhere.",
    )
    replay_parser.add_argument(
        "--tracker",
        type=Path,
        action="append",
        required=True,
    )
    replay_parser.add_argument("--output", type=Path, required=True)
    replay_parser.set_defaults(func=replay)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
