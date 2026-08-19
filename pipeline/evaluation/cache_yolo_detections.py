"""Cache canonical SmartCampus person detections for tracker-only replay.

The production detector adapter owns model loading, TensorRT warmup, input sizing,
and coordinate restoration. This tool runs that same adapter and persists only
its compact detection records so tracker experiments can reuse identical boxes
without creating a second detector implementation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smartcampus.runtime_env import configure_inference_process_environment

configure_inference_process_environment()

import cv2

from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(ordered[round((len(ordered) - 1) * 0.50)], 3),
        "p95": round(ordered[round((len(ordered) - 1) * 0.95)], 3),
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache canonical SmartCampus YOLO person boxes for tracker-only experiments."
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "pose"), default="detect")
    parser.add_argument(
        "--tracker-config",
        type=Path,
        default=ROOT / "pipeline" / "config" / "fasttrack_live.yaml",
        help="Tracker config required by the production adapter; tracker outputs are discarded.",
    )
    parser.add_argument("--detector-max-side", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.78)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--end-frame",
        type=int,
        default=0,
        help="Exclusive; 0 means EOF.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
    video = args.video.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    tracker_path = args.tracker_config.expanduser().resolve()
    for path in (video, model_path, tracker_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    backend = UltralyticsBatchedByteTracker(
        model_name=str(model_path),
        tracker_name=str(tracker_path),
        confidence=float(args.conf),
        task=str(args.task),
        detector_max_side=int(args.detector_max_side),
        detector_iou=float(args.iou),
        stream_count=1,
    )
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open {video}")

    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    source_frame = -1
    frames: dict[str, list[list[float]]] = {}
    timings: list[float] = []
    sample_every = max(1, int(args.sample_every))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            source_frame += 1
            if source_frame < int(args.start_frame):
                continue
            if args.end_frame and source_frame >= int(args.end_frame):
                break
            if (source_frame - int(args.start_frame)) % sample_every:
                continue

            started = time.perf_counter()
            backend.track_frames([frame], stream_indices=[0])
            timings.append((time.perf_counter() - started) * 1000.0)
            records = backend.last_detection_records[0] if backend.last_detection_records else []
            frames[str(source_frame)] = [
                [round(float(value), 6) for value in record[:6]]
                for record in records
            ]
    finally:
        capture.release()
        backend.reset()

    payload: dict[str, object] = {
        "schema_version": 2,
        "adapter": "smartcampus.backends.ultralytics_batched.UltralyticsBatchedByteTracker",
        "video": {"path": str(video), "sha256": _sha256(video)},
        "model": {
            "path": str(model_path),
            "sha256": _sha256(model_path),
            "task": str(args.task),
        },
        "tracker_config": {
            "path": str(tracker_path),
            "sha256": _sha256(tracker_path),
            "note": "Adapter requirement only; tracker outputs are not persisted.",
        },
        "native_fps": native_fps,
        "sample_every": sample_every,
        "detector_max_side": int(args.detector_max_side),
        "confidence": float(args.conf),
        "iou": float(args.iou),
        "frame_range": {
            "start": int(args.start_frame),
            "end_exclusive": int(args.end_frame) or None,
        },
        "timing_ms": _summary(timings),
        "frames": frames,
    }
    return payload


def main() -> int:
    args = _arguments()
    payload = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    frames = payload["frames"]
    assert isinstance(frames, dict)
    print(
        json.dumps(
            {
                "cached_frames": len(frames),
                "nonempty_frames": sum(bool(records) for records in frames.values()),
                "instances": sum(len(records) for records in frames.values()),
                "timing_ms": payload["timing_ms"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
