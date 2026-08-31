"""Compare tracker variants on fixed detections from overlap windows.

The detector is run separately and its compact boxes are reused byte-for-byte.
This isolates tracker initialization/association from detector variance.  Expected
count windows are targeted review hypotheses, not independent ground truth; they
must be visually confirmed before being promoted to final quality metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[5]
SRC = ROOT / "pipeline" / "src"
PIPELINE = ROOT / "pipeline"
PIPELINE_ARCHIVE = ROOT / "pipeline" / "archive"
for path in (ROOT, SRC, PIPELINE, PIPELINE_ARCHIVE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from appearance_recovery import Variant, _parse_variant, _sha256  # noqa: E402
from human_pipeline_metrics import summarize_numbers  # noqa: E402


def _window(raw: str) -> tuple[str, int, int, int]:
    parts = raw.split(":")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("window must be NAME:START:END_EXCLUSIVE:EXPECTED_COUNT")
    name, start, end, expected = parts
    start_i, end_i, expected_i = int(start), int(end), int(expected)
    if not name or start_i < 0 or end_i <= start_i or expected_i < 0:
        raise argparse.ArgumentTypeError("invalid expected-count window")
    return name, start_i, end_i, expected_i


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay fixed detections through tracker variants.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--detections-input", type=Path, required=True)
    parser.add_argument("--variant", action="append", type=_parse_variant, required=True)
    parser.add_argument("--window", action="append", type=_window, required=True)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _window_summary(records: list[dict[str, object]], start: int, end: int, expected: int) -> dict[str, object]:
    selected = [record for record in records if start <= int(record["frame"]) < end]
    counts = [int(record["track_count"]) for record in selected]
    ids = {int(track_id) for record in selected for track_id in record["track_ids"]}
    return {
        "start_frame": start,
        "end_frame_exclusive": end,
        "expected_count": expected,
        "frames": len(selected),
        "exact_count_frames": sum(count == expected for count in counts),
        "exact_count_ratio": None if not counts else round(sum(count == expected for count in counts) / len(counts), 6),
        "missing_frames": sum(count < expected for count in counts),
        "excess_frames": sum(count > expected for count in counts),
        "mean_track_count": None if not counts else round(statistics.fmean(counts), 3),
        "unique_track_ids": len(ids),
        "track_ids": sorted(ids),
    }


def _new_tracker_only(path: Path, native_fps: float):
    """Construct only the association state; never load the YOLO model."""
    from smartcampus.person.sfsort_adapter import SFSORTTracker
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.deep_oc_sort import DeepOCSORT
    from ultralytics.trackers.fast_tracker import FASTTracker
    from ultralytics.trackers.oc_sort import OCSORT
    from ultralytics.trackers.track import YAML, check_yaml
    from ultralytics.trackers.track_tracker import TRACKTRACK
    from ultralytics.utils import IterableSimpleNamespace

    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(str(path))))
    cfg.device = torch.device("cpu")
    tracker_type = str(getattr(cfg, "tracker_type", "bytetrack")).strip().lower()
    classes = {
        "bytetrack": BYTETracker,
        "botsort": BOTSORT,
        "fasttrack": FASTTracker,
        "ocsort": OCSORT,
        "deepocsort": DeepOCSORT,
        "tracktrack": TRACKTRACK,
        "sfsort": SFSORTTracker,
    }
    if tracker_type not in classes:
        raise ValueError(f"unsupported tracker_type {tracker_type!r}")
    cls = classes[tracker_type]
    try:
        tracker = cls(args=cfg)
    except TypeError:
        tracker = cls(args=cfg, frame_rate=max(1, round(native_fps)))
    return tracker_type, tracker, cfg


def _tracker_metadata_direct(path: Path, tracker_type: str, cfg: object) -> dict[str, object]:
    names = (
        "track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer",
        "match_thresh", "fuse_score", "lost_match_thr", "iou_weight", "reid_weight",
        "conf_weight", "angle_weight", "penalty_p", "penalty_q", "reduce_step", "tai_thr",
        "min_track_len", "reset_velocity_offset_occ", "reset_pos_offset_occ", "enlarge_bbox_occ",
        "dampen_motion_occ", "active_occ_to_lost_thresh", "occ_cover_thresh", "occ_reappear_window",
        "init_iou_suppress", "gmc_method", "with_reid", "model",
        "match_th_first", "match_th_second", "track_first_margin", "dynamic_tuning",
        "marginal_timeout", "central_timeout",
    )
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "tracker_type": tracker_type,
        "settings": {name: getattr(cfg, name) for name in names if hasattr(cfg, name)},
        "detector_model_loaded": False,
    }


def _update_tracker(tracker_type: str, tracker: object, frame: np.ndarray, records: list[list[float]]):
    from ultralytics.engine.results import Boxes

    array = torch.as_tensor(records, dtype=torch.float32).reshape(-1, 6)
    boxes = Boxes(array, orig_shape=frame.shape[:2]).cpu().numpy()
    started = time.perf_counter()
    tracked = tracker.update(
        boxes,
        img=(frame if tracker_type in {"botsort", "ocsort", "deepocsort", "tracktrack"} else None),
    )
    elapsed = (time.perf_counter() - started) * 1000.0
    return np.asarray(tracked, dtype=np.float32).reshape(-1, tracked.shape[-1] if getattr(tracked, "ndim", 0) == 2 and tracked.shape[0] else 8), elapsed


def run(args: argparse.Namespace) -> dict[str, object]:
    video = args.video.expanduser().resolve()
    detections_path = args.detections_input.expanduser().resolve()
    payload = json.loads(detections_path.read_text(encoding="utf-8"))
    frames = {int(key): value for key, value in payload["frames"].items()}
    native_fps = float(payload.get("native_fps") or 30.0)
    max_end = max(end for _name, _start, end, _expected in args.window)
    variants = [Variant(name=item.name, tracker=item.tracker.expanduser().resolve()) for item in args.variant]
    results: list[dict[str, object]] = []
    for variant in variants:
        tracker_type, tracker, tracker_cfg = _new_tracker_only(variant.tracker, native_fps)
        metadata = _tracker_metadata_direct(variant.tracker, tracker_type, tracker_cfg)
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"unable to open {video}")
        records: list[dict[str, object]] = []
        timing: list[float] = []
        try:
            for frame_index in range(max_end):
                ok, frame = capture.read()
                if not ok:
                    break
                frame_detections = frames.get(frame_index, [])
                tracked, tracker_ms = _update_tracker(tracker_type, tracker, frame, frame_detections)
                timing.append(tracker_ms)
                if any(start <= frame_index < end for _name, start, end, _expected in args.window):
                    rows = []
                    for row in tracked:
                        if len(row) < 7:
                            continue
                        rows.append({
                            "id": int(round(float(row[4]))),
                            "bbox": [round(float(value), 2) for value in row[:4]],
                            "confidence": round(float(row[5]), 5),
                        })
                    records.append(
                        {
                            "frame": frame_index,
                            "detection_count": len(frame_detections),
                            "track_count": len(rows),
                            "track_ids": [row["id"] for row in rows],
                            "tracks": rows,
                            "tracked_state": len(getattr(tracker, "tracked_stracks", ())),
                            "lost_state": len(getattr(tracker, "lost_stracks", ())),
                            "tracker_ms": round(tracker_ms, 4),
                        }
                    )
        finally:
            capture.release()
            if hasattr(tracker, "reset"):
                tracker.reset()
        window_results = {
            name: _window_summary(records, start, end, expected)
            for name, start, end, expected in args.window
        }
        results.append(
            {
                "name": variant.name,
                "tracker": metadata,
                "tracker_timing_ms": summarize_numbers(timing, include_max=False),
                "windows": window_results,
                "records": records,
            }
        )
    return {
        "schema_version": 1,
        "benchmark": "fixed_detection_overlap_tracker_replay",
        "video": {"path": str(video), "sha256": _sha256(video), "native_fps": native_fps},
        "detections": {"path": str(detections_path), "sha256": _sha256(detections_path)},
        "protocol": {
            "same_saved_detections": True,
            "expected_windows_are_ground_truth": False,
            "expected_window_status": "targeted geometry-derived review hypotheses; visually confirm before final scoring",
        },
        "variants": results,
    }


def main() -> int:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
