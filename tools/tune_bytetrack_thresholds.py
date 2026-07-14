from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from smartcampus.config import AppConfig  # noqa: E402
from smartcampus.pipeline import DoorwayPipeline  # noqa: E402
from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


DEFAULT_VIDEO = ROOT_DIR / "Liveness test" / "arducam front.mkv"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "bytetrack_tuning"


def _float_list(value: str) -> list[float]:
    parsed = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not parsed:
        raise argparse.ArgumentTypeError("expected at least one comma-separated float")
    return parsed


def _load_config_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_simple_yaml(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


def _write_tracker_yaml(
    path: Path,
    base_tracker: Path,
    *,
    track_high_thresh: float,
    track_low_thresh: float,
    new_track_thresh: float,
) -> None:
    values = _load_simple_yaml(base_tracker)
    values["track_high_thresh"] = f"{track_high_thresh:.4f}".rstrip("0").rstrip(".")
    values["track_low_thresh"] = f"{track_low_thresh:.4f}".rstrip("0").rstrip(".")
    values["new_track_thresh"] = f"{new_track_thresh:.4f}".rstrip("0").rstrip(".")
    ordered_keys = (
        "tracker_type",
        "track_high_thresh",
        "track_low_thresh",
        "new_track_thresh",
        "track_buffer",
        "match_thresh",
        "fuse_score",
    )
    lines = [f"{key}: {values[key]}" for key in ordered_keys if key in values]
    for key in sorted(set(values) - set(ordered_keys)):
        lines.append(f"{key}: {values[key]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _case_id(person_conf: float, track_high: float, track_low: float, new_track: float) -> str:
    return (
        f"conf{person_conf:.2f}_high{track_high:.2f}_"
        f"low{track_low:.2f}_new{new_track:.2f}"
    ).replace(".", "p")


def _mutate_config(
    config: AppConfig,
    *,
    tracker_path: Path,
    person_confidence: float,
) -> AppConfig:
    config.model.tracker = str(tracker_path)
    config.model.person_confidence = float(person_confidence)
    return config


def _run_case(
    *,
    video_path: Path,
    config_payload: dict[str, Any],
    tracker_path: Path,
    person_confidence: float,
    max_frames: int | None,
) -> dict[str, Any]:
    runtime = SmartCampusRuntime(
        jobs_dir=ROOT_DIR / "tmp" / "bytetrack-tune-jobs",
        benchmarks_dir=ROOT_DIR / "tmp" / "bytetrack-tune-benchmarks",
        runtime_dir=ROOT_DIR / "data" / "runtime",
        config_path=None,
    )
    config = _mutate_config(
        runtime.app_config_from_payload(config_payload),
        tracker_path=tracker_path,
        person_confidence=person_confidence,
    )
    store = runtime.store_for_config(config)
    pipeline = DoorwayPipeline(config, store)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)

    frame_count = 0
    raw_multi_frames = 0
    kept_multi_frames = 0
    suppressed_duplicate_frames = 0
    no_track_frames = 0
    known_frames = 0
    guest_frames = 0
    guest_after_known_frames = 0
    missing_known_after_lock_frames = 0
    first_known_frame: int | None = None
    primary_known_label: str | None = None
    label_changes: list[dict[str, Any]] = []
    track_ids_seen: set[int] = set()
    label_counts: Counter[str] = Counter()
    gate_totals: Counter[str] = Counter()
    started = time.perf_counter()

    previous_labels_by_track: dict[int, str] = {}
    try:
        while max_frames is None or frame_count < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            timestamp_ms = (frame_count / max(fps, 1.0)) * 1000.0
            raw_tracks = pipeline.tracker.track(frame)
            raw_count = len(raw_tracks)
            pre_kept_ids = {track.track_id for track in pipeline._suppress_duplicate_person_tracks(list(raw_tracks))}

            _rendered, snapshots, _events = pipeline.process_frame_with_tracks(
                frame,
                frame_count,
                timestamp_ms,
                list(raw_tracks),
                detect_ms=0.0,
            )
            if raw_count == 0:
                no_track_frames += 1
            if raw_count > 1:
                raw_multi_frames += 1
            if any(track.track_id not in pre_kept_ids for track in raw_tracks):
                suppressed_duplicate_frames += 1
            if len(snapshots) > 1:
                kept_multi_frames += 1

            frame_has_known = any(snapshot.is_known for snapshot in snapshots)
            frame_has_guest = any(not snapshot.is_known for snapshot in snapshots)
            if frame_has_known:
                known_frames += 1
                if first_known_frame is None:
                    first_known_frame = frame_count
                    primary_known_label = next(snapshot.label for snapshot in snapshots if snapshot.is_known)
            if frame_has_guest:
                guest_frames += 1
            if first_known_frame is not None:
                if frame_has_guest:
                    guest_after_known_frames += 1
                if not frame_has_known:
                    missing_known_after_lock_frames += 1

            for snapshot in snapshots:
                track_ids_seen.add(snapshot.track_id)
                label_counts[snapshot.label] += 1
                previous_label = previous_labels_by_track.get(snapshot.track_id)
                if previous_label is not None and previous_label != snapshot.label:
                    label_changes.append(
                        {
                            "frame": frame_count,
                            "track_id": snapshot.track_id,
                            "from": previous_label,
                            "to": snapshot.label,
                            "known": snapshot.is_known,
                            "status": snapshot.decision_status,
                        }
                    )
                previous_labels_by_track[snapshot.track_id] = snapshot.label
            if pipeline.last_frame_breakdown:
                gate_totals.update(
                    {
                        key: int(value)
                        for key, value in pipeline.last_frame_breakdown.items()
                        if isinstance(value, int | np.integer)
                    }
                )
            frame_count += 1
    finally:
        capture.release()

    frames_after_lock = 0 if first_known_frame is None else max(0, frame_count - first_known_frame)
    known_retention_after_lock = (
        None
        if frames_after_lock == 0
        else (frames_after_lock - missing_known_after_lock_frames) / frames_after_lock
    )
    return {
        "video": video_path.name,
        "source_path": str(video_path),
        "frames": frame_count,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "raw_multi_frames": raw_multi_frames,
        "kept_multi_frames": kept_multi_frames,
        "suppressed_duplicate_frames": suppressed_duplicate_frames,
        "no_track_frames": no_track_frames,
        "known_frames": known_frames,
        "guest_frames": guest_frames,
        "guest_after_known_frames": guest_after_known_frames,
        "missing_known_after_lock_frames": missing_known_after_lock_frames,
        "known_retention_after_lock": known_retention_after_lock,
        "first_known_frame": first_known_frame,
        "primary_known_label": primary_known_label,
        "track_ids_seen": sorted(track_ids_seen),
        "unique_track_ids": len(track_ids_seen),
        "label_counts": dict(label_counts),
        "label_change_events": label_changes[:25],
        "gate_totals": dict(gate_totals),
    }


def _score(row: dict[str, Any]) -> tuple[float, float, float, float]:
    retention = row.get("known_retention_after_lock")
    retention_penalty = 0.0 if retention is None else (1.0 - float(retention)) * 1000.0
    return (
        retention_penalty,
        float(row["missing_known_after_lock_frames"]) * 20.0
        + float(row["guest_after_known_frames"]) * 5.0
        + float(row["kept_multi_frames"]) * 3.0
        + float(row["raw_multi_frames"]) * 0.25
        + float(row["no_track_frames"]) * 2.0,
        float(row["kept_multi_frames"]),
        float(row["raw_multi_frames"]),
    )


def _flatten_result(case: dict[str, Any]) -> dict[str, Any]:
    row = {
        key: value
        for key, value in case.items()
        if key not in {"track_ids_seen", "label_counts", "label_change_events", "gate_totals"}
    }
    row["score"] = _score(case)[1]
    row["track_ids_seen"] = ",".join(str(item) for item in case["track_ids_seen"])
    row["label_counts"] = json.dumps(case["label_counts"], sort_keys=True)
    row["label_change_events"] = json.dumps(case["label_change_events"], sort_keys=True)
    row["gate_totals"] = json.dumps(case["gate_totals"], sort_keys=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Grid-search YOLO confidence and ByteTrack thresholds on local videos."
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--tracker", type=Path, default=ROOT_DIR / "configs" / "bytetrack_live.yaml")
    parser.add_argument("--video", type=Path, action="append", default=None)
    parser.add_argument("--person-confidence", type=_float_list, default=[0.10])
    parser.add_argument("--track-high", type=_float_list, default=[0.35, 0.40, 0.45])
    parser.add_argument("--track-low", type=_float_list, default=[0.10])
    parser.add_argument("--new-track", type=_float_list, default=[0.35, 0.40, 0.45, 0.50])
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    videos = args.video or [DEFAULT_VIDEO]
    config_payload = _load_config_payload(args.config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="smartcampus-bytetrack-tune-") as temp_dir:
        temp_root = Path(temp_dir)
        for person_confidence in args.person_confidence:
            for track_high in args.track_high:
                for track_low in args.track_low:
                    for new_track in args.new_track:
                        if track_low > track_high or new_track < track_low:
                            continue
                        case_id = _case_id(person_confidence, track_high, track_low, new_track)
                        tracker_path = temp_root / f"{case_id}.yaml"
                        _write_tracker_yaml(
                            tracker_path,
                            args.tracker,
                            track_high_thresh=track_high,
                            track_low_thresh=track_low,
                            new_track_thresh=new_track,
                        )
                        for video in videos:
                            print(f"Running {video.name} | {case_id} ...", flush=True)
                            case = _run_case(
                                video_path=video,
                                config_payload=config_payload,
                                tracker_path=tracker_path,
                                person_confidence=person_confidence,
                                max_frames=args.max_frames,
                            )
                            case.update(
                                {
                                    "case_id": case_id,
                                    "person_confidence": person_confidence,
                                    "track_high_thresh": track_high,
                                    "track_low_thresh": track_low,
                                    "new_track_thresh": new_track,
                                }
                            )
                            results.append(case)

    json_path = args.output_dir / "bytetrack_threshold_grid.json"
    csv_path = args.output_dir / "bytetrack_threshold_grid.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    flattened = [_flatten_result(case) for case in results]
    if flattened:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
            writer.writeheader()
            writer.writerows(flattened)

    by_score = sorted(results, key=_score)
    print("\nTop cases:")
    for case in by_score[:10]:
        retention = case["known_retention_after_lock"]
        retention_text = "--" if retention is None else f"{retention:.4f}"
        print(
            f"{case['case_id']:36} video={case['video'][:28]:28} "
            f"kept_multi={case['kept_multi_frames']:3d} raw_multi={case['raw_multi_frames']:3d} "
            f"guest_after_known={case['guest_after_known_frames']:3d} "
            f"missing_known={case['missing_known_after_lock_frames']:3d} "
            f"retention={retention_text} score={_score(case)[1]:.2f}"
        )
    print(f"\nSaved {json_path}")
    print(f"Saved {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
