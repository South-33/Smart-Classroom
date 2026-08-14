"""Replay a raw dual-camera take through pose, tracking, and passage logic.

Raw dataset recordings are intentionally independent of the production engine.
Older takes did not retain capture timestamps, so this evaluator aligns the
outside stream to the inside/master timeline by normalized frame position.
New takes provide a capture-timestamp-derived ``sync.json`` mapping, which is
then the authoritative cross-camera alignment source.

The output is a compact JSONL tracker trace plus a report. It is suitable for
debugging local motion classifiers without re-running YOLO for every policy
iteration.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable

# Running this file through ``python entry/evaluate_raw.py`` puts ``entry/``
# ahead of the standard library on sys.path.  That makes entry/inspect.py
# shadow the stdlib inspect module on Python 3.14, before NumPy/OpenCV load.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_DIR = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == _SCRIPT_DIR:
    sys.path.pop(0)
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

def _limit_native_threads() -> None:
    """Prevent tiny ByteTrack matrices from spinning every CPU core."""
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


_limit_native_threads()

import cv2  # noqa: E402

from smartcampus.backends.ultralytics_batched import (  # noqa: E402
    UltralyticsBatchedByteTracker,
)
from smartcampus.edge.motion import OnnxMotionClassifier  # noqa: E402
from smartcampus.pipeline_contract import (  # noqa: E402
    CANONICAL_DETECTOR_MAX_SIDE,
    CANONICAL_DETECTOR_SOURCE,
)
from smartcampus.edge.passage import (  # noqa: E402
    HandoffTransitionDetector,
    HandoffZone,
    PassagePolicy,
    PassageReconciler,
    TrackObservation,
)


def _video_metadata(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if fps <= 0.0 or frames <= 0:
        raise RuntimeError(f"Video has invalid timing metadata: {path}")
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": frames / fps,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def duration_normalized_pairs(
    master_frames: int,
    follower_frames: int,
) -> Iterable[tuple[int, int]]:
    """Pair every master frame with the same normalized follower position."""
    if master_frames <= 0 or follower_frames <= 0:
        return
    for master_index in range(master_frames):
        follower_index = round(
            master_index * (follower_frames - 1) / max(1, master_frames - 1)
        )
        yield master_index, follower_index


def _aligned_pairs(
    inside_path: Path,
    inside_frames: int,
    outside_frames: int,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    sync_path = inside_path.parent / "sync.json"
    if sync_path.exists():
        sync = json.loads(sync_path.read_text(encoding="utf-8"))
        mapping = sync.get("follower_frame_by_master")
        if isinstance(mapping, list) and len(mapping) >= inside_frames:
            pairs = [
                (inside_index, min(outside_frames - 1, max(0, int(mapping[inside_index]))))
                for inside_index in range(inside_frames)
            ]
            return pairs, {
                "strategy": "nearest_capture_timestamp",
                "source": sync_path.name,
                "capture_skew_ms": sync.get("capture_skew_ms"),
            }

    pairs = list(duration_normalized_pairs(inside_frames, outside_frames))
    return pairs, {
        "strategy": "duration_normalized_frame_position",
        "reason": "legacy recording has fixed-FPS video but no capture timestamps",
    }


def _read_frame(capture: cv2.VideoCapture, frame_index: int):
    current = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
    if current != frame_index:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_index}")
    return frame


def _track_payload(track: object) -> dict[str, Any]:
    return {
        "track_id": int(getattr(track, "track_id")),
        "bbox": [int(value) for value in getattr(track, "bbox")],
        "confidence": round(float(getattr(track, "confidence")), 5),
        "pose_direction": getattr(track, "pose_direction", None),
        "pose_keypoints": getattr(track, "pose_keypoints", None),
    }


def _observation(
    *,
    slot_id: str,
    camera_role: str,
    track: object,
    timestamp_ms: float,
    frame_index: int,
    frame_size: tuple[int, int],
) -> TrackObservation:
    return TrackObservation(
        slot_id=slot_id,
        camera_role=camera_role,  # type: ignore[arg-type]
        track_id=int(getattr(track, "track_id")),
        timestamp_ms=timestamp_ms,
        frame_index=frame_index,
        bbox=tuple(int(value) for value in getattr(track, "bbox")),
        frame_size=frame_size,
        pose_keypoints=getattr(track, "pose_keypoints", None),
        pose_direction=getattr(track, "pose_direction", None),
    )


def _score_events(
    actual: list[dict[str, Any]],
    ground_truth: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if ground_truth is None:
        return None
    expected = list(ground_truth.get("events") or [])
    unmatched_actual = set(range(len(actual)))
    matches: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for event in expected:
        start_ms = float(event["start_seconds"]) * 1000.0
        end_ms = float(event["end_seconds"]) * 1000.0
        candidates = [
            index
            for index in unmatched_actual
            if actual[index].get("direction") == event.get("direction")
            and start_ms <= float(actual[index]["timestamp_ms"]) <= end_ms
        ]
        if not candidates:
            misses.append(event)
            continue
        midpoint = (start_ms + end_ms) * 0.5
        selected = min(
            candidates,
            key=lambda index: abs(float(actual[index]["timestamp_ms"]) - midpoint),
        )
        unmatched_actual.remove(selected)
        matches.append({"expected": event, "actual": actual[selected]})
    false_events = [actual[index] for index in sorted(unmatched_actual)]
    precision = len(matches) / max(1, len(matches) + len(false_events))
    recall = len(matches) / max(1, len(expected))
    return {
        "expected_events": len(expected),
        "matched_events": len(matches),
        "missed_events": misses,
        "false_events": false_events,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        "matches": matches,
    }


def replay(
    *,
    inside_path: Path,
    outside_path: Path,
    detector_path: Path,
    tracker_config: Path,
    output_dir: Path,
    motion_model_path: Path | None,
    ground_truth: dict[str, Any] | None,
    detector_max_side: int,
    confidence: float,
) -> dict[str, Any]:
    inside_meta = _video_metadata(inside_path)
    outside_meta = _video_metadata(outside_path)
    pairs, alignment = _aligned_pairs(
        inside_path,
        inside_meta["frames"],
        outside_meta["frames"],
    )
    inside = cv2.VideoCapture(str(inside_path))
    outside = cv2.VideoCapture(str(outside_path))
    tracker = UltralyticsBatchedByteTracker(
        model_name=str(detector_path),
        tracker_name=str(tracker_config),
        confidence=confidence,
        task="pose",
        detector_max_side=detector_max_side,
        stream_count=2,
        frame_rates=[inside_meta["fps"], outside_meta["fps"]],
    )
    classifier = (
        None
        if motion_model_path is None
        else OnnxMotionClassifier(motion_model_path)
    )
    reconciler = PassageReconciler(
        PassagePolicy(enabled=True, shadow_only=True, minimum_confidence=0.70)
    )
    transition_reconciler = PassageReconciler(
        PassagePolicy(
            enabled=True,
            shadow_only=True,
            minimum_transition_ms=0.0,
            maximum_transition_ms=2_500.0,
            minimum_confidence=0.70,
            pending_ttl_ms=4_000.0,
        )
    )
    transition_detector = HandoffTransitionDetector(
        {
            "inside": HandoffZone(0.0, 0.45, minimum_box_height=0.55),
            "outside": HandoffZone(0.62, 1.0, minimum_box_height=0.50),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "tracker_trace.jsonl"
    direction_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    detection_frames = {"inside": 0, "outside": 0}
    track_ids = {"inside": set(), "outside": set()}
    processed_started = time.perf_counter()
    master_duration = float(inside_meta["duration_seconds"])

    try:
        with trace_path.open("w", encoding="utf-8") as trace:
            for pair_index, (inside_index, outside_index) in enumerate(pairs):
                inside_frame = _read_frame(inside, inside_index)
                outside_frame = _read_frame(outside, outside_index)
                timestamp_ms = inside_index / float(inside_meta["fps"]) * 1000.0
                results = tracker.track_frames(
                    [inside_frame, outside_frame],
                    stream_indices=[0, 1],
                )
                observations: list[TrackObservation] = []
                slots: dict[str, Any] = {}
                for slot_id, role, native_index, frame, result in (
                    ("A", "inside", inside_index, inside_frame, results[0]),
                    ("B", "outside", outside_index, outside_frame, results[1]),
                ):
                    tracks = result.person_tracks
                    if tracks:
                        detection_frames[role] += 1
                    track_ids[role].update(track.track_id for track in tracks)
                    frame_size = (frame.shape[1], frame.shape[0])
                    observations.extend(
                        _observation(
                            slot_id=slot_id,
                            camera_role=role,
                            track=track,
                            timestamp_ms=timestamp_ms,
                            frame_index=native_index,
                            frame_size=frame_size,
                        )
                        for track in tracks
                    )
                    slots[slot_id] = {
                        "frame_index": native_index,
                        "tracks": [_track_payload(track) for track in tracks],
                    }

                evidences = [] if classifier is None else classifier.classify(observations)
                for evidence in evidences:
                    evidence_counts[evidence.state] += 1
                    reconciler.observe(evidence)
                transition_evidences = transition_detector.observe(
                    observations,
                    timestamp_ms=timestamp_ms,
                )
                for evidence in transition_evidences:
                    transition_reconciler.observe(evidence)
                trace.write(
                    json.dumps(
                        {
                            "pair_index": pair_index,
                            "timestamp_ms": round(timestamp_ms, 3),
                            "A": slots["A"],
                            "B": slots["B"],
                            "motion": [
                                {
                                    "slot_id": evidence.slot_id,
                                    "camera_role": evidence.camera_role,
                                    "track_id": evidence.track_id,
                                    "state": evidence.state,
                                    "confidence": round(evidence.confidence, 5),
                                }
                                for evidence in evidences
                            ],
                            "transitions": [
                                {
                                    "slot_id": evidence.slot_id,
                                    "camera_role": evidence.camera_role,
                                    "track_id": evidence.track_id,
                                    "state": evidence.state,
                                    "confidence": round(evidence.confidence, 5),
                                }
                                for evidence in transition_evidences
                            ],
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                if pair_index and pair_index % 150 == 0:
                    print(f"processed {pair_index}/{len(pairs)} pairs", flush=True)
    finally:
        inside.release()
        outside.release()

    confirmed = [
        event.payload()
        for event in reconciler.events
        if event.status == "confirmed"
    ]
    for evidence in transition_detector.flush(master_duration * 1000.0 + 1_000.0):
        transition_reconciler.observe(evidence)
    transition_confirmed = [
        event.payload()
        for event in transition_reconciler.events
        if event.status == "confirmed"
    ]
    direction_counts.update(str(event["direction"]) for event in confirmed)
    elapsed = time.perf_counter() - processed_started
    report = {
        "schema_version": 1,
        "alignment": {
            **alignment,
            "pairs": len(pairs),
            "inside_source_frames": inside_meta["frames"],
            "outside_source_frames": outside_meta["frames"],
            "outside_time_at_30s_master": round(
                30.0
                * (outside_meta["frames"] - 1)
                / max(1, inside_meta["frames"] - 1),
                4,
            ),
        },
        "videos": {"inside": inside_meta, "outside": outside_meta},
        "replay": {
            "detector": str(detector_path),
            "detector_max_side": detector_max_side,
            "confidence": confidence,
            "motion_model": (
                None if motion_model_path is None else str(motion_model_path)
            ),
            "elapsed_seconds": round(elapsed, 3),
            "pairs_per_second": round(len(pairs) / max(1e-9, elapsed), 3),
            "detection_frames": detection_frames,
            "unique_track_ids": {
                role: len(values) for role, values in track_ids.items()
            },
            "motion_state_counts": dict(evidence_counts),
        },
        "confirmed_events": confirmed,
        "confirmed_directions": dict(direction_counts),
        "score": _score_events(confirmed, ground_truth),
        "transition_candidate": {
            "evaluation_scope": (
                "Feasibility only: handoff zones were selected from this take; "
                "the score is not held-out reliability."
            ),
            "zones": {
                "inside": {
                    "x": [0.0, 0.45],
                    "minimum_foot_y": 0.80,
                    "minimum_box_height": 0.55
                },
                "outside": {
                    "x": [0.62, 1.0],
                    "minimum_foot_y": 0.80,
                    "minimum_box_height": 0.50
                }
            },
            "confirmed_events": transition_confirmed,
            "score": _score_events(transition_confirmed, ground_truth),
        },
        "trace": trace_path.name,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--inside", default="cam_A.mp4")
    parser.add_argument("--outside", default="cam_B.mp4")
    parser.add_argument(
        "--detector",
        type=Path,
        default=Path(CANONICAL_DETECTOR_SOURCE),
    )
    parser.add_argument(
        "--tracker-config",
        type=Path,
        default=Path("pipeline/config/bytetrack_live.yaml"),
    )
    parser.add_argument("--motion-model", type=Path)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-max-side", type=int, default=CANONICAL_DETECTOR_MAX_SIDE)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    ground_truth = (
        None
        if args.ground_truth is None
        else json.loads(args.ground_truth.read_text(encoding="utf-8"))
    )
    report = replay(
        inside_path=args.session / args.inside,
        outside_path=args.session / args.outside,
        detector_path=args.detector,
        tracker_config=args.tracker_config,
        output_dir=args.output,
        motion_model_path=args.motion_model,
        ground_truth=ground_truth,
        detector_max_side=args.detector_max_side,
        confidence=args.confidence,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
