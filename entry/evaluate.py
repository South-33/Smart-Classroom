"""Historical evaluator for the retired learned passage-motion model.

Production passage is model-free. This remains only for reproducing the old
classifier experiments; `entry/evaluate_raw.py` is the current passage replay.

The evaluator consumes the exact tracker/pose snapshots captured alongside a
new operator recording. It scores one labelled take at a time, never mixes
windows between takes, and reports event misses, duplicates, and false events.
It intentionally skips labels such as ``Two people crossing`` until they have
per-person ground truth rather than silently calling them correct.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Iterable, Literal

from smartcampus.edge.config import load_production_config
from smartcampus.edge.motion import OnnxMotionClassifier
from smartcampus.edge.passage import PassagePolicy, PassageReconciler, TrackObservation, doorway_position_from_image
from smartcampus.edge.recording import list_recordings, load_manifest


ExpectedDirection = Literal["entry", "exit"] | None


def expected_direction(classification: str) -> ExpectedDirection | Literal["skip"]:
    normalized = classification.strip().lower()
    if normalized == "entry":
        return "entry"
    if normalized == "exit":
        return "exit"
    if normalized in {"approach then turn away", "no crossing", "loiter near doorway"}:
        return None
    return "skip"


def score_take(expected: ExpectedDirection, actual: Iterable[str]) -> dict[str, int]:
    directions = list(actual)
    if expected is None:
        return {
            "true_negative": int(not directions),
            "true_positive": 0,
            "missed": 0,
            "duplicates": 0,
            "false_events": len(directions),
        }
    matching = sum(direction == expected for direction in directions)
    return {
        "true_negative": 0,
        "true_positive": int(matching > 0),
        "missed": int(matching == 0),
        "duplicates": max(0, matching - 1),
        "false_events": len(directions) - matching,
    }


def evaluate_recording(
    session_dir: Path,
    *,
    model_path: Path,
    policy: PassagePolicy,
    doorway_lines: dict[str, tuple[float, float, float, float]],
) -> dict[str, Any]:
    manifest = load_manifest(session_dir)
    label = manifest.get("label") or {}
    expected = expected_direction(str(label.get("classification") or ""))
    if expected == "skip":
        return {"session_id": manifest.get("session_id"), "status": "skipped", "reason": "label needs per-person ground truth"}
    cameras = manifest.get("cameras") or {}
    classifier = OnnxMotionClassifier(model_path)
    reconciler = PassageReconciler(replace(policy, enabled=True, shadow_only=True))
    matched_samples = 0
    total_samples = 0
    samples_path = session_dir / str(manifest.get("samples_file") or "samples.jsonl")
    with samples_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total_samples += 1
            sample = json.loads(line)
            observations = list(_sample_observations(sample, cameras, doorway_lines))
            if observations:
                matched_samples += 1
            for evidence in classifier.classify(observations):
                reconciler.observe(evidence)
    confirmed = [
        event.direction
        for event in reconciler.events
        if event.status == "confirmed"
    ]
    return {
        "session_id": manifest.get("session_id"),
        "classification": label.get("classification"),
        "status": "evaluated",
        "expected": expected,
        "confirmed": confirmed,
        "matched_samples": matched_samples,
        "total_samples": total_samples,
        "coverage": round(matched_samples / max(1, total_samples), 4),
        **score_take(expected, confirmed),
    }


def _sample_observations(
    sample: dict[str, Any],
    cameras: dict[str, Any],
    doorway_lines: dict[str, tuple[float, float, float, float]],
) -> Iterable[TrackObservation]:
    track_payloads = sample.get("tracks") or {}
    for slot_id in ("A", "B"):
        item = track_payloads.get(slot_id) or {}
        if not item.get("matched"):
            continue
        camera = cameras.get(slot_id) or {}
        role = _camera_role(camera.get("role"))
        frame_size = item.get("frame_size")
        frame = sample.get(slot_id) or {}
        if role is None or not isinstance(frame_size, (list, tuple)) or len(frame_size) != 2:
            continue
        if not isinstance(frame.get("captured_at_ns"), int):
            continue
        for track in item.get("tracks") or []:
            if not isinstance(track, dict):
                continue
            bbox = track.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            size = (int(frame_size[0]), int(frame_size[1]))
            try:
                yield TrackObservation(
                    slot_id=slot_id,
                    camera_role=role,
                    track_id=int(track["track_id"]),
                    timestamp_ms=float(frame["captured_at_ns"]) / 1_000_000.0,
                    frame_index=int(frame.get("frame_index") or -1),
                    bbox=tuple(int(round(float(value))) for value in bbox),  # type: ignore[arg-type]
                    frame_size=size,
                    pose_keypoints=_pose(track.get("pose_keypoints")),
                    pose_direction=str(track.get("pose_direction") or "UNCERTAIN"),
                    doorway_position=doorway_position_from_image(
                        bbox, size, doorway_lines.get(role)
                    ),
                )
            except (KeyError, TypeError, ValueError):
                continue


def _camera_role(value: object) -> Literal["inside", "outside"] | None:
    normalized = str(value or "").strip().lower()
    if "inside" in normalized:
        return "inside"
    if "outside" in normalized:
        return "outside"
    return None


def _pose(value: object) -> tuple[tuple[float, float, float], ...] | None:
    if not isinstance(value, list):
        return None
    points = tuple(
        tuple(float(component) for component in point[:3])
        for point in value
        if isinstance(point, list) and len(point) >= 3
    )
    return points or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_production_config(args.config)
    lines = config.passage.doorway_lines
    if set(lines) != {"inside", "outside"}:
        parser.error("config needs passage.doorway_lines for inside and outside")
    results = [
        evaluate_recording(
            session_dir,
            model_path=args.model,
            policy=config.passage,
            doorway_lines=lines,
        )
        for session_dir, manifest in list_recordings(args.recordings)
        if manifest.get("state") == "complete"
    ]
    totals = {
        key: sum(int(item.get(key) or 0) for item in results if item.get("status") == "evaluated")
        for key in ("true_negative", "true_positive", "missed", "duplicates", "false_events")
    }
    report = {"takes": results, "totals": totals}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
