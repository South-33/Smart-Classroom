"""Select a small, recent, diverse archive sample for current-tracker replay."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORDING_ROOT = ROOT / "output" / "automatic_recordings"
DEFAULT_OUTPUT = ROOT / "output" / "validation" / "continuity_rescue_replay_manifest.json"


def _display(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _duration(manifest: Mapping[str, Any]) -> float:
    timing = manifest.get("timing")
    if isinstance(timing, Mapping):
        value = timing.get("coverage_duration_seconds")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(0.0, float(value))
    value = manifest.get("duration_seconds")
    return max(0.0, float(value)) if isinstance(value, (int, float)) else 0.0


def _historical_face_presence(review_summary: Mapping[str, Any]) -> tuple[int, float]:
    samples = 0
    max_span_seconds = 0.0
    for row in review_summary.get("known_presence") or ():
        if not isinstance(row, Mapping):
            continue
        try:
            row_samples = max(0, int(row.get("samples") or 0))
        except (TypeError, ValueError):
            row_samples = 0
        try:
            first = float(row.get("first_at_seconds"))
            last = float(row.get("last_at_seconds"))
            span = max(0.0, last - first)
        except (TypeError, ValueError):
            span = 0.0
        samples += row_samples
        max_span_seconds = max(max_span_seconds, span)
    return samples, max_span_seconds


def _saved_video_is_native_resolution(manifest: Mapping[str, Any]) -> bool:
    saved = manifest.get("saved_video_size")
    if saved is None:
        return True
    if not isinstance(saved, (list, tuple)) or len(saved) != 2:
        return False
    try:
        saved_size = [int(saved[0]), int(saved[1])]
    except (TypeError, ValueError):
        return False
    source_sizes = manifest.get("source_frame_sizes")
    source_sizes = source_sizes if isinstance(source_sizes, Mapping) else {}
    if not source_sizes:
        return False
    for slot in ("A", "B"):
        source = source_sizes.get(slot)
        if not isinstance(source, (list, tuple)) or len(source) != 2:
            return False
        try:
            if [int(source[0]), int(source[1])] != saved_size:
                return False
        except (TypeError, ValueError):
            return False
    return True


def select_workloads(recording_root: Path, *, max_groups: int) -> list[dict[str, Any]]:
    if max_groups <= 0:
        raise ValueError("max_groups must be positive")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for manifest_path in recording_root.glob("*/manifest.json"):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            continue
        metadata = manifest.get("metadata")
        metadata = metadata if isinstance(metadata, Mapping) else {}
        if str(metadata.get("retention_class") or "") != "event":
            continue
        if str(manifest.get("state") or "") == "recording":
            continue
        event_group_id = str(metadata.get("event_group_id") or "").strip()
        if not event_group_id:
            continue
        reasons = {str(value) for value in metadata.get("trigger_reasons") or ()}
        if "doorway_person" not in reasons:
            continue
        review_summary = manifest.get("review_summary")
        review_summary = review_summary if isinstance(review_summary, Mapping) else {}
        historical_known_count = int(review_summary.get("known_count") or 0)
        if historical_known_count <= 0:
            # This is only a clip-selection heuristic. Historical recognition
            # and saved track IDs never become replay truth; requiring a prior
            # accepted face simply avoids spending current-tracker replay on
            # idle tails and old detector-only false positives.
            continue
        if not _saved_video_is_native_resolution(manifest):
            # Do not synthesize production-equivalent pixels by upscaling old
            # recorder output. Current face truth is part of the qualification
            # boundary, so lossy resized archive media is coverage-ineligible.
            continue
        historical_known_samples, historical_known_max_span_seconds = (
            _historical_face_presence(review_summary)
        )
        videos = manifest.get("videos")
        videos = videos if isinstance(videos, Mapping) else {}
        video_a = manifest_path.parent / str(videos.get("A") or "")
        video_b = manifest_path.parent / str(videos.get("B") or "")
        if not video_a.is_file() or not video_b.is_file():
            continue
        grouped[event_group_id].append(
            {
                "session": manifest_path.parent.name,
                "event_group_id": event_group_id,
                "started_at": str(manifest.get("started_at") or ""),
                "duration_seconds": _duration(manifest),
                "historical_known_count": historical_known_count,
                "historical_known_samples": historical_known_samples,
                "historical_known_max_span_seconds": historical_known_max_span_seconds,
                "historical_peak_people": int(review_summary.get("peak_people") or 0),
                "video_a": video_a,
                "video_b": video_b,
            }
        )

    representatives: list[dict[str, Any]] = []
    for rows in grouped.values():
        representative = max(
            rows,
            key=lambda row: (
                int(row["historical_known_samples"]),
                float(row["historical_known_max_span_seconds"]),
                int(row["historical_known_count"]),
                int(row["historical_peak_people"]),
                float(row["duration_seconds"]),
                str(row["started_at"]),
                str(row["session"]),
            ),
        )
        representative = dict(representative)
        representative["group_latest_started_at"] = max(
            str(row["started_at"]) for row in rows
        )
        representatives.append(representative)
    representatives.sort(
        key=lambda row: (
            int(row["historical_known_samples"]),
            float(row["historical_known_max_span_seconds"]),
            int(row["historical_known_count"]),
            str(row["group_latest_started_at"]),
            str(row["session"]),
        ),
        reverse=True,
    )

    workloads: list[dict[str, Any]] = []
    for index, row in enumerate(representatives[:max_groups], start=1):
        workloads.append(
            {
                "name": f"continuity_archive_{index:02d}_{row['session']}",
                "scene_class": "hard",
                "description": (
                    "Retained doorway event replayed through the current production tracker "
                    "for continuity-rescue development evidence."
                ),
                "tags": ["continuity-rescue", "archive", "doorway-event"],
                "video_a": _display(Path(row["video_a"])),
                "video_b": _display(Path(row["video_b"])),
                "requirements": {},
                "source_session": row["session"],
                "source_event_group_id": row["event_group_id"],
                "source_duration_seconds": round(float(row["duration_seconds"]), 3),
                "selection_historical_known_count": int(row["historical_known_count"]),
                "selection_historical_known_samples": int(row["historical_known_samples"]),
                "selection_historical_known_max_span_seconds": round(
                    float(row["historical_known_max_span_seconds"]), 3
                ),
                "selection_historical_peak_people": int(row["historical_peak_people"]),
            }
        )
    return workloads


def build_manifest(recording_root: Path, *, max_groups: int) -> dict[str, Any]:
    workloads = select_workloads(recording_root, max_groups=max_groups)
    if not workloads:
        raise RuntimeError("no closed doorway event recordings with both camera videos were found")
    return {
        "version": 1,
        "mode": "current_tracker_continuity_rescue_archive_diagnostic",
        "qualification_eligible": False,
        "decision_support": "coverage_diagnostic_only",
        "promotion_gate_source": "live_continuity_harvest",
        "selection": {
            "strategy": "strongest_native_face_confirmed_distinct_event_groups",
            "max_groups": max_groups,
            "recording_root": _display(recording_root),
            "selection_only_note": (
                "Historical face presence is used only to choose likely-real-person clips; "
                "more face-confirmed samples and longer confirmed spans rank first. "
                "Lossy resized recorder clips are excluded rather than upscaled. Historical "
                "identities and saved track IDs are not replay evidence."
            ),
        },
        "workloads": workloads,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-root", type=Path, default=DEFAULT_RECORDING_ROOT)
    parser.add_argument(
        "--max-groups",
        type=int,
        default=1,
        help=(
            "Diagnostic archive groups to replay. One is the safe default because archive "
            "replay cannot replace live later-face truth and temporarily stops the engine."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    recording_root = args.recording_root
    if not recording_root.is_absolute():
        recording_root = ROOT / recording_root
    output = args.output if args.output.is_absolute() else ROOT / args.output
    result = build_manifest(recording_root.resolve(), max_groups=args.max_groups)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"workloads": len(result["workloads"]), **result["selection"]}, sort_keys=True))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
