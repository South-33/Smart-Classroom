from __future__ import annotations

"""Verify and pixel-screen a frozen archive benchmark without model metadata."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

# Keep the operator-facing review helper runnable directly from the repository
# root, just like the pilot harness that also imports it.
_PIPELINE_SRC = Path(__file__).resolve().parents[3] / "src"
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

from smartcampus.runtime.recording_sessions import (
    RECORDING_COMPLETE_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
)

from pipeline.validation.experiments.passage_research.archive_blind_benchmark import (
    MEDIA_NAMES,
    _file_sha256,
    _parse_time,
)


TRUTH_MEDIA_NAMES = MEDIA_NAMES
TRUTH_PROVENANCE_NAMES = (
    RECORDING_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
)
MOTION_SCORE_ID = "mean_grayscale_absdiff_v1"


@dataclass(frozen=True)
class ReviewSegment:
    unit_id: str
    shard: str
    session_id: str
    session_started_at: datetime
    segment_started_at: datetime
    segment_finished_at: datetime
    target_fps: float
    timing_origin_at: datetime | None = None
    timing_mode: str = "legacy_observed_wall"
    coordinate_system: str = "wall_clock_utc"


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds")


def _required_time(value: object) -> datetime:
    parsed = _parse_time(value)
    if parsed is None:
        raise ValueError(f"missing timestamp: {value!r}")
    return parsed


def review_segments(plan: dict[str, Any]) -> list[ReviewSegment]:
    segments: list[ReviewSegment] = []
    chronological = plan["shards"]["chronological_coverage"]["windows"]
    for window in chronological:
        window_start = _required_time(window["started_at"])
        window_finish = _required_time(window["finished_at"])
        for session in window["sessions"]:
            session_start = _required_time(session["started_at"])
            session_finish = _required_time(session["finished_at"])
            start = max(window_start, session_start)
            finish = min(window_finish, session_finish)
            if finish <= start:
                continue
            segments.append(
                ReviewSegment(
                    unit_id=str(window["window_id"]),
                    shard="chronological_coverage",
                    session_id=str(session["session_id"]),
                    session_started_at=session_start,
                    segment_started_at=start,
                    segment_finished_at=finish,
                    target_fps=float(session["target_fps"]),
                )
            )

    high_cadence = plan["shards"]["high_cadence_enrichment"]["sessions"]
    for session in high_cadence:
        start = _required_time(session["started_at"])
        finish = _required_time(session["finished_at"])
        coordinate_system = str(session.get("coordinate_system") or "wall_clock_utc")
        source_relative = coordinate_system == "clip_source_relative_v1"
        segments.append(
            ReviewSegment(
                unit_id=str(session["session_sample_id"]),
                shard="high_cadence_enrichment",
                session_id=str(session["session_id"]),
                session_started_at=start,
                segment_started_at=start,
                segment_finished_at=finish,
                target_fps=float(session["target_fps"]),
                timing_origin_at=start if source_relative else None,
                timing_mode="source_relative" if source_relative else "legacy_observed_wall",
                coordinate_system=coordinate_system,
            )
        )
    return segments


def verify_truth_media(plan: dict[str, Any], media_root: Path) -> dict[str, Any]:
    expected = {str(row["session_id"]): row["files"] for row in plan["selected_media"]}
    verified = 0
    mismatches: list[dict[str, str]] = []
    required_file_count = 0
    for session_id, files in sorted(expected.items()):
        required_names = list(TRUTH_MEDIA_NAMES)
        required_names.extend(name for name in TRUTH_PROVENANCE_NAMES if name in files)
        required_file_count += len(required_names)
        for name in required_names:
            path = media_root / session_id / name
            expected_row = files[name]
            if not path.is_file():
                mismatches.append({"session_id": session_id, "file": name, "error": "missing"})
                continue
            actual_bytes = path.stat().st_size
            if actual_bytes != int(expected_row["bytes"]):
                mismatches.append(
                    {
                        "session_id": session_id,
                        "file": name,
                        "error": f"bytes {actual_bytes} != {expected_row['bytes']}",
                    }
                )
                continue
            actual_sha = _file_sha256(path)
            if actual_sha != str(expected_row["sha256"]):
                mismatches.append(
                    {
                        "session_id": session_id,
                        "file": name,
                        "error": f"sha256 {actual_sha} != {expected_row['sha256']}",
                    }
                )
                continue
            verified += 1
    return {
        "session_count": len(expected),
        "required_file_count": required_file_count,
        "verified_file_count": verified,
        "mismatches": mismatches,
        "passed": not mismatches,
    }


def _timing_map(path: Path, *, mode: str = "legacy_observed_wall") -> dict[int, float]:
    result: dict[int, float] = {}
    source_origin_ms: float | None = None
    with path.open("r", encoding="utf-8") as handle:
        for order, raw in enumerate(handle):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            index = int(row.get("video_index", row.get("sample_index", order)))
            if mode == "source_relative":
                if row.get("pair_source_offset_ms") is None:
                    raise RuntimeError(
                        f"strict source timing is incomplete for {path.parent.name} frame {index}"
                    )
                source_offset_ms = float(row["pair_source_offset_ms"])
                if source_origin_ms is None:
                    source_origin_ms = source_offset_ms
                result[index] = (source_offset_ms - source_origin_ms) / 1000.0
            elif row.get("observed_wall_offset_ms") is not None:
                result[index] = float(row["observed_wall_offset_ms"]) / 1000.0
            elif row.get("encoded_at_seconds") is not None:
                result[index] = float(row["encoded_at_seconds"])
    return result


def _small_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)


def motion_navigation_score(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Return cheap whole-frame grayscale change for candidate-blind navigation.

    This intentionally keeps the original archive-screen scale. Exposure,
    lighting, and other global scene changes can score highly, so callers must
    treat the result as review ordering only, never as person or crossing truth.
    """

    if previous is None:
        return 0.0
    return float(np.mean(cv2.absdiff(current, previous)) / 255.0)


def _screen_segment(
    segment: ReviewSegment,
    media_root: Path,
    *,
    sample_interval_seconds: float,
) -> list[dict[str, Any]]:
    session_dir = media_root / segment.session_id
    timing = _timing_map(session_dir / "timing.jsonl", mode=segment.timing_mode)
    cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
    cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError(f"could not open paired media for {segment.session_id}")
    try:
        fps_a = float(cap_a.get(cv2.CAP_PROP_FPS)) or segment.target_fps
        fps_b = float(cap_b.get(cv2.CAP_PROP_FPS)) or segment.target_fps
        count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
        count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
        if abs(fps_a - fps_b) > 0.01 or count_a != count_b:
            raise RuntimeError(
                f"unaligned saved pair for {segment.session_id}: "
                f"A={count_a}@{fps_a:.4f}, B={count_b}@{fps_b:.4f}"
            )
        fps = fps_a
        step = max(1, int(round(fps * sample_interval_seconds)))
        records: list[dict[str, Any]] = []
        previous_a: np.ndarray | None = None
        previous_b: np.ndarray | None = None
        for video_index in range(count_a):
            ok_a, frame_a = cap_a.read()
            ok_b, frame_b = cap_b.read()
            if not ok_a or not ok_b or frame_a is None or frame_b is None:
                break
            if video_index % step:
                continue
            if segment.timing_mode == "source_relative" and video_index not in timing:
                raise RuntimeError(
                    f"strict timing is missing saved frame {video_index} for {segment.session_id}"
                )
            offset = timing.get(video_index, float(video_index) / fps)
            timing_origin = segment.timing_origin_at or segment.session_started_at
            wall = timing_origin + timedelta(seconds=offset)
            if wall < segment.segment_started_at or wall >= segment.segment_finished_at:
                previous_a = previous_b = None
                continue
            gray_a = _small_gray(frame_a)
            gray_b = _small_gray(frame_b)
            if previous_a is None or previous_b is None:
                score_a = score_b = 0.0
            else:
                score_a = motion_navigation_score(previous_a, gray_a)
                score_b = motion_navigation_score(previous_b, gray_b)
            records.append(
                {
                    "unit_id": segment.unit_id,
                    "shard": segment.shard,
                    "session_id": segment.session_id,
                    "video_index": video_index,
                    "wall_time": _iso(wall),
                    "clip_time_seconds": (
                        round((wall - segment.session_started_at).total_seconds(), 6)
                        if segment.coordinate_system == "clip_source_relative_v1"
                        else None
                    ),
                    "score_a": round(score_a, 8),
                    "score_b": round(score_b, 8),
                    "score": round(max(score_a, score_b), 8),
                }
            )
            previous_a, previous_b = gray_a, gray_b
        return records
    finally:
        cap_a.release()
        cap_b.release()


def _handoff_motion_summary(
    rows: list[dict[str, Any]],
    *,
    maximum_lag_seconds: float = 6.0,
    different_units_only: bool = False,
) -> dict[str, Any]:
    """Return a pixel-only cross-camera motion handoff hint for triage.

    The score is deliberately not a passage detector. It only prioritizes
    candidate-blind human review by asking whether motion on one camera is
    followed shortly by motion on the other. Passage truth still comes only
    from reviewing the synchronized A/B media.
    """

    if maximum_lag_seconds <= 0.0:
        raise ValueError("maximum_lag_seconds must be positive")
    ordered = sorted(rows, key=lambda row: _required_time(row["wall_time"]))
    best_entry = (0.0, None, None, None, None, None, None)
    best_exit = (0.0, None, None, None, None, None, None)
    for later_index, later in enumerate(ordered):
        later_time = _required_time(later["wall_time"])
        later_a = float(later["score_a"])
        later_b = float(later["score_b"])
        for earlier_index in range(later_index - 1, -1, -1):
            earlier = ordered[earlier_index]
            if different_units_only and str(earlier.get("unit_id")) == str(later.get("unit_id")):
                continue
            earlier_time = _required_time(earlier["wall_time"])
            lag_seconds = (later_time - earlier_time).total_seconds()
            if lag_seconds > maximum_lag_seconds:
                break
            if lag_seconds <= 0.0:
                continue
            entry_score = float(earlier["score_b"]) * later_a
            exit_score = float(earlier["score_a"]) * later_b
            if entry_score > best_entry[0]:
                best_entry = (
                    entry_score,
                    earlier["wall_time"],
                    later["wall_time"],
                    earlier.get("unit_id"),
                    later.get("unit_id"),
                    earlier.get("session_id"),
                    later.get("session_id"),
                )
            if exit_score > best_exit[0]:
                best_exit = (
                    exit_score,
                    earlier["wall_time"],
                    later["wall_time"],
                    earlier.get("unit_id"),
                    later.get("unit_id"),
                    earlier.get("session_id"),
                    later.get("session_id"),
                )
    return {
        "handoff_motion_max_lag_seconds": maximum_lag_seconds,
        "different_units_only": different_units_only,
        "entry_handoff_motion_score": round(best_entry[0], 8),
        "entry_handoff_motion_from": best_entry[1],
        "entry_handoff_motion_to": best_entry[2],
        "entry_handoff_motion_from_unit": best_entry[3],
        "entry_handoff_motion_to_unit": best_entry[4],
        "entry_handoff_motion_from_session": best_entry[5],
        "entry_handoff_motion_to_session": best_entry[6],
        "exit_handoff_motion_score": round(best_exit[0], 8),
        "exit_handoff_motion_from": best_exit[1],
        "exit_handoff_motion_to": best_exit[2],
        "exit_handoff_motion_from_unit": best_exit[3],
        "exit_handoff_motion_to_unit": best_exit[4],
        "exit_handoff_motion_from_session": best_exit[5],
        "exit_handoff_motion_to_session": best_exit[6],
        "handoff_motion_score": round(max(best_entry[0], best_exit[0]), 8),
    }


def _unit_summary(unit_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"unit_id": unit_id, "sample_count": 0}
    a = np.asarray([float(row["score_a"]) for row in rows], dtype=np.float64)
    b = np.asarray([float(row["score_b"]) for row in rows], dtype=np.float64)
    return {
        "unit_id": unit_id,
        "shard": rows[0]["shard"],
        "sample_count": len(rows),
        "started_at": rows[0]["wall_time"],
        "finished_at": rows[-1]["wall_time"],
        "max_score_a": round(float(a.max()), 8),
        "max_score_b": round(float(b.max()), 8),
        "p99_score_a": round(float(np.quantile(a, 0.99)), 8),
        "p99_score_b": round(float(np.quantile(b, 0.99)), 8),
        **_handoff_motion_summary(rows),
    }


def _review_boundary_summaries(
    rows: list[dict[str, Any]], *, maximum_gap_seconds: float = 2.0
) -> list[dict[str, Any]]:
    """Summarize adjacent recorder boundaries for candidate-blind review navigation.

    Recorder rotation is an implementation boundary, not a physical episode boundary.
    Each result covers exactly one neighboring unit pair, so a long run of short
    chunks never turns into one giant pseudo-episode. The grouping uses frozen
    timestamps only and never changes selection or truth.
    """

    if maximum_gap_seconds < 0.0:
        raise ValueError("maximum_gap_seconds must be non-negative")
    rows_by_unit: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_unit.setdefault(str(row["unit_id"]), []).append(row)
    ordered_units = sorted(
        rows_by_unit.items(),
        key=lambda item: _required_time(
            min(item[1], key=lambda row: _required_time(row["wall_time"]))["wall_time"]
        ),
    )
    normalized_units = [
        (unit_id, sorted(unit_rows, key=lambda row: _required_time(row["wall_time"])))
        for unit_id, unit_rows in ordered_units
    ]
    boundaries: list[dict[str, Any]] = []
    for index, ((before_id, before_rows), (after_id, after_rows)) in enumerate(
        zip(normalized_units, normalized_units[1:]), 1
    ):
        before_finish = _required_time(before_rows[-1]["wall_time"])
        after_start = _required_time(after_rows[0]["wall_time"])
        gap_seconds = (after_start - before_finish).total_seconds()
        if gap_seconds < 0.0 or gap_seconds > maximum_gap_seconds:
            continue
        boundary_rows = before_rows + after_rows
        summary = _handoff_motion_summary(boundary_rows, different_units_only=True)
        boundaries.append(
            {
                "boundary_id": f"B{index:03d}",
                "maximum_unit_gap_seconds": maximum_gap_seconds,
                "gap_seconds": round(gap_seconds, 6),
                "unit_ids": [before_id, after_id],
                "session_ids": [
                    str(before_rows[0]["session_id"]),
                    str(after_rows[0]["session_id"]),
                ],
                "before_finished_at": before_rows[-1]["wall_time"],
                "after_started_at": after_rows[0]["wall_time"],
                **summary,
            }
        )
    return boundaries


def _separated_centers(
    rows: list[dict[str, Any]],
    *,
    peak_count: int = 8,
    uniform_count: int = 5,
    minimum_separation_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    if not rows:
        return []
    ordered = sorted(rows, key=lambda row: str(row["wall_time"]))
    chosen: list[dict[str, Any]] = []

    def timestamp(row: dict[str, Any]) -> float:
        return _required_time(row["wall_time"]).timestamp()

    for row in sorted(rows, key=lambda item: float(item["score"]), reverse=True):
        when = timestamp(row)
        if all(abs(when - timestamp(other)) >= minimum_separation_seconds for other in chosen):
            chosen.append(row)
        if len(chosen) >= peak_count:
            break

    if uniform_count > 0:
        positions = np.linspace(0, len(ordered) - 1, min(uniform_count, len(ordered)))
        for position in positions:
            row = ordered[int(round(float(position)))]
            when = timestamp(row)
            if all(abs(when - timestamp(other)) >= 0.25 for other in chosen):
                chosen.append(row)
    return sorted(chosen, key=timestamp)


def _read_pair_frame(media_root: Path, row: dict[str, Any], *, offset_frames: int) -> np.ndarray:
    session_id = str(row["session_id"])
    index = max(0, int(row["video_index"]) + int(offset_frames))
    frames: list[np.ndarray] = []
    for name in ("camera_a.mp4", "camera_b.mp4"):
        capture = cv2.VideoCapture(str(media_root / session_id / name))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok or frame is None:
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frames.append(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA))
    return np.hstack(frames)


def build_triage_sheets(
    motion_payload: dict[str, Any],
    media_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Build compact candidate-blind A/B sheets for prioritizing full human review."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_unit: dict[str, list[dict[str, Any]]] = {}
    for row in motion_payload["records"]:
        rows_by_unit.setdefault(str(row["unit_id"]), []).append(row)

    index: list[dict[str, Any]] = []
    for unit in motion_payload["units"]:
        unit_id = str(unit["unit_id"])
        rows = rows_by_unit.get(unit_id, [])
        centers = _separated_centers(rows)
        if not centers:
            continue
        sheet = np.zeros((len(centers) * 160, 3 * 480, 3), dtype=np.uint8)
        rendered: list[dict[str, Any]] = []
        for row_index, center in enumerate(centers):
            session_id = str(center["session_id"])
            capture = cv2.VideoCapture(str(media_root / session_id / "camera_a.mp4"))
            fps = float(capture.get(cv2.CAP_PROP_FPS)) or 1.0
            capture.release()
            half_second = max(1, int(round(fps * 0.5)))
            y = row_index * 160
            when = (
                f"t={float(center['clip_time_seconds']):.3f}s"
                if center.get("clip_time_seconds") is not None
                else str(center["wall_time"])
            )
            label = f"{unit_id} {when} {session_id} motion={float(center['score']):.4f}"
            cv2.putText(
                sheet,
                label,
                (5, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            for column, frame_offset in enumerate((-half_second, 0, half_second)):
                pair = _read_pair_frame(media_root, center, offset_frames=frame_offset)
                cv2.putText(
                    pair,
                    f"{frame_offset / fps:+.1f}s | A inside | B outside",
                    (5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                sheet[y + 25 : y + 160, column * 480 : (column + 1) * 480] = pair
            rendered.append(
                {
                    "session_id": session_id,
                    "video_index": int(center["video_index"]),
                    "wall_time": center["wall_time"],
                    "clip_time_seconds": center.get("clip_time_seconds"),
                    "motion_score": float(center["score"]),
                }
            )
        path = output_dir / f"{unit_id}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"could not write triage sheet: {path}")
        index.append(
            {
                "unit_id": unit_id,
                "shard": unit.get("shard"),
                "sheet": str(path),
                "centers": rendered,
            }
        )
    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind triage only; not passage truth",
        "selection_sha256": motion_payload["selection_sha256"],
        "input_contract": motion_payload["input_contract"],
        "units": index,
    }
    (output_dir / "index.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _motion_episodes(
    rows: list[dict[str, Any]],
    *,
    score_field: str,
    threshold: float,
    maximum_gap_seconds: float = 1.1,
) -> list[list[dict[str, Any]]]:
    chosen = [row for row in rows if float(row[score_field]) >= float(threshold)]
    chosen.sort(key=lambda row: (str(row["unit_id"]), str(row["wall_time"])))
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for row in chosen:
        if not current:
            current = [row]
            continue
        same_unit = str(row["unit_id"]) == str(current[-1]["unit_id"])
        gap = (
            _required_time(row["wall_time"]) - _required_time(current[-1]["wall_time"])
        ).total_seconds()
        if same_unit and gap <= maximum_gap_seconds:
            current.append(row)
        else:
            episodes.append(current)
            current = [row]
    if current:
        episodes.append(current)
    return episodes


def _episode_centers(
    episode: list[dict[str, Any]], *, score_field: str
) -> list[dict[str, Any]]:
    candidates = [
        episode[0],
        max(episode, key=lambda row: float(row[score_field])),
        episode[-1],
    ]
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for row in candidates:
        key = (str(row["session_id"]), int(row["video_index"]))
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


def build_inside_motion_audit_sheets(
    motion_payload: dict[str, Any],
    media_root: Path,
    output_dir: Path,
    *,
    threshold: float = 0.00225,
) -> dict[str, Any]:
    """Render every low-threshold inside-camera motion episode for blind review."""

    if threshold <= 0.0:
        raise ValueError("inside motion threshold must be positive")
    chronological_rows = [
        row
        for row in motion_payload["records"]
        if str(row["shard"]) == "chronological_coverage"
    ]
    episodes = _motion_episodes(
        chronological_rows,
        score_field="score_a",
        threshold=threshold,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pages: list[dict[str, Any]] = []
    episodes_per_page = 5
    for page_number, start in enumerate(range(0, len(episodes), episodes_per_page), 1):
        subset = episodes[start : start + episodes_per_page]
        centers_by_episode = [_episode_centers(episode, score_field="score_a") for episode in subset]
        row_count = sum(len(centers) for centers in centers_by_episode)
        sheet = np.zeros((max(1, row_count) * 160, 3 * 480, 3), dtype=np.uint8)
        rendered_episodes: list[dict[str, Any]] = []
        sheet_row = 0
        for offset, (episode, centers) in enumerate(zip(subset, centers_by_episode, strict=True)):
            episode_id = start + offset + 1
            for center in centers:
                session_id = str(center["session_id"])
                capture = cv2.VideoCapture(str(media_root / session_id / "camera_a.mp4"))
                fps = float(capture.get(cv2.CAP_PROP_FPS)) or 1.0
                capture.release()
                half_second = max(1, int(round(fps * 0.5)))
                y = sheet_row * 160
                when = (
                    f"t={float(center['clip_time_seconds']):.3f}s"
                    if center.get("clip_time_seconds") is not None
                    else str(center["wall_time"])
                )
                label = (
                    f"E{episode_id:03d} {center['unit_id']} {when} "
                    f"A-motion={float(center['score_a']):.5f}"
                )
                cv2.putText(
                    sheet,
                    label,
                    (5, y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                for column, frame_offset in enumerate((-half_second, 0, half_second)):
                    pair = _read_pair_frame(media_root, center, offset_frames=frame_offset)
                    cv2.putText(
                        pair,
                        f"{frame_offset / fps:+.1f}s | A inside | B outside",
                        (5, 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    sheet[y + 25 : y + 160, column * 480 : (column + 1) * 480] = pair
                sheet_row += 1
            rendered_episodes.append(
                {
                    "episode_id": f"E{episode_id:03d}",
                    "unit_id": str(episode[0]["unit_id"]),
                    "started_at": episode[0]["wall_time"],
                    "finished_at": episode[-1]["wall_time"],
                    "sample_count": len(episode),
                    "max_score_a": max(float(row["score_a"]) for row in episode),
                }
            )
        path = output_dir / f"inside_motion_page_{page_number:02d}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"could not write inside-motion audit sheet: {path}")
        pages.append({"sheet": str(path), "episodes": rendered_episodes})

    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind second-pass review of every low-threshold inside-camera motion episode",
        "selection_sha256": motion_payload["selection_sha256"],
        "score_field": "score_a",
        "threshold": threshold,
        "episode_count": len(episodes),
        "pages": pages,
    }
    (output_dir / "index.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def build_motion_screen(
    selection_path: Path,
    media_root: Path,
    output_path: Path,
    *,
    sample_interval_seconds: float = 0.25,
) -> dict[str, Any]:
    if sample_interval_seconds <= 0.0:
        raise ValueError("sample_interval_seconds must be positive")
    plan = json.loads(selection_path.read_text(encoding="utf-8-sig"))
    verification = verify_truth_media(plan, media_root)
    if not verification["passed"]:
        raise RuntimeError(f"truth media verification failed: {verification['mismatches'][:5]}")

    rows: list[dict[str, Any]] = []
    for segment in review_segments(plan):
        rows.extend(
            _screen_segment(
                segment,
                media_root,
                sample_interval_seconds=sample_interval_seconds,
            )
        )
    unit_ids = list(dict.fromkeys(str(row["unit_id"]) for row in rows))
    payload = {
        "schema_version": 1,
        "selection_sha256": _file_sha256(selection_path),
        "input_contract": (
            "camera_a.mp4 + camera_b.mp4 + timing.jsonl + frozen selection only; "
            "no manifest contents, passage output, trigger metadata, tracks, or identities"
        ),
        "triage_contract": (
            "motion and cross-camera handoff scores prioritize human review only; "
            "they are not physical truth and are not production passage output"
        ),
        "motion_score_id": MOTION_SCORE_ID,
        "sample_interval_target_seconds": sample_interval_seconds,
        "media_verification": verification,
        "units": [
            _unit_summary(unit_id, [row for row in rows if row["unit_id"] == unit_id])
            for unit_id in unit_ids
        ],
        "review_boundaries": _review_boundary_summaries(rows),
        # Recorder file boundaries are not passage boundaries. This catches a
        # B->A or A->B handoff whose two motion peaks happen on opposite sides
        # of an ordinary chunk rotation or a legacy fragmented audit.
        "cross_unit_handoff": _handoff_motion_summary(rows, different_units_only=True),
        "records": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-interval-seconds", type=float, default=0.25)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--triage-dir", type=Path)
    parser.add_argument("--inside-audit-dir", type=Path)
    parser.add_argument("--inside-motion-threshold", type=float, default=0.00225)
    args = parser.parse_args()
    cv2.setNumThreads(1)

    plan = json.loads(args.selection.read_text(encoding="utf-8-sig"))
    if args.verify_only:
        result = verify_truth_media(plan, args.media)
        print(json.dumps(result, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
        return
    payload = build_motion_screen(
        args.selection,
        args.media,
        args.output,
        sample_interval_seconds=args.sample_interval_seconds,
    )
    triage = None
    if args.triage_dir is not None:
        triage = build_triage_sheets(payload, args.media, args.triage_dir)
    inside_audit = None
    if args.inside_audit_dir is not None:
        inside_audit = build_inside_motion_audit_sheets(
            payload,
            args.media,
            args.inside_audit_dir,
            threshold=args.inside_motion_threshold,
        )
    print(
        json.dumps(
            {
                "selection_sha256": payload["selection_sha256"],
                "verified_files": payload["media_verification"]["verified_file_count"],
                "unit_count": len(payload["units"]),
                "record_count": len(payload["records"]),
                "triage_sheet_count": 0 if triage is None else len(triage["units"]),
                "inside_motion_episode_count": (
                    0 if inside_audit is None else inside_audit["episode_count"]
                ),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
