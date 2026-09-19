from __future__ import annotations

"""Pilot passage validation loop over the ordinary automatic recorder.

The workflow keeps candidate output out of the labeling phase. The companion
transport exposes a marker-only ``audit-inbox`` plus three explicit transfer
boundaries. ``fetch-audit`` copies only paired video, timing, and zero-content
audit provenance before any selection is frozen:

1. ``media-census`` checks paired MP4 cadence and the zero-content independent-audit
   marker without opening manifests or model output.
2. ``freeze-media-selection`` freezes strict media-only high-cadence holdouts and can
   select an exact fetched recorder session with ``--session-id`` or restrict
   broader discovery to independently scheduled validation-audit clips; legacy
   ``freeze-selection`` remains available for historical manifest-allowlist plans.
3. ``review`` renders media-only motion/triage material.
4. ``truth-template`` creates consolidated session intervals to label. For a
   fully reviewed zero-crossing audit, ``freeze-negative-truth`` can instead
   bind the every-frame review index and freeze empty truth without hand-editing
   JSON.
5. ``freeze-truth`` validates labels and binds them to the frozen selection
   before any live passage output is scored.
6. ``dev.ps1 validate pilot-passage fetch-frozen-media`` may restore or verify
   only bytes already bound by a frozen selection without opening candidate
   output.
7. ``dev.ps1 validate pilot-passage fetch-live`` may then restore any missing
   frozen media by exact selection hash and hydrate the deliberately omitted
   manifest/samples files after checking the frozen truth binding.
8. ``score-live`` opens saved production output and scores confirmed passage events
   only inside the reviewed truth intervals.

``audit-status`` derives the current scored/unspent queue directly from frozen
selection/truth/score artifacts so the runbook does not need a hand-maintained
audit ledger.

This is a pilot/development harness. It is deliberately suitable for recurring
natural traffic and does not claim that triggered high-cadence footage is an
unbiased population sample.
"""

import argparse
import contextlib
from collections import Counter, defaultdict
import hashlib
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import shutil
from statistics import median
import sys
import time
from typing import Any, Mapping, Sequence

import cv2

# Keep this reviewer-facing harness runnable directly from the repository root,
# not only through dev.ps1 (which already supplies both import roots).  The
# production package lives under pipeline/src while the validation helpers are
# imported through the repository-level ``pipeline`` namespace.
_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.runtime.recording_sessions import (
    RECORDING_COMPLETE_MARKER,
    VALIDATION_AUDIT_COMPLETE_MARKER,
    VALIDATION_AUDIT_MARKER,
)
from smartcampus.runtime.recording_sidecars import open_jsonl_text
from smartcampus.runtime.frame_signal import sparse_luma_signal

MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS = 15.0
MIN_HIGH_RATE_SOURCE_GAP_LIMIT_MS = 150.0
CAMBODIA = timezone(timedelta(hours=7))
_SESSION_ID_RE = re.compile(r"^(?P<stamp>\d{8}_\d{6})_[0-9A-Za-z]+$")

from pipeline.validation.experiments.passage_research.archive_blind_benchmark import (
    _file_sha256,
    _parse_time,
    build_plan,
)
from pipeline.validation.experiments.passage_research.archive_blind_review import (
    build_inside_motion_audit_sheets,
    build_motion_screen,
    build_triage_sheets,
    review_segments,
    verify_truth_media,
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _visual_observability_policy() -> dict[str, Any]:
    """Return the conservative saved-media signal rule used for absence claims.

    Production's live signal gate is hysteretic: a stream that was already
    suppressed remains unavailable until it reaches the resume threshold. A
    saved clip starts without that pre-clip state, so validation cannot safely
    initialize it as usable. Instead, each saved frame must independently show
    the production gate's resume-level signal. Three consecutive frames below
    both resume thresholds make the interval unobservable for an absence claim.
    """

    config_path = _PIPELINE_SRC.parents[1] / "config.json"
    config = _read_json(config_path)
    engine = config.get("engine") or {}
    return {
        "policy_id": "saved_media_resume_signal_v1",
        "config_path": str(config_path),
        "config_sha256": _sha256_text(config_path),
        "minimum_luma": float(engine.get("inside_detector_resume_luma", 24.0)),
        "minimum_contrast": float(engine.get("inside_detector_resume_contrast", 16.0)),
        "maximum_consecutive_insufficient_frames": max(
            0, int(engine.get("inside_detector_signal_frames", 3)) - 1
        ),
        "required_cameras": ["A", "B"],
        "rule": (
            "each saved frame is signal-sufficient when p75 luma reaches minimum_luma "
            "OR p95-p5 coherent contrast reaches minimum_contrast; a longer consecutive "
            "insufficient run makes crossing absence unscorable"
        ),
    }


def _new_visual_observability_state() -> dict[str, Any]:
    return {
        "frame_count": 0,
        "signal_sufficient_frame_count": 0,
        "current_insufficient_run": 0,
        "longest_insufficient_run": 0,
        "minimum_luma": None,
        "maximum_luma": None,
        "minimum_contrast": None,
        "maximum_contrast": None,
    }


def _observe_visual_signal(
    state: dict[str, Any],
    frame: Any,
    policy: Mapping[str, Any],
) -> tuple[float, float, bool]:
    luma, contrast = sparse_luma_signal(frame)
    sufficient = (
        luma >= float(policy["minimum_luma"])
        or contrast >= float(policy["minimum_contrast"])
    )
    state["frame_count"] += 1
    if sufficient:
        state["signal_sufficient_frame_count"] += 1
        state["current_insufficient_run"] = 0
    else:
        state["current_insufficient_run"] += 1
        state["longest_insufficient_run"] = max(
            int(state["longest_insufficient_run"]),
            int(state["current_insufficient_run"]),
        )
    for key, value in (("luma", luma), ("contrast", contrast)):
        minimum_key = f"minimum_{key}"
        maximum_key = f"maximum_{key}"
        current_minimum = state[minimum_key]
        current_maximum = state[maximum_key]
        state[minimum_key] = value if current_minimum is None else min(float(current_minimum), value)
        state[maximum_key] = value if current_maximum is None else max(float(current_maximum), value)
    return luma, contrast, sufficient


def _finish_visual_observability(
    state: Mapping[str, Any],
    policy: Mapping[str, Any],
    *,
    measured_every_saved_frame: bool,
) -> dict[str, Any]:
    frames = int(state.get("frame_count") or 0)
    sufficient = int(state.get("signal_sufficient_frame_count") or 0)
    longest = int(state.get("longest_insufficient_run") or 0)
    limit = int(policy["maximum_consecutive_insufficient_frames"])
    return {
        "measured_every_saved_frame": bool(measured_every_saved_frame),
        "frame_count": frames,
        "signal_sufficient_frame_count": sufficient,
        "signal_insufficient_frame_count": max(0, frames - sufficient),
        "signal_sufficient_fraction": round(sufficient / frames, 6) if frames else 0.0,
        "longest_consecutive_insufficient_frames": longest,
        "absence_observable": bool(measured_every_saved_frame and frames > 0 and longest <= limit),
        "luma_range": [
            None if state.get("minimum_luma") is None else round(float(state["minimum_luma"]), 3),
            None if state.get("maximum_luma") is None else round(float(state["maximum_luma"]), 3),
        ],
        "contrast_range": [
            None if state.get("minimum_contrast") is None else round(float(state["minimum_contrast"]), 3),
            None if state.get("maximum_contrast") is None else round(float(state["maximum_contrast"]), 3),
        ],
    }


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _required_time(value: object) -> datetime:
    parsed = _parse_time(value)
    if parsed is None:
        raise ValueError(f"timezone-aware timestamp required: {value!r}")
    return parsed


def _interval(value: str) -> tuple[datetime, datetime]:
    start_raw, finish_raw = str(value).split("/", 1)
    start, finish = _required_time(start_raw), _required_time(finish_raw)
    if finish <= start:
        raise ValueError(f"invalid interval: {value}")
    return start, finish


def _overlaps(a: tuple[Any, Any], b: tuple[Any, Any]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _within(inner: tuple[Any, Any], outer: tuple[Any, Any]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _clip_interval(value: object, *, label: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f"{label} must be a two-value [start,end] interval")
    start, finish = float(value[0]), float(value[1])
    if not math.isfinite(start) or not math.isfinite(finish) or finish <= start:
        raise ValueError(f"invalid {label}: {value!r}")
    return start, finish


def _coordinate_system(row: Mapping[str, Any]) -> str:
    return str(row.get("coordinate_system") or "wall_clock_utc")


def _review_interval(row: Mapping[str, Any]) -> tuple[Any, Any]:
    if _coordinate_system(row) == "clip_source_relative_v1":
        return _clip_interval(row.get("clip_window_seconds"), label="clip_window_seconds")
    return _interval(str(row["review_window_utc"]))


def _crossing_interval(row: Mapping[str, Any], coordinate_system: str) -> tuple[Any, Any]:
    if coordinate_system == "clip_source_relative_v1":
        return _clip_interval(row.get("clip_window_seconds"), label="crossing clip_window_seconds")
    return _interval(str(row["time_window_utc"]))


def _event_interval(row: Mapping[str, Any], coordinate_system: str) -> tuple[Any, Any]:
    if coordinate_system == "clip_source_relative_v1":
        return _clip_interval(row.get("clip_interval_seconds"), label="event clip_interval_seconds")
    return (_required_time(row["wall_interval_utc"][0]), _required_time(row["wall_interval_utc"][1]))


def _interval_midpoint(value: tuple[Any, Any]) -> float:
    def scalar(item: Any) -> float:
        return item.timestamp() if isinstance(item, datetime) else float(item)

    return (scalar(value[0]) + scalar(value[1])) * 0.5


def _sha256_text(path: Path) -> str:
    return _file_sha256(path)


def _parse_bound(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = _parse_time(value)
    if parsed is None:
        raise ValueError(f"invalid time bound: {value}")
    return parsed



def _session_started_at_from_id(session_id: str) -> datetime | None:
    """Parse the recorder's candidate-blind local start timestamp from a session ID."""

    match = _SESSION_ID_RE.match(str(session_id))
    if match is None:
        return None
    local = datetime.strptime(match.group("stamp"), "%Y%m%d_%H%M%S").replace(tzinfo=CAMBODIA)
    return local.astimezone(timezone.utc)


def _probe_video_file(path: Path) -> dict[str, Any]:
    """Read only video-container metadata needed for a pre-truth cadence census."""

    if not path.is_file():
        return {"ok": False, "error": "missing"}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"ok": False, "error": "unreadable_or_unfinalized"}
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0.0 or frames <= 0:
            return {"ok": False, "error": "invalid_video_metadata", "fps": fps, "frames": frames}
        return {
            "ok": True,
            "fps": fps,
            "frames": frames,
            "duration_seconds": frames / fps,
            "bytes": path.stat().st_size,
        }
    finally:
        cap.release()


def media_census(
    recording_root: Path,
    *,
    minimum_fps: float = MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS,
    start: datetime | None = None,
    finish: datetime | None = None,
    output_path: Path | None = None,
    audit_only: bool = False,
    session_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Inventory recorder sessions without opening manifests, samples, or passage output."""

    if minimum_fps <= 0.0:
        raise ValueError("minimum_fps must be positive")
    if start is not None and finish is not None and finish <= start:
        raise ValueError("census finish must be after start")

    requested_session_ids = tuple(dict.fromkeys(str(item) for item in (session_ids or ()) if str(item)))
    for session_id in requested_session_ids:
        if _session_started_at_from_id(session_id) is None:
            raise ValueError(f"invalid recorder session ID: {session_id}")

    if requested_session_ids:
        candidate_dirs = [recording_root / session_id for session_id in requested_session_ids]
    else:
        candidate_dirs = sorted((row for row in recording_root.iterdir() if row.is_dir()), key=lambda row: row.name)

    rows: list[dict[str, Any]] = []
    for session_dir in candidate_dirs:
        if not session_dir.is_dir():
            continue
        session_start = _session_started_at_from_id(session_dir.name)
        if session_start is None:
            continue
        if start is not None and session_start < start:
            continue
        if finish is not None and session_start >= finish:
            continue

        validation_audit_marker_path = session_dir / VALIDATION_AUDIT_MARKER
        validation_audit_complete_path = session_dir / VALIDATION_AUDIT_COMPLETE_MARKER
        recording_complete_path = session_dir / RECORDING_COMPLETE_MARKER
        recording_complete_present = recording_complete_path.is_file()
        recording_complete = (
            recording_complete_present and recording_complete_path.stat().st_size == 0
        )
        validation_audit_marker_present = validation_audit_marker_path.is_file()
        validation_audit_complete_present = validation_audit_complete_path.is_file()
        validation_audit_marker = (
            validation_audit_marker_present and validation_audit_marker_path.stat().st_size == 0
        )
        validation_audit_complete = (
            validation_audit_complete_present and validation_audit_complete_path.stat().st_size == 0
        )
        validation_audit_provenance_valid = validation_audit_marker and (
            not validation_audit_complete_present or validation_audit_complete
        )
        if audit_only and not validation_audit_provenance_valid:
            continue

        a = _probe_video_file(session_dir / "camera_a.mp4")
        b = _probe_video_file(session_dir / "camera_b.mp4")
        paired_valid = bool(a.get("ok")) and bool(b.get("ok"))
        error = ""
        target_fps = 0.0
        paired_samples = 0
        duration_seconds = 0.0
        if paired_valid:
            fps_a, fps_b = float(a["fps"]), float(b["fps"])
            frames_a, frames_b = int(a["frames"]), int(b["frames"])
            if abs(fps_a - fps_b) > 0.01:
                paired_valid = False
                error = f"paired_fps_mismatch:{fps_a:.6f}!={fps_b:.6f}"
            elif frames_a != frames_b:
                paired_valid = False
                error = f"paired_frame_count_mismatch:{frames_a}!={frames_b}"
            else:
                target_fps = min(fps_a, fps_b)
                paired_samples = frames_a
                duration_seconds = min(float(a["duration_seconds"]), float(b["duration_seconds"]))
        else:
            errors = [str(row.get("error") or "unknown") for row in (a, b) if not row.get("ok")]
            error = ",".join(errors)

        timing_available = (session_dir / "timing.jsonl").is_file()
        completed = paired_valid and timing_available and (
            not recording_complete_present or recording_complete
        )
        finished_at = session_start + timedelta(seconds=duration_seconds) if completed else None
        rows.append(
            {
                "session_id": session_dir.name,
                "started_at": _iso(session_start),
                "finished_at": _iso(finished_at) if finished_at is not None else None,
                "local_started_at": session_start.astimezone(CAMBODIA).isoformat(timespec="seconds"),
                "paired_media_complete": paired_valid,
                "timing_available": timing_available,
                "recording_complete_present": recording_complete_present,
                "recording_complete": recording_complete,
                "validation_audit_marker_present": validation_audit_marker_present,
                "validation_audit_marker": validation_audit_marker,
                "validation_audit_complete_present": validation_audit_complete_present,
                "validation_audit_complete": validation_audit_complete,
                "validation_audit_provenance_valid": validation_audit_provenance_valid,
                "complete_for_blind_review": completed,
                "target_fps": target_fps,
                "paired_samples": paired_samples,
                "duration_seconds": round(duration_seconds, 6),
                "camera_a": a,
                "camera_b": b,
                "high_cadence_eligible": completed and target_fps >= minimum_fps,
                "error": error,
            }
        )

    fps_counts: dict[str, int] = {}
    for row in rows:
        if row["complete_for_blind_review"]:
            key = str(float(row["target_fps"]))
            fps_counts[key] = fps_counts.get(key, 0) + 1

    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind automatic-recorder media-only cadence census",
        "input_contract": (
            f"directory names + camera_a.mp4 + camera_b.mp4 container metadata + timing.jsonl existence + "
            f"optional zero-content {RECORDING_COMPLETE_MARKER} + "
            f"{VALIDATION_AUDIT_MARKER} and optional {VALIDATION_AUDIT_COMPLETE_MARKER} existence + byte size only; "
            "manifest.json, samples.jsonl, passage output, tracks, identities, and trigger metadata are not opened"
        ),
        "recording_root": str(recording_root),
        "minimum_fps": minimum_fps,
        "audit_only": audit_only,
        "requested_session_ids": list(requested_session_ids),
        "start": _iso(start) if start is not None else None,
        "finish": _iso(finish) if finish is not None else None,
        "summary": {
            "session_count": len(rows),
            "complete_session_count": sum(bool(row["complete_for_blind_review"]) for row in rows),
            "high_cadence_session_count": sum(bool(row["high_cadence_eligible"]) for row in rows),
            "validation_audit_session_count": sum(bool(row["validation_audit_marker"]) for row in rows),
            "validation_audit_completed_session_count": sum(
                bool(row["validation_audit_complete"]) for row in rows
            ),
            "complete_session_fps_distribution": dict(sorted(fps_counts.items(), key=lambda item: float(item[0]))),
        },
        "sessions": rows,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def _media_only_rank(seed: str, row: Mapping[str, Any]) -> str:
    token = f"{seed}|media-only|{row['session_id']}|{row['started_at']}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _strict_timing_summary(
    path: Path,
    *,
    expected_samples: int,
    fps: float,
    require_continuity: bool = True,
) -> dict[str, Any]:
    """Validate saved-source timing without opening candidate output.

    Structural timing requirements are always strict. Source gaps may be
    retained for explicitly non-denominator uses such as preservation,
    acquisition qualification, or low-rate positive discovery. Those sessions
    are marked non-continuous and can never support absence.
    """

    if expected_samples <= 0 or fps <= 0.0:
        raise ValueError("strict timing validation requires positive sample count and fps")
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"non-object timing row in {path}")
                rows.append(parsed)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"could not read strict timing data from {path}: {exc}") from exc
    if len(rows) != expected_samples:
        raise RuntimeError(
            f"timing row count mismatch for {path.parent.name}: {len(rows)} != {expected_samples}"
        )

    source_offsets_ms: list[float] = []
    for order, row in enumerate(rows):
        video_index = int(row.get("video_index", row.get("sample_index", -1)))
        sample_index = int(row.get("sample_index", video_index))
        if video_index != order or sample_index != order:
            raise RuntimeError(
                f"non-contiguous timing indexes for {path.parent.name}: "
                f"row {order} has video={video_index}, sample={sample_index}"
            )
        if row.get("pair_source_offset_ms") is None:
            raise RuntimeError(
                f"source timing fields missing for {path.parent.name}; strict clip coverage cannot be established"
            )
        source_offsets_ms.append(float(row["pair_source_offset_ms"]))

    expected_hold_ms = 1000.0 / fps
    # Source timestamps are capture times, not encoder presentation times. On
    # the installed cameras, ordinary 15 FPS acquisition jitter occasionally
    # stretches one interval beyond two nominal frame periods. Sep-8 measured
    # 106,821 saved 15 FPS intervals with p99.9=135.219 ms. Keep a small round
    # margin above that observed jitter while still failing closed on a real
    # acquisition hole. Slower positive-discovery footage keeps its cadence-
    # proportional tolerance, but can never become exhaustive negative truth.
    merge_limit_ms = max(
        MIN_HIGH_RATE_SOURCE_GAP_LIMIT_MS,
        expected_hold_ms * 1.5,
        expected_hold_ms + 50.0,
    )
    source_gaps_ms = [
        current - previous for previous, current in zip(source_offsets_ms, source_offsets_ms[1:])
    ]
    if any(gap < 0.0 for gap in source_gaps_ms):
        raise RuntimeError(f"source clock ran backward inside {path.parent.name}")
    max_source_gap_ms = max(source_gaps_ms, default=0.0)
    source_timing_continuous = max_source_gap_ms <= merge_limit_ms + 1e-6
    if require_continuity and not source_timing_continuous:
        raise RuntimeError(
            f"saved source timing gap in {path.parent.name}: {max_source_gap_ms:.3f}ms "
            f"> {merge_limit_ms:.3f}ms continuity limit"
        )
    source_origin_ms = source_offsets_ms[0]
    coverage_duration_seconds = (
        source_offsets_ms[-1] - source_origin_ms + expected_hold_ms
    ) / 1000.0
    return {
        "coordinate_system": "clip_source_relative_v1",
        "source_origin_ms": round(source_origin_ms, 3),
        "clip_started_at_seconds": 0.0,
        "clip_finished_at_seconds": round(coverage_duration_seconds, 6),
        "coverage_duration_seconds": round(coverage_duration_seconds, 6),
        "timing_row_count": len(rows),
        "max_source_gap_ms": round(max_source_gap_ms, 3),
        "source_gap_limit_ms": round(merge_limit_ms, 3),
        "source_timing_continuous": source_timing_continuous,
        "clock_source": "timing.jsonl.pair_source_offset_ms normalized to the first saved pair",
    }


def freeze_media_selection(
    *,
    recording_root: Path,
    output_path: Path,
    seed: str,
    start: datetime | None,
    finish: datetime | None,
    minimum_fps: float = MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS,
    session_count: int = 24,
    audit_only: bool = False,
    session_ids: Sequence[str] | None = None,
    preservation_only: bool = False,
    acquisition_qualification_only: bool = False,
    positive_discovery_allowed: bool = False,
) -> dict[str, Any]:
    """Freeze a cadence-filtered holdout using only candidate-blind media inputs."""

    if session_count <= 0:
        raise ValueError("session_count must be positive")
    requested_session_ids = tuple(dict.fromkeys(str(item) for item in (session_ids or ()) if str(item)))
    if requested_session_ids and (start is not None or finish is not None):
        raise ValueError("explicit session IDs cannot be combined with start/finish bounds")
    if preservation_only and (not audit_only or not requested_session_ids):
        raise ValueError("preservation-only freeze requires --audit-only and explicit --session-id values")
    if acquisition_qualification_only and (not audit_only or not requested_session_ids):
        raise ValueError("acquisition-qualification-only freeze requires --audit-only and explicit --session-id values")
    if preservation_only and acquisition_qualification_only:
        raise ValueError("preservation-only and acquisition-qualification-only are mutually exclusive")
    if positive_discovery_allowed and not acquisition_qualification_only:
        raise ValueError("positive-discovery-allowed requires --acquisition-qualification-only")
    census = media_census(
        recording_root,
        minimum_fps=minimum_fps,
        start=start,
        finish=finish,
        audit_only=audit_only,
        session_ids=requested_session_ids,
    )
    eligible = [
        row
        for row in census["sessions"]
        if row["high_cadence_eligible"]
        and (not audit_only or bool(row["validation_audit_marker"]))
        and (
            not (preservation_only or acquisition_qualification_only)
            or bool(row.get("validation_audit_complete"))
        )
    ]
    if not eligible:
        if requested_session_ids:
            raise RuntimeError(
                "requested media-only sessions are missing, incomplete, below cadence, or fail audit provenance: "
                + ", ".join(requested_session_ids)
            )
        qualifier = " independently scheduled validation-audit" if audit_only else ""
        raise RuntimeError(
            f"no complete{qualifier} media-only sessions at or above {minimum_fps:g} FPS under {recording_root}"
        )
    if requested_session_ids:
        eligible_ids = {str(row["session_id"]) for row in eligible}
        missing = [session_id for session_id in requested_session_ids if session_id not in eligible_ids]
        if missing:
            raise RuntimeError(
                "requested media-only sessions are missing, incomplete, below cadence, or fail audit provenance: "
                + ", ".join(missing)
            )
    strict_ready: list[tuple[dict[str, Any], dict[str, Any]]] = []
    timing_rejections: list[dict[str, str]] = []
    allow_discontinuous_positive_discovery = (
        minimum_fps < MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS and not audit_only
    )
    continuity_is_qualification_not_preservation = preservation_only or acquisition_qualification_only
    for row in eligible:
        timing_path = recording_root / str(row["session_id"]) / "timing.jsonl"
        try:
            timing_summary = _strict_timing_summary(
                timing_path,
                expected_samples=int(row["paired_samples"]),
                fps=float(row["target_fps"]),
                require_continuity=not (
                    allow_discontinuous_positive_discovery
                    or continuity_is_qualification_not_preservation
                ),
            )
        except RuntimeError as exc:
            timing_rejections.append({"session_id": str(row["session_id"]), "reason": str(exc)})
            continue
        strict_ready.append((row, timing_summary))
    if not strict_ready:
        reasons = "; ".join(f"{item['session_id']}: {item['reason']}" for item in timing_rejections[:3])
        timing_requirement = (
            "complete, structurally valid source timing"
            if continuity_is_qualification_not_preservation
            else "complete, continuous truth-safe source timing"
        )
        raise RuntimeError(
            f"no selected-cadence sessions have {timing_requirement}"
            + (f" ({reasons})" if reasons else "")
        )

    if requested_session_ids:
        strict_by_id = {str(item[0]["session_id"]): item for item in strict_ready}
        missing_strict = [session_id for session_id in requested_session_ids if session_id not in strict_by_id]
        if missing_strict:
            raise RuntimeError(
                "requested sessions failed strict truth-safe timing validation: " + ", ".join(missing_strict)
            )
        selected_pairs = [strict_by_id[session_id] for session_id in requested_session_ids]
    else:
        selected_pairs = sorted(
            strict_ready, key=lambda item: (_media_only_rank(seed, item[0]), item[0]["session_id"])
        )[:session_count]
    # Acquisition-qualification-only is a truth-use guard, not a diagnosis.
    # The objective fault reason is established later by freeze-audit-fault.
    # Historically this path was used only for source-timing failures, but a
    # prospective capture contract can also disqualify perfectly continuous
    # media (for example, a one-minute transition capture in a five-minute
    # cohort). Keeping the selection generic lets crash recovery preserve and
    # close either fault without making the artifact truth-capable.
    selected_pairs.sort(key=lambda item: (item[0]["started_at"], item[0]["session_id"]))
    selected = [item[0] for item in selected_pairs]

    session_rows: list[dict[str, Any]] = []
    selected_media: list[dict[str, Any]] = []
    for index, (row, timing_summary) in enumerate(selected_pairs, 1):
        session_dir = recording_root / str(row["session_id"])
        independent_audit = bool(row["validation_audit_marker"])
        negative_capable = (
            independent_audit
            and float(row["target_fps"]) >= MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS
            and bool(timing_summary["source_timing_continuous"])
        )
        # The directory timestamp is deliberately only a synthetic review-clock
        # anchor. Truth and candidate output are compared in clip-relative
        # source time, so no absolute recorder wall clock is needed pre-truth.
        review_clock_start = _required_time(row["started_at"])
        review_clock_finish = review_clock_start + timedelta(
            seconds=float(timing_summary["coverage_duration_seconds"])
        )
        session_rows.append(
            {
                "session_sample_id": f"H{index:03d}",
                "date_band": "media_only_holdout",
                "daypart": "unstratified",
                "cadence_band": "15plus_fps" if float(row["target_fps"]) >= 15.0 else "below_15_fps",
                "session_id": row["session_id"],
                "coordinate_system": "clip_source_relative_v1",
                "clip_window_seconds": [0.0, timing_summary["coverage_duration_seconds"]],
                "frame_window": [0, int(row["paired_samples"])],
                "source_origin_ms": timing_summary["source_origin_ms"],
                "started_at": _iso(review_clock_start),
                "finished_at": _iso(review_clock_finish),
                "directory_started_at": row["started_at"],
                "directory_local_started_at": row["local_started_at"],
                "duration_seconds": timing_summary["coverage_duration_seconds"],
                "target_fps": row["target_fps"],
                "paired_samples": row["paired_samples"],
                "media_bytes": int(row["camera_a"].get("bytes") or 0) + int(row["camera_b"].get("bytes") or 0),
                "source_timing_continuous": timing_summary["source_timing_continuous"],
                "max_source_gap_ms": timing_summary["max_source_gap_ms"],
                "source_gap_limit_ms": timing_summary["source_gap_limit_ms"],
                "clock_source": timing_summary["clock_source"],
                "truth_scope": (
                    "negative_capable_after_every_saved_frame_review"
                    if negative_capable
                    else "positive_discovery_only"
                ),
                "pre_truth_provenance": (
                    "independent_validation_audit"
                    if independent_audit
                    else (
                        "completed_automatic_recording"
                        if bool(row["recording_complete"])
                        else "legacy_or_unknown_completion"
                    )
                ),
            }
        )
        files: dict[str, dict[str, Any]] = {}
        for name in ("camera_a.mp4", "camera_b.mp4", "timing.jsonl"):
            path = session_dir / name
            if not path.is_file():
                raise RuntimeError(f"selected truth media disappeared before freeze: {path}")
            files[name] = {"bytes": path.stat().st_size, "sha256": _file_sha256(path)}
        marker = session_dir / VALIDATION_AUDIT_MARKER
        if marker.is_file():
            files[VALIDATION_AUDIT_MARKER] = {
                "bytes": marker.stat().st_size,
                "sha256": _file_sha256(marker),
            }
        complete_marker = session_dir / VALIDATION_AUDIT_COMPLETE_MARKER
        if complete_marker.is_file():
            files[VALIDATION_AUDIT_COMPLETE_MARKER] = {
                "bytes": complete_marker.stat().st_size,
                "sha256": _file_sha256(complete_marker),
            }
        recording_complete_marker = session_dir / RECORDING_COMPLETE_MARKER
        if recording_complete_marker.is_file():
            files[RECORDING_COMPLETE_MARKER] = {
                "bytes": recording_complete_marker.stat().st_size,
                "sha256": _file_sha256(recording_complete_marker),
            }
        selected_media.append({"session_id": row["session_id"], "files": files})

    fps_counts: dict[str, int] = {}
    for row in selected:
        key = str(float(row["target_fps"]))
        fps_counts[key] = fps_counts.get(key, 0) + 1
    plan = {
        "schema_version": 3,
        "purpose": (
            "pilot candidate-output-blind validation-audit media preservation"
            if preservation_only
            else (
                "pilot candidate-output-blind validation-audit acquisition qualification"
                if acquisition_qualification_only
                else "pilot candidate-output-blind media-only automatic-recorder passage selection"
            )
        ),
        "selection_policy": {
            "queue_role": (
                "preservation_only"
                if preservation_only
                else "acquisition_qualification" if acquisition_qualification_only else "review_queue"
            ),
            "preservation_only": preservation_only,
            "acquisition_qualification_only": acquisition_qualification_only,
            "positive_discovery_allowed": positive_discovery_allowed,
            "selection_unit": "complete recorder session",
            "selection_basis": (
                (
                    "explicit candidate-blind completed audit session IDs + paired MP4 cadence + structural timing diagnostics; source continuity is recorded but not required"
                    if preservation_only
                    else (
                        "explicit candidate-blind completed audit session IDs + paired MP4 cadence + structural timing diagnostics for acquisition qualification"
                        if acquisition_qualification_only
                        else "explicit candidate-blind recorder session IDs + paired MP4 cadence + saved-source continuity from timing.jsonl"
                    )
                )
                if requested_session_ids
                else (
                    "validation-audit marker + paired MP4 cadence + session start encoded in directory name + fixed SHA256 rank; saved-source continuity then validated from timing.jsonl"
                    if audit_only
                    else "paired MP4 cadence + session start encoded in directory name + fixed SHA256 rank; saved-source continuity then validated from timing.jsonl"
                )
            ),
            "validation_audit_only": audit_only,
            "truth_coordinate_system": "clip_source_relative_v1",
            "truth_coordinate_rule": "clip time zero is the first saved paired source timestamp; absolute wall time is not needed before truth freeze",
            "directory_timestamp_used_as_exact_review_clock": False,
            "activity_used_for_selection": False,
            "candidate_or_production_passage_output_used_for_selection": False,
            "manifest_opened_for_selection": False,
            "samples_opened_for_selection": False,
            "seed": seed,
            "minimum_fps": minimum_fps,
            "session_count_limit": session_count,
            "requested_session_ids": list(requested_session_ids),
            "truth_rule": (
                "This artifact only preserves candidate-blind bytes and is not itself a review/scoring queue selection. "
                "Create a later explicit review selection from these hash-bound bytes before freezing truth."
                if preservation_only
                else (
                    (
                        "This acquisition-qualification selection may support visible positive-crossing truth and recall only; "
                        "it cannot support crossing absence, unmatched-event precision, or a zero-crossing truth claim."
                        if positive_discovery_allowed
                        else "This artifact records candidate-blind acquisition qualification only and cannot be used for truth or scoring."
                    )
                    if acquisition_qualification_only
                    else (
                        f"Freeze candidate-blind visual truth in clip-relative saved-source coordinates from camera_a.mp4, camera_b.mp4, timing.jsonl, and optional zero-content {RECORDING_COMPLETE_MARKER}/{VALIDATION_AUDIT_MARKER}/{VALIDATION_AUDIT_COMPLETE_MARKER} provenance before opening "
                        "manifest contents, samples.jsonl, passage output, track identity, or trigger metadata."
                    )
                )
            ),
        },
        "pilot_policy": {
            "manual_staged_capture_required": False,
            "ordinary_automatic_recorder_only": True,
            "label_before_live_output_score": True,
        },
        "source": {
            "recording_root": str(recording_root),
            "census_summary": census["summary"],
            "start": _iso(start) if start is not None else None,
            "finish": _iso(finish) if finish is not None else None,
            "eligible_high_cadence_session_count": len(eligible),
            "strict_timing_ready_session_count": len(strict_ready),
            "continuity_required_for_this_artifact": not (
                allow_discontinuous_positive_discovery
                or continuity_is_qualification_not_preservation
            ),
            "validation_audit_only": audit_only,
            "requested_session_ids": list(requested_session_ids),
            "strict_timing_rejections": timing_rejections,
        },
        "summary": {
            "chronological_window_count": 0,
            "chronological_wall_clock_hours": 0.0,
            "selected_session_count": len(session_rows),
            "high_cadence_session_count": len(session_rows),
            "negative_capable_session_count": sum(
                str(row["truth_scope"]) == "negative_capable_after_every_saved_frame_review"
                for row in session_rows
            ),
            "positive_discovery_only_session_count": sum(
                str(row["truth_scope"]) == "positive_discovery_only" for row in session_rows
            ),
            "actual_15plus_fps_session_count": sum(
                float(row["target_fps"]) >= MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS for row in session_rows
            ),
            "all_selected_sessions_negative_capable": bool(session_rows)
            and all(
                str(row["truth_scope"]) == "negative_capable_after_every_saved_frame_review"
                for row in session_rows
            ),
            "high_cadence_selection_exhaustive": len(session_rows) == len(strict_ready),
            "high_cadence_media_hours": round(sum(float(row["duration_seconds"]) for row in session_rows) / 3600.0, 3),
            "selected_media_hours": round(sum(float(row["duration_seconds"]) for row in session_rows) / 3600.0, 3),
            "unique_session_count": len(session_rows),
            "selected_session_fps_distribution": dict(sorted(fps_counts.items(), key=lambda item: float(item[0]))),
        },
        "shards": {
            "chronological_coverage": {
                "role": "empty for strict media-only high-cadence holdout selection",
                "windows": [],
            },
            "high_cadence_enrichment": {
                "role": "candidate-blind high-cadence sessions selected without manifest or model-derived metadata",
                "sessions": session_rows,
            },
        },
        "selected_media": selected_media,
    }
    _write_json(output_path, plan)
    return {"selection": str(output_path), "sha256": _sha256_text(output_path), "summary": plan["summary"]}


def freeze_selection(
    *,
    recording_root: Path,
    output_path: Path,
    seed: str,
    start: datetime | None,
    finish: datetime | None,
    window_minutes: int,
    windows_per_stratum: int,
    minimum_coverage_fraction: float,
    high_cadence_minimum_fps: float,
    high_cadence_sessions_per_stratum: int,
    allow_no_high_cadence: bool = False,
) -> dict[str, Any]:
    if start is not None and finish is not None and finish <= start:
        raise ValueError("selection finish must be after start")
    exclusions: list[tuple[datetime, datetime]] = []
    floor = datetime(2000, 1, 1, tzinfo=timezone.utc)
    ceiling = datetime(2100, 1, 1, tzinfo=timezone.utc)
    if start is not None:
        exclusions.append((floor, start))
    if finish is not None:
        exclusions.append((finish, ceiling))

    plan = build_plan(
        recording_root=recording_root,
        seed=seed,
        window_minutes=window_minutes,
        windows_per_stratum=windows_per_stratum,
        minimum_coverage_fraction=minimum_coverage_fraction,
        high_cadence_minimum_fps=high_cadence_minimum_fps,
        high_cadence_sessions_per_stratum=high_cadence_sessions_per_stratum,
        exclusions=exclusions,
        allow_empty_high_cadence=allow_no_high_cadence,
    )
    plan["purpose"] = "pilot candidate-output-blind automatic-recorder passage selection"
    plan["pilot_policy"] = {
        "manual_staged_capture_required": False,
        "ordinary_automatic_recorder_only": True,
        "label_before_live_output_score": True,
        "training_use": (
            "labeled slices may become development/training data only after their evaluation result is frozen; "
            "new candidate claims require later untouched automatic-recorder slices"
        ),
    }
    _write_json(output_path, plan)
    return {"selection": str(output_path), "sha256": _sha256_text(output_path), "summary": plan["summary"]}


def consolidated_review_segments(selection: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = review_segments(dict(selection))
    source_rows = {
        str(row.get("session_id") or ""): row
        for row in ((selection.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or []
        if isinstance(row, Mapping) and str(row.get("session_id") or "")
    }
    by_session: dict[str, list[Any]] = defaultdict(list)
    for segment in raw:
        by_session[segment.session_id].append(segment)

    merged: list[dict[str, Any]] = []
    for session_id, rows in sorted(by_session.items()):
        rows.sort(key=lambda row: (row.segment_started_at, row.segment_finished_at, row.unit_id))
        current_start: datetime | None = None
        current_finish: datetime | None = None
        session_started_at: datetime | None = None
        units: set[str] = set()
        target_fps = 0.0
        coordinate_system = "wall_clock_utc"
        for row in rows:
            if current_start is None:
                current_start = row.segment_started_at
                current_finish = row.segment_finished_at
                session_started_at = row.session_started_at
                units = {row.unit_id}
                target_fps = row.target_fps
                coordinate_system = row.coordinate_system
                continue
            assert current_finish is not None
            assert session_started_at is not None
            if row.segment_started_at <= current_finish:
                if row.coordinate_system != coordinate_system:
                    raise RuntimeError(f"mixed review coordinate systems inside session {session_id}")
                current_finish = max(current_finish, row.segment_finished_at)
                units.add(row.unit_id)
                target_fps = max(target_fps, row.target_fps)
            else:
                merged.append(
                    {
                        "session_id": session_id,
                        "session_started_at": _iso(session_started_at),
                        "origin_units": sorted(units),
                        "target_fps": target_fps,
                        "coordinate_system": coordinate_system,
                        **(
                            {
                                "review_clock_window": f"{_iso(current_start)}/{_iso(current_finish)}",
                                "clip_window_seconds": [
                                    round((current_start - session_started_at).total_seconds(), 6),
                                    round((current_finish - session_started_at).total_seconds(), 6),
                                ]
                            }
                            if coordinate_system == "clip_source_relative_v1"
                            else {"review_window_utc": f"{_iso(current_start)}/{_iso(current_finish)}"}
                        ),
                    }
                )
                current_start = row.segment_started_at
                current_finish = row.segment_finished_at
                session_started_at = row.session_started_at
                units = {row.unit_id}
                target_fps = row.target_fps
                coordinate_system = row.coordinate_system
        if current_start is not None and current_finish is not None:
            assert session_started_at is not None
            merged.append(
                {
                    "session_id": session_id,
                    "session_started_at": _iso(session_started_at),
                    "origin_units": sorted(units),
                    "target_fps": target_fps,
                    "coordinate_system": coordinate_system,
                    **(
                        {
                            "review_clock_window": f"{_iso(current_start)}/{_iso(current_finish)}",
                            "clip_window_seconds": [
                                round((current_start - session_started_at).total_seconds(), 6),
                                round((current_finish - session_started_at).total_seconds(), 6),
                            ]
                        }
                        if coordinate_system == "clip_source_relative_v1"
                        else {"review_window_utc": f"{_iso(current_start)}/{_iso(current_finish)}"}
                    ),
                }
            )

    merged.sort(
        key=lambda row: (
            _required_time(row["session_started_at"]),
            float((row.get("clip_window_seconds") or [0.0])[0]),
            row["session_id"],
        )
    )
    for index, row in enumerate(merged, 1):
        row["segment_id"] = f"R{index:04d}"
        source = source_rows.get(str(row["session_id"])) or {}
        for key in ("truth_scope", "pre_truth_provenance", "source_timing_continuous"):
            if key in source:
                row[key] = source[key]
    return merged

def _saved_media_supports_exhaustive_physical_truth(segment: Mapping[str, Any]) -> bool:
    if float(segment.get("target_fps") or 0.0) < MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS:
        return False
    if segment.get("source_timing_continuous") is False:
        return False

    # New pilot selections carry explicit candidate-blind provenance. Ordinary
    # event/high-rate recordings are useful for positive discovery, but their
    # trigger path makes them an invalid absence/recall denominator even when
    # the saved cadence and timing are otherwise continuous. Keep the cadence-
    # only fallback for legacy selections that predate this provenance field.
    provenance = segment.get("pre_truth_provenance")
    if provenance is not None:
        return str(provenance) == "independent_validation_audit"

    truth_scope = segment.get("truth_scope")
    if truth_scope is not None:
        return str(truth_scope) == "negative_capable_after_every_saved_frame_review"
    return True


def _exhaustive_for_physical_crossings(segment: Mapping[str, Any]) -> bool:
    """Return whether a reviewed annotation may establish crossing absence.

    High-rate media is necessary but not sufficient. The reviewer must also
    explicitly confirm that every saved paired frame in the interval was
    checked. Sampled review remains useful for positive discovery, but it may
    not create a negative denominator.
    """

    if segment.get("visual_observability_for_absence") is False:
        return False
    return _saved_media_supports_exhaustive_physical_truth(segment) and str(
        segment.get("review_mode") or "sampled"
    ).casefold() == "every_saved_frame"


def build_truth_template(selection_path: Path, output_path: Path) -> dict[str, Any]:
    selection = _read_json(selection_path)
    policy = selection.get("selection_policy") or {}
    if bool(policy.get("preservation_only")):
        raise RuntimeError("preservation-only media artifact cannot be used as truth; freeze an explicit review selection first")
    if bool(policy.get("acquisition_qualification_only")) and not bool(
        policy.get("positive_discovery_allowed")
    ):
        raise RuntimeError("acquisition-qualification-only media artifact cannot be used as truth")
    segments = consolidated_review_segments(selection)
    payload = {
        "schema_version": 1,
        "purpose": "media-only pilot passage truth annotations; fill before score-live",
        "selection_sha256": _sha256_text(selection_path),
        "review_complete": False,
        "instructions": {
            "allowed_pre_truth_inputs": ["camera_a.mp4", "camera_b.mp4", "timing.jsonl", "review sheets"],
            "forbidden_until_truth_frozen": ["samples.jsonl", "passage events", "track IDs", "trigger reasons"],
            "direction": "entry = outside B to inside A; exit = inside A to outside B",
            "crossing_coordinate": (
                "for clip_source_relative_v1 segments, record crossing clip_window_seconds=[start,end]; "
                "legacy wall-clock segments continue to use time_window_utc"
            ),
        },
        "segments": [
            {
                **row,
                "reviewed": False,
                "review_note": "",
                "crossings": [],
                "review_mode": "sampled",
                "saved_media_supports_exhaustive_physical_truth": _saved_media_supports_exhaustive_physical_truth(row),
                "exhaustive_for_physical_crossings": False,
                "truth_scope_note": (
                    "set review_mode=every_saved_frame only after checking every saved paired frame; "
                    "sampled review may discover positives but may not prove crossing absence"
                    if _saved_media_supports_exhaustive_physical_truth(row)
                    else "discovery / observable-saved-media only; saved cadence cannot prove absence of physical crossings"
                ),
            }
            for row in segments
        ],
    }
    _write_json(output_path, payload)
    return payload


def _load_prior_truth_for_upgrade(
    selection_path: Path,
    prior_truth_paths: Sequence[Path],
) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    """Load immutable positive truth that an exhaustive upgrade must preserve."""

    if not prior_truth_paths:
        raise RuntimeError("truth upgrade requires at least one prior frozen truth artifact")
    selection_sha = _sha256_text(selection_path)
    canonical_rows = consolidated_review_segments(_read_json(selection_path))
    canonical = {str(row["segment_id"]): row for row in canonical_rows}
    segments_by_session: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in canonical_rows:
        segments_by_session[str(row["session_id"])].append(row)

    references: list[dict[str, str]] = []
    crossings_by_id: dict[str, dict[str, Any]] = {}
    for prior_path in prior_truth_paths:
        if not prior_path.is_file():
            raise FileNotFoundError(f"prior truth artifact is missing: {prior_path}")
        payload = _read_json(prior_path)
        if not bool(payload.get("truth_frozen_before_live_output_review")):
            raise RuntimeError(f"prior truth was not frozen before candidate output: {prior_path}")
        truth_selection = payload.get("selection") or {}
        if str(truth_selection.get("sha256") or "") != selection_sha:
            raise RuntimeError(f"prior truth is bound to a different selection: {prior_path}")
        if any(
            bool(row.get("exhaustive_for_physical_crossings"))
            for row in payload.get("reviewed_segments") or []
            if isinstance(row, Mapping)
        ):
            raise RuntimeError(f"prior truth is already exhaustive and does not need upgrade: {prior_path}")
        references.append({"path": str(prior_path), "sha256": _sha256_text(prior_path)})

        for raw in payload.get("crossings") or []:
            if not isinstance(raw, Mapping):
                continue
            truth_id = str(raw.get("truth_id") or "").strip()
            session_id = str(raw.get("session_id") or "").strip()
            if not truth_id or not session_id:
                raise RuntimeError(f"prior truth contains a crossing without truth_id/session_id: {prior_path}")
            segment_id = str(raw.get("segment_id") or "").strip()
            expected = canonical.get(segment_id)
            if expected is None:
                session_segments = segments_by_session.get(session_id, [])
                if len(session_segments) != 1:
                    raise RuntimeError(
                        f"cannot resolve prior crossing {truth_id} to one review segment"
                    )
                expected = session_segments[0]
                segment_id = str(expected["segment_id"])
            if str(expected.get("session_id") or "") != session_id:
                raise RuntimeError(f"prior crossing {truth_id} changed session")

            coordinate_system = _coordinate_system(expected)
            direction = str(raw.get("direction") or "").strip().casefold()
            if direction not in {"entry", "exit"}:
                raise RuntimeError(f"prior crossing {truth_id} has invalid direction")
            if coordinate_system == "clip_source_relative_v1":
                window = list(
                    _clip_interval(
                        raw.get("clip_window_seconds"),
                        label=f"clip_window_seconds for prior truth {truth_id}",
                    )
                )
                coordinate = {"clip_window_seconds": window}
            else:
                raw_window = str(raw.get("time_window_utc") or "")
                _interval(raw_window)
                coordinate = {"time_window_utc": raw_window}
            normalized = {
                "truth_id": truth_id,
                "segment_id": segment_id,
                "session_id": session_id,
                "coordinate_system": coordinate_system,
                "direction": direction,
                **coordinate,
                "actor": raw.get("actor"),
                "appearance": raw.get("appearance"),
                "review_note": raw.get("review_note", ""),
            }
            previous = crossings_by_id.get(truth_id)
            if previous is not None:
                semantic_keys = (
                    "segment_id",
                    "session_id",
                    "coordinate_system",
                    "direction",
                    "clip_window_seconds",
                    "time_window_utc",
                )
                if any(previous.get(key) != normalized.get(key) for key in semantic_keys):
                    raise RuntimeError(f"conflicting prior frozen truth_id during upgrade: {truth_id}")
                continue
            crossings_by_id[truth_id] = normalized

    if not crossings_by_id:
        raise RuntimeError("truth upgrade requires prior frozen positive crossings")
    return references, crossings_by_id


def build_truth_upgrade_template(
    selection_path: Path,
    prior_truth_paths: Sequence[Path],
    output_path: Path,
) -> dict[str, Any]:
    """Prepare an exhaustive annotation sheet while carrying prior positive truth forward."""

    references, prior_crossings = _load_prior_truth_for_upgrade(
        selection_path, prior_truth_paths
    )
    template = build_truth_template(selection_path, output_path)
    by_segment = {
        str(row.get("segment_id") or ""): row for row in template.get("segments") or []
    }
    for crossing in prior_crossings.values():
        segment_id = str(crossing["segment_id"])
        row = by_segment.get(segment_id)
        if row is None:
            raise RuntimeError(f"prior crossing segment disappeared during upgrade: {segment_id}")
        row["crossings"].append(
            {
                key: value
                for key, value in crossing.items()
                if key
                in {
                    "truth_id",
                    "direction",
                    "clip_window_seconds",
                    "time_window_utc",
                    "actor",
                    "appearance",
                    "review_note",
                }
                and value is not None
            }
        )
        row["review_mode"] = "every_saved_frame"
        row["review_note"] = (
            "Exhaustive upgrade. Preserve every prefilled frozen crossing and add any additional "
            "crossings found while reviewing every saved frame."
        )
    template["prior_truth_evidence"] = references
    template["instructions"]["upgrade_rule"] = (
        "prefilled frozen truth IDs, directions, sessions, and windows are immutable; exhaustive "
        "review may add newly discovered crossings but may not remove or alter prior positives"
    )
    _write_json(output_path, template)
    return template


def prepare_exhaustive_truth_annotations(
    selection_path: Path,
    output_path: Path,
    *,
    session_id: str,
    crossings: Sequence[tuple[str, float, float]] = (),
    review_bookmarks_path: Path | None = None,
    review_index_path: Path | None = None,
    prior_truth_paths: Sequence[Path] = (),
    confirm_reviewed_every_frame: bool,
    review_note: str = "reviewed every saved synchronized camera pair",
) -> dict[str, Any]:
    """Prepare a complete exhaustive annotation sheet from explicit review claims.

    This removes path/JSON bookkeeping from cutoff cleanup while keeping the
    substantive reviewer claim explicit. The caller must attest that every
    saved synchronized pair was actually reviewed. Optional crossing windows or
    hash-bound player bookmarks are treated as newly discovered positives. A
    bookmark remains non-authoritative until this explicit confirmation. If
    prior sampled truth exists, it is copied forward immutably through the
    normal upgrade template.
    """

    if not confirm_reviewed_every_frame:
        raise RuntimeError(
            "refusing exhaustive annotations without --confirm-reviewed-every-frame"
        )
    normalized_session_id = str(session_id or "").strip()
    if not normalized_session_id:
        raise RuntimeError("exhaustive annotations require --session-id")

    selection = _read_json(selection_path)
    policy = selection.get("selection_policy") or {}
    if bool(policy.get("preservation_only")):
        raise RuntimeError("preservation-only selection cannot support exhaustive truth")
    if not bool(policy.get("validation_audit_only")):
        raise RuntimeError("exhaustive prospective truth requires a validation-audit selection")

    canonical = consolidated_review_segments(selection)
    session_segments = [
        row for row in canonical if str(row.get("session_id") or "") == normalized_session_id
    ]
    if not session_segments:
        raise RuntimeError(
            f"session {normalized_session_id} is not present in the frozen selection"
        )
    selection_sessions = {
        str(row.get("session_id") or "") for row in canonical if row.get("session_id")
    }
    if selection_sessions != {normalized_session_id}:
        raise RuntimeError(
            "exhaustive cutoff finalizer currently requires a single-session review selection"
        )

    imported_bookmarks: list[tuple[str, float, float]] = []
    bookmark_reference: dict[str, Any] | None = None
    if review_bookmarks_path is not None:
        if review_index_path is None:
            raise RuntimeError("--review-bookmarks requires --review-index")
        imported_bookmarks = _review_bookmark_crossings(
            review_bookmarks_path,
            selection_path=selection_path,
            review_index_path=review_index_path,
            session_id=normalized_session_id,
        )
        bookmark_reference = {
            "path": str(review_bookmarks_path),
            "sha256": _sha256_text(review_bookmarks_path),
            "review_index": str(review_index_path),
            "review_index_sha256": _sha256_text(review_index_path),
            "authoritative_for_truth": False,
            "imported_crossing_count": len(imported_bookmarks),
        }

    all_crossings = [*crossings, *imported_bookmarks]
    if not prior_truth_paths and not all_crossings:
        raise RuntimeError(
            "exhaustive positive/mixed annotations require at least one new crossing; "
            "use freeze-negative-truth for a reviewed zero-crossing audit"
        )

    if prior_truth_paths:
        annotations = build_truth_upgrade_template(
            selection_path, prior_truth_paths, output_path
        )
    else:
        annotations = build_truth_template(selection_path, output_path)

    by_segment = {
        str(row.get("segment_id") or ""): row
        for row in annotations.get("segments") or []
        if isinstance(row, Mapping)
    }
    existing_truth_ids = {
        str(crossing.get("truth_id") or "")
        for row in by_segment.values()
        for crossing in row.get("crossings") or []
        if isinstance(crossing, Mapping) and crossing.get("truth_id")
    }

    added_crossings: list[str] = []
    for raw_direction, raw_start, raw_end in all_crossings:
        direction = str(raw_direction).strip().casefold()
        if direction not in {"entry", "exit"}:
            raise RuntimeError(f"invalid exhaustive crossing direction: {raw_direction!r}")
        start = float(raw_start)
        end = float(raw_end)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise RuntimeError(
                f"invalid exhaustive crossing window: {raw_start!r}:{raw_end!r}"
            )
        matches = [
            segment
            for segment in session_segments
            if _coordinate_system(segment) == "clip_source_relative_v1"
            and _within((start, end), _review_interval(segment))
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"exhaustive crossing {direction}:{start}:{end} must lie inside exactly one clip-relative review segment"
            )
        segment_id = str(matches[0]["segment_id"])
        truth_id = (
            f"{normalized_session_id}_{direction}_"
            f"{int(round(start * 1000.0)):09d}_{int(round(end * 1000.0)):09d}"
        )
        if truth_id in existing_truth_ids:
            raise RuntimeError(
                f"exhaustive crossing duplicates already frozen truth {truth_id}; only pass newly discovered crossings"
            )
        by_segment[segment_id]["crossings"].append(
            {
                "truth_id": truth_id,
                "direction": direction,
                "clip_window_seconds": [start, end],
                "review_note": review_note,
            }
        )
        existing_truth_ids.add(truth_id)
        added_crossings.append(truth_id)

    for row in by_segment.values():
        row["reviewed"] = True
        row["review_mode"] = "every_saved_frame"
        row["review_note"] = review_note
    annotations["review_complete"] = True
    annotations["exhaustive_review_confirmation"] = {
        "explicit_every_saved_frame_review_confirmed": True,
        "session_id": normalized_session_id,
        "new_crossing_truth_ids": added_crossings,
    }
    if bookmark_reference is not None:
        annotations["review_bookmarks"] = bookmark_reference
    _write_json(output_path, annotations)
    return annotations


def freeze_positive_search_acquisition_fault(
    selection_path: Path,
    positive_search_index_path: Path,
    media_root: Path,
    output_path: Path,
    *,
    confirm_no_visible_crossing: bool,
    visible_positive_truth_path: Path | None = None,
    confirm_all_visible_crossings_frozen: bool = False,
) -> dict[str, Any]:
    """Close negative-incapable audit media after exhaustive positive discovery.

    This terminal artifact never turns an acquisition fault into negative-capable
    evidence.  It records one of two explicit reviewer outcomes from the full
    candidate-blind positive-search playback:

    * no visible crossing was found; or
    * one or more visible crossings were found, frozen as positive truth, and
      the reviewer attests that every visible crossing in the playback was
      included in that truth artifact.

    Candidate output remains closed in both branches.
    """

    positive_branch = visible_positive_truth_path is not None or confirm_all_visible_crossings_frozen
    if not confirm_no_visible_crossing and not positive_branch:
        raise RuntimeError(
            "positive-search acquisition fault requires explicit confirmation that no visible crossing was found, "
            "or an explicitly confirmed visible-positive truth completion"
        )
    if confirm_no_visible_crossing and positive_branch:
        raise RuntimeError(
            "positive-search fault closure terminal outcomes are mutually exclusive: choose no-visible-crossing or visible-positive truth completion"
        )
    if positive_branch and (
        visible_positive_truth_path is None or not confirm_all_visible_crossings_frozen
    ):
        raise RuntimeError(
            "visible-positive fault closure requires both --visible-positive-truth and "
            "--confirm-all-visible-crossings-frozen"
        )
    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen acquisition-fault artifact: {output_path}")

    selection = _read_json(selection_path)
    selection_sha = _sha256_text(selection_path)
    policy = selection.get("selection_policy") or {}
    if not bool(policy.get("validation_audit_only")) or bool(policy.get("preservation_only")):
        raise RuntimeError("positive-search fault closure requires an explicit validation-audit review selection")

    packet = _read_json(positive_search_index_path)
    if str(packet.get("selection_sha256") or "") != selection_sha:
        raise RuntimeError("positive-search packet is bound to a different frozen selection")
    if bool(packet.get("authoritative_for_crossing_absence")):
        raise RuntimeError("positive-search packet incorrectly claims authority for crossing absence")
    if bool(packet.get("candidate_output_opened")):
        raise RuntimeError("positive-search packet is not candidate-output blind")

    # Reuse the idempotent packet verifier so every rendered playback remains
    # hash-bound to the frozen media at the moment the terminal decision is
    # frozen.
    verified_packet = build_positive_search_packet(
        selection_path,
        media_root,
        positive_search_index_path.parent,
    )
    if not bool(verified_packet.get("reused")):
        raise RuntimeError("positive-search packet unexpectedly changed during fault closure")

    source_rows = [
        row
        for row in (((selection.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or [])
        if isinstance(row, Mapping)
    ]
    if not source_rows:
        raise RuntimeError("positive-search fault closure has no selected audit sessions")

    timing_failed = [
        row
        for row in source_rows
        if float(row.get("target_fps") or 0.0) >= MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS
        and not bool(row.get("source_timing_continuous"))
    ]
    basis: str
    segments: list[dict[str, Any]]
    visual_policy: Mapping[str, Any] | None = None
    if len(timing_failed) == len(source_rows):
        basis = "source_timing_discontinuity"
        segments = [
            {
                "session_id": str(row.get("session_id") or ""),
                "target_fps": float(row.get("target_fps") or 0.0),
                "source_timing_continuous": False,
                "max_source_gap_ms": float(row.get("max_source_gap_ms") or 0.0),
                "source_gap_limit_ms": float(row.get("source_gap_limit_ms") or 0.0),
            }
            for row in timing_failed
        ]
    elif timing_failed:
        raise RuntimeError("mixed timing-capable/timing-incapable positive-search batch must be split")
    else:
        scan = scan_audit_visual_observability(selection_path, media_root)
        failed = [
            row
            for row in scan.get("segments") or []
            if not bool(
                (row.get("visual_observability") or {}).get(
                    "required_cameras_observable_for_absence"
                )
            )
        ]
        if not failed:
            raise RuntimeError(
                "selected audit is negative-capable; use exhaustive review/truth instead of positive-search fault closure"
            )
        if len(failed) != len(scan.get("segments") or []):
            raise RuntimeError("mixed visual-observability positive-search batch must be split")
        basis = "saved_media_visual_observability"
        visual_policy = scan.get("visual_observability_policy")
        segments = list(failed)

    session_ids = [str(row.get("session_id") or "") for row in source_rows]
    visible_positive_truth: dict[str, Any] | None = None
    visible_positive_crossing_count = 0
    if positive_branch:
        assert visible_positive_truth_path is not None
        if not visible_positive_truth_path.is_file():
            raise FileNotFoundError(
                f"visible-positive truth artifact is missing: {visible_positive_truth_path}"
            )
        truth = _read_json(visible_positive_truth_path)
        if not bool(truth.get("truth_frozen_before_live_output_review")):
            raise RuntimeError("visible-positive salvage truth was not frozen before candidate output review")
        if str((truth.get("selection") or {}).get("sha256") or "") != selection_sha:
            raise RuntimeError("visible-positive salvage truth is bound to a different selection")
        crossings = [
            row for row in truth.get("crossings") or [] if isinstance(row, Mapping)
        ]
        truth_summary = truth.get("summary") if isinstance(truth.get("summary"), Mapping) else {}
        declared = int(truth_summary.get("truth_crossings") or truth.get("truth_crossings") or 0)
        if not crossings or declared != len(crossings):
            raise RuntimeError(
                "visible-positive salvage truth must contain one or more consistently declared crossings"
            )
        unknown_sessions = sorted(
            {
                str(row.get("session_id") or "")
                for row in crossings
                if str(row.get("session_id") or "") not in set(session_ids)
            }
        )
        if unknown_sessions:
            raise RuntimeError(
                "visible-positive salvage truth contains crossings outside the selected acquisition-fault sessions: "
                + ", ".join(unknown_sessions)
            )
        truth_ids = [str(row.get("truth_id") or "").strip() for row in crossings]
        if any(not value for value in truth_ids) or len(set(truth_ids)) != len(truth_ids):
            raise RuntimeError("visible-positive salvage truth must have unique non-empty truth IDs")
        visible_positive_crossing_count = len(crossings)
        visible_positive_truth = {
            "path": str(visible_positive_truth_path),
            "sha256": _sha256_text(visible_positive_truth_path),
            "truth_crossings": visible_positive_crossing_count,
            "truth_ids": truth_ids,
            "all_visible_crossings_frozen_confirmed": True,
        }

    visible_crossing_found = bool(positive_branch)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "evidence_class": "candidate-blind audit acquisition qualification",
        "qualification": "unscorable_acquisition_fault",
        "qualification_basis": basis,
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "positive_search": {
            "path": str(positive_search_index_path),
            "sha256": _sha256_text(positive_search_index_path),
            "review_complete": True,
            "visible_crossing_found": visible_crossing_found,
            "authoritative_for_crossing_absence": False,
        },
        "visible_positive_truth": visible_positive_truth,
        "review": None,
        "candidate_output_opened": False,
        "candidate_performance_denominator": False,
        "session_ids": session_ids,
        "reason": (
            "candidate-blind positive discovery found visible crossing truth and the reviewer confirmed all visible crossings were frozen; "
            "the acquisition fault remains negative-incapable and contributes positive truth only"
            if visible_crossing_found
            else
            "candidate-blind positive discovery found no visible crossing, while acquisition quality cannot support "
            "crossing absence; this closes acquisition availability only and is not zero-crossing truth"
        ),
        "segments": segments,
        "summary": {
            "selected_session_count": len(source_rows),
            "acquisition_fault_session_count": len(source_rows),
            "scorable_session_count": 0,
            "visible_positive_crossing_count": visible_positive_crossing_count,
        },
    }
    if visual_policy is not None:
        payload["visual_observability_policy"] = visual_policy
    _write_json(output_path, payload)
    return payload


def _review_page_path(review_index_path: Path, segment_id: str, raw_path: object) -> Path:
    """Resolve a generated review page without assuming the current working directory."""

    stored = Path(str(raw_path or ""))
    if stored.is_file():
        return stored
    fallback = review_index_path.parent / segment_id / stored.name
    if fallback.is_file():
        return fallback
    raise RuntimeError(f"missing exhaustive-review page for {segment_id}: {stored}")


def _verify_exhaustive_review_evidence(
    selection_path: Path,
    review_index_path: Path,
    *,
    media_root: Path | None = None,
    require_validation_audit: bool = False,
    require_visual_observability: bool = False,
    allow_segment_subset: bool = False,
    segment_ids: Sequence[str] | None = None,
    require_exhaustive_truth_capability: bool = True,
) -> dict[str, Any]:
    """Verify a hash-bound every-saved-frame review packet.

    Truth callers use the strict defaults: every selected segment must be
    present and its cadence/provenance must support exhaustive physical truth.
    Non-authoritative navigation may opt into a verified segment subset and
    may inspect positive-discovery-only media without turning it into truth.
    """

    selection = _read_json(selection_path)
    selection_sha = _sha256_text(selection_path)
    policy = selection.get("selection_policy") or {}
    if require_validation_audit and not bool(policy.get("validation_audit_only")):
        raise RuntimeError("freeze-negative-truth is restricted to independent validation-audit selections")
    if require_exhaustive_truth_capability and bool(policy.get("preservation_only")):
        raise RuntimeError("preservation-only media artifact cannot be used as truth; freeze an explicit review selection first")
    if require_exhaustive_truth_capability and bool(policy.get("acquisition_qualification_only")):
        raise RuntimeError("acquisition-qualification-only media artifact cannot be used as truth")

    review = _read_json(review_index_path)
    if str(review.get("selection_sha256") or "") != selection_sha:
        raise RuntimeError("exhaustive-review index is bound to a different frozen selection")
    verification = review.get("media_verification") or {}
    if not bool(verification.get("passed")):
        raise RuntimeError("exhaustive-review index does not contain a passing frozen-media verification")
    observability_policy = review.get("visual_observability_policy")
    if require_visual_observability and not isinstance(observability_policy, Mapping):
        raise RuntimeError(
            "exhaustive truth requires a visual-observability ledger; regenerate the candidate-blind review packet"
        )

    canonical = {row["segment_id"]: row for row in consolidated_review_segments(selection)}
    review_rows = {str(row.get("segment_id") or ""): row for row in review.get("segments") or []}
    if not canonical or not review_rows:
        raise RuntimeError("review packet must contain at least one selected review segment")
    unknown_review_segments = set(review_rows) - set(canonical)
    if unknown_review_segments:
        raise RuntimeError(
            "review packet contains segments outside the frozen selection: "
            + ", ".join(sorted(unknown_review_segments))
        )
    if segment_ids is not None:
        requested = [str(segment_id).strip() for segment_id in segment_ids]
        if not requested or any(not segment_id for segment_id in requested):
            raise RuntimeError("explicit exhaustive-review segment subset cannot be empty")
        if len(set(requested)) != len(requested):
            raise RuntimeError("explicit exhaustive-review segment subset contains duplicate segment ids")
        unknown_requested = set(requested) - set(canonical)
        if unknown_requested:
            raise RuntimeError(
                "unknown exhaustive-review segment ids: " + ", ".join(sorted(unknown_requested))
            )
        missing_review = set(requested) - set(review_rows)
        if missing_review:
            raise RuntimeError(
                "review packet is missing requested segments: " + ", ".join(sorted(missing_review))
            )
        requested_set = set(requested)
        canonical = {
            segment_id: row
            for segment_id, row in canonical.items()
            if segment_id in requested_set
        }
        review_rows = {segment_id: review_rows[segment_id] for segment_id in canonical}
    elif allow_segment_subset:
        canonical = {segment_id: canonical[segment_id] for segment_id in review_rows}
    elif set(review_rows) != set(canonical):
        raise RuntimeError("exhaustive truth requires every selected review segment exactly once")

    source_rows = {
        str(row.get("session_id") or ""): row
        for row in ((selection.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or []
    }
    selected_media_by_session = {
        str(row.get("session_id") or ""): row.get("files") or {}
        for row in selection.get("selected_media") or []
        if isinstance(row, Mapping)
    }
    evidence_representation = str(
        review.get("evidence_representation") or "hash_bound_contact_sheets_v1"
    )
    if evidence_representation not in {
        "hash_bound_contact_sheets_v1",
        "frozen_exact_source_media_v1",
    }:
        raise RuntimeError(f"unsupported exhaustive-review evidence representation: {evidence_representation}")
    source_media_verification: dict[str, Any] | None = None
    if evidence_representation == "frozen_exact_source_media_v1":
        if media_root is None:
            raise RuntimeError(
                "compact exact-source review verification requires the frozen media root so source bytes can be re-hashed"
            )
        source_media_verification = verify_truth_media(selection, media_root)
        if not bool(source_media_verification.get("passed")):
            raise RuntimeError(
                "compact exact-source media verification failed: "
                f"{source_media_verification.get('mismatches', [])[:5]}"
            )
    verified_pages = 0
    verified_review_units = 0
    verified_frames = 0
    evidence_segments: list[dict[str, Any]] = []
    for segment_id, expected in canonical.items():
        row = review_rows[segment_id]
        if str(row.get("session_id") or "") != str(expected.get("session_id") or ""):
            raise RuntimeError(f"review session changed for {segment_id}")
        if str(row.get("review_sampling") or "").casefold() != "every saved frame":
            raise RuntimeError(f"exhaustive truth requires every-saved-frame review for {segment_id}")
        if str(row.get("decode_strategy") or "").casefold() != "sequential":
            raise RuntimeError(f"exhaustive truth requires sequential review decode for {segment_id}")
        if require_exhaustive_truth_capability and not _saved_media_supports_exhaustive_physical_truth(expected):
            raise RuntimeError(f"saved media cannot support exhaustive truth for {segment_id}")

        source = source_rows.get(str(expected.get("session_id") or "")) or {}
        frame_window = source.get("frame_window")
        if not isinstance(frame_window, list) or len(frame_window) != 2:
            raise RuntimeError(f"strict audit selection is missing frame_window for {segment_id}")
        first_expected = int(frame_window[0])
        end_expected = int(frame_window[1])
        if end_expected <= first_expected:
            raise RuntimeError(f"invalid frame_window for {segment_id}: {frame_window}")
        expected_frames = end_expected - first_expected
        if int(row.get("frames_rendered") or 0) != expected_frames:
            raise RuntimeError(
                f"every-frame review count mismatch for {segment_id}: "
                f"expected {expected_frames}, got {row.get('frames_rendered')}"
            )
        visual_observability = row.get("visual_observability")
        if require_visual_observability:
            if not isinstance(visual_observability, Mapping):
                raise RuntimeError(f"missing visual-observability evidence for {segment_id}")
            if not bool(visual_observability.get("measured_every_saved_frame")):
                raise RuntimeError(
                    f"visual observability was not measured on every saved frame for {segment_id}"
                )
            if not bool(visual_observability.get("required_cameras_observable_for_absence")):
                raise RuntimeError(
                    f"saved cameras are not visually observable enough to support crossing absence for {segment_id}"
                )

        compact_source = evidence_representation == "frozen_exact_source_media_v1"
        pages = row.get("pages") or []
        review_units = row.get("review_units") or []
        if compact_source:
            if pages:
                raise RuntimeError(f"compact exact-source review must not depend on rendered pages for {segment_id}")
            expected_binding = selected_media_by_session.get(str(expected.get("session_id") or ""))
            actual_binding = row.get("source_media_binding")
            if not isinstance(expected_binding, Mapping) or not expected_binding:
                raise RuntimeError(f"frozen selection is missing source-media hashes for {segment_id}")
            if actual_binding != expected_binding:
                raise RuntimeError(f"compact review source-media binding changed for {segment_id}")
            if not review_units:
                raise RuntimeError(f"compact exhaustive truth requires exact-source review units for {segment_id}")
            coverage_rows = review_units
        else:
            if not pages:
                raise RuntimeError(f"exhaustive truth requires review pages for {segment_id}")
            coverage_rows = pages
        next_frame = first_expected
        segment_frames = 0
        page_ledger: list[dict[str, Any]] = []
        review_unit_ledger: list[dict[str, Any]] = []
        for coverage in coverage_rows:
            first_frame = int(coverage.get("first_frame"))
            last_frame = int(coverage.get("last_frame"))
            frame_count = int(
                coverage.get("frames")
                if compact_source
                else coverage.get("tiles") or 0
            )
            if (
                first_frame != next_frame
                or last_frame < first_frame
                or frame_count != last_frame - first_frame + 1
            ):
                label = "review-unit" if compact_source else "review page"
                raise RuntimeError(f"non-contiguous {label} coverage for {segment_id}")
            if compact_source:
                review_unit_ledger.append(
                    {
                        "first_frame": first_frame,
                        "last_frame": last_frame,
                        "frames": frame_count,
                    }
                )
                verified_review_units += 1
            else:
                page_path = _review_page_path(review_index_path, segment_id, coverage.get("path"))
                expected_sha = str(coverage.get("sha256") or "").casefold()
                if not expected_sha or _file_sha256(page_path).casefold() != expected_sha:
                    raise RuntimeError(f"review page hash mismatch for {segment_id}: {page_path}")
                page_ledger.append(
                    {
                        "first_frame": first_frame,
                        "last_frame": last_frame,
                        "tiles": frame_count,
                        "sha256": expected_sha,
                    }
                )
                verified_pages += 1
            next_frame = last_frame + 1
            segment_frames += frame_count
        if next_frame != end_expected or segment_frames != expected_frames:
            raise RuntimeError(f"review coverage does not span the full frozen frame window for {segment_id}")
        verified_frames += segment_frames
        evidence_row = {
            "segment_id": segment_id,
            "session_id": str(expected.get("session_id") or ""),
            "frame_window": [first_expected, end_expected],
            "frames_rendered": segment_frames,
        }
        if compact_source:
            evidence_row["review_units"] = review_unit_ledger
            evidence_row["source_media_binding"] = dict(actual_binding)
        else:
            evidence_row["pages"] = page_ledger
        if isinstance(visual_observability, Mapping):
            evidence_row["visual_observability"] = dict(visual_observability)
        evidence_segments.append(evidence_row)

    visual_complete = all(
        isinstance(row.get("visual_observability"), Mapping)
        for row in evidence_segments
    )
    return {
        "path": str(review_index_path),
        "sha256": _sha256_text(review_index_path),
        "reviewed_segment_count": len(canonical),
        "evidence_representation": evidence_representation,
        "source_media_verification": source_media_verification,
        "verified_page_count": verified_pages,
        "verified_review_unit_count": verified_review_units,
        "verified_frame_count": verified_frames,
        "review_sampling": "every_saved_frame",
        "visual_observability_complete": visual_complete,
        "all_required_cameras_observable_for_absence": bool(
            visual_complete
            and all(
                bool((row.get("visual_observability") or {}).get("required_cameras_observable_for_absence"))
                for row in evidence_segments
            )
        ),
        "visual_observability_policy": (
            dict(observability_policy) if isinstance(observability_policy, Mapping) else None
        ),
        "segments": evidence_segments,
    }


def freeze_reviewed_truth(
    selection_path: Path,
    review_index_path: Path,
    annotations_path: Path,
    output_path: Path,
    *,
    media_root: Path | None = None,
    confirm_reviewed_every_frame: bool,
    segment_ids: Sequence[str] | None = None,
    prior_truth_paths: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Freeze annotated truth while binding it to a verified every-frame review."""

    if not confirm_reviewed_every_frame:
        raise RuntimeError("refusing exhaustive truth without --confirm-reviewed-every-frame")
    evidence = _verify_exhaustive_review_evidence(
        selection_path,
        review_index_path,
        media_root=media_root,
        segment_ids=segment_ids,
    )
    if not bool(evidence.get("visual_observability_complete")):
        raise RuntimeError(
            "exhaustive reviewed truth requires a visual-observability ledger; regenerate the candidate-blind review packet"
        )
    annotations = _read_json(annotations_path)
    if not bool(annotations.get("review_complete")):
        raise RuntimeError("annotations must set review_complete=true before exhaustive truth freeze")
    if prior_truth_paths:
        prior_references, prior_crossings = _load_prior_truth_for_upgrade(
            selection_path, prior_truth_paths
        )
        canonical = {
            str(row["segment_id"]): row
            for row in consolidated_review_segments(_read_json(selection_path))
        }
        annotation_prior: dict[str, dict[str, Any]] = {}
        for row in annotations.get("segments") or []:
            if not isinstance(row, Mapping):
                continue
            segment_id = str(row.get("segment_id") or "")
            expected_segment = canonical.get(segment_id)
            if expected_segment is None:
                continue
            for crossing in row.get("crossings") or []:
                if not isinstance(crossing, Mapping):
                    continue
                truth_id = str(crossing.get("truth_id") or "").strip()
                expected_prior = prior_crossings.get(truth_id)
                if expected_prior is None:
                    continue
                if truth_id in annotation_prior:
                    raise RuntimeError(
                        f"exhaustive upgrade duplicates prior frozen truth_id {truth_id}"
                    )
                direction = str(crossing.get("direction") or "").strip().casefold()
                coordinate_system = _coordinate_system(expected_segment)
                normalized = {
                    "segment_id": segment_id,
                    "session_id": str(expected_segment.get("session_id") or ""),
                    "coordinate_system": coordinate_system,
                    "direction": direction,
                }
                if coordinate_system == "clip_source_relative_v1":
                    normalized["clip_window_seconds"] = list(
                        _clip_interval(
                            crossing.get("clip_window_seconds"),
                            label=f"clip_window_seconds for upgraded truth {truth_id}",
                        )
                    )
                else:
                    raw_window = str(crossing.get("time_window_utc") or "")
                    _interval(raw_window)
                    normalized["time_window_utc"] = raw_window
                annotation_prior[truth_id] = normalized

        missing_prior = sorted(set(prior_crossings) - set(annotation_prior))
        if missing_prior:
            raise RuntimeError(
                "exhaustive upgrade cannot remove prior frozen truth IDs: "
                + ", ".join(missing_prior)
            )
        semantic_keys = (
            "segment_id",
            "session_id",
            "coordinate_system",
            "direction",
            "clip_window_seconds",
            "time_window_utc",
        )
        for truth_id, expected_prior in prior_crossings.items():
            actual = annotation_prior[truth_id]
            if any(actual.get(key) != expected_prior.get(key) for key in semantic_keys):
                raise RuntimeError(
                    f"exhaustive upgrade changed prior frozen crossing semantics for {truth_id}"
                )
        annotations["prior_truth_evidence"] = prior_references
    expected_segments = {str(row["segment_id"]) for row in evidence["segments"]}
    reviewed_segments = {
        str(row.get("segment_id") or "")
        for row in annotations.get("segments") or []
        if bool(row.get("reviewed"))
    }
    if reviewed_segments != expected_segments:
        raise RuntimeError("exhaustive truth requires every selected review segment to be marked reviewed")
    observability_by_segment = {
        str(row.get("segment_id") or ""): bool(
            (row.get("visual_observability") or {}).get(
                "required_cameras_observable_for_absence"
            )
        )
        for row in evidence.get("segments") or []
    }
    for row in annotations.get("segments") or []:
        if str(row.get("segment_id") or "") not in expected_segments:
            continue
        if str(row.get("review_mode") or "").casefold() != "every_saved_frame":
            raise RuntimeError(
                f"exhaustive truth requires review_mode=every_saved_frame for {row.get('segment_id')}"
            )
        row["visual_observability_for_absence"] = observability_by_segment[
            str(row.get("segment_id") or "")
        ]
    annotations["review_evidence"] = {
        **evidence,
        "explicit_every_frame_review_confirmed": True,
    }
    _write_json(annotations_path, annotations)
    return freeze_truth(selection_path, annotations_path, output_path)


def freeze_negative_truth(
    selection_path: Path,
    review_index_path: Path,
    annotations_path: Path,
    output_path: Path,
    *,
    media_root: Path | None = None,
    confirm_no_crossings: bool,
    review_note: str,
    segment_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Freeze zero-crossing audit truth from already-reviewed every-frame pages."""

    if not confirm_no_crossings:
        raise RuntimeError("refusing negative truth without explicit --confirm-no-crossings")
    evidence = _verify_exhaustive_review_evidence(
        selection_path,
        review_index_path,
        media_root=media_root,
        require_validation_audit=True,
        require_visual_observability=True,
        segment_ids=segment_ids,
    )
    annotations = build_truth_template(selection_path, annotations_path)
    annotations["review_complete"] = True
    annotations["review_evidence"] = {
        **evidence,
        "explicit_no_crossings_confirmed": True,
    }
    selected_segment_ids = {str(row["segment_id"]) for row in evidence["segments"]}
    observability_by_segment = {
        str(row.get("segment_id") or ""): bool(
            (row.get("visual_observability") or {}).get(
                "required_cameras_observable_for_absence"
            )
        )
        for row in evidence.get("segments") or []
    }
    for row in annotations["segments"]:
        segment_id = str(row.get("segment_id") or "")
        row["reviewed"] = segment_id in selected_segment_ids
        if not row["reviewed"]:
            continue
        row["review_mode"] = "every_saved_frame"
        row["visual_observability_for_absence"] = observability_by_segment[segment_id]
        row["exhaustive_for_physical_crossings"] = True
        row["review_note"] = review_note
        row["crossings"] = []
    _write_json(annotations_path, annotations)
    return freeze_truth(selection_path, annotations_path, output_path)


def scan_audit_visual_observability(
    selection_path: Path,
    media_root: Path,
    *,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Measure saved-camera signal on every selected frame without building review media.

    This is an acquisition qualification only. It may prove that a selected
    independent audit is unscorable because required camera signal was absent,
    but it can never prove that no physical crossing occurred. Reviewable media
    still has to go through the hash-bound every-frame visual review packet.
    """

    selection = _read_json(selection_path)
    policy = selection.get("selection_policy") or {}
    if not bool(policy.get("validation_audit_only")):
        raise RuntimeError("visual acquisition qualification requires an independent validation-audit selection")
    if bool(policy.get("preservation_only")):
        raise RuntimeError("visual acquisition qualification requires an explicit review selection, not preservation-only media")
    if bool(policy.get("acquisition_qualification_only")):
        raise RuntimeError("acquisition-qualification-only audits do not need visual acquisition qualification")

    verification = verify_truth_media(selection, media_root)
    if not verification["passed"]:
        raise RuntimeError(f"visual qualification media verification failed: {verification['mismatches'][:5]}")

    segments = consolidated_review_segments(selection)
    if not segments:
        raise RuntimeError("visual acquisition qualification requires at least one review segment")
    source_by_session = {
        str(row.get("session_id") or ""): row
        for row in (((selection.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or [])
        if isinstance(row, Mapping) and str(row.get("session_id") or "")
    }
    observability_policy = _visual_observability_policy()
    rows: list[dict[str, Any]] = []
    for segment in segments:
        segment_id = str(segment.get("segment_id") or "")
        session_id = str(segment.get("session_id") or "")
        if not _saved_media_supports_exhaustive_physical_truth(segment):
            raise RuntimeError(
                f"visual acquisition qualification requires truth-safe audit timing/cadence for {segment_id}"
            )
        source = source_by_session.get(session_id) or {}
        frame_window = source.get("frame_window")
        if not isinstance(frame_window, list) or len(frame_window) != 2:
            raise RuntimeError(f"visual acquisition qualification is missing frame_window for {segment_id}")
        first_frame, end_frame = int(frame_window[0]), int(frame_window[1])
        if first_frame < 0 or end_frame <= first_frame:
            raise RuntimeError(f"invalid frame_window for {segment_id}: {frame_window}")

        session_dir = media_root / session_id
        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release()
            cap_b.release()
            raise RuntimeError(f"could not open paired video for visual acquisition qualification: {segment_id}")
        try:
            fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
            fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
            count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
            count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
            if (
                fps_a <= 0.0
                or fps_b <= 0.0
                or abs(fps_a - fps_b) > 0.01
                or count_a != count_b
                or end_frame > count_a
            ):
                raise RuntimeError(
                    f"unaligned saved pair for visual qualification {segment_id}: "
                    f"A={count_a}@{fps_a}, B={count_b}@{fps_b}, frame_window={frame_window}"
                )
            cap_a.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            states = {
                "A": _new_visual_observability_state(),
                "B": _new_visual_observability_state(),
            }
            insufficient_runs: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
            failure_witnesses: list[dict[str, Any]] = []
            frames_checked = 0
            for frame_index in range(first_frame, end_frame):
                ok_a, frame_a = cap_a.read()
                ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    raise RuntimeError(
                        f"could not decode visual qualification frame {frame_index} for {segment_id}"
                    )
                observations = {
                    "A": _observe_visual_signal(states["A"], frame_a, observability_policy),
                    "B": _observe_visual_signal(states["B"], frame_b, observability_policy),
                }
                frames_checked += 1
                for camera_id, (luma, contrast, sufficient) in observations.items():
                    if sufficient:
                        insufficient_runs[camera_id].clear()
                    else:
                        insufficient_runs[camera_id].append(
                            {
                                "frame_index": frame_index,
                                "luma": round(float(luma), 3),
                                "contrast": round(float(contrast), 3),
                            }
                        )
                if fail_fast:
                    limit = int(observability_policy["maximum_consecutive_insufficient_frames"])
                    failed_now = [
                        camera_id
                        for camera_id in observability_policy["required_cameras"]
                        if int(states[camera_id]["current_insufficient_run"]) > limit
                    ]
                    if failed_now:
                        required_run = limit + 1
                        failure_witnesses = [
                            {
                                "camera_id": camera_id,
                                "required_consecutive_insufficient_frames": required_run,
                                "frames": insufficient_runs[camera_id][-required_run:],
                            }
                            for camera_id in failed_now
                        ]
                        break
            measured_every_saved_frame = frames_checked == (end_frame - first_frame)
            camera_observability: dict[str, dict[str, Any]] = {}
            witnessed_cameras = {
                str(witness["camera_id"])
                for witness in failure_witnesses
            }
            for camera_id, state in states.items():
                observation = _finish_visual_observability(
                    state,
                    observability_policy,
                    measured_every_saved_frame=measured_every_saved_frame,
                )
                if not measured_every_saved_frame and camera_id not in witnessed_cameras:
                    # Another required camera already proved the segment cannot
                    # support absence, so this camera was intentionally not
                    # scanned to completion. Do not mislabel it as failed.
                    observation["absence_observable"] = None
                camera_observability[camera_id] = observation
            visual_observability = {
                "measured_every_saved_frame": measured_every_saved_frame,
                "required_cameras_observable_for_absence": False
                if failure_witnesses
                else all(
                    camera_observability[camera_id]["absence_observable"] is True
                    for camera_id in observability_policy["required_cameras"]
                ),
                "cameras": camera_observability,
            }
            if failure_witnesses:
                visual_observability["irreversible_failure_witnesses"] = failure_witnesses
            rows.append(
                {
                    "segment_id": segment_id,
                    "session_id": session_id,
                    "frame_window": [first_frame, end_frame],
                    "frames_checked": frames_checked,
                    "visual_observability": visual_observability,
                }
            )
        finally:
            cap_a.release()
            cap_b.release()

    return {
        "schema_version": 1,
        "purpose": (
            "candidate-output-blind fail-fast camera-signal acquisition qualification"
            if fail_fast
            else "candidate-output-blind every-saved-frame camera-signal acquisition qualification"
        ),
        "selection_sha256": _sha256_text(selection_path),
        "candidate_output_opened": False,
        "authoritative_for_crossing_truth": False,
        "media_verification": verification,
        "visual_observability_policy": observability_policy,
        "segments": rows,
        "summary": {
            "selected_segment_count": len(rows),
            "observable_segment_count": sum(
                bool((row["visual_observability"] or {}).get("required_cameras_observable_for_absence"))
                for row in rows
            ),
            "unobservable_segment_count": sum(
                not bool((row["visual_observability"] or {}).get("required_cameras_observable_for_absence"))
                for row in rows
            ),
            "frames_checked": sum(int(row["frames_checked"]) for row in rows),
            "fail_fast": bool(fail_fast),
            "failure_witness_segment_count": sum(
                bool(
                    (row.get("visual_observability") or {}).get(
                        "irreversible_failure_witnesses"
                    )
                )
                for row in rows
            ),
        },
    }


def build_positive_search_packet(
    selection_path: Path,
    media_root: Path,
    output_dir: Path,
    *,
    render_agent_pages: bool = False,
    tiles_per_page: int = 30,
    columns: int = 3,
) -> dict[str, Any]:
    """Render full-rate synchronized playback for positive discovery only.

    This exists for independently scheduled audits whose saved signal cannot
    support a physical-crossing *absence* claim.  Those audits can still
    contain visible positives.  The packet therefore walks every saved pair in
    source order and writes one A|B playback companion, but it deliberately
    creates no exhaustive-negative review ledger and can never authorize a zero-
    crossing truth claim.

    The packet is candidate-output blind.  It reads only the already frozen
    selection, paired camera media, and timing file.  When ``render_agent_pages``
    is enabled, the same single decode pass also emits hash-bound contact sheets
    covering every playback frame.  Those pages are reviewer navigation only;
    they never make acquisition-fault media negative-capable.
    """

    import numpy as np

    if render_agent_pages and (tiles_per_page <= 0 or columns <= 0):
        raise ValueError("positive-search agent page geometry must be positive")

    selection = _read_json(selection_path)
    policy = selection.get("selection_policy") or {}
    if not bool(policy.get("validation_audit_only")):
        raise RuntimeError("positive-search packet requires an independent validation-audit selection")
    if bool(policy.get("preservation_only")):
        raise RuntimeError("positive-search packet requires an explicit review selection")
    if bool(policy.get("acquisition_qualification_only")) and not bool(
        policy.get("positive_discovery_allowed")
    ):
        raise RuntimeError(
            "this acquisition-only selection is not authorized for positive discovery"
        )

    verification = verify_truth_media(selection, media_root)
    if not verification["passed"]:
        raise RuntimeError(f"positive-search media verification failed: {verification['mismatches'][:5]}")

    selection_sha = _sha256_text(selection_path)
    index_path = output_dir / "index.json"
    if index_path.is_file():
        existing = _read_json(index_path)
        if str(existing.get("selection_sha256") or "") != selection_sha:
            raise RuntimeError(f"positive-search packet is bound to a different selection: {index_path}")
        if render_agent_pages and not bool(existing.get("agent_review_pages")):
            raise RuntimeError(
                "existing positive-search packet has no agent review pages; use a fresh disposable output directory"
            )
        for row in existing.get("segments") or []:
            playback = row.get("playback") or {}
            raw_path = str(playback.get("path") or "")
            expected_sha = str(playback.get("sha256") or "")
            path = Path(raw_path)
            if not path.is_absolute():
                path = output_dir / path
            if not path.is_file() or not expected_sha or _file_sha256(path) != expected_sha:
                raise RuntimeError(f"positive-search playback is missing or changed: {path}")
            if render_agent_pages:
                for page in row.get("pages") or []:
                    raw_page_path = str(page.get("path") or "")
                    expected_page_sha = str(page.get("sha256") or "")
                    page_path = Path(raw_page_path)
                    if not page_path.is_absolute():
                        page_path = output_dir / page_path
                    if (
                        not page_path.is_file()
                        or not expected_page_sha
                        or _file_sha256(page_path) != expected_page_sha
                    ):
                        raise RuntimeError(f"positive-search review page is missing or changed: {page_path}")
        return {**existing, "reused": True}

    segments = consolidated_review_segments(selection)
    if not segments:
        raise RuntimeError("positive-search packet requires at least one review segment")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for segment in segments:
        segment_id = str(segment.get("segment_id") or "")
        session_id = str(segment.get("session_id") or "")
        session_dir = media_root / session_id
        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        writer = None
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release()
            cap_b.release()
            raise RuntimeError(f"could not open paired positive-search media for {segment_id}")
        try:
            fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
            fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
            count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
            count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps_a <= 0.0 or fps_b <= 0.0 or abs(fps_a - fps_b) > 0.01 or count_a != count_b:
                raise RuntimeError(
                    f"unaligned positive-search saved pair {segment_id}: "
                    f"A={count_a}@{fps_a}, B={count_b}@{fps_b}"
                )

            coordinate_system = _coordinate_system(segment)
            clip_relative = coordinate_system == "clip_source_relative_v1"
            timing = (
                _timing_source_relative_offsets(session_dir / "timing.jsonl")
                if clip_relative
                else _timing_offsets(session_dir / "timing.jsonl")
            )
            session_start = _required_time(segment["session_started_at"])
            review_interval = _review_interval(segment)
            selected: list[tuple[int, Any]] = []
            for frame_index in range(count_a):
                if clip_relative and frame_index not in timing:
                    raise RuntimeError(
                        f"strict source timing is missing frame {frame_index} for {segment_id}"
                    )
                offset_seconds = timing.get(frame_index, frame_index / fps_a)
                coordinate = (
                    float(offset_seconds)
                    if clip_relative
                    else session_start + timedelta(seconds=float(offset_seconds))
                )
                if review_interval[0] <= coordinate < review_interval[1]:
                    selected.append((frame_index, coordinate))
            if not selected:
                raise RuntimeError(f"no frames fall inside positive-search interval {segment_id}")

            first_frame = selected[0][0]
            cap_a.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            segment_dir = output_dir / segment_id
            segment_dir.mkdir(parents=True, exist_ok=True)
            playback_path = segment_dir / "playback.mp4"
            writer = cv2.VideoWriter(
                str(playback_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps_a,
                (1280, 392),
            )
            if not writer.isOpened():
                writer.release()
                writer = None
                raise RuntimeError(f"could not open positive-search playback writer for {segment_id}")

            expected_frame = first_frame
            pages: list[dict[str, Any]] = []
            page_tiles: list[Any] = []
            page_frames: list[int] = []
            page_coordinates: list[Any] = []
            page_motion_scores: list[float] = []
            previous_a = None
            previous_b = None

            def flush_agent_page() -> None:
                if not page_tiles:
                    return
                page_number = len(pages) + 1
                tile_height, tile_width = page_tiles[0].shape[:2]
                page_rows = math.ceil(len(page_tiles) / columns)
                sheet = np.zeros(
                    (page_rows * tile_height, columns * tile_width, 3),
                    dtype=np.uint8,
                )
                for tile_index, tile in enumerate(page_tiles):
                    row_no, column_no = divmod(tile_index, columns)
                    y = row_no * tile_height
                    x = column_no * tile_width
                    sheet[y : y + tile_height, x : x + tile_width] = tile
                page_path = segment_dir / f"page_{page_number:03d}.jpg"
                if not cv2.imwrite(str(page_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f"could not write positive-search review page: {page_path}")
                page: dict[str, Any] = {
                    "path": str(page_path),
                    "sha256": _file_sha256(page_path),
                    "first_frame": int(page_frames[0]),
                    "last_frame": int(page_frames[-1]),
                    "tiles": len(page_tiles),
                    "max_motion_score": round(max(page_motion_scores, default=0.0), 6),
                }
                if clip_relative:
                    page["first_clip_time_seconds"] = float(page_coordinates[0])
                    page["last_clip_time_seconds"] = float(page_coordinates[-1])
                pages.append(page)
                page_tiles.clear()
                page_frames.clear()
                page_coordinates.clear()
                page_motion_scores.clear()

            for frame_index, coordinate in selected:
                if frame_index != expected_frame:
                    raise RuntimeError(
                        f"non-contiguous positive-search target for {segment_id}: "
                        f"expected {expected_frame}, got {frame_index}"
                    )
                ok_a, frame_a = cap_a.read()
                ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    raise RuntimeError(f"could not decode positive-search frame {frame_index} for {segment_id}")
                expected_frame += 1
                coordinate_label = (
                    f"t={float(coordinate):.3f}s"
                    if clip_relative
                    else _iso(coordinate)
                )
                playback = np.zeros((392, 1280, 3), dtype=np.uint8)
                playback[32:, :640] = cv2.resize(frame_a, (640, 360), interpolation=cv2.INTER_AREA)
                playback[32:, 640:] = cv2.resize(frame_b, (640, 360), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    playback,
                    f"{segment_id} f={frame_index} {coordinate_label}",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.line(playback, (640, 32), (640, 391), (255, 255, 255), 4, cv2.LINE_8)
                for x, label in ((8, "A / INSIDE"), (648, "B / OUTSIDE")):
                    cv2.rectangle(playback, (x, 40), (x + 145, 68), (0, 0, 0), -1)
                    cv2.putText(
                        playback,
                        label,
                        (x + 6, 62),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                writer.write(playback)
                if render_agent_pages:
                    motion_score = max(
                        _motion_activity_score(previous_a, frame_a),
                        _motion_activity_score(previous_b, frame_b),
                    )
                    previous_a = frame_a
                    previous_b = frame_b
                    page_tiles.append(
                        cv2.resize(playback, (640, 196), interpolation=cv2.INTER_AREA)
                    )
                    page_frames.append(frame_index)
                    page_coordinates.append(coordinate)
                    page_motion_scores.append(float(motion_score))
                    if len(page_tiles) >= tiles_per_page:
                        flush_agent_page()
            if render_agent_pages:
                flush_agent_page()
                rendered_page_frames = sum(int(page.get("tiles") or 0) for page in pages)
                if rendered_page_frames != len(selected):
                    raise RuntimeError(
                        f"positive-search review page coverage mismatch for {segment_id}: "
                        f"pages={rendered_page_frames} selected={len(selected)}"
                    )
            writer.release()
            writer = None
            row = {
                **segment,
                "frames_rendered": len(selected),
                "saved_fps": fps_a,
                "playback": {
                    "path": str(playback_path.relative_to(output_dir)),
                    "sha256": _file_sha256(playback_path),
                    "frames": len(selected),
                    "fps": fps_a,
                },
            }
            if render_agent_pages:
                row["pages"] = pages
                row["agent_review"] = {
                    "page_count": len(pages),
                    "tiles_per_page": tiles_per_page,
                    "columns": columns,
                    "frame_count": len(selected),
                    "motion_score": "max per-frame localized grayscale change across A/B; navigation only",
                }
            rows.append(row)
        finally:
            if writer is not None:
                writer.release()
            cap_a.release()
            cap_b.release()

    payload = {
        "schema_version": 2 if render_agent_pages else 1,
        "purpose": "candidate-output-blind full-rate positive-crossing discovery only",
        "selection_sha256": selection_sha,
        "media_verification": verification,
        "candidate_output_opened": False,
        "authoritative_for_crossing_absence": False,
        "positive_crossing_may_be_labeled_from_visible_media": True,
        "agent_review_pages": render_agent_pages,
        "review_instruction": (
            "Review every synchronized saved pair for visible physical crossings. "
            "The full-rate playback and optional contact sheets cover the same saved pairs. "
            "A visible positive may be frozen as positive-only truth. No-crossing review "
            "does not make this media negative-capable."
        ),
        "segments": rows,
    }
    _write_json(index_path, payload)
    return {**payload, "reused": False}


def qualify_audit_visual_acquisition(
    selection_path: Path,
    media_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Close an all-unobservable audit as a frozen fault, or return reviewable."""

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen acquisition-fault artifact: {output_path}")
    scan = scan_audit_visual_observability(selection_path, media_root, fail_fast=True)
    segments = list(scan.get("segments") or [])
    failed = [
        row
        for row in segments
        if not bool((row.get("visual_observability") or {}).get("required_cameras_observable_for_absence"))
    ]
    if not failed:
        return {
            "schema_version": 1,
            "qualification": "reviewable",
            "artifact_written": False,
            "candidate_output_opened": False,
            "selection_sha256": scan["selection_sha256"],
            "summary": scan["summary"],
        }
    if len(failed) != len(segments):
        failed_ids = ", ".join(str(row.get("segment_id") or "") for row in failed)
        raise RuntimeError(
            "mixed observable/unobservable audit batch cannot be auto-qualified; "
            f"split the batch before truth/fault disposition (failed: {failed_ids})"
        )

    session_ids = [str(row.get("session_id") or "") for row in failed]
    payload = {
        "schema_version": 1,
        "evidence_class": "candidate-blind audit acquisition qualification",
        "qualification": "unscorable_acquisition_fault",
        "qualification_basis": "saved_media_visual_observability",
        "selection": {"path": str(selection_path), "sha256": scan["selection_sha256"]},
        "review": None,
        "candidate_output_opened": False,
        "candidate_performance_denominator": False,
        "session_ids": session_ids,
        "reason": "required saved camera signal was not continuously observable enough to support physical-crossing absence",
        "media_verification": scan["media_verification"],
        "visual_observability_policy": scan["visual_observability_policy"],
        "segments": failed,
        "summary": {
            "selected_session_count": len(segments),
            "acquisition_fault_session_count": len(failed),
            "scorable_session_count": 0,
            "frames_checked": int((scan.get("summary") or {}).get("frames_checked") or 0),
        },
    }
    _write_json(output_path, payload)
    return {**payload, "artifact_written": True}


def freeze_audit_acquisition_fault(
    selection_path: Path,
    review_index_path: Path | None,
    output_path: Path,
    prospective_policy_path: Path | None = None,
    media_root: Path | None = None,
) -> dict[str, Any]:
    """Freeze an objective candidate-blind audit fault instead of fake negative truth.

    This is deliberately not a truth or score artifact. It closes a prospective
    review selection only when *every* selected audit segment fails the saved-
    media visual-observability gate. Mixed good/bad batches fail closed so a
    usable session cannot disappear merely because another session in the same
    convenience batch had an acquisition problem.
    """

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen acquisition-fault artifact: {output_path}")
    if review_index_path is None:
        selection = _read_json(selection_path)
        policy = selection.get("selection_policy") or {}
        if not bool(policy.get("validation_audit_only")):
            raise RuntimeError("audit acquisition qualification requires an independent validation-audit selection")
        source_rows = list(
            (((selection.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or [])
        )
        if not source_rows:
            raise RuntimeError("audit acquisition qualification has no selected audit sessions")

        if prospective_policy_path is not None:
            prospective_policy = _read_json(prospective_policy_path)
            capture_contract = _prospective_capture_contract(prospective_policy)
            if capture_contract is not None:
                observations: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
                for row in source_rows:
                    if not isinstance(row, Mapping):
                        raise RuntimeError(
                            "capture-contract acquisition qualification has malformed session rows"
                        )
                    observation = _capture_contract_observation(row, capture_contract)
                    if observation is None:
                        raise RuntimeError(
                            "capture-contract acquisition qualification could not evaluate session duration"
                        )
                    observations.append((row, observation))
                failed_contract = [
                    (row, observation)
                    for row, observation in observations
                    if not bool(observation["compliant"])
                ]
                if failed_contract and len(failed_contract) != len(observations):
                    raise RuntimeError(
                        "mixed capture-contract audit batch cannot be auto-qualified; split the batch"
                    )
                if failed_contract:
                    selection_sha = _sha256_text(selection_path)
                    session_ids = [str(row.get("session_id") or "") for row, _ in failed_contract]
                    payload = {
                        "schema_version": 1,
                        "evidence_class": "candidate-blind audit acquisition qualification",
                        "qualification": "unscorable_acquisition_fault",
                        "qualification_basis": "completed_media_duration_contract",
                        "selection": {"path": str(selection_path), "sha256": selection_sha},
                        "prospective_policy": {
                            "path": str(prospective_policy_path),
                            "sha256": _sha256_text(prospective_policy_path),
                        },
                        "review": None,
                        "candidate_output_opened": False,
                        "candidate_performance_denominator": False,
                        "session_ids": session_ids,
                        "reason": (
                            "completed candidate-blind audit media duration falls outside the frozen "
                            "prospective capture contract, so this audit is an acquisition fault rather "
                            "than ordinary reviewable evidence"
                        ),
                        "capture_contract": dict(capture_contract),
                        "segments": [
                            {
                                "session_id": str(row.get("session_id") or ""),
                                **observation,
                            }
                            for row, observation in failed_contract
                        ],
                        "summary": {
                            "selected_session_count": len(source_rows),
                            "acquisition_fault_session_count": len(failed_contract),
                            "scorable_session_count": 0,
                        },
                    }
                    _write_json(output_path, payload)
                    return payload

        if not bool(policy.get("acquisition_qualification_only")):
            raise RuntimeError(
                "timing acquisition qualification requires an acquisition-qualification-only selection"
            )
        invalid_rows = [
            row
            for row in source_rows
            if not isinstance(row, Mapping)
            or float(row.get("target_fps") or 0.0) < MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS
            or bool(row.get("source_timing_continuous"))
        ]
        if invalid_rows:
            raise RuntimeError(
                "timing acquisition qualification requires every selected audit session to fail the frozen source-continuity gate"
            )
        selection_sha = _sha256_text(selection_path)
        session_ids = [str(row.get("session_id") or "") for row in source_rows]
        payload = {
            "schema_version": 1,
            "evidence_class": "candidate-blind audit acquisition qualification",
            "qualification": "unscorable_acquisition_fault",
            "qualification_basis": "source_timing_discontinuity",
            "selection": {"path": str(selection_path), "sha256": selection_sha},
            "review": None,
            "candidate_output_opened": False,
            "candidate_performance_denominator": False,
            "session_ids": session_ids,
            "reason": "saved source timing exceeded the frozen continuity limit, so absence and recall denominator claims are not valid for this audit",
            "segments": [
                {
                    "session_id": str(row.get("session_id") or ""),
                    "target_fps": float(row.get("target_fps") or 0.0),
                    "source_timing_continuous": bool(row.get("source_timing_continuous")),
                    "max_source_gap_ms": float(row.get("max_source_gap_ms") or 0.0),
                    "source_gap_limit_ms": float(row.get("source_gap_limit_ms") or 0.0),
                }
                for row in source_rows
            ],
            "summary": {
                "selected_session_count": len(source_rows),
                "acquisition_fault_session_count": len(source_rows),
                "scorable_session_count": 0,
            },
        }
        _write_json(output_path, payload)
        return payload

    evidence = _verify_exhaustive_review_evidence(
        selection_path,
        review_index_path,
        media_root=media_root,
        require_validation_audit=True,
    )
    if not bool(evidence.get("visual_observability_complete")):
        raise RuntimeError(
            "audit acquisition fault requires an every-frame visual-observability ledger; regenerate the review packet"
        )
    segments = list(evidence.get("segments") or [])
    failed_segments = [
        row
        for row in segments
        if not bool(
            (row.get("visual_observability") or {}).get(
                "required_cameras_observable_for_absence"
            )
        )
    ]
    if not failed_segments:
        raise RuntimeError("review media is visually observable; no acquisition fault can be frozen")
    if len(failed_segments) != len(segments):
        failed_ids = ", ".join(str(row.get("segment_id")) for row in failed_segments)
        raise RuntimeError(
            "mixed observable/unobservable audit batch cannot be closed as one acquisition fault; "
            f"split the batch before truth/fault disposition (failed: {failed_ids})"
        )

    selection_sha = _sha256_text(selection_path)
    session_ids = [str(row.get("session_id") or "") for row in failed_segments]
    payload = {
        "schema_version": 1,
        "evidence_class": "candidate-blind audit acquisition qualification",
        "qualification": "unscorable_acquisition_fault",
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "review": {
            "path": str(review_index_path),
            "sha256": _sha256_text(review_index_path),
        },
        "candidate_output_opened": False,
        "candidate_performance_denominator": False,
        "session_ids": session_ids,
        "reason": "required saved camera signal was not continuously observable enough to support physical-crossing absence",
        "visual_observability_policy": evidence.get("visual_observability_policy"),
        "segments": [
            {
                "segment_id": str(row.get("segment_id") or ""),
                "session_id": str(row.get("session_id") or ""),
                "visual_observability": row.get("visual_observability"),
            }
            for row in failed_segments
        ],
        "summary": {
            "selected_session_count": len(segments),
            "acquisition_fault_session_count": len(failed_segments),
            "scorable_session_count": 0,
        },
    }
    _write_json(output_path, payload)
    return payload


def freeze_truth(selection_path: Path, annotations_path: Path, output_path: Path) -> dict[str, Any]:
    selection_sha = _sha256_text(selection_path)
    selection = _read_json(selection_path)
    policy = selection.get("selection_policy") or {}
    if bool(policy.get("preservation_only")):
        raise RuntimeError("preservation-only media artifact cannot be used as truth; freeze an explicit review selection first")
    positive_only_acquisition = bool(policy.get("acquisition_qualification_only"))
    if positive_only_acquisition and not bool(policy.get("positive_discovery_allowed")):
        raise RuntimeError("acquisition-qualification-only media artifact cannot be used as truth")
    annotations = _read_json(annotations_path)
    if str(annotations.get("selection_sha256") or "") != selection_sha:
        raise RuntimeError("annotations are bound to a different frozen selection")
    if not bool(annotations.get("review_complete")):
        raise RuntimeError("annotations must set review_complete=true before truth freeze")

    canonical_rows = consolidated_review_segments(selection)
    canonical = {row["segment_id"]: row for row in canonical_rows}
    reviewed_segments: list[dict[str, Any]] = []
    crossings: list[dict[str, Any]] = []
    truth_ids: set[str] = set()
    for row in annotations.get("segments") or []:
        if not bool(row.get("reviewed")):
            continue
        segment_id = str(row.get("segment_id") or "")
        expected = canonical.get(segment_id)
        if expected is None:
            raise RuntimeError(f"unknown review segment {segment_id!r}")
        if str(row.get("session_id")) != expected["session_id"]:
            raise RuntimeError(f"session changed for {segment_id}")
        if _coordinate_system(expected) == "clip_source_relative_v1":
            if str(row.get("review_clock_window")) != expected["review_clock_window"]:
                raise RuntimeError(f"review clock interval changed for {segment_id}")
        elif str(row.get("review_window_utc")) != expected["review_window_utc"]:
            raise RuntimeError(f"review interval changed for {segment_id}")
        if row.get("clip_window_seconds") != expected.get("clip_window_seconds"):
            raise RuntimeError(f"clip review interval changed for {segment_id}")
        coordinate_system = _coordinate_system(expected)
        segment_interval = _review_interval(expected)
        segment_crossing_ids: list[str] = []
        for crossing in row.get("crossings") or []:
            truth_id = str(crossing.get("truth_id") or "").strip()
            if not truth_id or truth_id in truth_ids:
                raise RuntimeError(f"missing or duplicate truth_id in {segment_id}")
            direction = str(crossing.get("direction") or "").strip().casefold()
            if direction not in {"entry", "exit"}:
                raise RuntimeError(f"invalid direction for {truth_id}: {direction}")
            if coordinate_system == "clip_source_relative_v1":
                crossing_interval = _clip_interval(
                    crossing.get("clip_window_seconds"), label=f"clip_window_seconds for {truth_id}"
                )
                crossing_coordinate = {"clip_window_seconds": list(crossing_interval)}
            else:
                time_window = str(crossing.get("time_window_utc") or "")
                crossing_interval = _interval(time_window)
                crossing_coordinate = {"time_window_utc": time_window}
            if not _within(crossing_interval, segment_interval):
                raise RuntimeError(f"crossing {truth_id} lies outside reviewed segment {segment_id}")
            truth_ids.add(truth_id)
            segment_crossing_ids.append(truth_id)
            crossings.append(
                {
                    "truth_id": truth_id,
                    "segment_id": segment_id,
                    "session_id": expected["session_id"],
                    "coordinate_system": coordinate_system,
                    "direction": direction,
                    **crossing_coordinate,
                    "actor": crossing.get("actor"),
                    "appearance": crossing.get("appearance"),
                    "review_note": crossing.get("review_note", ""),
                }
            )
        review_mode = str(row.get("review_mode") or "sampled").casefold()
        if review_mode not in {"sampled", "every_saved_frame"}:
            raise RuntimeError(f"invalid review_mode for {segment_id}: {review_mode!r}")
        reviewed_segments.append(
            {
                **expected,
                "crossing_truth_ids": segment_crossing_ids,
                "review_note": row.get("review_note", ""),
                "review_mode": review_mode,
                "visual_observability_for_absence": row.get(
                    "visual_observability_for_absence"
                ),
                "saved_media_supports_exhaustive_physical_truth": _saved_media_supports_exhaustive_physical_truth(expected),
                "exhaustive_for_physical_crossings": _exhaustive_for_physical_crossings(
                    {
                        **expected,
                        "review_mode": review_mode,
                        "visual_observability_for_absence": row.get(
                            "visual_observability_for_absence"
                        ),
                    }
                ),
            }
        )

    if not reviewed_segments:
        raise RuntimeError("truth freeze requires at least one reviewed segment")
    if positive_only_acquisition and not crossings:
        raise RuntimeError(
            "positive-discovery acquisition selection cannot freeze zero-crossing truth; "
            "close it as an acquisition fault after positive search instead"
        )

    def _truth_sort_key(item: Mapping[str, Any]) -> tuple[str, float, str]:
        return (
            str(item["session_id"]),
            _interval_midpoint(_crossing_interval(item, _coordinate_system(item))),
            str(item["truth_id"]),
        )

    truth = {
        "schema_version": 1,
        "truth_id": output_path.stem,
        "evidence_class": "pilot automatic-recorder installed-camera truth",
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "annotations": {"path": str(annotations_path), "sha256": _sha256_text(annotations_path)},
        "truth_frozen_before_live_output_review": True,
        "reviewed_segments": reviewed_segments,
        "crossings": sorted(crossings, key=_truth_sort_key),
        "summary": {
            "reviewed_segments": len(reviewed_segments),
            "exhaustive_reviewed_segments": sum(
                bool(item["exhaustive_for_physical_crossings"]) for item in reviewed_segments
            ),
            "nonexhaustive_reviewed_segments": sum(
                not bool(item["exhaustive_for_physical_crossings"]) for item in reviewed_segments
            ),
            "truth_crossings": len(crossings),
            "entries": sum(item["direction"] == "entry" for item in crossings),
            "exits": sum(item["direction"] == "exit" for item in crossings),
        },
        "claims": {
            "formal_certification_supported": False,
            "pilot_release_evidence_supported": bool(crossings) or any(
                bool(item["exhaustive_for_physical_crossings"]) for item in reviewed_segments
            ),
            "all_reviewed_segments_exhaustive_for_physical_crossings": all(
                bool(item["exhaustive_for_physical_crossings"]) for item in reviewed_segments
            ),
            "population_representativeness_requires_selection_review": True,
        },
    }
    if isinstance(annotations.get("review_evidence"), Mapping):
        truth["review_evidence"] = dict(annotations["review_evidence"])
    if isinstance(annotations.get("prior_truth_evidence"), list):
        truth["prior_truth_evidence"] = list(annotations["prior_truth_evidence"])
    _write_json(output_path, truth)
    return truth


def freeze_confirmed_positive_truth(
    selection_path: Path,
    annotations_path: Path,
    output_path: Path,
    *,
    session_id: str,
    crossings: Sequence[tuple[str, float, float]],
    confirm_visible_crossing: bool,
    review_note: str = "candidate-blind visible physical crossing confirmed",
    review_evidence_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze sampled positive truth without manual annotation-path editing.

    This is deliberately a positive-only convenience path. It may record one or
    more visually confirmed physical crossings from camera-only review, but it
    never marks a segment exhaustive and therefore can never establish crossing
    absence. The selection and annotations remain normal hash-bound truth
    artifacts; this helper only removes error-prone JSON bookkeeping.
    """

    if not confirm_visible_crossing:
        raise RuntimeError(
            "refusing positive truth without --confirm-visible-crossing"
        )
    if not crossings:
        raise RuntimeError("confirmed positive truth requires at least one crossing")
    normalized_session_id = str(session_id or "").strip()
    if not normalized_session_id:
        raise RuntimeError("confirmed positive truth requires --session-id")

    normalized_crossings: list[tuple[str, float, float]] = []
    for direction, start, end in crossings:
        normalized_direction = str(direction).strip().casefold()
        if normalized_direction not in {"entry", "exit"}:
            raise RuntimeError(f"invalid confirmed crossing direction: {direction!r}")
        start_value = float(start)
        end_value = float(end)
        if not math.isfinite(start_value) or not math.isfinite(end_value):
            raise RuntimeError("confirmed crossing window must be finite")
        if end_value <= start_value:
            raise RuntimeError(
                f"confirmed crossing window must have positive duration: {start_value}:{end_value}"
            )
        normalized_crossings.append(
            (normalized_direction, start_value, end_value)
        )

    selection = _read_json(selection_path)
    selection_sha = _sha256_text(selection_path)
    policy = selection.get("selection_policy") or {}
    if bool(policy.get("preservation_only")):
        raise RuntimeError("preservation-only selection cannot freeze positive truth")
    if not bool(policy.get("validation_audit_only")):
        raise RuntimeError("confirmed prospective positive truth requires a validation-audit selection")

    review_evidence: dict[str, Any] | None = None
    if review_evidence_path is not None:
        review_packet = _read_json(review_evidence_path)
        if str((review_packet.get("selection") or {}).get("sha256") or "") != selection_sha:
            raise RuntimeError(
                "positive review evidence is bound to a different frozen selection"
            )
        if review_packet.get("candidate_output_opened") is not False:
            raise RuntimeError(
                "positive review evidence must explicitly prove candidate output stayed unopened"
            )
        if review_packet.get("authoritative_for_crossing_absence") is not False:
            raise RuntimeError(
                "positive review evidence must be navigation-only and non-authoritative for absence"
            )
        if review_packet.get("changes_prospective_selection_state") is not False:
            raise RuntimeError(
                "positive review evidence must not change prospective cohort selection state"
            )
        if review_packet.get("positive_crossing_may_be_labeled_from_visible_media") is not True:
            raise RuntimeError(
                "positive review evidence does not permit visible positive-crossing labeling"
            )

        matching_sessions = [
            row
            for row in review_packet.get("sessions") or []
            if isinstance(row, Mapping)
            and str(row.get("session_id") or "") == normalized_session_id
        ]
        if len(matching_sessions) != 1:
            raise RuntimeError(
                "positive review evidence must contain exactly one matching reviewed session"
            )
        candidates = [
            row
            for row in matching_sessions[0].get("candidates") or []
            if isinstance(row, Mapping)
        ]
        matched_candidate_ids: set[str] = set()
        for _direction, start, end in normalized_crossings:
            matching_candidates: list[Mapping[str, Any]] = []
            for candidate in candidates:
                window = candidate.get("window_seconds")
                if not isinstance(window, Sequence) or len(window) != 2:
                    continue
                candidate_start = float(window[0])
                candidate_end = float(window[1])
                if start >= candidate_start and end <= candidate_end:
                    matching_candidates.append(candidate)
            if not matching_candidates:
                raise RuntimeError(
                    f"confirmed crossing {_direction}:{start}:{end} is outside every "
                    "candidate-blind positive review window"
                )
            for candidate in matching_candidates:
                candidate_id = str(candidate.get("candidate_id") or "")
                if candidate_id:
                    matched_candidate_ids.add(candidate_id)
                sheet = candidate.get("review_sheet") or {}
                sheet_path = Path(str(sheet.get("path") or ""))
                expected_sheet_sha = str(sheet.get("sha256") or "").lower()
                if (
                    not sheet_path.is_file()
                    or not expected_sheet_sha
                    or _file_sha256(sheet_path) != expected_sheet_sha
                ):
                    raise RuntimeError(
                        "positive review evidence sheet is missing or changed: "
                        + str(sheet_path)
                    )
        review_evidence = {
            "evidence_class": "candidate-blind positive-review navigation",
            "path": str(review_evidence_path),
            "sha256": _sha256_text(review_evidence_path),
            "selection_sha256": selection_sha,
            "session_id": normalized_session_id,
            "candidate_ids": sorted(matched_candidate_ids),
            "candidate_output_opened": False,
            "activity_used_for_review_priority": True,
            "activity_used_for_cohort_inclusion": False,
            "changes_prospective_selection_state": False,
            "authoritative_for_crossing_absence": False,
            "visible_camera_pixels_required_for_truth": True,
            "locator_purpose": str(review_packet.get("purpose") or ""),
        }

    segments = consolidated_review_segments(selection)
    session_segments = [
        row for row in segments if str(row.get("session_id") or "") == normalized_session_id
    ]
    if not session_segments:
        raise RuntimeError(
            f"session {normalized_session_id} is not present in the frozen selection"
        )

    desired_by_segment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for direction, start, end in normalized_crossings:
        matches: list[Mapping[str, Any]] = []
        for segment in session_segments:
            if _coordinate_system(segment) != "clip_source_relative_v1":
                continue
            if _within((start, end), _review_interval(segment)):
                matches.append(segment)
        if len(matches) != 1:
            raise RuntimeError(
                f"confirmed crossing {direction}:{start}:{end} must lie inside exactly one clip-relative review segment"
            )
        segment = matches[0]
        truth_id = (
            f"{normalized_session_id}_{direction}_"
            f"{int(round(start * 1000.0)):09d}_{int(round(end * 1000.0)):09d}"
        )
        desired_by_segment[str(segment["segment_id"])].append(
            {
                "truth_id": truth_id,
                "direction": direction,
                "clip_window_seconds": [start, end],
                "review_note": review_note,
            }
        )

    if annotations_path.exists():
        annotations = _read_json(annotations_path)
        if str(annotations.get("selection_sha256") or "") != selection_sha:
            raise RuntimeError("existing positive annotations are bound to a different selection")
    else:
        annotations = build_truth_template(selection_path, annotations_path)
    if review_evidence is not None:
        existing_review_evidence = annotations.get("review_evidence")
        if (
            isinstance(existing_review_evidence, Mapping)
            and dict(existing_review_evidence) != review_evidence
        ):
            raise RuntimeError(
                "existing positive annotations contain different review evidence"
            )
        annotations["review_evidence"] = review_evidence

    desired_ids = {
        crossing["truth_id"]
        for rows in desired_by_segment.values()
        for crossing in rows
    }
    if output_path.exists():
        existing = _read_json(output_path)
        if str((existing.get("selection") or {}).get("sha256") or "") != selection_sha:
            raise RuntimeError(f"existing positive truth is bound to another selection: {output_path}")
        existing_ids = {
            str(row.get("truth_id") or "")
            for row in existing.get("crossings") or []
            if row.get("truth_id")
        }
        if existing_ids != desired_ids:
            raise RuntimeError(
                f"existing positive truth contains different crossings: {output_path}"
            )
        annotations_ref = existing.get("annotations") or {}
        if str(annotations_ref.get("sha256") or "") != _sha256_text(annotations_path):
            raise RuntimeError(
                f"existing positive truth annotations changed after freeze: {annotations_path}"
            )
        if review_evidence is not None and existing.get("review_evidence") != review_evidence:
            raise RuntimeError(
                "existing positive truth contains different review evidence"
            )
        return {**existing, "reused": True}

    existing_ids = {
        str(crossing.get("truth_id") or "")
        for row in annotations.get("segments") or []
        for crossing in row.get("crossings") or []
        if crossing.get("truth_id")
    }
    if existing_ids and existing_ids != desired_ids:
        raise RuntimeError(
            "existing positive annotations contain different crossings; refusing to rewrite reviewer truth"
        )

    reviewed_any = False
    for row in annotations.get("segments") or []:
        segment_id = str(row.get("segment_id") or "")
        desired = desired_by_segment.get(segment_id)
        if not desired:
            continue
        reviewed_any = True
        row["reviewed"] = True
        row["review_mode"] = "sampled"
        row["review_note"] = review_note
        row["crossings"] = desired
    if not reviewed_any:
        raise RuntimeError("confirmed crossings did not resolve to an annotation segment")
    annotations["review_complete"] = True
    _write_json(annotations_path, annotations)

    truth = freeze_truth(selection_path, annotations_path, output_path)
    return {**truth, "reused": False}


def _timing_offsets(path: Path) -> dict[int, float]:
    result: dict[int, float] = {}
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8") as handle:
        for order, raw in enumerate(handle):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            index = int(row.get("sample_index", row.get("video_index", order)))
            if row.get("observed_wall_offset_ms") is not None:
                result[index] = float(row["observed_wall_offset_ms"]) / 1000.0
            elif row.get("encoded_at_seconds") is not None:
                result[index] = float(row["encoded_at_seconds"])
    return result


def _timing_source_relative_offsets(path: Path) -> dict[int, float]:
    result: dict[int, float] = {}
    source_origin_ms: float | None = None
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8") as handle:
        for order, raw in enumerate(handle):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            index = int(row.get("sample_index", row.get("video_index", order)))
            if row.get("pair_source_offset_ms") is None:
                continue
            source_offset_ms = float(row["pair_source_offset_ms"])
            if source_origin_ms is None:
                source_origin_ms = source_offset_ms
            result[index] = (source_offset_ms - source_origin_ms) / 1000.0
    return result


def _session_live_events(
    session_dir: Path, *, require_wall_clock: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = _read_json(session_dir / "manifest.json")
    timing_path = session_dir / "timing.jsonl"
    started_at = _required_time(manifest["started_at"])
    fps = float(manifest.get("target_fps") or 0.0)
    timing = _timing_offsets(timing_path)
    source_relative_timing = _timing_source_relative_offsets(timing_path)
    latest: dict[str, dict[str, Any]] = {}
    offsets: list[float] = []
    clip_interval_observations: dict[str, list[tuple[float, float]]] = defaultdict(list)
    candidate_ids: set[str] = set()
    run_ids: set[str] = set()
    sample_count = 0
    samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
    if not samples_name or Path(samples_name).name != samples_name:
        raise RuntimeError(f"unsafe samples_file in {session_dir / 'manifest.json'}")
    samples_path = session_dir / samples_name
    with open_jsonl_text(samples_path) as handle:
        for order, raw in enumerate(handle):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sample_count += 1
            sample_index = int(row.get("sample_index", order))
            captured_ns = [
                int(camera["captured_at_ns"])
                for camera in (row.get("A"), row.get("B"))
                if isinstance(camera, Mapping) and camera.get("captured_at_ns") is not None
            ]
            if captured_ns:
                cycle_ms = max(captured_ns) / 1_000_000.0
                wall_offset = timing.get(sample_index)
                if wall_offset is None and fps > 0.0:
                    wall_offset = sample_index / fps
                if wall_offset is not None:
                    offsets.append((started_at.timestamp() + wall_offset) - cycle_ms / 1000.0)
            passage = ((row.get("tracks") or {}).get("passage") or {})
            candidate = str(passage.get("candidate_id") or "").strip()
            run_id = str(passage.get("run_id") or "").strip()
            if candidate:
                candidate_ids.add(candidate)
            if run_id:
                run_ids.add(run_id)
            for event in passage.get("events") or []:
                if not isinstance(event, Mapping):
                    continue
                event_id = str(event.get("event_id") or "").strip()
                if not event_id:
                    continue
                payload = dict(event)
                source, arrival = event.get("source"), event.get("arrival")
                if (
                    captured_ns
                    and sample_index in source_relative_timing
                    and isinstance(source, Mapping)
                    and isinstance(arrival, Mapping)
                    and source.get("timestamp_ms") is not None
                    and arrival.get("timestamp_ms") is not None
                ):
                    cycle_ms = max(captured_ns) / 1_000_000.0
                    sample_clip_seconds = source_relative_timing[sample_index]
                    source_clip = sample_clip_seconds + (
                        float(source["timestamp_ms"]) - cycle_ms
                    ) / 1000.0
                    arrival_clip = sample_clip_seconds + (
                        float(arrival["timestamp_ms"]) - cycle_ms
                    ) / 1000.0
                    low_clip, high_clip = sorted((source_clip, arrival_clip))
                    payload["source_clip_seconds"] = round(source_clip, 6)
                    payload["arrival_clip_seconds"] = round(arrival_clip, 6)
                    payload["clip_interval_seconds"] = [round(low_clip, 6), round(high_clip, 6)]
                    clip_interval_observations[event_id].append((low_clip, high_clip))
                previous = latest.get(event_id)
                if previous is None or int(event.get("revision") or 1) >= int(previous.get("revision") or 1):
                    latest[event_id] = payload
    if require_wall_clock and not offsets:
        raise RuntimeError(f"could not map monotonic time to wall time for {session_dir.name}")
    wall_minus_monotonic = float(median(offsets)) if offsets else None
    span_ms = (max(offsets) - min(offsets)) * 1000.0 if offsets else None
    clip_mapping_span_ms = 0.0
    for observations in clip_interval_observations.values():
        if len(observations) < 2:
            continue
        source_values = [row[0] for row in observations]
        arrival_values = [row[1] for row in observations]
        clip_mapping_span_ms = max(
            clip_mapping_span_ms,
            (max(source_values) - min(source_values)) * 1000.0,
            (max(arrival_values) - min(arrival_values)) * 1000.0,
        )
    confirmed: list[dict[str, Any]] = []
    for event in latest.values():
        if str(event.get("status") or "").casefold() != "confirmed":
            continue
        payload = dict(event)
        source, arrival = event.get("source"), event.get("arrival")
        if wall_minus_monotonic is not None and isinstance(source, Mapping) and isinstance(arrival, Mapping):
            source_wall = datetime.fromtimestamp(
                float(source["timestamp_ms"]) / 1000.0 + wall_minus_monotonic, tz=timezone.utc
            )
            arrival_wall = datetime.fromtimestamp(
                float(arrival["timestamp_ms"]) / 1000.0 + wall_minus_monotonic, tz=timezone.utc
            )
            low, high = sorted((source_wall, arrival_wall))
            payload["wall_interval_utc"] = [_iso(low), _iso(high)]
        confirmed.append(payload)
    confirmed.sort(
        key=lambda item: (
            (item.get("clip_interval_seconds") or [math.inf])[0],
            (item.get("wall_interval_utc") or [""])[0],
            str(item.get("event_id")),
        )
    )
    recording_metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
    return confirmed, {
        "session_id": session_dir.name,
        "sample_count": sample_count,
        "candidate_ids": sorted(candidate_ids),
        "run_ids": sorted(run_ids),
        "clock_mapping_span_ms": span_ms,
        "clip_clock_mapping_span_ms": round(clip_mapping_span_ms, 6),
        "wall_minus_monotonic_seconds": wall_minus_monotonic,
        "confirmed_event_count": len(confirmed),
        "writer_drops": int(manifest.get("dropped_pairs") or manifest.get("writer_drops") or 0),
        "automatic_recording": bool(recording_metadata.get("automatic")),
        "retention_class": recording_metadata.get("retention_class"),
        "trigger_reasons": sorted(str(item) for item in (recording_metadata.get("trigger_reasons") or ())),
        "event_group_id": recording_metadata.get("event_group_id"),
        "linked_event_count": len(recording_metadata.get("linked_event_ids") or ()),
    }


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    radius = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return max(0.0, center - radius), min(1.0, center + radius)


def acceptance_error_budget(
    truth_crossings: int,
    acceptance: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe the integer error budget implied by frozen acceptance gates.

    This is candidate-blind arithmetic only. It does not inspect detector output,
    change the truth stopping rule, or authorize extending a closed cohort. The
    false-positive budget is deliberately the *best case* assuming every truth
    crossing is detected, because any recall miss can only make the precision
    budget tighter.
    """

    total = int(truth_crossings)
    if total < 0:
        raise ValueError("truth_crossings must be non-negative")
    minimum_truth = int(acceptance.get("minimum_truth_crossings") or 0)
    minimum_recall = float(acceptance.get("minimum_recall") or 0.0)
    minimum_recall_lower95 = float(
        acceptance.get("minimum_recall_wilson_lower95") or 0.0
    )
    minimum_precision = float(acceptance.get("minimum_precision") or 0.0)
    if not 0.0 <= minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be between 0 and 1")
    if not 0.0 <= minimum_recall_lower95 <= 1.0:
        raise ValueError("minimum_recall_wilson_lower95 must be between 0 and 1")
    if not 0.0 <= minimum_precision <= 1.0:
        raise ValueError("minimum_precision must be between 0 and 1")

    required_true_positive: int | None = None
    if total > 0:
        for true_positive in range(total + 1):
            point_recall = true_positive / total
            recall_lower95 = _wilson(true_positive, total)[0]
            if (
                point_recall >= minimum_recall
                and recall_lower95 >= minimum_recall_lower95
            ):
                required_true_positive = true_positive
                break

    maximum_false_negative = (
        total - required_true_positive
        if required_true_positive is not None and total >= minimum_truth
        else None
    )

    best_case_maximum_false_positive: int | None = None
    if total > 0 and total >= minimum_truth:
        if minimum_precision <= 0.0:
            best_case_maximum_false_positive = None
        else:
            false_positive = 0
            while total / (total + false_positive + 1) >= minimum_precision:
                false_positive += 1
            best_case_maximum_false_positive = false_positive

    maximum_wrong_person = int(acceptance.get("maximum_wrong_person_events") or 0)
    maximum_wrong_direction = int(
        acceptance.get("maximum_wrong_direction_events") or 0
    )
    maximum_unclassified = int(acceptance.get("maximum_unclassified_events") or 0)
    denominator_gate_met = total >= minimum_truth
    recall_gate_feasible = required_true_positive is not None
    zero_error_required = bool(
        denominator_gate_met
        and recall_gate_feasible
        and maximum_false_negative == 0
        and best_case_maximum_false_positive == 0
        and maximum_wrong_person == 0
        and maximum_wrong_direction == 0
        and maximum_unclassified == 0
    )

    return {
        "truth_crossings": total,
        "minimum_truth_crossings": minimum_truth,
        "denominator_gate_met": denominator_gate_met,
        "minimum_recall": minimum_recall,
        "minimum_recall_wilson_lower95": minimum_recall_lower95,
        "required_true_positive_for_recall_gates": required_true_positive,
        "maximum_false_negative": maximum_false_negative,
        "recall_gate_feasible": recall_gate_feasible,
        "minimum_precision": minimum_precision,
        "best_case_maximum_false_positive": best_case_maximum_false_positive,
        "best_case_precision_assumption": "all truth crossings detected",
        "maximum_wrong_person_events": maximum_wrong_person,
        "maximum_wrong_direction_events": maximum_wrong_direction,
        "maximum_unclassified_events": maximum_unclassified,
        "zero_error_result_required": zero_error_required,
        "candidate_output_consulted": False,
        "changes_frozen_stopping_rule": False,
    }


def _parse_schedule_local_window(value: str) -> tuple[float, float]:
    match = re.fullmatch(r"(\d{2}):(\d{2})-(\d{2}):(\d{2})", str(value).strip())
    if match is None:
        raise ValueError(f"invalid local-time window {value!r}; expected HH:MM-HH:MM")
    sh, sm, eh, em = (int(part) for part in match.groups())
    if sh > 23 or sm > 59 or eh > 24 or em > 59 or (eh == 24 and em != 0):
        raise ValueError(f"invalid local-time window {value!r}; expected HH:MM-HH:MM")
    start = float(sh * 3600 + sm * 60)
    end = float(eh * 3600 + em * 60)
    if end <= start:
        raise ValueError(f"local-time window must end after it starts: {value!r}")
    return start, end


def audit_schedule_projection(
    *,
    observed_at_utc: str,
    next_deadline_seconds: float,
    interval_seconds: float,
    duration_seconds: float,
    jitter_seconds: float,
    local_utc_offset_minutes: int,
    iso_weekdays: Sequence[int],
    local_time_windows: Sequence[str],
    max_deadlines: int = 200_000,
) -> dict[str, Any]:
    """Project the next clock-eligible audit without touching recording content.

    The projection is exact only for the frozen zero-jitter schedule and while the
    recorder stays on the same persisted monotonic phase. A reboot intentionally
    resets that phase, so this is an operational preflight rather than evidence or
    an acceptance gate.
    """

    try:
        observed = datetime.fromisoformat(str(observed_at_utc).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("observed_at_utc must be ISO-8601") from exc
    if observed.tzinfo is None:
        raise ValueError("observed_at_utc must include a timezone")
    observed = observed.astimezone(timezone.utc)
    delay = float(next_deadline_seconds)
    interval = float(interval_seconds)
    duration = float(duration_seconds)
    jitter = float(jitter_seconds)
    if not math.isfinite(delay) or delay < 0.0:
        raise ValueError("next_deadline_seconds must be finite and non-negative")
    if not math.isfinite(interval) or interval <= 0.0:
        raise ValueError("interval_seconds must be finite and positive")
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_seconds must be finite and positive")
    if jitter != 0.0:
        raise ValueError("exact audit schedule projection requires zero jitter")
    offset_minutes = int(local_utc_offset_minutes)
    if offset_minutes < -720 or offset_minutes > 840:
        raise ValueError("local UTC offset must be between -720 and +840 minutes")
    weekdays = tuple(sorted({int(value) for value in iso_weekdays}))
    if any(value < 1 or value > 7 for value in weekdays):
        raise ValueError("ISO weekdays must be in 1..7")
    windows = tuple(_parse_schedule_local_window(value) for value in local_time_windows)
    if not weekdays and not windows:
        weekdays = tuple(range(1, 8))
        windows = ((0.0, 24.0 * 3600.0),)
    elif not weekdays:
        weekdays = tuple(range(1, 8))
    elif not windows:
        windows = ((0.0, 24.0 * 3600.0),)
    if any(end - start < duration for start, end in windows):
        raise ValueError("local-time window is shorter than audit duration")

    local_tz = timezone(timedelta(minutes=offset_minutes))
    candidate = observed + timedelta(seconds=delay)
    skipped = 0
    for _ in range(max_deadlines):
        local = candidate.astimezone(local_tz)
        start_seconds = (
            local.hour * 3600
            + local.minute * 60
            + local.second
            + local.microsecond / 1_000_000.0
        )
        finish_seconds = start_seconds + duration
        if local.isoweekday() in weekdays and any(
            start <= start_seconds and finish_seconds <= end for start, end in windows
        ):
            finish = candidate + timedelta(seconds=duration)
            return {
                "schema_version": 1,
                "purpose": "read-only projection of the next predeclared in-scope validation-audit deadline",
                "state": "scheduled",
                "exact_under_current_phase": True,
                "candidate_output_consulted": False,
                "changes_frozen_schedule": False,
                "observed_at_utc": observed.isoformat(),
                "next_raw_deadline_seconds_from_observation": delay,
                "skipped_out_of_scope_deadline_count": skipped,
                "projected_start_utc": candidate.astimezone(timezone.utc).isoformat(),
                "projected_end_utc": finish.astimezone(timezone.utc).isoformat(),
                "projected_start_local": local.isoformat(),
                "projected_end_local": finish.astimezone(local_tz).isoformat(),
                "seconds_from_observation_to_start": round((candidate - observed).total_seconds(), 6),
                "seconds_until_start_at_snapshot": round((candidate - observed).total_seconds(), 3),
                "phase_assumption": "recorder remains on the same persisted schedule phase; reboot or policy change requires recomputation",
            }
        candidate += timedelta(seconds=interval)
        skipped += 1
    raise RuntimeError("no in-scope audit deadline found within projection horizon")


def recall_evidence_target(lower95: float) -> dict[str, Any]:
    """Return the smallest perfect-detection denominator reaching a Wilson lower bound.

    This is a planning aid, not a stopping rule. It answers a counterfactual:
    if every independently observed crossing were detected, how many positives
    would be required for the two-sided 95% Wilson lower bound to reach the
    requested value?
    """

    target = float(lower95)
    if not 0.0 < target < 1.0:
        raise ValueError("lower95 must be strictly between 0 and 1")
    total = 1
    while total < 1_000_000:
        lower, upper = _wilson(total, total)
        if lower >= target:
            return {
                "schema_version": 1,
                "purpose": "planning denominator for an all-detected independent-crossing recall result",
                "requested_recall_wilson_lower95": target,
                "assumption": "all independently observed truth crossings are detected",
                "minimum_truth_crossings": total,
                "minimum_true_positive": total,
                "point_recall": 1.0,
                "recall_wilson_lower95": lower,
                "recall_wilson_upper95": upper,
                "claim": "planning aid only; does not modify the frozen prospective cohort or its stopping rule",
            }
        total += 1
    raise RuntimeError("could not find recall evidence target below one million positives")


_AUDIT_OPPORTUNITY_SINGLE_DISPOSITIONS = {
    "input_unavailable",
    "input_unknown",
    "recorder_unavailable",
    "schedule_not_durable",
    "deadline_late",
}
_AUDIT_OPPORTUNITY_OUTCOME_DISPOSITIONS = {
    "recording_started",
    "recording_start_failed",
}


def _opportunity_policy_contract(policy: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, int]]:
    if policy is None:
        return {}, {}
    runtime_contract = policy.get("runtime_contract")
    runtime_contract = runtime_contract if isinstance(runtime_contract, Mapping) else {}
    expected = runtime_contract.get("opportunity_binding")
    if not isinstance(expected, Mapping):
        # Legacy V30/V32 policies used one binding for both the live runtime
        # boundary and the recorder's narrower opportunity ledger.
        expected = runtime_contract.get("expected_binding")
    expected = dict(expected) if isinstance(expected, Mapping) else {}
    boundary = policy.get("opportunity_boundary")
    boundary = boundary if isinstance(boundary, Mapping) else {}
    baseline: dict[str, int] = {}
    for key in (
        "opportunity_count",
        "input_usable_count",
        "input_unavailable_count",
        "input_unknown_count",
        "operational_missed_count",
        "missed_count",
        "ledger_row_count",
    ):
        try:
            baseline[key] = max(0, int(boundary.get(key) or 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"prospective opportunity boundary has invalid {key}") from exc
    return expected, baseline


def freeze_anonymous_pilot_prospective_policy(
    predecessor_closure_path: Path,
    opportunity_snapshot_path: Path,
    runtime_snapshot_path: Path,
    production_config_path: Path,
    output_path: Path,
    *,
    policy_id: str,
    duration_seconds: float,
    interval_seconds: float,
    jitter_seconds: float,
    output_width: int,
    output_height: int,
    minimum_recovery_gap_seconds: float = 30.0,
    minimum_reviewed_truth_crossings: int = 30,
    minimum_recall: float = 0.90,
    minimum_recall_wilson_lower95: float = 0.80,
    minimum_precision: float = 0.90,
    local_utc_offset_minutes: int | None = None,
    iso_weekdays: Sequence[int] = (),
    local_time_windows: Sequence[str] = (),
) -> dict[str, Any]:
    """Freeze the current anonymous Passage pilot at a paused live boundary.

    This policy is intentionally constructed from scratch instead of cloning a
    retired V30/V32 policy. Qualification binds only the fixed Passage model,
    the recorder's live self-hash, the independent acquisition schedule, and
    the pre-capture opportunity boundary. Historical PersonViT/transfer fields
    have no meaning for the track-sequence pilot and are deliberately absent.
    """

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen prospective policy: {output_path}")
    policy_id = str(policy_id).strip()
    if not policy_id:
        raise RuntimeError("anonymous pilot prospective policy requires a non-empty policy id")

    duration = float(duration_seconds)
    interval = float(interval_seconds)
    jitter = float(jitter_seconds)
    width = int(output_width)
    height = int(output_height)
    minimum_gap = float(minimum_recovery_gap_seconds)
    truth_target = int(minimum_reviewed_truth_crossings)
    if duration <= 0.0 or interval <= duration or jitter < 0.0:
        raise RuntimeError("anonymous pilot schedule must have interval > duration > 0 and jitter >= 0")
    if minimum_gap < 0.0:
        raise RuntimeError("anonymous pilot minimum recovery gap must be non-negative")
    if interval - duration < minimum_gap:
        raise RuntimeError(
            "anonymous pilot schedule leaves insufficient recorder recovery gap: "
            f"interval-duration={interval - duration:.3f}s < {minimum_gap:.3f}s"
        )
    if width <= 0 or height <= 0:
        raise RuntimeError("anonymous pilot saved-video dimensions must both be positive")
    if truth_target <= 0:
        raise RuntimeError("anonymous pilot truth-crossing target must be positive")
    for label, value in (
        ("minimum_recall", minimum_recall),
        ("minimum_recall_wilson_lower95", minimum_recall_wilson_lower95),
        ("minimum_precision", minimum_precision),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise RuntimeError(f"{label} must be between 0 and 1")

    weekdays = tuple(sorted({int(value) for value in iso_weekdays}))
    windows = tuple(str(value).strip() for value in local_time_windows if str(value).strip())
    scoped_by_local_clock = bool(weekdays or windows)
    if scoped_by_local_clock and local_utc_offset_minutes is None:
        raise RuntimeError("anonymous pilot local-time scope requires local_utc_offset_minutes")
    if any(value < 1 or value > 7 for value in weekdays):
        raise RuntimeError("anonymous pilot ISO weekdays must be in 1..7")
    local_offset = int(local_utc_offset_minutes or 0)
    if local_offset < -720 or local_offset > 840:
        raise RuntimeError("anonymous pilot local UTC offset must be between -720 and +840 minutes")
    clock_window_re = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")
    for window in windows:
        match = clock_window_re.match(window)
        if match is None:
            raise RuntimeError(f"invalid anonymous pilot local-time window {window!r}")
        sh, sm, eh, em = (int(value) for value in match.groups())
        if sh > 23 or sm > 59 or eh > 24 or em > 59 or (eh == 24 and em != 0):
            raise RuntimeError(f"invalid anonymous pilot local-time window {window!r}")
        if eh * 60 + em <= sh * 60 + sm:
            raise RuntimeError(f"anonymous pilot local-time window must end after it starts: {window!r}")
        if (eh * 60 + em - sh * 60 - sm) * 60 < duration:
            raise RuntimeError(f"anonymous pilot local-time window is shorter than the audit: {window!r}")

    closure = _read_json(predecessor_closure_path)
    if str(closure.get("evidence_class") or "") != "prospective validation-audit collection closure":
        raise RuntimeError("anonymous pilot predecessor is not a prospective collection closure")
    collection_after = closure.get("collection_after_boundary") or {}
    if bool(collection_after.get("validation_audits_enabled")):
        raise RuntimeError("anonymous pilot predecessor closure does not leave audits paused")
    if not bool(collection_after.get("resume_requires_new_prospective_policy")):
        raise RuntimeError("anonymous pilot predecessor closure does not require a successor policy")
    if bool(closure.get("candidate_output_opened_for_closure")) or bool(
        closure.get("candidate_performance_used_for_closure")
    ):
        raise RuntimeError("anonymous pilot predecessor closure did not preserve the candidate-blind boundary")
    cohort_boundary = closure.get("cohort_boundary") or {}
    last_session_id = str(
        cohort_boundary.get("last_included_session_id")
        or cohort_boundary.get("effective_upper_boundary_session_id")
        or ""
    )
    if _session_started_at_from_id(last_session_id) is None:
        raise RuntimeError("anonymous pilot predecessor closure has no valid final session boundary")
    retired_policy = closure.get("prospective_policy") or {}
    retired_policy_sha = str(retired_policy.get("sha256") or "").lower()
    if len(retired_policy_sha) != 64:
        raise RuntimeError("anonymous pilot predecessor closure has no valid retired policy SHA")

    config = _read_json(production_config_path)
    passage_config = config.get("passage") or {}
    body_reid = config.get("body_reid") or {}
    if not bool(passage_config.get("enabled")):
        raise RuntimeError("anonymous pilot prospective policy requires production Passage enabled")
    if str(passage_config.get("mode") or "").strip().lower() != "pilot":
        raise RuntimeError("anonymous pilot prospective policy requires passage.mode=pilot")
    if bool(body_reid.get("enabled")):
        raise RuntimeError("anonymous pilot prospective policy requires learned Body ReID disabled")
    candidate_id = str(passage_config.get("candidate_id") or "").strip()
    raw_model_path = str(passage_config.get("model_path") or "").strip()
    if not candidate_id or not raw_model_path:
        raise RuntimeError("anonymous pilot production config is missing candidate_id or model_path")
    candidate_path = Path(raw_model_path)
    if not candidate_path.is_absolute():
        candidate_path = production_config_path.parent / candidate_path
    if not candidate_path.is_file():
        raise RuntimeError(f"anonymous pilot checkpoint is missing: {candidate_path}")
    candidate_sha = _sha256_text(candidate_path)

    runtime = _read_json(runtime_snapshot_path)
    if str(runtime.get("record_type") or "") != "passage_runtime_boundary":
        raise RuntimeError("anonymous pilot runtime snapshot has unexpected record type")
    passage_runtime = runtime.get("passage") or {}
    if str((runtime.get("engine") or {}).get("state") or "") != "running":
        raise RuntimeError("anonymous pilot runtime engine is not running")
    expected_live_binding = {
        "enabled": True,
        "mode": "pilot",
        "candidate_id": candidate_id,
        "model_sha256": candidate_sha,
    }
    for key, expected in expected_live_binding.items():
        if passage_runtime.get(key) != expected:
            raise RuntimeError(
                f"anonymous pilot live runtime {key}={passage_runtime.get(key)!r} expected {expected!r}"
            )

    snapshot = _read_json(opportunity_snapshot_path)
    if str(snapshot.get("record_type") or "") != "validation_audit_opportunity_boundary":
        raise RuntimeError("anonymous pilot policy requires an audit opportunity boundary snapshot")
    collector = snapshot.get("collector")
    persisted = snapshot.get("persisted_schedule")
    ledger = snapshot.get("ledger")
    if not isinstance(collector, Mapping) or not isinstance(persisted, Mapping) or not isinstance(ledger, Mapping):
        raise RuntimeError("anonymous pilot opportunity snapshot is incomplete")
    if bool(collector.get("validation_audit_active")) or float(collector.get("interval_seconds") or 0.0) != 0.0:
        raise RuntimeError("anonymous pilot opportunity boundary must be captured while audits are paused")
    if not bool(collector.get("schedule_persisted")):
        raise RuntimeError("anonymous pilot opportunity boundary requires a persisted recorder schedule")
    collector_sha = str(collector.get("implementation_sha256") or "").lower()
    collector_source_sha = str(collector.get("source_file_sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", collector_sha):
        raise RuntimeError("anonymous pilot live recorder did not report a valid implementation SHA")
    if not re.fullmatch(r"[0-9a-f]{64}", collector_source_sha):
        raise RuntimeError("anonymous pilot live recorder did not report a valid on-disk source SHA")
    if collector_source_sha != collector_sha:
        raise RuntimeError(
            "anonymous pilot recorder process/source SHA mismatch; restart provenance is unstable: "
            f"process={collector_sha} source={collector_source_sha}"
        )
    rows = ledger.get("rows")
    if not isinstance(rows, list) or int(ledger.get("row_count") or 0) != len(rows):
        raise RuntimeError("anonymous pilot opportunity ledger row count is inconsistent")
    ledger_sha = str(ledger.get("sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", ledger_sha):
        raise RuntimeError("anonymous pilot opportunity ledger has no valid SHA")

    counter_keys = (
        "opportunity_count",
        "input_usable_count",
        "input_unavailable_count",
        "input_unknown_count",
        "operational_missed_count",
        "missed_count",
        "reset_count",
    )
    boundary: dict[str, Any] = {"boot_id": str(collector.get("boot_id") or "")}
    if not boundary["boot_id"] or boundary["boot_id"] != str(persisted.get("boot_id") or ""):
        raise RuntimeError("anonymous pilot collector/persisted schedule boot id mismatch")
    for key in counter_keys:
        collector_value = max(0, int(collector.get(key) or 0))
        persisted_value = max(0, int(persisted.get(key) or 0))
        if collector_value != persisted_value:
            raise RuntimeError(f"anonymous pilot collector/persisted schedule {key} mismatch")
        boundary[key] = collector_value
    boundary.update(
        {
            "ledger_row_count": len(rows),
            "ledger_sha256": ledger_sha,
            "captured_while_audits_paused": True,
        }
    )

    opportunity_binding = {
        "mode": "pilot",
        "candidate_id": candidate_id,
        # The deployed recorder predates model_sha256 in its opportunity rows.
        # Keep that historical narrow schema explicit; per-session candidate
        # model SHA is verified after truth when saved runtime output is opened.
        "profile_sha256": passage_runtime.get("profile_sha256"),
    }
    population_scope: dict[str, Any]
    if scoped_by_local_clock:
        population_scope = {
            "type": "predeclared_local_clock_stratum",
            "local_utc_offset_minutes": local_offset,
            "iso_weekdays": list(weekdays),
            "local_time_windows": list(windows),
            "claim": "performance conditional on the frozen weekday/classroom operating-hours population",
            "selection_basis": "predeclared classroom schedule fixed before cohort capture",
            "motion_or_activity_used_for_scope": False,
            "candidate_output_used_for_scope": False,
        }
    else:
        population_scope = {
            "type": "all_clock",
            "claim": "performance across every independently scheduled audit opportunity",
            "motion_or_activity_used_for_scope": False,
            "candidate_output_used_for_scope": False,
        }

    policy = {
        "schema_version": 3,
        "policy_family": "anonymous_track_sequence_pilot_v1",
        "policy_id": policy_id,
        "purpose": "candidate-blind installed-camera qualification of the fixed anonymous track-sequence Passage pilot",
        "created_before_capture": True,
        "candidate": {
            "candidate_id": candidate_id,
            "path": raw_model_path.replace("\\", "/"),
            "sha256": candidate_sha,
            "fixed_before_capture": True,
            "candidate_tuned_after_cohort_start": False,
        },
        "privacy_contract": {
            "anonymous_crossing_only": True,
            "face_or_cross_camera_identity_allowed": False,
            "learned_body_reid_enabled": False,
            "tracker_ids_are_camera_local_buffer_keys_only": True,
            "attendance_and_occupancy_authority_transferred": False,
        },
        "predecessor": {
            "retired_policy_path": str(retired_policy.get("path") or ""),
            "retired_policy_sha256": retired_policy_sha,
            "collection_closure_path": str(predecessor_closure_path),
            "collection_closure_sha256": _sha256_text(predecessor_closure_path),
            "qualification_eligible": bool((closure.get("qualification") or {}).get("eligible_for_original_policy_scoring")),
        },
        "prospective_boundary": {
            "last_pre_policy_session_id": last_session_id,
            "basis": "retired predecessor closure plus paused live scheduler boundary before successor capture",
        },
        "runtime_contract": {
            "expected_live_binding": expected_live_binding,
            "opportunity_binding": opportunity_binding,
            "production_config_path": str(production_config_path),
            "production_config_sha256": _sha256_text(production_config_path),
            "engine_must_not_change_during_policy_activation": True,
            "saved_session_model_sha256_must_match_candidate": True,
        },
        "collector_contract": {
            "implementation_sha256": collector_sha,
            "source_file_sha256": collector_source_sha,
            "implementation_identity": "live recorder self-hash and on-disk automatic_recording.py SHA agree at freeze time",
            "local_source_bytes_required_to_match": False,
            "opportunity_reader_path": "jetson/services/read_validation_audit_opportunities.py",
            "sampling_semantics": (
                "advance the independent deadline schedule continuously, discard deadlines outside the "
                "predeclared local-clock population before opportunity accounting, then classify in-scope "
                "deadlines by the pre-outcome Camera A detector signal and record full-frame media only when usable"
                if scoped_by_local_clock
                else "independent scheduler deadlines classified by pre-outcome Camera A detector signal"
            ),
            "saved_validation_media_only_is_resized": True,
            "production_inference_uses_original_source_frames": True,
            "sample_and_track_coordinate_space": "source_frame_pixels",
        },
        "opportunity_boundary": boundary,
        "capture_contract": {
            "expected_duration_seconds": duration,
            "completed_media_duration_tolerance_seconds": 2.0,
            "accepted_duration_seconds": {"minimum": duration - 2.0, "maximum": duration + 2.0},
            "duration_measurement": "frozen candidate-blind session duration_seconds derived from saved timing",
            "out_of_contract_disposition": "candidate_blind_acquisition_fault",
            "materially_short_capture_is_reviewable_evidence": False,
            "saved_video_size": [width, height],
            "saved_video_full_frame": True,
            "sample_coordinate_space": "source_frame_pixels",
            "production_inference_frame_geometry_unchanged": True,
        },
        "collection_schedule": {
            "audit_interval_seconds": interval,
            "audit_jitter_seconds": jitter,
            "minimum_recovery_gap_seconds": minimum_gap,
            "recovery_gap_seconds": interval - duration,
            "require_passage_input_usable": True,
            "input_camera": "A",
            "input_signal_source": "detector_signal",
            "input_decision_made_before_recording_or_candidate_outcome": True,
            "local_utc_offset_minutes": local_offset,
            "iso_weekdays": list(weekdays),
            "local_time_windows": list(windows),
            "out_of_scope_deadlines_are_not_opportunities_or_misses": scoped_by_local_clock,
            "full_audit_must_fit_inside_local_time_window": scoped_by_local_clock,
            "in_scope_opportunities_remain_in_availability_denominator": True,
        },
        "population_scope": population_scope,
        "inclusion_rule": {
            "population": (
                "every in-scope recording_started opportunity after the frozen opportunity boundary and before the truth-based collection cutoff"
                if scoped_by_local_clock
                else "every recording_started opportunity after the frozen opportunity boundary and before the truth-based collection cutoff"
            ),
            "selection_must_not_use": [
                "motion ranking",
                "passage events",
                "candidate output",
                "identity",
                "track metadata",
                "later score",
            ],
            "source": "independently scheduled validation audits only",
            "order": "chronological",
            "include_every_later_completed_audit": True,
            "motion_or_activity_used_for_inclusion": False,
            "candidate_output_used_for_inclusion": False,
            "skip_boring_or_low_motion_audits": False,
            "acquisition_faults_remain_in_cohort": True,
        },
        "truth_contract": {
            "candidate_output_hidden_until_truth_frozen": True,
            "review_complete_recorded_audits_in_chronological_order": True,
            "every_saved_frame_required_for_absence_and_false_event_classification": True,
            "full_audit_containing_final_required_truth_is_included": True,
            "no_post_hoc_clock_window_or_motion_filter": True,
        },
        "stopping_contract": {
            "kind": "candidate_blind_fixed_truth_count",
            "minimum_reviewed_truth_crossings": truth_target,
            "cutoff": (
                "after the first chronologically complete included audit whose frozen camera-only truth "
                f"brings cumulative truth crossings to at least {truth_target}"
            ),
            "candidate_output_must_remain_closed_until_cutoff_frozen": True,
            "do_not_extend_collection_after_seeing_candidate_score": True,
        },
        "acceptance": {
            "minimum_truth_crossings": truth_target,
            "minimum_recall": float(minimum_recall),
            "minimum_recall_wilson_lower95": float(minimum_recall_wilson_lower95),
            "minimum_precision": float(minimum_precision),
            "maximum_wrong_person_events": 0,
            "maximum_wrong_direction_events": 0,
            "maximum_unclassified_events": 0,
            "score_once_after_truth_boundary_is_frozen": True,
        },
        "reporting_contract": {
            "large_camera_b_destination_birth": {
                "report_separately_when_observed": True,
                "definition": "destination Camera B first observed normalized bbox width >= 0.30 after camera-only truth is frozen",
                "motivation": "current independent Session-4 misses are concentrated in very large delayed outside-camera starts",
                "used_for_inclusion_or_stopping": False,
                "minimum_desired_examples": 5,
                "insufficient_examples_blocks_subgroup_claim_only": True,
            },
            "availability_separate_from_passage_accuracy": True,
        },
        "candidate_tuning_allowed": False,
    }
    _write_json(output_path, policy)
    return {
        "artifact": str(output_path),
        "sha256": _sha256_text(output_path),
        "policy_id": policy_id,
        "candidate_id": candidate_id,
        "candidate_sha256": candidate_sha,
        "collector_sha256": collector_sha,
        "last_pre_policy_session_id": last_session_id,
        "truth_crossing_target": truth_target,
        "acceptance_error_budget_at_target": acceptance_error_budget(
            truth_target, policy["acceptance"]
        ),
        "population_scope": population_scope,
    }


def audit_opportunity_status(
    snapshot_path: Path,
    *,
    policy_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Verify the pre-outcome audit-opportunity ledger and derive both denominators.

    The recorder counter is the all-clock sampling frame. The append-only ledger
    explains which opportunities had usable Camera A input and, for those, which
    high-rate audit session actually started. Candidate output is neither an
    input nor an inclusion criterion.
    """

    snapshot = _read_json(snapshot_path)
    if str(snapshot.get("record_type") or "") != "validation_audit_opportunity_boundary":
        raise RuntimeError("audit opportunity snapshot has unexpected record type")
    collector = snapshot.get("collector")
    schedule = snapshot.get("persisted_schedule")
    ledger = snapshot.get("ledger")
    if not isinstance(collector, Mapping) or not isinstance(schedule, Mapping) or not isinstance(ledger, Mapping):
        raise RuntimeError("audit opportunity snapshot is missing collector, schedule, or ledger state")
    rows_raw = ledger.get("rows")
    if not isinstance(rows_raw, list):
        raise RuntimeError("audit opportunity snapshot ledger rows must be a list")

    policy = _read_json(policy_path) if policy_path is not None else None
    expected_binding, baseline = _opportunity_policy_contract(policy)
    errors: list[str] = []
    expected_collector_sha = ""
    if isinstance(policy, Mapping):
        collector_contract = policy.get("collector_contract")
        if isinstance(collector_contract, Mapping):
            expected_collector_sha = str(collector_contract.get("implementation_sha256") or "")
    if expected_collector_sha:
        live_collector_sha = str(collector.get("implementation_sha256") or "")
        if live_collector_sha != expected_collector_sha:
            errors.append(
                f"collector implementation_sha256={live_collector_sha!r} expected {expected_collector_sha!r}"
            )

    counter_keys = (
        "opportunity_count",
        "input_usable_count",
        "input_unavailable_count",
        "input_unknown_count",
        "operational_missed_count",
        "missed_count",
        "reset_count",
    )
    counters: dict[str, int] = {}
    for key in counter_keys:
        try:
            counters[key] = max(0, int(collector.get(key) or 0))
            schedule_value = max(0, int(schedule.get(key) or 0))
        except (TypeError, ValueError):
            errors.append(f"invalid counter {key}")
            counters[key] = 0
            continue
        if counters[key] != schedule_value:
            errors.append(
                f"collector/persisted-schedule {key} mismatch: {counters[key]} != {schedule_value}"
            )

    baseline_row_count = baseline.get("ledger_row_count", 0)
    declared_row_count = int(ledger.get("row_count") or 0)
    if declared_row_count != len(rows_raw):
        errors.append(f"ledger row_count mismatch: {declared_row_count} != {len(rows_raw)}")
    if baseline_row_count > len(rows_raw):
        errors.append(
            f"policy ledger baseline {baseline_row_count} exceeds current row count {len(rows_raw)}"
        )
        cohort_rows = []
    else:
        cohort_rows = rows_raw[baseline_row_count:]

    deltas: dict[str, int] = {}
    for key in (
        "opportunity_count",
        "input_usable_count",
        "input_unavailable_count",
        "input_unknown_count",
        "operational_missed_count",
        "missed_count",
    ):
        value = counters.get(key, 0) - baseline.get(key, 0)
        if value < 0:
            errors.append(f"counter {key} fell below frozen policy boundary")
            value = 0
        deltas[key] = value

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for index, raw in enumerate(cohort_rows, start=baseline_row_count + 1):
        if not isinstance(raw, Mapping):
            errors.append(f"ledger row {index} is not an object")
            continue
        opportunity_id = str(raw.get("opportunity_id") or "")
        if not opportunity_id:
            errors.append(f"ledger row {index} has no opportunity_id")
            continue
        if int(raw.get("schema_version") or 0) != 1:
            errors.append(f"ledger row {index} has unsupported schema_version")
        disposition = str(raw.get("disposition") or "")
        allowed = (
            disposition == "recording_eligible"
            or disposition in _AUDIT_OPPORTUNITY_SINGLE_DISPOSITIONS
            or disposition in _AUDIT_OPPORTUNITY_OUTCOME_DISPOSITIONS
        )
        if not allowed:
            errors.append(f"ledger row {index} has unknown disposition {disposition!r}")
        runtime = raw.get("runtime_binding")
        runtime = runtime if isinstance(runtime, Mapping) else {}
        for key, expected_value in expected_binding.items():
            if runtime.get(key) != expected_value:
                errors.append(
                    f"opportunity {opportunity_id} runtime {key}={runtime.get(key)!r} expected {expected_value!r}"
                )
        grouped[opportunity_id].append(raw)

    input_usable = 0
    input_unavailable = 0
    input_unknown = 0
    presignal_operational = 0
    recording_started = 0
    recording_start_failed = 0
    incomplete_eligible = 0
    started_session_ids: list[str] = []

    stable_keys = ("boot_id", "scheduled_monotonic_seconds", "lateness_seconds", "input", "runtime_binding")
    for opportunity_id, group in grouped.items():
        first = group[0]
        first_disposition = str(first.get("disposition") or "")
        for row in group[1:]:
            for key in stable_keys:
                if row.get(key) != first.get(key):
                    errors.append(f"opportunity {opportunity_id} changed immutable field {key}")

        input_state = first.get("input")
        input_state = input_state if isinstance(input_state, Mapping) else {}
        if first_disposition == "recording_eligible":
            input_usable += 1
            if input_state.get("signal_gate_enabled") is not True or input_state.get("usable") is not True:
                errors.append(f"opportunity {opportunity_id} is recording_eligible without usable gated input")
            if len(group) == 1:
                incomplete_eligible += 1
                errors.append(f"opportunity {opportunity_id} has no recording start outcome")
                continue
            if len(group) != 2:
                errors.append(f"opportunity {opportunity_id} has {len(group)} lifecycle rows; expected 2")
                continue
            outcome = str(group[1].get("disposition") or "")
            if outcome == "recording_started":
                session_id = str(group[1].get("session_id") or "")
                if not session_id:
                    errors.append(f"opportunity {opportunity_id} recording_started has no session_id")
                else:
                    recording_started += 1
                    started_session_ids.append(session_id)
            elif outcome == "recording_start_failed":
                recording_start_failed += 1
            else:
                errors.append(f"opportunity {opportunity_id} has invalid outcome {outcome!r}")
        else:
            if len(group) != 1:
                errors.append(
                    f"opportunity {opportunity_id} disposition {first_disposition!r} must have one ledger row"
                )
            if first_disposition == "input_unavailable":
                input_unavailable += 1
                if input_state.get("signal_gate_enabled") is not True or input_state.get("usable") is not False:
                    errors.append(f"opportunity {opportunity_id} input_unavailable has inconsistent signal state")
            elif first_disposition == "input_unknown":
                input_unknown += 1
                if input_state.get("signal_gate_enabled") is True and input_state.get("usable") in (True, False):
                    errors.append(f"opportunity {opportunity_id} input_unknown has a classified signal state")
            elif first_disposition in {"recorder_unavailable", "schedule_not_durable", "deadline_late"}:
                presignal_operational += 1
            elif first_disposition in _AUDIT_OPPORTUNITY_OUTCOME_DISPOSITIONS:
                errors.append(f"opportunity {opportunity_id} outcome appears without recording_eligible row")

    unique_ledger_opportunities = len(grouped)
    ledger_gap_count = deltas["opportunity_count"] - unique_ledger_opportunities
    if ledger_gap_count < 0:
        errors.append(
            "opportunity ledger contains more cohort opportunities than the persisted policy counter"
        )
        ledger_gap_count = 0

    if input_usable != deltas["input_usable_count"]:
        errors.append(f"input_usable ledger/counter mismatch: {input_usable} != {deltas['input_usable_count']}")
    if input_unavailable != deltas["input_unavailable_count"]:
        errors.append(
            f"input_unavailable ledger/counter mismatch: {input_unavailable} != {deltas['input_unavailable_count']}"
        )
    if input_unknown != deltas["input_unknown_count"]:
        errors.append(f"input_unknown ledger/counter mismatch: {input_unknown} != {deltas['input_unknown_count']}")
    expected_operational = presignal_operational + recording_start_failed + ledger_gap_count
    if expected_operational != deltas["operational_missed_count"]:
        errors.append(
            "operational_missed ledger/counter mismatch: "
            f"{expected_operational} != {deltas['operational_missed_count']}"
        )
    policy_schedule = policy.get("collection_schedule") if isinstance(policy, Mapping) else {}
    policy_schedule = policy_schedule if isinstance(policy_schedule, Mapping) else {}
    population_scope = policy.get("population_scope") if isinstance(policy, Mapping) else {}
    population_scope = population_scope if isinstance(population_scope, Mapping) else {}
    scoped_by_local_clock = str(population_scope.get("type") or "") == "predeclared_local_clock_stratum"
    input_qualified_policy = bool(policy_schedule.get("require_passage_input_usable"))
    if input_qualified_policy and deltas["missed_count"] != deltas["operational_missed_count"]:
        errors.append(
            f"missed_count {deltas['missed_count']} differs from operational_missed_count "
            f"{deltas['operational_missed_count']} under input-qualified policy"
        )

    total = deltas["opportunity_count"]
    classified_input = input_usable + input_unavailable
    signal_observed = classified_input + input_unknown
    capable_lower, capable_upper = _wilson(input_usable, total) if total else (None, None)
    classified_lower, classified_upper = (
        _wilson(input_usable, classified_input) if classified_input else (None, None)
    )
    decision_capable_fraction = round(input_usable / total, 6) if total else None
    payload = {
        "schema_version": 1,
        "purpose": (
            "verify the predeclared in-scope audit opportunity denominator and input-qualified recording subset"
            if scoped_by_local_clock
            else "verify the all-clock audit opportunity denominator and input-qualified recording subset"
        ),
        "snapshot": {
            "path": str(snapshot_path),
            "sha256": _sha256_text(snapshot_path),
        },
        "policy": (
            {"path": str(policy_path), "sha256": _sha256_text(policy_path)}
            if policy_path is not None
            else None
        ),
        "valid": not errors,
        "errors": errors,
        "summary": {
            "opportunity_population_scope": (
                "predeclared_local_clock_stratum" if scoped_by_local_clock else "all_clock"
            ),
            "scheduled_opportunity_count": total,
            "ledger_explained_opportunity_count": unique_ledger_opportunities,
            "ledger_gap_count": ledger_gap_count,
            "input_signal_observed_count": signal_observed,
            "input_classified_count": classified_input,
            "input_usable_count": input_usable,
            "input_unavailable_count": input_unavailable,
            "input_unknown_count": input_unknown,
            "pre_signal_operational_missed_count": presignal_operational,
            "recording_started_count": recording_started,
            "recording_start_failed_count": recording_start_failed,
            "incomplete_recording_eligible_count": incomplete_eligible,
            "operational_missed_count": deltas["operational_missed_count"],
            "decision_capable_fraction": decision_capable_fraction,
            "decision_capable_fraction_all_clock": (
                None if scoped_by_local_clock else decision_capable_fraction
            ),
            "decision_capable_fraction_in_scope": (
                decision_capable_fraction if scoped_by_local_clock else None
            ),
            "decision_capable_wilson_lower95": capable_lower,
            "decision_capable_wilson_upper95": capable_upper,
            "input_usable_fraction_when_classified": (
                round(input_usable / classified_input, 6) if classified_input else None
            ),
            "input_usable_classified_wilson_lower95": classified_lower,
            "input_usable_classified_wilson_upper95": classified_upper,
        },
        "started_session_ids": sorted(started_session_ids),
        "runtime_binding_expected": expected_binding or None,
        "counter_boundary": baseline or None,
        "counter_deltas": deltas,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def score_events(
    crossings: Sequence[Mapping[str, Any]],
    reviewed_segments: Sequence[Mapping[str, Any]],
    events_by_session: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    truths = {str(item["truth_id"]): item for item in crossings}
    matched_truth: set[str] = set()
    matched_event_ids: set[str] = set()
    matches: list[dict[str, Any]] = []

    segment_by_session: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
    exhaustive_segment_by_session: dict[str, list[tuple[Any, Any]]] = defaultdict(list)
    coordinate_by_session: dict[str, str] = {}
    for row in reviewed_segments:
        session_id = str(row["session_id"])
        coordinate_system = _coordinate_system(row)
        previous_coordinate = coordinate_by_session.setdefault(session_id, coordinate_system)
        if previous_coordinate != coordinate_system:
            raise RuntimeError(f"mixed score coordinate systems inside session {session_id}")
        interval = _review_interval(row)
        segment_by_session[session_id].append(interval)
        # Recompute from the current review contract instead of trusting a
        # persisted legacy boolean. Older truth artifacts may predate the
        # every-saved-frame requirement and must fail closed as non-exhaustive.
        if _exhaustive_for_physical_crossings(row):
            exhaustive_segment_by_session[session_id].append(interval)

    # Recorder segments are observations, not logical passage emissions. A
    # confirmed event can be copied into more than one physical file when the
    # recorder rotates. V30 event IDs include the engine run ID, so event_id is
    # the stable logical key across those file boundaries.
    eligible_by_event_id: dict[str, list[tuple[str, Mapping[str, Any]]]] = defaultdict(list)
    seen_observations: set[tuple[str, str]] = set()
    for session_id, events in events_by_session.items():
        coordinate_system = coordinate_by_session.get(session_id, "wall_clock_utc")
        for event in events:
            event_id = str(event.get("event_id") or "").strip()
            if not event_id:
                continue
            observation_key = (session_id, event_id)
            if observation_key in seen_observations:
                continue
            event_interval = _event_interval(event, coordinate_system)
            if any(_overlaps(event_interval, interval) for interval in segment_by_session.get(session_id, [])):
                seen_observations.add(observation_key)
                eligible_by_event_id[event_id].append((session_id, event))

    for truth_id, crossing in truths.items():
        session_id = str(crossing["session_id"])
        compatible: list[tuple[float, str, Mapping[str, Any]]] = []
        coordinate_system = coordinate_by_session.get(session_id, _coordinate_system(crossing))
        truth_interval = _crossing_interval(crossing, coordinate_system)
        for event_id, observations in eligible_by_event_id.items():
            if event_id in matched_event_ids:
                continue
            for event_session, event in observations:
                if event_session != session_id:
                    continue
                event_interval = _event_interval(event, coordinate_system)
                if not _overlaps(event_interval, truth_interval):
                    continue
                if str(event.get("direction")) != str(crossing["direction"]):
                    continue
                compatible.append(
                    (
                        abs(_interval_midpoint(event_interval) - _interval_midpoint(truth_interval)),
                        event_id,
                        event,
                    )
                )
        if compatible:
            _, event_id, event = min(compatible, key=lambda item: item[0])
            matched_truth.add(truth_id)
            matched_event_ids.add(event_id)
            matches.append(
                {
                    "truth_id": truth_id,
                    "session_id": session_id,
                    "event": event,
                    "observed_sessions": sorted(
                        {row_session for row_session, _ in eligible_by_event_id[event_id]}
                    ),
                }
            )

    unmatched: list[dict[str, Any]] = []
    unclassified: list[dict[str, Any]] = []
    wrong_direction: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for event_id, observations in eligible_by_event_id.items():
        if event_id in matched_event_ids:
            continue

        observed_sessions = sorted({session_id for session_id, _ in observations})
        overlap_rows: list[tuple[str, Mapping[str, Any], list[Mapping[str, Any]]]] = []
        contained_rows: list[tuple[str, Mapping[str, Any]]] = []
        for session_id, event in observations:
            coordinate_system = coordinate_by_session.get(session_id, "wall_clock_utc")
            event_interval = _event_interval(event, coordinate_system)
            overlapping_truth: list[Mapping[str, Any]] = []
            for item in crossings:
                if str(item["session_id"]) != session_id:
                    continue
                if _overlaps(event_interval, _crossing_interval(item, coordinate_system)):
                    overlapping_truth.append(item)
            if overlapping_truth:
                overlap_rows.append((session_id, event, overlapping_truth))
            if any(
                _within(event_interval, interval)
                for interval in exhaustive_segment_by_session.get(session_id, [])
            ):
                contained_rows.append((session_id, event))

        same_direction_overlap = next(
            (
                row
                for row in overlap_rows
                if any(str(row[1].get("direction")) == str(item["direction"]) for item in row[2])
            ),
            None,
        )
        if same_direction_overlap is not None:
            session_id, event, overlapping_truth = same_direction_overlap
            payload = {
                "session_id": session_id,
                "event": event,
                "overlapping_truth_ids": [item["truth_id"] for item in overlapping_truth],
                "observed_sessions": observed_sessions,
            }
            duplicates.append(payload)
            unmatched.append(payload)
            continue

        if overlap_rows:
            session_id, event, overlapping_truth = overlap_rows[0]
            payload = {
                "session_id": session_id,
                "event": event,
                "overlapping_truth_ids": [item["truth_id"] for item in overlapping_truth],
                "observed_sessions": observed_sessions,
            }
            wrong_direction.append(payload)
            unmatched.append(payload)
            continue

        if contained_rows:
            session_id, event = contained_rows[0]
            unmatched.append(
                {
                    "session_id": session_id,
                    "event": event,
                    "overlapping_truth_ids": [],
                    "observed_sessions": observed_sessions,
                }
            )
            continue

        session_id, event = observations[0]
        unclassified.append(
            {
                "session_id": session_id,
                "event": event,
                "overlapping_truth_ids": [],
                "observed_sessions": observed_sessions,
                "unclassified_reason": (
                    "event source-to-arrival interval is not fully contained in an exhaustive reviewed interval"
                ),
            }
        )

    tp = len(matched_truth)
    fp = len(unmatched)
    fn = len(truths) - tp
    classified_emitted = tp + fp
    observed_emitted = len(eligible_by_event_id)
    precision = tp / classified_emitted if classified_emitted and not unclassified else None
    recall = tp / len(truths) if truths else None
    precision_low = _wilson(tp, classified_emitted)[0] if classified_emitted and not unclassified else None
    recall_low = _wilson(tp, len(truths))[0] if truths else None
    false_upper = _wilson(fp, classified_emitted)[1] if classified_emitted and not unclassified else None

    # Keep the aggregate classification as the source of truth, but expose a
    # decomposable per-session ledger so one frozen multi-audit batch can later
    # be summarized by a predeclared clock-time stratum without rescoring it.
    # Logical event IDs can be physically copied across recorder rotations; the
    # aggregate score de-duplicates those IDs, while `observed_event_ids` below
    # deliberately records which IDs were present in each physical session.
    truth_ids_by_session: dict[str, set[str]] = defaultdict(set)
    for truth_id, crossing in truths.items():
        truth_ids_by_session[str(crossing["session_id"])].add(truth_id)
    matched_truth_by_session: dict[str, set[str]] = defaultdict(set)
    for row in matches:
        matched_truth_by_session[str(row["session_id"])].add(str(row["truth_id"]))
    false_rows_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unmatched:
        false_rows_by_session[str(row["session_id"])].append(row)
    unclassified_rows_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in unclassified:
        unclassified_rows_by_session[str(row["session_id"])].append(row)
    observed_event_ids_by_session: dict[str, set[str]] = defaultdict(set)
    for event_id, observations in eligible_by_event_id.items():
        for session_id, _ in observations:
            observed_event_ids_by_session[session_id].add(event_id)

    session_scores: list[dict[str, Any]] = []
    for session_id in sorted(segment_by_session):
        session_truth = len(truth_ids_by_session.get(session_id, set()))
        session_tp = len(matched_truth_by_session.get(session_id, set()))
        session_fp = len(false_rows_by_session.get(session_id, []))
        session_fn = session_truth - session_tp
        session_unclassified = len(unclassified_rows_by_session.get(session_id, []))
        session_classified = session_tp + session_fp
        session_precision = (
            session_tp / session_classified
            if session_classified and not session_unclassified
            else None
        )
        session_recall = session_tp / session_truth if session_truth else None
        session_intervals = segment_by_session.get(session_id, [])
        reviewed_seconds = sum(
            max(0.0, float(interval[1] - interval[0]))
            if isinstance(interval[0], (int, float))
            else max(0.0, (interval[1] - interval[0]).total_seconds())
            for interval in session_intervals
        )
        session_scores.append(
            {
                "session_id": session_id,
                "reviewed_seconds": reviewed_seconds,
                "truth_crossings": session_truth,
                "true_positive": session_tp,
                "false_positive": session_fp,
                "false_negative": session_fn,
                "classified_emitted_events": session_classified,
                "observed_emitted_events": len(observed_event_ids_by_session.get(session_id, set())),
                "unclassified_event_count": session_unclassified,
                "precision": session_precision,
                "recall": session_recall,
                "precision_wilson_lower95": (
                    _wilson(session_tp, session_classified)[0]
                    if session_classified and not session_unclassified
                    else None
                ),
                "recall_wilson_lower95": (
                    _wilson(session_tp, session_truth)[0] if session_truth else None
                ),
                "observed_event_ids": sorted(observed_event_ids_by_session.get(session_id, set())),
                "all_reviewed_segments_exhaustive_for_physical_crossings": all(
                    _exhaustive_for_physical_crossings(row)
                    for row in reviewed_segments
                    if str(row["session_id"]) == session_id
                ),
            }
        )
    return {
        "truth_crossings": len(truths),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "emitted_events": classified_emitted,
        "observed_emitted_events": observed_emitted,
        "unclassified_event_count": len(unclassified),
        "precision": precision,
        "recall": recall,
        "precision_wilson_lower95": precision_low,
        "recall_wilson_lower95": recall_low,
        "false_event_wilson_upper95": false_upper,
        "matches": matches,
        "misses": sorted(set(truths) - matched_truth),
        "unmatched_events": unmatched,
        "unclassified_events": unclassified,
        "wrong_direction_events": wrong_direction,
        "duplicate_events": duplicates,
        "session_scores": session_scores,
    }


def score_live(selection_path: Path, truth_path: Path, media_root: Path, output_path: Path) -> dict[str, Any]:
    truth = _read_json(truth_path)
    selection_sha = _sha256_text(selection_path)
    if str((truth.get("selection") or {}).get("sha256") or "") != selection_sha:
        raise RuntimeError("truth is bound to a different frozen selection")
    truth_sha = _sha256_text(truth_path)
    if output_path.exists():
        existing = _read_json(output_path)
        if (
            str(existing.get("evidence_class") or "")
            != "post-truth actual saved live passage pilot score"
            or str((existing.get("selection") or {}).get("sha256") or "") != selection_sha
            or str((existing.get("truth") or {}).get("sha256") or "") != truth_sha
        ):
            raise RuntimeError(f"refusing to rewrite existing live score artifact: {output_path}")
        return {**existing, "reused": True}
    selection = _read_json(selection_path)
    if selection.get("selected_media"):
        media_verification = verify_truth_media(selection, media_root)
        if not media_verification["passed"]:
            raise RuntimeError(
                f"frozen truth media verification failed before live scoring: {media_verification['mismatches'][:5]}"
            )
    else:
        media_verification = {
            "passed": None,
            "reason": "legacy selection does not carry selected_media hashes",
        }
    session_ids = sorted({str(row["session_id"]) for row in truth["reviewed_segments"]})
    missing_live_output: list[str] = []
    for session_id in session_ids:
        session_dir = media_root / session_id
        manifest_path = session_dir / "manifest.json"
        if not manifest_path.is_file():
            missing_live_output.append(f"{session_id}/manifest.json")
            continue
        manifest = _read_json(manifest_path)
        samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if (
            not samples_name
            or Path(samples_name).name != samples_name
            or not (session_dir / samples_name).is_file()
        ):
            missing_live_output.append(f"{session_id}/{samples_name or 'samples.jsonl'}")
    if missing_live_output:
        raise RuntimeError(
            "post-truth live output is missing: "
            + ", ".join(missing_live_output)
            + ". Strict blind media copies intentionally omit these files; after truth is frozen, "
            "run `dev.ps1 validate pilot-passage fetch-live` for this selection/truth before score-live."
        )
    events_by_session: dict[str, list[dict[str, Any]]] = {}
    provenance: list[dict[str, Any]] = []
    coordinate_by_session = {
        str(row["session_id"]): _coordinate_system(row) for row in truth["reviewed_segments"]
    }
    for session_id in session_ids:
        events, metadata = _session_live_events(
            media_root / session_id,
            require_wall_clock=coordinate_by_session.get(session_id, "wall_clock_utc") != "clip_source_relative_v1",
        )
        events_by_session[session_id] = events
        provenance.append(metadata)
    score = score_events(truth["crossings"], truth["reviewed_segments"], events_by_session)
    report = {
        "schema_version": 1,
        "score_id": output_path.stem,
        "evidence_class": "post-truth actual saved live passage pilot score",
        "selection": {"path": str(selection_path), "sha256": selection_sha},
        "truth": {"path": str(truth_path), "sha256": truth_sha},
        "media_verification": media_verification,
        "source": "automatic recorder sample sidecar tracks.passage.events",
        "session_provenance": provenance,
        "score": score,
        "claims": {
            "formal_certification_supported": False,
            "pilot_evidence_supported": True,
            "all_reviewed_segments_exhaustive_for_physical_crossings": all(
                _exhaustive_for_physical_crossings(item)
                for item in truth["reviewed_segments"]
            ),
            "unclassified_live_events_present": bool(score["unclassified_event_count"]),
            "population_claims_require_review_of_selection_and_trigger_provenance": True,
        },
    }
    _write_json(output_path, report)
    return {**report, "reused": False}


def run_review(selection_path: Path, media_root: Path, output_dir: Path, sample_interval_seconds: float) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    motion_path = output_dir / "motion_screen.json"
    motion = build_motion_screen(selection_path, media_root, motion_path, sample_interval_seconds=sample_interval_seconds)
    triage = build_triage_sheets(motion, media_root, output_dir / "triage")
    inside = build_inside_motion_audit_sheets(motion, media_root, output_dir / "inside_audit")
    return {
        "selection_sha256": motion["selection_sha256"],
        "motion_screen": str(motion_path),
        "triage_units": len(triage["units"]),
        "inside_motion_episodes": inside["episode_count"],
    }



def build_exhaustive_review(
    selection_path: Path,
    media_root: Path,
    output_dir: Path,
    *,
    segment_ids: Sequence[str],
    every_frame: bool,
    interval_seconds: float,
    tiles_per_page: int,
    columns: int,
    published_output_dir: Path | None = None,
    playback_companion: bool = False,
    compact_source: bool = False,
) -> dict[str, Any]:
    """Build synchronized exhaustive-review evidence over complete intervals.

    Rendered packets materialize hash-bound synchronized JPEG contact sheets so
    coding agents can inspect them directly. Compact packets keep only contiguous
    exact-source review units for desktop playback. Both representations still
    require an explicit visual-review attestation before truth can be frozen.
    """

    import cv2
    import numpy as np

    if tiles_per_page <= 0 or columns <= 0:
        raise ValueError("tiles_per_page and columns must be positive")
    if not every_frame and interval_seconds <= 0.0:
        raise ValueError("interval_seconds must be positive unless every_frame is used")
    if playback_companion and not every_frame:
        raise ValueError("playback companion is restricted to every-frame review packets")
    if compact_source and not every_frame:
        raise ValueError("compact exact-source review is restricted to every-frame packets")
    if compact_source and playback_companion:
        raise ValueError("compact exact-source review uses the frozen source media directly; playback companion is redundant")

    selection = _read_json(selection_path)
    verification = verify_truth_media(selection, media_root)
    if not verification["passed"]:
        raise RuntimeError(f"truth media verification failed: {verification['mismatches'][:5]}")
    by_id = {row["segment_id"]: row for row in consolidated_review_segments(selection)}
    selected_media_by_session = {
        str(row.get("session_id") or ""): row.get("files") or {}
        for row in selection.get("selected_media") or []
        if isinstance(row, Mapping)
    }
    requested = list(segment_ids) or list(by_id)
    unknown = sorted(set(requested) - set(by_id))
    if unknown:
        raise RuntimeError(f"unknown review segment ids: {unknown}")

    output_dir.mkdir(parents=True, exist_ok=True)
    observability_policy = _visual_observability_policy()
    index_rows: list[dict[str, Any]] = []
    for segment_id in requested:
        segment = by_id[segment_id]
        session_dir = media_root / str(segment["session_id"])
        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        playback_writer = None
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release()
            cap_b.release()
            raise RuntimeError(f"could not open paired video for {segment_id}")
        try:
            fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
            fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
            count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
            count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps_a <= 0.0 or fps_b <= 0.0 or abs(fps_a - fps_b) > 0.01 or count_a != count_b:
                raise RuntimeError(
                    f"unaligned saved pair for {segment_id}: A={count_a}@{fps_a}, B={count_b}@{fps_b}"
                )
            coordinate_system = _coordinate_system(segment)
            clip_relative = coordinate_system == "clip_source_relative_v1"
            timing = (
                _timing_source_relative_offsets(session_dir / "timing.jsonl")
                if clip_relative
                else _timing_offsets(session_dir / "timing.jsonl")
            )
            session_start = _required_time(segment["session_started_at"])
            review_interval = _review_interval(segment)
            step = 1 if every_frame else max(1, int(round(fps_a * interval_seconds)))
            selected: list[tuple[int, Any]] = []
            for frame_index in range(0, count_a, step):
                if clip_relative and frame_index not in timing:
                    raise RuntimeError(f"strict source timing is missing frame {frame_index} for {segment_id}")
                offset_seconds = timing.get(frame_index, frame_index / fps_a)
                coordinate = (
                    float(offset_seconds)
                    if clip_relative
                    else session_start + timedelta(seconds=float(offset_seconds))
                )
                if review_interval[0] <= coordinate < review_interval[1]:
                    selected.append((frame_index, coordinate))
            if not selected:
                raise RuntimeError(f"no frames fall inside review interval {segment_id}")

            segment_dir = output_dir / segment_id
            if not compact_source or playback_companion:
                segment_dir.mkdir(parents=True, exist_ok=True)
            pages: list[dict[str, Any]] = []
            review_units: list[dict[str, Any]] = []
            playback_path = segment_dir / "playback.mp4"
            playback_published_path = (
                published_output_dir / segment_id / playback_path.name
                if published_output_dir is not None
                else playback_path
            )
            if playback_companion:
                playback_writer = cv2.VideoWriter(
                    str(playback_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps_a,
                    (1280, 392),
                )
                if not playback_writer.isOpened():
                    playback_writer.release()
                    playback_writer = None
                    raise RuntimeError(f"could not open review playback writer for {segment_id}")
            tile_width = 320
            tile_height = 204
            observability_state = {
                "A": _new_visual_observability_state(),
                "B": _new_visual_observability_state(),
            }
            sequential_frame_index = selected[0][0]
            if every_frame:
                cap_a.set(cv2.CAP_PROP_POS_FRAMES, sequential_frame_index)
                cap_b.set(cv2.CAP_PROP_POS_FRAMES, sequential_frame_index)

            def read_pair(frame_index: int) -> tuple[Any, Any]:
                nonlocal sequential_frame_index
                if every_frame:
                    if frame_index != sequential_frame_index:
                        raise RuntimeError(
                            f"non-contiguous every-frame review target for {segment_id}: "
                            f"expected {sequential_frame_index}, got {frame_index}"
                        )
                else:
                    cap_a.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    cap_b.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok_a, frame_a = cap_a.read()
                ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    raise RuntimeError(f"could not decode {segment_id} frame {frame_index}")
                if every_frame:
                    sequential_frame_index += 1
                return frame_a, frame_b

            for page_no, offset in enumerate(range(0, len(selected), tiles_per_page), 1):
                subset = selected[offset : offset + tiles_per_page]
                rows = math.ceil(len(subset) / columns)
                sheet = None if compact_source else np.zeros(
                    (rows * tile_height, columns * tile_width * 2, 3), dtype=np.uint8
                )
                for tile_index, (frame_index, coordinate) in enumerate(subset):
                    frame_a, frame_b = read_pair(frame_index)
                    _observe_visual_signal(observability_state["A"], frame_a, observability_policy)
                    _observe_visual_signal(observability_state["B"], frame_b, observability_policy)
                    coordinate_label = (
                        f"t={float(coordinate):.3f}s"
                        if clip_relative
                        else _iso(coordinate)
                    )
                    if playback_writer is not None:
                        playback = np.zeros((392, 1280, 3), dtype=np.uint8)
                        playback[32:, :640] = cv2.resize(
                            frame_a, (640, 360), interpolation=cv2.INTER_AREA
                        )
                        playback[32:, 640:] = cv2.resize(
                            frame_b, (640, 360), interpolation=cv2.INTER_AREA
                        )
                        cv2.putText(
                            playback,
                            f"{segment_id} f={frame_index} {coordinate_label}",
                            (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.line(playback, (640, 32), (640, 391), (255, 255, 255), 4, cv2.LINE_8)
                        for x, label in ((8, "A / INSIDE"), (648, "B / OUTSIDE")):
                            cv2.rectangle(playback, (x, 40), (x + 145, 68), (0, 0, 0), -1)
                            cv2.putText(
                                playback,
                                label,
                                (x + 6, 62),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (255, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )
                        playback_writer.write(playback)
                    if not compact_source:
                        tile = _render_review_pair_tile(
                            frame_a,
                            frame_b,
                            header_lines=[f"{segment_id} f={frame_index} {coordinate_label}"],
                            camera_width=tile_width,
                            tile_height=tile_height,
                        )
                        row_no, column_no = divmod(tile_index, columns)
                        y = row_no * tile_height
                        x = column_no * tile_width * 2
                        sheet[y : y + tile_height, x : x + tile_width * 2] = tile
                unit_row = {
                    "first_frame": subset[0][0],
                    "last_frame": subset[-1][0],
                    "frames": len(subset),
                }
                if clip_relative:
                    unit_row["first_clip_time_seconds"] = round(float(subset[0][1]), 6)
                    unit_row["last_clip_time_seconds"] = round(float(subset[-1][1]), 6)
                else:
                    unit_row["first_wall_time"] = _iso(subset[0][1])
                    unit_row["last_wall_time"] = _iso(subset[-1][1])
                if compact_source:
                    review_units.append(unit_row)
                else:
                    page_path = segment_dir / f"page_{page_no:03d}.jpg"
                    if sheet is None or not cv2.imwrite(str(page_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                        raise RuntimeError(f"could not write review page {page_path}")
                    published_page_path = (
                        (published_output_dir / segment_id / page_path.name)
                        if published_output_dir is not None
                        else page_path
                    )
                    pages.append(
                        {
                            **unit_row,
                            "path": str(published_page_path),
                            "sha256": _file_sha256(page_path),
                            "tiles": len(subset),
                        }
                    )
            camera_observability = {
                camera_id: _finish_visual_observability(
                    state,
                    observability_policy,
                    measured_every_saved_frame=every_frame,
                )
                for camera_id, state in observability_state.items()
            }
            visual_observability = {
                "measured_every_saved_frame": bool(every_frame),
                "required_cameras_observable_for_absence": bool(
                    every_frame
                    and all(
                        bool(camera_observability[camera_id]["absence_observable"])
                        for camera_id in observability_policy["required_cameras"]
                    )
                ),
                "cameras": camera_observability,
            }
            playback_row = None
            if playback_writer is not None:
                playback_writer.release()
                playback_writer = None
                playback_row = {
                    "path": str(playback_published_path),
                    "sha256": _file_sha256(playback_path),
                    "frames": len(selected),
                    "fps": fps_a,
                    "authoritative_for_truth": False,
                    "purpose": "candidate-blind convenience playback; formal exhaustive truth still requires the hash-bound every-frame pages",
                }
            index_rows.append(
                {
                    **segment,
                    "review_sampling": "every saved frame" if every_frame else f"uniform {1.0 / interval_seconds:.3f} Hz",
                    "decode_strategy": "sequential" if every_frame else "indexed_seek",
                    "saved_fps": fps_a,
                    "frames_rendered": len(selected),
                    "pages": pages,
                    "review_units": review_units,
                    "source_media_binding": (
                        selected_media_by_session.get(str(segment.get("session_id") or ""), {})
                        if compact_source
                        else None
                    ),
                    "playback_companion": playback_row,
                    "visual_observability": visual_observability,
                }
            )
        finally:
            if playback_writer is not None:
                playback_writer.release()
            cap_a.release()
            cap_b.release()

    payload = {
        "schema_version": 3 if compact_source else 2,
        "purpose": (
            "candidate-output-blind exact-source synchronized full-interval review index"
            if compact_source
            else "candidate-output-blind synchronized full-interval review pages"
        ),
        "evidence_representation": (
            "frozen_exact_source_media_v1" if compact_source else "hash_bound_contact_sheets_v1"
        ),
        "selection_sha256": _sha256_text(selection_path),
        "review_layout": {
            "left_camera": "A / INSIDE",
            "right_camera": "B / OUTSIDE",
            "center_divider": True,
            "in_frame_camera_labels": True,
        },
        "media_verification": verification,
        "visual_observability_policy": observability_policy,
        "segments": index_rows,
    }
    _write_json(output_dir / "index.json", payload)
    return payload


def _motion_activity_score(previous: Any | None, current: Any) -> float:
    """Return the localized score used by review-assist attention thresholds.

    The top five percent of grayscale pixel differences are averaged so a
    person-sized local change is not diluted by the large static background.
    This is review assistance only, never physical-crossing truth. It is
    intentionally distinct from the archive screen's whole-frame navigation
    score because the two callers have different calibrated scales.
    """

    import numpy as np

    if previous is None:
        return 0.0
    delta = cv2.absdiff(current, previous).reshape(-1)
    count = max(1, int(round(delta.size * 0.05)))
    top = np.partition(delta, delta.size - count)[-count:]
    return float(top.mean() / 255.0)


def _review_assist_bucket(
    *,
    max_person_confidence: float,
    max_motion_score: float,
    max_person_box_change: float = 0.0,
    presence_transition_count: int = 0,
    detector_confidence: float,
    person_review_confidence: float,
    motion_review_threshold: float,
    motion_disagreement_threshold: float,
    box_change_review_threshold: float = 0.08,
) -> str:
    """Classify one raw review page for agent attention ordering only.

    Mere person presence is intentionally not enough to force dense review.
    A stationary seated person can otherwise make an entire multi-minute audit
    look interesting even though nothing relevant changes. Dense review is
    reserved for scene change: person appearance/disappearance, meaningful box
    movement/scale change, or pixel motion. Low-confidence detections remain an
    uncertainty cue.
    """

    if max_motion_score >= motion_disagreement_threshold and max_person_confidence < person_review_confidence:
        return "disagreement"
    if (
        presence_transition_count > 0
        or max_person_box_change >= box_change_review_threshold
        or max_motion_score >= motion_review_threshold
    ):
        return "review"
    if (
        detector_confidence <= max_person_confidence < person_review_confidence
        and max_motion_score >= motion_review_threshold * 0.5
    ):
        return "uncertain"
    return "quiet"


def _normalized_person_box(boxes: Any, frame_shape: Sequence[int]) -> tuple[float, tuple[float, float, float, float]] | None:
    """Return the strongest person confidence and normalized xywh box."""

    if boxes is None or not len(boxes):
        return None
    confidences = [float(value) for value in boxes.conf.tolist()]
    if not confidences:
        return None
    best = max(range(len(confidences)), key=confidences.__getitem__)
    xyxy = boxes.xyxy[best].tolist()
    height, width = int(frame_shape[0]), int(frame_shape[1])
    if width <= 0 or height <= 0:
        return None
    x1, y1, x2, y2 = (float(value) for value in xyxy)
    return confidences[best], (
        ((x1 + x2) * 0.5) / width,
        ((y1 + y2) * 0.5) / height,
        max(0.0, x2 - x1) / width,
        max(0.0, y2 - y1) / height,
    )


def _person_box_change(
    previous: tuple[float, float, float, float] | None,
    current: tuple[float, float, float, float] | None,
) -> float:
    if previous is None or current is None:
        return 0.0
    return max(abs(float(a) - float(b)) for a, b in zip(previous, current, strict=True))


def _agent_review_blocks(
    page_rows: Sequence[Mapping[str, Any]],
    *,
    max_quiet_units: int = 5,
) -> list[dict[str, Any]]:
    """Collapse adjacent quiet units into bounded agent-first review blocks."""

    if max_quiet_units <= 0:
        raise ValueError("max quiet units must be positive")
    blocks: list[dict[str, Any]] = []
    index = 0
    while index < len(page_rows):
        first = page_rows[index]
        bucket = str(first["bucket"])
        stop = index + 1
        if bucket == "quiet":
            while (
                stop < len(page_rows)
                and stop - index < max_quiet_units
                and str(page_rows[stop]["bucket"]) == "quiet"
                and str(page_rows[stop]["segment_id"]) == str(first["segment_id"])
            ):
                stop += 1
        rows = list(page_rows[index:stop])
        representative_indexes = sorted({0, len(rows) // 2, len(rows) - 1})
        blocks.append(
            {
                "block_id": f"{first['segment_id']}:agent_block_{len(blocks) + 1:03d}",
                "segment_id": first["segment_id"],
                "session_id": first["session_id"],
                "bucket": bucket,
                "review_unit_ids": [str(row["page_id"]) for row in rows],
                "representative_review_unit_ids": [
                    str(rows[position]["page_id"]) for position in representative_indexes
                ],
                "first_frame": int(rows[0]["first_frame"]),
                "last_frame": int(rows[-1]["last_frame"]),
                "unit_count": len(rows),
                "max_motion_score": max(float(row["max_motion_score"]) for row in rows),
                "max_person_box_change": max(float(row["max_person_box_change"]) for row in rows),
                "presence_transition_count": sum(int(row["presence_transition_count"]) for row in rows),
            }
        )
        index = stop
    return blocks


def _render_review_pair_tile(
    frame_a: Any,
    frame_b: Any,
    *,
    header_lines: Sequence[str],
    camera_width: int = 320,
    tile_height: int = 204,
) -> Any:
    """Render one review pair with camera identity impossible to infer from seam position alone."""

    import numpy as np

    if camera_width <= 0 or tile_height <= 40:
        raise ValueError("review tile dimensions are too small")
    header_height = 24
    image_height = tile_height - header_height
    a = cv2.resize(frame_a, (camera_width, image_height), interpolation=cv2.INTER_AREA)
    b = cv2.resize(frame_b, (camera_width, image_height), interpolation=cv2.INTER_AREA)
    tile = np.zeros((tile_height, camera_width * 2, 3), dtype=np.uint8)
    tile[header_height:, :] = np.concatenate((a, b), axis=1)

    lines = [str(value) for value in header_lines if str(value).strip()]
    if len(lines) > 2:
        raise ValueError("review tile supports at most two header lines")
    if len(lines) == 1:
        positions = (17,)
        scales = (0.38,)
    else:
        positions = (11, 21)
        scales = (0.34, 0.30)
    for text, y, scale in zip(lines, positions, scales, strict=True):
        cv2.putText(
            tile,
            text,
            (5, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # A person can stand exactly at the old side-by-side seam. Make camera
    # membership explicit in the pixels instead of asking the reviewer to
    # infer it from a tiny shared header.
    cv2.line(
        tile,
        (camera_width, header_height),
        (camera_width, tile_height - 1),
        (255, 255, 255),
        3,
        cv2.LINE_8,
    )
    for x, label in ((5, "A / INSIDE"), (camera_width + 5, "B / OUTSIDE")):
        cv2.rectangle(tile, (x, header_height + 4), (x + 91, header_height + 22), (0, 0, 0), -1)
        cv2.putText(
            tile,
            label,
            (x + 4, header_height + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return tile


def build_review_assist(
    selection_path: Path,
    review_index_path: Path,
    media_root: Path,
    output_path: Path,
    *,
    model_path: Path,
    detector_stride: int = 15,
    detector_confidence: float = 0.03,
    person_review_confidence: float = 0.15,
    motion_review_threshold: float = 0.04,
    motion_disagreement_threshold: float = 0.08,
    box_change_review_threshold: float = 0.08,
    detector_imgsz: int = 640,
    device: str | None = None,
) -> dict[str, Any]:
    """Build model+motion attention hints without changing exhaustive truth.

    The helper is deliberately separate from index.json. It may rank a
    contiguous review unit as quiet, review, or disagreement, but it never
    satisfies any truth-freeze requirement. Negative truth still requires the
    verified every-saved-frame review evidence plus explicit confirmation.
    """

    if detector_stride <= 0 or detector_imgsz <= 0:
        raise ValueError("detector stride and image size must be positive")
    if not (0.0 <= detector_confidence <= 1.0 and 0.0 <= person_review_confidence <= 1.0):
        raise ValueError("detector confidence thresholds must be between 0 and 1")
    if not (0.0 <= motion_review_threshold <= motion_disagreement_threshold <= 1.0):
        raise ValueError("motion thresholds must satisfy 0 <= review <= disagreement <= 1")
    if not 0.0 <= box_change_review_threshold <= 1.0:
        raise ValueError("box change review threshold must be between 0 and 1")
    if not model_path.is_file():
        raise FileNotFoundError(f"review-assist model is missing: {model_path}")

    evidence = _verify_exhaustive_review_evidence(
        selection_path,
        review_index_path,
        media_root=media_root,
        allow_segment_subset=True,
        require_exhaustive_truth_capability=False,
    )
    selection_sha = _sha256_text(selection_path)
    review_index_sha = _sha256_text(review_index_path)
    model_path = model_path.resolve()
    model_sha = _file_sha256(model_path)
    algorithm_version = "change_driven_v3_motion_gated_uncertainty"
    parameters = {
        "detector_stride": int(detector_stride),
        "detector_confidence": float(detector_confidence),
        "person_review_confidence": float(person_review_confidence),
        "motion_review_threshold": float(motion_review_threshold),
        "motion_disagreement_threshold": float(motion_disagreement_threshold),
        "box_change_review_threshold": float(box_change_review_threshold),
        "detector_imgsz": int(detector_imgsz),
        "device": device,
    }
    binding = {
        "algorithm_version": algorithm_version,
        "selection_sha256": selection_sha,
        "review_index_sha256": review_index_sha,
        "model": {"path": str(model_path), "sha256": model_sha},
        "parameters": parameters,
    }
    if output_path.is_file():
        existing = _read_json(output_path)
        if all(existing.get(key) == value for key, value in binding.items()):
            return {**existing, "reused": True}
        same_source = (
            existing.get("authoritative_for_truth") is False
            and existing.get("selection_sha256") == selection_sha
            and existing.get("review_index_sha256") == review_index_sha
            and existing.get("model") == {"path": str(model_path), "sha256": model_sha}
        )
        if not same_source:
            raise RuntimeError(f"refusing to overwrite differently bound review assist: {output_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("review-assist requires the project ultralytics dependency") from exc

    model = YOLO(str(model_path))
    review = _read_json(review_index_path)
    page_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []

    for segment in review.get("segments") or []:
        segment_id = str(segment.get("segment_id") or "")
        session_id = str(segment.get("session_id") or "")
        coverage_units = segment.get("review_units") or segment.get("pages") or []
        compact_units = bool(segment.get("review_units"))
        if not segment_id or not session_id or not coverage_units:
            raise RuntimeError(
                "review-assist requires segment/session/coverage metadata from exhaustive review"
            )

        first_frame = int(coverage_units[0]["first_frame"])
        last_frame = int(coverage_units[-1]["last_frame"])
        session_dir = media_root / session_id
        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release()
            cap_b.release()
            raise RuntimeError(f"could not open review-assist media for {segment_id}")
        try:
            fps = float(cap_a.get(cv2.CAP_PROP_FPS))
            if fps <= 0.0 or abs(fps - float(cap_b.get(cv2.CAP_PROP_FPS))) > 0.01:
                raise RuntimeError(f"unaligned review-assist saved FPS for {segment_id}")
            cap_a.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            previous_a = None
            previous_b = None
            previous_person_boxes: dict[str, tuple[float, float, float, float] | None] = {
                "A": None,
                "B": None,
            }
            previous_person_present: dict[str, bool] = {"A": False, "B": False}
            page_index = 0
            page_state = {
                "max_person_confidence": 0.0,
                "max_motion_score": 0.0,
                "max_person_box_change": 0.0,
                "presence_transition_count": 0,
                "detector_sampled_frames": 0,
                "motion_review_frame_count": 0,
                "motion_disagreement_frame_count": 0,
            }

            def finish_page(raw_page: Mapping[str, Any], state: Mapping[str, Any]) -> None:
                bucket = _review_assist_bucket(
                    max_person_confidence=float(state["max_person_confidence"]),
                    max_motion_score=float(state["max_motion_score"]),
                    max_person_box_change=float(state["max_person_box_change"]),
                    presence_transition_count=int(state["presence_transition_count"]),
                    detector_confidence=detector_confidence,
                    person_review_confidence=person_review_confidence,
                    motion_review_threshold=motion_review_threshold,
                    motion_disagreement_threshold=motion_disagreement_threshold,
                    box_change_review_threshold=box_change_review_threshold,
                )
                page_rows.append(
                    {
                        "page_id": f"{segment_id}:page_{local_page_number:03d}",
                        "review_unit_id": f"{segment_id}:page_{local_page_number:03d}",
                        "segment_id": segment_id,
                        "session_id": session_id,
                        "path": raw_page.get("path"),
                        "representation": "exact_source" if compact_units else "contact_sheet",
                        "first_frame": int(raw_page["first_frame"]),
                        "last_frame": int(raw_page["last_frame"]),
                        **state,
                        "bucket": bucket,
                    }
                )

            # Keep page numbering local to the segment without trusting the filename.
            local_page_number = 1

            for frame_index in range(first_frame, last_frame + 1):
                ok_a, frame_a = cap_a.read()
                ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    raise RuntimeError(f"could not decode review-assist frame {frame_index} for {segment_id}")

                gray_a = cv2.resize(
                    cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY),
                    (160, 90),
                    interpolation=cv2.INTER_AREA,
                )
                gray_b = cv2.resize(
                    cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY),
                    (160, 90),
                    interpolation=cv2.INTER_AREA,
                )
                motion_a = _motion_activity_score(previous_a, gray_a)
                motion_b = _motion_activity_score(previous_b, gray_b)
                previous_a, previous_b = gray_a, gray_b
                motion_score = max(motion_a, motion_b)

                person_confidence = 0.0
                person_box_change = 0.0
                presence_transitions = 0
                detector_sampled = (frame_index - first_frame) % detector_stride == 0
                if detector_sampled:
                    predict_kwargs: dict[str, Any] = {
                        "imgsz": detector_imgsz,
                        "conf": detector_confidence,
                        "classes": [0],
                        "verbose": False,
                    }
                    if device:
                        predict_kwargs["device"] = device
                    results = model.predict([frame_a, frame_b], **predict_kwargs)
                    confidences: list[float] = []
                    for camera_id, result, frame in zip(
                        ("A", "B"), results, (frame_a, frame_b), strict=True
                    ):
                        boxes = getattr(result, "boxes", None)
                        if boxes is not None and len(boxes):
                            confidences.extend(float(value) for value in boxes.conf.tolist())
                        strongest = _normalized_person_box(boxes, frame.shape)
                        current_confidence = 0.0 if strongest is None else float(strongest[0])
                        current_box = None if strongest is None else strongest[1]
                        current_present = current_confidence >= person_review_confidence
                        if current_present != previous_person_present[camera_id]:
                            presence_transitions += 1
                        if current_present and previous_person_present[camera_id]:
                            person_box_change = max(
                                person_box_change,
                                _person_box_change(previous_person_boxes[camera_id], current_box),
                            )
                        previous_person_present[camera_id] = current_present
                        previous_person_boxes[camera_id] = current_box if current_present else None
                    if confidences:
                        person_confidence = max(confidences)
                    page_state["detector_sampled_frames"] += 1

                page_state["max_person_confidence"] = max(
                    float(page_state["max_person_confidence"]), person_confidence
                )
                page_state["max_motion_score"] = max(float(page_state["max_motion_score"]), motion_score)
                page_state["max_person_box_change"] = max(
                    float(page_state["max_person_box_change"]), person_box_change
                )
                page_state["presence_transition_count"] += presence_transitions
                if motion_score >= motion_review_threshold:
                    page_state["motion_review_frame_count"] += 1
                if motion_score >= motion_disagreement_threshold:
                    page_state["motion_disagreement_frame_count"] += 1
                frame_rows.append(
                    {
                        "segment_id": segment_id,
                        "session_id": session_id,
                        "frame_index": frame_index,
                        "clip_time_seconds": round((frame_index - first_frame) / fps, 6),
                        "person_confidence": round(person_confidence, 6) if detector_sampled else None,
                        "person_box_change": round(person_box_change, 6) if detector_sampled else None,
                        "presence_transition_count": presence_transitions if detector_sampled else None,
                        "detector_sampled": detector_sampled,
                        "motion_score": round(motion_score, 6),
                    }
                )

                current_page = coverage_units[page_index]
                if frame_index == int(current_page["last_frame"]):
                    finish_page(current_page, page_state)
                    page_index += 1
                    local_page_number += 1
                    page_state = {
                        "max_person_confidence": 0.0,
                        "max_motion_score": 0.0,
                        "max_person_box_change": 0.0,
                        "presence_transition_count": 0,
                        "detector_sampled_frames": 0,
                        "motion_review_frame_count": 0,
                        "motion_disagreement_frame_count": 0,
                    }
            if page_index != len(coverage_units):
                raise RuntimeError(f"review-assist coverage ended early for {segment_id}")
        finally:
            cap_a.release()
            cap_b.release()

    bucket_rank = {"disagreement": 0, "review": 1, "uncertain": 2, "quiet": 3}
    review_order = [
        row["page_id"]
        for row in sorted(
            page_rows,
            key=lambda row: (
                bucket_rank[str(row["bucket"])],
                -max(
                    float(row["max_person_confidence"]) / max(person_review_confidence, 1e-9),
                    float(row["max_motion_score"]) / max(motion_review_threshold, 1e-9),
                    float(row["max_person_box_change"]) / max(box_change_review_threshold, 1e-9),
                ),
                str(row["segment_id"]),
                int(row["first_frame"]),
            ),
        )
    ]
    counts = {name: sum(1 for row in page_rows if row["bucket"] == name) for name in bucket_rank}
    agent_blocks = _agent_review_blocks(page_rows)
    payload = {
        "schema_version": 3,
        "purpose": "candidate-blind change-driven attention ordering for agent review units",
        "authoritative_for_truth": False,
        "truth_warning": (
            "Assist buckets never establish crossing absence. Candidate-blind review of every saved synchronized A/B "
            "pair is still required before negative truth may be frozen."
        ),
        **binding,
        "verified_exhaustive_review": {
            "reviewed_segment_count": evidence["reviewed_segment_count"],
            "verified_page_count": evidence["verified_page_count"],
            "verified_review_unit_count": evidence.get("verified_review_unit_count", 0),
            "verified_frame_count": evidence["verified_frame_count"],
        },
        "summary": {
            "review_unit_count": len(page_rows),
            "page_count": len(page_rows),
            "quiet_page_count": counts["quiet"],
            "review_page_count": counts["review"],
            "disagreement_page_count": counts["disagreement"],
            "uncertain_page_count": counts["uncertain"],
            "detector_sampled_frame_count": sum(int(row["detector_sampled_frames"]) for row in page_rows),
            "agent_review_block_count": len(agent_blocks),
            "collapsed_quiet_review_unit_count": sum(
                max(0, int(block["unit_count"]) - len(block["representative_review_unit_ids"]))
                for block in agent_blocks
                if block["bucket"] == "quiet"
            ),
        },
        "recommended_review_unit_order": review_order,
        "recommended_page_order": review_order,
        "agent_review_blocks": agent_blocks,
        "pages": page_rows,
        "frames": frame_rows,
    }
    _write_json(output_path, payload)
    return {**payload, "reused": False}



def _doorway_motion_candidates(
    trace: Sequence[tuple[float, float, float]],
    *,
    minimum_motion: float = 0.12,
    adaptive_quantile: float = 0.94,
    maximum_adaptive_threshold: float = 0.22,
    peak_cluster_gap_seconds: float = 0.8,
    pair_lag_seconds: float = 3.0,
    candidate_merge_seconds: float = 4.0,
    context_seconds: float = 2.0,
) -> dict[str, Any]:
    """Collapse cheap side-specific doorway motion into positive-review windows.

    This is deliberately a locator, not a detector and never evidence of
    crossing absence. A physical crossing tends to create a strong foreground
    burst beside the doorway in both fixed cameras within a few seconds. Pairing
    those bursts removes most empty footage without opening passage output or
    requiring a neural model.
    """

    if not trace:
        return {"thresholds": {"A": minimum_motion, "B": minimum_motion}, "candidates": [], "single_side_attention": []}
    if not 0.0 < adaptive_quantile < 1.0:
        raise ValueError("adaptive_quantile must be between 0 and 1")
    if min(minimum_motion, maximum_adaptive_threshold, peak_cluster_gap_seconds, pair_lag_seconds, candidate_merge_seconds, context_seconds) < 0.0:
        raise ValueError("positive-mine thresholds/windows must be non-negative")

    import numpy as np

    times = np.asarray([float(row[0]) for row in trace], dtype=float)
    values = {
        "A": np.asarray([float(row[1]) for row in trace], dtype=float),
        "B": np.asarray([float(row[2]) for row in trace], dtype=float),
    }
    thresholds = {
        side: max(
            float(minimum_motion),
            min(float(maximum_adaptive_threshold), float(np.quantile(series, adaptive_quantile))),
        )
        for side, series in values.items()
    }

    def clustered_peaks(side: str) -> list[dict[str, float | str]]:
        series = values[side]
        threshold = thresholds[side]
        peaks: list[dict[str, float | str]] = []
        cluster: list[int] = []
        for index, value in enumerate(series):
            if float(value) >= threshold:
                if cluster and float(times[index] - times[cluster[-1]]) > peak_cluster_gap_seconds:
                    best = max(cluster, key=lambda item: float(series[item]))
                    peaks.append({"side": side, "time_seconds": float(times[best]), "strength": float(series[best])})
                    cluster = []
                cluster.append(index)
            elif cluster:
                best = max(cluster, key=lambda item: float(series[item]))
                peaks.append({"side": side, "time_seconds": float(times[best]), "strength": float(series[best])})
                cluster = []
        if cluster:
            best = max(cluster, key=lambda item: float(series[item]))
            peaks.append({"side": side, "time_seconds": float(times[best]), "strength": float(series[best])})
        return peaks

    peaks_a = clustered_peaks("A")
    peaks_b = clustered_peaks("B")
    pair_options: list[dict[str, Any]] = []
    for ia, a in enumerate(peaks_a):
        for ib, b in enumerate(peaks_b):
            lag = abs(float(a["time_seconds"]) - float(b["time_seconds"]))
            if lag > pair_lag_seconds:
                continue
            strength = math.sqrt(float(a["strength"]) * float(b["strength"]))
            score = strength / (1.0 + 0.20 * lag)
            pair_options.append({"a_index": ia, "b_index": ib, "a": a, "b": b, "lag_seconds": lag, "score": score})
    pair_options.sort(key=lambda row: (-float(row["score"]), float(row["lag_seconds"])))

    used_a: set[int] = set()
    used_b: set[int] = set()
    paired: list[dict[str, Any]] = []
    for option in pair_options:
        ia = int(option["a_index"])
        ib = int(option["b_index"])
        if ia in used_a or ib in used_b:
            continue
        used_a.add(ia)
        used_b.add(ib)
        a = option["a"]
        b = option["b"]
        ta = float(a["time_seconds"])
        tb = float(b["time_seconds"])
        delta = ta - tb
        direction_hint = "entry" if delta >= 0.30 else "exit" if delta <= -0.30 else "unknown"
        center = (ta + tb) / 2.0
        paired.append(
            {
                "center_seconds": center,
                "window_seconds": [max(0.0, min(ta, tb) - context_seconds), max(ta, tb) + context_seconds],
                "direction_hint": direction_hint,
                "a_peak_seconds": ta,
                "b_peak_seconds": tb,
                "a_strength": float(a["strength"]),
                "b_strength": float(b["strength"]),
                "lag_seconds": float(option["lag_seconds"]),
                "rank_score": float(option["score"]),
            }
        )

    # Motion around one crossing can create several local peaks. Keep the
    # strongest paired window in each short temporal neighborhood. Close
    # followers remain together in one raw review window so the visual reviewer can label
    # every visible person without the locator inventing a count.
    paired.sort(key=lambda row: -float(row["rank_score"]))
    selected: list[dict[str, Any]] = []
    for row in paired:
        if any(abs(float(row["center_seconds"]) - float(other["center_seconds"])) <= candidate_merge_seconds for other in selected):
            continue
        selected.append(row)
    selected.sort(key=lambda row: float(row["center_seconds"]))
    for index, row in enumerate(selected, 1):
        row["candidate_id"] = f"C{index:03d}"
        row["candidate_type"] = "paired_motion"
        row["window_seconds"] = [round(float(value), 3) for value in row["window_seconds"]]
        for key in ("center_seconds", "a_peak_seconds", "b_peak_seconds", "a_strength", "b_strength", "lag_seconds", "rank_score"):
            row[key] = round(float(row[key]), 6)

    unpaired = [
        peak
        for index, peak in enumerate(peaks_a)
        if index not in used_a
    ] + [
        peak
        for index, peak in enumerate(peaks_b)
        if index not in used_b
    ]
    unpaired.sort(key=lambda row: -float(row["strength"]))
    return {
        "thresholds": {side: round(float(value), 6) for side, value in thresholds.items()},
        "peak_counts": {"A": len(peaks_a), "B": len(peaks_b)},
        "candidates": selected,
        "single_side_attention": [
            {
                "side": str(row["side"]),
                "time_seconds": round(float(row["time_seconds"]), 6),
                "strength": round(float(row["strength"]), 6),
            }
            for row in unpaired[:12]
        ],
    }


def _opposite_motion_near_attention(
    trace: Sequence[tuple[float, float, float]],
    *,
    side: str,
    time_seconds: float,
    radius_seconds: float,
) -> dict[str, float | str | None]:
    """Return opposite-camera motion as navigation/ranking metadata only.

    Bilateral production-pose evidence, not an arbitrary motion floor, gates
    single-side fallback promotion. This value remains useful for diagnosis and
    ranking but never establishes truth or crossing absence.
    """

    normalized_side = str(side).upper()
    if normalized_side not in {"A", "B"}:
        raise ValueError("attention side must be A or B")
    if radius_seconds < 0.0:
        raise ValueError("opposite-motion radius must be non-negative")
    opposite_side = "B" if normalized_side == "A" else "A"
    value_index = 2 if opposite_side == "B" else 1
    nearby = [
        row
        for row in trace
        if abs(float(row[0]) - float(time_seconds)) <= float(radius_seconds)
    ]
    if not nearby:
        return {
            "side": opposite_side,
            "strength": 0.0,
            "time_seconds": None,
        }
    strongest = max(nearby, key=lambda row: float(row[value_index]))
    return {
        "side": opposite_side,
        "strength": round(float(strongest[value_index]), 6),
        "time_seconds": round(float(strongest[0]), 6),
    }


def _bilateral_pose_fallback_candidate(
    attention: Mapping[str, Any],
    *,
    attention_pose_confidence: float,
    attention_pose_seconds: float | None,
    opposite_pose_confidence: float,
    opposite_pose_seconds: float | None,
    pose_review_confidence: float,
    pair_lag_seconds: float,
) -> dict[str, Any] | None:
    """Promote single-side motion only when production pose sees both cameras.

    The helper is deliberately navigation-only. It does not infer identity,
    direction, or truth. Requiring a person observation in both fixed doorway
    views prevents a passer-by visible on only one camera from becoming a
    prospective crossing candidate while retaining a recall path for slow or
    asymmetric crossings whose opposite-side motion is weak.
    """

    side = str(attention.get("side") or "").upper()
    if side not in {"A", "B"}:
        raise ValueError("attention side must be A or B")
    if not 0.0 <= pose_review_confidence <= 1.0:
        raise ValueError("pose_review_confidence must be between 0 and 1")
    if pair_lag_seconds < 0.0:
        raise ValueError("pair_lag_seconds must be non-negative")
    if attention_pose_confidence < pose_review_confidence or opposite_pose_confidence < pose_review_confidence:
        return None
    center = float(attention["time_seconds"])
    opposite_side = "B" if side == "A" else "A"
    return {
        "candidate_type": "bilateral_pose_on_single_side_motion",
        "center_seconds": round(center, 6),
        "window_seconds": [
            round(max(0.0, center - pair_lag_seconds), 3),
            round(center + pair_lag_seconds, 3),
        ],
        "direction_hint": "unknown",
        "attention_side": side,
        "motion_strength": round(float(attention["strength"]), 6),
        "opposite_motion_side": str(attention.get("opposite_motion_side") or opposite_side),
        "opposite_motion_strength": round(float(attention.get("opposite_motion_strength") or 0.0), 6),
        "opposite_motion_seconds": attention.get("opposite_motion_seconds"),
        "attention_pose_person_confidence": round(float(attention_pose_confidence), 6),
        "attention_pose_seconds": None if attention_pose_seconds is None else round(float(attention_pose_seconds), 6),
        "opposite_pose_side": opposite_side,
        "opposite_pose_person_confidence": round(float(opposite_pose_confidence), 6),
        "opposite_pose_seconds": None if opposite_pose_seconds is None else round(float(opposite_pose_seconds), 6),
        "rank_score": round(
            float(attention["strength"])
            * math.sqrt(float(attention_pose_confidence) * float(opposite_pose_confidence)),
            6,
        ),
    }


def _pose_presence_segments(
    trace: Sequence[tuple[float, float]],
    *,
    minimum_confidence: float,
    maximum_gap_seconds: float,
) -> list[dict[str, float]]:
    """Group sparse pose observations into anonymous camera-presence segments."""

    if not 0.0 <= minimum_confidence <= 1.0:
        raise ValueError("minimum_confidence must be between 0 and 1")
    if maximum_gap_seconds < 0.0:
        raise ValueError("maximum_gap_seconds must be non-negative")
    hits = sorted(
        (float(seconds), float(confidence))
        for seconds, confidence in trace
        if float(confidence) >= minimum_confidence
    )
    groups: list[list[tuple[float, float]]] = []
    for hit in hits:
        if not groups or hit[0] - groups[-1][-1][0] > maximum_gap_seconds:
            groups.append([])
        groups[-1].append(hit)
    segments: list[dict[str, float]] = []
    for group in groups:
        peak_seconds, peak_confidence = max(group, key=lambda row: row[1])
        segments.append(
            {
                "start_seconds": round(group[0][0], 6),
                "end_seconds": round(group[-1][0], 6),
                "max_person_confidence": round(peak_confidence, 6),
                "max_confidence_seconds": round(peak_seconds, 6),
            }
        )
    return segments


def _bilateral_pose_transition_candidates(
    trace_a: Sequence[tuple[float, float]],
    trace_b: Sequence[tuple[float, float]],
    *,
    minimum_confidence: float,
    sample_rate_hz: float,
    pair_lag_seconds: float,
    clip_duration_seconds: float,
    candidate_merge_seconds: float = 4.0,
) -> dict[str, Any]:
    """Find review windows where anonymous pose presence transfers cameras.

    This is a candidate-blind navigation aid only. It intentionally does not
    associate identities or assign entry/exit truth. Requiring one camera's
    presence segment to end near the other camera's start rejects concurrent
    static occupants better than merely asking whether both cameras contain a
    person somewhere in the same broad time window.
    """

    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")
    if pair_lag_seconds < 0.0:
        raise ValueError("pair_lag_seconds must be non-negative")
    if clip_duration_seconds <= 0.0:
        raise ValueError("clip_duration_seconds must be positive")
    if candidate_merge_seconds < 0.0:
        raise ValueError("candidate_merge_seconds must be non-negative")
    sample_interval_seconds = 1.0 / sample_rate_hz
    segments_a = _pose_presence_segments(
        trace_a,
        minimum_confidence=minimum_confidence,
        maximum_gap_seconds=sample_interval_seconds * 1.5,
    )
    segments_b = _pose_presence_segments(
        trace_b,
        minimum_confidence=minimum_confidence,
        maximum_gap_seconds=sample_interval_seconds * 1.5,
    )
    overlap_tolerance_seconds = sample_interval_seconds * 1.5
    proposed: list[dict[str, Any]] = []
    for segment_a in segments_a:
        for segment_b in segments_b:
            boundaries = [
                (
                    float(segment_b["start_seconds"]) - float(segment_a["end_seconds"]),
                    float(segment_a["end_seconds"]),
                    float(segment_b["start_seconds"]),
                ),
                (
                    float(segment_a["start_seconds"]) - float(segment_b["end_seconds"]),
                    float(segment_b["end_seconds"]),
                    float(segment_a["start_seconds"]),
                ),
            ]
            valid = [
                boundary
                for boundary in boundaries
                if -overlap_tolerance_seconds <= boundary[0] <= pair_lag_seconds
            ]
            if not valid:
                continue
            gap_seconds, first_boundary, second_boundary = min(valid, key=lambda row: abs(row[0]))
            center_seconds = (first_boundary + second_boundary) / 2.0
            # A candidate needs a complete review window. Clip-edge transitions
            # are censored because one side of the physical event may be absent.
            if center_seconds - pair_lag_seconds < 0.0:
                continue
            if center_seconds + pair_lag_seconds >= clip_duration_seconds:
                continue
            proposed.append(
                {
                    "candidate_type": "bilateral_pose_transition_scan",
                    "center_seconds": round(center_seconds, 6),
                    "window_seconds": [
                        round(center_seconds - pair_lag_seconds, 3),
                        round(center_seconds + pair_lag_seconds, 3),
                    ],
                    "direction_hint": "unknown",
                    "transition_gap_seconds": round(gap_seconds, 6),
                    "a_presence_segment": dict(segment_a),
                    "b_presence_segment": dict(segment_b),
                    "rank_score": round(
                        math.sqrt(
                            float(segment_a["max_person_confidence"])
                            * float(segment_b["max_person_confidence"])
                        ),
                        6,
                    ),
                }
            )
    proposed.sort(key=lambda row: -float(row["rank_score"]))
    selected: list[dict[str, Any]] = []
    for row in proposed:
        if any(
            abs(float(row["center_seconds"]) - float(other["center_seconds"])) <= candidate_merge_seconds
            for other in selected
        ):
            continue
        selected.append(row)
    selected.sort(key=lambda row: float(row["center_seconds"]))
    return {
        "segments": {"A": segments_a, "B": segments_b},
        "candidates": selected,
    }


def _scan_bilateral_pose_transitions(
    session_dir: Path,
    pose_model: Any,
    *,
    doorway_fraction: float,
    minimum_confidence: float,
    pair_lag_seconds: float,
    sample_rate_hz: float,
) -> dict[str, Any]:
    """Run sparse production-pose review navigation over both doorway crops."""

    cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
    cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release(); cap_b.release()
        raise RuntimeError(f"could not open pose-transition scan media: {session_dir.name}")
    trace: dict[str, list[tuple[float, float]]] = {"A": [], "B": []}
    frames: list[Any] = []
    owners: list[tuple[str, float]] = []

    def flush() -> None:
        if not frames:
            return
        results = pose_model.predict(
            frames,
            imgsz=320,
            conf=max(0.01, min(minimum_confidence * 0.5, 0.10)),
            classes=[0],
            verbose=False,
        )
        for (side, seconds), result in zip(owners, results, strict=True):
            boxes = getattr(result, "boxes", None)
            confidence = (
                max(float(value) for value in boxes.conf.tolist())
                if boxes is not None and len(boxes)
                else 0.0
            )
            trace[side].append((seconds, confidence))
        frames.clear()
        owners.clear()

    try:
        fps = float(cap_a.get(cv2.CAP_PROP_FPS))
        fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or abs(fps - fps_b) > 0.01:
            raise RuntimeError(f"unaligned pose-transition saved FPS for {session_dir.name}")
        frame_count = min(int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT)))
        if frame_count <= 0:
            raise RuntimeError(f"pose-transition media has no synchronized frames for {session_dir.name}")
        last_seconds = (frame_count - 1) / fps
        sample_count = int(math.floor(last_seconds * sample_rate_hz)) + 1
        sample_indices = {
            min(frame_count - 1, max(0, int(round(index * fps / sample_rate_hz))))
            for index in range(sample_count)
        }
        for frame_index in range(frame_count):
            ok_a, frame_a = cap_a.read(); ok_b, frame_b = cap_b.read()
            if not ok_a or not ok_b or frame_a is None or frame_b is None:
                raise RuntimeError(f"could not decode pose-transition frame {frame_index} for {session_dir.name}")
            if frame_index not in sample_indices:
                continue
            seconds = frame_index / fps
            width_a = frame_a.shape[1]
            width_b = frame_b.shape[1]
            frames.extend(
                [
                    frame_a[:, : max(1, int(round(width_a * doorway_fraction)))],
                    frame_b[:, min(width_b - 1, int(round(width_b * (1.0 - doorway_fraction)))) :],
                ]
            )
            owners.extend([("A", seconds), ("B", seconds)])
            if len(frames) >= 128:
                flush()
        flush()
        result = _bilateral_pose_transition_candidates(
            trace["A"],
            trace["B"],
            minimum_confidence=minimum_confidence,
            sample_rate_hz=sample_rate_hz,
            pair_lag_seconds=pair_lag_seconds,
            clip_duration_seconds=frame_count / fps,
        )
        return {
            "sample_rate_hz": sample_rate_hz,
            "sampled_pair_count": len(trace["A"]),
            "segments": result["segments"],
            "candidates": result["candidates"],
        }
    finally:
        cap_a.release(); cap_b.release()


def _truth_reviewed_sessions_for_selection(selection_path: Path) -> set[str]:
    """Return sessions that are no longer candidate-blind for this selection."""

    selection_sha = _sha256_text(selection_path)
    reviewed: set[str] = set()
    for path in selection_path.parent.glob("*.json"):
        if path == selection_path:
            continue
        try:
            payload = _read_json(path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        selection_ref = payload.get("selection")
        if not isinstance(selection_ref, Mapping) or str(selection_ref.get("sha256") or "") != selection_sha:
            continue
        if not bool(payload.get("truth_frozen_before_live_output_review")):
            continue
        for row in payload.get("reviewed_segments") or []:
            if isinstance(row, Mapping) and row.get("session_id"):
                reviewed.add(str(row["session_id"]))
    return reviewed


def _render_positive_mine_sheet(
    media_root: Path,
    session_id: str,
    candidate: Mapping[str, Any],
    output_path: Path,
    *,
    sample_count: int = 12,
    columns: int = 4,
) -> None:
    import numpy as np

    start, finish = [float(value) for value in candidate["window_seconds"]]
    if finish <= start or sample_count <= 0 or columns <= 0:
        raise ValueError("invalid positive-mine review sheet window/layout")
    cap_a = cv2.VideoCapture(str(media_root / session_id / "camera_a.mp4"))
    cap_b = cv2.VideoCapture(str(media_root / session_id / "camera_b.mp4"))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release(); cap_b.release()
        raise RuntimeError(f"could not open positive-mine media for {session_id}")
    try:
        fps = float(cap_a.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or abs(fps - float(cap_b.get(cv2.CAP_PROP_FPS))) > 0.01:
            raise RuntimeError(f"unaligned positive-mine saved FPS for {session_id}")
        frame_count = min(
            int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        if frame_count <= 0:
            raise RuntimeError(f"positive-mine media has no synchronized frames for {session_id}")
        last_frame_index = frame_count - 1
        sample_times = np.linspace(start, finish, sample_count)
        tiles = []
        for seconds in sample_times:
            requested_frame_index = max(0, int(round(float(seconds) * fps)))
            frame_index = min(last_frame_index, requested_frame_index)
            cap_a.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok_a, frame_a = cap_a.read(); ok_b, frame_b = cap_b.read()
            if not ok_a or not ok_b or frame_a is None or frame_b is None:
                raise RuntimeError(f"could not decode positive-mine frame {frame_index} for {session_id}")
            sampled_seconds = frame_index / fps
            time_label = f"t={float(seconds):.2f}s"
            if frame_index != requested_frame_index:
                time_label += f" -> {sampled_seconds:.2f}s clip end"
            tiles.append(
                _render_review_pair_tile(
                    frame_a,
                    frame_b,
                    header_lines=[
                        f"{candidate['candidate_id']}  {time_label}",
                        f"hint={candidate['direction_hint']} (locator only)",
                    ],
                    camera_width=320,
                    tile_height=204,
                )
            )
        rows = int(math.ceil(len(tiles) / columns))
        sheet = np.zeros((rows * 204, columns * 640, 3), dtype=np.uint8)
        for index, tile in enumerate(tiles):
            row, column = divmod(index, columns)
            sheet[row * 204:(row + 1) * 204, column * 640:(column + 1) * 640] = tile
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), sheet):
            raise RuntimeError(f"could not write positive-mine review sheet: {output_path}")
    finally:
        cap_a.release(); cap_b.release()


def build_positive_mine(
    selection_path: Path,
    media_root: Path,
    output_dir: Path,
    *,
    session_ids: Sequence[str],
    sample_stride: int = 3,
    doorway_fraction: float = 0.38,
    minimum_motion: float = 0.12,
    pair_lag_seconds: float = 3.0,
    pose_fallback_model: Path | None = None,
    pose_review_confidence: float = 0.15,
    pose_scan_rate_hz: float = 2.0,
    allow_preservation_scout: bool = False,
) -> dict[str, Any]:
    """Build fast candidate-blind doorway-crossing review windows.

    Only frozen A/B video is opened. The result may discover positive crossings
    but is intentionally incapable of proving absence or supporting precision.
    Explicit session IDs are required so a partially spent batch cannot be
    accidentally re-presented as blind.
    """

    if sample_stride <= 0:
        raise ValueError("sample_stride must be positive")
    if not 0.0 <= pose_review_confidence <= 1.0:
        raise ValueError("pose_review_confidence must be between 0 and 1")
    if pose_scan_rate_hz <= 0.0:
        raise ValueError("pose_scan_rate_hz must be positive")
    if pose_fallback_model is not None and not pose_fallback_model.is_file():
        raise FileNotFoundError(f"positive-mine pose fallback model is missing: {pose_fallback_model}")
    if not 0.05 <= doorway_fraction <= 0.9:
        raise ValueError("doorway_fraction must be between 0.05 and 0.9")
    requested = [str(value) for value in session_ids if str(value)]
    if not requested:
        raise RuntimeError("positive-mine requires explicit --session-id values")
    if len(requested) != len(set(requested)):
        raise RuntimeError("positive-mine session IDs must be unique")

    selection = _read_json(selection_path)
    policy = selection.get("selection_policy") or {}
    if not bool(policy.get("validation_audit_only")):
        raise RuntimeError("positive-mine is restricted to frozen validation-audit selections")
    preservation_only = bool(policy.get("preservation_only"))
    if preservation_only and not allow_preservation_scout:
        raise RuntimeError("positive-mine requires an explicit review/positive-discovery selection, not preservation-only media")
    selected_rows = {
        str(row.get("session_id") or ""): row
        for row in selection.get("selected_media") or []
        if isinstance(row, Mapping) and row.get("session_id")
    }
    unknown = sorted(set(requested) - set(selected_rows))
    if unknown:
        raise RuntimeError(f"positive-mine sessions are outside the frozen selection: {unknown}")
    if preservation_only:
        status = audit_status(selection_path.parent)
        preserved_unselected = {
            str(row.get("session_id") or "")
            for row in status.get("review_backlog_sessions") or []
            if isinstance(row, Mapping) and row.get("session_id")
        }
        no_longer_blind = sorted(set(requested) - preserved_unselected)
        if no_longer_blind:
            raise RuntimeError(
                "positive-scout requires sessions that are still globally preserved-unselected: "
                + ", ".join(no_longer_blind)
            )
    else:
        already_reviewed = sorted(set(requested) & _truth_reviewed_sessions_for_selection(selection_path))
        if already_reviewed:
            raise RuntimeError(f"positive-mine refuses sessions whose truth boundary was already crossed: {already_reviewed}")

    verify_plan = {"selected_media": [selected_rows[session_id] for session_id in requested]}
    verification = verify_truth_media(verify_plan, media_root)
    if not bool(verification.get("passed")):
        raise RuntimeError(f"positive-mine frozen-media verification failed: {verification['mismatches'][:5]}")

    pose_model = None
    pose_model_ref = None
    if pose_fallback_model is not None:
        pose_fallback_model = pose_fallback_model.resolve()
        pose_model_ref = {"path": str(pose_fallback_model), "sha256": _file_sha256(pose_fallback_model)}
    parameters = {
        "sample_stride": sample_stride,
        "doorway_fraction": doorway_fraction,
        "minimum_motion": minimum_motion,
        "pair_lag_seconds": pair_lag_seconds,
        "motion_score": "top 5% grayscale absdiff mean / 255 on doorway-adjacent crop",
        "model_used": pose_fallback_model is not None,
        "pose_review_confidence": pose_review_confidence if pose_fallback_model is not None else None,
        "pose_scan_rate_hz": pose_scan_rate_hz if pose_fallback_model is not None else None,
        "pose_fallback_model": pose_model_ref,
    }
    index_path = output_dir / "index.json"
    incomplete_marker = output_dir / ".positive_mine_incomplete"
    if index_path.is_file():
        existing = _read_json(index_path)
        existing_sessions = [
            row for row in existing.get("sessions") or [] if isinstance(row, Mapping)
        ]
        existing_session_ids = [str(row.get("session_id") or "") for row in existing_sessions]
        requested_session_set = set(requested)
        session_scope_reusable = (
            requested_session_set.issubset(existing_session_ids)
            if preservation_only
            else existing_session_ids == requested
        )
        reusable = (
            str((existing.get("selection") or {}).get("sha256") or "") == _sha256_text(selection_path)
            and existing.get("parameters") == parameters
            and len(existing_sessions) == len(existing.get("sessions") or [])
            and session_scope_reusable
            and existing.get("candidate_output_opened") is False
            and existing.get("authoritative_for_crossing_absence") is False
        )
        selected_existing_sessions = [
            next(row for row in existing_sessions if str(row.get("session_id") or "") == session_id)
            for session_id in requested
        ] if reusable else []
        if reusable:
            for session in selected_existing_sessions:
                for candidate in session.get("candidates") or []:
                    if not isinstance(candidate, Mapping):
                        reusable = False
                        break
                    sheet = candidate.get("review_sheet") or {}
                    path = Path(str(sheet.get("path") or ""))
                    expected_sha = str(sheet.get("sha256") or "").lower()
                    if not path.is_file() or not expected_sha or _file_sha256(path) != expected_sha:
                        reusable = False
                        break
                if not reusable:
                    break
        if reusable:
            incomplete_marker.unlink(missing_ok=True)
            candidate_window_count = sum(
                len(session.get("candidates") or []) for session in selected_existing_sessions
            )
            return {
                **existing,
                "summary": {
                    "session_count": len(selected_existing_sessions),
                    "candidate_window_count": candidate_window_count,
                },
                "sessions": selected_existing_sessions,
                "reused": True,
                "cache_session_count": len(existing_sessions),
            }
        raise RuntimeError(
            f"positive-mine output contains stale or differently bound evidence: {output_dir}"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        if incomplete_marker.is_file():
            # Review sheets are navigation-only and are not truth or candidate
            # output. A previous interrupted build is therefore safe to discard
            # only when our explicit incomplete marker proves this harness owns
            # the directory. Unknown non-empty directories still fail closed.
            shutil.rmtree(output_dir)
        else:
            raise RuntimeError(
                f"positive-mine output directory exists without a reusable index: {output_dir}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    incomplete_marker.write_text(
        "positive-mine navigation cache build incomplete\n",
        encoding="utf-8",
    )
    if pose_fallback_model is not None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("positive-mine pose fallback requires the project ultralytics dependency") from exc
        pose_model = YOLO(str(pose_fallback_model))

    session_results: list[dict[str, Any]] = []
    total_candidates = 0
    for session_id in requested:
        session_dir = media_root / session_id
        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release(); cap_b.release()
            raise RuntimeError(f"could not open positive-mine media for {session_id}")
        trace: list[tuple[float, float, float]] = []
        try:
            fps = float(cap_a.get(cv2.CAP_PROP_FPS))
            fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
            if fps <= 0.0 or abs(fps - fps_b) > 0.01:
                raise RuntimeError(f"unaligned positive-mine saved FPS for {session_id}")
            frame_count = min(int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT)))
            previous_a = None
            previous_b = None
            for frame_index in range(frame_count):
                ok_a, frame_a = cap_a.read(); ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    raise RuntimeError(f"could not decode positive-mine frame {frame_index} for {session_id}")
                if frame_index % sample_stride:
                    continue
                height_a, width_a = frame_a.shape[:2]
                height_b, width_b = frame_b.shape[:2]
                roi_a = frame_a[:, : max(1, int(round(width_a * doorway_fraction)))]
                roi_b = frame_b[:, min(width_b - 1, int(round(width_b * (1.0 - doorway_fraction)))) :]
                gray_a = cv2.resize(cv2.cvtColor(roi_a, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA)
                gray_b = cv2.resize(cv2.cvtColor(roi_b, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA)
                motion_a = _motion_activity_score(previous_a, gray_a)
                motion_b = _motion_activity_score(previous_b, gray_b)
                previous_a, previous_b = gray_a, gray_b
                trace.append((frame_index / fps, motion_a, motion_b))
        finally:
            cap_a.release(); cap_b.release()

        mined = _doorway_motion_candidates(
            trace,
            minimum_motion=minimum_motion,
            pair_lag_seconds=pair_lag_seconds,
        )
        session_output_dir = output_dir / session_id
        candidates = list(mined["candidates"])
        pose_promoted: list[dict[str, Any]] = []
        if pose_model is not None and mined["single_side_attention"]:
            probe_cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
            probe_cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
            if not probe_cap_a.isOpened() or not probe_cap_b.isOpened():
                probe_cap_a.release(); probe_cap_b.release()
                raise RuntimeError(f"could not open positive-mine pose fallback media for {session_id}")
            try:
                probes: list[Any] = []
                owners: list[tuple[int, str, float]] = []
                raw_attention = list(mined["single_side_attention"])
                for owner_index, attention in enumerate(raw_attention):
                    side = str(attention["side"])
                    center = float(attention["time_seconds"])
                    opposite = _opposite_motion_near_attention(
                        trace,
                        side=side,
                        time_seconds=center,
                        radius_seconds=pair_lag_seconds,
                    )
                    attention["opposite_motion_side"] = str(opposite["side"])
                    attention["opposite_motion_strength"] = float(opposite["strength"])
                    attention["opposite_motion_seconds"] = opposite["time_seconds"]
                    # Cover the full legal cross-camera lag window. Seven
                    # evenly spaced probes per camera are enough to catch a
                    # slow/asymmetric transition without turning this cheap
                    # navigation path into full-video pose inference.
                    offsets = [
                        -pair_lag_seconds + (2.0 * pair_lag_seconds * index / 6.0)
                        for index in range(7)
                    ]
                    for probe_side in ("A", "B"):
                        cap = probe_cap_a if probe_side == "A" else probe_cap_b
                        for offset in offsets:
                            seconds = max(0.0, center + float(offset))
                            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(seconds * fps))))
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                continue
                            frame_width = frame.shape[1]
                            crop = (
                                frame[:, : max(1, int(round(frame_width * doorway_fraction)))]
                                if probe_side == "A"
                                else frame[:, min(frame_width - 1, int(round(frame_width * (1.0 - doorway_fraction)))) :]
                            )
                            probes.append(crop)
                            owners.append((owner_index, probe_side, seconds))
                max_confidence = [{"A": (0.0, None), "B": (0.0, None)} for _ in raw_attention]
                if probes:
                    results = pose_model.predict(
                        probes,
                        imgsz=320,
                        conf=max(0.01, min(pose_review_confidence * 0.5, 0.10)),
                        classes=[0],
                        verbose=False,
                    )
                    for (owner_index, probe_side, seconds), result in zip(owners, results, strict=True):
                        boxes = getattr(result, "boxes", None)
                        if boxes is not None and len(boxes):
                            confidence = max(float(value) for value in boxes.conf.tolist())
                            if confidence > float(max_confidence[owner_index][probe_side][0]):
                                max_confidence[owner_index][probe_side] = (confidence, seconds)
                for attention, confidences in zip(raw_attention, max_confidence, strict=True):
                    side = str(attention["side"])
                    opposite_side = "B" if side == "A" else "A"
                    attention_confidence, attention_seconds = confidences[side]
                    opposite_confidence, opposite_seconds = confidences[opposite_side]
                    attention["pose_person_confidence"] = round(float(attention_confidence), 6)
                    attention["opposite_pose_person_confidence"] = round(float(opposite_confidence), 6)
                    center = float(attention["time_seconds"])
                    if any(abs(center - float(row["center_seconds"])) <= 4.0 for row in candidates):
                        continue
                    promoted = _bilateral_pose_fallback_candidate(
                        attention,
                        attention_pose_confidence=float(attention_confidence),
                        attention_pose_seconds=attention_seconds,
                        opposite_pose_confidence=float(opposite_confidence),
                        opposite_pose_seconds=opposite_seconds,
                        pose_review_confidence=pose_review_confidence,
                        pair_lag_seconds=pair_lag_seconds,
                    )
                    if promoted is None:
                        continue
                    promoted["candidate_id"] = f"P{len(pose_promoted) + 1:03d}"
                    pose_promoted.append(promoted)
            finally:
                probe_cap_a.release(); probe_cap_b.release()
            pose_promoted.sort(key=lambda row: float(row["center_seconds"]))
            candidates.extend(pose_promoted)
            candidates.sort(key=lambda row: float(row["center_seconds"]))

        pose_transition_scan: dict[str, Any] | None = None
        pose_transition_candidates: list[dict[str, Any]] = []
        if pose_model is not None:
            pose_transition_scan = _scan_bilateral_pose_transitions(
                session_dir,
                pose_model,
                doorway_fraction=doorway_fraction,
                minimum_confidence=pose_review_confidence,
                pair_lag_seconds=pair_lag_seconds,
                sample_rate_hz=pose_scan_rate_hz,
            )
            for transition in pose_transition_scan["candidates"]:
                center = float(transition["center_seconds"])
                if any(abs(center - float(row["center_seconds"])) <= 4.0 for row in candidates):
                    continue
                transition = dict(transition)
                transition["candidate_id"] = f"S{len(pose_transition_candidates) + 1:03d}"
                pose_transition_candidates.append(transition)
            candidates.extend(pose_transition_candidates)
            candidates.sort(key=lambda row: float(row["center_seconds"]))

        for candidate in candidates:
            sheet_path = session_output_dir / f"{candidate['candidate_id']}.jpg"
            _render_positive_mine_sheet(media_root, session_id, candidate, sheet_path)
            candidate["review_sheet"] = {
                "path": str(sheet_path),
                "sha256": _file_sha256(sheet_path),
            }
        total_candidates += len(candidates)
        session_results.append(
            {
                "session_id": session_id,
                "saved_fps": round(fps, 6),
                "sample_stride": sample_stride,
                "sample_rate_hz": round(fps / sample_stride, 6),
                "doorway_crop": {
                    "A_inside": f"left {doorway_fraction:.3f} frame fraction",
                    "B_outside": f"right {doorway_fraction:.3f} frame fraction",
                },
                "trace_sample_count": len(trace),
                **mined,
                "pose_promoted_candidate_count": len(pose_promoted),
                "pose_transition_scan": pose_transition_scan,
                "pose_transition_candidate_count": len(pose_transition_candidates),
                "candidates": candidates,
            }
        )

    payload = {
        "schema_version": 1,
        "purpose": (
            "candidate-blind preserved-unselected audit positive-crossing scout"
            if preservation_only
            else "candidate-blind cheap doorway-motion positive-crossing locator"
        ),
        "selection": {"path": str(selection_path), "sha256": _sha256_text(selection_path)},
        "source_artifact_role": "preservation_only" if preservation_only else "review_or_positive_discovery_selection",
        "changes_prospective_selection_state": False,
        "candidate_output_opened": False,
        "authoritative_for_crossing_absence": False,
        "positive_crossing_may_be_labeled_from_visible_media": True,
        "truth_warning": "Candidate windows are navigation only. Candidate-blind raw A/B visual review must confirm each crossing; zero candidates never proves crossing absence.",
        "media_verification": verification,
        "parameters": parameters,
        "summary": {"session_count": len(session_results), "candidate_window_count": total_candidates},
        "sessions": session_results,
        "reused": False,
    }
    _write_json(index_path, payload)
    incomplete_marker.unlink(missing_ok=True)
    return payload

def review_progress(
    review_index_path: Path,
    progress_path: Path,
    marks: Sequence[str] = (),
    mark_segments: Sequence[str] = (),
    displayed_marks: Sequence[str] = (),
    displayed_segments: Sequence[str] = (),
) -> dict[str, Any]:
    """Maintain a disposable, SHA-bound resume checklist for visual review units.

    The checklist is reviewer-neutral. Coding agents normally inspect the
    rendered page path returned in ``next_review_unit``; a desktop reviewer may
    instead use the sequential player. Truth freeze deliberately requires a
    separate explicit attestation, so marking a unit here is not truth by itself.
    """

    index = _read_json(review_index_path)
    index_sha = _sha256_text(review_index_path)
    canonical: list[dict[str, Any]] = []
    known_ids: set[str] = set()
    page_ids_by_segment: dict[str, list[str]] = {}
    for segment in index.get("segments") or []:
        if not isinstance(segment, Mapping):
            continue
        segment_id = str(segment.get("segment_id") or "")
        segment_page_ids = page_ids_by_segment.setdefault(segment_id, [])
        source_units = segment.get("review_units") or segment.get("pages") or []
        compact_units = bool(segment.get("review_units"))
        for page_number, page in enumerate(source_units, 1):
            if not isinstance(page, Mapping):
                continue
            page_id = f"{segment_id}:page_{page_number:03d}"
            known_ids.add(page_id)
            segment_page_ids.append(page_id)
            canonical.append(
                {
                    "page_id": page_id,
                    "segment_id": segment_id,
                    "page_number": page_number,
                    "first_frame": int(page.get("first_frame") or 0),
                    "last_frame": int(page.get("last_frame") or 0),
                    "sha256": str(page.get("sha256") or ""),
                    "path": str(page.get("path") or ""),
                    "first_clip_time_seconds": page.get("first_clip_time_seconds"),
                    "last_clip_time_seconds": page.get("last_clip_time_seconds"),
                    "representation": "exact_source" if compact_units else "contact_sheet",
                }
            )
    if not canonical:
        raise RuntimeError("review index contains no exhaustive review units")

    reviewed: set[str] = set()
    displayed: set[str] = set()
    progress_existed = progress_path.is_file()
    migrated_legacy = False
    if progress_existed:
        existing = _read_json(progress_path)
        if str(existing.get("review_index_sha256") or "") != index_sha:
            raise RuntimeError("review progress is bound to a different review index SHA")
        if int(existing.get("schema_version") or 1) >= 2:
            reviewed = {
                str(value)
                for value in existing.get("reviewed_page_ids") or []
                if str(value) in known_ids
            }
            displayed = {
                str(value)
                for value in existing.get("displayed_page_ids") or []
                if str(value) in known_ids
            }
        else:
            # Schema v1 was written by the GUI player when a page had merely
            # been displayed. It never proved that a reviewer actually looked
            # at the pixels. Preserve that useful playback-resume information,
            # but migrate it conservatively as displayed-only.
            displayed = {
                str(value)
                for value in existing.get("reviewed_page_ids") or []
                if str(value) in known_ids
            }
            reviewed = set()
            migrated_legacy = True

    requested_marks = {str(value) for value in marks if str(value)}
    requested_segments = {str(value) for value in mark_segments if str(value)}
    requested_displayed_marks = {str(value) for value in displayed_marks if str(value)}
    requested_displayed_segments = {str(value) for value in displayed_segments if str(value)}
    unknown_segments = sorted(requested_segments - set(page_ids_by_segment))
    if unknown_segments:
        raise RuntimeError(f"unknown review segment ids: {unknown_segments}")
    unknown_displayed_segments = sorted(requested_displayed_segments - set(page_ids_by_segment))
    if unknown_displayed_segments:
        raise RuntimeError(f"unknown displayed review segment ids: {unknown_displayed_segments}")
    for segment_id in requested_segments:
        requested_marks.update(page_ids_by_segment[segment_id])
    for segment_id in requested_displayed_segments:
        requested_displayed_marks.update(page_ids_by_segment[segment_id])
    unknown = sorted(requested_marks - known_ids)
    if unknown:
        raise RuntimeError(f"unknown review page ids: {unknown}")
    unknown_displayed = sorted(requested_displayed_marks - known_ids)
    if unknown_displayed:
        raise RuntimeError(f"unknown displayed review page ids: {unknown_displayed}")
    new_marks = requested_marks - reviewed
    new_displayed = requested_displayed_marks - displayed
    reviewed.update(requested_marks)
    # A visual review necessarily means the page was also displayed/inspected.
    displayed.update(requested_marks)
    displayed.update(requested_displayed_marks)
    pending = [row["page_id"] for row in canonical if row["page_id"] not in reviewed]
    pending_display = [row["page_id"] for row in canonical if row["page_id"] not in displayed]
    pending_set = set(pending)
    pending_display_set = set(pending_display)
    payload = {
        "schema_version": 2,
        "purpose": "disposable reviewer resume checklist for exhaustive review units",
        "authoritative_for_truth": False,
        "review_index": str(review_index_path),
        "review_index_sha256": index_sha,
        "review_unit_count": len(canonical),
        "reviewed_review_unit_count": len(reviewed),
        "pending_review_unit_count": len(pending),
        "displayed_review_unit_count": len(displayed),
        "pending_display_review_unit_count": len(pending_display),
        "page_count": len(canonical),
        "reviewed_page_count": len(reviewed),
        "pending_page_count": len(pending),
        "displayed_page_count": len(displayed),
        "pending_display_page_count": len(pending_display),
        "complete": not pending,
        "visual_review_complete": not pending,
        "display_complete": not pending_display,
        "changed": (not progress_existed) or migrated_legacy or bool(new_marks) or bool(new_displayed),
        "reviewed_review_unit_ids": sorted(reviewed),
        "pending_review_unit_ids": pending,
        "reviewed_page_ids": sorted(reviewed),
        "pending_page_ids": pending,
        "displayed_review_unit_ids": sorted(displayed),
        "pending_display_review_unit_ids": pending_display,
        "displayed_page_ids": sorted(displayed),
        "pending_display_page_ids": pending_display,
        "review_units": canonical,
        "pages": canonical,
        "next_review_unit": next(
            (row for row in canonical if row["page_id"] in pending_set),
            None,
        ),
        "next_display_unit": next(
            (row for row in canonical if row["page_id"] in pending_display_set),
            None,
        ),
        "reviewer_guidance": (
            "Inspect the next contact-sheet image directly. Mark the unit only after visually checking all synchronized A/B tiles. "
            "If any transition is ambiguous, use `dev.ps1 validate video zoom` on that short source-time range. "
            "A completed checklist is still non-authoritative until freeze-exhaustive explicitly attests the visual result."
        ),
    }
    if payload["changed"]:
        _write_json(progress_path, payload)
    return payload


def build_review_player_plan(
    review_index_path: Path,
    progress_path: Path,
    *,
    segment_id: str | None = None,
) -> dict[str, Any]:
    """Resolve the next exact-frame review span without opening candidate output.

    The player uses the original frozen A/B videos for viewing. Legacy packets
    get their boundaries from contact-sheet pages; compact packets carry the same
    contiguous boundaries directly as exact-source review units. Progress stays
    disposable and non-authoritative for truth.
    """

    review = _read_json(review_index_path)
    segments = [row for row in review.get("segments") or [] if isinstance(row, Mapping)]
    if not segments:
        raise RuntimeError("review index contains no segments")
    by_id = {str(row.get("segment_id") or ""): row for row in segments}
    if segment_id is None:
        if len(by_id) != 1:
            raise RuntimeError("review player requires --segment-id when the review index has multiple segments")
        segment_id = next(iter(by_id))
    segment_id = str(segment_id)
    if segment_id not in by_id:
        raise RuntimeError(f"unknown review segment id: {segment_id}")

    progress = review_progress(review_index_path, progress_path)
    canonical_pages = [
        row for row in progress.get("review_units") or progress.get("pages") or []
        if isinstance(row, Mapping) and str(row.get("segment_id") or "") == segment_id
    ]
    if not canonical_pages:
        raise RuntimeError(f"review segment contains no exhaustive review units: {segment_id}")
    pending_ids = set(
        str(value)
        for value in progress.get("pending_display_review_unit_ids")
        or progress.get("pending_display_page_ids")
        or progress.get("pending_review_unit_ids")
        or progress.get("pending_page_ids")
        or []
    )
    pending_pages = [row for row in canonical_pages if str(row.get("page_id") or "") in pending_ids]
    first_pending = pending_pages[0] if pending_pages else None
    first_page = canonical_pages[0]
    last_page = canonical_pages[-1]
    segment = by_id[segment_id]
    saved_fps = float(segment.get("saved_fps") or 0.0)
    total_frame_count = int(last_page["last_frame"]) - int(first_page["first_frame"]) + 1
    remaining_frame_count = (
        0
        if first_pending is None
        else int(last_page["last_frame"]) - int(first_pending["first_frame"]) + 1
    )
    return {
        "schema_version": 1,
        "purpose": "candidate-blind exact-source sequential exhaustive-review playback plan",
        "authoritative_for_truth": False,
        "review_index": str(review_index_path),
        "review_index_sha256": _sha256_text(review_index_path),
        "progress": str(progress_path),
        "segment_id": segment_id,
        "session_id": str(segment.get("session_id") or ""),
        "saved_fps": saved_fps,
        "total_source_frame_count": total_frame_count,
        "remaining_source_frame_count": remaining_frame_count,
        "total_playback_seconds": (
            round(total_frame_count / saved_fps, 3) if saved_fps > 0.0 else None
        ),
        "remaining_playback_seconds": (
            round(remaining_frame_count / saved_fps, 3) if saved_fps > 0.0 else None
        ),
        "review_unit_count": len(canonical_pages),
        "displayed_review_unit_count": len(canonical_pages) - len(pending_pages),
        "pending_display_review_unit_count": len(pending_pages),
        # Compatibility aliases for the desktop-player plan. These refer to
        # playback display progress, not visual-review attestation.
        "reviewed_review_unit_count": len(canonical_pages) - len(pending_pages),
        "pending_review_unit_count": len(pending_pages),
        "page_count": len(canonical_pages),
        "displayed_page_count": len(canonical_pages) - len(pending_pages),
        "pending_display_page_count": len(pending_pages),
        "reviewed_page_count": len(canonical_pages) - len(pending_pages),
        "pending_page_count": len(pending_pages),
        "complete": not pending_pages,
        "display_complete": not pending_pages,
        "start_review_unit_id": None if first_pending is None else str(first_pending["page_id"]),
        "start_page_id": None if first_pending is None else str(first_pending["page_id"]),
        "start_frame": None if first_pending is None else int(first_pending["first_frame"]),
        "end_frame_inclusive": int(last_page["last_frame"]),
        "pending_review_unit_ids": [str(row["page_id"]) for row in pending_pages],
        "pending_page_ids": [str(row["page_id"]) for row in pending_pages],
        "review_rule": (
            "Display original frozen A/B frames sequentially at no faster than saved FPS. "
            "Forward skipping is disabled. A review unit is marked complete only after all "
            "of its source frames have been displayed. Final truth still requires an explicit "
            "visual-review attestation through freeze-exhaustive."
        ),
    }


def _review_bookmark_empty_state(
    *,
    selection_path: Path,
    review_index_path: Path,
    session_id: str,
    segment_id: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "mode": "exhaustive_review_bookmarks_v1",
        "purpose": "disposable candidate-blind crossing transcription aid for exact-source exhaustive review",
        "authoritative_for_truth": False,
        "candidate_output_opened": False,
        "changes_prospective_selection_state": False,
        "selection": {
            "path": str(selection_path),
            "sha256": _sha256_text(selection_path),
        },
        "review_index": {
            "path": str(review_index_path),
            "sha256": _sha256_text(review_index_path),
        },
        "session_id": str(session_id),
        "segment_id": str(segment_id),
        "crossings": [],
        "open_crossing": None,
    }


def _load_review_bookmarks(
    bookmark_path: Path,
    *,
    selection_path: Path,
    review_index_path: Path,
    session_id: str,
    segment_id: str,
) -> dict[str, Any]:
    expected = _review_bookmark_empty_state(
        selection_path=selection_path,
        review_index_path=review_index_path,
        session_id=session_id,
        segment_id=segment_id,
    )
    if not bookmark_path.exists():
        return expected
    payload = _read_json(bookmark_path)
    if int(payload.get("schema_version") or 0) != 1 or str(payload.get("mode") or "") != expected["mode"]:
        raise RuntimeError(f"unsupported exhaustive review bookmark file: {bookmark_path}")
    if payload.get("authoritative_for_truth") is not False:
        raise RuntimeError("exhaustive review bookmarks must remain non-authoritative for truth")
    if payload.get("candidate_output_opened") is not False:
        raise RuntimeError("exhaustive review bookmarks require candidate output to remain unopened")
    if payload.get("changes_prospective_selection_state") is not False:
        raise RuntimeError("exhaustive review bookmarks must not change prospective selection state")
    selection_ref = payload.get("selection") or {}
    review_ref = payload.get("review_index") or {}
    if str(selection_ref.get("sha256") or "").lower() != str(expected["selection"]["sha256"]).lower():
        raise RuntimeError("exhaustive review bookmarks are bound to a different frozen selection")
    if str(review_ref.get("sha256") or "").lower() != str(expected["review_index"]["sha256"]).lower():
        raise RuntimeError("exhaustive review bookmarks are bound to a different review index")
    if str(payload.get("session_id") or "") != str(session_id):
        raise RuntimeError("exhaustive review bookmarks are bound to a different session")
    if str(payload.get("segment_id") or "") != str(segment_id):
        raise RuntimeError("exhaustive review bookmarks are bound to a different review segment")
    crossings = payload.get("crossings")
    if not isinstance(crossings, list):
        raise RuntimeError("exhaustive review bookmark crossings must be a list")
    return payload


def _update_review_bookmarks(
    bookmark_path: Path,
    *,
    selection_path: Path,
    review_index_path: Path,
    session_id: str,
    segment_id: str,
    action: str,
    source_seconds: float,
    frame_index: int,
) -> dict[str, Any]:
    """Apply one player bookmark action without turning it into truth."""

    payload = _load_review_bookmarks(
        bookmark_path,
        selection_path=selection_path,
        review_index_path=review_index_path,
        session_id=session_id,
        segment_id=segment_id,
    )
    crossings = list(payload.get("crossings") or [])
    open_crossing = payload.get("open_crossing")
    normalized_action = str(action).strip().casefold()
    if normalized_action == "undo":
        if isinstance(open_crossing, Mapping):
            open_crossing = None
            result_action = "cancelled_open_crossing"
        elif crossings:
            crossings.pop()
            result_action = "removed_last_crossing"
        else:
            result_action = "nothing_to_undo"
    elif normalized_action in {"entry", "exit"}:
        if open_crossing is None:
            open_crossing = {
                "direction": normalized_action,
                "start_seconds": float(source_seconds),
                "start_frame": int(frame_index),
            }
            result_action = f"started_{normalized_action}"
        elif str(open_crossing.get("direction") or "") != normalized_action:
            result_action = "ignored_other_direction_while_crossing_open"
        else:
            start_seconds = float(open_crossing.get("start_seconds"))
            start_frame = int(open_crossing.get("start_frame"))
            if float(source_seconds) <= start_seconds:
                result_action = "ignored_nonpositive_crossing_window"
            else:
                crossings.append(
                    {
                        "bookmark_id": f"B{len(crossings) + 1:03d}",
                        "direction": normalized_action,
                        "clip_window_seconds": [start_seconds, float(source_seconds)],
                        "frame_window": [start_frame, int(frame_index)],
                    }
                )
                open_crossing = None
                result_action = f"completed_{normalized_action}"
    else:
        raise ValueError(f"unsupported review bookmark action: {action!r}")
    payload["crossings"] = crossings
    payload["open_crossing"] = open_crossing
    payload["last_action"] = result_action
    _write_json(bookmark_path, payload)
    return payload


def _review_bookmark_crossings(
    bookmark_path: Path,
    *,
    selection_path: Path,
    review_index_path: Path,
    session_id: str,
) -> list[tuple[str, float, float]]:
    """Verify and import completed player bookmarks as explicit annotation inputs."""

    payload = _read_json(bookmark_path)
    segment_id = str(payload.get("segment_id") or "")
    if not segment_id:
        raise RuntimeError("exhaustive review bookmarks are missing segment_id")
    payload = _load_review_bookmarks(
        bookmark_path,
        selection_path=selection_path,
        review_index_path=review_index_path,
        session_id=session_id,
        segment_id=segment_id,
    )
    if payload.get("open_crossing") is not None:
        raise RuntimeError(
            "exhaustive review bookmarks contain an unfinished crossing; close it in the player or undo it"
        )
    imported: list[tuple[str, float, float]] = []
    for row in payload.get("crossings") or []:
        if not isinstance(row, Mapping):
            raise RuntimeError("exhaustive review bookmark crossing rows must be objects")
        direction = str(row.get("direction") or "").casefold()
        window = row.get("clip_window_seconds")
        if direction not in {"entry", "exit"}:
            raise RuntimeError(f"invalid review bookmark direction: {direction!r}")
        if not isinstance(window, Sequence) or isinstance(window, (str, bytes)) or len(window) != 2:
            raise RuntimeError("review bookmark crossing requires a two-value clip_window_seconds")
        start, end = float(window[0]), float(window[1])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise RuntimeError("review bookmark crossing has an invalid time window")
        imported.append((direction, start, end))
    return imported


def run_review_player(
    selection_path: Path,
    review_index_path: Path,
    media_root: Path,
    progress_path: Path,
    *,
    segment_id: str | None = None,
    display_scale: float = 1.5,
    plan_only: bool = False,
) -> dict[str, Any]:
    """Desktop adapter for sequential exact-source visual review.

    Coding agents normally use hash-bound contact sheets instead. This adapter
    deliberately has no forward-seek control and never marks the partially
    displayed current page on quit. The explicit truth-freeze attestation is
    still what turns completed visual review into truth.
    """

    import numpy as np

    if display_scale <= 0.0 or display_scale > 4.0:
        raise ValueError("display_scale must be in (0, 4]")
    evidence = _verify_exhaustive_review_evidence(
        selection_path,
        review_index_path,
        media_root=media_root,
        require_visual_observability=True,
    )
    selection = _read_json(selection_path)
    verification = evidence.get("source_media_verification") or verify_truth_media(selection, media_root)
    if not bool(verification.get("passed")):
        raise RuntimeError(f"review player frozen-media verification failed: {verification.get('mismatches', [])[:5]}")
    plan = build_review_player_plan(review_index_path, progress_path, segment_id=segment_id)
    bookmark_path = progress_path.with_name("review_bookmarks.json")
    bookmarks = _load_review_bookmarks(
        bookmark_path,
        selection_path=selection_path,
        review_index_path=review_index_path,
        session_id=str(plan["session_id"]),
        segment_id=str(plan["segment_id"]),
    )
    result = {
        **plan,
        "selection": str(selection_path),
        "selection_sha256": _sha256_text(selection_path),
        "review_bookmarks": {
            "path": str(bookmark_path),
            "crossing_count": len(bookmarks.get("crossings") or []),
            "open_crossing": bookmarks.get("open_crossing"),
            "authoritative_for_truth": False,
        },
        "media_verification": verification,
        "exhaustive_review_evidence": {
            "verified_pages": int(evidence.get("verified_page_count") or 0),
            "verified_review_units": int(evidence.get("verified_review_unit_count") or 0),
            "verified_frames": int(evidence.get("verified_frame_count") or 0),
        },
        "plan_only": bool(plan_only),
    }
    if plan_only or bool(plan["complete"]):
        return result

    session_id = str(plan["session_id"])
    session_dir = media_root / session_id
    cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
    cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release(); cap_b.release()
        raise RuntimeError(f"could not open exact review media for {session_id}")
    try:
        fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
        fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
        count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
        count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
        expected_fps = float(plan["saved_fps"])
        if (
            fps_a <= 0.0
            or abs(fps_a - fps_b) > 0.01
            or abs(fps_a - expected_fps) > 0.01
            or count_a != count_b
        ):
            raise RuntimeError(
                f"exact review media changed shape/cadence for {session_id}: "
                f"A={count_a}@{fps_a}, B={count_b}@{fps_b}, expected={expected_fps}"
            )

        progress = review_progress(review_index_path, progress_path)
        segment_pages = [
            row for row in progress.get("review_units") or progress.get("pages") or []
            if isinstance(row, Mapping) and str(row.get("segment_id") or "") == str(plan["segment_id"])
        ]
        pending_page_ids = set(
            str(value)
            for value in progress.get("pending_review_unit_ids") or progress.get("pending_page_ids") or []
        )
        page_by_last_frame = {int(row["last_frame"]): str(row["page_id"]) for row in segment_pages}
        first_frame = int(plan["start_frame"])
        last_frame = int(plan["end_frame_inclusive"])
        if first_frame < 0 or last_frame >= count_a or first_frame > last_frame:
            raise RuntimeError(f"invalid exact review frame span {first_frame}:{last_frame} for {session_id}")
        cap_a.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        timing = _timing_source_relative_offsets(session_dir / "timing.jsonl")
        window_name = f"Passage exhaustive review {session_id}"
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            raise RuntimeError(
                "exact review player could not open a display window; use a desktop session with OpenCV GUI support"
            ) from exc

        displayed_frames = 0
        completed_pages = 0
        quit_requested = False
        frame_period = 1.0 / fps_a
        for frame_index in range(first_frame, last_frame + 1):
            ok_a, frame_a = cap_a.read(); ok_b, frame_b = cap_b.read()
            if not ok_a or not ok_b or frame_a is None or frame_b is None:
                raise RuntimeError(f"could not decode exact review frame {frame_index} for {session_id}")
            if frame_a.shape[:2] != frame_b.shape[:2]:
                raise RuntimeError(f"camera dimensions differ during exact review at frame {frame_index}")
            header_height = 76
            _, width = frame_a.shape[:2]
            header = np.zeros((header_height, width * 2, 3), dtype=frame_a.dtype)
            elapsed = float(timing.get(frame_index, frame_index / fps_a))
            open_crossing = bookmarks.get("open_crossing")
            bookmark_status = (
                f"OPEN {str(open_crossing.get('direction')).upper()} from {float(open_crossing.get('start_seconds')):.3f}s"
                if isinstance(open_crossing, Mapping)
                else f"bookmarks={len(bookmarks.get('crossings') or [])}"
            )
            cv2.putText(
                header,
                f"{session_id}  frame {frame_index}/{last_frame}  SOURCE t={elapsed:.3f}s",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                header,
                "E entry start/end   X exit start/end   U undo/cancel   SPACE pause   Q quit",
                (8, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(header, bookmark_status, (8, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(header, "A / INSIDE", (max(8, width - 110), 67), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(header, "B / OUTSIDE", (width + 8, 67), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            canvas = cv2.vconcat([header, cv2.hconcat([frame_a, frame_b])])
            if abs(display_scale - 1.0) > 1e-6:
                canvas = cv2.resize(
                    canvas,
                    None,
                    fx=display_scale,
                    fy=display_scale,
                    interpolation=cv2.INTER_NEAREST,
                )
            shown_at = time.perf_counter()
            cv2.imshow(window_name, canvas)
            while True:
                remaining_ms = max(1, int(math.ceil((frame_period - (time.perf_counter() - shown_at)) * 1000.0)))
                key = cv2.waitKey(remaining_ms) & 0xFF
                if key in (ord("q"), 27):
                    quit_requested = True
                    break
                if key in (ord("e"), ord("E"), ord("x"), ord("X"), ord("u"), ord("U")):
                    action = (
                        "entry"
                        if key in (ord("e"), ord("E"))
                        else "exit"
                        if key in (ord("x"), ord("X"))
                        else "undo"
                    )
                    bookmarks = _update_review_bookmarks(
                        bookmark_path,
                        selection_path=selection_path,
                        review_index_path=review_index_path,
                        session_id=session_id,
                        segment_id=str(plan["segment_id"]),
                        action=action,
                        source_seconds=elapsed,
                        frame_index=frame_index,
                    )
                    continue
                if key == ord(" "):
                    while True:
                        paused_key = cv2.waitKey(0) & 0xFF
                        if paused_key in (ord("q"), 27):
                            quit_requested = True
                            break
                        if paused_key in (ord("e"), ord("E"), ord("x"), ord("X"), ord("u"), ord("U")):
                            action = (
                                "entry"
                                if paused_key in (ord("e"), ord("E"))
                                else "exit"
                                if paused_key in (ord("x"), ord("X"))
                                else "undo"
                            )
                            bookmarks = _update_review_bookmarks(
                                bookmark_path,
                                selection_path=selection_path,
                                review_index_path=review_index_path,
                                session_id=session_id,
                                segment_id=str(plan["segment_id"]),
                                action=action,
                                source_seconds=elapsed,
                                frame_index=frame_index,
                            )
                            continue
                        if paused_key == ord(" "):
                            shown_at = time.perf_counter() - frame_period
                            break
                    if quit_requested:
                        break
                if time.perf_counter() - shown_at >= frame_period:
                    break
            if quit_requested:
                break
            displayed_frames += 1
            page_id = page_by_last_frame.get(frame_index)
            if page_id is not None and page_id in pending_page_ids:
                review_progress(
                    review_index_path,
                    progress_path,
                    displayed_marks=[page_id],
                )
                pending_page_ids.remove(page_id)
                completed_pages += 1
        cv2.destroyWindow(window_name)
    finally:
        cap_a.release(); cap_b.release()
        with contextlib.suppress(cv2.error):
            cv2.destroyAllWindows()

    final_plan = build_review_player_plan(review_index_path, progress_path, segment_id=str(plan["segment_id"]))
    final_bookmarks = _load_review_bookmarks(
        bookmark_path,
        selection_path=selection_path,
        review_index_path=review_index_path,
        session_id=str(plan["session_id"]),
        segment_id=str(plan["segment_id"]),
    )
    return {
        **result,
        "plan_only": False,
        "displayed_frames_this_run": displayed_frames,
        "completed_pages_this_run": completed_pages,
        "completed_review_units_this_run": completed_pages,
        "quit_requested": quit_requested,
        "reviewed_review_unit_count": final_plan["reviewed_review_unit_count"],
        "pending_review_unit_count": final_plan["pending_review_unit_count"],
        "reviewed_page_count": final_plan["reviewed_page_count"],
        "pending_page_count": final_plan["pending_page_count"],
        "complete": final_plan["complete"],
        "review_bookmarks": {
            "path": str(bookmark_path),
            "crossing_count": len(final_bookmarks.get("crossings") or []),
            "open_crossing": final_bookmarks.get("open_crossing"),
            "authoritative_for_truth": False,
        },
        "next_action": (
            "Run freeze-exhaustive only after the visual reviewer confirms every displayed source pair was actually reviewed. "
            "If review bookmarks contain crossings, use -UseReviewBookmarks to import them without retyping timestamps."
            if final_plan["complete"]
            else "Resume exact review playback; the current partial page was intentionally not marked complete."
        ),
    }


def build_positive_review_player_plan(
    selection_path: Path,
    positive_review_index_path: Path,
    *,
    session_id: str | None = None,
    include_attention_review: bool = False,
) -> dict[str, Any]:
    """Plan exact-source playback for candidate-blind positive review windows.

    Positive mining uses saved-video frame time only to navigate a visual reviewer to a
    short window. Final truth uses timing.jsonl's source-relative clock. This
    plan keeps those clocks explicit and never upgrades navigation evidence into
    truth or crossing-absence evidence.
    """

    selection_sha = _sha256_text(selection_path)
    packet = _read_json(positive_review_index_path)
    selection_ref = packet.get("selection") or {}
    if str(selection_ref.get("sha256") or "").lower() != selection_sha:
        raise RuntimeError("positive review player evidence is bound to a different frozen selection")
    if packet.get("candidate_output_opened") is not False:
        raise RuntimeError("positive review player requires candidate output to remain unopened")
    if packet.get("authoritative_for_crossing_absence") is not False:
        raise RuntimeError("positive review player input must remain non-authoritative for crossing absence")
    if packet.get("changes_prospective_selection_state") is not False:
        raise RuntimeError("positive review player input must not change prospective selection state")
    if packet.get("positive_crossing_may_be_labeled_from_visible_media") is not True:
        raise RuntimeError("positive review player input does not permit visible positive labeling")

    pose_review_confidence = float(
        (packet.get("parameters") or {}).get("pose_review_confidence") or 0.0
    )
    pair_lag_seconds = float((packet.get("parameters") or {}).get("pair_lag_seconds") or 3.0)

    def has_attention_review(row: Mapping[str, Any]) -> bool:
        if not include_attention_review:
            return False
        return any(
            float(attention.get("pose_person_confidence") or 0.0) >= pose_review_confidence
            for attention in row.get("single_side_attention") or []
            if isinstance(attention, Mapping)
        )

    candidate_sessions = [
        row
        for row in packet.get("sessions") or []
        if isinstance(row, Mapping) and (row.get("candidates") or has_attention_review(row))
    ]
    if session_id:
        candidate_sessions = [
            row for row in candidate_sessions if str(row.get("session_id") or "") == str(session_id)
        ]
    if len(candidate_sessions) != 1:
        if session_id:
            raise RuntimeError(
                f"positive review player expected exactly one candidate session {session_id!r}, found {len(candidate_sessions)}"
            )
        raise RuntimeError(
            "positive review player requires --session-id when the packet does not contain exactly one candidate session"
        )

    session = candidate_sessions[0]
    resolved_session_id = str(session.get("session_id") or "").strip()
    saved_fps = float(session.get("saved_fps") or 0.0)
    if not resolved_session_id or saved_fps <= 0.0:
        raise RuntimeError("positive review player candidate session is missing session_id or saved_fps")

    windows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    primary_centers: list[float] = []
    for order, candidate in enumerate(session.get("candidates") or []):
        if not isinstance(candidate, Mapping):
            continue
        candidate_id = str(candidate.get("candidate_id") or f"candidate_{order + 1:03d}").strip()
        if not candidate_id or candidate_id in seen_ids:
            raise RuntimeError(f"positive review player candidate IDs must be unique: {candidate_id!r}")
        seen_ids.add(candidate_id)
        raw_window = candidate.get("window_seconds")
        if not isinstance(raw_window, Sequence) or isinstance(raw_window, (str, bytes)) or len(raw_window) != 2:
            raise RuntimeError(f"positive review player candidate {candidate_id} has invalid window_seconds")
        start = float(raw_window[0])
        end = float(raw_window[1])
        if not math.isfinite(start) or not math.isfinite(end) or start < 0.0 or end <= start:
            raise RuntimeError(f"positive review player candidate {candidate_id} has invalid time bounds")
        # Candidate windows are decimal seconds derived from integer saved-frame
        # indices. Nudge only the floating representation error so values such as
        # 16.4 * 15 do not become 245.999999999 and drift by one frame.
        first_frame = max(0, int(math.floor(start * saved_fps + 1e-9)))
        last_frame = max(first_frame, int(math.ceil(end * saved_fps - 1e-9)))
        windows.append(
            {
                "candidate_id": candidate_id,
                "candidate_type": str(candidate.get("candidate_type") or ""),
                "direction_hint": str(candidate.get("direction_hint") or "unknown"),
                "center_seconds": float(candidate.get("center_seconds") or ((start + end) / 2.0)),
                "navigation_window_seconds": [start, end],
                "first_frame": first_frame,
                "last_frame_inclusive": last_frame,
            }
        )
        primary_centers.append(float(candidate.get("center_seconds") or ((start + end) / 2.0)))
    attention_count = 0
    attention_centers: list[float] = []
    if include_attention_review:
        for attention in session.get("single_side_attention") or []:
            if not isinstance(attention, Mapping):
                continue
            pose_confidence = float(attention.get("pose_person_confidence") or 0.0)
            if pose_confidence < pose_review_confidence:
                continue
            center = float(attention.get("time_seconds") or 0.0)
            if any(abs(center - other) <= 4.0 for other in [*primary_centers, *attention_centers]):
                continue
            attention_count += 1
            attention_centers.append(center)
            candidate_id = f"A{attention_count:03d}"
            start = max(0.0, center - pair_lag_seconds)
            end = center + pair_lag_seconds
            windows.append(
                {
                    "candidate_id": candidate_id,
                    "candidate_type": "single_side_person_motion_attention",
                    "direction_hint": "unknown",
                    "center_seconds": center,
                    "navigation_window_seconds": [round(start, 3), round(end, 3)],
                    "first_frame": max(0, int(math.floor(start * saved_fps + 1e-9))),
                    "last_frame_inclusive": max(
                        0, int(math.ceil(end * saved_fps - 1e-9))
                    ),
                    "attention_side": str(attention.get("side") or ""),
                    "motion_strength": float(attention.get("strength") or 0.0),
                    "pose_person_confidence": pose_confidence,
                    "opposite_pose_person_confidence": float(
                        attention.get("opposite_pose_person_confidence") or 0.0
                    ),
                }
            )
    if not windows:
        raise RuntimeError(f"positive review player found no candidate windows for {resolved_session_id}")
    windows.sort(key=lambda row: (float(row["navigation_window_seconds"][0]), str(row["candidate_id"])))

    return {
        "mode": "positive-review-player-plan",
        "authoritative_for_truth": False,
        "authoritative_for_crossing_absence": False,
        "candidate_output_opened": False,
        "selection": str(selection_path),
        "selection_sha256": selection_sha,
        "positive_review_index": str(positive_review_index_path),
        "positive_review_index_sha256": _sha256_text(positive_review_index_path),
        "session_id": resolved_session_id,
        "saved_fps": saved_fps,
        "candidate_window_count": len(windows),
        "primary_candidate_window_count": len(primary_centers),
        "attention_review_window_count": attention_count,
        "include_attention_review": bool(include_attention_review),
        "windows": windows,
        "clock_rule": (
            "navigation_window_seconds are saved-video frame-time hints only; the player overlay uses "
            "timing.jsonl pair_source_offset_ms normalized to the first saved pair for truth coordinates"
        ),
        "review_rule": (
            "Display original frozen A/B pixels for each navigation window. Attention-review windows are "
            "a high-recall second tier and are not promoted crossing candidates. Playback is navigation only; "
            "the visual reviewer must visibly confirm a physical crossing and separately run freeze-positive with "
            "explicit --confirm-visible-crossing semantics."
        ),
    }


def _positive_review_mark_action(
    state: Mapping[str, Any],
    *,
    action: str,
    source_seconds: float,
    frame_index: int,
    candidate_id: str,
) -> dict[str, Any]:
    """Update disposable positive-review marks without creating truth."""

    crossings = [dict(row) for row in state.get("crossings") or [] if isinstance(row, Mapping)]
    open_crossing = state.get("open_crossing")
    if isinstance(open_crossing, Mapping):
        open_crossing = dict(open_crossing)
    else:
        open_crossing = None
    normalized_action = str(action).strip().casefold()
    if normalized_action == "undo":
        if open_crossing is not None:
            open_crossing = None
            result_action = "cancelled_open_crossing"
        elif crossings:
            crossings.pop()
            result_action = "removed_last_crossing"
        else:
            result_action = "nothing_to_undo"
    elif normalized_action in {"entry", "exit"}:
        if open_crossing is None:
            open_crossing = {
                "direction": normalized_action,
                "candidate_id": str(candidate_id),
                "start_seconds": float(source_seconds),
                "start_frame": int(frame_index),
            }
            result_action = f"started_{normalized_action}"
        elif str(open_crossing.get("candidate_id") or "") != str(candidate_id):
            result_action = "ignored_cross_candidate_close"
        elif str(open_crossing.get("direction") or "") != normalized_action:
            result_action = "ignored_other_direction_while_crossing_open"
        else:
            start_seconds = float(open_crossing["start_seconds"])
            if float(source_seconds) <= start_seconds:
                result_action = "ignored_nonpositive_crossing_window"
            else:
                crossings.append(
                    {
                        "mark_id": f"P{len(crossings) + 1:03d}",
                        "candidate_id": str(candidate_id),
                        "direction": normalized_action,
                        "clip_window_seconds": [start_seconds, float(source_seconds)],
                        "frame_window": [int(open_crossing["start_frame"]), int(frame_index)],
                    }
                )
                open_crossing = None
                result_action = f"completed_{normalized_action}"
    else:
        raise ValueError(f"unsupported positive review mark action: {action!r}")
    return {
        "authoritative_for_truth": False,
        "candidate_output_opened": False,
        "crossings": crossings,
        "open_crossing": open_crossing,
        "last_action": result_action,
    }


def _positive_review_progress_path(
    positive_review_index_path: Path,
    session_id: str,
) -> Path:
    """Return the disposable, hash-bound visual-navigation progress path."""

    return positive_review_index_path.parent / "positive_review_progress" / f"{session_id}.json"


def _positive_review_progress_empty_state(
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "mode": "positive_review_progress_v1",
        "authoritative_for_truth": False,
        "authoritative_for_crossing_absence": False,
        "candidate_output_opened": False,
        "changes_prospective_selection_state": False,
        "selection_sha256": str(plan["selection_sha256"]),
        "positive_review_index_sha256": str(plan["positive_review_index_sha256"]),
        "session_id": str(plan["session_id"]),
        "candidate_ids": [str(row["candidate_id"]) for row in plan.get("windows") or []],
        "reviewed_candidate_ids": [],
        "crossings": [],
    }


def _load_positive_review_progress(
    progress_path: Path,
    plan: Mapping[str, Any],
) -> dict[str, Any]:
    """Load non-authoritative positive-window review progress fail-closed.

    The file exists only to prevent a reviewer from repeatedly watching the
    same navigation windows and to preserve disposable crossing marks. It can
    never establish crossing absence or truth.
    """

    expected = _positive_review_progress_empty_state(plan)
    if not progress_path.exists():
        return expected
    payload = _read_json(progress_path)
    if payload.get("schema_version") != 1 or payload.get("mode") != "positive_review_progress_v1":
        raise RuntimeError(f"unsupported positive review progress file: {progress_path}")
    for key in (
        "authoritative_for_truth",
        "authoritative_for_crossing_absence",
        "candidate_output_opened",
        "changes_prospective_selection_state",
    ):
        if payload.get(key) is not False:
            raise RuntimeError(f"positive review progress must keep {key}=false")
    for key in ("selection_sha256", "positive_review_index_sha256", "session_id"):
        if str(payload.get(key) or "") != str(expected[key]):
            raise RuntimeError(f"positive review progress is bound to a different {key}")
    expected_ids = list(expected["candidate_ids"])
    if [str(value) for value in payload.get("candidate_ids") or []] != expected_ids:
        raise RuntimeError("positive review progress is bound to a different candidate window set")
    expected_set = set(expected_ids)
    reviewed = [str(value) for value in payload.get("reviewed_candidate_ids") or []]
    if len(reviewed) != len(set(reviewed)) or any(value not in expected_set for value in reviewed):
        raise RuntimeError("positive review progress contains invalid reviewed candidate IDs")
    crossings = payload.get("crossings") or []
    if not isinstance(crossings, list):
        raise RuntimeError("positive review progress crossings must be a list")
    for row in crossings:
        if not isinstance(row, Mapping):
            raise RuntimeError("positive review progress crossing rows must be objects")
        candidate_id = str(row.get("candidate_id") or "")
        direction = str(row.get("direction") or "")
        window = row.get("clip_window_seconds")
        if candidate_id not in reviewed or direction not in {"entry", "exit"}:
            raise RuntimeError("positive review progress contains an invalid crossing binding")
        if not isinstance(window, Sequence) or isinstance(window, (str, bytes)) or len(window) != 2:
            raise RuntimeError("positive review progress crossing requires a two-value clip window")
        if float(window[1]) <= float(window[0]):
            raise RuntimeError("positive review progress crossing has an invalid clip window")
    return dict(payload)


def _mark_positive_review_progress(
    progress_path: Path,
    plan: Mapping[str, Any],
    *,
    candidate_id: str,
    crossings: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Record explicit visual review of one navigation window only."""

    payload = _load_positive_review_progress(progress_path, plan)
    candidate_ids = set(str(value) for value in payload["candidate_ids"])
    if candidate_id not in candidate_ids:
        raise RuntimeError(f"positive review progress cannot mark unknown candidate {candidate_id!r}")
    reviewed = [str(value) for value in payload.get("reviewed_candidate_ids") or []]
    if candidate_id not in reviewed:
        reviewed.append(candidate_id)
    preserved = [
        dict(row)
        for row in payload.get("crossings") or []
        if str(row.get("candidate_id") or "") != candidate_id
    ]
    normalized: list[dict[str, Any]] = []
    for row in crossings:
        if str(row.get("candidate_id") or "") != candidate_id:
            continue
        direction = str(row.get("direction") or "")
        window = row.get("clip_window_seconds")
        frames = row.get("frame_window")
        if direction not in {"entry", "exit"}:
            raise RuntimeError("positive review progress only accepts entry/exit crossing marks")
        if not isinstance(window, Sequence) or isinstance(window, (str, bytes)) or len(window) != 2:
            raise RuntimeError("positive review progress crossing mark requires a two-value clip window")
        if float(window[1]) <= float(window[0]):
            raise RuntimeError("positive review progress crossing mark has an invalid clip window")
        normalized.append(
            {
                "mark_id": str(row.get("mark_id") or f"P{len(preserved) + len(normalized) + 1:03d}"),
                "candidate_id": candidate_id,
                "direction": direction,
                "clip_window_seconds": [float(window[0]), float(window[1])],
                "frame_window": [int(frames[0]), int(frames[1])]
                if isinstance(frames, Sequence) and not isinstance(frames, (str, bytes)) and len(frames) == 2
                else None,
            }
        )
    payload["reviewed_candidate_ids"] = reviewed
    payload["crossings"] = [*preserved, *normalized]
    _write_json(progress_path, payload)
    return payload


def run_positive_review_player(
    selection_path: Path,
    positive_review_index_path: Path,
    media_root: Path,
    *,
    session_id: str | None = None,
    include_attention_review: bool = False,
    display_scale: float = 1.5,
    plan_only: bool = False,
    mark_reviewed: Sequence[str] = (),
) -> dict[str, Any]:
    """Play exact frozen A/B pixels for candidate-blind positive windows.

    Unlike exhaustive review this player may jump directly between scout windows,
    because it can discover positives only and can never establish absence.
    """

    import numpy as np

    if display_scale <= 0.0 or display_scale > 4.0:
        raise ValueError("display_scale must be in (0, 4]")
    plan = build_positive_review_player_plan(
        selection_path,
        positive_review_index_path,
        session_id=session_id,
        include_attention_review=include_attention_review,
    )
    selection = _read_json(selection_path)
    verification = verify_truth_media(selection, media_root)
    if not bool(verification.get("passed")):
        raise RuntimeError(
            f"positive review player frozen-media verification failed: {verification.get('mismatches', [])[:5]}"
        )
    result = {
        **plan,
        "media_verification": verification,
        "plan_only": bool(plan_only),
    }
    resolved_session_id = str(plan["session_id"])
    progress_path = _positive_review_progress_path(
        positive_review_index_path,
        resolved_session_id,
    )
    progress = _load_positive_review_progress(progress_path, plan)
    requested_marks = [str(value).strip() for value in mark_reviewed if str(value).strip()]
    if requested_marks:
        known_ids = {str(row["candidate_id"]) for row in plan.get("windows") or []}
        unknown = sorted(set(requested_marks) - known_ids)
        if unknown:
            raise RuntimeError(f"positive review progress cannot mark unknown candidate IDs: {unknown}")
        crossing_ids = {
            str(row.get("candidate_id") or "")
            for row in progress.get("crossings") or []
            if isinstance(row, Mapping)
        }
        conflicting = sorted(set(requested_marks) & crossing_ids)
        if conflicting:
            raise RuntimeError(
                "refusing CLI reviewed-only mark that would clear existing crossing marks for: "
                + ", ".join(conflicting)
            )
        for candidate_id in requested_marks:
            progress = _mark_positive_review_progress(
                progress_path,
                plan,
                candidate_id=candidate_id,
                crossings=[],
            )
    reviewed_candidate_ids = set(
        str(value) for value in progress.get("reviewed_candidate_ids") or []
    )
    pending_windows = [
        row
        for row in plan.get("windows") or []
        if str(row["candidate_id"]) not in reviewed_candidate_ids
    ]
    result["review_progress"] = {
        "path": str(progress_path),
        "authoritative_for_truth": False,
        "authoritative_for_crossing_absence": False,
        "reviewed_candidate_ids": sorted(reviewed_candidate_ids),
        "reviewed_candidate_count": len(reviewed_candidate_ids),
        "pending_candidate_ids": [str(row["candidate_id"]) for row in pending_windows],
        "pending_candidate_count": len(pending_windows),
        "complete": not pending_windows,
        "crossings": list(progress.get("crossings") or []),
    }
    result["marked_reviewed_ids_this_run"] = requested_marks
    if requested_marks:
        result["plan_only"] = True
        return result
    if plan_only:
        return result

    session_dir = media_root / resolved_session_id
    cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
    cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release(); cap_b.release()
        raise RuntimeError(f"could not open exact positive-review media for {resolved_session_id}")
    displayed_candidate_ids: list[str] = []
    visually_reviewed_candidate_ids: list[str] = []
    displayed_frames = 0
    quit_requested = False
    review_marks: dict[str, Any] = {
        "authoritative_for_truth": False,
        "candidate_output_opened": False,
        "crossings": [dict(row) for row in progress.get("crossings") or []],
        "open_crossing": None,
    }
    try:
        fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
        fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
        count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
        count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
        expected_fps = float(plan["saved_fps"])
        if (
            fps_a <= 0.0
            or abs(fps_a - fps_b) > 0.01
            or abs(fps_a - expected_fps) > 0.01
            or count_a != count_b
        ):
            raise RuntimeError(
                f"exact positive-review media changed shape/cadence for {resolved_session_id}: "
                f"A={count_a}@{fps_a}, B={count_b}@{fps_b}, expected={expected_fps}"
            )
        timing = _timing_source_relative_offsets(session_dir / "timing.jsonl")
        if not timing:
            raise RuntimeError(f"positive review player requires source-relative timing for {resolved_session_id}")
        window_name = f"Passage positive review {resolved_session_id}"
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            raise RuntimeError(
                "positive review player could not open a display window; use a desktop session with OpenCV GUI support"
            ) from exc
        frame_period = 1.0 / fps_a
        windows = list(pending_windows)
        for window_number, window in enumerate(windows, start=1):
            first_frame = int(window["first_frame"])
            last_frame = min(int(window["last_frame_inclusive"]), count_a - 1)
            if first_frame > last_frame:
                raise RuntimeError(
                    f"positive review candidate {window['candidate_id']} lies outside media frame range"
                )
            candidate_id = str(window["candidate_id"])
            while True:
                cap_a.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
                cap_b.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
                canvas = None
                source_seconds = 0.0
                frame_index = first_frame
                for frame_index in range(first_frame, last_frame + 1):
                    ok_a, frame_a = cap_a.read(); ok_b, frame_b = cap_b.read()
                    if not ok_a or not ok_b or frame_a is None or frame_b is None:
                        raise RuntimeError(
                            f"could not decode exact positive-review frame {frame_index} for {resolved_session_id}"
                        )
                    if frame_a.shape[:2] != frame_b.shape[:2]:
                        raise RuntimeError(
                            f"camera dimensions differ during positive review at frame {frame_index}"
                        )
                    header_height = 78
                    _, width = frame_a.shape[:2]
                    header = np.zeros((header_height, width * 2, 3), dtype=frame_a.dtype)
                    source_seconds = float(timing.get(frame_index, frame_index / fps_a))
                    nav_start, nav_end = window["navigation_window_seconds"]
                    open_crossing = review_marks.get("open_crossing")
                    mark_status = (
                        f"OPEN {str(open_crossing.get('direction')).upper()} from {float(open_crossing.get('start_seconds')):.3f}s"
                        if isinstance(open_crossing, Mapping)
                        else f"marked crossings={len(review_marks.get('crossings') or [])}"
                    )
                    cv2.putText(
                        header,
                        (
                            f"{resolved_session_id}  {candidate_id}  {window_number}/{len(windows)}  "
                            f"frame {frame_index}/{last_frame}  SOURCE t={source_seconds:.3f}s"
                        ),
                        (8, 23),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        header,
                        f"scout window={float(nav_start):.3f}-{float(nav_end):.3f}s (navigation only)",
                        (8, 43),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        header,
                        "E entry start/end   X exit start/end   U undo/cancel   SPACE pause   Q quit",
                        (8, 61),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(header, mark_status, (8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(header, "A / INSIDE", (max(8, width - 110), 76), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(header, "B / OUTSIDE", (width + 8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
                    canvas = cv2.vconcat([header, cv2.hconcat([frame_a, frame_b])])
                    if abs(display_scale - 1.0) > 1e-6:
                        canvas = cv2.resize(
                            canvas,
                            None,
                            fx=display_scale,
                            fy=display_scale,
                            interpolation=cv2.INTER_NEAREST,
                        )
                    shown_at = time.perf_counter()
                    cv2.imshow(window_name, canvas)
                    while True:
                        remaining_ms = max(
                            1,
                            int(math.ceil((frame_period - (time.perf_counter() - shown_at)) * 1000.0)),
                        )
                        key = cv2.waitKey(remaining_ms) & 0xFF
                        if key in (ord("q"), 27):
                            quit_requested = True
                            break
                        if key in (ord("e"), ord("E"), ord("x"), ord("X"), ord("u"), ord("U")):
                            action = (
                                "entry"
                                if key in (ord("e"), ord("E"))
                                else "exit"
                                if key in (ord("x"), ord("X"))
                                else "undo"
                            )
                            review_marks = _positive_review_mark_action(
                                review_marks,
                                action=action,
                                source_seconds=source_seconds,
                                frame_index=frame_index,
                                candidate_id=candidate_id,
                            )
                            continue
                        if key == ord(" "):
                            while True:
                                paused_key = cv2.waitKey(0) & 0xFF
                                if paused_key in (ord("q"), 27):
                                    quit_requested = True
                                    break
                                if paused_key in (ord("e"), ord("E"), ord("x"), ord("X"), ord("u"), ord("U")):
                                    action = (
                                        "entry"
                                        if paused_key in (ord("e"), ord("E"))
                                        else "exit"
                                        if paused_key in (ord("x"), ord("X"))
                                        else "undo"
                                    )
                                    review_marks = _positive_review_mark_action(
                                        review_marks,
                                        action=action,
                                        source_seconds=source_seconds,
                                        frame_index=frame_index,
                                        candidate_id=candidate_id,
                                    )
                                    continue
                                if paused_key == ord(" "):
                                    shown_at = time.perf_counter() - frame_period
                                    break
                            if quit_requested:
                                break
                        if time.perf_counter() - shown_at >= frame_period:
                            break
                    if quit_requested:
                        break
                    displayed_frames += 1
                if quit_requested:
                    break
                if candidate_id not in displayed_candidate_ids:
                    displayed_candidate_ids.append(candidate_id)
                if canvas is None:
                    raise RuntimeError(f"positive review candidate {candidate_id} displayed no frames")

                # Display completion is not visual review. Require an explicit
                # reviewer action after the whole window has been shown before
                # this disposable navigation item can leave the queue.
                replay_requested = False
                while True:
                    confirmation_canvas = canvas.copy()
                    cv2.rectangle(
                        confirmation_canvas,
                        (0, 0),
                        (confirmation_canvas.shape[1] - 1, max(36, int(round(52 * display_scale)))),
                        (0, 0, 0),
                        -1,
                    )
                    open_crossing = review_marks.get("open_crossing")
                    prompt = (
                        "Close/cancel the open crossing mark before confirming.  E/X close   U cancel   R replay   Q quit"
                        if isinstance(open_crossing, Mapping)
                        else "V = I visually reviewed this entire window   R replay   Q quit"
                    )
                    cv2.putText(
                        confirmation_canvas,
                        prompt,
                        (8, max(24, int(round(28 * display_scale)))),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.42, 0.48 * display_scale),
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(window_name, confirmation_canvas)
                    key = cv2.waitKey(0) & 0xFF
                    if key in (ord("q"), 27):
                        quit_requested = True
                        break
                    if key in (ord("r"), ord("R")):
                        replay_requested = True
                        break
                    if key in (ord("e"), ord("E"), ord("x"), ord("X"), ord("u"), ord("U")):
                        action = (
                            "entry"
                            if key in (ord("e"), ord("E"))
                            else "exit"
                            if key in (ord("x"), ord("X"))
                            else "undo"
                        )
                        review_marks = _positive_review_mark_action(
                            review_marks,
                            action=action,
                            source_seconds=source_seconds,
                            frame_index=frame_index,
                            candidate_id=candidate_id,
                        )
                        continue
                    if key in (ord("v"), ord("V")):
                        if isinstance(review_marks.get("open_crossing"), Mapping):
                            continue
                        candidate_crossings = [
                            dict(row)
                            for row in review_marks.get("crossings") or []
                            if str(row.get("candidate_id") or "") == candidate_id
                        ]
                        progress = _mark_positive_review_progress(
                            progress_path,
                            plan,
                            candidate_id=candidate_id,
                            crossings=candidate_crossings,
                        )
                        visually_reviewed_candidate_ids.append(candidate_id)
                        break
                if quit_requested:
                    break
                if replay_requested:
                    continue
                break
            if quit_requested:
                break
        cv2.destroyWindow(window_name)
    finally:
        cap_a.release(); cap_b.release()
        with contextlib.suppress(cv2.error):
            cv2.destroyAllWindows()

    progress = _load_positive_review_progress(progress_path, plan)
    persisted_crossings = [dict(row) for row in progress.get("crossings") or []]
    reviewed_after = [str(value) for value in progress.get("reviewed_candidate_ids") or []]
    pending_after = [
        str(row["candidate_id"])
        for row in plan.get("windows") or []
        if str(row["candidate_id"]) not in set(reviewed_after)
    ]
    crossing_args = [
        (
            f"{str(row['direction'])}:"
            f"{float(row['clip_window_seconds'][0]):.3f}:"
            f"{float(row['clip_window_seconds'][1]):.3f}"
        )
        for row in persisted_crossings
    ]
    freeze_command = None
    if crossing_args:
        freeze_command = (
            f".\\dev.ps1 validate pilot-passage freeze-positive -SessionId {resolved_session_id} "
            + " ".join(f"-Crossing {value}" for value in crossing_args)
            + " -ConfirmVisibleCrossing"
        )
    return {
        **result,
        "plan_only": False,
        "displayed_frames_this_run": displayed_frames,
        "displayed_candidate_ids": displayed_candidate_ids,
        "displayed_candidate_count": len(displayed_candidate_ids),
        "visually_reviewed_candidate_ids_this_run": visually_reviewed_candidate_ids,
        "visually_reviewed_candidate_count_this_run": len(visually_reviewed_candidate_ids),
        # Compatibility aliases now intentionally mean explicit visual review,
        # not mere display completion.
        "completed_candidate_ids": visually_reviewed_candidate_ids,
        "completed_candidate_count": len(visually_reviewed_candidate_ids),
        "quit_requested": quit_requested,
        "visual_confirmation_recorded": False,
        # Compatibility alias for older scout/player consumers.
        "human_confirmation_recorded": False,
        "visual_navigation_review_recorded": bool(visually_reviewed_candidate_ids),
        "review_marks": {
            "authoritative_for_truth": False,
            "candidate_output_opened": False,
            "crossings": persisted_crossings,
            "open_crossing": None,
        },
        "review_progress": {
            "path": str(progress_path),
            "authoritative_for_truth": False,
            "authoritative_for_crossing_absence": False,
            "reviewed_candidate_ids": reviewed_after,
            "reviewed_candidate_count": len(reviewed_after),
            "pending_candidate_ids": pending_after,
            "pending_candidate_count": len(pending_after),
            "complete": not pending_after,
            "crossings": persisted_crossings,
        },
        "crossing_arguments": crossing_args,
        "freeze_command": freeze_command,
        "next_action": (
            freeze_command
            if freeze_command is not None
            else (
                "All positive-navigation windows were explicitly visually reviewed; no positive freeze is ready. "
                "This remains non-authoritative for crossing absence."
                if not pending_after
                else (
                    "Resume positive review and explicitly press V after each fully watched window. "
                    "Playback completion alone is not visual review or truth."
                )
            )
        ),
    }


def build_review_bundles(
    review_index_path: Path,
    output_dir: Path,
    *,
    pages_per_bundle: int = 4,
    columns: int = 2,
    include_page_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Tile legacy hash-bound exhaustive-review pages into convenience sheets.

    This helper is intentionally legacy-only. Compact exact-source v2 packets
    use the sequential player and do not materialize contact sheets. For legacy
    packets, before this reads a source page it verifies that page against the
    SHA frozen in index.json.
    The generated bundle index is likewise SHA-bound to the source review index
    so stale mosaics cannot be silently reused after packet changes.
    """

    import cv2
    import numpy as np

    if pages_per_bundle <= 0 or columns <= 0:
        raise ValueError("pages_per_bundle and columns must be positive")
    if columns > pages_per_bundle:
        raise ValueError("columns cannot exceed pages_per_bundle")
    requested_page_ids = [str(value).strip() for value in include_page_ids if str(value).strip()]
    requested_page_id_set = set(requested_page_ids)
    if len(requested_page_ids) != len(requested_page_id_set):
        raise ValueError("include_page_ids contains duplicates")

    review_index = _read_json(review_index_path)
    if str(review_index.get("evidence_representation") or "") == "frozen_exact_source_media_v1":
        raise RuntimeError(
            "review bundles require legacy rendered-page evidence; compact exact-source review uses review-player"
        )
    review_index_sha = _sha256_text(review_index_path)
    source_segments: list[dict[str, Any]] = []
    discovered_page_ids: set[str] = set()
    for segment in review_index.get("segments") or []:
        if not isinstance(segment, Mapping):
            continue
        segment_id = str(segment.get("segment_id") or "").strip()
        if not segment_id:
            continue
        pages: list[dict[str, Any]] = []
        for page_number, page in enumerate(segment.get("pages") or [], 1):
            if not isinstance(page, Mapping):
                continue
            raw_path = str(page.get("path") or "").strip()
            expected_sha = str(page.get("sha256") or "").strip().lower()
            if not raw_path or not expected_sha:
                raise RuntimeError(
                    f"review bundle source is missing path/SHA for {segment_id} page {page_number}"
                )
            page_path = Path(raw_path)
            if not page_path.is_absolute() and not page_path.is_file():
                page_path = review_index_path.parent / page_path
            if not page_path.is_file():
                raise RuntimeError(f"review bundle source page is missing: {page_path}")
            actual_sha = _file_sha256(page_path)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"review bundle source page changed: {page_path} expected {expected_sha}, got {actual_sha}"
                )
            page_id = f"{segment_id}:page_{page_number:03d}"
            discovered_page_ids.add(page_id)
            if requested_page_id_set and page_id not in requested_page_id_set:
                continue
            pages.append(
                {
                    "page_id": page_id,
                    "page_number": page_number,
                    "path": str(page_path),
                    "sha256": actual_sha,
                    "first_frame": int(page.get("first_frame") or 0),
                    "last_frame": int(page.get("last_frame") or 0),
                }
            )
        if pages:
            source_segments.append({"segment_id": segment_id, "pages": pages})
    if requested_page_id_set:
        unknown = sorted(requested_page_id_set - discovered_page_ids)
        if unknown:
            raise RuntimeError("unknown review page ids requested for bundling: " + ", ".join(unknown))
    if not source_segments:
        raise RuntimeError("review index contains no bundleable pages")

    index_path = output_dir / "index.json"
    if index_path.is_file():
        existing = _read_json(index_path)
        reusable = (
            str(existing.get("review_index_sha256") or "") == review_index_sha
            and int(existing.get("pages_per_bundle") or 0) == pages_per_bundle
            and int(existing.get("columns") or 0) == columns
            and list(existing.get("included_page_ids") or []) == requested_page_ids
            and existing.get("authoritative_for_truth") is False
        )
        if reusable:
            for segment in existing.get("segments") or []:
                if not isinstance(segment, Mapping):
                    reusable = False
                    break
                for bundle in segment.get("bundles") or []:
                    if not isinstance(bundle, Mapping):
                        reusable = False
                        break
                    bundle_path = Path(str(bundle.get("path") or ""))
                    if not bundle_path.is_absolute():
                        bundle_path = output_dir / bundle_path
                    if (
                        not bundle_path.is_file()
                        or _file_sha256(bundle_path) != str(bundle.get("sha256") or "").lower()
                    ):
                        reusable = False
                        break
                if not reusable:
                    break
        if reusable:
            return {**existing, "reused": True}
        raise RuntimeError(
            f"review bundle directory contains a stale or changed index; remove this disposable directory before rebuilding: {output_dir}"
        )
    recovered_partial_output = False
    if output_dir.exists() and any(output_dir.iterdir()):
        # Bundles are disposable navigation over hash-verified authoritative
        # review pages. If generation is interrupted before index.json is
        # committed, the partial directory has no reusable contract and is safe
        # to replace from the still-verified source pages. An existing index is
        # handled above and remains fail-closed when stale or changed.
        shutil.rmtree(output_dir)
        recovered_partial_output = True

    output_dir.mkdir(parents=True, exist_ok=True)
    result_segments: list[dict[str, Any]] = []
    bundle_count = 0
    source_page_count = 0
    for segment in source_segments:
        segment_id = str(segment["segment_id"])
        segment_dir = output_dir / segment_id
        segment_dir.mkdir(parents=True, exist_ok=True)
        bundles: list[dict[str, Any]] = []
        pages = list(segment["pages"])
        runs: list[list[dict[str, Any]]] = []
        for page in pages:
            if not runs or int(page["page_number"]) != int(runs[-1][-1]["page_number"]) + 1:
                runs.append([page])
            else:
                runs[-1].append(page)
        bundle_number = 0
        for run in runs:
            for offset in range(0, len(run), pages_per_bundle):
                subset = run[offset : offset + pages_per_bundle]
                bundle_number += 1
                decoded: list[Any] = []
                for page in subset:
                    image = cv2.imread(str(page["path"]), cv2.IMREAD_COLOR)
                    if image is None:
                        raise RuntimeError(f"could not decode review bundle source page: {page['path']}")
                    decoded.append(image)
                cell_height = max(int(image.shape[0]) for image in decoded)
                cell_width = max(int(image.shape[1]) for image in decoded)
                rows = math.ceil(len(decoded) / columns)
                sheet = np.zeros((rows * cell_height, columns * cell_width, 3), dtype=np.uint8)
                for cell_index, image in enumerate(decoded):
                    row_no, column_no = divmod(cell_index, columns)
                    y = row_no * cell_height
                    x = column_no * cell_width
                    height, width = image.shape[:2]
                    sheet[y : y + height, x : x + width] = image
                first_page = int(subset[0]["page_number"])
                last_page = int(subset[-1]["page_number"])
                bundle_path = segment_dir / f"pages_{first_page:03d}_{last_page:03d}.jpg"
                if not cv2.imwrite(str(bundle_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f"could not write review bundle: {bundle_path}")
                bundles.append(
                    {
                        "bundle_number": bundle_number,
                        "path": str(bundle_path),
                        "sha256": _file_sha256(bundle_path),
                        "source_page_ids": [str(page["page_id"]) for page in subset],
                        "first_frame": int(subset[0]["first_frame"]),
                        "last_frame": int(subset[-1]["last_frame"]),
                        "source_page_count": len(subset),
                    }
                )
                bundle_count += 1
                source_page_count += len(subset)
        result_segments.append(
            {
                "segment_id": segment_id,
                "source_page_count": len(pages),
                "bundle_count": len(bundles),
                "bundles": bundles,
            }
        )

    payload = {
        "schema_version": 1,
        "purpose": "disposable reviewer navigation bundles over hash-verified exhaustive-review pages",
        "authoritative_for_truth": False,
        "review_index": str(review_index_path),
        "review_index_sha256": review_index_sha,
        "pages_per_bundle": pages_per_bundle,
        "columns": columns,
        "included_page_ids": requested_page_ids,
        "source_page_count": source_page_count,
        "bundle_count": bundle_count,
        "recovered_partial_output": recovered_partial_output,
        "segments": result_segments,
        "reused": False,
    }
    _write_json(index_path, payload)
    return payload


def build_event_review(
    score_path: Path,
    media_root: Path,
    output_dir: Path,
    *,
    context_seconds: float,
    tiles_per_page: int,
    columns: int,
    include_matches: bool = False,
) -> dict[str, Any]:
    """Render every saved A/B frame around scored live events.

    This is deliberately post-truth tooling. It consumes a frozen score artifact,
    so it cannot be used to establish the original blind truth. Its purpose is
    fast falsification, exact actor-linkage review, and truth-error diagnosis
    after scoring.
    """

    import cv2
    import numpy as np

    if context_seconds < 0.0:
        raise ValueError("context_seconds must be non-negative")
    if tiles_per_page <= 0 or columns <= 0:
        raise ValueError("tiles_per_page and columns must be positive")

    report = _read_json(score_path)
    score = report.get("score") or {}
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(category: str, session_id: str, event: Mapping[str, Any]) -> None:
        event_id = str(event.get("event_id") or "").strip()
        if not event_id:
            return
        key = (session_id, event_id)
        if key in seen:
            return
        seen.add(key)
        candidates.append({"category": category, "session_id": session_id, "event": dict(event)})

    for item in score.get("unmatched_events") or []:
        add("unmatched", str(item["session_id"]), item["event"])
    for item in score.get("unclassified_events") or []:
        add("unclassified", str(item["session_id"]), item["event"])
    if include_matches:
        for item in score.get("matches") or []:
            add("match", str(item["session_id"]), item["event"])

    candidates.sort(
        key=lambda item: (
            float((item["event"].get("clip_interval_seconds") or [math.inf])[0]),
            str((item["event"].get("wall_interval_utc") or [""])[0]),
            item["session_id"],
            str(item["event"].get("event_id")),
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for item in candidates:
        session_id = item["session_id"]
        event = item["event"]
        event_id = str(event["event_id"])
        short_event_id = event_id.rsplit(":", 1)[-1]
        clip_relative = event.get("clip_interval_seconds") is not None
        if clip_relative:
            event_interval = _clip_interval(
                event.get("clip_interval_seconds"), label=f"event {event_id} clip_interval_seconds"
            )
            render_interval = (event_interval[0] - context_seconds, event_interval[1] + context_seconds)
        else:
            event_interval = (
                _required_time(event["wall_interval_utc"][0]),
                _required_time(event["wall_interval_utc"][1]),
            )
            render_interval = (
                event_interval[0] - timedelta(seconds=context_seconds),
                event_interval[1] + timedelta(seconds=context_seconds),
            )

        session_dir = media_root / session_id
        if clip_relative:
            session_start = None
            timing = _timing_source_relative_offsets(session_dir / "timing.jsonl")
        else:
            manifest = _read_json(session_dir / "manifest.json")
            session_start = _required_time(manifest["started_at"])
            timing = _timing_offsets(session_dir / "timing.jsonl")

        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release()
            cap_b.release()
            raise RuntimeError(f"could not open paired video for {session_id} event {event_id}")
        try:
            fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
            fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
            count_a = int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT))
            count_b = int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps_a <= 0.0 or fps_b <= 0.0 or abs(fps_a - fps_b) > 0.01 or count_a != count_b:
                raise RuntimeError(
                    f"unaligned saved pair for {session_id}: A={count_a}@{fps_a}, B={count_b}@{fps_b}"
                )

            frame_coordinates: list[tuple[int, Any]] = []
            for frame_index in range(count_a):
                if clip_relative and frame_index not in timing:
                    raise RuntimeError(f"strict source timing is missing frame {frame_index} for {session_id}")
                offset_seconds = timing.get(frame_index, frame_index / fps_a)
                coordinate = (
                    float(offset_seconds)
                    if clip_relative
                    else session_start + timedelta(seconds=float(offset_seconds))
                )
                if render_interval[0] <= coordinate <= render_interval[1]:
                    frame_coordinates.append((frame_index, coordinate))
            if not frame_coordinates:
                raise RuntimeError(f"no saved frames around {session_id} event {event_id}")

            first_frame, last_frame = frame_coordinates[0][0], frame_coordinates[-1][0]
            cap_a.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            wanted = {frame_index: coordinate for frame_index, coordinate in frame_coordinates}
            rendered: list[tuple[int, Any, Any]] = []
            for frame_index in range(first_frame, last_frame + 1):
                ok_a, frame_a = cap_a.read()
                ok_b, frame_b = cap_b.read()
                if not ok_a or not ok_b or frame_a is None or frame_b is None:
                    raise RuntimeError(f"could not decode {session_id} frame {frame_index}")
                coordinate = wanted.get(frame_index)
                if coordinate is None:
                    continue
                tile_width = 320
                tile_height = 204
                rel = (
                    float(coordinate) - float(event_interval[0])
                    if clip_relative
                    else (coordinate - event_interval[0]).total_seconds()
                )
                marker = " EVENT" if event_interval[0] <= coordinate <= event_interval[1] else ""
                coordinate_label = (
                    f"t={float(coordinate):.3f}s"
                    if clip_relative
                    else _iso(coordinate)
                )
                tile = _render_review_pair_tile(
                    frame_a,
                    frame_b,
                    header_lines=[
                        f"{short_event_id} {event.get('direction')} {item['category']} f={frame_index} rel={rel:+.3f}s{marker}",
                        coordinate_label,
                    ],
                    camera_width=tile_width,
                    tile_height=tile_height,
                )
                rendered.append((frame_index, coordinate, tile))

            event_dir = output_dir / f"{session_id}_event_{short_event_id}"
            event_dir.mkdir(parents=True, exist_ok=True)
            pages: list[dict[str, Any]] = []
            tile_width = 320
            tile_height = 204
            for page_no, offset in enumerate(range(0, len(rendered), tiles_per_page), 1):
                subset = rendered[offset : offset + tiles_per_page]
                page_rows = math.ceil(len(subset) / columns)
                sheet = np.zeros((page_rows * tile_height, columns * tile_width * 2, 3), dtype=np.uint8)
                for tile_index, (_, _, tile) in enumerate(subset):
                    row_no, column_no = divmod(tile_index, columns)
                    y = row_no * tile_height
                    x = column_no * tile_width * 2
                    sheet[y : y + tile_height, x : x + tile_width * 2] = tile
                page_path = event_dir / f"page_{page_no:03d}.jpg"
                if not cv2.imwrite(str(page_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise RuntimeError(f"could not write event review page {page_path}")
                page_row = {
                    "path": str(page_path),
                    "sha256": _file_sha256(page_path),
                    "first_frame": subset[0][0],
                    "last_frame": subset[-1][0],
                    "tiles": len(subset),
                }
                if clip_relative:
                    page_row["first_clip_time_seconds"] = round(float(subset[0][1]), 6)
                    page_row["last_clip_time_seconds"] = round(float(subset[-1][1]), 6)
                else:
                    page_row["first_wall_time"] = _iso(subset[0][1])
                    page_row["last_wall_time"] = _iso(subset[-1][1])
                pages.append(page_row)

            event_row = {
                "category": item["category"],
                "session_id": session_id,
                "event_id": event_id,
                "direction": event.get("direction"),
                "context_seconds": context_seconds,
                "saved_fps": fps_a,
                "frames_rendered": len(rendered),
                "pages": pages,
            }
            if clip_relative:
                event_row["clip_interval_seconds"] = list(event_interval)
            else:
                event_row["event_interval_utc"] = list(event["wall_interval_utc"])
            rows.append(event_row)
        finally:
            cap_a.release()
            cap_b.release()

    payload = {
        "schema_version": 1,
        "purpose": "post-truth every-saved-frame review around scored live events",
        "score": {"path": str(score_path), "sha256": _sha256_text(score_path)},
        "review_layout": {
            "left_camera": "A / INSIDE",
            "right_camera": "B / OUTSIDE",
            "center_divider": True,
            "in_frame_camera_labels": True,
        },
        "include_matches": include_matches,
        "events": rows,
    }
    _write_json(output_dir / "index.json", payload)
    return payload


def audit_status(frozen_dir: Path, output_path: Path | None = None) -> dict[str, Any]:
    """Derive the independent-audit evidence queue from immutable artifacts.

    This deliberately reads only already-frozen repository JSON. It does not
    touch recorder media, manifests, samples, or live candidate output. The
    result is a convenience view, not another source of truth.
    """

    if not frozen_dir.is_dir():
        raise RuntimeError(f"frozen artifact directory does not exist: {frozen_dir}")

    selections: dict[str, dict[str, Any]] = {}
    preservations: list[dict[str, Any]] = []
    truths_by_selection: dict[str, list[dict[str, Any]]] = defaultdict(list)
    truth_by_sha: dict[str, dict[str, Any]] = {}
    scores_by_selection: dict[str, list[dict[str, Any]]] = defaultdict(list)
    qualifications_by_selection: dict[str, list[dict[str, Any]]] = defaultdict(list)
    standalone_acquisition_faults: list[dict[str, Any]] = []
    standalone_qualification_errors: list[str] = []
    unreadable: list[dict[str, str]] = []
    artifacts: list[tuple[Path, Mapping[str, Any], str]] = []

    for path in sorted(frozen_dir.glob("*.json")):
        try:
            payload = _read_json(path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            unreadable.append({"path": str(path), "error": str(exc)})
            continue
        if not isinstance(payload, Mapping):
            continue
        artifact_sha = _sha256_text(path)
        artifacts.append((path, payload, artifact_sha))

    artifacts_by_sha = {artifact_sha: (path, payload) for path, payload, artifact_sha in artifacts}
    invalidated_shas: set[str] = set()
    invalidations: list[dict[str, Any]] = []
    invalidation_errors: list[str] = []
    for path, payload, artifact_sha in artifacts:
        if str(payload.get("evidence_class") or "") != "frozen evidence invalidation":
            continue
        reason = str(payload.get("reason") or "").strip()
        references = payload.get("invalidates")
        errors: list[str] = []
        targets: list[dict[str, str]] = []
        if not reason:
            errors.append(f"invalidation {path} has no reason")
        if not isinstance(references, list) or not references:
            errors.append(f"invalidation {path} has no invalidates list")
            references = []
        seen_targets: set[str] = set()
        for reference in references:
            if not isinstance(reference, Mapping):
                errors.append(f"invalidation {path} contains a non-object target")
                continue
            target_sha = str(reference.get("sha256") or "").strip()
            target_path_hint = str(reference.get("path") or "").strip()
            if not target_sha:
                errors.append(f"invalidation {path} contains a target without sha256")
                continue
            if target_sha == artifact_sha:
                errors.append(f"invalidation {path} cannot invalidate itself")
                continue
            if target_sha in seen_targets:
                errors.append(f"invalidation {path} repeats target SHA {target_sha}")
                continue
            seen_targets.add(target_sha)
            target = artifacts_by_sha.get(target_sha)
            if target is None:
                errors.append(f"invalidation {path} references unknown artifact SHA {target_sha}")
                continue
            target_path, _target_payload = target
            if target_path_hint and Path(target_path_hint).name != target_path.name:
                errors.append(
                    f"invalidation {path} path hint {target_path_hint!r} does not match SHA target {target_path.name!r}"
                )
                continue
            targets.append({"path": str(target_path), "sha256": target_sha})
        if errors:
            invalidation_errors.extend(errors)
        else:
            invalidated_shas.update(row["sha256"] for row in targets)
        invalidations.append(
            {
                "path": str(path),
                "sha256": artifact_sha,
                "reason": reason,
                "valid": not errors,
                "invalidates": targets,
                "errors": errors,
            }
        )

    for path, payload, artifact_sha in artifacts:
        if str(payload.get("evidence_class") or "") == "frozen evidence invalidation":
            continue
        if artifact_sha in invalidated_shas:
            continue
        policy = payload.get("selection_policy")
        if (
            isinstance(policy, Mapping)
            and bool(policy.get("validation_audit_only"))
            and isinstance(payload.get("selected_media"), list)
        ):
            sessions = [
                str(row.get("session_id") or "")
                for row in payload.get("selected_media") or []
                if isinstance(row, Mapping) and str(row.get("session_id") or "")
            ]
            local_starts = [
                str(row.get("directory_local_started_at") or "")
                for row in (((payload.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or [])
                if isinstance(row, Mapping) and str(row.get("directory_local_started_at") or "")
            ]
            detail_rows = [
                {
                    "session_id": str(row.get("session_id") or ""),
                    "directory_local_started_at": str(row.get("directory_local_started_at") or ""),
                    "duration_seconds": float(row.get("duration_seconds") or 0.0),
                    "target_fps": float(row.get("target_fps") or 0.0),
                    "paired_samples": int(row.get("paired_samples") or 0),
                    "source_timing_continuous": bool(row.get("source_timing_continuous")),
                    "max_source_gap_ms": float(row.get("max_source_gap_ms") or 0.0),
                    "source_gap_limit_ms": float(row.get("source_gap_limit_ms") or 0.0),
                }
                for row in (((payload.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions") or [])
                if isinstance(row, Mapping) and str(row.get("session_id") or "")
            ]
            if bool(policy.get("preservation_only")) or str(policy.get("queue_role") or "") == "preservation_only":
                preservations.append(
                    {
                        "path": str(path),
                        "sha256": artifact_sha,
                        "session_ids": sessions,
                        "local_starts": local_starts,
                        "session_details": detail_rows,
                    }
                )
                continue
            selections[artifact_sha] = {
                "path": str(path),
                "sha256": artifact_sha,
                "session_ids": sessions,
                "local_starts": local_starts,
                "session_details": detail_rows,
                "queue_role": str(policy.get("queue_role") or "review_queue"),
                "acquisition_qualification_only": bool(
                    policy.get("acquisition_qualification_only")
                ),
                "positive_discovery_allowed": bool(
                    policy.get("positive_discovery_allowed")
                ),
                "media_seconds": round(sum(float(row["duration_seconds"]) for row in detail_rows), 6),
            }
            continue

        evidence_class = str(payload.get("evidence_class") or "")
        qualification = str(payload.get("qualification") or "")
        qualification_basis = str(payload.get("qualification_basis") or "")
        selection_ref = payload.get("selection")
        selection_sha = (
            str(selection_ref.get("sha256") or "")
            if isinstance(selection_ref, Mapping)
            else ""
        )
        if (
            evidence_class == "candidate-blind audit acquisition qualification"
            and qualification == "unscorable_acquisition_fault"
            and qualification_basis == "missing_required_audit_media"
            and not selection_sha
        ):
            session_ids = [str(value) for value in payload.get("session_ids") or [] if value]
            segments = [
                dict(segment)
                for segment in payload.get("segments") or []
                if isinstance(segment, Mapping)
            ]
            segment_ids = [str(segment.get("session_id") or "") for segment in segments]
            errors: list[str] = []
            if not session_ids or len(set(session_ids)) != len(session_ids):
                errors.append(f"standalone acquisition fault {path} has invalid session_ids")
            if sorted(segment_ids) != sorted(session_ids):
                errors.append(f"standalone acquisition fault {path} segments do not cover exactly its sessions")
            if bool(payload.get("candidate_output_opened")):
                errors.append(f"standalone acquisition fault {path} is not candidate-output-blind")
            if bool(payload.get("candidate_performance_denominator")):
                errors.append(f"standalone acquisition fault {path} incorrectly enters the performance denominator")
            for segment in segments:
                missing = [str(value) for value in segment.get("missing_required_safe_files") or [] if value]
                if not missing:
                    errors.append(f"standalone acquisition fault {path} has a segment without missing safe media")
            if errors:
                standalone_qualification_errors.extend(errors)
            else:
                detail_rows: list[dict[str, Any]] = []
                for segment in segments:
                    session_id = str(segment["session_id"])
                    started = _session_started_at_from_id(session_id)
                    local_started = (
                        started.astimezone(CAMBODIA).isoformat(timespec="seconds")
                        if started is not None
                        else str(segment.get("started_at") or "")
                    )
                    detail_rows.append(
                        {
                            "session_id": session_id,
                            "directory_local_started_at": local_started,
                            "duration_seconds": 0.0,
                            "target_fps": 0.0,
                            "paired_samples": 0,
                            "source_timing_continuous": False,
                            "max_source_gap_ms": 0.0,
                            "source_gap_limit_ms": 0.0,
                            "missing_required_safe_files": list(segment.get("missing_required_safe_files") or []),
                            "safe_file_bytes": dict(segment.get("safe_file_bytes") or {}),
                        }
                    )
                qualification_row = {
                    "path": str(path),
                    "sha256": artifact_sha,
                    "selection_sha256": "",
                    "session_ids": session_ids,
                    "qualification_basis": qualification_basis,
                    "failed_cameras_by_session": {},
                    "candidate_output_opened": False,
                    "candidate_performance_denominator": False,
                    "reason": str(payload.get("reason") or ""),
                    "positive_search_review_complete": bool(
                        isinstance(payload.get("positive_search"), Mapping)
                        and (payload.get("positive_search") or {}).get("review_complete")
                    ),
                    "positive_search_visible_crossing_found": (
                        (payload.get("positive_search") or {}).get("visible_crossing_found")
                        if isinstance(payload.get("positive_search"), Mapping)
                        else None
                    ),
                }
                standalone_acquisition_faults.append(
                    {
                        "path": str(path),
                        "sha256": artifact_sha,
                        "session_ids": session_ids,
                        "local_starts": [row["directory_local_started_at"] for row in detail_rows],
                        "session_details": detail_rows,
                        "queue_role": "closed_acquisition_fault",
                        "acquisition_qualification_only": True,
                        "positive_discovery_allowed": False,
                        "media_seconds": 0.0,
                        "remote_media_unavailable": True,
                        "status": "acquisition_fault",
                        "truth_artifacts": [],
                        "truth_reviewed_session_ids": [],
                        "truth_frozen_unscored_session_ids": [],
                        "score_artifacts": [],
                        "valid_score_artifacts": [],
                        "scored_session_ids": [],
                        "qualification_artifacts": [qualification_row],
                        "valid_qualification_artifacts": [qualification_row],
                        "unspent_session_ids": [],
                        "chain_errors": [],
                    }
                )
            continue
        if (
            evidence_class == "candidate-blind audit acquisition qualification"
            and selection_sha
            and qualification == "unscorable_acquisition_fault"
        ):
            if not qualification_basis and isinstance(
                payload.get("visual_observability_policy"), Mapping
            ):
                # Older visual-observability fault artifacts predate the explicit
                # qualification_basis field, but their frozen structure is already
                # unambiguous. Derive the same stable category without rewriting
                # append-only evidence.
                qualification_basis = "saved_media_visual_observability"
            if not qualification_basis:
                qualification_basis = "unspecified_legacy"
            failed_cameras_by_session: dict[str, list[str]] = {}
            for segment in payload.get("segments") or []:
                if not isinstance(segment, Mapping):
                    continue
                session_id = str(segment.get("session_id") or "")
                visual = segment.get("visual_observability")
                cameras = visual.get("cameras") if isinstance(visual, Mapping) else None
                if not session_id or not isinstance(cameras, Mapping):
                    continue
                failed = sorted(
                    str(camera_id)
                    for camera_id, camera in cameras.items()
                    if isinstance(camera, Mapping)
                    and camera.get("absence_observable") is False
                )
                if failed:
                    failed_cameras_by_session[session_id] = failed
            qualifications_by_selection[selection_sha].append(
                {
                    "path": str(path),
                    "sha256": artifact_sha,
                    "selection_sha256": selection_sha,
                    "session_ids": [str(value) for value in payload.get("session_ids") or [] if value],
                    "qualification_basis": qualification_basis,
                    "failed_cameras_by_session": failed_cameras_by_session,
                    "candidate_output_opened": bool(payload.get("candidate_output_opened")),
                    "candidate_performance_denominator": bool(payload.get("candidate_performance_denominator")),
                    "reason": str(payload.get("reason") or ""),
                    "positive_search_review_complete": bool(
                        isinstance(payload.get("positive_search"), Mapping)
                        and (payload.get("positive_search") or {}).get("review_complete")
                    ),
                    "positive_search_visible_crossing_found": (
                        (payload.get("positive_search") or {}).get("visible_crossing_found")
                        if isinstance(payload.get("positive_search"), Mapping)
                        else None
                    ),
                }
            )
            continue
        if bool(payload.get("truth_frozen_before_live_output_review")) and selection_sha:
            reviewed_segment_rows = [
                item
                for item in payload.get("reviewed_segments") or []
                if isinstance(item, Mapping)
            ]
            crossing_rows = [
                {
                    "truth_id": str(item.get("truth_id") or ""),
                    "session_id": str(item.get("session_id") or ""),
                    "direction": str(item.get("direction") or ""),
                }
                for item in payload.get("crossings") or []
                if isinstance(item, Mapping)
            ]
            reviewed_segments = [
                {
                    "session_id": str(item.get("session_id") or ""),
                    "review_mode": str(item.get("review_mode") or ""),
                    "exhaustive_for_physical_crossings": bool(
                        item.get("exhaustive_for_physical_crossings")
                    ),
                }
                for item in reviewed_segment_rows
            ]
            row = {
                "path": str(path),
                "sha256": artifact_sha,
                "selection_sha256": selection_sha,
                "truth_crossings": int(((payload.get("summary") or {}).get("truth_crossings") or 0)),
                "crossings": crossing_rows,
                "reviewed_segments": reviewed_segments,
                "reviewed_session_ids": sorted(
                    {
                        str(item.get("session_id") or "")
                        for item in reviewed_segment_rows
                        if str(item.get("session_id") or "")
                    }
                ),
                "reviewed_segments_present": "reviewed_segments" in payload,
            }
            truths_by_selection[selection_sha].append(row)
            truth_by_sha[artifact_sha] = row
            continue

        if (
            str(payload.get("evidence_class") or "")
            in {
                "post-truth actual saved live V30 pilot score",
                "post-truth actual saved live passage pilot score",
            }
            and selection_sha
            and isinstance(payload.get("score"), Mapping)
        ):
            truth_ref = payload.get("truth") or {}
            score = payload.get("score") or {}
            scores_by_selection[selection_sha].append(
                {
                    "path": str(path),
                    "sha256": artifact_sha,
                    "selection_sha256": selection_sha,
                    "truth_sha256": str(truth_ref.get("sha256") or "") if isinstance(truth_ref, Mapping) else "",
                    "truth_crossings": int(score.get("truth_crossings") or 0),
                    "true_positive": int(score.get("true_positive") or 0),
                    "emitted_events": int(score.get("emitted_events") or 0),
                    "observed_emitted_events": int(score.get("observed_emitted_events") or 0),
                    "false_positive": int(score.get("false_positive") or 0),
                    "false_negative": int(score.get("false_negative") or 0),
                    "unclassified_event_count": int(score.get("unclassified_event_count") or 0),
                    "precision": score.get("precision"),
                    "recall": score.get("recall"),
                    "precision_wilson_lower95": score.get("precision_wilson_lower95"),
                    "recall_wilson_lower95": score.get("recall_wilson_lower95"),
                    "false_event_wilson_upper95": score.get("false_event_wilson_upper95"),
                    "wrong_direction_event_count": len(score.get("wrong_direction_events") or []),
                    "duplicate_event_count": len(score.get("duplicate_events") or []),
                }
            )

    rows: list[dict[str, Any]] = []
    all_sessions: set[str] = set()
    pending_sessions: set[str] = set()
    chain_error_count = len(invalidation_errors) + len(standalone_qualification_errors)
    for selection_sha, selection in sorted(
        selections.items(), key=lambda item: (item[1]["local_starts"], item[1]["path"])
    ):
        truth_rows = sorted(truths_by_selection.get(selection_sha, []), key=lambda row: row["path"])
        score_rows = sorted(scores_by_selection.get(selection_sha, []), key=lambda row: row["path"])
        qualification_rows = sorted(
            qualifications_by_selection.get(selection_sha, []), key=lambda row: row["path"]
        )
        chain_errors: list[str] = []
        expected_sessions = set(selection["session_ids"])

        def truth_sessions(truth_row: Mapping[str, Any]) -> set[str]:
            explicit = {
                str(value)
                for value in truth_row.get("reviewed_session_ids") or []
                if value
            }
            if explicit:
                unknown = explicit - expected_sessions
                if unknown:
                    chain_errors.append(
                        f"truth {truth_row['path']} reviews sessions outside its selection: "
                        + ", ".join(sorted(unknown))
                    )
                    return set()
                return explicit
            # Old single-session truth artifacts sometimes omitted the detailed
            # reviewed_segments ledger. Preserve that legacy interpretation, but
            # never guess that an empty multi-session truth spent the whole batch.
            if len(expected_sessions) == 1:
                return set(expected_sessions)
            if not bool(truth_row.get("reviewed_segments_present")):
                return set(expected_sessions)
            return set()

        truth_reviewed_sessions = set().union(
            *(truth_sessions(row) for row in truth_rows)
        ) if truth_rows else set()
        valid_score_rows: list[dict[str, Any]] = []
        scored_sessions: set[str] = set()
        for score_row in score_rows:
            truth_sha = str(score_row.get("truth_sha256") or "")
            truth_row = truth_by_sha.get(truth_sha)
            if truth_row is None:
                chain_errors.append(f"score {score_row['path']} references unknown truth SHA {truth_sha or '<missing>'}")
                continue
            if truth_row["selection_sha256"] != selection_sha:
                chain_errors.append(f"score {score_row['path']} truth is bound to a different selection")
                continue
            score_sessions = truth_sessions(truth_row)
            if not score_sessions:
                chain_errors.append(
                    f"score {score_row['path']} cannot resolve the truth-reviewed sessions"
                )
                continue
            scored_sessions.update(score_sessions)
            valid_score_rows.append({**score_row, "scored_session_ids": sorted(score_sessions)})

        valid_qualification_rows: list[dict[str, Any]] = []
        for qualification_row in qualification_rows:
            qualified_sessions = set(qualification_row.get("session_ids") or [])
            if qualified_sessions != expected_sessions:
                chain_errors.append(
                    f"qualification {qualification_row['path']} does not cover exactly the selection sessions"
                )
                continue
            if bool(qualification_row.get("candidate_output_opened")):
                chain_errors.append(
                    f"qualification {qualification_row['path']} is not candidate-output-blind"
                )
                continue
            if bool(qualification_row.get("candidate_performance_denominator")):
                chain_errors.append(
                    f"qualification {qualification_row['path']} incorrectly enters the performance denominator"
                )
                continue
            valid_qualification_rows.append(qualification_row)

        qualified_sessions = set(expected_sessions) if valid_qualification_rows else set()
        truth_frozen_unscored_sessions = truth_reviewed_sessions - scored_sessions
        unspent_sessions = expected_sessions - truth_reviewed_sessions - qualified_sessions
        if unspent_sessions and (truth_reviewed_sessions or valid_score_rows):
            status = "partially_spent"
        elif valid_score_rows:
            status = "scored"
        elif truth_reviewed_sessions:
            status = "truth_frozen_unscored"
        elif valid_qualification_rows:
            status = "acquisition_fault"
        else:
            status = "unspent"
        sessions = list(selection["session_ids"])
        all_sessions.update(sessions)
        pending_sessions.update(unspent_sessions)
        chain_error_count += len(chain_errors)
        rows.append(
            {
                **selection,
                "status": status,
                "truth_artifacts": truth_rows,
                "truth_reviewed_session_ids": sorted(truth_reviewed_sessions),
                "truth_frozen_unscored_session_ids": sorted(truth_frozen_unscored_sessions),
                "score_artifacts": score_rows,
                "valid_score_artifacts": valid_score_rows,
                "scored_session_ids": sorted(scored_sessions),
                "qualification_artifacts": qualification_rows,
                "valid_qualification_artifacts": valid_qualification_rows,
                "unspent_session_ids": sorted(unspent_sessions),
                "chain_errors": chain_errors,
            }
        )

    for row in standalone_acquisition_faults:
        sessions = list(row["session_ids"])
        all_sessions.update(sessions)
        rows.append(row)
    rows.sort(key=lambda row: (list(row.get("local_starts") or []), str(row.get("path") or "")))

    preserved_sessions = {
        session_id
        for preservation in preservations
        for session_id in preservation["session_ids"]
    }
    preserved_unselected_sessions = sorted(preserved_sessions - all_sessions)
    backlog_set = set(preserved_unselected_sessions)
    review_backlog: list[dict[str, Any]] = []
    review_backlog_sessions: list[dict[str, Any]] = []
    for preservation in preservations:
        session_ids = list(preservation["session_ids"])
        local_starts = list(preservation["local_starts"])
        start_by_session = (
            dict(zip(session_ids, local_starts, strict=True))
            if len(session_ids) == len(local_starts)
            else {}
        )
        backlog_ids = [session_id for session_id in session_ids if session_id in backlog_set]
        if not backlog_ids:
            continue
        review_backlog.append(
            {
                "path": preservation["path"],
                "sha256": preservation["sha256"],
                "session_ids": backlog_ids,
                "local_starts": [
                    start_by_session[session_id]
                    for session_id in backlog_ids
                    if session_id in start_by_session
                ],
            }
        )
        details_by_session = {
            str(row.get("session_id") or ""): row
            for row in preservation.get("session_details") or []
            if isinstance(row, Mapping) and str(row.get("session_id") or "")
        }
        for session_id in backlog_ids:
            detail = details_by_session.get(session_id) or {}
            review_backlog_sessions.append(
                {
                    "session_id": session_id,
                    "directory_local_started_at": str(
                        detail.get("directory_local_started_at")
                        or start_by_session.get(session_id)
                        or ""
                    ),
                    "duration_seconds": float(detail.get("duration_seconds") or 0.0),
                    "target_fps": float(detail.get("target_fps") or 0.0),
                    "paired_samples": int(detail.get("paired_samples") or 0),
                    "source_timing_continuous": bool(detail.get("source_timing_continuous")),
                    "max_source_gap_ms": float(detail.get("max_source_gap_ms") or 0.0),
                    "source_gap_limit_ms": float(detail.get("source_gap_limit_ms") or 0.0),
                    "preservation_path": preservation["path"],
                    "preservation_sha256": preservation["sha256"],
                }
            )
    review_backlog_sessions.sort(
        key=lambda row: (
            str(row["directory_local_started_at"]),
            str(row["session_id"]),
        )
    )

    scored_rows = [row for row in rows if row.get("valid_score_artifacts")]
    acquisition_fault_rows = [row for row in rows if row.get("valid_qualification_artifacts")]
    scored_valid_scores = [
        score
        for row in scored_rows
        for score in row.get("valid_score_artifacts") or []
    ]
    scored_session_ids = {
        session_id
        for row in scored_rows
        for session_id in row.get("scored_session_ids") or []
    }
    scored_media_seconds = sum(
        float(detail.get("duration_seconds") or 0.0)
        for row in scored_rows
        for detail in row.get("session_details") or []
        if isinstance(detail, Mapping)
        and str(detail.get("session_id") or "") in scored_session_ids
    )
    scored_truth_crossings = sum(int(row.get("truth_crossings") or 0) for row in scored_valid_scores)
    scored_true_positive = sum(int(row.get("true_positive") or 0) for row in scored_valid_scores)
    scored_recall_identifiable = scored_truth_crossings > 0
    if scored_recall_identifiable:
        scored_recall = scored_true_positive / scored_truth_crossings
        scored_recall_lower95, scored_recall_upper95 = _wilson(
            scored_true_positive, scored_truth_crossings
        )
    else:
        scored_recall = None
        scored_recall_lower95 = None
        scored_recall_upper95 = None

    payload = {
        "schema_version": 1,
        "purpose": "derived status view of frozen independent validation-audit evidence",
        "frozen_dir": str(frozen_dir),
        "summary": {
            "selection_count": len(rows),
            "session_count": len(all_sessions),
            "scored_selection_count": len(scored_rows),
            "truth_frozen_unscored_selection_count": sum(
                bool(row.get("truth_frozen_unscored_session_ids")) for row in rows
            ),
            "acquisition_fault_selection_count": len(acquisition_fault_rows),
            "acquisition_fault_session_count": len(
                {
                    session_id
                    for row in acquisition_fault_rows
                    for session_id in row.get("session_ids") or []
                }
            ),
            "unspent_selection_count": sum(bool(row.get("unspent_session_ids")) for row in rows),
            "unspent_session_count": len(pending_sessions),
            "chain_error_count": chain_error_count,
            "unreadable_artifact_count": len(unreadable),
            "invalidation_count": len(invalidations),
            "valid_invalidation_count": sum(bool(row["valid"]) for row in invalidations),
            "invalidated_artifact_count": len(invalidated_shas),
            "preservation_artifact_count": len(preservations),
            "preserved_session_count": len(preserved_sessions),
            "preserved_unselected_session_count": len(preserved_unselected_sessions),
            "scored_session_count": len(scored_session_ids),
            "scored_media_seconds": round(scored_media_seconds, 6),
            "scored_media_hours": round(scored_media_seconds / 3600.0, 4),
            "scored_truth_crossings": scored_truth_crossings,
            "scored_true_positive": scored_true_positive,
            "scored_false_positive": sum(int(row.get("false_positive") or 0) for row in scored_valid_scores),
            "scored_false_negative": sum(int(row.get("false_negative") or 0) for row in scored_valid_scores),
            "scored_observed_emitted_events": sum(
                int(row.get("observed_emitted_events") or 0) for row in scored_valid_scores
            ),
            "scored_unclassified_event_count": sum(
                int(row.get("unclassified_event_count") or 0) for row in scored_valid_scores
            ),
            "scored_recall_identifiable": scored_recall_identifiable,
            "scored_recall": scored_recall,
            "scored_recall_wilson_lower95": scored_recall_lower95,
            "scored_recall_wilson_upper95": scored_recall_upper95,
        },
        "audits": rows,
        "preservations": preservations,
        "review_backlog": review_backlog,
        "review_backlog_sessions": review_backlog_sessions,
        "invalidations": invalidations,
        "invalidation_errors": invalidation_errors,
        "standalone_qualification_errors": standalone_qualification_errors,
        "unreadable_artifacts": unreadable,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def _prospective_capture_contract(policy: Mapping[str, Any]) -> dict[str, float] | None:
    raw = policy.get("capture_contract")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise RuntimeError("prospective audit capture_contract must be an object")
    expected = float(raw.get("expected_duration_seconds", 0.0))
    tolerance = float(raw.get("completed_media_duration_tolerance_seconds", -1.0))
    if expected <= 0.0 or tolerance < 0.0:
        raise RuntimeError(
            "prospective audit capture_contract requires positive expected_duration_seconds "
            "and non-negative completed_media_duration_tolerance_seconds"
        )
    minimum = expected - tolerance
    maximum = expected + tolerance
    accepted = raw.get("accepted_duration_seconds")
    if isinstance(accepted, Mapping):
        declared_minimum = float(accepted.get("minimum") or 0.0)
        declared_maximum = float(accepted.get("maximum") or 0.0)
        if not math.isclose(declared_minimum, minimum, abs_tol=1e-9) or not math.isclose(
            declared_maximum, maximum, abs_tol=1e-9
        ):
            raise RuntimeError(
                "prospective audit capture_contract accepted duration bounds do not match "
                "expected_duration_seconds +/- completed_media_duration_tolerance_seconds"
            )
    return {
        "expected_duration_seconds": expected,
        "tolerance_seconds": tolerance,
        "minimum_duration_seconds": minimum,
        "maximum_duration_seconds": maximum,
    }


def _capture_contract_observation(
    detail: Mapping[str, Any],
    contract: Mapping[str, float] | None,
) -> dict[str, Any] | None:
    if contract is None:
        return None
    duration = float(detail.get("duration_seconds") or 0.0)
    minimum = float(contract["minimum_duration_seconds"])
    maximum = float(contract["maximum_duration_seconds"])
    return {
        "observed_duration_seconds": duration,
        "expected_duration_seconds": float(contract["expected_duration_seconds"]),
        "tolerance_seconds": float(contract["tolerance_seconds"]),
        "minimum_duration_seconds": minimum,
        "maximum_duration_seconds": maximum,
        "compliant": minimum <= duration <= maximum,
    }


def freeze_prospective_collection_closure(
    policy_path: Path,
    preservation_path: Path | None,
    last_session_id: str,
    output_path: Path,
    *,
    reason: str = "review_backlog_and_storage_capacity",
    empty_cohort: bool = False,
    qualification_eligible: bool = True,
    qualification_ineligibility_reason: str | None = None,
) -> dict[str, Any]:
    """Freeze the last session admitted before an intentional audit pause.

    The closure is operational and candidate-blind. It does not score or alter
    prior evidence. It simply prevents a later resumed collection regime from
    being retroactively folded into this cohort.
    """

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen prospective collection closure: {output_path}")
    ineligibility_reason = str(qualification_ineligibility_reason or "").strip()
    if qualification_eligible and ineligibility_reason:
        raise RuntimeError(
            "qualification-eligible closure cannot declare an ineligibility reason"
        )
    if not qualification_eligible and not ineligibility_reason:
        raise RuntimeError(
            "qualification-ineligible closure requires an explicit ineligibility reason"
        )
    policy = _read_json(policy_path)
    if not isinstance(policy, Mapping):
        raise RuntimeError("prospective collection closure requires a policy JSON object")
    boundary = str(
        ((policy.get("prospective_boundary") or {}).get("last_pre_policy_session_id"))
        or ""
    )
    boundary_time = _session_started_at_from_id(boundary)
    last_time = _session_started_at_from_id(str(last_session_id))
    if boundary_time is None or last_time is None:
        raise RuntimeError("prospective collection closure has an invalid cohort boundary")
    if empty_cohort:
        if str(last_session_id) != boundary:
            raise RuntimeError("empty prospective cohort must close exactly at its pre-policy boundary")
        if preservation_path is not None:
            raise RuntimeError("empty prospective cohort closure must not claim a final preservation")
    elif last_time <= boundary_time:
        raise RuntimeError("prospective collection closure has an invalid cohort boundary")
    rule = policy.get("inclusion_rule") or {}
    if not bool(rule.get("include_every_later_completed_audit")):
        raise RuntimeError("prospective collection closure requires chronological all-audit inclusion")
    if bool(rule.get("motion_or_activity_used_for_inclusion")) or bool(
        rule.get("candidate_output_used_for_inclusion")
    ):
        raise RuntimeError("prospective collection closure refuses content-based inclusion policies")

    final_preservation: dict[str, str] | None = None
    if not empty_cohort:
        if preservation_path is None:
            raise RuntimeError("prospective collection closure requires a preservation artifact")
        preservation = _read_json(preservation_path)
        if not isinstance(preservation, Mapping):
            raise RuntimeError("prospective collection closure requires a preservation JSON object")
        preservation_policy = preservation.get("selection_policy") or {}
        if not isinstance(preservation_policy, Mapping) or not bool(
            preservation_policy.get("validation_audit_only")
        ) or str(preservation_policy.get("queue_role") or "") != "preservation_only":
            raise RuntimeError("prospective collection closure requires validation-audit preservation evidence")
        preserved_ids = {
            str(row.get("session_id") or "")
            for row in preservation.get("selected_media") or []
            if isinstance(row, Mapping) and str(row.get("session_id") or "")
        }
        shards = preservation.get("shards") or {}
        enrichment = (
            (shards.get("high_cadence_enrichment") or {}) if isinstance(shards, Mapping) else {}
        )
        for row in enrichment.get("sessions") or [] if isinstance(enrichment, Mapping) else []:
            if isinstance(row, Mapping) and str(row.get("session_id") or ""):
                preserved_ids.add(str(row.get("session_id")))
        if str(last_session_id) not in preserved_ids:
            raise RuntimeError(
                f"last included session {last_session_id} is not bound by final preservation artifact"
            )
        final_preservation = {
            "path": str(preservation_path),
            "sha256": _sha256_text(preservation_path),
        }

    payload = {
        "schema_version": 1,
        "evidence_class": "prospective validation-audit collection closure",
        "purpose": "candidate-blind upper bound for an intentionally paused prospective audit cohort",
        "prospective_policy": {
            "path": str(policy_path),
            "sha256": _sha256_text(policy_path),
        },
        "final_preservation": final_preservation,
        "cohort_boundary": {
            "last_pre_policy_session_id": boundary,
            "last_included_session_id": None if empty_cohort else str(last_session_id),
            "effective_upper_boundary_session_id": str(last_session_id),
            "last_included_started_at": _iso(last_time),
            "empty_cohort": bool(empty_cohort),
        },
        "collection_after_boundary": {
            "validation_audits_enabled": False,
            "resume_requires_new_prospective_policy": True,
            "future_sessions_belong_to_this_cohort": False,
        },
        "candidate_output_opened_for_closure": False,
        "candidate_performance_used_for_closure": False,
        "qualification": {
            "eligible_for_original_policy_scoring": bool(qualification_eligible),
            "ineligibility_reason": (
                None if qualification_eligible else ineligibility_reason
            ),
        },
        "reason": str(reason),
    }
    _write_json(output_path, payload)
    return {
        "artifact": str(output_path),
        "sha256": _sha256_text(output_path),
        "last_included_session_id": str(last_session_id),
        "empty_cohort": bool(empty_cohort),
        "qualification_eligible": bool(qualification_eligible),
    }


def _prospective_collection_closure(
    frozen_dir: Path,
    policy_path: Path,
) -> dict[str, Any] | None:
    """Return and validate the unique frozen closure for a prospective policy."""

    policy_sha = _sha256_text(policy_path)
    artifacts_by_sha: dict[str, tuple[Path, Mapping[str, Any]]] = {}
    parsed: list[tuple[Path, Mapping[str, Any], str]] = []
    for path in sorted(Path(frozen_dir).glob("*.json")):
        try:
            payload = _read_json(path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping):
            continue
        sha = _sha256_text(path)
        parsed.append((path, payload, sha))
        artifacts_by_sha[sha] = (path, payload)

    matches: list[dict[str, Any]] = []
    for path, payload, sha in parsed:
        if str(payload.get("evidence_class") or "") != "prospective validation-audit collection closure":
            continue
        policy_ref = payload.get("prospective_policy") or {}
        if not isinstance(policy_ref, Mapping) or str(policy_ref.get("sha256") or "") != policy_sha:
            continue
        if bool(payload.get("candidate_output_opened_for_closure")) or bool(
            payload.get("candidate_performance_used_for_closure")
        ):
            raise RuntimeError(f"prospective collection closure {path} is not candidate-blind")
        boundary = payload.get("cohort_boundary") or {}
        if not isinstance(boundary, Mapping):
            raise RuntimeError(f"prospective collection closure {path} has no cohort boundary")
        empty_cohort = bool(boundary.get("empty_cohort"))
        last_session_id = str(
            boundary.get("last_included_session_id")
            or boundary.get("effective_upper_boundary_session_id")
            or ""
        )
        if _session_started_at_from_id(last_session_id) is None:
            raise RuntimeError(f"prospective collection closure {path} has invalid last session")
        if empty_cohort:
            policy_boundary = str(
                ((_read_json(policy_path).get("prospective_boundary") or {}).get("last_pre_policy_session_id"))
                or ""
            )
            if last_session_id != policy_boundary or boundary.get("last_included_session_id") is not None:
                raise RuntimeError(f"prospective collection closure {path} has invalid empty-cohort boundary")
        after = payload.get("collection_after_boundary") or {}
        if not isinstance(after, Mapping) or bool(after.get("validation_audits_enabled")):
            raise RuntimeError(f"prospective collection closure {path} does not describe a pause")
        qualification = payload.get("qualification")
        qualification_eligible = True
        qualification_ineligibility_reason: str | None = None
        if qualification is not None:
            if not isinstance(qualification, Mapping):
                raise RuntimeError(
                    f"prospective collection closure {path} has invalid qualification metadata"
                )
            qualification_eligible = bool(
                qualification.get("eligible_for_original_policy_scoring", True)
            )
            raw_reason = qualification.get("ineligibility_reason")
            qualification_ineligibility_reason = (
                str(raw_reason).strip() if raw_reason is not None else None
            )
            if not qualification_eligible and not qualification_ineligibility_reason:
                raise RuntimeError(
                    f"prospective collection closure {path} is qualification-ineligible without a reason"
                )
        if not empty_cohort:
            preservation_ref = payload.get("final_preservation") or {}
            if not isinstance(preservation_ref, Mapping):
                raise RuntimeError(f"prospective collection closure {path} has no final preservation reference")
            preservation_sha = str(preservation_ref.get("sha256") or "")
            preservation_target = artifacts_by_sha.get(preservation_sha)
            if preservation_target is None:
                raise RuntimeError(
                    f"prospective collection closure {path} references unknown preservation SHA {preservation_sha}"
                )
            preservation_path, preservation_payload = preservation_target
            path_hint = str(preservation_ref.get("path") or "")
            if path_hint and Path(path_hint).name != preservation_path.name:
                raise RuntimeError(
                    f"prospective collection closure {path} preservation path hint does not match its SHA"
                )
            preserved_ids = {
                str(row.get("session_id") or "")
                for row in preservation_payload.get("selected_media") or []
                if isinstance(row, Mapping) and str(row.get("session_id") or "")
            }
            if last_session_id not in preserved_ids:
                raise RuntimeError(
                    f"prospective collection closure {path} last session is not in referenced preservation"
                )
        elif payload.get("final_preservation") is not None:
            raise RuntimeError(f"prospective collection closure {path} empty cohort claims preservation")
        matches.append(
            {
                "path": str(path),
                "sha256": sha,
                "last_included_session_id": last_session_id,
                "last_included_started_at": boundary.get("last_included_started_at"),
                "empty_cohort": empty_cohort,
                "reason": payload.get("reason"),
                "resume_requires_new_prospective_policy": bool(
                    after.get("resume_requires_new_prospective_policy")
                ),
                "qualification_eligible": qualification_eligible,
                "qualification_ineligibility_reason": qualification_ineligibility_reason,
            }
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"prospective policy {policy_path} has multiple collection closures: "
            + ", ".join(row["path"] for row in matches)
        )
    return matches[0] if matches else None


def prospective_audit_status(
    frozen_dir: Path,
    policy_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Derive evidence governed by one frozen prospective audit policy.

    The all-audit status is useful for engineering history, but it can mix
    selections created under different review strategies.  This view keeps the
    prospective denominator honest by admitting only sessions strictly after
    the policy's predeclared boundary.
    """

    policy = _read_json(policy_path)
    boundary = str(
        ((policy.get("prospective_boundary") or {}).get("last_pre_policy_session_id"))
        or ""
    )
    boundary_time = _session_started_at_from_id(boundary)
    if boundary_time is None:
        raise RuntimeError("prospective audit policy has no valid last_pre_policy_session_id")
    rule = policy.get("inclusion_rule") or {}
    if not bool(rule.get("include_every_later_completed_audit")):
        raise RuntimeError("prospective audit policy does not include every later completed audit")
    if bool(rule.get("motion_or_activity_used_for_inclusion")):
        raise RuntimeError("prospective audit policy permits motion/activity-based inclusion")
    if bool(rule.get("candidate_output_used_for_inclusion")):
        raise RuntimeError("prospective audit policy permits candidate-output-based inclusion")
    capture_contract = _prospective_capture_contract(policy)

    status = audit_status(frozen_dir)
    collection_closure = _prospective_collection_closure(frozen_dir, policy_path)
    closure_time = (
        _session_started_at_from_id(str(collection_closure["last_included_session_id"]))
        if collection_closure is not None
        else None
    )

    def is_in_cohort(session_id: str) -> bool:
        started = _session_started_at_from_id(session_id)
        return (
            started is not None
            and started > boundary_time
            and (closure_time is None or started <= closure_time)
        )

    cohort_rows: list[dict[str, Any]] = []
    for row in status.get("audits") or []:
        session_ids = [str(value) for value in row.get("session_ids") or [] if value]
        if session_ids and all(is_in_cohort(session_id) for session_id in session_ids):
            cohort_rows.append(row)

    # A negative-incapable audit can still contain a visible positive crossing.
    # Keep acquisition availability orthogonal to recall scoring: a row with a
    # valid qualification remains an acquisition-fault session even if it later
    # also acquires positive-only truth and a recall score.
    frozen_acquisition_fault_rows = [
        row for row in cohort_rows if row.get("valid_qualification_artifacts")
    ]
    selected_capture_contract_violations: dict[str, dict[str, Any]] = {}
    if capture_contract is not None:
        for row in cohort_rows:
            if any(
                str(qualification.get("qualification_basis") or "")
                == "missing_required_audit_media"
                for qualification in row.get("valid_qualification_artifacts") or []
                if isinstance(qualification, Mapping)
            ):
                # No completed media exists to measure here. The remote safe-file
                # inventory already closed this session as an acquisition fault;
                # do not double-count the same failure as a zero-duration capture.
                continue
            for detail in row.get("session_details") or []:
                if not isinstance(detail, Mapping):
                    continue
                session_id = str(detail.get("session_id") or "")
                if not session_id:
                    continue
                observation = _capture_contract_observation(detail, capture_contract)
                if observation is not None and not bool(observation["compliant"]):
                    selected_capture_contract_violations[session_id] = observation

    def row_has_capture_contract_violation(row: Mapping[str, Any]) -> bool:
        return any(
            str(session_id) in selected_capture_contract_violations
            for session_id in row.get("session_ids") or []
        )

    scored_rows = [
        row
        for row in cohort_rows
        if row.get("valid_score_artifacts") and not row_has_capture_contract_violation(row)
    ]
    acquisition_fault_rows = [
        row
        for row in cohort_rows
        if row.get("valid_qualification_artifacts") or row_has_capture_contract_violation(row)
    ]
    unspent_rows = [
        row
        for row in cohort_rows
        if row.get("unspent_session_ids") and not row_has_capture_contract_violation(row)
    ]
    scores = [
        score
        for row in scored_rows
        for score in row.get("valid_score_artifacts") or []
    ]
    selected_session_ids = {
        session_id
        for row in cohort_rows
        for session_id in row.get("session_ids") or []
    }
    truth_session_ids = {
        str(session_id)
        for row in cohort_rows
        for session_id in row.get("truth_reviewed_session_ids") or []
        if session_id
    }
    frozen_truth_errors: list[str] = []
    frozen_truth_by_id: dict[str, dict[str, str]] = {}
    frozen_truth_by_session: dict[str, int] = defaultdict(int)
    for row in cohort_rows:
        expected_sessions = {
            str(value) for value in row.get("session_ids") or [] if value
        }
        truth_artifacts = [
            artifact
            for artifact in row.get("truth_artifacts") or []
            if isinstance(artifact, Mapping)
        ]
        exhaustive_truth_artifacts = [
            artifact
            for artifact in truth_artifacts
            if any(
                isinstance(segment, Mapping)
                and bool(segment.get("exhaustive_for_physical_crossings"))
                for segment in artifact.get("reviewed_segments") or []
            )
        ]
        # Once exhaustive truth exists for a selection it is authoritative for
        # cohort crossing counts. Earlier sampled-positive artifacts remain
        # immutable provenance only. This also prevents an explicit exhaustive
        # timing refinement from double-counting the sampled predecessor.
        counting_truth_artifacts = exhaustive_truth_artifacts or truth_artifacts
        for truth_artifact in counting_truth_artifacts:
            if not isinstance(truth_artifact, Mapping):
                continue
            crossings = [
                item
                for item in truth_artifact.get("crossings") or []
                if isinstance(item, Mapping)
            ]
            declared = int(truth_artifact.get("truth_crossings") or 0)
            if declared != len(crossings):
                frozen_truth_errors.append(
                    f"truth {truth_artifact.get('path')} declares {declared} crossings "
                    f"but lists {len(crossings)}"
                )
            for crossing in crossings:
                truth_id = str(crossing.get("truth_id") or "").strip()
                session_id = str(crossing.get("session_id") or "").strip()
                if not truth_id or not session_id:
                    frozen_truth_errors.append(
                        f"truth {truth_artifact.get('path')} has a crossing without truth_id/session_id"
                    )
                    continue
                if session_id not in expected_sessions:
                    frozen_truth_errors.append(
                        f"truth {truth_artifact.get('path')} crossing {truth_id} belongs to "
                        f"session {session_id} outside its selection"
                    )
                    continue
                previous = frozen_truth_by_id.get(truth_id)
                normalized = {
                    "truth_id": truth_id,
                    "session_id": session_id,
                    "direction": str(crossing.get("direction") or ""),
                }
                if previous is not None:
                    if previous != normalized:
                        frozen_truth_errors.append(
                            f"conflicting frozen truth_id {truth_id} in the prospective cohort"
                        )
                    continue
                frozen_truth_by_id[truth_id] = normalized
                frozen_truth_by_session[session_id] += 1
    exhaustive_truth_session_ids = {
        str(segment.get("session_id") or "")
        for row in cohort_rows
        for truth_artifact in row.get("truth_artifacts") or []
        if isinstance(truth_artifact, Mapping)
        for segment in truth_artifact.get("reviewed_segments") or []
        if isinstance(segment, Mapping)
        and bool(segment.get("exhaustive_for_physical_crossings"))
        and str(segment.get("session_id") or "")
    }
    positive_discovery_by_session: dict[str, dict[str, Any]] = {}
    for row in cohort_rows:
        if not (
            bool(row.get("acquisition_qualification_only"))
            and bool(row.get("positive_discovery_allowed"))
        ):
            continue
        for session_id in row.get("session_ids") or []:
            if session_id:
                positive_discovery_by_session[str(session_id)] = row
    unspent_session_ids = {
        str(session_id)
        for row in unspent_rows
        for session_id in row.get("unspent_session_ids") or []
        if session_id
    }
    frozen_acquisition_fault_session_ids = {
        session_id
        for row in frozen_acquisition_fault_rows
        for session_id in row.get("session_ids") or []
    }
    acquisition_fault_session_ids = (
        frozen_acquisition_fault_session_ids | set(selected_capture_contract_violations)
    )
    acquisition_fault_basis_sessions: dict[str, set[str]] = defaultdict(set)
    acquisition_fault_camera_sessions: dict[str, set[str]] = defaultdict(set)
    positive_salvage_candidate_session_ids: set[str] = set()
    positive_salvage_reviewed_session_ids: set[str] = set()
    for row in frozen_acquisition_fault_rows:
        bases = {
            str(item.get("qualification_basis") or "unspecified_legacy")
            for item in row.get("valid_qualification_artifacts") or []
            if isinstance(item, Mapping)
        }
        basis = next(iter(bases)) if len(bases) == 1 else "multiple_or_ambiguous"
        acquisition_fault_basis_sessions[basis].update(
            str(session_id) for session_id in row.get("session_ids") or [] if session_id
        )
        # Timing/visual faults invalidate an absence denominator, but the camera
        # bytes may still contain a visible crossing. Keep that salvage
        # opportunity visible without making it blocking queue state. A
        # duration-contract miss is excluded from the frozen review cohort and
        # is therefore not salvageable under that policy.
        candidate_output_opened = any(
            bool(item.get("candidate_output_opened"))
            for item in row.get("valid_qualification_artifacts") or []
            if isinstance(item, Mapping)
        )
        positive_search_complete = any(
            bool(item.get("positive_search_review_complete"))
            and isinstance(item.get("positive_search_visible_crossing_found"), bool)
            for item in row.get("valid_qualification_artifacts") or []
            if isinstance(item, Mapping)
        )
        if positive_search_complete:
            positive_salvage_reviewed_session_ids.update(
                str(session_id) for session_id in row.get("session_ids") or [] if session_id
            )
        if (
            not candidate_output_opened
            and not positive_search_complete
            and bases & {"source_timing_discontinuity", "saved_media_visual_observability"}
        ):
            positive_salvage_candidate_session_ids.update(
                str(session_id)
                for session_id in row.get("session_ids") or []
                if session_id
            )
        for item in row.get("valid_qualification_artifacts") or []:
            if not isinstance(item, Mapping):
                continue
            failed_by_session = item.get("failed_cameras_by_session")
            if not isinstance(failed_by_session, Mapping):
                continue
            for session_id, camera_ids in failed_by_session.items():
                for camera_id in camera_ids or []:
                    acquisition_fault_camera_sessions[str(camera_id)].add(str(session_id))
    # Completion is a property of the physical audit session, not of one
    # selection artifact.  A terminal completion on a derived positive-salvage
    # selection must therefore close the older source-fault debt too.
    positive_salvage_candidate_session_ids.difference_update(
        positive_salvage_reviewed_session_ids
    )
    positive_salvage_candidates: list[dict[str, Any]] = []
    seen_salvage_sessions: set[str] = set()
    salvage_bases = {"source_timing_discontinuity", "saved_media_visual_observability"}
    for row in frozen_acquisition_fault_rows:
        qualifications = [
            item
            for item in row.get("valid_qualification_artifacts") or []
            if isinstance(item, Mapping)
            and str(item.get("qualification_basis") or "") in salvage_bases
            and not bool(item.get("candidate_output_opened"))
        ]
        if not qualifications:
            continue
        if any(
            bool(item.get("positive_search_review_complete"))
            and isinstance(item.get("positive_search_visible_crossing_found"), bool)
            for item in qualifications
        ):
            continue
        bases = sorted({str(item.get("qualification_basis") or "") for item in qualifications})
        for session_id_value in row.get("session_ids") or []:
            session_id = str(session_id_value or "")
            if (
                not session_id
                or session_id not in positive_salvage_candidate_session_ids
                or session_id in positive_salvage_reviewed_session_ids
                or session_id in seen_salvage_sessions
            ):
                continue
            seen_salvage_sessions.add(session_id)
            detail = next(
                (
                    dict(item)
                    for item in row.get("session_details") or []
                    if isinstance(item, Mapping)
                    and str(item.get("session_id") or "") == session_id
                ),
                {},
            )
            failed_cameras = sorted(
                {
                    str(camera_id)
                    for item in qualifications
                    for camera_id in (
                        (item.get("failed_cameras_by_session") or {}).get(session_id) or []
                    )
                }
            )
            pending = positive_discovery_by_session.get(session_id)
            positive_salvage_candidates.append(
                {
                    "session_id": session_id,
                    "directory_local_started_at": str(
                        detail.get("directory_local_started_at")
                        or next(iter(row.get("local_starts") or []), "")
                    ),
                    "duration_seconds": float(
                        detail.get("duration_seconds") or row.get("media_seconds") or 0.0
                    ),
                    "qualification_basis": bases[0] if len(bases) == 1 else "multiple_or_ambiguous",
                    "failed_cameras": failed_cameras,
                    "source_selection": {
                        "path": str(row.get("path") or ""),
                        "sha256": str(row.get("sha256") or ""),
                    },
                    "qualification_artifacts": [
                        {
                            "path": str(item.get("path") or ""),
                            "sha256": str(item.get("sha256") or ""),
                        }
                        for item in qualifications
                    ],
                    "positive_search_selection": (
                        {
                            "path": str(pending.get("path") or ""),
                            "sha256": str(pending.get("sha256") or ""),
                            "status": str(pending.get("status") or ""),
                        }
                        if pending is not None
                        else None
                    ),
                    "positive_truth_already_frozen": session_id in truth_session_ids,
                    "next_action": (
                        "freeze_positive_search_completion_after_visible_truth"
                        if session_id in truth_session_ids
                        else (
                            "review_existing_positive_search_selection"
                            if pending is not None
                            else "freeze_positive_salvage_selection"
                        )
                    ),
                }
            )
    positive_salvage_candidates.sort(
        key=lambda row: (
            _session_started_at_from_id(str(row["session_id"])) or boundary_time,
            str(row["session_id"]),
        )
    )

    if selected_capture_contract_violations:
        acquisition_fault_basis_sessions["completed_media_duration_contract"].update(
            selected_capture_contract_violations
        )

    def local_hour_counts(
        rows: Sequence[Mapping[str, Any]],
        *,
        session_ids: set[str] | None = None,
    ) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            details = row.get("session_details") or []
            for detail in details:
                if not isinstance(detail, Mapping):
                    continue
                session_id = str(detail.get("session_id") or "")
                if session_ids is not None and session_id not in session_ids:
                    continue
                raw = str(detail.get("directory_local_started_at") or "")
                try:
                    hour = datetime.fromisoformat(raw).hour
                except ValueError:
                    started = _session_started_at_from_id(session_id)
                    if started is None:
                        continue
                    hour = started.astimezone(CAMBODIA).hour
                counts[f"{hour:02d}"] += 1
        return dict(sorted(counts.items()))

    acquisition_fault_free_session_ids = selected_session_ids - acquisition_fault_session_ids
    later_preserved = [
        row
        for row in status.get("review_backlog_sessions") or []
        if is_in_cohort(str(row.get("session_id") or ""))
    ]
    preserved_capture_contract_violations: dict[str, dict[str, Any]] = {}
    if capture_contract is not None:
        for row in later_preserved:
            session_id = str(row.get("session_id") or "")
            observation = _capture_contract_observation(row, capture_contract)
            if session_id and observation is not None and not bool(observation["compliant"]):
                preserved_capture_contract_violations[session_id] = observation
    scored_session_ids = {
        str(session_id)
        for row in scored_rows
        for session_id in row.get("scored_session_ids") or []
        if session_id
    }
    scored_seconds = sum(
        float(detail.get("duration_seconds") or 0.0)
        for row in scored_rows
        for detail in row.get("session_details") or []
        if isinstance(detail, Mapping)
        and str(detail.get("session_id") or "") in scored_session_ids
    )
    score_metrics_available = bool(scores)
    truth_crossings = (
        sum(int(score.get("truth_crossings") or 0) for score in scores)
        if score_metrics_available
        else None
    )
    true_positive = (
        sum(int(score.get("true_positive") or 0) for score in scores)
        if score_metrics_available
        else None
    )
    false_positive = (
        sum(int(score.get("false_positive") or 0) for score in scores)
        if score_metrics_available
        else None
    )
    false_negative = (
        sum(int(score.get("false_negative") or 0) for score in scores)
        if score_metrics_available
        else None
    )
    observed_emitted_events = (
        sum(int(score.get("observed_emitted_events") or 0) for score in scores)
        if score_metrics_available
        else None
    )
    unclassified_event_count = (
        sum(int(score.get("unclassified_event_count") or 0) for score in scores)
        if score_metrics_available
        else None
    )
    recall_identifiable = bool(score_metrics_available and truth_crossings)
    if recall_identifiable:
        assert true_positive is not None
        assert truth_crossings is not None
        recall = true_positive / truth_crossings
        recall_lower95, recall_upper95 = _wilson(true_positive, truth_crossings)
    else:
        recall = None
        recall_lower95 = None
        recall_upper95 = None

    stopping_contract = policy.get("stopping_contract") or {}
    acceptance_contract = policy.get("acceptance") or {}
    if not isinstance(acceptance_contract, Mapping):
        raise RuntimeError("prospective acceptance contract must be an object")
    truth_crossing_target: int | None = None
    if isinstance(stopping_contract, Mapping):
        raw_target = stopping_contract.get("minimum_reviewed_truth_crossings")
        if raw_target is not None:
            truth_crossing_target = int(raw_target)
            if truth_crossing_target <= 0:
                raise RuntimeError("prospective stopping truth-crossing target must be positive")
    frozen_truth_crossings = len(frozen_truth_by_id)
    current_acceptance_error_budget = acceptance_error_budget(
        frozen_truth_crossings, acceptance_contract
    )
    stopping_target_acceptance_error_budget = (
        acceptance_error_budget(truth_crossing_target, acceptance_contract)
        if truth_crossing_target is not None
        else None
    )
    truth_cutoff_candidate_session_id: str | None = None
    truth_cutoff_session_id: str | None = None
    unresolved_truth_cutoff_session_ids: list[str] = []
    truth_cutoff_chronology_complete = False
    if truth_crossing_target is not None:
        cumulative_truth = 0
        for session_id in sorted(frozen_truth_by_session):
            cumulative_truth += int(frozen_truth_by_session[session_id])
            if cumulative_truth >= truth_crossing_target:
                truth_cutoff_candidate_session_id = session_id
                break
        truth_target_reached = frozen_truth_crossings >= truth_crossing_target

        # Positive discovery is intentionally allowed to run ahead of exhaustive
        # negative review.  That makes the raw target-reaching session only a
        # *candidate* cutoff until every earlier chronological cohort member has
        # been dispositioned without consulting candidate output.  Otherwise a
        # later-discovered positive in an earlier audit could move the true first
        # target-reaching audit after collection had already been closed.
        if truth_cutoff_candidate_session_id is not None:
            cutoff_time = _session_started_at_from_id(truth_cutoff_candidate_session_id)
            known_session_ids = set(selected_session_ids)
            known_session_ids.update(
                str(row.get("session_id") or "")
                for row in later_preserved
                if row.get("session_id")
            )
            salvageable_fault_session_ids = set().union(
                acquisition_fault_basis_sessions.get("source_timing_discontinuity", set()),
                acquisition_fault_basis_sessions.get("saved_media_visual_observability", set()),
            )
            for session_id in sorted(known_session_ids):
                started = _session_started_at_from_id(session_id)
                if cutoff_time is None or started is None or started > cutoff_time:
                    continue
                if session_id in acquisition_fault_session_ids:
                    if (
                        session_id in salvageable_fault_session_ids
                        and session_id not in positive_salvage_reviewed_session_ids
                    ):
                        unresolved_truth_cutoff_session_ids.append(session_id)
                    continue
                if session_id not in exhaustive_truth_session_ids:
                    unresolved_truth_cutoff_session_ids.append(session_id)
            truth_cutoff_chronology_complete = not unresolved_truth_cutoff_session_ids
            if truth_cutoff_chronology_complete:
                truth_cutoff_session_id = truth_cutoff_candidate_session_id

        if scores and not truth_target_reached:
            frozen_truth_errors.append(
                "candidate score artifacts exist before the candidate-blind truth stopping target was reached"
            )
        if scores and not truth_cutoff_chronology_complete:
            frozen_truth_errors.append(
                "candidate score artifacts exist before chronological camera-only truth review resolved "
                "the first truth-count cutoff"
            )
        if scores and collection_closure is None:
            frozen_truth_errors.append(
                "candidate score artifacts exist before a candidate-blind collection closure was frozen"
            )
        if (
            scores
            and collection_closure is not None
            and not bool(collection_closure.get("qualification_eligible", True))
        ):
            frozen_truth_errors.append(
                "candidate score artifacts exist after the cohort was retired as ineligible for original-policy scoring"
            )
        if (
            scores
            and collection_closure is not None
            and truth_cutoff_session_id is not None
            and str(collection_closure.get("last_included_session_id") or "")
            != truth_cutoff_session_id
        ):
            frozen_truth_errors.append(
                "candidate score artifacts are bound to a cohort whose closure does not match the "
                "predeclared truth-count cutoff"
            )
        performance_session_ids = selected_session_ids - acquisition_fault_session_ids
        missing_exhaustive_truth_session_ids = sorted(
            performance_session_ids - exhaustive_truth_session_ids
        )
        candidate_blind_truth_ready_for_scoring = bool(
            truth_target_reached
            and truth_cutoff_chronology_complete
            and collection_closure is not None
            and bool(collection_closure.get("qualification_eligible", True))
            and not later_preserved
            and not unspent_session_ids
            and not missing_exhaustive_truth_session_ids
            and not frozen_truth_errors
        )
        if scores and missing_exhaustive_truth_session_ids:
            frozen_truth_errors.append(
                "candidate score artifacts exist before exhaustive truth covered all performance "
                "sessions: " + ", ".join(missing_exhaustive_truth_session_ids)
            )
    payload = {
        "schema_version": 1,
        "purpose": "derived status for one frozen prospective chronological validation-audit cohort",
        "policy": {
            "path": str(policy_path),
            "sha256": _sha256_text(policy_path),
            "frozen_candidate": (
                policy.get("frozen_candidate")
                or (
                    (policy.get("candidate") or {}).get("candidate_id")
                    if isinstance(policy.get("candidate"), Mapping)
                    else None
                )
            ),
            "capture_contract": capture_contract,
        },
        "prospective_boundary_session_id": boundary,
        "prospective_boundary_started_at": _iso(boundary_time),
        "collection_closure": collection_closure,
        "acceptance_error_budget": {
            "current_frozen_truth": current_acceptance_error_budget,
            "at_stopping_target": stopping_target_acceptance_error_budget,
            "note": (
                "candidate-blind integer budget implied by the frozen acceptance gates; "
                "does not change the stopping rule or inspect candidate output"
            ),
        },
        "summary": {
            "selected_selection_count": len(cohort_rows),
            "selected_session_count": len(selected_session_ids),
            "scored_selection_count": len(scored_rows),
            "scored_session_count": len(scored_session_ids),
            "acquisition_fault_selection_count": len(acquisition_fault_rows),
            "acquisition_fault_session_count": len(acquisition_fault_session_ids),
            "acquisition_fault_session_fraction": (
                round(len(acquisition_fault_session_ids) / len(selected_session_ids), 6)
                if selected_session_ids
                else 0.0
            ),
            "acquisition_fault_free_session_count": max(
                0, len(selected_session_ids) - len(acquisition_fault_session_ids)
            ),
            "acquisition_fault_free_session_fraction": (
                round(
                    (len(selected_session_ids) - len(acquisition_fault_session_ids))
                    / len(selected_session_ids),
                    6,
                )
                if selected_session_ids
                else 0.0
            ),
            "acquisition_fault_basis_session_counts": {
                basis: len(session_ids)
                for basis, session_ids in sorted(acquisition_fault_basis_sessions.items())
            },
            "acquisition_fault_camera_session_counts": {
                camera_id: len(session_ids)
                for camera_id, session_ids in sorted(acquisition_fault_camera_sessions.items())
            },
            "positive_salvage_candidate_session_count": len(
                positive_salvage_candidate_session_ids
            ),
            "unspent_selection_count": len(unspent_rows),
            "unspent_session_count": len(unspent_session_ids),
            "scored_media_seconds": round(scored_seconds, 6),
            "scored_media_hours": round(scored_seconds / 3600.0, 4),
            "truth_crossings": truth_crossings,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "observed_emitted_events": observed_emitted_events,
            "unclassified_event_count": unclassified_event_count,
            "recall_identifiable": recall_identifiable,
            "recall": recall,
            "recall_wilson_lower95": recall_lower95,
            "recall_wilson_upper95": recall_upper95,
            "recall_evidence_state": (
                "candidate_score_not_opened"
                if not score_metrics_available
                else (
                    "positive_denominator_available"
                    if recall_identifiable
                    else "candidate_score_has_no_positive_truth"
                )
            ),
            "preserved_unselected_session_count": len(later_preserved),
            "chain_error_count": (
                sum(len(row.get("chain_errors") or []) for row in cohort_rows)
                + len(frozen_truth_errors)
            ),
        },
        "local_hour_counts": {
            "selected_sessions": local_hour_counts(cohort_rows),
            "scored_sessions": local_hour_counts(scored_rows, session_ids=scored_session_ids),
            "acquisition_fault_sessions": local_hour_counts(acquisition_fault_rows),
            "acquisition_fault_free_sessions": local_hour_counts(
                cohort_rows,
                session_ids=acquisition_fault_free_session_ids,
            ),
            "positive_salvage_candidate_sessions": local_hour_counts(
                cohort_rows,
                session_ids=positive_salvage_candidate_session_ids,
            ),
            "unspent_sessions": local_hour_counts(unspent_rows, session_ids=unspent_session_ids),
        },
        "audits": cohort_rows,
        "positive_salvage_candidates": positive_salvage_candidates,
        "preserved_unselected_sessions": later_preserved,
    }
    if truth_crossing_target is not None:
        payload["summary"].update(
            {
                "frozen_truth_crossings": frozen_truth_crossings,
                "truth_crossing_target": truth_crossing_target,
                "truth_crossings_remaining": max(
                    0, truth_crossing_target - frozen_truth_crossings
                ),
                "truth_target_reached": frozen_truth_crossings >= truth_crossing_target,
                "truth_cutoff_candidate_session_id": truth_cutoff_candidate_session_id,
                "truth_cutoff_session_id": truth_cutoff_session_id,
                "truth_cutoff_chronology_complete": truth_cutoff_chronology_complete,
                "unresolved_truth_cutoff_session_ids": unresolved_truth_cutoff_session_ids,
                "frozen_truth_session_counts": dict(sorted(frozen_truth_by_session.items())),
                "candidate_score_artifact_count": len(scores),
                "stopping_contract_error_count": len(frozen_truth_errors),
                "exhaustive_truth_session_count": len(exhaustive_truth_session_ids),
                "missing_exhaustive_truth_session_ids": missing_exhaustive_truth_session_ids,
                "candidate_blind_truth_ready_for_scoring": candidate_blind_truth_ready_for_scoring,
            }
        )
        payload["stopping_contract_errors"] = frozen_truth_errors
    if capture_contract is not None:
        payload["summary"].update(
            {
                "capture_contract_violation_session_count": len(
                    set(selected_capture_contract_violations)
                    | set(preserved_capture_contract_violations)
                ),
                "selected_capture_contract_violation_session_count": len(
                    selected_capture_contract_violations
                ),
                "preserved_unselected_capture_contract_violation_session_count": len(
                    preserved_capture_contract_violations
                ),
            }
        )
        payload["capture_contract_violations"] = {
            "selected_sessions": selected_capture_contract_violations,
            "preserved_unselected_sessions": preserved_capture_contract_violations,
        }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def prospective_idle_cleanup_plan(
    frozen_dir: Path,
    policy_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Return one earliest unresolved audit that is safe to resolve before the truth target.

    Before the fixed camera-only truth target is reached, every already-known
    in-policy audit necessarily precedes the eventual target-reaching audit.
    Resolving the *earliest* unresolved one therefore cannot become wasted
    cutoff work. This planner reads frozen JSON only. It never opens media or
    candidate output, and it never turns scout output into negative truth.
    """

    prospective = prospective_audit_status(frozen_dir, policy_path)
    summary = prospective.get("summary") or {}
    errors: list[str] = []
    if int(summary.get("chain_error_count") or 0):
        errors.append("prospective frozen evidence chain is not healthy")
    if int(summary.get("stopping_contract_error_count") or 0):
        errors.extend(str(value) for value in prospective.get("stopping_contract_errors") or [])
    if int(summary.get("candidate_score_artifact_count") or 0):
        errors.append("candidate score output is already open")

    truth_target_reached = bool(summary.get("truth_target_reached"))
    salvage_by_session = {
        str(row.get("session_id") or ""): row
        for row in prospective.get("positive_salvage_candidates") or []
        if isinstance(row, Mapping) and str(row.get("session_id") or "")
    }
    frozen_truth_session_counts = {
        str(key): int(value)
        for key, value in (summary.get("frozen_truth_session_counts") or {}).items()
    }

    exhaustive_truth_session_ids = {
        str(segment.get("session_id") or "")
        for row in prospective.get("audits") or []
        if isinstance(row, Mapping)
        for truth in row.get("truth_artifacts") or []
        if isinstance(truth, Mapping)
        for segment in truth.get("reviewed_segments") or []
        if isinstance(segment, Mapping)
        and bool(segment.get("exhaustive_for_physical_crossings"))
        and str(segment.get("session_id") or "")
    }

    audit_rows_by_session: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in prospective.get("audits") or []:
        if not isinstance(row, Mapping):
            continue
        for session_id in row.get("session_ids") or []:
            if session_id:
                audit_rows_by_session[str(session_id)].append(row)

    candidates: dict[str, dict[str, Any]] = {}

    def remember(
        session_id: str,
        action: str,
        command: str,
        source: str,
        *,
        preflight: Mapping[str, Any] | None = None,
    ) -> None:
        if not session_id or session_id in exhaustive_truth_session_ids:
            return
        current = candidates.get(session_id)
        priority = {
            "prepare_or_finalize_positive_salvage": 0,
            "upgrade_sampled_positive_to_exhaustive_truth": 1,
            "resume_existing_exhaustive_review": 2,
            "start_exhaustive_review": 3,
        }
        candidate = {
            "session_id": session_id,
            "action": action,
            "command": command,
            "source": source,
            "preflight": dict(preflight or {}),
        }
        if current is None or priority[action] < priority[current["action"]]:
            candidates[session_id] = candidate

    # Salvage debt is terminal chronology debt even when sampled positive truth
    # already exists. It must be completed through the full candidate-blind
    # playback path before a cutoff can pass this physical session.
    for session_id in salvage_by_session:
        remember(
            session_id,
            "prepare_or_finalize_positive_salvage",
            f".\\dev.ps1 validate pilot-passage freeze-salvage -SessionId {session_id}",
            "positive_salvage_candidate",
        )

    for session_id, rows in audit_rows_by_session.items():
        if session_id in salvage_by_session or session_id in exhaustive_truth_session_ids:
            continue
        has_terminal_fault = any(bool(row.get("valid_qualification_artifacts")) for row in rows)
        if has_terminal_fault:
            # Non-salvageable acquisition faults are already a terminal
            # candidate-blind chronology disposition. They are not negative truth.
            continue
        if int(frozen_truth_session_counts.get(session_id, 0)) > 0:
            remember(
                session_id,
                "upgrade_sampled_positive_to_exhaustive_truth",
                f".\\dev.ps1 validate pilot-passage prospective-review -UpgradeSessionId {session_id}",
                "sampled_positive_truth",
            )
            continue
        is_unspent = any(
            session_id in {str(value) for value in row.get("unspent_session_ids") or [] if value}
            for row in rows
        )
        if is_unspent:
            remember(
                session_id,
                "resume_existing_exhaustive_review",
                ".\\dev.ps1 validate pilot-passage prospective-review",
                "existing_review_selection",
            )

    for row in prospective.get("preserved_unselected_sessions") or []:
        if not isinstance(row, Mapping):
            continue
        session_id = str(row.get("session_id") or "")
        remember(
            session_id,
            "start_exhaustive_review",
            f".\\dev.ps1 validate pilot-passage prospective-review -SessionId {session_id}",
            "preserved_unselected",
            preflight={
                "duration_seconds": row.get("duration_seconds"),
                "paired_samples": row.get("paired_samples"),
                "target_fps": row.get("target_fps"),
                "source_timing_continuous": row.get("source_timing_continuous"),
                "max_source_gap_ms": row.get("max_source_gap_ms"),
                "source_gap_limit_ms": row.get("source_gap_limit_ms"),
            },
        )

    ordered = sorted(
        candidates.values(),
        key=lambda row: (
            _session_started_at_from_id(str(row["session_id"]))
            or datetime.max.replace(tzinfo=timezone.utc),
            str(row["session_id"]),
        ),
    )
    active = not errors and not truth_target_reached
    next_item = ordered[0] if active and ordered else None
    if next_item is not None:
        next_item = {
            **next_item,
            "guarantee": (
                "earliest unresolved known in-policy audit before the fixed truth target; "
                "resolving it cannot become wasted cutoff work"
            ),
            "truth_rule": (
                "camera-only exhaustive every-saved-frame review is still required for absence; "
                "scout silence is never negative truth"
            ),
        }

    action_counts = dict(
        sorted(Counter(str(row["action"]) for row in ordered).items())
    )

    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind earliest-safe pre-target cutoff-debt planning",
        "active": active,
        "truth_target_reached": truth_target_reached,
        "candidate_output_opened": int(summary.get("candidate_score_artifact_count") or 0) > 0,
        "strategy": "strict_chronological_earliest_unresolved_first",
        "candidate_count": len(ordered),
        "action_counts": action_counts,
        "items": ordered,
        "next_item": next_item,
        "errors": errors,
        "next_action": (
            "defer_to_truth_target_close_plan"
            if truth_target_reached
            else (
                "repair_frozen_evidence_chain"
                if errors
                else (
                    "resolve_earliest_guaranteed_cutoff_debt"
                    if next_item is not None
                    else "wait_for_preserved_in_scope_audits"
                )
            )
        ),
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def prospective_close_plan(
    frozen_dir: Path,
    policy_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build the candidate-blind evidence half of the truth-target close transaction.

    This function deliberately knows nothing about the live recorder.  It proves
    that frozen camera-only truth has reached the predeclared stopping target,
    identifies the first target-reaching audit and a preservation artifact that
    binds it, and refuses any cohort that has already opened candidate score
    output. The transaction wrapper owns live runtime/ledger checks and the actual
    recorder pause.
    """

    prospective = prospective_audit_status(frozen_dir, policy_path)
    status = audit_status(frozen_dir)
    summary = prospective.get("summary") or {}
    pause_errors: list[str] = []
    closure_errors: list[str] = []

    if int(summary.get("chain_error_count") or 0):
        pause_errors.append("prospective frozen evidence chain is not healthy")
    if int(summary.get("stopping_contract_error_count") or 0):
        pause_errors.extend(
            str(value) for value in prospective.get("stopping_contract_errors") or []
        )
    if int(summary.get("candidate_score_artifact_count") or 0):
        pause_errors.append("candidate score output was opened before the truth-target close")
    if not bool(summary.get("truth_target_reached")):
        pause_errors.append("candidate-blind frozen truth has not reached the stopping target")

    unresolved = [
        str(value)
        for value in summary.get("unresolved_truth_cutoff_session_ids") or []
        if value
    ]
    # Cleanup order is part of the throughput strategy, not presentation.  An
    # exhaustive review of the earliest unresolved session can never become
    # wasted work: that session must remain inside any equal-or-earlier cutoff.
    # Reviewing a later session first can be wasted if newly found earlier truth
    # moves the target-reaching cutoff before it.  Normalize defensively here
    # even though canonical session IDs already sort by timestamp today.
    unresolved.sort(
        key=lambda session_id: (
            _session_started_at_from_id(session_id) or datetime.max.replace(tzinfo=timezone.utc),
            session_id,
        )
    )
    if bool(summary.get("truth_target_reached")) and not bool(
        summary.get("truth_cutoff_chronology_complete")
    ):
        closure_errors.append(
            "candidate-blind truth count reached the target, but chronological review is still "
            "incomplete through the candidate cutoff"
            + (": " + ", ".join(unresolved) if unresolved else "")
        )

    candidate_cutoff_session_id = str(
        summary.get("truth_cutoff_candidate_session_id") or ""
    )
    cutoff_session_id = str(summary.get("truth_cutoff_session_id") or "")
    if bool(summary.get("truth_target_reached")) and not cutoff_session_id:
        closure_errors.append("prospective truth status has no resolved target-reaching cutoff session")

    existing_closure = prospective.get("collection_closure")
    if existing_closure is not None:
        existing_cutoff = str(existing_closure.get("last_included_session_id") or "")
        if cutoff_session_id and existing_cutoff != cutoff_session_id:
            pause_errors.append(
                "existing prospective closure does not match the first truth-target-reaching audit"
            )

    cutoff_row: Mapping[str, Any] | None = None
    cutoff_safe_coverage_missing: list[str] = []
    straddling_selection_paths: list[str] = []
    if cutoff_session_id:
        cutoff_time = _session_started_at_from_id(cutoff_session_id)
        safe_rows: list[Mapping[str, Any]] = []
        safe_coverage: set[str] = set()
        required_replacement_coverage: set[str] = set()
        for row in prospective.get("audits") or []:
            session_ids = [str(value) for value in row.get("session_ids") or [] if value]
            if not session_ids or cutoff_time is None:
                continue
            before_or_at = {
                session_id
                for session_id in session_ids
                if (_session_started_at_from_id(session_id) or cutoff_time) <= cutoff_time
            }
            after = set(session_ids) - before_or_at
            if before_or_at and after:
                required_replacement_coverage.update(before_or_at)
                straddling_selection_paths.append(str(row.get("path") or ""))
            elif before_or_at and not after:
                safe_coverage.update(before_or_at)
                if cutoff_session_id in before_or_at:
                    safe_rows.append(row)

        cutoff_safe_coverage_missing = sorted(required_replacement_coverage - safe_coverage)
        if cutoff_safe_coverage_missing:
            closure_errors.append(
                "the target cutoff falls inside a multi-session selection and no cutoff-safe frozen "
                "selection covers its full pre-cutoff prefix: "
                + ", ".join(cutoff_safe_coverage_missing)
            )
        if not safe_rows:
            closure_errors.append(
                f"cutoff session {cutoff_session_id} is not bound to a cutoff-safe prospective selection"
            )
        else:
            cutoff_row = min(
                safe_rows,
                key=lambda row: (len(row.get("session_ids") or []), str(row.get("path") or "")),
            )
            if cutoff_session_id in {
                str(value) for value in cutoff_row.get("unspent_session_ids") or []
            }:
                closure_errors.append(
                    f"cutoff session {cutoff_session_id} has not frozen camera-only truth"
                )
            reviewed_by_truth = {
                str(value)
                for truth in cutoff_row.get("truth_artifacts") or []
                if isinstance(truth, Mapping)
                for value in truth.get("reviewed_session_ids") or []
                if value
            }
            if cutoff_session_id not in reviewed_by_truth:
                closure_errors.append(
                    f"cutoff session {cutoff_session_id} is not explicitly bound by a frozen truth artifact"
                )

    preservation_matches = [
        row
        for row in status.get("preservations") or []
        if cutoff_session_id
        and cutoff_session_id in {str(value) for value in row.get("session_ids") or []}
    ]
    if cutoff_session_id and not preservation_matches:
        closure_errors.append(
            f"cutoff session {cutoff_session_id} has no preservation artifact"
        )
        cutoff_preservation = None
    else:
        # Preservation is append-only and sessions should normally occur once.
        # If legacy overlapping preservation artifacts exist, choose the smallest
        # exact binding deterministically instead of making closure depend on file
        # enumeration order.
        cutoff_preservation = (
            min(
                preservation_matches,
                key=lambda row: (
                    len(row.get("session_ids") or []),
                    str(row.get("path") or ""),
                ),
            )
            if preservation_matches
            else None
        )

    cutoff_time = _session_started_at_from_id(cutoff_session_id) if cutoff_session_id else None
    later_preserved_session_ids = sorted(
        {
            str(session_id)
            for row in status.get("preservations") or []
            for session_id in row.get("session_ids") or []
            if cutoff_time is not None
            and (_session_started_at_from_id(str(session_id)) or cutoff_time) > cutoff_time
        }
    )

    # Once the candidate-blind positive count reaches the fixed target, later
    # captures cannot be needed to establish that the target was reached. Any
    # still-unreviewed earlier audit can only reveal additional earlier truth
    # and move the exact cutoff earlier. It is therefore safe, and much cheaper,
    # to pause collection immediately at the raw target and resolve the exact
    # first target-reaching audit offline while candidate output remains closed.
    frozen_truth_session_counts = {
        str(key): int(value)
        for key, value in (summary.get("frozen_truth_session_counts") or {}).items()
    }
    salvage_by_session = {
        str(row.get("session_id") or ""): row
        for row in prospective.get("positive_salvage_candidates") or []
        if isinstance(row, Mapping) and row.get("session_id")
    }
    audit_rows_by_session: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in prospective.get("audits") or []:
        if not isinstance(row, Mapping):
            continue
        for session_id in row.get("session_ids") or []:
            if session_id:
                audit_rows_by_session[str(session_id)].append(row)

    cleanup_items: list[dict[str, Any]] = []
    for session_id in unresolved:
        salvage = salvage_by_session.get(session_id)
        rows = audit_rows_by_session.get(session_id, [])
        frozen_positive_count = int(frozen_truth_session_counts.get(session_id, 0))
        if salvage is not None:
            action = str(salvage.get("next_action") or "positive_salvage_review")
            command = (
                ".\\dev.ps1 validate pilot-passage freeze-salvage "
                f"-SessionId {session_id}"
            )
        elif frozen_positive_count > 0 and rows:
            action = "upgrade_sampled_positive_to_exhaustive_truth"
            command = (
                ".\\dev.ps1 validate pilot-passage prospective-review "
                f"-UpgradeSessionId {session_id}"
            )
        elif rows:
            action = "resume_existing_exhaustive_review"
            command = ".\\dev.ps1 validate pilot-passage prospective-review"
        else:
            action = "start_exhaustive_review"
            command = (
                ".\\dev.ps1 validate pilot-passage prospective-review "
                f"-SessionId {session_id}"
            )
        cleanup_items.append(
            {
                "session_id": session_id,
                "action": action,
                "frozen_positive_count": frozen_positive_count,
                "command": command,
            }
        )

    errors = [*pause_errors, *closure_errors]
    already_closed = bool(
        existing_closure is not None
        and cutoff_session_id
        and str(existing_closure.get("last_included_session_id") or "") == cutoff_session_id
        and not errors
    )
    ready_to_pause_for_truth_cleanup = bool(
        bool(summary.get("truth_target_reached"))
        and existing_closure is None
        and not pause_errors
    )
    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind preflight for closing the active prospective cohort at its first truth target",
        "policy": {"path": str(policy_path), "sha256": _sha256_text(policy_path)},
        "ready_to_pause_for_truth_cleanup": ready_to_pause_for_truth_cleanup,
        "ready_to_pause_and_close": bool(not errors and not already_closed),
        "already_closed_at_target": already_closed,
        "pause_errors": pause_errors,
        "closure_errors": closure_errors,
        "errors": errors,
        "truth": {
            "frozen_crossings": int(summary.get("frozen_truth_crossings") or 0),
            "target": int(summary.get("truth_crossing_target") or 0),
            "candidate_cutoff_session_id": candidate_cutoff_session_id,
            "cutoff_session_id": cutoff_session_id,
        },
        "truth_cleanup": {
            "required": bool(
                summary.get("truth_target_reached")
                and not summary.get("truth_cutoff_chronology_complete")
            ),
            "strategy": "strict_chronological_earliest_unresolved_first",
            "rationale": (
                "Reviewing the earliest unresolved session first cannot become wasted work, while later-first review "
                "can become unnecessary if newly found earlier crossings move the exact target cutoff earlier."
            ),
            "candidate_cutoff_session_id": candidate_cutoff_session_id,
            "unresolved_session_ids": unresolved,
            "next_item": cleanup_items[0] if cleanup_items else None,
            "items": cleanup_items,
        },
        "cutoff_selection": (
            {
                "path": str(cutoff_row.get("path") or ""),
                "sha256": str(cutoff_row.get("sha256") or ""),
                "truth_artifacts": [
                    {"path": str(row.get("path") or ""), "sha256": str(row.get("sha256") or "")}
                    for row in cutoff_row.get("truth_artifacts") or []
                    if isinstance(row, Mapping)
                ],
            }
            if cutoff_row is not None
            else None
        ),
        "cutoff_preservation": (
            {
                "path": str(cutoff_preservation.get("path") or ""),
                "sha256": str(cutoff_preservation.get("sha256") or ""),
            }
            if cutoff_preservation is not None
            else None
        ),
        "later_preserved_session_ids": later_preserved_session_ids,
        "cutoff_safe_selection_coverage": {
            "missing_session_ids": cutoff_safe_coverage_missing,
            "straddling_selection_paths": sorted(set(straddling_selection_paths)),
        },
        "existing_closure": existing_closure,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def prospective_supersession_plan(
    frozen_dir: Path,
    policy_path: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build the candidate-blind evidence half of an acquisition-policy supersession.

    Unlike :func:`prospective_close_plan`, this path is valid only *before* the
    fixed truth target is reached.  It identifies the latest chronologically
    preserved audit that can become the old cohort's upper bound and refuses to
    proceed if candidate score output has been opened.  Live recorder state is
    deliberately left to the guarded transaction.
    """

    prospective = prospective_audit_status(frozen_dir, policy_path)
    status = audit_status(frozen_dir)
    summary = prospective.get("summary") or {}
    errors: list[str] = []

    if int(summary.get("chain_error_count") or 0):
        errors.append("prospective frozen evidence chain is not healthy")
    if int(summary.get("stopping_contract_error_count") or 0):
        errors.extend(str(value) for value in prospective.get("stopping_contract_errors") or [])
    if int(summary.get("candidate_score_artifact_count") or 0):
        errors.append("candidate score output was opened before acquisition-policy supersession")
    if bool(summary.get("truth_target_reached")):
        errors.append("candidate-blind frozen truth already reached the stopping target; use truth-target close")

    policy = _read_json(policy_path)
    boundary = str(
        ((policy.get("prospective_boundary") or {}).get("last_pre_policy_session_id")) or ""
    )
    boundary_time = _session_started_at_from_id(boundary)
    if boundary_time is None:
        errors.append("prospective policy has no valid pre-policy session boundary")

    preserved_after_boundary: list[tuple[datetime, str, Mapping[str, Any]]] = []
    if boundary_time is not None:
        for row in status.get("preservations") or []:
            if not isinstance(row, Mapping):
                continue
            for raw_session_id in row.get("session_ids") or []:
                session_id = str(raw_session_id or "")
                started = _session_started_at_from_id(session_id)
                if started is not None and started > boundary_time:
                    preserved_after_boundary.append((started, session_id, row))

    latest_session_id = ""
    final_preservation: Mapping[str, Any] | None = None
    empty_cohort = False
    if not preserved_after_boundary:
        empty_cohort = True
        latest_session_id = boundary
    else:
        latest_started, latest_session_id, _ = max(
            preserved_after_boundary,
            key=lambda value: (value[0], value[1]),
        )
        preservation_matches = [
            row
            for started, session_id, row in preserved_after_boundary
            if started == latest_started and session_id == latest_session_id
        ]
        final_preservation = min(
            preservation_matches,
            key=lambda row: (len(row.get("session_ids") or []), str(row.get("path") or "")),
        )

    existing_closure = prospective.get("collection_closure")
    already_closed = False
    if existing_closure is not None:
        existing_last = str(existing_closure.get("last_included_session_id") or "")
        if latest_session_id and existing_last != latest_session_id:
            errors.append(
                "existing prospective closure does not match the latest preserved audit"
            )
        elif latest_session_id:
            already_closed = True

    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind preflight for superseding an acquisition policy before its truth target",
        "policy": {"path": str(policy_path), "sha256": _sha256_text(policy_path)},
        "ready_to_pause_and_close": bool(not errors and not already_closed),
        "already_closed_for_supersession": bool(already_closed and not errors),
        "errors": errors,
        "truth": {
            "frozen_crossings": int(summary.get("frozen_truth_crossings") or 0),
            "target": int(summary.get("truth_crossing_target") or 0),
            "target_reached": bool(summary.get("truth_target_reached")),
        },
        "last_included_session_id": latest_session_id or None,
        "empty_cohort": empty_cohort,
        "final_preservation": (
            {
                "path": str(final_preservation.get("path") or ""),
                "sha256": str(final_preservation.get("sha256") or ""),
            }
            if final_preservation is not None
            else None
        ),
        "existing_closure": existing_closure,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def prospective_runtime_retirement_plan(
    frozen_dir: Path,
    policy_path: Path,
    inbox_payload: Mapping[str, Any],
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Plan a candidate-blind terminal close after the live runtime contract changed.

    Retirement is intentionally different from qualification.  The plan proves
    that every completed remote audit is already represented by immutable local
    evidence, chooses the latest completed audit as the physical upper boundary,
    and refuses to proceed after candidate score output has been opened.  The
    resulting closure must be written with qualification_eligible=False.
    """

    if str(inbox_payload.get("mode") or "") != "inbox":
        raise RuntimeError("runtime retirement requires candidate-blind audit-inbox JSON")
    sessions = inbox_payload.get("sessions")
    if not isinstance(sessions, list):
        raise RuntimeError("runtime retirement audit-inbox JSON is missing sessions")

    prospective = prospective_audit_status(frozen_dir, policy_path)
    status = audit_status(frozen_dir)
    summary = prospective.get("summary") or {}
    errors: list[str] = []
    if int(summary.get("chain_error_count") or 0):
        errors.append("prospective frozen evidence chain is not healthy")
    if int(summary.get("stopping_contract_error_count") or 0):
        errors.extend(str(value) for value in prospective.get("stopping_contract_errors") or [])
    if int(summary.get("candidate_score_artifact_count") or 0):
        errors.append("candidate score output was opened before runtime-contract retirement")

    policy = _read_json(policy_path)
    boundary = str(
        ((policy.get("prospective_boundary") or {}).get("last_pre_policy_session_id")) or ""
    )
    boundary_time = _session_started_at_from_id(boundary)
    if boundary_time is None:
        errors.append("prospective policy has no valid pre-policy session boundary")

    complete_after_boundary: list[tuple[datetime, str]] = []
    if boundary_time is not None:
        for row in sessions:
            if not isinstance(row, Mapping):
                continue
            session_id = str(row.get("session_id") or "")
            started = _session_started_at_from_id(session_id)
            complete = bool(
                row.get("completed_for_disposition")
                if "completed_for_disposition" in row
                else row.get("complete_for_fetch")
            )
            if complete and started is not None and started > boundary_time:
                complete_after_boundary.append((started, session_id))

    covered: set[str] = set()
    for key in ("audits", "preservations"):
        for row in status.get(key) or []:
            if isinstance(row, Mapping):
                covered.update(str(value) for value in row.get("session_ids") or [] if value)
    uncovered = sorted(
        session_id for _, session_id in complete_after_boundary if session_id not in covered
    )
    if uncovered:
        errors.append(
            "completed remote audits are not frozen locally: " + ", ".join(uncovered)
        )

    empty_cohort = not complete_after_boundary
    latest_session_id = boundary if empty_cohort else max(complete_after_boundary)[1]
    final_preservation: Mapping[str, Any] | None = None
    if not empty_cohort:
        preservation_matches = [
            row
            for row in status.get("preservations") or []
            if isinstance(row, Mapping)
            and latest_session_id in {str(value) for value in row.get("session_ids") or []}
        ]
        if not preservation_matches:
            errors.append(
                f"latest completed audit {latest_session_id} is frozen but has no preservation artifact usable as a retirement boundary"
            )
        else:
            final_preservation = min(
                preservation_matches,
                key=lambda row: (len(row.get("session_ids") or []), str(row.get("path") or "")),
            )

    existing_closure = prospective.get("collection_closure")
    already_retired = False
    if existing_closure is not None:
        same_boundary = str(existing_closure.get("last_included_session_id") or "") == latest_session_id
        if same_boundary and not bool(existing_closure.get("qualification_eligible", True)):
            already_retired = True
        else:
            errors.append("prospective policy already has a non-retirement collection closure")

    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind preflight for retiring a prospective cohort after its live runtime contract changed",
        "policy": {"path": str(policy_path), "sha256": _sha256_text(policy_path)},
        "ready_to_pause_and_retire": bool(not errors and not already_retired),
        "already_retired": bool(already_retired and not errors),
        "errors": errors,
        "truth": {
            "frozen_crossings": int(summary.get("frozen_truth_crossings") or 0),
            "target": int(summary.get("truth_crossing_target") or 0),
            "target_reached": bool(summary.get("truth_target_reached")),
            "candidate_output_opened": bool(int(summary.get("candidate_score_artifact_count") or 0)),
        },
        "remote_complete_after_boundary_count": len(complete_after_boundary),
        "uncovered_remote_session_ids": uncovered,
        "last_included_session_id": latest_session_id or None,
        "empty_cohort": empty_cohort,
        "final_preservation": (
            {
                "path": str(final_preservation.get("path") or ""),
                "sha256": str(final_preservation.get("sha256") or ""),
            }
            if final_preservation is not None
            else None
        ),
        "existing_closure": existing_closure,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def freeze_successor_production_rejection(
    frozen_dir: Path,
    policy_path: Path,
    candidate_plan_path: Path,
    correction_path: Path,
    config_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Freeze a fail-closed successor disposition without opening candidate output.

    This is intentionally not an accuracy score.  It records that the frozen
    predecessor cohort cannot lawfully qualify the successor because the cohort
    was retired as qualification-ineligible and the camera-only truth gate is
    incomplete.  The receipt also replaces the old plan's whole-root config and
    stale production-profile bindings with the narrow passage contract that
    would have governed a later evaluation.
    """

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen successor disposition: {output_path}")

    plan = _read_json(candidate_plan_path)
    correction = _read_json(correction_path)
    config = _read_json(config_path)
    candidate = plan.get("candidate") or {}
    candidate_name = str(candidate.get("name") or "")
    if candidate_name != "destination_border_clearance_v1":
        raise RuntimeError("successor rejection requires destination_border_clearance_v1 plan")
    if str(plan.get("mode") or "") != "destination_border_clearance_v1_candidate_blind_plan":
        raise RuntimeError("successor rejection requires the frozen candidate-blind plan")

    plan_sha = _sha256_text(candidate_plan_path)
    correction_plan = correction.get("original_plan") or {}
    if str(correction.get("mode") or "") != "frozen_plan_sha256_correction":
        raise RuntimeError("successor rejection requires the frozen plan correction receipt")
    if str(correction_plan.get("sha256") or "") != plan_sha:
        raise RuntimeError("successor correction receipt does not bind the candidate plan")
    invariants = correction.get("invariants") or {}
    if bool(invariants.get("candidate_output_opened_before_correction")):
        raise RuntimeError("candidate output was opened before the frozen correction receipt")
    if bool(invariants.get("candidate_semantics_changed")):
        raise RuntimeError("candidate semantics changed after the frozen plan")

    frozen_implementation = plan.get("frozen_implementation") or {}
    correction_row = correction.get("correction") or {}
    implementation_checks: list[dict[str, Any]] = []
    implementation_errors: list[str] = []
    for key in ("trace_harness", "endpoint_detector", "reconciler", "trace_adapter_and_scorer"):
        row = frozen_implementation.get(key) or {}
        raw_path = Path(str(row.get("path") or ""))
        source_path = raw_path if raw_path.is_absolute() else _REPO_ROOT / raw_path
        if not source_path.is_file():
            implementation_errors.append(f"missing frozen successor implementation file: {raw_path}")
            continue
        expected_sha = str(row.get("sha256") or "")
        if key == "trace_harness":
            if str(correction_row.get("path") or "") != str(row.get("path") or ""):
                implementation_errors.append("trace-harness correction path does not match the candidate plan")
            expected_sha = str(correction_row.get("corrected_sha256") or "")
        actual_sha = _sha256_text(source_path)
        matches = bool(expected_sha and actual_sha == expected_sha)
        implementation_checks.append(
            {
                "key": key,
                "path": str(row.get("path") or raw_path),
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "matches": matches,
            }
        )
        if not matches:
            implementation_errors.append(f"frozen successor implementation hash changed: {key}")
    if implementation_errors:
        raise RuntimeError("; ".join(implementation_errors))

    prospective = prospective_audit_status(frozen_dir, policy_path)
    summary = prospective.get("summary") or {}
    closure = prospective.get("collection_closure")
    if not isinstance(closure, Mapping):
        raise RuntimeError("successor rejection requires a frozen predecessor collection closure")
    if bool(closure.get("qualification_eligible", True)):
        raise RuntimeError("predecessor closure remains qualification-eligible; do not reject without scoring")
    if int(summary.get("chain_error_count") or 0):
        raise RuntimeError("prospective frozen evidence chain is not healthy")
    if int(summary.get("candidate_score_artifact_count") or 0):
        raise RuntimeError("candidate score output was already opened; blind rejection is no longer valid")
    if bool(summary.get("candidate_blind_truth_ready_for_scoring")):
        raise RuntimeError("camera-only truth is score-ready; do not reject this successor as truth-incomplete")

    passage_config = config.get("passage") or {}
    body_reid_config = config.get("body_reid") or {}
    if bool(passage_config.get("enabled")):
        raise RuntimeError("production passage must remain disabled for this fail-closed disposition")
    if bool(body_reid_config.get("enabled")):
        raise RuntimeError("learned body ReID must remain disabled for this successor disposition")
    zones = passage_config.get("handoff_zones") or {}
    if set(zones) != {"inside", "outside"}:
        raise RuntimeError("narrow successor contract requires inside/outside handoff zones")

    # Import the immutable base profile only after all candidate-output and
    # production-state gates pass.  Do not import production_profile here: it
    # still names the retired V32/PersonViT binding and is intentionally outside
    # the successor contract.
    from smartcampus.passage.v30_profile import V30_PROFILE

    endpoint = V30_PROFILE["endpoint_detector"]
    pairing = V30_PROFILE["passage_pairing"]
    profile_path = _REPO_ROOT / "pipeline" / "src" / "smartcampus" / "passage" / "v30_profile.py"
    narrow_contract = {
        "contract_id": "destination_border_clearance_v1_narrow_passage_contract_v1",
        "whole_root_config_hash_bound": False,
        "production_profile_bound": False,
        "learned_model_required": False,
        "appearance_or_reid_in_occurrence_decision": False,
        "topology": {
            "camera_count": 2,
            "roles": ["inside", "outside"],
            "handoff_zones": {
                "inside": list(zones["inside"]),
                "outside": list(zones["outside"]),
            },
            "doorway_side_rule": {
                "inside": "integer bbox.x1 > 1",
                "outside": "integer bbox.x2 < frame_width - 1",
            },
        },
        "tracker_input": {
            "shared_production_tracker_only": True,
            "detector_or_tracker_rerun_allowed": False,
            "required_fields": [
                "original_capture_timestamp_ms",
                "camera_role",
                "slot_id",
                "raw_track_id",
                "integer_clamped_bbox",
                "explicit_frame_size",
            ],
            "missing_frame_size_fails_closed": True,
        },
        "endpoint_detector": {
            "missing_after_ms": float(endpoint["missing_after_ms"]),
        },
        "passage_pairing": {
            "minimum_transition_ms": float(pairing["minimum_transition_ms"]),
            "maximum_transition_ms": float(pairing["maximum_transition_ms"]),
            "maximum_lateral_delta": float(pairing["maximum_lateral_delta"]),
            "minimum_confidence": float(pairing["minimum_confidence"]),
            "pending_ttl_ms": float(pairing["pending_ttl_ms"]),
        },
        "source_artifacts": {
            "v30_profile": {
                "path": str(profile_path.relative_to(_REPO_ROOT)).replace("\\", "/"),
                "sha256": _sha256_text(profile_path),
                "note": "only the extracted non-appearance fields above are part of this runtime contract",
            },
            "candidate_implementation": implementation_checks,
        },
    }

    missing_exhaustive = sorted(
        str(value)
        for value in summary.get("missing_exhaustive_truth_session_ids") or []
        if value
    )
    payload = {
        "schema_version": 1,
        "mode": "successor_production_rejection_without_scoring",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate_name,
        "decision": "rejected_for_production_qualification_without_scoring",
        "performance_failure_claimed": False,
        "candidate_output_generated_or_opened": False,
        "candidate_output_consulted": False,
        "reason": (
            "the predecessor installed-camera cohort was retired as qualification-ineligible and "
            "its candidate-blind exhaustive truth gate is incomplete; preserving the blind boundary "
            "takes precedence over obtaining a score"
        ),
        "evidence": {
            "candidate_plan": {"path": str(candidate_plan_path), "sha256": plan_sha},
            "candidate_plan_correction": {
                "path": str(correction_path),
                "sha256": _sha256_text(correction_path),
            },
            "predecessor_policy": {"path": str(policy_path), "sha256": _sha256_text(policy_path)},
            "predecessor_closure": {
                "path": str(closure.get("path") or ""),
                "sha256": str(closure.get("sha256") or ""),
                "qualification_eligible": False,
                "qualification_ineligibility_reason": str(
                    closure.get("qualification_ineligibility_reason") or ""
                ),
            },
            "candidate_blind_truth": {
                "truth_target_reached": bool(summary.get("truth_target_reached")),
                "frozen_truth_crossings": int(summary.get("frozen_truth_crossings") or 0),
                "candidate_blind_truth_ready_for_scoring": False,
                "missing_exhaustive_truth_session_ids": missing_exhaustive,
                "candidate_score_artifact_count": 0,
            },
        },
        "narrow_successor_runtime_contract": narrow_contract,
        "production_safe_state_at_freeze": {
            "passage_enabled": False,
            "passage_shadow_only": bool(passage_config.get("shadow_only")),
            "learned_body_reid_enabled": False,
            "audit_collection_must_remain_paused_until_new_prospective_policy": True,
        },
        "spent_evidence": {
            "qualification_value": "development_only",
            "note": "existing spent screens remain useful regression evidence but cannot qualify production",
        },
        "future_reopening_rule": (
            "Any future passage candidate needs a fresh candidate-blind prospective contract. "
            "Do not repair or score the retired V32 cohort, and do not add learned ReID unless real "
            "face-confirmed ambiguity failures justify one separately qualified fallback."
        ),
    }
    _write_json(output_path, payload)
    return payload


def freeze_successor_prospective_policy(
    predecessor_policy_path: Path,
    predecessor_closure_path: Path,
    opportunity_snapshot_path: Path,
    collector_implementation_path: Path,
    output_path: Path,
    *,
    policy_id: str,
    duration_seconds: float,
    interval_seconds: float,
    jitter_seconds: float,
    output_width: int,
    output_height: int,
    require_passage_input_usable: bool = True,
    local_utc_offset_minutes: int | None = None,
    iso_weekdays: Sequence[int] = (),
    local_time_windows: Sequence[str] = (),
) -> dict[str, Any]:
    """Freeze a successor policy at a paused, candidate-blind acquisition boundary."""

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen prospective policy: {output_path}")
    duration = float(duration_seconds)
    interval = float(interval_seconds)
    jitter = float(jitter_seconds)
    width = int(output_width)
    height = int(output_height)
    if duration <= 0.0 or interval <= duration or jitter < 0.0:
        raise RuntimeError("successor acquisition schedule must have interval > duration > 0 and jitter >= 0")
    if width <= 0 or height <= 0:
        raise RuntimeError("successor saved-video dimensions must both be positive")
    if not require_passage_input_usable:
        raise RuntimeError("successor V32 acquisition policy must require passage input usable")
    weekdays = tuple(sorted({int(value) for value in iso_weekdays}))
    windows = tuple(str(value).strip() for value in local_time_windows if str(value).strip())
    scoped_by_local_clock = bool(weekdays or windows)
    if scoped_by_local_clock and local_utc_offset_minutes is None:
        raise RuntimeError("successor local-time scope requires --local-utc-offset-minutes")
    if any(value < 1 or value > 7 for value in weekdays):
        raise RuntimeError("successor ISO weekdays must be in 1..7")
    local_offset = int(local_utc_offset_minutes or 0)
    if local_offset < -720 or local_offset > 840:
        raise RuntimeError("successor local UTC offset must be between -720 and +840 minutes")
    clock_window_re = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")
    for window in windows:
        match = clock_window_re.match(window)
        if match is None:
            raise RuntimeError(f"invalid successor local-time window {window!r}; expected HH:MM-HH:MM")
        sh, sm, eh, em = (int(value) for value in match.groups())
        if sh > 23 or sm > 59 or eh > 24 or em > 59 or (eh == 24 and em != 0):
            raise RuntimeError(f"invalid successor local-time window {window!r}; expected HH:MM-HH:MM")
        start_minutes = sh * 60 + sm
        end_minutes = eh * 60 + em
        if end_minutes <= start_minutes:
            raise RuntimeError(f"successor local-time window must end after it starts: {window!r}")
        if end_minutes * 60 - start_minutes * 60 < duration:
            raise RuntimeError(
                f"successor local-time window {window!r} is shorter than the audit duration"
            )

    predecessor = _read_json(predecessor_policy_path)
    closure = _read_json(predecessor_closure_path)
    snapshot = _read_json(opportunity_snapshot_path)
    if not isinstance(predecessor, Mapping) or not isinstance(closure, Mapping):
        raise RuntimeError("successor policy requires predecessor policy and closure JSON objects")
    if str(predecessor.get("frozen_candidate") or "") != "V32":
        raise RuntimeError("successor policy requires frozen_candidate=V32")
    if bool(predecessor.get("candidate_tuning_allowed")) or bool(
        ((predecessor.get("candidate") or {}).get("candidate_tuned_after_transfer"))
    ):
        raise RuntimeError("successor policy refuses a candidate tuned after transfer")

    predecessor_sha = _sha256_text(predecessor_policy_path)
    closure_policy = closure.get("prospective_policy") or {}
    if str(closure.get("evidence_class") or "") != "prospective validation-audit collection closure":
        raise RuntimeError("successor policy predecessor artifact is not a collection closure")
    if str(closure_policy.get("sha256") or "") != predecessor_sha:
        raise RuntimeError("successor policy closure does not bind the predecessor policy")
    if bool(closure.get("candidate_output_opened_for_closure")) or bool(
        closure.get("candidate_performance_used_for_closure")
    ):
        raise RuntimeError("successor policy requires a candidate-blind predecessor closure")
    cohort_boundary = closure.get("cohort_boundary") or {}
    last_session_id = str(
        cohort_boundary.get("last_included_session_id")
        or cohort_boundary.get("effective_upper_boundary_session_id")
        or ""
    )
    if _session_started_at_from_id(last_session_id) is None:
        raise RuntimeError("successor policy closure has no valid last included session")

    if str(snapshot.get("record_type") or "") != "validation_audit_opportunity_boundary":
        raise RuntimeError("successor policy requires an audit opportunity boundary snapshot")
    collector = snapshot.get("collector")
    persisted = snapshot.get("persisted_schedule")
    ledger = snapshot.get("ledger")
    if not isinstance(collector, Mapping) or not isinstance(persisted, Mapping) or not isinstance(ledger, Mapping):
        raise RuntimeError("successor opportunity snapshot is incomplete")
    if bool(collector.get("validation_audit_active")) or float(collector.get("interval_seconds") or 0.0) != 0.0:
        raise RuntimeError("successor opportunity boundary must be captured while audits are paused")
    if not bool(collector.get("schedule_persisted")):
        raise RuntimeError("successor opportunity boundary requires a persisted recorder schedule")

    collector_sha = _sha256_text(collector_implementation_path)
    if str(collector.get("implementation_sha256") or "") != collector_sha:
        raise RuntimeError("live collector implementation does not match successor implementation file")
    rows = ledger.get("rows")
    if not isinstance(rows, list) or int(ledger.get("row_count") or 0) != len(rows):
        raise RuntimeError("successor opportunity ledger row count is inconsistent")

    counter_keys = (
        "opportunity_count",
        "input_usable_count",
        "input_unavailable_count",
        "input_unknown_count",
        "operational_missed_count",
        "missed_count",
        "reset_count",
    )
    boundary: dict[str, Any] = {"boot_id": str(collector.get("boot_id") or "")}
    if not boundary["boot_id"]:
        raise RuntimeError("successor opportunity boundary has no recorder boot id")
    for key in counter_keys:
        try:
            collector_value = max(0, int(collector.get(key) or 0))
            persisted_value = max(0, int(persisted.get(key) or 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"successor opportunity boundary has invalid {key}") from exc
        if collector_value != persisted_value:
            raise RuntimeError(f"successor collector/persisted schedule {key} mismatch")
        boundary[key] = collector_value
    boundary.update(
        {
            "ledger_row_count": len(rows),
            "ledger_sha256": str(ledger.get("sha256") or ""),
            "captured_while_audits_paused": True,
        }
    )
    if not boundary["ledger_sha256"]:
        raise RuntimeError("successor opportunity boundary has no ledger SHA")

    # JSON round-trip provides an ordinary deep copy while keeping this helper
    # independent of mutable references from the predecessor object.
    successor = json.loads(json.dumps(predecessor))
    successor["schema_version"] = 2
    successor["policy_id"] = str(policy_id)
    successor["purpose"] = (
        "fresh candidate-blind installed-camera pilot acceptance for the exact promoted V32 runtime "
        + (
            "within a predeclared weekday/local-clock classroom operating-hours stratum"
            if scoped_by_local_clock
            else "using near-continuous full-frame low-resolution validation media"
        )
    )
    successor["predecessor"] = {
        "policy_path": str(predecessor_policy_path),
        "policy_sha256": predecessor_sha,
        "collection_closure_path": str(predecessor_closure_path),
        "collection_closure_sha256": _sha256_text(predecessor_closure_path),
    }
    successor["prospective_boundary"] = {
        "last_pre_policy_session_id": last_session_id,
        "basis": "latest completed validation-audit session in the frozen predecessor supersession closure before successor activation",
    }
    collector_contract = dict(successor.get("collector_contract") or {})
    collector_contract.update(
        {
            "implementation_path": str(collector_implementation_path),
            "implementation_sha256": collector_sha,
            "saved_validation_media_only_is_resized": True,
            "production_inference_uses_original_source_frames": True,
            "sample_and_track_coordinate_space": "source_frame_pixels",
        }
    )
    if scoped_by_local_clock:
        collector_contract["sampling_semantics"] = (
            "advance the independent deadline schedule continuously, discard deadlines outside the "
            "predeclared local-clock population before opportunity accounting, then classify in-scope "
            "deadlines by the pre-outcome Camera A detector signal and record high-rate media only when usable"
        )
    successor["collector_contract"] = collector_contract
    successor["opportunity_boundary"] = boundary

    capture = dict(successor.get("capture_contract") or {})
    capture.update(
        {
            "expected_duration_seconds": duration,
            "completed_media_duration_tolerance_seconds": 2.0,
            "accepted_duration_seconds": {"minimum": duration - 2.0, "maximum": duration + 2.0},
            "saved_video_size": [width, height],
            "saved_video_full_frame": True,
            "sample_coordinate_space": "source_frame_pixels",
            "production_inference_frame_geometry_unchanged": True,
        }
    )
    successor["capture_contract"] = capture

    schedule = dict(successor.get("collection_schedule") or {})
    schedule.update(
        {
            "audit_interval_seconds": interval,
            "audit_jitter_seconds": jitter,
            "require_passage_input_usable": True,
        }
    )
    if scoped_by_local_clock:
        schedule.update(
            {
                "all_clock_opportunities_remain_in_availability_denominator": False,
                "in_scope_opportunities_remain_in_availability_denominator": True,
                "local_utc_offset_minutes": local_offset,
                "iso_weekdays": list(weekdays),
                "local_time_windows": list(windows),
                "out_of_scope_deadlines_are_not_opportunities_or_misses": True,
                "full_audit_must_fit_inside_local_time_window": True,
            }
        )
        successor["population_scope"] = {
            "type": "predeclared_local_clock_stratum",
            "local_utc_offset_minutes": local_offset,
            "iso_weekdays": list(weekdays),
            "local_time_windows": list(windows),
            "claim": "performance conditional on the frozen weekday/classroom operating-hours population",
            "selection_basis": "predeclared classroom schedule fixed before successor candidate outcomes are opened",
            "motion_or_activity_used_for_scope": False,
            "candidate_output_used_for_scope": False,
        }
        inclusion = dict(successor.get("inclusion_rule") or {})
        inclusion.update(
            {
                "population": (
                    "every in-scope recording_started opportunity after the frozen opportunity boundary "
                    "and before the truth-based collection cutoff"
                ),
                "population_scope_predeclared_before_outcomes": True,
                "include_every_completed_audit_inside_population_scope": True,
                "exclude_out_of_scope_scheduler_deadlines": True,
            }
        )
        successor["inclusion_rule"] = inclusion
        availability = dict(successor.get("availability_reporting") or {})
        availability.update(
            {
                "report_all_clock_input_usable_unavailable_unknown_and_operational_miss_counts": False,
                "report_in_scope_input_usable_unavailable_unknown_and_operational_miss_counts": True,
            }
        )
        successor["availability_reporting"] = availability
    successor["collection_schedule"] = schedule
    successor["candidate_tuning_allowed"] = False

    _write_json(output_path, successor)
    return {
        "artifact": str(output_path),
        "sha256": _sha256_text(output_path),
        "policy_id": str(policy_id),
        "predecessor_sha256": predecessor_sha,
        "last_pre_policy_session_id": last_session_id,
        "collector_sha256": collector_sha,
        "duration_seconds": duration,
        "interval_seconds": interval,
        "jitter_seconds": jitter,
        "saved_video_size": [width, height],
        "population_scope": successor.get("population_scope"),
    }


def _prospective_score_event_ledger(
    score_paths: Sequence[Path],
) -> dict[str, Any]:
    """Merge score artifacts by stable truth/event IDs without double counting rotations."""

    matched_truth_ids: set[str] = set()
    matched_events: dict[str, dict[str, Any]] = {}
    false_events: dict[str, dict[str, Any]] = {}
    unclassified_events: dict[str, dict[str, Any]] = {}
    wrong_direction_event_keys: set[str] = set()
    duplicate_event_keys: set[str] = set()
    errors: list[str] = []

    def add_event(
        target: dict[str, dict[str, Any]],
        row: Mapping[str, Any],
        *,
        category: str,
    ) -> str | None:
        event = row.get("event")
        if not isinstance(event, Mapping):
            errors.append(f"{category} score row has no event object")
            return None
        event_id = str(event.get("event_id") or "").strip()
        session_id = str(row.get("session_id") or "").strip()
        if not event_id or not session_id:
            errors.append(f"{category} score row has no stable session/event ID")
            return None
        key = f"{session_id}:{event_id}"
        normalized = {
            "event_key": key,
            "session_id": session_id,
            "event_id": event_id,
            "direction": str(event.get("direction") or ""),
            "wall_interval_utc": event.get("wall_interval_utc"),
            "clip_interval_seconds": event.get("clip_interval_seconds"),
            "source": {
                "slot_id": ((event.get("source") or {}).get("slot_id")),
                "track_id": ((event.get("source") or {}).get("track_id")),
            },
            "arrival": {
                "slot_id": ((event.get("arrival") or {}).get("slot_id")),
                "track_id": ((event.get("arrival") or {}).get("track_id")),
            },
        }
        previous = target.get(key)
        if previous is not None and previous != normalized:
            errors.append(f"conflicting {category} event payload for {key}")
            return key
        target[key] = normalized
        return key

    for score_path in score_paths:
        payload = _read_json(score_path)
        score = payload.get("score") or {}
        if not isinstance(score, Mapping):
            errors.append(f"score artifact {score_path} has no score object")
            continue
        for row in score.get("matches") or []:
            if not isinstance(row, Mapping):
                continue
            truth_id = str(row.get("truth_id") or "").strip()
            if not truth_id:
                errors.append(f"matched score row in {score_path} has no truth_id")
            else:
                matched_truth_ids.add(truth_id)
            add_event(matched_events, row, category="matched")
        for row in score.get("unmatched_events") or []:
            if isinstance(row, Mapping):
                add_event(false_events, row, category="false")
        for row in score.get("unclassified_events") or []:
            if isinstance(row, Mapping):
                add_event(unclassified_events, row, category="unclassified")
        for row in score.get("wrong_direction_events") or []:
            if isinstance(row, Mapping):
                key = add_event(false_events, row, category="wrong-direction")
                if key:
                    wrong_direction_event_keys.add(key)
        for row in score.get("duplicate_events") or []:
            if isinstance(row, Mapping):
                key = add_event(false_events, row, category="duplicate")
                if key:
                    duplicate_event_keys.add(key)

    overlaps = (set(matched_events) & set(false_events)) | (
        set(matched_events) & set(unclassified_events)
    ) | (set(false_events) & set(unclassified_events))
    if overlaps:
        errors.append(
            "candidate events have conflicting aggregate classifications: "
            + ", ".join(sorted(overlaps))
        )
    all_events = {**matched_events, **false_events, **unclassified_events}
    return {
        "matched_truth_ids": sorted(matched_truth_ids),
        "matched_events": matched_events,
        "false_events": false_events,
        "unclassified_events": unclassified_events,
        "all_events": all_events,
        "wrong_direction_event_keys": sorted(wrong_direction_event_keys),
        "duplicate_event_keys": sorted(duplicate_event_keys),
        "errors": errors,
    }


def prospective_acceptance_status(
    frozen_dir: Path,
    policy_path: Path,
    *,
    linkage_review_path: Path | None = None,
    output_path: Path | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    """Aggregate the predeclared prospective Passage gate after truth closes.

    Candidate scoring and actor linkage remain separate operations.  This view
    never invents a zero wrong-person count: when emitted events exist it emits
    a hash-bound linkage template and remains incomplete until that exact review
    is supplied.
    """

    policy = _read_json(policy_path)
    prospective = prospective_audit_status(frozen_dir, policy_path)
    summary = prospective.get("summary") or {}
    acceptance = policy.get("acceptance") or {}
    errors = list(prospective.get("stopping_contract_errors") or [])
    if int(summary.get("chain_error_count") or 0) and not errors:
        errors.append("prospective evidence chain is not healthy")

    selected_session_ids = {
        str(value)
        for row in prospective.get("audits") or []
        for value in row.get("session_ids") or []
        if value
    }
    capture_fault_ids = set(
        str(value)
        for value in ((prospective.get("capture_contract_violations") or {}).get("selected_sessions") or {})
    )
    qualification_fault_ids = {
        str(value)
        for row in prospective.get("audits") or []
        if row.get("valid_qualification_artifacts")
        for value in row.get("session_ids") or []
        if value
    }
    acquisition_fault_ids = capture_fault_ids | qualification_fault_ids

    truth_ids: set[str] = set()
    truth_session_ids: set[str] = set()
    truth_sha256s: set[str] = set()
    score_rows: list[Mapping[str, Any]] = []
    score_paths: list[Path] = []
    scored_session_ids: set[str] = set()
    score_count_by_selection: Counter[str] = Counter()
    for row in prospective.get("audits") or []:
        for truth in row.get("truth_artifacts") or []:
            if not isinstance(truth, Mapping):
                continue
            sha = str(truth.get("sha256") or "")
            if sha:
                truth_sha256s.add(sha)
            for crossing in truth.get("crossings") or []:
                if not isinstance(crossing, Mapping):
                    continue
                truth_id = str(crossing.get("truth_id") or "").strip()
                session_id = str(crossing.get("session_id") or "").strip()
                if truth_id:
                    truth_ids.add(truth_id)
                if session_id:
                    truth_session_ids.add(session_id)
        valid_scores = [item for item in row.get("valid_score_artifacts") or [] if isinstance(item, Mapping)]
        if len(valid_scores) > 1:
            errors.append(
                f"selection {row.get('path')} has {len(valid_scores)} valid score artifacts; score-once contract requires one"
            )
        for score_row in valid_scores:
            score_rows.append(score_row)
            selection_sha = str(score_row.get("selection_sha256") or "")
            score_count_by_selection[selection_sha] += 1
            path = Path(str(score_row.get("path") or ""))
            if path.is_file():
                score_paths.append(path)
            else:
                errors.append(f"score artifact is missing: {path}")
            scored_session_ids.update(str(value) for value in score_row.get("scored_session_ids") or [] if value)

    required_scored_session_ids = (selected_session_ids - acquisition_fault_ids) | truth_session_ids
    missing_scored_session_ids = sorted(required_scored_session_ids - scored_session_ids)
    extra_scored_session_ids = sorted(scored_session_ids - selected_session_ids)
    score_coverage_complete = bool(score_rows) and not missing_scored_session_ids
    if extra_scored_session_ids:
        errors.append("score artifacts cover sessions outside the closed cohort")

    ledger = _prospective_score_event_ledger(score_paths)
    errors.extend(ledger["errors"])
    matched_truth_ids = set(ledger["matched_truth_ids"])
    unknown_matched_truth = sorted(matched_truth_ids - truth_ids)
    if unknown_matched_truth:
        errors.append("score artifacts match unknown truth IDs: " + ", ".join(unknown_matched_truth))

    truth_crossings = len(truth_ids)
    if score_coverage_complete:
        tp = len(matched_truth_ids & truth_ids)
        fn = max(0, truth_crossings - tp)
        fp = len(ledger["false_events"])
        unclassified = len(ledger["unclassified_events"])
        classified = tp + fp
        observed_emitted_events = len(ledger["all_events"])
        wrong_direction_event_count = len(ledger["wrong_direction_event_keys"])
        duplicate_event_count = len(ledger["duplicate_event_keys"])
        recall = tp / truth_crossings if truth_crossings else None
        recall_lower95 = _wilson(tp, truth_crossings)[0] if truth_crossings else None
        precision = tp / classified if classified and not unclassified else None
        precision_lower95 = _wilson(tp, classified)[0] if classified and not unclassified else None
        false_event_upper95 = _wilson(fp, classified)[1] if classified and not unclassified else None
    else:
        # Camera-only truth may already be frozen while candidate output is still
        # intentionally sealed. Do not turn "not scored" into apparent misses.
        tp = None
        fn = None
        fp = None
        unclassified = None
        classified = None
        observed_emitted_events = None
        wrong_direction_event_count = None
        duplicate_event_count = None
        recall = None
        recall_lower95 = None
        precision = None
        precision_lower95 = None
        false_event_upper95 = None

    candidate = policy.get("candidate") or {}
    candidate_sha = str(candidate.get("sha256") or "")
    policy_sha = _sha256_text(policy_path)
    score_refs = sorted(
        (
            {"path": str(row.get("path") or ""), "sha256": str(row.get("sha256") or "")}
            for row in score_rows
        ),
        key=lambda row: (row["path"], row["sha256"]),
    )
    linkage_template = {
        "schema_version": 1,
        "evidence_class": "post-score prospective passage actor-linkage review",
        "prospective_policy_sha256": policy_sha,
        "candidate_sha256": candidate_sha,
        "truth_sha256s": sorted(truth_sha256s),
        "score_artifact_sha256s": sorted(row["sha256"] for row in score_refs if row["sha256"]),
        "review_complete": False,
        "links": [
            {
                **ledger["all_events"][event_key],
                "same_physical_person": None,
                "review_note": "",
            }
            for event_key in sorted(ledger["all_events"])
        ],
    }
    linkage_complete = score_coverage_complete and not linkage_template["links"]
    wrong_person_event_keys: list[str] = []
    linkage_ref = None
    if score_coverage_complete and linkage_review_path is None and linkage_template["links"]:
        matching_reviews: list[Path] = []
        expected_truth_shas = linkage_template["truth_sha256s"]
        expected_score_shas = linkage_template["score_artifact_sha256s"]
        for path in sorted(Path(frozen_dir).glob("*.json")):
            try:
                review = _read_json(path)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
            if not isinstance(review, Mapping):
                continue
            if str(review.get("evidence_class") or "") != linkage_template["evidence_class"]:
                continue
            if str(review.get("prospective_policy_sha256") or "") != policy_sha:
                continue
            if str(review.get("candidate_sha256") or "") != candidate_sha:
                continue
            if sorted(str(value) for value in review.get("truth_sha256s") or []) != expected_truth_shas:
                continue
            if sorted(str(value) for value in review.get("score_artifact_sha256s") or []) != expected_score_shas:
                continue
            matching_reviews.append(path)
        if len(matching_reviews) > 1:
            raise RuntimeError(
                "multiple hash-bound linkage reviews match the same prospective score set: "
                + ", ".join(str(path) for path in matching_reviews)
            )
        if matching_reviews:
            linkage_review_path = matching_reviews[0]
    if linkage_review_path is not None:
        if not score_coverage_complete:
            raise RuntimeError("linkage review cannot be completed before candidate score coverage is complete")
        review = _read_json(linkage_review_path)
        if str(review.get("prospective_policy_sha256") or "") != policy_sha:
            raise RuntimeError("linkage review is bound to a different prospective policy")
        if str(review.get("candidate_sha256") or "") != candidate_sha:
            raise RuntimeError("linkage review is bound to a different candidate")
        if sorted(str(value) for value in review.get("truth_sha256s") or []) != sorted(truth_sha256s):
            raise RuntimeError("linkage review is bound to different truth artifacts")
        expected_score_shas = linkage_template["score_artifact_sha256s"]
        if sorted(str(value) for value in review.get("score_artifact_sha256s") or []) != expected_score_shas:
            raise RuntimeError("linkage review is bound to different score artifacts")
        if not bool(review.get("review_complete")):
            raise RuntimeError("linkage review is not marked complete")
        review_rows = {
            str(row.get("event_key") or ""): row
            for row in review.get("links") or []
            if isinstance(row, Mapping) and str(row.get("event_key") or "")
        }
        if set(review_rows) != set(ledger["all_events"]):
            raise RuntimeError("linkage review does not cover exactly the emitted candidate events")
        if any(row.get("same_physical_person") not in {True, False} for row in review_rows.values()):
            raise RuntimeError("every linkage review row needs a boolean same_physical_person")
        wrong_person_event_keys = sorted(
            key for key, row in review_rows.items() if row["same_physical_person"] is False
        )
        linkage_complete = True
        linkage_ref = {"path": str(linkage_review_path), "sha256": _sha256_text(linkage_review_path)}

    closed_at_target = bool(
        prospective.get("collection_closure")
        and str((prospective.get("collection_closure") or {}).get("last_included_session_id") or "")
        == str(summary.get("truth_cutoff_session_id") or "")
    )
    truth_ready = bool(summary.get("candidate_blind_truth_ready_for_scoring"))

    checks: dict[str, bool | None] = {
        "candidate_blind_truth_gate_complete": truth_ready and closed_at_target,
        "score_coverage_complete": score_coverage_complete,
        "minimum_truth_crossings": truth_crossings >= int(acceptance.get("minimum_truth_crossings") or 0),
        "minimum_recall": None if recall is None else recall >= float(acceptance.get("minimum_recall") or 0.0),
        "minimum_recall_wilson_lower95": (
            None
            if recall_lower95 is None
            else recall_lower95 >= float(acceptance.get("minimum_recall_wilson_lower95") or 0.0)
        ),
        "minimum_precision": (
            None
            if precision is None
            else precision >= float(acceptance.get("minimum_precision") or 0.0)
        ),
        "maximum_wrong_direction_events": (
            None
            if wrong_direction_event_count is None
            else wrong_direction_event_count
            <= int(acceptance.get("maximum_wrong_direction_events") or 0)
        ),
        "maximum_unclassified_events": (
            None
            if unclassified is None
            else unclassified <= int(acceptance.get("maximum_unclassified_events") or 0)
        ),
        "maximum_wrong_person_events": (
            None
            if not score_coverage_complete or not linkage_complete
            else len(wrong_person_event_keys)
            <= int(acceptance.get("maximum_wrong_person_events") or 0)
        ),
        "evidence_chain_healthy": not errors,
    }
    complete = bool(
        score_coverage_complete
        and all(value is not None for value in checks.values())
        and linkage_complete
    )
    passed = all(bool(value) for value in checks.values()) if complete else None
    payload = {
        "schema_version": 1,
        "purpose": "single derived acceptance view for the frozen prospective Passage pilot gate",
        "policy": {"path": str(policy_path), "sha256": policy_sha},
        "candidate": candidate,
        "collection_closure": prospective.get("collection_closure"),
        "score_artifacts": score_refs,
        "score_coverage": {
            "required_session_ids": sorted(required_scored_session_ids),
            "scored_session_ids": sorted(scored_session_ids),
            "missing_session_ids": missing_scored_session_ids,
        },
        "score": {
            "truth_crossings": truth_crossings,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "classified_emitted_events": classified,
            "observed_emitted_events": observed_emitted_events,
            "unclassified_event_count": unclassified,
            "wrong_direction_event_count": wrong_direction_event_count,
            "duplicate_event_count": duplicate_event_count,
            "recall": recall,
            "recall_wilson_lower95": recall_lower95,
            "precision": precision,
            "precision_wilson_lower95": precision_lower95,
            "false_event_wilson_upper95": false_event_upper95,
        },
        "linkage_review": {
            "complete": linkage_complete,
            "wrong_person_events": len(wrong_person_event_keys) if linkage_complete else None,
            "wrong_person_event_keys": wrong_person_event_keys if linkage_complete else [],
            "artifact": linkage_ref,
            "template": linkage_template,
        },
        "acceptance_checks": checks,
        "acceptance_complete": complete,
        "pass": passed,
        "errors": errors,
    }
    if compact:
        minimum_truth_crossings = int(acceptance.get("minimum_truth_crossings") or 0)
        compact_payload = {
            "schema_version": 1,
            "mode": "prospective-acceptance-status-compact",
            "policy": {
                "id": str(policy.get("policy_id") or policy.get("id") or ""),
                "sha256": policy_sha,
            },
            "candidate": {
                "candidate_id": str(candidate.get("candidate_id") or ""),
                "sha256": candidate_sha,
                "fixed_before_capture": bool(candidate.get("fixed_before_capture")),
                "candidate_tuned_after_cohort_start": bool(
                    candidate.get("candidate_tuned_after_cohort_start")
                ),
            },
            "collection_closed": prospective.get("collection_closure") is not None,
            "truth": {
                "crossings": truth_crossings,
                "minimum_crossings": minimum_truth_crossings,
                "remaining_crossings": max(0, minimum_truth_crossings - truth_crossings),
                "gate_complete": bool(checks["candidate_blind_truth_gate_complete"]),
            },
            "scoring": {
                "candidate_output_opened": bool(score_rows),
                "score_artifact_count": len(score_refs),
                "coverage_complete": score_coverage_complete,
                "required_session_count": len(required_scored_session_ids),
                "scored_session_count": len(scored_session_ids),
                "missing_session_count": len(missing_scored_session_ids),
            },
            "linkage_review_complete": linkage_complete,
            "score": payload["score"],
            "checks": checks,
            "acceptance_complete": complete,
            "pass": passed,
            "errors": errors,
            "next_action": (
                "inspect_acceptance_errors"
                if errors
                else "continue_candidate_blind_collection_and_review"
                if not bool(checks["candidate_blind_truth_gate_complete"])
                else "score_closed_cohort_once"
                if not score_coverage_complete
                else "complete_actor_linkage_review"
                if not linkage_complete
                else "acceptance_passed"
                if passed is True
                else "acceptance_failed"
                if passed is False
                else "inspect_acceptance_status"
            ),
        }
        if output_path is not None:
            _write_json(output_path, compact_payload)
        return compact_payload
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def build_prospective_linkage_review_packet(
    frozen_dir: Path,
    policy_path: Path,
    media_root: Path,
    output_dir: Path,
    *,
    context_seconds: float = 1.5,
) -> dict[str, Any]:
    """Render post-score synchronized camera evidence for explicit actor linkage.

    This helper is intentionally post-score only.  It never classifies an event
    as same-person or wrong-person and its images are reviewer convenience, not
    frozen acceptance evidence.  The final decision still goes through
    ``freeze_prospective_linkage_review`` and must cover every emitted event.
    """

    if context_seconds <= 0.0 or context_seconds > 10.0:
        raise ValueError("linkage review context_seconds must be in (0, 10]")

    acceptance = prospective_acceptance_status(frozen_dir, policy_path)
    if not bool((acceptance.get("acceptance_checks") or {}).get("score_coverage_complete")):
        raise RuntimeError("linkage review packet requires complete prospective score coverage")
    template = dict((acceptance.get("linkage_review") or {}).get("template") or {})
    links = [row for row in template.get("links") or [] if isinstance(row, Mapping)]
    if not links:
        payload = {
            "schema_version": 1,
            "purpose": "post-score prospective actor-linkage reviewer convenience packet",
            "candidate_output_opened": True,
            "authoritative_for_actor_linkage": False,
            "reviewer_decision_required": False,
            "event_count": 0,
            "review_queue": [],
            "reused": False,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "index.json", payload)
        return payload

    template_digest = hashlib.sha256(
        json.dumps(template, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    required_session_ids = sorted(
        {str(row.get("session_id") or "").strip() for row in links if str(row.get("session_id") or "").strip()}
    )

    prospective = prospective_audit_status(frozen_dir, policy_path)
    session_media: dict[str, dict[str, Any]] = {}
    for audit in prospective.get("audits") or []:
        if not isinstance(audit, Mapping):
            continue
        selection_path = Path(str(audit.get("path") or ""))
        if not selection_path.is_file():
            continue
        selection = _read_json(selection_path)
        for row in selection.get("selected_media") or []:
            if not isinstance(row, Mapping):
                continue
            session_id = str(row.get("session_id") or "").strip()
            if session_id not in required_session_ids:
                continue
            normalized = {
                "selection_path": str(selection_path),
                "selection_sha256": _sha256_text(selection_path),
                "selected_media": dict(row),
            }
            previous = session_media.get(session_id)
            if previous is not None and previous != normalized:
                raise RuntimeError(
                    f"actor-linkage session {session_id} is bound by multiple different prospective selections"
                )
            session_media[session_id] = normalized
    missing_media_bindings = sorted(set(required_session_ids) - set(session_media))
    if missing_media_bindings:
        raise RuntimeError(
            "actor-linkage packet cannot resolve frozen media for sessions: "
            + ", ".join(missing_media_bindings)
        )

    verified_media: dict[str, dict[str, Any]] = {}
    for session_id in required_session_ids:
        binding = session_media[session_id]
        verification = verify_truth_media(
            {"selected_media": [binding["selected_media"]]}, media_root
        )
        if not bool(verification.get("passed")):
            raise RuntimeError(
                f"actor-linkage frozen-media verification failed for {session_id}: "
                f"{verification.get('mismatches', [])[:5]}"
            )
        verified_media[session_id] = {
            "selection_path": binding["selection_path"],
            "selection_sha256": binding["selection_sha256"],
            "verification": verification,
        }

    index_path = output_dir / "index.json"
    if index_path.is_file():
        existing = _read_json(index_path)
        reusable = (
            str(existing.get("linkage_template_sha256") or "") == template_digest
            and abs(float(existing.get("context_seconds") or 0.0) - context_seconds) <= 1e-9
            and existing.get("authoritative_for_actor_linkage") is False
            and existing.get("candidate_output_opened") is True
        )
        if reusable:
            for row in existing.get("review_queue") or []:
                if not isinstance(row, Mapping):
                    reusable = False
                    break
                sheet = Path(str(row.get("review_sheet_path") or ""))
                expected_sha = str(row.get("review_sheet_sha256") or "").lower()
                if not sheet.is_file() or not expected_sha or _file_sha256(sheet) != expected_sha:
                    reusable = False
                    break
        if reusable:
            return {**existing, "reused": True}
        raise RuntimeError(
            f"linkage review packet output contains stale or differently bound evidence: {output_dir}"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            f"linkage review packet directory exists without a reusable index: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    import numpy as np

    review_queue: list[dict[str, Any]] = []
    links_by_session: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in links:
        session_id = str(row.get("session_id") or "").strip()
        if not session_id:
            raise RuntimeError("actor-linkage template contains an event without session_id")
        links_by_session[session_id].append(row)

    event_number = 0
    for session_id in sorted(links_by_session):
        session_dir = media_root / session_id
        cap_a = cv2.VideoCapture(str(session_dir / "camera_a.mp4"))
        cap_b = cv2.VideoCapture(str(session_dir / "camera_b.mp4"))
        if not cap_a.isOpened() or not cap_b.isOpened():
            cap_a.release()
            cap_b.release()
            raise RuntimeError(f"could not open actor-linkage media for {session_id}")
        try:
            fps_a = float(cap_a.get(cv2.CAP_PROP_FPS))
            fps_b = float(cap_b.get(cv2.CAP_PROP_FPS))
            if fps_a <= 0.0 or abs(fps_a - fps_b) > 0.01:
                raise RuntimeError(f"unaligned actor-linkage saved FPS for {session_id}")
            frame_count = min(
                int(cap_a.get(cv2.CAP_PROP_FRAME_COUNT)),
                int(cap_b.get(cv2.CAP_PROP_FRAME_COUNT)),
            )
            if frame_count <= 0:
                raise RuntimeError(f"empty actor-linkage media for {session_id}")
            max_seconds = max(0.0, (frame_count - 1) / fps_a)

            for link in sorted(links_by_session[session_id], key=lambda row: str(row.get("event_key") or "")):
                event_number += 1
                event_key = str(link.get("event_key") or "").strip()
                interval = link.get("clip_interval_seconds")
                if (
                    not event_key
                    or not isinstance(interval, Sequence)
                    or isinstance(interval, (str, bytes))
                    or len(interval) != 2
                ):
                    raise RuntimeError(f"actor-linkage event lacks a usable clip interval: {event_key or '<unknown>'}")
                try:
                    source_seconds = float(interval[0])
                    arrival_seconds = float(interval[1])
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(f"invalid actor-linkage clip interval for {event_key}") from exc
                if source_seconds < 0.0 or arrival_seconds < source_seconds:
                    raise RuntimeError(f"non-monotonic actor-linkage clip interval for {event_key}")

                sample_times = [
                    source_seconds - context_seconds,
                    source_seconds - context_seconds * 0.5,
                    source_seconds,
                    (source_seconds + arrival_seconds) * 0.5,
                    arrival_seconds,
                    arrival_seconds + context_seconds * 0.5,
                    arrival_seconds + context_seconds,
                ]
                clamped_times: list[float] = []
                for value in sample_times:
                    clamped = min(max(float(value), 0.0), max_seconds)
                    if not clamped_times or abs(clamped - clamped_times[-1]) > 1e-6:
                        clamped_times.append(clamped)

                source = link.get("source") or {}
                arrival = link.get("arrival") or {}
                source_slot = str(source.get("slot_id") or "?")
                arrival_slot = str(arrival.get("slot_id") or "?")
                source_track = source.get("track_id")
                arrival_track = arrival.get("track_id")
                direction = str(link.get("direction") or "")
                event_label = f"E{event_number:03d}"
                tiles: list[Any] = []
                rendered_times: list[float] = []
                for seconds in clamped_times:
                    frame_index = min(frame_count - 1, max(0, int(round(seconds * fps_a))))
                    cap_a.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    cap_b.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok_a, frame_a = cap_a.read()
                    ok_b, frame_b = cap_b.read()
                    if not ok_a or not ok_b or frame_a is None or frame_b is None:
                        raise RuntimeError(
                            f"could not decode actor-linkage frame {frame_index} for {event_key}"
                        )
                    actual_seconds = frame_index / fps_a
                    markers: list[str] = []
                    half_frame = 0.5 / fps_a
                    if abs(actual_seconds - source_seconds) <= half_frame:
                        markers.append("SOURCE")
                    if abs(actual_seconds - arrival_seconds) <= half_frame:
                        markers.append("ARRIVAL")
                    marker_text = f" [{' + '.join(markers)}]" if markers else ""
                    tile = _render_review_pair_tile(
                        frame_a,
                        frame_b,
                        header_lines=[
                            f"{event_label} t={actual_seconds:.3f}s {direction}{marker_text}",
                            f"source={source_slot}#{source_track} -> arrival={arrival_slot}#{arrival_track}",
                        ],
                    )
                    tiles.append(tile)
                    rendered_times.append(round(actual_seconds, 6))

                columns = 2
                rows = math.ceil(len(tiles) / columns)
                sheet = np.zeros((rows * 204, columns * 640, 3), dtype=np.uint8)
                for index, tile in enumerate(tiles):
                    row_index, column_index = divmod(index, columns)
                    y = row_index * 204
                    x = column_index * 640
                    sheet[y : y + 204, x : x + 640] = tile
                event_digest = hashlib.sha256(event_key.encode("utf-8")).hexdigest()[:12]
                sheet_path = output_dir / f"{event_label}_{event_digest}.jpg"
                if not cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise RuntimeError(f"could not write actor-linkage review sheet: {sheet_path}")
                review_queue.append(
                    {
                        "event_label": event_label,
                        "event_key": event_key,
                        "session_id": session_id,
                        "direction": direction,
                        "clip_interval_seconds": [source_seconds, arrival_seconds],
                        "source": dict(source),
                        "arrival": dict(arrival),
                        "rendered_times_seconds": rendered_times,
                        "review_sheet_path": str(sheet_path),
                        "review_sheet_sha256": _file_sha256(sheet_path),
                        "same_person_argument": f'-SamePersonEventKey "{event_key}"',
                        "wrong_person_argument": f'-WrongPersonEventKey "{event_key}"',
                    }
                )
        finally:
            cap_a.release()
            cap_b.release()

    payload = {
        "schema_version": 1,
        "purpose": "post-score prospective actor-linkage reviewer convenience packet",
        "candidate_output_opened": True,
        "authoritative_for_actor_linkage": False,
        "reviewer_decision_required": True,
        "decision_rule": (
            "Visually compare the exact source and arrival actors in each synchronized A|B sheet. "
            "Classify every event explicitly as same-person or wrong-person; the packet makes no decision."
        ),
        "prospective_policy_sha256": str(template.get("prospective_policy_sha256") or ""),
        "candidate_sha256": str(template.get("candidate_sha256") or ""),
        "truth_sha256s": list(template.get("truth_sha256s") or []),
        "score_artifact_sha256s": list(template.get("score_artifact_sha256s") or []),
        "linkage_template_sha256": template_digest,
        "context_seconds": context_seconds,
        "verified_media": verified_media,
        "event_count": len(review_queue),
        "review_queue": review_queue,
        "next_command": (
            ".\\dev.ps1 validate pilot-passage freeze-linkage-review "
            "<all -SamePersonEventKey/-WrongPersonEventKey decisions> -ConfirmReviewedAllEvents"
        ),
        "reused": False,
    }
    _write_json(index_path, payload)
    return payload


def prospective_score_plan(
    frozen_dir: Path,
    policy_path: Path,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Plan the one-time post-truth score transaction for a closed cohort.

    The plan is deliberately derived only from already-frozen evidence.  It
    refuses to expose candidate output until the prospective truth cutoff is
    closed and score-ready, then chooses exactly one terminal truth artifact
    per unscored selection.  When sampled positive truth was later upgraded to
    exhaustive truth, the terminal artifact must dominate the earlier truth by
    covering every reviewed session and carrying every previously frozen truth
    ID forward.
    """

    prospective = prospective_audit_status(frozen_dir, policy_path)
    summary = prospective.get("summary") or {}
    errors = list(prospective.get("stopping_contract_errors") or [])
    if int(summary.get("chain_error_count") or 0) and not errors:
        errors.append("prospective evidence chain is not healthy")

    closure = prospective.get("collection_closure")
    cutoff_session_id = str(summary.get("truth_cutoff_session_id") or "")
    if closure is None:
        errors.append("prospective collection is not closed at the truth target")
    elif not bool(closure.get("qualification_eligible", True)):
        errors.append(
            "prospective collection was retired as ineligible for original-policy scoring: "
            + str(closure.get("qualification_ineligibility_reason") or "unspecified")
        )
    elif str(closure.get("last_included_session_id") or "") != cutoff_session_id:
        errors.append("prospective closure does not match the resolved truth cutoff")
    if not bool(summary.get("candidate_blind_truth_ready_for_scoring")):
        errors.append("candidate-blind truth is not ready for scoring")

    tasks: list[dict[str, Any]] = []
    already_scored_selection_count = 0
    pure_acquisition_fault_selection_count = 0
    for row in prospective.get("audits") or []:
        if not isinstance(row, Mapping):
            continue
        valid_scores = [
            item for item in row.get("valid_score_artifacts") or [] if isinstance(item, Mapping)
        ]
        if len(valid_scores) > 1:
            errors.append(
                f"selection {row.get('path')} already has multiple valid score artifacts"
            )
            continue
        if valid_scores:
            already_scored_selection_count += 1
            continue

        truth_rows = [
            item for item in row.get("truth_artifacts") or [] if isinstance(item, Mapping)
        ]
        if row.get("valid_qualification_artifacts") and not truth_rows:
            pure_acquisition_fault_selection_count += 1
            continue
        if not truth_rows:
            errors.append(f"score-required selection has no frozen truth artifact: {row.get('path')}")
            continue

        all_reviewed_sessions = {
            str(value)
            for truth in truth_rows
            for value in truth.get("reviewed_session_ids") or []
            if value
        }
        all_truth_ids = {
            str(crossing.get("truth_id") or "")
            for truth in truth_rows
            for crossing in truth.get("crossings") or []
            if isinstance(crossing, Mapping) and str(crossing.get("truth_id") or "")
        }
        terminal_candidates: list[Mapping[str, Any]] = []
        for truth in truth_rows:
            reviewed_sessions = {
                str(value) for value in truth.get("reviewed_session_ids") or [] if value
            }
            truth_ids = {
                str(crossing.get("truth_id") or "")
                for crossing in truth.get("crossings") or []
                if isinstance(crossing, Mapping) and str(crossing.get("truth_id") or "")
            }
            if reviewed_sessions >= all_reviewed_sessions and truth_ids >= all_truth_ids:
                terminal_candidates.append(truth)

        if not terminal_candidates:
            errors.append(
                "no single terminal truth artifact carries the complete frozen truth forward for "
                + str(row.get("path") or "<unknown selection>")
            )
            continue

        exhaustive_candidates = [
            truth
            for truth in terminal_candidates
            if truth.get("reviewed_segments")
            and all(
                bool(segment.get("exhaustive_for_physical_crossings"))
                for segment in truth.get("reviewed_segments") or []
                if isinstance(segment, Mapping)
            )
        ]
        candidates = exhaustive_candidates or terminal_candidates
        if len(candidates) != 1:
            errors.append(
                "score truth is ambiguous; expected one terminal frozen truth artifact for "
                + str(row.get("path") or "<unknown selection>")
            )
            continue
        truth = candidates[0]

        selection_path = Path(str(row.get("path") or ""))
        truth_path = Path(str(truth.get("path") or ""))
        if not selection_path.is_file():
            errors.append(f"score selection is missing: {selection_path}")
            continue
        if not truth_path.is_file():
            errors.append(f"score truth is missing: {truth_path}")
            continue

        session_ids = sorted(
            str(value) for value in truth.get("reviewed_session_ids") or [] if value
        )
        if not session_ids:
            errors.append(f"terminal truth has no reviewed sessions: {truth_path}")
            continue
        first_session = session_ids[0]
        last_session = session_ids[-1]
        suffix = first_session if first_session == last_session else f"{first_session}_to_{last_session}"
        selection_sha = str(row.get("sha256") or "")
        score_path = Path(frozen_dir) / (
            f"prospective_live_score_{suffix}_{selection_sha[:12]}_v1.json"
        )
        if score_path.exists():
            errors.append(
                f"planned score output already exists but is not a valid registered score artifact: {score_path}"
            )
            continue
        tasks.append(
            {
                "selection": {
                    "path": str(selection_path),
                    "sha256": selection_sha,
                },
                "truth": {
                    "path": str(truth_path),
                    "sha256": str(truth.get("sha256") or ""),
                },
                "session_ids": session_ids,
                "score_output": str(score_path),
            }
        )

    payload = {
        "schema_version": 1,
        "purpose": "guarded one-time scoring plan for the closed prospective passage cohort",
        "policy": {"path": str(policy_path), "sha256": _sha256_text(policy_path)},
        "collection_closure": closure,
        "candidate_blind_truth_ready_for_scoring": bool(
            summary.get("candidate_blind_truth_ready_for_scoring")
        ),
        "eligible": not errors,
        "already_scored_selection_count": already_scored_selection_count,
        "pure_acquisition_fault_selection_count": pure_acquisition_fault_selection_count,
        "pending_score_selection_count": len(tasks),
        "tasks": tasks,
        "errors": errors,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def freeze_prospective_linkage_review(
    frozen_dir: Path,
    policy_path: Path,
    output_path: Path,
    *,
    same_person_event_keys: Sequence[str],
    wrong_person_event_keys: Sequence[str],
    confirm_reviewed_all_events: bool,
) -> dict[str, Any]:
    """Freeze explicit actor-linkage decisions for every scored candidate event."""

    if not confirm_reviewed_all_events:
        raise RuntimeError(
            "refusing actor-linkage evidence without --confirm-reviewed-all-events"
        )
    acceptance = prospective_acceptance_status(frozen_dir, policy_path)
    if not bool((acceptance.get("acceptance_checks") or {}).get("score_coverage_complete")):
        raise RuntimeError("actor-linkage review requires complete prospective score coverage")
    existing_ref = (acceptance.get("linkage_review") or {}).get("artifact")
    if bool((acceptance.get("linkage_review") or {}).get("complete")) and existing_ref:
        existing_path = Path(str(existing_ref.get("path") or ""))
        if existing_path.resolve() == output_path.resolve():
            return {**_read_json(existing_path), "reused": True}
        raise RuntimeError(
            f"a complete hash-bound actor-linkage review already exists: {existing_path}"
        )

    template = dict((acceptance.get("linkage_review") or {}).get("template") or {})
    links = [dict(row) for row in template.get("links") or [] if isinstance(row, Mapping)]
    expected = {str(row.get("event_key") or "") for row in links if row.get("event_key")}
    if not expected:
        raise RuntimeError("prospective score emitted no events requiring actor-linkage review")

    same = {str(value).strip() for value in same_person_event_keys if str(value).strip()}
    wrong = {str(value).strip() for value in wrong_person_event_keys if str(value).strip()}
    overlap = sorted(same & wrong)
    if overlap:
        raise RuntimeError(
            "actor-linkage event keys cannot be both same-person and wrong-person: "
            + ", ".join(overlap)
        )
    supplied = same | wrong
    missing = sorted(expected - supplied)
    extra = sorted(supplied - expected)
    if missing:
        raise RuntimeError(
            "actor-linkage review does not explicitly classify every emitted event; missing: "
            + ", ".join(missing)
        )
    if extra:
        raise RuntimeError(
            "actor-linkage review contains unknown event keys: " + ", ".join(extra)
        )

    for row in links:
        event_key = str(row["event_key"])
        is_same = event_key in same
        row["same_physical_person"] = is_same
        row["review_note"] = (
            "camera review confirmed event endpoints belong to the same physical person"
            if is_same
            else "camera review found event endpoints belong to different physical people"
        )
    template["review_complete"] = True
    template["links"] = links

    if output_path.exists():
        existing = _read_json(output_path)
        if existing == template:
            prospective_acceptance_status(
                frozen_dir,
                policy_path,
                linkage_review_path=output_path,
            )
            return {**existing, "reused": True}
        raise RuntimeError(f"refusing to rewrite frozen actor-linkage review: {output_path}")

    _write_json(output_path, template)
    prospective_acceptance_status(
        frozen_dir,
        policy_path,
        linkage_review_path=output_path,
    )
    return {**template, "reused": False}


def positive_salvage_plan(
    frozen_dir: Path,
    policy_path: Path,
    *,
    limit: int = 1,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Return the next unresolved positive-salvage audits in chronological order.

    This planner reads frozen JSON only. It never ranks by motion, opens media,
    or consults candidate output, so running it cannot change the prospective
    cohort or leak V30 behavior into truth discovery.
    """

    if limit <= 0:
        raise ValueError("positive salvage limit must be positive")
    status = prospective_audit_status(frozen_dir, policy_path)
    candidates = list(status.get("positive_salvage_candidates") or [])
    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind chronological positive salvage planning for negative-incapable prospective audits",
        "input_contract": "frozen repository JSON only; no media pixels, motion rank, manifest, samples, tracks, identities, trigger metadata, or candidate output",
        "policy": status.get("policy"),
        "prospective_boundary_session_id": status.get("prospective_boundary_session_id"),
        "summary": {
            "unresolved_candidate_count": len(candidates),
            "selected_candidate_count": min(limit, len(candidates)),
        },
        "selected_candidates": candidates[:limit],
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def freeze_positive_salvage_selection(
    source_selection_path: Path,
    acquisition_fault_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Create an append-only positive-only selection from a frozen audit fault.

    The source selection and qualification stay immutable. The derived
    selection carries the exact same media hashes but explicitly forbids
    absence/precision claims, allowing a full candidate-blind playback to
    salvage any visible positive crossings before live output is opened.
    """

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen positive-salvage selection: {output_path}")
    source_selection = _read_json(source_selection_path)
    source_sha = _sha256_text(source_selection_path)
    source_policy = source_selection.get("selection_policy") or {}
    if not bool(source_policy.get("validation_audit_only")):
        raise RuntimeError("positive salvage requires an independent validation-audit selection")
    if bool(source_policy.get("preservation_only")):
        raise RuntimeError("positive salvage requires a reviewed/qualified selection, not preservation-only media")
    if bool(source_policy.get("positive_discovery_allowed")):
        raise RuntimeError("source selection already allows positive discovery")

    fault = _read_json(acquisition_fault_path)
    if str(fault.get("evidence_class") or "") != "candidate-blind audit acquisition qualification":
        raise RuntimeError("positive salvage requires a frozen candidate-blind acquisition qualification")
    if str(fault.get("qualification") or "") != "unscorable_acquisition_fault":
        raise RuntimeError("positive salvage requires an unscorable acquisition-fault qualification")
    fault_selection = fault.get("selection") or {}
    if str(fault_selection.get("sha256") or "") != source_sha:
        raise RuntimeError("acquisition fault is bound to a different source selection")
    if bool(fault.get("candidate_output_opened")):
        raise RuntimeError("cannot create candidate-blind positive salvage after candidate output was opened")
    if bool(fault.get("candidate_performance_denominator")):
        raise RuntimeError("acquisition fault unexpectedly claims candidate performance denominator status")
    basis = str(fault.get("qualification_basis") or "")
    if not basis and isinstance(fault.get("visual_observability_policy"), Mapping):
        basis = "saved_media_visual_observability"
    if basis not in {"source_timing_discontinuity", "saved_media_visual_observability"}:
        raise RuntimeError(f"acquisition-fault basis is not positive-salvageable: {basis or 'unspecified'}")

    selected_media = [
        row
        for row in source_selection.get("selected_media") or []
        if isinstance(row, Mapping) and str(row.get("session_id") or "")
    ]
    source_session_ids = [str(row.get("session_id") or "") for row in selected_media]
    fault_session_ids = [str(value) for value in fault.get("session_ids") or [] if value]
    if not source_session_ids or sorted(source_session_ids) != sorted(fault_session_ids):
        raise RuntimeError("acquisition fault session IDs do not exactly match the source selection")

    derived = json.loads(json.dumps(source_selection))
    derived["schema_version"] = max(3, int(derived.get("schema_version") or 0))
    derived["purpose"] = "pilot candidate-output-blind positive salvage from a negative-incapable validation audit"
    policy = dict(derived.get("selection_policy") or {})
    policy.update(
        {
            "queue_role": "acquisition_qualification",
            "preservation_only": False,
            "acquisition_qualification_only": True,
            "positive_discovery_allowed": True,
            "selection_basis": "append-only derivative of an already-frozen candidate-blind acquisition-fault selection; exact selected-media hashes unchanged",
            "candidate_or_production_passage_output_used_for_selection": False,
            "manifest_opened_for_selection": False,
            "samples_opened_for_selection": False,
            "truth_rule": (
                "Full candidate-blind playback may establish visible positive crossings only. "
                "This selection cannot establish crossing absence, false-positive pressure, or zero-crossing truth."
            ),
        }
    )
    original_seed = str(policy.get("seed") or "positive-salvage")
    policy["seed"] = f"{original_seed}-positive-salvage"
    derived["selection_policy"] = policy
    source = dict(derived.get("source") or {})
    source["continuity_required_for_this_artifact"] = False
    derived["source"] = source

    sessions = (
        ((derived.get("shards") or {}).get("high_cadence_enrichment") or {}).get("sessions")
        or []
    )
    for row in sessions:
        if isinstance(row, dict):
            row["truth_scope"] = "positive_discovery_only"
    summary = dict(derived.get("summary") or {})
    summary["negative_capable_session_count"] = 0
    summary["positive_discovery_only_session_count"] = len(source_session_ids)
    summary["all_selected_sessions_negative_capable"] = False
    derived["summary"] = summary
    derived["salvage_source"] = {
        "source_selection": {"path": str(source_selection_path), "sha256": source_sha},
        "acquisition_fault": {
            "path": str(acquisition_fault_path),
            "sha256": _sha256_text(acquisition_fault_path),
            "qualification_basis": basis,
        },
        "session_ids": source_session_ids,
        "candidate_output_opened_before_salvage_freeze": False,
    }
    _write_json(output_path, derived)
    return {
        "selection": str(output_path),
        "sha256": _sha256_text(output_path),
        "session_ids": source_session_ids,
        "qualification_basis": basis,
        "source_selection_sha256": source_sha,
    }


def audit_policy_capacity(
    *,
    duration_seconds: float,
    interval_seconds: float,
    jitter_seconds: float,
    fps: float = 15.0,
    tiles_per_page: int = 100,
    media_mib_per_minute: float,
    media_rate_basis: str = "explicit",
) -> dict[str, Any]:
    """Describe collection, storage, and exhaustive-review cost for an audit policy."""

    duration = float(duration_seconds)
    interval = float(interval_seconds)
    jitter = float(jitter_seconds)
    frame_rate = float(fps)
    pages = int(tiles_per_page)
    media_rate = float(media_mib_per_minute)
    if duration <= 0.0 or interval <= duration:
        raise ValueError("audit interval must be greater than positive audit duration")
    if jitter < 0.0 or frame_rate <= 0.0 or pages <= 0 or media_rate < 0.0:
        raise ValueError("jitter, fps, tiles per page, and media rate must be valid non-negative values")

    effective_jitter = min(jitter, max(0.0, interval - duration - 1.0))
    minimum_start_gap = max(duration + 1.0, interval - effective_jitter)
    maximum_start_gap = interval + effective_jitter
    audits_per_day = 86400.0 / interval
    audits_per_hour = 3600.0 / interval
    high_rate_seconds_per_day = audits_per_day * duration
    frames_per_audit = int(round(duration * frame_rate))
    review_pages_per_audit = math.ceil(frames_per_audit / pages)
    payload = {
        "schema_version": 1,
        "purpose": "audit policy capacity and exhaustive-review cost estimate",
        "policy": {
            "duration_seconds": duration,
            "interval_seconds": interval,
            "configured_jitter_seconds": jitter,
            "effective_jitter_seconds": effective_jitter,
            "fps": frame_rate,
        },
        "schedule": {
            "nominal_high_rate_duty_cycle": duration / interval,
            "nominal_audits_per_day": audits_per_day,
            "minimum_start_gap_seconds": minimum_start_gap,
            "maximum_start_gap_seconds": maximum_start_gap,
            "nominal_high_rate_minutes_per_day": high_rate_seconds_per_day / 60.0,
        },
        "review": {
            "saved_frame_pairs_per_audit": frames_per_audit,
            "pages_per_audit": review_pages_per_audit,
            "nominal_audits_per_hour": round(audits_per_hour, 3),
            "nominal_pages_per_hour": round(review_pages_per_audit * audits_per_hour, 1),
            "nominal_saved_frame_pairs_per_day": round(frames_per_audit * audits_per_day),
            "nominal_pages_per_day": round(review_pages_per_audit * audits_per_day, 1),
            "tiles_per_page": pages,
        },
        "storage_estimate": {
            "basis": str(media_rate_basis),
            "media_mib_per_high_rate_minute": media_rate,
            "nominal_media_mib_per_day": round(media_rate * high_rate_seconds_per_day / 60.0, 1),
            "nominal_media_gib_per_day": round(
                media_rate * high_rate_seconds_per_day / 60.0 / 1024.0, 3
            ),
        },
    }
    return payload


def audit_storage_observation(
    frozen_dir: Path,
    *,
    recent_limit: int = 12,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Measure current high-rate audit storage from frozen candidate-blind evidence.

    Preservation artifacts already bind each completed audit's media byte count and
    saved duration before candidate output is opened.  Use the newest unique audits
    rather than an old hard-coded bitrate so collection policy follows the recorder
    we actually have now.
    """

    limit = int(recent_limit)
    if limit <= 0:
        raise ValueError("recent storage observation limit must be positive")

    rows_by_session: dict[str, dict[str, Any]] = {}
    source_paths_by_session: dict[str, set[str]] = {}
    for artifact_path in sorted(Path(frozen_dir).glob("*.json")):
        try:
            payload = _read_json(artifact_path)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, Mapping):
            continue
        policy = payload.get("selection_policy") or {}
        if not isinstance(policy, Mapping):
            continue
        if not bool(policy.get("validation_audit_only")):
            continue
        if str(policy.get("queue_role") or "") != "preservation_only":
            continue
        if not bool(policy.get("preservation_only")):
            continue

        shards = payload.get("shards") or {}
        enrichment = (
            (shards.get("high_cadence_enrichment") or {})
            if isinstance(shards, Mapping)
            else {}
        )
        sessions = enrichment.get("sessions") if isinstance(enrichment, Mapping) else None
        if not isinstance(sessions, list):
            continue
        for raw in sessions:
            if not isinstance(raw, Mapping):
                continue
            session_id = str(raw.get("session_id") or "").strip()
            try:
                duration_seconds = float(raw.get("duration_seconds"))
                media_bytes = int(raw.get("media_bytes"))
                target_fps = float(raw.get("target_fps"))
            except (TypeError, ValueError):
                continue
            if not session_id or duration_seconds <= 0.0 or media_bytes < 0 or target_fps < 15.0:
                continue
            row = {
                "session_id": session_id,
                "duration_seconds": duration_seconds,
                "media_bytes": media_bytes,
                "target_fps": target_fps,
            }
            previous = rows_by_session.get(session_id)
            if previous is not None and previous != row:
                raise RuntimeError(
                    "conflicting frozen storage observations for audit session "
                    f"{session_id}: {previous} != {row}"
                )
            rows_by_session[session_id] = row
            source_paths_by_session.setdefault(session_id, set()).add(str(artifact_path))

    if not rows_by_session:
        raise RuntimeError("no frozen 15+ FPS validation-audit storage observations are available")

    selected = [rows_by_session[key] for key in sorted(rows_by_session)[-limit:]]
    total_seconds = sum(float(row["duration_seconds"]) for row in selected)
    total_bytes = sum(int(row["media_bytes"]) for row in selected)
    if total_seconds <= 0.0:
        raise RuntimeError("frozen audit storage observation has no positive duration")
    mib_per_minute = (total_bytes / (1024.0 * 1024.0)) / (total_seconds / 60.0)
    per_audit_mib = [int(row["media_bytes"]) / (1024.0 * 1024.0) for row in selected]
    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind observed validation-audit storage rate",
        "input_contract": (
            "frozen preservation JSON only; uses media_bytes, duration_seconds, target_fps, "
            "and session_id without opening media pixels, manifests, samples, tracks, identities, "
            "motion ranking, trigger metadata, or candidate output"
        ),
        "selection": {
            "recent_limit": limit,
            "selected_session_count": len(selected),
            "first_session_id": selected[0]["session_id"],
            "last_session_id": selected[-1]["session_id"],
            "session_ids": [row["session_id"] for row in selected],
        },
        "observation": {
            "total_duration_seconds": round(total_seconds, 6),
            "total_media_bytes": total_bytes,
            "observed_mib_per_high_rate_minute": round(mib_per_minute, 3),
            "mean_media_mib_per_audit": round(sum(per_audit_mib) / len(per_audit_mib), 3),
            "minimum_media_mib_per_audit": round(min(per_audit_mib), 3),
            "maximum_media_mib_per_audit": round(max(per_audit_mib), 3),
        },
        "sources": sorted(
            {
                path
                for row in selected
                for path in source_paths_by_session.get(str(row["session_id"]), set())
            }
        ),
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload

def audit_preservation_plan(
    inbox_payload: Mapping[str, Any],
    frozen_dir: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Plan which completed remote audits still need blind byte preservation.

    The inbox payload contains only candidate-blind safe-file names and byte
    sizes. Frozen selections, preservation artifacts, and frozen missing-media
    dispositions are the only local state consulted. No recorder file contents,
    manifests, samples, trigger metadata, tracks, identities, or live candidate
    output are opened here.
    """

    if str(inbox_payload.get("mode") or "") != "inbox":
        raise RuntimeError("audit preservation plan requires candidate-blind audit-inbox JSON")
    sessions = inbox_payload.get("sessions")
    occurrences = inbox_payload.get("occurrences")
    if not isinstance(sessions, list) or not isinstance(occurrences, list):
        raise RuntimeError("audit-inbox JSON is missing sessions or occurrences")

    invalid = [
        str(row.get("session_id") or "")
        for row in sessions
        if isinstance(row, Mapping) and bool(row.get("provenance_invalid"))
    ]
    if invalid:
        raise RuntimeError(
            "audit-inbox contains invalid marker provenance: " + ", ".join(sorted(invalid))
        )

    status = audit_status(frozen_dir)
    status_summary = status["summary"]
    if int(status_summary.get("unreadable_artifact_count") or 0):
        raise RuntimeError("cannot plan preservation while frozen artifacts are unreadable")
    # Preservation is candidate-blind, append-only byte capture. Historical
    # truth/score linkage defects do not make a new completed audit unsafe to
    # preserve, and globally blocking here can strand fresh evidence behind a
    # retired experiment. Keep those defects visible, but do not let them stop
    # coverage planning.
    historical_chain_error_count = int(status_summary.get("chain_error_count") or 0)

    covered: set[str] = set()
    for row in status.get("audits") or []:
        if isinstance(row, Mapping):
            covered.update(str(value) for value in row.get("session_ids") or [] if value)
    for row in status.get("preservations") or []:
        if isinstance(row, Mapping):
            covered.update(str(value) for value in row.get("session_ids") or [] if value)

    session_by_id = {
        str(row.get("session_id") or ""): row
        for row in sessions
        if isinstance(row, Mapping) and str(row.get("session_id") or "")
    }
    complete_session_ids = [
        session_id
        for session_id, row in session_by_id.items()
        if bool(
            row.get("completed_for_disposition")
            if "completed_for_disposition" in row
            else row.get("complete_for_fetch")
        )
    ]
    missing_session_ids = [
        session_id for session_id in complete_session_ids if session_id not in covered
    ]
    missing_set = set(missing_session_ids)
    new_fetch_session_ids = [
        session_id
        for session_id in missing_session_ids
        if bool(session_by_id[session_id].get("complete_for_fetch"))
    ]
    new_acquisition_fault_sessions: list[dict[str, Any]] = []
    for session_id in missing_session_ids:
        row = session_by_id[session_id]
        if bool(row.get("complete_for_fetch")):
            continue
        missing_required = [
            str(value) for value in row.get("missing_required_safe_files") or [] if value
        ]
        if not bool(row.get("acquisition_fault_candidate")) or not missing_required:
            raise RuntimeError(
                f"completed audit {session_id} is not fetchable but has no candidate-blind missing-media disposition"
            )
        safe_file_bytes = row.get("safe_file_bytes")
        if not isinstance(safe_file_bytes, Mapping):
            raise RuntimeError(f"completed audit {session_id} is missing safe-file byte inventory")
        new_acquisition_fault_sessions.append(
            {
                "session_id": session_id,
                "started_at": row.get("started_at"),
                "missing_required_safe_files": missing_required,
                "safe_file_bytes": {
                    str(name): int(value)
                    for name, value in safe_file_bytes.items()
                    if isinstance(value, (int, float))
                },
            }
        )

    new_occurrences: list[dict[str, Any]] = []
    for occurrence in occurrences:
        if not isinstance(occurrence, Mapping):
            continue
        occurrence_sessions = [
            str(value) for value in occurrence.get("session_ids") or [] if value
        ]
        missing_members = [value for value in occurrence_sessions if value in missing_set]
        if not missing_members:
            continue
        new_occurrences.append(
            {
                "occurrence_index": occurrence.get("occurrence_index"),
                "started_at": occurrence.get("started_at"),
                "session_ids": occurrence_sessions,
                "missing_session_ids": missing_members,
                "fragmented": bool(occurrence.get("fragmented")),
                "partially_covered": len(missing_members) != len(occurrence_sessions),
            }
        )

    payload = {
        "schema_version": 2,
        "purpose": "candidate-blind plan for preserving completed validation audits not yet bound by frozen artifacts",
        "input_contract": (
            "safe-file-name/byte-size audit-inbox JSON + frozen repository JSON only; no file "
            "contents, manifest, samples, trigger metadata, tracks, identities, or passage output"
        ),
        "frozen_dir": str(frozen_dir),
        "summary": {
            "remote_complete_session_count": len(complete_session_ids),
            "covered_complete_session_count": sum(
                session_id in covered for session_id in complete_session_ids
            ),
            "new_session_count": len(missing_session_ids),
            "new_fetch_session_count": len(new_fetch_session_ids),
            "new_acquisition_fault_session_count": len(new_acquisition_fault_sessions),
            "new_occurrence_count": len(new_occurrences),
            "fragmented_new_occurrence_count": sum(
                bool(row["fragmented"]) for row in new_occurrences
            ),
            "historical_chain_error_count": historical_chain_error_count,
            "historical_chain_errors_block_preservation": False,
        },
        # Backward-compatible name used by the transfer wrapper. It now means
        # sessions with actual safe media to fetch; completed missing-media
        # sessions are closed separately below instead of wedging the queue.
        "new_session_ids": new_fetch_session_ids,
        "new_disposition_session_ids": missing_session_ids,
        "new_acquisition_fault_sessions": new_acquisition_fault_sessions,
        "new_occurrences": new_occurrences,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def freeze_missing_audit_media_fault(
    inbox_path: Path,
    session_ids: Sequence[str],
    output_path: Path,
) -> dict[str, Any]:
    """Freeze completed independent audits whose required safe media is absent.

    This artifact is intentionally selection-free because there are no media
    bytes to hash-bind. Its evidence is the exact candidate-blind remote
    filename/byte-size inventory captured by ``audit-inbox``. It closes an
    acquisition failure without pretending that missing media was reviewed.
    """

    if output_path.exists():
        raise RuntimeError(f"refusing to rewrite frozen missing-media fault artifact: {output_path}")
    inbox = _read_json(inbox_path)
    if not isinstance(inbox, Mapping) or str(inbox.get("mode") or "") != "inbox":
        raise RuntimeError("missing-media audit fault requires audit-inbox JSON")
    requested = [str(value) for value in session_ids if str(value)]
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("missing-media audit fault requires unique session IDs")
    rows = {
        str(row.get("session_id") or ""): row
        for row in inbox.get("sessions") or []
        if isinstance(row, Mapping) and str(row.get("session_id") or "")
    }
    required_safe_media = ("camera_a.mp4", "camera_b.mp4", "timing.jsonl")
    segments: list[dict[str, Any]] = []
    for session_id in requested:
        row = rows.get(session_id)
        if row is None:
            raise RuntimeError(f"audit-inbox does not contain requested session {session_id}")
        if bool(row.get("provenance_invalid")):
            raise RuntimeError(f"audit {session_id} has invalid validation marker provenance")
        if not bool(row.get("completed_for_disposition")):
            raise RuntimeError(f"audit {session_id} has not completed for disposition")
        if bool(row.get("complete_for_fetch")):
            raise RuntimeError(f"audit {session_id} has fetchable safe media and cannot be frozen as missing-media")
        safe_file_bytes = row.get("safe_file_bytes")
        if not isinstance(safe_file_bytes, Mapping):
            raise RuntimeError(f"audit {session_id} has no safe-file byte inventory")
        normalized_bytes = {
            str(name): int(value)
            for name, value in safe_file_bytes.items()
            if isinstance(value, (int, float))
        }
        computed_missing = sorted(
            name for name in required_safe_media if int(normalized_bytes.get(name, 0)) <= 0
        )
        declared_missing = sorted(
            str(value) for value in row.get("missing_required_safe_files") or [] if value
        )
        if not computed_missing or computed_missing != declared_missing:
            raise RuntimeError(
                f"audit {session_id} missing-media inventory is inconsistent: "
                f"declared={declared_missing}, computed={computed_missing}"
            )
        started = _session_started_at_from_id(session_id)
        segments.append(
            {
                "session_id": session_id,
                "directory_local_started_at": (
                    started.astimezone(CAMBODIA).isoformat(timespec="seconds")
                    if started is not None
                    else str(row.get("started_at") or "")
                ),
                "missing_required_safe_files": computed_missing,
                "safe_file_bytes": normalized_bytes,
            }
        )

    payload = {
        "schema_version": 1,
        "evidence_class": "candidate-blind audit acquisition qualification",
        "qualification": "unscorable_acquisition_fault",
        "qualification_basis": "missing_required_audit_media",
        "source_inbox": {
            "sha256": _sha256_text(inbox_path),
            "input_contract": str(inbox.get("input_contract") or ""),
            "remote_recording_root": str(inbox.get("remote_recording_root") or ""),
            "note": (
                "the full relevant candidate-blind safe-file inventory is copied into segments; "
                "the source inbox may be an orchestration-temporary file"
            ),
        },
        "candidate_output_opened": False,
        "candidate_performance_denominator": False,
        "session_ids": requested,
        "segments": segments,
        "reason": (
            "scheduled validation audit completed with valid zero-content audit provenance, but one or more "
            "required pre-truth-safe media/timing files were absent or empty; no physical truth or candidate "
            "performance claim can be made for this acquisition"
        ),
        "summary": {
            "selected_session_count": len(requested),
            "acquisition_fault_session_count": len(requested),
            "scorable_session_count": 0,
        },
    }
    _write_json(output_path, payload)
    return {
        "artifact": str(output_path),
        "sha256": _sha256_text(output_path),
        "summary": payload["summary"],
    }


def audit_review_plan(
    frozen_dir: Path,
    *,
    after_session_id: str | None = None,
    policy_path: Path | None = None,
    batch_size: int = 4,
    session_id: str | None = None,
    upgrade_session_id: str | None = None,
    positive_only: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Plan the next chronological preserved-audit review batch.

    The boundary is prospective and activity-blind. Every later preserved but
    unselected audit remains in timestamp order, including captures with an
    acquisition problem, so collection failures cannot disappear from the
    cohort merely because they are inconvenient to review.
    """

    explicit_session_id = session_id
    explicit_upgrade_session_id = upgrade_session_id
    if explicit_session_id and explicit_upgrade_session_id:
        raise ValueError("audit review planning accepts either session_id or upgrade_session_id, not both")
    if positive_only and not explicit_session_id:
        raise ValueError("positive-only audit review planning requires session_id")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    capture_contract: dict[str, float] | None = None
    collection_closure: dict[str, Any] | None = None
    if policy_path is not None:
        policy = _read_json(policy_path)
        policy_boundary = str(
            ((policy.get("prospective_boundary") or {}).get("last_pre_policy_session_id"))
            or ""
        )
        if after_session_id is not None and after_session_id != policy_boundary:
            raise ValueError(
                "audit review boundary does not match the frozen prospective policy"
            )
        after_session_id = policy_boundary
        rule = policy.get("inclusion_rule") or {}
        if not bool(rule.get("include_every_later_completed_audit")):
            raise RuntimeError(
                "prospective audit policy does not include every later completed audit"
            )
        if bool(rule.get("motion_or_activity_used_for_inclusion")):
            raise RuntimeError("prospective audit policy permits motion/activity-based inclusion")
        if bool(rule.get("candidate_output_used_for_inclusion")):
            raise RuntimeError("prospective audit policy permits candidate-output-based inclusion")
        capture_contract = _prospective_capture_contract(policy)
        collection_closure = _prospective_collection_closure(frozen_dir, policy_path)
    if after_session_id is None:
        raise ValueError("audit review planning requires a prospective policy or boundary session ID")
    boundary_time = _session_started_at_from_id(after_session_id)
    if boundary_time is None:
        raise ValueError(f"invalid prospective audit boundary session ID: {after_session_id}")
    closure_time = (
        _session_started_at_from_id(str(collection_closure["last_included_session_id"]))
        if collection_closure is not None
        else None
    )

    def session_is_in_cohort(session_id: str) -> bool:
        started = _session_started_at_from_id(session_id)
        return (
            started is not None
            and started > boundary_time
            and (closure_time is None or started <= closure_time)
        )

    status = audit_status(frozen_dir)
    recoverable: list[dict[str, Any]] = []
    partial_review_pending: list[dict[str, Any]] = []
    for row in status.get("audits") or []:
        if not isinstance(row, Mapping):
            continue
        unspent_ids = [str(value) for value in row.get("unspent_session_ids") or [] if value]
        if str(row.get("status") or "") == "partially_spent" and unspent_ids:
            in_cohort_ids = [value for value in unspent_ids if session_is_in_cohort(value)]
            if not in_cohort_ids:
                continue
            partial_review_pending.append(
                {
                    "path": str(row.get("path") or ""),
                    "sha256": str(row.get("sha256") or ""),
                    "session_ids": in_cohort_ids,
                    "truth_reviewed_session_ids": list(row.get("truth_reviewed_session_ids") or []),
                    "scored_session_ids": list(row.get("scored_session_ids") or []),
                }
            )
            continue
        if str(row.get("status") or "") != "unspent":
            continue
        session_ids = unspent_ids or [str(value) for value in row.get("session_ids") or [] if value]
        if session_ids and all(session_is_in_cohort(value) for value in session_ids):
            contract_observations = [
                _capture_contract_observation(detail, capture_contract)
                for detail in row.get("session_details") or []
                if isinstance(detail, Mapping)
            ]
            contract_observations = [
                observation for observation in contract_observations if observation is not None
            ]
            capture_contract_compliant = (
                len(contract_observations) == len(session_ids)
                and all(bool(observation["compliant"]) for observation in contract_observations)
                if capture_contract is not None
                else True
            )
            recoverable.append(
                {
                    "path": str(row.get("path") or ""),
                    "sha256": str(row.get("sha256") or ""),
                    "session_ids": session_ids,
                    "local_starts": list(row.get("local_starts") or []),
                    "media_seconds": float(row.get("media_seconds") or 0.0),
                    "queue_role": str(row.get("queue_role") or "review_queue"),
                    "acquisition_qualification_only": bool(
                        row.get("acquisition_qualification_only")
                    ),
                    "positive_discovery_allowed": bool(
                        row.get("positive_discovery_allowed")
                    ),
                    "session_details": list(row.get("session_details") or []),
                    "capture_contract_compliant": capture_contract_compliant,
                    "capture_contract_observations": contract_observations,
                }
            )
    recoverable.sort(
        key=lambda row: (
            min(
                _session_started_at_from_id(value) or boundary_time
                for value in row["session_ids"]
            ),
            row["path"],
        )
    )
    # A frozen positive-discovery-only selection is durable salvage debt, not
    # an interrupted negative-truth review. Candidate output is still unopened
    # and later audits are selected from the independent chronological
    # preservation queue, so forcing this debt to block all later qualification
    # only reduces exposure without strengthening the evidence chain.
    positive_search_pending = [
        row
        for row in recoverable
        if bool(row.get("acquisition_qualification_only"))
        and bool(row.get("positive_discovery_allowed"))
    ]
    blocking_recoverable = [
        row for row in recoverable if row not in positive_search_pending
    ]

    def recovery_row_earliest_time(row: Mapping[str, Any]) -> datetime:
        times = [
            _session_started_at_from_id(str(value))
            for value in row.get("session_ids") or []
            if value
        ]
        return min(
            (value for value in times if value is not None),
            default=datetime.max.replace(tzinfo=timezone.utc),
        )

    def recovery_rows_at_or_before(session_id: str) -> list[dict[str, Any]]:
        target_time = _session_started_at_from_id(session_id)
        if target_time is None:
            raise ValueError(f"invalid explicit prospective audit session ID: {session_id}")
        return [
            row for row in blocking_recoverable
            if recovery_row_earliest_time(row) <= target_time
        ]

    # Explicit chronological cleanup is allowed to leapfrog only *later*
    # interrupted selections. That is the one safe exception to the normal
    # single-recovery preference: an earlier audit is guaranteed to remain in
    # any eventual cutoff, while later unfinished work may become unnecessary.
    # Never leapfrog unfinished work at or before the requested session.
    effective_recovery_selection = blocking_recoverable[0] if blocking_recoverable else None
    deferred_recovery_selections: list[dict[str, Any]] = []

    later_rows: list[dict[str, Any]] = []
    for row in status.get("review_backlog_sessions") or []:
        if not isinstance(row, Mapping):
            continue
        session_id = str(row.get("session_id") or "")
        session_time = _session_started_at_from_id(session_id)
        if session_time is None or not session_is_in_cohort(session_id):
            continue
        later_rows.append(dict(row))
    later_rows.sort(
        key=lambda row: (
            _session_started_at_from_id(str(row["session_id"])) or boundary_time,
            str(row["session_id"]),
        )
    )
    upgrade_selection: dict[str, Any] | None = None
    if explicit_upgrade_session_id is not None:
        blocking_before_upgrade = recovery_rows_at_or_before(explicit_upgrade_session_id)
        if blocking_before_upgrade:
            raise RuntimeError(
                "cannot upgrade an existing positive selection while an earlier-or-equal review selection needs recovery"
            )
        if blocking_recoverable:
            deferred_recovery_selections = blocking_recoverable
            effective_recovery_selection = None
        candidates: list[dict[str, Any]] = []
        for row in status.get("audits") or []:
            if not isinstance(row, Mapping):
                continue
            session_ids = [str(value) for value in row.get("session_ids") or [] if value]
            if session_ids != [explicit_upgrade_session_id]:
                continue
            if not session_is_in_cohort(explicit_upgrade_session_id):
                continue
            if row.get("valid_score_artifacts"):
                raise RuntimeError(
                    "cannot exhaustively upgrade a prospective session after candidate score output was opened: "
                    + explicit_upgrade_session_id
                )
            if bool(row.get("acquisition_qualification_only")) or row.get(
                "valid_qualification_artifacts"
            ):
                raise RuntimeError(
                    "cannot exhaustively upgrade a prospective positive selection that cannot support crossing absence: "
                    + explicit_upgrade_session_id
                )
            reviewed = explicit_upgrade_session_id in {
                str(value) for value in row.get("truth_reviewed_session_ids") or [] if value
            }
            if not reviewed:
                continue
            exhaustive = any(
                str(segment.get("session_id") or "") == explicit_upgrade_session_id
                and bool(segment.get("exhaustive_for_physical_crossings"))
                for truth in row.get("truth_artifacts") or []
                if isinstance(truth, Mapping)
                for segment in truth.get("reviewed_segments") or []
                if isinstance(segment, Mapping)
            )
            if exhaustive:
                raise RuntimeError(
                    "prospective session already has exhaustive physical-crossing truth: "
                    + explicit_upgrade_session_id
                )
            candidates.append(dict(row))
        if len(candidates) != 1:
            raise RuntimeError(
                "upgrade session must resolve to exactly one single-session, truth-frozen, unscored prospective selection: "
                + explicit_upgrade_session_id
            )
        upgrade_selection = candidates[0]
        planned = []
        selected = []
        selected_disposition = "exhaustive_upgrade"
    elif explicit_session_id is not None:
        blocking_before_explicit = recovery_rows_at_or_before(explicit_session_id)
        matching_recovery = [
            row
            for row in blocking_before_explicit
            if [str(value) for value in row.get("session_ids") or []]
            == [explicit_session_id]
        ]
        earlier_blockers = [
            row for row in blocking_before_explicit if row not in matching_recovery
        ]
        if (earlier_blockers and not positive_only) or len(matching_recovery) > 1:
            raise RuntimeError(
                "cannot promote an explicit preserved session while an earlier-or-equal review selection needs recovery"
            )
        if matching_recovery:
            # Re-running an explicit session is a recovery/resume operation when
            # that exact single-session selection is already frozen. This keeps
            # reviewer-assist toggles and interrupted rendering idempotent instead
            # of forcing operators to drop the explicit session argument.
            effective_recovery_selection = matching_recovery[0]
            deferred_recovery_selections = [
                row for row in blocking_recoverable if row is not effective_recovery_selection
            ]
            planned = []
        else:
            if blocking_recoverable:
                deferred_recovery_selections = blocking_recoverable
                effective_recovery_selection = None
            explicit = [
                row
                for row in later_rows
                if str(row.get("session_id") or "") == explicit_session_id
            ]
            if len(explicit) != 1:
                raise RuntimeError(
                    "explicit audit review session must be exactly one currently preserved-unselected in-policy audit: "
                    + explicit_session_id
                )
            planned = explicit
    else:
        planned = later_rows[:batch_size]
    for row in planned:
        observation = _capture_contract_observation(row, capture_contract)
        if observation is not None:
            row["capture_contract"] = observation
        capture_contract_compliant = observation is None or bool(observation["compliant"])
        row["strict_negative_capable_pre_review"] = bool(
            capture_contract_compliant
            and
            float(row.get("target_fps") or 0.0) >= MIN_EXHAUSTIVE_PHYSICAL_TRUTH_FPS
            and bool(row.get("source_timing_continuous"))
        )
    if upgrade_selection is None:
        selected_disposition = "review"
        selected = planned
        first_acquisition_fault = next(
            (
                index
                for index, row in enumerate(planned)
                if not bool(row["strict_negative_capable_pre_review"])
            ),
            None,
        )
        if first_acquisition_fault == 0:
            selected = planned[:1]
            capture_observation = planned[0].get("capture_contract")
            if isinstance(capture_observation, Mapping) and not bool(
                capture_observation.get("compliant")
            ):
                selected_disposition = "capture_contract_acquisition_fault"
            else:
                selected_disposition = "timing_acquisition_fault"
        elif first_acquisition_fault is not None:
            selected = planned[:first_acquisition_fault]

    payload = {
        "schema_version": 1,
        "purpose": "prospective chronological independent-audit review planning",
        "input_contract": (
            "frozen repository JSON only; no motion/activity rank, media pixels, manifest, samples, "
            "trigger metadata, tracks, identities, or candidate output"
        ),
        "frozen_dir": str(frozen_dir),
        "prospective_boundary_session_id": after_session_id,
        "prospective_boundary_started_at": _iso(boundary_time),
        "collection_closure": collection_closure,
        "policy": (
            {
                "path": str(policy_path),
                "sha256": _sha256_text(policy_path),
                "capture_contract": capture_contract,
            }
            if policy_path is not None
            else None
        ),
        "batch_size": batch_size,
        "explicit_session_id": explicit_session_id,
        "explicit_upgrade_session_id": explicit_upgrade_session_id,
        "positive_only": positive_only,
        "summary": {
            "recoverable_unspent_selection_count": len(recoverable),
            "blocking_recovery_selection_count": len(blocking_recoverable),
            "deferred_recovery_selection_count": len(deferred_recovery_selections),
            "positive_search_pending_selection_count": len(positive_search_pending),
            "partial_review_pending_selection_count": len(partial_review_pending),
            "partial_review_pending_session_count": len(
                {
                    session_id
                    for row in partial_review_pending
                    for session_id in row.get("session_ids") or []
                }
            ),
            "positive_search_pending_session_count": len(
                {
                    session_id
                    for row in positive_search_pending
                    for session_id in row.get("session_ids") or []
                }
            ),
            "later_preserved_unselected_session_count": len(later_rows),
            "selected_session_count": (
                1 if upgrade_selection is not None else len(selected)
            ),
            "deferred_session_count": max(0, len(later_rows) - len(selected)),
            "selected_strict_negative_capable_pre_review_count": sum(
                bool(row["strict_negative_capable_pre_review"]) for row in selected
            ),
        },
        "recovery_selection": effective_recovery_selection,
        "deferred_recovery_selections": deferred_recovery_selections,
        "upgrade_selection": upgrade_selection,
        "positive_search_pending_selections": positive_search_pending,
        "partial_review_pending_selections": partial_review_pending,
        "selected_disposition": selected_disposition,
        "selected_session_ids": (
            [explicit_upgrade_session_id]
            if upgrade_selection is not None
            else [str(row["session_id"]) for row in selected]
        ),
        "selected_sessions": (
            [upgrade_selection] if upgrade_selection is not None else selected
        ),
    }
    if capture_contract is not None:
        payload["summary"]["selected_capture_contract_compliant_count"] = sum(
            bool((row.get("capture_contract") or {}).get("compliant")) for row in selected
        )
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def recording_discovery_plan(
    inbox_payload: Mapping[str, Any],
    frozen_dir: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """List completed ordinary recordings not yet bound by frozen media JSON.

    This is the planning half of low-rate/ordinary positive discovery. It
    consumes only marker-only ``recording-inbox`` output plus immutable frozen
    JSON. Validation-audit sessions are excluded because they belong to the
    independent audit lane. No recorder media or candidate output is opened.
    """

    if str(inbox_payload.get("mode") or "") != "recording-inbox":
        raise RuntimeError("recording discovery plan requires marker-only recording-inbox JSON")
    sessions = inbox_payload.get("sessions")
    if not isinstance(sessions, list):
        raise RuntimeError("recording-inbox JSON is missing sessions")

    invalid = [
        str(row.get("session_id") or "")
        for row in sessions
        if isinstance(row, Mapping) and bool(row.get("provenance_invalid"))
    ]
    if invalid:
        raise RuntimeError(
            "recording-inbox contains invalid completion provenance: " + ", ".join(sorted(invalid))
        )

    status = audit_status(frozen_dir)
    status_summary = status["summary"]
    if int(status_summary.get("unreadable_artifact_count") or 0):
        raise RuntimeError("cannot plan ordinary recording discovery while frozen artifacts are unreadable")
    historical_chain_error_count = int(status_summary.get("chain_error_count") or 0)

    covered: set[str] = set()
    for path in sorted(frozen_dir.glob("*.json")):
        payload = _read_json(path)
        if not isinstance(payload, Mapping):
            continue
        selected_media = payload.get("selected_media")
        if not isinstance(selected_media, list):
            continue
        for row in selected_media:
            if isinstance(row, Mapping) and str(row.get("session_id") or ""):
                covered.add(str(row["session_id"]))

    ordinary_complete: list[dict[str, Any]] = []
    for row in sessions:
        if not isinstance(row, Mapping):
            continue
        if "validation_audit" not in row:
            raise RuntimeError("recording-inbox session is missing validation_audit classification")
        session_id = str(row.get("session_id") or "")
        if not session_id or not bool(row.get("complete_for_fetch")) or bool(row.get("validation_audit")):
            continue
        ordinary_complete.append(
            {
                "session_id": session_id,
                "started_at": row.get("started_at"),
            }
        )

    new_sessions = [row for row in ordinary_complete if row["session_id"] not in covered]
    payload = {
        "schema_version": 1,
        "purpose": "candidate-blind plan for ordinary completed recording positive discovery",
        "input_contract": (
            "marker-only recording-inbox JSON + frozen repository JSON only; no media, manifest, "
            "samples, trigger metadata, tracks, identities, or passage output"
        ),
        "frozen_dir": str(frozen_dir),
        "summary": {
            "remote_complete_ordinary_session_count": len(ordinary_complete),
            "covered_complete_ordinary_session_count": sum(
                row["session_id"] in covered for row in ordinary_complete
            ),
            "new_session_count": len(new_sessions),
            "historical_chain_error_count": historical_chain_error_count,
            "historical_chain_errors_block_discovery": False,
        },
        "new_session_ids": [row["session_id"] for row in new_sessions],
        "new_sessions": new_sessions,
    }
    if output_path is not None:
        _write_json(output_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    census = sub.add_parser("media-census")
    census.add_argument("--recording-root", type=Path, required=True)
    census.add_argument("--output", type=Path)
    census.add_argument("--minimum-fps", type=float, default=15.0)
    census.add_argument(
        "--audit-only",
        action="store_true",
        help="inspect only sessions carrying the independent validation-audit marker",
    )
    census.add_argument("--start")
    census.add_argument("--finish")

    media_freeze = sub.add_parser("freeze-media-selection")
    media_freeze.add_argument("--recording-root", type=Path, required=True)
    media_freeze.add_argument("--output", type=Path, required=True)
    media_freeze.add_argument("--seed", required=True)
    media_freeze.add_argument("--start")
    media_freeze.add_argument("--finish")
    media_freeze.add_argument("--minimum-fps", type=float, default=15.0)
    media_freeze.add_argument("--session-count", type=int, default=24)
    media_freeze.add_argument(
        "--session-id",
        action="append",
        default=[],
        help="select this exact candidate-blind recorder session; repeat for multiple sessions",
    )
    media_freeze.add_argument(
        "--audit-only",
        action="store_true",
        help="select only independently scheduled sessions carrying validation_audit.marker",
    )
    media_freeze.add_argument(
        "--preservation-only",
        action="store_true",
        help="hash-bind explicit audit sessions for safe retention without adding them to the review/scoring queue",
    )
    media_freeze.add_argument(
        "--acquisition-qualification-only",
        action="store_true",
        help="hash-bind an explicit timing-disqualified audit for candidate-blind acquisition-fault disposition",
    )
    media_freeze.add_argument(
        "--positive-discovery-allowed",
        action="store_true",
        help="for an acquisition-qualification selection, also permit visible positive-only truth; never permits absence",
    )

    freeze = sub.add_parser("freeze-selection")
    freeze.add_argument("--recording-root", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--seed", required=True)
    freeze.add_argument("--start")
    freeze.add_argument("--finish")
    freeze.add_argument("--window-minutes", type=int, default=15)
    freeze.add_argument("--windows-per-stratum", type=int, default=2)
    freeze.add_argument("--minimum-coverage-fraction", type=float, default=0.95)
    freeze.add_argument("--high-cadence-minimum-fps", type=float, default=15.0)
    freeze.add_argument("--high-cadence-sessions-per-stratum", type=int, default=24)
    freeze.add_argument("--allow-no-high-cadence", action="store_true")

    review = sub.add_parser("review")
    review.add_argument("--selection", type=Path, required=True)
    review.add_argument("--media", type=Path, required=True)
    review.add_argument("--output-dir", type=Path, required=True)
    review.add_argument("--sample-interval-seconds", type=float, default=0.25)

    exhaustive = sub.add_parser("exhaustive-review")
    exhaustive.add_argument("--selection", type=Path, required=True)
    exhaustive.add_argument("--media", type=Path, required=True)
    exhaustive.add_argument("--output-dir", type=Path, required=True)
    exhaustive.add_argument("--segment-id", action="append", default=[])
    exhaustive.add_argument("--every-frame", action="store_true")
    exhaustive.add_argument("--interval-seconds", type=float, default=0.25)
    exhaustive.add_argument("--tiles-per-page", type=int, default=60)
    exhaustive.add_argument("--columns", type=int, default=5)
    exhaustive.add_argument(
        "--compact-source",
        action="store_true",
        help=(
            "store contiguous exact-source review units instead of rendered JPEG contact sheets; "
            "the frozen selection hashes remain the source-integrity binding"
        ),
    )
    exhaustive.add_argument(
        "--playback-companion",
        action="store_true",
        help="also render a non-authoritative candidate-blind synchronized A/B playback video",
    )
    exhaustive.add_argument(
        "--published-output-dir",
        type=Path,
        help="record page paths under this final directory while rendering bytes to --output-dir",
    )

    verify_exhaustive = sub.add_parser(
        "verify-exhaustive-review",
        help="verify that a legacy page ledger or compact exact-source index covers every selected saved frame",
    )
    verify_exhaustive.add_argument("--selection", type=Path, required=True)
    verify_exhaustive.add_argument("--review-index", type=Path, required=True)
    verify_exhaustive.add_argument(
        "--media",
        type=Path,
        help="frozen media root; required for compact exact-source evidence so current source hashes can be re-verified",
    )

    review_assist = sub.add_parser(
        "review-assist",
        help="rank exhaustive review units using non-authoritative person-model and motion cues",
    )
    review_assist.add_argument("--selection", type=Path, required=True)
    review_assist.add_argument("--review-index", type=Path, required=True)
    review_assist.add_argument("--media", type=Path, required=True)
    review_assist.add_argument("--output", type=Path, required=True)
    review_assist.add_argument("--model", type=Path, required=True)
    review_assist.add_argument("--detector-stride", type=int, default=15)
    review_assist.add_argument("--detector-confidence", type=float, default=0.03)
    review_assist.add_argument("--person-review-confidence", type=float, default=0.15)
    review_assist.add_argument("--motion-review-threshold", type=float, default=0.04)
    review_assist.add_argument("--motion-disagreement-threshold", type=float, default=0.08)
    review_assist.add_argument("--detector-imgsz", type=int, default=640)
    review_assist.add_argument("--device")

    positive_mine = sub.add_parser(
        "positive-mine",
        help="mine short candidate-blind doorway motion/pose windows for fast positive review",
    )
    positive_mine.add_argument("--selection", type=Path, required=True)
    positive_mine.add_argument("--media", type=Path, required=True)
    positive_mine.add_argument("--output-dir", type=Path, required=True)
    positive_mine.add_argument("--session-id", action="append", default=[])
    positive_mine.add_argument("--sample-stride", type=int, default=3)
    positive_mine.add_argument("--doorway-fraction", type=float, default=0.38)
    positive_mine.add_argument("--minimum-motion", type=float, default=0.12)
    positive_mine.add_argument("--pair-lag-seconds", type=float, default=3.0)
    positive_mine.add_argument("--pose-fallback-model", type=Path)
    positive_mine.add_argument("--pose-review-confidence", type=float, default=0.15)
    positive_mine.add_argument("--pose-scan-rate-hz", type=float, default=2.0)

    positive_scout = sub.add_parser(
        "positive-scout",
        help="scout preserved-unselected validation audits for visible crossing windows without spending them as truth selections",
    )
    positive_scout.add_argument("--preservation", type=Path, required=True)
    positive_scout.add_argument("--media", type=Path, required=True)
    positive_scout.add_argument("--output-dir", type=Path, required=True)
    positive_scout.add_argument("--session-id", action="append", default=[])
    positive_scout.add_argument("--sample-stride", type=int, default=3)
    positive_scout.add_argument("--doorway-fraction", type=float, default=0.38)
    positive_scout.add_argument("--minimum-motion", type=float, default=0.12)
    positive_scout.add_argument("--pair-lag-seconds", type=float, default=3.0)
    positive_scout.add_argument("--pose-fallback-model", type=Path)
    positive_scout.add_argument("--pose-review-confidence", type=float, default=0.15)
    positive_scout.add_argument("--pose-scan-rate-hz", type=float, default=2.0)

    template = sub.add_parser("truth-template")
    template.add_argument("--selection", type=Path, required=True)
    template.add_argument("--output", type=Path, required=True)

    upgrade_template = sub.add_parser(
        "truth-upgrade-template",
        help="prepare exhaustive annotations while carrying prior frozen positive truth forward unchanged",
    )
    upgrade_template.add_argument("--selection", type=Path, required=True)
    upgrade_template.add_argument("--prior-truth", type=Path, action="append", required=True)
    upgrade_template.add_argument("--output", type=Path, required=True)

    exhaustive_annotations = sub.add_parser(
        "prepare-exhaustive-truth-annotations",
        help="prepare completed every-frame truth annotations, optionally carrying prior sampled positives forward",
    )
    exhaustive_annotations.add_argument("--selection", type=Path, required=True)
    exhaustive_annotations.add_argument("--output", type=Path, required=True)
    exhaustive_annotations.add_argument("--session-id", required=True)
    exhaustive_annotations.add_argument("--prior-truth", type=Path, action="append", default=[])
    exhaustive_annotations.add_argument(
        "--crossing",
        nargs=3,
        action="append",
        default=[],
        metavar=("DIRECTION", "START_SECONDS", "END_SECONDS"),
        help="new crossing found during exhaustive review; repeat as needed",
    )
    exhaustive_annotations.add_argument(
        "--review-bookmarks",
        type=Path,
        help="hash-bound disposable crossing bookmarks recorded by the exhaustive exact-source player",
    )
    exhaustive_annotations.add_argument(
        "--review-index",
        type=Path,
        help="required with --review-bookmarks so bookmark binding can be verified",
    )
    exhaustive_annotations.add_argument("--review-note", default="reviewed every saved synchronized camera pair")
    exhaustive_annotations.add_argument("--confirm-reviewed-every-frame", action="store_true")

    freeze_truth_parser = sub.add_parser("freeze-truth")
    freeze_truth_parser.add_argument("--selection", type=Path, required=True)
    freeze_truth_parser.add_argument("--annotations", type=Path, required=True)
    freeze_truth_parser.add_argument("--output", type=Path, required=True)

    freeze_positive = sub.add_parser(
        "freeze-confirmed-positive-truth",
        help="freeze one or more explicitly confirmed camera-only crossings as sampled positive truth",
    )
    freeze_positive.add_argument("--selection", type=Path, required=True)
    freeze_positive.add_argument("--annotations", type=Path, required=True)
    freeze_positive.add_argument("--output", type=Path, required=True)
    freeze_positive.add_argument("--session-id", required=True)
    freeze_positive.add_argument(
        "--crossing",
        nargs=3,
        action="append",
        metavar=("DIRECTION", "START_SECONDS", "END_SECONDS"),
        required=True,
        help="confirmed clip-relative crossing; repeat for multiple crossings in the same audit",
    )
    freeze_positive.add_argument("--review-note", default="candidate-blind visible physical crossing confirmed")
    freeze_positive.add_argument(
        "--review-evidence",
        type=Path,
        help=(
            "candidate-blind positive-mine index that prioritized this sampled review; "
            "must be bound to the same selection and cannot establish absence"
        ),
    )
    freeze_positive.add_argument("--confirm-visible-crossing", action="store_true")

    freeze_reviewed = sub.add_parser(
        "freeze-reviewed-truth",
        help="freeze annotated truth bound to a verified every-saved-frame review",
    )
    freeze_reviewed.add_argument("--selection", type=Path, required=True)
    freeze_reviewed.add_argument("--review-index", type=Path, required=True)
    freeze_reviewed.add_argument("--media", type=Path)
    freeze_reviewed.add_argument("--annotations", type=Path, required=True)
    freeze_reviewed.add_argument("--output", type=Path, required=True)
    freeze_reviewed.add_argument(
        "--prior-truth",
        type=Path,
        action="append",
        default=[],
        help="prior sampled positive truth that an exhaustive upgrade must preserve unchanged",
    )
    freeze_reviewed.add_argument(
        "--segment-id",
        action="append",
        help="freeze only this explicitly reviewed segment; repeat for a verified subset of a larger review packet",
    )
    freeze_reviewed.add_argument(
        "--confirm-reviewed-every-frame",
        action="store_true",
        help="explicitly attest that every saved synchronized A/B pair was actually reviewed",
    )

    freeze_negative = sub.add_parser(
        "freeze-negative-truth",
        help="freeze zero-crossing truth from a verified every-frame audit review",
    )
    freeze_negative.add_argument("--selection", type=Path, required=True)
    freeze_negative.add_argument("--review-index", type=Path, required=True)
    freeze_negative.add_argument("--media", type=Path)
    freeze_negative.add_argument("--annotations", type=Path, required=True)
    freeze_negative.add_argument("--output", type=Path, required=True)
    freeze_negative.add_argument(
        "--segment-id",
        action="append",
        help="freeze zero-crossing truth only for this explicitly reviewed segment; repeat for a subset",
    )
    freeze_negative.add_argument(
        "--confirm-no-crossings",
        action="store_true",
        help="explicitly attest that the every-saved-frame review contains no physical crossings",
    )
    freeze_negative.add_argument(
        "--review-note",
        default="Reviewed every synchronized saved A/B frame; no visible physical crossing.",
    )

    freeze_fault = sub.add_parser(
        "freeze-audit-fault",
        help="freeze a candidate-blind all-session acquisition fault when saved cameras cannot support absence",
    )
    freeze_fault.add_argument("--selection", type=Path, required=True)
    freeze_fault.add_argument("--media", type=Path)
    freeze_fault.add_argument(
        "--review-index",
        type=Path,
        help="verified every-frame review index; omit for candidate-blind timing or frozen capture-contract acquisition qualification",
    )
    freeze_fault.add_argument(
        "--prospective-policy",
        type=Path,
        help="frozen prospective policy used to qualify completed-media duration when no review index is supplied",
    )
    freeze_fault.add_argument("--output", type=Path, required=True)

    freeze_missing_media = sub.add_parser(
        "freeze-missing-audit-media-fault",
        help="freeze a completed audit with absent/empty required safe media from candidate-blind inbox inventory",
    )
    freeze_missing_media.add_argument("--inbox", type=Path, required=True)
    freeze_missing_media.add_argument("--session-id", action="append", required=True)
    freeze_missing_media.add_argument("--output", type=Path, required=True)

    visual_qualification = sub.add_parser(
        "qualify-audit-visual",
        help="scan every saved frame candidate-blind and freeze an acquisition fault only when all selected audit media are visually unobservable",
    )
    visual_qualification.add_argument("--selection", type=Path, required=True)
    visual_qualification.add_argument("--media", type=Path, required=True)
    visual_qualification.add_argument("--output", type=Path, required=True)

    visual_scan = sub.add_parser(
        "scan-audit-visual",
        help="scan every saved frame candidate-blind for negative-capable camera observability without freezing any disposition",
    )
    visual_scan.add_argument("--selection", type=Path, required=True)
    visual_scan.add_argument("--media", type=Path, required=True)

    positive_search = sub.add_parser(
        "positive-search",
        help="render a full-rate synchronized candidate-blind playback for positive discovery from a negative-unscorable audit",
    )
    positive_search.add_argument("--selection", type=Path, required=True)
    positive_search.add_argument("--media", type=Path, required=True)
    positive_search.add_argument("--output-dir", type=Path, required=True)
    positive_search.add_argument("--agent-pages", action="store_true")
    positive_search.add_argument("--tiles-per-page", type=int, default=30)
    positive_search.add_argument("--columns", type=int, default=3)

    salvage_selection = sub.add_parser(
        "freeze-positive-salvage-selection",
        help="derive an append-only positive-only selection from a frozen timing/visual acquisition fault",
    )
    salvage_selection.add_argument("--source-selection", type=Path, required=True)
    salvage_selection.add_argument("--acquisition-fault", type=Path, required=True)
    salvage_selection.add_argument("--output", type=Path, required=True)

    positive_search_fault = sub.add_parser(
        "freeze-positive-search-fault",
        help="after explicit candidate-blind positive review, close negative-incapable audit media with no visible crossing as an acquisition fault",
    )
    positive_search_fault.add_argument("--selection", type=Path, required=True)
    positive_search_fault.add_argument("--positive-search-index", type=Path, required=True)
    positive_search_fault.add_argument("--media", type=Path, required=True)
    positive_search_fault.add_argument("--output", type=Path, required=True)
    positive_search_fault.add_argument(
        "--confirm-no-visible-crossing",
        action="store_true",
        help="explicitly attest that the candidate-blind positive-search playback was reviewed and no visible physical crossing was found",
    )
    positive_search_fault.add_argument(
        "--visible-positive-truth",
        type=Path,
        help="positive truth artifact containing every visible crossing found during the full candidate-blind positive-search playback",
    )
    positive_search_fault.add_argument(
        "--confirm-all-visible-crossings-frozen",
        action="store_true",
        help="explicitly attest that the full positive-search playback was reviewed and every visible crossing was frozen in --visible-positive-truth",
    )

    score = sub.add_parser("score-live")
    score.add_argument("--selection", type=Path, required=True)
    score.add_argument("--truth", type=Path, required=True)
    score.add_argument("--media", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)

    audit_status_parser = sub.add_parser(
        "audit-status",
        help="derive untouched/truth-frozen/scored audit state from frozen JSON artifacts",
    )
    audit_status_parser.add_argument("--frozen-dir", type=Path, required=True)
    audit_status_parser.add_argument("--output", type=Path)

    prospective_status_parser = sub.add_parser(
        "prospective-audit-status",
        help="derive scored and pending evidence strictly after one frozen prospective audit boundary",
    )
    prospective_status_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_status_parser.add_argument("--policy", type=Path, required=True)
    prospective_status_parser.add_argument("--output", type=Path)

    prospective_idle_cleanup_parser = sub.add_parser(
        "prospective-idle-cleanup-plan",
        help="return the earliest unresolved pre-target audit whose exhaustive resolution cannot become wasted cutoff work",
    )
    prospective_idle_cleanup_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_idle_cleanup_parser.add_argument("--policy", type=Path, required=True)
    prospective_idle_cleanup_parser.add_argument("--output", type=Path)

    prospective_close_plan_parser = sub.add_parser(
        "prospective-close-plan",
        help="candidate-blind preflight for closing a cohort at its first frozen truth target",
    )
    prospective_close_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_close_plan_parser.add_argument("--policy", type=Path, required=True)
    prospective_close_plan_parser.add_argument("--output", type=Path)

    prospective_supersession_plan_parser = sub.add_parser(
        "prospective-supersession-plan",
        help="candidate-blind preflight for superseding an acquisition policy before its truth target",
    )
    prospective_supersession_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_supersession_plan_parser.add_argument("--policy", type=Path, required=True)
    prospective_supersession_plan_parser.add_argument("--output", type=Path)

    prospective_runtime_retirement_plan_parser = sub.add_parser(
        "prospective-runtime-retirement-plan",
        help="candidate-blind preflight for retiring a cohort after its live runtime contract changed",
    )
    prospective_runtime_retirement_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_runtime_retirement_plan_parser.add_argument("--policy", type=Path, required=True)
    prospective_runtime_retirement_plan_parser.add_argument("--inbox", type=Path, required=True)
    prospective_runtime_retirement_plan_parser.add_argument("--output", type=Path)

    successor_rejection_parser = sub.add_parser(
        "freeze-successor-production-rejection",
        help="freeze a fail-closed successor production rejection without opening candidate output",
    )
    successor_rejection_parser.add_argument("--frozen-dir", type=Path, required=True)
    successor_rejection_parser.add_argument("--policy", type=Path, required=True)
    successor_rejection_parser.add_argument("--candidate-plan", type=Path, required=True)
    successor_rejection_parser.add_argument("--correction", type=Path, required=True)
    successor_rejection_parser.add_argument("--config", type=Path, required=True)
    successor_rejection_parser.add_argument("--output", type=Path, required=True)

    prospective_acceptance_parser = sub.add_parser(
        "prospective-acceptance-status",
        help="aggregate the frozen prospective pilot score and hash-bound wrong-person review gate",
    )
    prospective_acceptance_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_acceptance_parser.add_argument("--policy", type=Path, required=True)
    prospective_acceptance_parser.add_argument("--linkage-review", type=Path)
    prospective_acceptance_parser.add_argument("--output", type=Path)
    prospective_acceptance_parser.add_argument(
        "--compact",
        "-Compact",
        action="store_true",
        help="emit only decision-relevant gate counts, checks, metrics, and next action",
    )

    prospective_score_plan_parser = sub.add_parser(
        "prospective-score-plan",
        help="plan the guarded one-time score transaction for the closed prospective cohort",
    )
    prospective_score_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_score_plan_parser.add_argument("--policy", type=Path, required=True)
    prospective_score_plan_parser.add_argument("--output", type=Path)

    prospective_linkage_packet_parser = sub.add_parser(
        "prepare-prospective-linkage-review",
        help="render synchronized post-score A/B evidence for explicit actor-linkage review",
    )
    prospective_linkage_packet_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_linkage_packet_parser.add_argument("--policy", type=Path, required=True)
    prospective_linkage_packet_parser.add_argument("--media", type=Path, required=True)
    prospective_linkage_packet_parser.add_argument("--output-dir", type=Path, required=True)
    prospective_linkage_packet_parser.add_argument("--context-seconds", type=float, default=1.5)

    prospective_linkage_parser = sub.add_parser(
        "freeze-prospective-linkage-review",
        help="freeze an explicit same-person/wrong-person decision for every scored event",
    )
    prospective_linkage_parser.add_argument("--frozen-dir", type=Path, required=True)
    prospective_linkage_parser.add_argument("--policy", type=Path, required=True)
    prospective_linkage_parser.add_argument("--output", type=Path, required=True)
    prospective_linkage_parser.add_argument(
        "--same-person-event-key", action="append", default=[]
    )
    prospective_linkage_parser.add_argument(
        "--wrong-person-event-key", action="append", default=[]
    )
    prospective_linkage_parser.add_argument(
        "--confirm-reviewed-all-events", action="store_true"
    )

    closure_parser = sub.add_parser(
        "freeze-prospective-collection-closure",
        help="freeze the last audit admitted before intentionally pausing a prospective cohort",
    )
    closure_parser.add_argument("--policy", type=Path, required=True)
    closure_parser.add_argument("--preservation", type=Path)
    closure_parser.add_argument("--last-session-id", required=True)
    closure_parser.add_argument("--output", type=Path, required=True)
    closure_parser.add_argument("--empty-cohort", action="store_true")
    closure_parser.add_argument(
        "--qualification-ineligible",
        action="store_true",
        help="close the cohort as a terminal boundary that must not be scored under the original policy",
    )
    closure_parser.add_argument(
        "--qualification-ineligibility-reason",
        help="required explanation when --qualification-ineligible is used",
    )
    closure_parser.add_argument(
        "--reason",
        default="review_backlog_and_storage_capacity",
    )

    successor_policy_parser = sub.add_parser(
        "freeze-successor-prospective-policy",
        help="freeze a successor V32 acquisition policy at a paused recorder/opportunity boundary",
    )
    successor_policy_parser.add_argument("--predecessor-policy", type=Path, required=True)
    successor_policy_parser.add_argument("--predecessor-closure", type=Path, required=True)
    successor_policy_parser.add_argument("--opportunity-snapshot", type=Path, required=True)
    successor_policy_parser.add_argument("--collector-implementation", type=Path, required=True)
    successor_policy_parser.add_argument("--policy-id", required=True)
    successor_policy_parser.add_argument("--duration-seconds", type=float, required=True)
    successor_policy_parser.add_argument("--interval-seconds", type=float, required=True)
    successor_policy_parser.add_argument("--jitter-seconds", type=float, required=True)
    successor_policy_parser.add_argument("--output-width", type=int, required=True)
    successor_policy_parser.add_argument("--output-height", type=int, required=True)
    successor_policy_parser.add_argument("--local-utc-offset-minutes", type=int)
    successor_policy_parser.add_argument(
        "--iso-weekday",
        type=int,
        action="append",
        default=[],
        help="ISO weekday 1=Mon..7=Sun; repeat to freeze a future local-clock population",
    )
    successor_policy_parser.add_argument(
        "--local-time-window",
        action="append",
        default=[],
        help="same-day HH:MM-HH:MM local window; repeat as needed",
    )
    successor_policy_parser.add_argument("--output", type=Path, required=True)

    anonymous_policy_parser = sub.add_parser(
        "freeze-anonymous-pilot-prospective-policy",
        help="freeze the current anonymous track-sequence pilot at a paused candidate-blind boundary",
    )
    anonymous_policy_parser.add_argument("--predecessor-closure", type=Path, required=True)
    anonymous_policy_parser.add_argument("--opportunity-snapshot", type=Path, required=True)
    anonymous_policy_parser.add_argument("--runtime-snapshot", type=Path, required=True)
    anonymous_policy_parser.add_argument("--config", type=Path, required=True)
    anonymous_policy_parser.add_argument("--policy-id", required=True)
    anonymous_policy_parser.add_argument("--duration-seconds", type=float, required=True)
    anonymous_policy_parser.add_argument("--interval-seconds", type=float, required=True)
    anonymous_policy_parser.add_argument("--jitter-seconds", type=float, required=True)
    anonymous_policy_parser.add_argument("--output-width", type=int, required=True)
    anonymous_policy_parser.add_argument("--output-height", type=int, required=True)
    anonymous_policy_parser.add_argument(
        "--minimum-recovery-gap-seconds", type=float, default=30.0
    )
    anonymous_policy_parser.add_argument(
        "--minimum-reviewed-truth-crossings", type=int, default=30
    )
    anonymous_policy_parser.add_argument("--minimum-recall", type=float, default=0.90)
    anonymous_policy_parser.add_argument(
        "--minimum-recall-wilson-lower95", type=float, default=0.80
    )
    anonymous_policy_parser.add_argument("--minimum-precision", type=float, default=0.90)
    anonymous_policy_parser.add_argument("--local-utc-offset-minutes", type=int)
    anonymous_policy_parser.add_argument("--iso-weekday", type=int, action="append", default=[])
    anonymous_policy_parser.add_argument(
        "--local-time-window", action="append", default=[]
    )
    anonymous_policy_parser.add_argument("--output", type=Path, required=True)

    salvage_plan_parser = sub.add_parser(
        "positive-salvage-plan",
        help="list unresolved negative-incapable prospective audits that can still supply visible positive truth",
    )
    salvage_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    salvage_plan_parser.add_argument("--policy", type=Path, required=True)
    salvage_plan_parser.add_argument("--limit", type=int, default=1)
    salvage_plan_parser.add_argument("--output", type=Path)

    capacity_parser = sub.add_parser(
        "audit-policy-capacity",
        help="estimate audit duty cycle, storage, and exhaustive-review volume",
    )
    capacity_parser.add_argument("--duration-seconds", type=float, required=True)
    capacity_parser.add_argument("--interval-seconds", type=float, required=True)
    capacity_parser.add_argument("--jitter-seconds", type=float, required=True)
    capacity_parser.add_argument("--fps", type=float, default=15.0)
    capacity_parser.add_argument("--tiles-per-page", type=int, default=100)
    capacity_parser.add_argument(
        "--media-mib-per-minute",
        type=float,
        help="explicit observed high-rate media rate; if omitted, derive it from recent frozen audit preservation",
    )
    capacity_parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "frozen",
        help="frozen evidence directory used when media rate is not supplied explicitly",
    )
    capacity_parser.add_argument("--recent-storage-limit", type=int, default=12)

    storage_observation_parser = sub.add_parser(
        "audit-storage-observation",
        help="measure current validation-audit media rate from recent frozen preservation artifacts",
    )
    storage_observation_parser.add_argument("--frozen-dir", type=Path, required=True)
    storage_observation_parser.add_argument("--recent-limit", type=int, default=12)
    storage_observation_parser.add_argument("--output", type=Path)

    schedule_projection_parser = sub.add_parser(
        "audit-schedule-projection",
        help="project the next in-scope zero-jitter audit deadline from privacy-safe recorder status",
    )
    schedule_projection_parser.add_argument("--observed-at-utc", required=True)
    schedule_projection_parser.add_argument("--next-deadline-seconds", type=float, required=True)
    schedule_projection_parser.add_argument("--interval-seconds", type=float, required=True)
    schedule_projection_parser.add_argument("--duration-seconds", type=float, required=True)
    schedule_projection_parser.add_argument("--jitter-seconds", type=float, required=True)
    schedule_projection_parser.add_argument("--local-utc-offset-minutes", type=int, required=True)
    schedule_projection_parser.add_argument("--iso-weekday", type=int, action="append", default=[])
    schedule_projection_parser.add_argument("--local-time-window", action="append", default=[])

    recall_target_parser = sub.add_parser(
        "recall-evidence-target",
        help="plan the minimum all-detected independent-positive denominator for a requested recall Wilson lower95 bound",
    )
    recall_target_parser.add_argument("--lower95", type=float, required=True)

    opportunity_status_parser = sub.add_parser(
        "audit-opportunity-status",
        help="verify the privacy-safe all-clock audit opportunity ledger and input-qualified recording subset",
    )
    opportunity_status_parser.add_argument("--snapshot", type=Path, required=True)
    opportunity_status_parser.add_argument("--policy", type=Path)
    opportunity_status_parser.add_argument("--output", type=Path)

    review_progress_parser = sub.add_parser(
        "review-progress",
        help="maintain a disposable resume checklist for exhaustive review units",
    )
    review_progress_parser.add_argument("--review-index", type=Path, required=True)
    review_progress_parser.add_argument("--progress", type=Path, required=True)
    review_progress_parser.add_argument("--mark", action="append", default=[])
    review_progress_parser.add_argument(
        "--mark-segment",
        action="append",
        default=[],
        help="mark every authoritative review page in a reviewed segment in the disposable resume checklist",
    )

    review_player_parser = sub.add_parser(
        "review-player",
        help="review original frozen A/B frames sequentially and checkpoint only fully displayed review units",
    )
    review_player_parser.add_argument("--selection", type=Path, required=True)
    review_player_parser.add_argument("--review-index", type=Path, required=True)
    review_player_parser.add_argument("--media", type=Path, required=True)
    review_player_parser.add_argument("--progress", type=Path, required=True)
    review_player_parser.add_argument("--segment-id")
    review_player_parser.add_argument("--display-scale", type=float, default=1.5)
    review_player_parser.add_argument("--plan-only", action="store_true")

    positive_review_player_parser = sub.add_parser(
        "positive-review-player",
        help="play exact frozen A/B pixels only for candidate-blind positive-review windows",
    )
    positive_review_player_parser.add_argument("--selection", type=Path, required=True)
    positive_review_player_parser.add_argument("--positive-review-index", type=Path, required=True)
    positive_review_player_parser.add_argument("--media", type=Path, required=True)
    positive_review_player_parser.add_argument("--session-id")
    positive_review_player_parser.add_argument("--include-attention-review", action="store_true")
    positive_review_player_parser.add_argument("--display-scale", type=float, default=1.5)
    positive_review_player_parser.add_argument("--plan-only", action="store_true")
    positive_review_player_parser.add_argument(
        "--mark-reviewed",
        action="append",
        default=[],
        help=(
            "record explicit agent visual review of one scout/attention window without opening the GUI; "
            "navigation progress only, never crossing absence or truth"
        ),
    )

    review_bundles_parser = sub.add_parser(
        "review-bundles",
        help="tile hash-verified exhaustive-review pages into non-authoritative reviewer convenience sheets",
    )
    review_bundles_parser.add_argument("--review-index", type=Path, required=True)
    review_bundles_parser.add_argument("--output-dir", type=Path, required=True)
    review_bundles_parser.add_argument("--pages-per-bundle", type=int, default=4)
    review_bundles_parser.add_argument("--columns", type=int, default=2)
    review_bundles_parser.add_argument(
        "--include-page-id",
        action="append",
        default=[],
        help="bundle only these authoritative review page IDs; contiguous runs stay separate",
    )

    preservation_plan_parser = sub.add_parser(
        "audit-preservation-plan",
        help="compare marker-only audit inbox JSON with frozen artifacts and list unpreserved completed audits",
    )
    preservation_plan_parser.add_argument("--inbox", type=Path, required=True)
    preservation_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    preservation_plan_parser.add_argument("--output", type=Path)

    review_plan_parser = sub.add_parser(
        "audit-review-plan",
        help="list the next preserved independent audits after a prospective session boundary, in chronological order",
    )
    review_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    review_plan_parser.add_argument("--after-session-id")
    review_plan_parser.add_argument("--policy", type=Path)
    review_plan_parser.add_argument("--batch-size", type=int, default=4)
    review_plan_parser.add_argument("--session-id")
    review_plan_parser.add_argument("--upgrade-session-id")
    review_plan_parser.add_argument(
        "--positive-only",
        action="store_true",
        help=(
            "prepare one explicit scout-promoted positive review while deferring "
            "earlier exhaustive-review debt; final cutoff cleanup remains chronological"
        ),
    )
    review_plan_parser.add_argument("--output", type=Path)

    recording_plan_parser = sub.add_parser(
        "recording-discovery-plan",
        help="compare marker-only recording inbox JSON with frozen artifacts and list unbound ordinary sessions",
    )
    recording_plan_parser.add_argument("--inbox", type=Path, required=True)
    recording_plan_parser.add_argument("--frozen-dir", type=Path, required=True)
    recording_plan_parser.add_argument("--output", type=Path)

    event_review = sub.add_parser("event-review")
    event_review.add_argument("--score", type=Path, required=True)
    event_review.add_argument("--media", type=Path, required=True)
    event_review.add_argument("--output-dir", type=Path, required=True)
    event_review.add_argument("--context-seconds", type=float, default=0.8)
    event_review.add_argument("--tiles-per-page", type=int, default=20)
    event_review.add_argument("--columns", type=int, default=4)
    event_review.add_argument("--include-matches", action="store_true")

    args = parser.parse_args()
    # This module is a machine-readable CLI. Third-party libraries occasionally
    # print informational warnings to stdout, which used to corrupt the JSON
    # consumed by the PowerShell orchestration. Keep command chatter on stderr
    # and reserve the original stdout handle for the single JSON document.
    machine_stdout = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        if args.command == "media-census":
            result = media_census(
                args.recording_root,
                minimum_fps=args.minimum_fps,
                start=_parse_bound(args.start),
                finish=_parse_bound(args.finish),
                output_path=args.output,
                audit_only=args.audit_only,
            )
        elif args.command == "freeze-media-selection":
            result = freeze_media_selection(
                recording_root=args.recording_root,
                output_path=args.output,
                seed=args.seed,
                start=_parse_bound(args.start),
                finish=_parse_bound(args.finish),
                minimum_fps=args.minimum_fps,
                session_count=args.session_count,
                audit_only=args.audit_only,
                session_ids=args.session_id,
                preservation_only=args.preservation_only,
                acquisition_qualification_only=args.acquisition_qualification_only,
                positive_discovery_allowed=args.positive_discovery_allowed,
            )
        elif args.command == "freeze-selection":
            result = freeze_selection(
                recording_root=args.recording_root,
                output_path=args.output,
                seed=args.seed,
                start=_parse_bound(args.start),
                finish=_parse_bound(args.finish),
                window_minutes=args.window_minutes,
                windows_per_stratum=args.windows_per_stratum,
                minimum_coverage_fraction=args.minimum_coverage_fraction,
                high_cadence_minimum_fps=args.high_cadence_minimum_fps,
                high_cadence_sessions_per_stratum=args.high_cadence_sessions_per_stratum,
                allow_no_high_cadence=args.allow_no_high_cadence,
            )
        elif args.command == "review":
            result = run_review(args.selection, args.media, args.output_dir, args.sample_interval_seconds)
        elif args.command == "exhaustive-review":
            result = build_exhaustive_review(
                args.selection,
                args.media,
                args.output_dir,
                segment_ids=args.segment_id,
                every_frame=args.every_frame,
                interval_seconds=args.interval_seconds,
                tiles_per_page=args.tiles_per_page,
                columns=args.columns,
                published_output_dir=args.published_output_dir,
                playback_companion=args.playback_companion,
                compact_source=args.compact_source,
            )
        elif args.command == "verify-exhaustive-review":
            result = _verify_exhaustive_review_evidence(
                args.selection,
                args.review_index,
                media_root=args.media,
            )
        elif args.command == "review-assist":
            result = build_review_assist(
                args.selection,
                args.review_index,
                args.media,
                args.output,
                model_path=args.model,
                detector_stride=args.detector_stride,
                detector_confidence=args.detector_confidence,
                person_review_confidence=args.person_review_confidence,
                motion_review_threshold=args.motion_review_threshold,
                motion_disagreement_threshold=args.motion_disagreement_threshold,
                detector_imgsz=args.detector_imgsz,
                device=args.device,
            )
        elif args.command == "positive-mine":
            result = build_positive_mine(
                args.selection,
                args.media,
                args.output_dir,
                session_ids=args.session_id,
                sample_stride=args.sample_stride,
                doorway_fraction=args.doorway_fraction,
                minimum_motion=args.minimum_motion,
                pair_lag_seconds=args.pair_lag_seconds,
                pose_fallback_model=args.pose_fallback_model,
                pose_review_confidence=args.pose_review_confidence,
                pose_scan_rate_hz=args.pose_scan_rate_hz,
            )
        elif args.command == "positive-scout":
            result = build_positive_mine(
                args.preservation,
                args.media,
                args.output_dir,
                session_ids=args.session_id,
                sample_stride=args.sample_stride,
                doorway_fraction=args.doorway_fraction,
                minimum_motion=args.minimum_motion,
                pair_lag_seconds=args.pair_lag_seconds,
                pose_fallback_model=args.pose_fallback_model,
                pose_review_confidence=args.pose_review_confidence,
                pose_scan_rate_hz=args.pose_scan_rate_hz,
                allow_preservation_scout=True,
            )
        elif args.command == "truth-template":
            result = build_truth_template(args.selection, args.output)
        elif args.command == "truth-upgrade-template":
            result = build_truth_upgrade_template(
                args.selection,
                args.prior_truth,
                args.output,
            )
        elif args.command == "prepare-exhaustive-truth-annotations":
            result = prepare_exhaustive_truth_annotations(
                args.selection,
                args.output,
                session_id=args.session_id,
                crossings=[
                    (str(row[0]), float(row[1]), float(row[2]))
                    for row in args.crossing
                ],
                review_bookmarks_path=args.review_bookmarks,
                review_index_path=args.review_index,
                prior_truth_paths=args.prior_truth,
                confirm_reviewed_every_frame=args.confirm_reviewed_every_frame,
                review_note=args.review_note,
            )
        elif args.command == "freeze-truth":
            result = freeze_truth(args.selection, args.annotations, args.output)
        elif args.command == "freeze-confirmed-positive-truth":
            result = freeze_confirmed_positive_truth(
                args.selection,
                args.annotations,
                args.output,
                session_id=args.session_id,
                crossings=[
                    (str(row[0]), float(row[1]), float(row[2]))
                    for row in args.crossing
                ],
                confirm_visible_crossing=args.confirm_visible_crossing,
                review_note=args.review_note,
                review_evidence_path=args.review_evidence,
            )
        elif args.command == "freeze-reviewed-truth":
            result = freeze_reviewed_truth(
                args.selection,
                args.review_index,
                args.annotations,
                args.output,
                media_root=args.media,
                confirm_reviewed_every_frame=args.confirm_reviewed_every_frame,
                segment_ids=args.segment_id,
                prior_truth_paths=args.prior_truth,
            )
        elif args.command == "freeze-negative-truth":
            result = freeze_negative_truth(
                args.selection,
                args.review_index,
                args.annotations,
                args.output,
                media_root=args.media,
                confirm_no_crossings=args.confirm_no_crossings,
                review_note=args.review_note,
                segment_ids=args.segment_id,
            )
        elif args.command == "freeze-audit-fault":
            result = freeze_audit_acquisition_fault(
                args.selection,
                args.review_index,
                args.output,
                prospective_policy_path=args.prospective_policy,
                media_root=args.media,
            )
        elif args.command == "freeze-missing-audit-media-fault":
            result = freeze_missing_audit_media_fault(
                args.inbox,
                args.session_id,
                args.output,
            )
        elif args.command == "qualify-audit-visual":
            result = qualify_audit_visual_acquisition(
                args.selection,
                args.media,
                args.output,
            )
        elif args.command == "scan-audit-visual":
            result = scan_audit_visual_observability(args.selection, args.media)
        elif args.command == "positive-search":
            result = build_positive_search_packet(
                args.selection,
                args.media,
                args.output_dir,
                render_agent_pages=args.agent_pages,
                tiles_per_page=args.tiles_per_page,
                columns=args.columns,
            )
        elif args.command == "freeze-positive-salvage-selection":
            result = freeze_positive_salvage_selection(
                args.source_selection,
                args.acquisition_fault,
                args.output,
            )
        elif args.command == "freeze-positive-search-fault":
            result = freeze_positive_search_acquisition_fault(
                args.selection,
                args.positive_search_index,
                args.media,
                args.output,
                confirm_no_visible_crossing=args.confirm_no_visible_crossing,
                visible_positive_truth_path=args.visible_positive_truth,
                confirm_all_visible_crossings_frozen=args.confirm_all_visible_crossings_frozen,
            )
        elif args.command == "score-live":
            result = score_live(args.selection, args.truth, args.media, args.output)
        elif args.command == "audit-status":
            result = audit_status(args.frozen_dir, args.output)
        elif args.command == "prospective-audit-status":
            result = prospective_audit_status(args.frozen_dir, args.policy, args.output)
        elif args.command == "prospective-idle-cleanup-plan":
            result = prospective_idle_cleanup_plan(args.frozen_dir, args.policy, args.output)
        elif args.command == "prospective-close-plan":
            result = prospective_close_plan(args.frozen_dir, args.policy, args.output)
        elif args.command == "prospective-supersession-plan":
            result = prospective_supersession_plan(args.frozen_dir, args.policy, args.output)
        elif args.command == "prospective-runtime-retirement-plan":
            result = prospective_runtime_retirement_plan(
                args.frozen_dir,
                args.policy,
                _read_json(args.inbox),
                args.output,
            )
        elif args.command == "freeze-successor-production-rejection":
            result = freeze_successor_production_rejection(
                args.frozen_dir,
                args.policy,
                args.candidate_plan,
                args.correction,
                args.config,
                args.output,
            )
        elif args.command == "prospective-acceptance-status":
            result = prospective_acceptance_status(
                args.frozen_dir,
                args.policy,
                linkage_review_path=args.linkage_review,
                output_path=args.output,
                compact=args.compact,
            )
        elif args.command == "prospective-score-plan":
            result = prospective_score_plan(
                args.frozen_dir,
                args.policy,
                output_path=args.output,
            )
        elif args.command == "prepare-prospective-linkage-review":
            result = build_prospective_linkage_review_packet(
                args.frozen_dir,
                args.policy,
                args.media,
                args.output_dir,
                context_seconds=args.context_seconds,
            )
        elif args.command == "freeze-prospective-linkage-review":
            result = freeze_prospective_linkage_review(
                args.frozen_dir,
                args.policy,
                args.output,
                same_person_event_keys=args.same_person_event_key,
                wrong_person_event_keys=args.wrong_person_event_key,
                confirm_reviewed_all_events=args.confirm_reviewed_all_events,
            )
        elif args.command == "freeze-prospective-collection-closure":
            result = freeze_prospective_collection_closure(
                args.policy,
                args.preservation,
                args.last_session_id,
                args.output,
                reason=args.reason,
                empty_cohort=args.empty_cohort,
                qualification_eligible=not args.qualification_ineligible,
                qualification_ineligibility_reason=args.qualification_ineligibility_reason,
            )
        elif args.command == "freeze-successor-prospective-policy":
            result = freeze_successor_prospective_policy(
                args.predecessor_policy,
                args.predecessor_closure,
                args.opportunity_snapshot,
                args.collector_implementation,
                args.output,
                policy_id=args.policy_id,
                duration_seconds=args.duration_seconds,
                interval_seconds=args.interval_seconds,
                jitter_seconds=args.jitter_seconds,
                output_width=args.output_width,
                output_height=args.output_height,
                minimum_recovery_gap_seconds=args.minimum_recovery_gap_seconds,
                local_utc_offset_minutes=args.local_utc_offset_minutes,
                iso_weekdays=args.iso_weekday,
                local_time_windows=args.local_time_window,
            )
        elif args.command == "freeze-anonymous-pilot-prospective-policy":
            result = freeze_anonymous_pilot_prospective_policy(
                args.predecessor_closure,
                args.opportunity_snapshot,
                args.runtime_snapshot,
                args.config,
                args.output,
                policy_id=args.policy_id,
                duration_seconds=args.duration_seconds,
                interval_seconds=args.interval_seconds,
                jitter_seconds=args.jitter_seconds,
                output_width=args.output_width,
                output_height=args.output_height,
                minimum_reviewed_truth_crossings=args.minimum_reviewed_truth_crossings,
                minimum_recall=args.minimum_recall,
                minimum_recall_wilson_lower95=args.minimum_recall_wilson_lower95,
                minimum_precision=args.minimum_precision,
                local_utc_offset_minutes=args.local_utc_offset_minutes,
                iso_weekdays=args.iso_weekday,
                local_time_windows=args.local_time_window,
            )
        elif args.command == "positive-salvage-plan":
            result = positive_salvage_plan(
                args.frozen_dir,
                args.policy,
                limit=args.limit,
                output_path=args.output,
            )
        elif args.command == "audit-policy-capacity":
            media_rate_basis = "explicit"
            media_rate = args.media_mib_per_minute
            storage_observation = None
            if media_rate is None:
                storage_observation = audit_storage_observation(
                    args.frozen_dir,
                    recent_limit=args.recent_storage_limit,
                )
                media_rate = storage_observation["observation"]["observed_mib_per_high_rate_minute"]
                media_rate_basis = "recent_frozen_validation_audit_preservation"
            result = audit_policy_capacity(
                duration_seconds=args.duration_seconds,
                interval_seconds=args.interval_seconds,
                jitter_seconds=args.jitter_seconds,
                fps=args.fps,
                tiles_per_page=args.tiles_per_page,
                media_mib_per_minute=media_rate,
                media_rate_basis=media_rate_basis,
            )
            if storage_observation is not None:
                result["storage_estimate"]["observation"] = storage_observation
        elif args.command == "audit-storage-observation":
            result = audit_storage_observation(
                args.frozen_dir,
                recent_limit=args.recent_limit,
                output_path=args.output,
            )
        elif args.command == "audit-schedule-projection":
            result = audit_schedule_projection(
                observed_at_utc=args.observed_at_utc,
                next_deadline_seconds=args.next_deadline_seconds,
                interval_seconds=args.interval_seconds,
                duration_seconds=args.duration_seconds,
                jitter_seconds=args.jitter_seconds,
                local_utc_offset_minutes=args.local_utc_offset_minutes,
                iso_weekdays=args.iso_weekday,
                local_time_windows=args.local_time_window,
            )
        elif args.command == "recall-evidence-target":
            result = recall_evidence_target(args.lower95)
        elif args.command == "audit-opportunity-status":
            result = audit_opportunity_status(
                args.snapshot,
                policy_path=args.policy,
                output_path=args.output,
            )
        elif args.command == "review-progress":
            result = review_progress(
                args.review_index,
                args.progress,
                args.mark,
                args.mark_segment,
            )
        elif args.command == "review-player":
            result = run_review_player(
                args.selection,
                args.review_index,
                args.media,
                args.progress,
                segment_id=args.segment_id,
                display_scale=args.display_scale,
                plan_only=args.plan_only,
            )
        elif args.command == "positive-review-player":
            result = run_positive_review_player(
                args.selection,
                args.positive_review_index,
                args.media,
                session_id=args.session_id,
                include_attention_review=args.include_attention_review,
                display_scale=args.display_scale,
                plan_only=args.plan_only,
                mark_reviewed=args.mark_reviewed,
            )
        elif args.command == "review-bundles":
            result = build_review_bundles(
                args.review_index,
                args.output_dir,
                pages_per_bundle=args.pages_per_bundle,
                columns=args.columns,
                include_page_ids=args.include_page_id,
            )
        elif args.command == "audit-preservation-plan":
            inbox_payload = _read_json(args.inbox)
            if not isinstance(inbox_payload, Mapping):
                raise RuntimeError("audit-inbox JSON root must be an object")
            result = audit_preservation_plan(inbox_payload, args.frozen_dir, args.output)
        elif args.command == "audit-review-plan":
            result = audit_review_plan(
                args.frozen_dir,
                after_session_id=args.after_session_id,
                policy_path=args.policy,
                batch_size=args.batch_size,
                session_id=args.session_id,
                upgrade_session_id=args.upgrade_session_id,
                positive_only=args.positive_only,
                output_path=args.output,
            )
        elif args.command == "recording-discovery-plan":
            inbox_payload = _read_json(args.inbox)
            if not isinstance(inbox_payload, Mapping):
                raise RuntimeError("recording-inbox JSON root must be an object")
            result = recording_discovery_plan(inbox_payload, args.frozen_dir, args.output)
        else:
            result = build_event_review(
                args.score,
                args.media,
                args.output_dir,
                context_seconds=args.context_seconds,
                tiles_per_page=args.tiles_per_page,
                columns=args.columns,
                include_matches=args.include_matches,
            )
    print(json.dumps(result, indent=2), file=machine_stdout)


if __name__ == "__main__":
    main()
