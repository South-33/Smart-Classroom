from __future__ import annotations

"""Freeze candidate-blind chronological windows from automatic recordings.

Before human truth is frozen this tool reads only recording timing/cadence
fields plus media presence and byte sizes. It does not read recorder metadata,
passage output, tracks, identities, or trigger reasons.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


CAMBODIA = timezone(timedelta(hours=7))
MEDIA_NAMES = ("camera_a.mp4", "camera_b.mp4", "timing.jsonl")
PRE_TRUTH_MANIFEST_FIELDS = (
    "started_at",
    "finished_at",
    "duration_seconds",
    "target_fps",
    "paired_samples",
)
FORBIDDEN_PRE_TRUTH_SOURCES = (
    "manifest metadata, including retention_class and trigger_reasons",
    "linked passage event fields and event grouping",
    "passage status, pending state, events, or candidate outputs",
    "track metadata and identity state",
    "samples.jsonl or detector/tracker/re-ID-derived activity signals",
)


def _parse_time(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include timezone: {text}")
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _integer(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


@dataclass(frozen=True)
class SessionCoverage:
    session_id: str
    started_at: datetime
    finished_at: datetime
    target_fps: float
    paired_samples: int
    media_bytes: int

    @property
    def duration_seconds(self) -> float:
        return max(0.0, (self.finished_at - self.started_at).total_seconds())


@dataclass(frozen=True)
class Window:
    started_at: datetime
    finished_at: datetime
    coverage_seconds: float
    sessions: tuple[SessionCoverage, ...]

    @property
    def duration_seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()

    @property
    def coverage_fraction(self) -> float:
        return self.coverage_seconds / self.duration_seconds


def _safe_manifest_session(session_dir: Path) -> SessionCoverage | None:
    manifest_path = session_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    safe = {field: manifest.get(field) for field in PRE_TRUTH_MANIFEST_FIELDS}

    start = _parse_time(safe["started_at"])
    if start is None:
        return None
    finish = _parse_time(safe["finished_at"])
    if finish is None:
        duration = max(0.0, _number(safe["duration_seconds"]))
        if duration <= 0.0:
            return None
        finish = start + timedelta(seconds=duration)
    if finish <= start:
        return None

    media = [session_dir / name for name in MEDIA_NAMES]
    if not all(path.is_file() and path.stat().st_size > 0 for path in media):
        return None
    return SessionCoverage(
        session_id=session_dir.name,
        started_at=start,
        finished_at=finish,
        target_fps=max(0.0, _number(safe["target_fps"])),
        paired_samples=max(0, _integer(safe["paired_samples"])),
        media_bytes=sum(path.stat().st_size for path in media),
    )


def inventory(recording_root: Path) -> list[SessionCoverage]:
    sessions: list[SessionCoverage] = []
    for manifest_path in recording_root.glob("*/manifest.json"):
        session = _safe_manifest_session(manifest_path.parent)
        if session is not None:
            sessions.append(session)
    sessions.sort(key=lambda item: (item.started_at, item.session_id))
    return sessions


def _merge_intervals(
    intervals: Iterable[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    merged: list[list[datetime]] = []
    for start, finish in sorted(intervals):
        if finish <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, finish])
        else:
            merged[-1][1] = max(merged[-1][1], finish)
    return [(start, finish) for start, finish in merged]


def _coverage_seconds(
    sessions: Sequence[SessionCoverage],
    start: datetime,
    finish: datetime,
) -> tuple[float, tuple[SessionCoverage, ...]]:
    overlapping = tuple(
        item
        for item in sessions
        if item.started_at < finish and item.finished_at > start
    )
    intervals = [
        (max(start, item.started_at), min(finish, item.finished_at))
        for item in overlapping
    ]
    coverage = sum((b - a).total_seconds() for a, b in _merge_intervals(intervals))
    return coverage, overlapping


def _align_local(value: datetime, minutes: int) -> datetime:
    local = value.astimezone(CAMBODIA)
    minute = (local.minute // minutes) * minutes
    return local.replace(minute=minute, second=0, microsecond=0).astimezone(timezone.utc)


def eligible_windows(
    sessions: Sequence[SessionCoverage],
    *,
    window_minutes: int,
    minimum_coverage_fraction: float,
    exclusions: Sequence[tuple[datetime, datetime]] = (),
) -> list[Window]:
    if not sessions:
        return []
    if window_minutes <= 0 or 60 % window_minutes != 0:
        raise ValueError("window_minutes must be a positive divisor of 60")
    if not 0.0 < minimum_coverage_fraction <= 1.0:
        raise ValueError("minimum_coverage_fraction must be in (0, 1]")

    step = timedelta(minutes=window_minutes)
    start = _align_local(sessions[0].started_at, window_minutes)
    stop = sessions[-1].finished_at
    windows: list[Window] = []
    while start + step <= stop:
        finish = start + step
        excluded = any(
            start < block_finish and finish > block_start
            for block_start, block_finish in exclusions
        )
        if not excluded:
            coverage, overlapping = _coverage_seconds(sessions, start, finish)
            if coverage >= step.total_seconds() * minimum_coverage_fraction:
                windows.append(Window(start, finish, coverage, overlapping))
        start = finish
    return windows


def _daypart(value: datetime) -> str:
    hour = value.astimezone(CAMBODIA).hour
    if hour < 6:
        return "overnight"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def _date_bands(windows: Sequence[Window]) -> dict[str, str]:
    dates = sorted(
        {window.started_at.astimezone(CAMBODIA).date().isoformat() for window in windows}
    )
    if not dates:
        return {}
    result: dict[str, str] = {}
    for index, day in enumerate(dates):
        bucket = min(2, (index * 3) // len(dates))
        result[day] = ("early", "middle", "late")[bucket]
    return result


def _rank(seed: str, window: Window) -> str:
    token = f"{seed}|{_iso(window.started_at)}|{_iso(window.finished_at)}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _session_rank(seed: str, session: SessionCoverage) -> str:
    token = f"{seed}|high-cadence|{session.session_id}|{_iso(session.started_at)}"
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _cadence_band(fps: float) -> str:
    if fps < 15.0:
        return "10_to_under_15_fps"
    if fps < 20.0:
        return "15_to_under_20_fps"
    return "20plus_fps"


def select_stratified(
    windows: Sequence[Window],
    *,
    seed: str,
    windows_per_stratum: int,
) -> list[tuple[str, str, Window]]:
    if windows_per_stratum <= 0:
        raise ValueError("windows_per_stratum must be positive")
    bands = _date_bands(windows)
    groups: dict[tuple[str, str], list[Window]] = {}
    for window in windows:
        day = window.started_at.astimezone(CAMBODIA).date().isoformat()
        key = (bands[day], _daypart(window.started_at))
        groups.setdefault(key, []).append(window)

    selected: list[tuple[str, str, Window]] = []
    for (band, daypart), candidates in sorted(groups.items()):
        ordered = sorted(candidates, key=lambda item: (_rank(seed, item), item.started_at))
        for window in ordered[:windows_per_stratum]:
            selected.append((band, daypart, window))
    selected.sort(key=lambda item: item[2].started_at)
    return selected


def select_high_cadence_sessions(
    sessions: Sequence[SessionCoverage],
    *,
    seed: str,
    minimum_fps: float,
    sessions_per_stratum: int,
    exclusions: Sequence[tuple[datetime, datetime]] = (),
) -> list[tuple[str, str, str, SessionCoverage]]:
    if minimum_fps <= 0.0:
        raise ValueError("minimum_fps must be positive")
    if sessions_per_stratum <= 0:
        raise ValueError("sessions_per_stratum must be positive")
    eligible = [
        item
        for item in sessions
        if item.target_fps >= minimum_fps
        and item.duration_seconds > 0.0
        and not any(
            item.started_at < block_finish and item.finished_at > block_start
            for block_start, block_finish in exclusions
        )
    ]
    if not eligible:
        return []
    dates = sorted({item.started_at.astimezone(CAMBODIA).date().isoformat() for item in eligible})
    date_bands: dict[str, str] = {}
    for index, day in enumerate(dates):
        bucket = min(2, (index * 3) // len(dates))
        date_bands[day] = ("early", "middle", "late")[bucket]

    groups: dict[tuple[str, str, str], list[SessionCoverage]] = {}
    for item in eligible:
        day = item.started_at.astimezone(CAMBODIA).date().isoformat()
        key = (date_bands[day], _daypart(item.started_at), _cadence_band(item.target_fps))
        groups.setdefault(key, []).append(item)

    selected: list[tuple[str, str, str, SessionCoverage]] = []
    for (band, daypart, cadence_band), candidates in sorted(groups.items()):
        ordered = sorted(
            candidates,
            key=lambda item: (_session_rank(seed, item), item.started_at, item.session_id),
        )
        for item in ordered[:sessions_per_stratum]:
            selected.append((band, daypart, cadence_band, item))
    selected.sort(key=lambda item: (item[3].started_at, item[3].session_id))
    return selected


def _session_row(item: SessionCoverage, window: Window) -> dict[str, Any]:
    overlap_start = max(item.started_at, window.started_at)
    overlap_finish = min(item.finished_at, window.finished_at)
    return {
        "session_id": item.session_id,
        "started_at": _iso(item.started_at),
        "finished_at": _iso(item.finished_at),
        "target_fps": item.target_fps,
        "paired_samples": item.paired_samples,
        "media_bytes": item.media_bytes,
        "window_overlap_seconds": round(
            max(0.0, (overlap_finish - overlap_start).total_seconds()), 3
        ),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_media_row(recording_root: Path, item: SessionCoverage) -> dict[str, Any]:
    session_dir = recording_root / item.session_id
    files = ("manifest.json", *MEDIA_NAMES)
    return {
        "session_id": item.session_id,
        "files": {
            name: {
                "bytes": (session_dir / name).stat().st_size,
                "sha256": _file_sha256(session_dir / name),
            }
            for name in files
        },
    }


def build_plan(
    *,
    recording_root: Path,
    seed: str,
    window_minutes: int,
    windows_per_stratum: int,
    minimum_coverage_fraction: float,
    high_cadence_minimum_fps: float,
    high_cadence_sessions_per_stratum: int,
    exclusions: Sequence[tuple[datetime, datetime]],
    allow_empty_high_cadence: bool = False,
) -> dict[str, Any]:
    sessions = inventory(recording_root)
    if not sessions:
        raise RuntimeError(f"no complete recording sessions found under {recording_root}")
    windows = eligible_windows(
        sessions,
        window_minutes=window_minutes,
        minimum_coverage_fraction=minimum_coverage_fraction,
        exclusions=exclusions,
    )
    selected = select_stratified(
        windows,
        seed=seed,
        windows_per_stratum=windows_per_stratum,
    )
    if not selected:
        raise RuntimeError("no eligible benchmark windows")
    high_cadence = select_high_cadence_sessions(
        sessions,
        seed=seed,
        minimum_fps=high_cadence_minimum_fps,
        sessions_per_stratum=high_cadence_sessions_per_stratum,
        exclusions=exclusions,
    )
    if not high_cadence and not allow_empty_high_cadence:
        raise RuntimeError("no eligible high-cadence benchmark sessions")
    eligible_high_cadence = [
        item
        for item in sessions
        if item.target_fps >= high_cadence_minimum_fps
        and item.duration_seconds > 0.0
        and not any(
            item.started_at < block_finish and item.finished_at > block_start
            for block_start, block_finish in exclusions
        )
    ]

    selected_sessions: dict[str, SessionCoverage] = {}
    rows: list[dict[str, Any]] = []
    for index, (band, daypart, window) in enumerate(selected, 1):
        for session in window.sessions:
            selected_sessions[session.session_id] = session
        rows.append(
            {
                "window_id": f"W{index:03d}",
                "date_band": band,
                "daypart": daypart,
                "started_at": _iso(window.started_at),
                "finished_at": _iso(window.finished_at),
                "local_started_at": window.started_at.astimezone(CAMBODIA).isoformat(
                    timespec="minutes"
                ),
                "coverage_seconds": round(window.coverage_seconds, 3),
                "coverage_fraction": round(window.coverage_fraction, 6),
                "sessions": [_session_row(item, window) for item in window.sessions],
            }
        )

    high_cadence_rows: list[dict[str, Any]] = []
    for index, (band, daypart, cadence_band, item) in enumerate(high_cadence, 1):
        selected_sessions[item.session_id] = item
        high_cadence_rows.append(
            {
                "session_sample_id": f"H{index:03d}",
                "date_band": band,
                "daypart": daypart,
                "cadence_band": cadence_band,
                "session_id": item.session_id,
                "started_at": _iso(item.started_at),
                "finished_at": _iso(item.finished_at),
                "local_started_at": item.started_at.astimezone(CAMBODIA).isoformat(
                    timespec="minutes"
                ),
                "duration_seconds": round(item.duration_seconds, 3),
                "target_fps": item.target_fps,
                "paired_samples": item.paired_samples,
                "media_bytes": item.media_bytes,
                "pre_truth_provenance": "unknown",
            }
        )

    fps_counts: dict[str, int] = {}
    eligible_fps_counts: dict[str, int] = {}
    media_bytes = 0
    for item in sessions:
        key = str(item.target_fps)
        eligible_fps_counts[key] = eligible_fps_counts.get(key, 0) + 1
    for item in selected_sessions.values():
        key = str(item.target_fps)
        fps_counts[key] = fps_counts.get(key, 0) + 1
        media_bytes += item.media_bytes
    selected_media = [
        _selected_media_row(recording_root, item)
        for item in sorted(
            selected_sessions.values(), key=lambda row: (row.started_at, row.session_id)
        )
    ]

    return {
        "schema_version": 2,
        "purpose": "development-only candidate-blind real archive benchmark selection",
        "selection_policy": {
            "selection_unit": "fixed wall-clock window",
            "selection_basis": (
                "complete media coverage + local calendar stratum + fixed SHA256 rank"
            ),
            "activity_used_for_selection": False,
            "candidate_or_production_passage_output_used_for_selection": False,
            "timezone_for_stratification": "Asia/Phnom_Penh (UTC+07:00)",
            "seed": seed,
            "window_minutes": window_minutes,
            "windows_per_stratum": windows_per_stratum,
            "minimum_coverage_fraction": minimum_coverage_fraction,
            "high_cadence_minimum_fps": high_cadence_minimum_fps,
            "high_cadence_sessions_per_stratum": high_cadence_sessions_per_stratum,
            "pre_truth_manifest_field_allowlist": list(PRE_TRUTH_MANIFEST_FIELDS),
            "forbidden_pre_truth_sources": list(FORBIDDEN_PRE_TRUTH_SOURCES),
            "truth_rule": (
                "Freeze human truth from camera_a.mp4, camera_b.mp4, and timing.jsonl before "
                "inspecting passage output, trigger reasons, track identity, or V30 replay."
            ),
            "post_truth_rule": (
                "After truth freeze, classify recording provenance as candidate-independent high-FPS, "
                "passage-selected/biased, or mixed before making slice-specific claims."
            ),
            "high_cadence_selection_warning": (
                "The high-cadence shard is deliberately enriched by target_fps only. Its recorder provenance "
                "is unknown before truth freeze and it must not be treated as independent recall evidence until "
                "post-truth provenance classification."
            ),
        },
        "source": {
            "recording_root": str(recording_root),
            "eligible_session_count": len(sessions),
            "eligible_session_fps_distribution": dict(
                sorted(eligible_fps_counts.items(), key=lambda item: float(item[0]))
            ),
            "eligible_high_cadence_session_count": len(eligible_high_cadence),
            "eligible_window_count": len(windows),
            "archive_started_at": _iso(sessions[0].started_at),
            "archive_finished_at": _iso(sessions[-1].finished_at),
            "exclusions": [
                {"started_at": _iso(start), "finished_at": _iso(finish)}
                for start, finish in exclusions
            ],
        },
        "summary": {
            "chronological_window_count": len(rows),
            "chronological_wall_clock_hours": round(len(rows) * window_minutes / 60.0, 3),
            "high_cadence_session_count": len(high_cadence_rows),
            "high_cadence_selection_exhaustive": (
                len(high_cadence_rows) == len(eligible_high_cadence)
            ),
            "high_cadence_media_hours": round(
                sum(item[3].duration_seconds for item in high_cadence) / 3600.0,
                3,
            ),
            "unique_session_count": len(selected_sessions),
            "unique_session_media_bytes": media_bytes,
            "unique_session_media_gib": round(media_bytes / (1024**3), 3),
            "selected_session_fps_distribution": dict(
                sorted(fps_counts.items(), key=lambda item: float(item[0]))
            ),
        },
        "shards": {
            "chronological_coverage": {
                "role": "candidate-blind wall-clock coverage; primary negative/false-event pressure",
                "windows": rows,
            },
            "high_cadence_enrichment": {
                "role": (
                    "candidate-blind cadence-enriched review pool; provenance unknown until truth freeze"
                ),
                "sessions": high_cadence_rows,
            },
        },
        "selected_media": selected_media,
    }


def _parse_exclusion(value: str) -> tuple[datetime, datetime]:
    try:
        raw_start, raw_finish = value.split("/", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("exclusion must be START/FINISH") from exc
    start, finish = _parse_time(raw_start), _parse_time(raw_finish)
    if start is None or finish is None or finish <= start:
        raise argparse.ArgumentTypeError(
            "exclusion must contain two ordered timezone-aware timestamps"
        )
    return start, finish


def _sha256(path: Path) -> str:
    return _file_sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="smartcampus-archive-blind-v1")
    parser.add_argument("--window-minutes", type=int, default=15)
    parser.add_argument("--windows-per-stratum", type=int, default=2)
    parser.add_argument("--minimum-coverage-fraction", type=float, default=0.95)
    parser.add_argument("--high-cadence-minimum-fps", type=float, default=10.0)
    parser.add_argument("--high-cadence-sessions-per-stratum", type=int, default=4)
    parser.add_argument("--allow-empty-high-cadence", action="store_true")
    parser.add_argument("--exclude", action="append", type=_parse_exclusion, default=[])
    args = parser.parse_args()

    plan = build_plan(
        recording_root=args.recording_root,
        seed=args.seed,
        window_minutes=args.window_minutes,
        windows_per_stratum=args.windows_per_stratum,
        minimum_coverage_fraction=args.minimum_coverage_fraction,
        high_cadence_minimum_fps=args.high_cadence_minimum_fps,
        high_cadence_sessions_per_stratum=args.high_cadence_sessions_per_stratum,
        exclusions=args.exclude,
        allow_empty_high_cadence=args.allow_empty_high_cadence,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"summary": plan["summary"], "sha256": _sha256(args.output)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
