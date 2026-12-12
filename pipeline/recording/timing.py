from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence


TIMING_INDEX_VERSION = 1
TIMING_INDEX_FILENAME = "timing.jsonl"
WALL_CLOCK_STEP_THRESHOLD_MS = 250.0
MAX_AUDIT_SOURCE_GAP_MS = 500.0


def sample_capture_ns(sample: Mapping[str, Any], *, legacy_fallback: bool = True) -> float | None:
    """Pair time is the later camera capture, not the buffered writer's clock."""
    captured = []
    for slot in ("A", "B"):
        camera = sample.get(slot)
        if isinstance(camera, Mapping):
            value = _number(camera.get("captured_at_ns"))
            if value is not None and math.isfinite(value):
                captured.append(value)
    if captured:
        return max(captured)
    return _number(sample.get("recorded_at_monotonic_ns")) if legacy_fallback else None


def measured_source_cadence(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Measure distinct frames on the shared capture clock, including stale tails.

    Lookback can write eight seconds of frames in under a second. Writer time
    is still checked for integrity, but is a rate clock only for legacy rows
    without a paired source timestamp.
    """
    def valid_clock(values: list[Any]) -> bool:
        return (
            len(values) >= 2
            and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) for value in values)
            and all(left < right for left, right in zip(values, values[1:]))
        )

    result: dict[str, Any] = {"basis": "distinct_frame_keys_per_recorder_elapsed_time", "cameras": {}}
    clock = [row.get("recorded_monotonic_offset_ms") for row in rows]
    if not valid_clock(clock):
        return {**result, "verified": False, "reason": "missing_or_nonmonotonic_recorder_clock"}
    if any("pair_source_offset_ms" in row for row in rows):
        result["basis"] = "distinct_frame_keys_per_pair_source_elapsed_time"
        clock = [row.get("pair_source_offset_ms") for row in rows]
        if not valid_clock(clock):
            return {**result, "verified": False, "reason": "missing_or_nonmonotonic_pair_clock"}
    elapsed_ms = float(clock[-1]) - float(clock[0])
    for side in ("A", "B"):
        samples: list[tuple[float, str]] = []
        for row in rows:
            cameras = row.get("cameras")
            camera = cameras.get(side) if isinstance(cameras, Mapping) else None
            offset = camera.get("source_offset_ms") if isinstance(camera, Mapping) else None
            key = camera.get("frame_key") if isinstance(camera, Mapping) else None
            if (
                not isinstance(offset, (int, float)) or isinstance(offset, bool)
                or not math.isfinite(offset) or not isinstance(key, str) or not key
            ):
                samples = []
                break
            samples.append((float(offset), key))
        distinct = [samples[0]] if samples else []
        seen = {samples[0][1]} if samples else set()
        last_unique_index = 0
        valid = bool(samples)
        for sample_index, (offset, key) in enumerate(samples[1:], start=1):
            if offset < distinct[-1][0]:
                valid = False
                break
            if key == distinct[-1][1]:
                if offset != distinct[-1][0]:
                    valid = False
                    break
                continue
            if key in seen or offset <= distinct[-1][0]:
                valid = False
                break
            seen.add(key)
            distinct.append((offset, key))
            last_unique_index = sample_index
        gaps = [b[0] - a[0] for a, b in zip(distinct, distinct[1:])]
        trailing_gap_ms = float(clock[-1]) - float(clock[last_unique_index]) if valid else None
        result["cameras"][side] = {
            # Preserve full precision across the 10 FPS qualification boundary.
            "measured_fps": 1000.0 * (len(distinct) - 1) / elapsed_ms if valid else None,
            "distinct_source_frames": len(distinct) if valid else None,
            "repeated_samples": len(samples) - len(distinct) if valid else None,
            "max_source_gap_ms": max([*gaps, trailing_gap_ms]) if gaps and valid else None,
            "trailing_source_gap_ms": trailing_gap_ms,
            "verified": valid,
        }
    result["elapsed_seconds"] = round(elapsed_ms / 1000.0, 6)
    result["verified"] = all(camera["verified"] for camera in result["cameras"].values())
    return result


def audit_source_gap_eligible(cadence: Mapping[str, Any]) -> bool:
    """Require each source camera to have no unreviewable half-second dropout."""
    cameras = cadence.get("cameras")
    if not isinstance(cameras, Mapping):
        return False
    for side in ("A", "B"):
        camera = cameras.get(side)
        if not isinstance(camera, Mapping) or camera.get("verified") is not True:
            return False
        gap = camera.get("max_source_gap_ms")
        if (
            isinstance(gap, bool) or not isinstance(gap, (int, float))
            or not math.isfinite(gap) or gap <= 0 or gap > MAX_AUDIT_SOURCE_GAP_MS
        ):
            return False
    return True


def measured_camera_rates(cadence: object) -> dict[str, float] | None:
    """Return measured rates only for a complete, verified pair of cameras."""
    if not isinstance(cadence, Mapping) or cadence.get("verified") is not True:
        return None
    cameras = cadence.get("cameras")
    if not isinstance(cameras, Mapping):
        return None
    rates = {}
    for side in ("A", "B"):
        camera = cameras.get(side)
        if not isinstance(camera, Mapping) or camera.get("verified") is not True:
            return None
        rate = camera.get("measured_fps")
        if (
            isinstance(rate, bool) or not isinstance(rate, (int, float))
            or not math.isfinite(rate) or rate < 0
        ):
            return None
        rates[side] = float(rate)
    return rates


def verified_audit_source_fps(capture: Mapping[str, Any]) -> float | None:
    """Return the slower measured camera rate only for complete audit provenance."""
    digest = capture.get("timing_index_sha256")
    if (
        capture.get("marker_present") is not True
        or capture.get("manifest_declared") is not True
        or not isinstance(digest, str) or len(digest) != 64
        or any(char not in "0123456789abcdefABCDEF" for char in digest)
    ):
        return None
    cadence = capture.get("source_cadence")
    rates = measured_camera_rates(cadence)
    if not rates or not audit_source_gap_eligible(cadence):
        return None
    minimum = min(rates.values())
    return minimum if minimum > 0 else None


@dataclass(frozen=True, slots=True)
class TimingSelection:
    video_index: int
    sample_index: int
    at_seconds: float
    encoded_at_seconds: float
    camera_at_seconds: float | None
    pair_skew_ms: float | None
    timing_quality: str


def read_boot_id() -> str | None:
    """Return the Linux boot identifier when the runtime exposes one."""

    path = Path("/proc/sys/kernel/random/boot_id")
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def capture_clock_anchor() -> dict[str, Any]:
    """Capture one wall/monotonic mapping without exposing ns as JSON numbers.

    Nanosecond values are strings so a future JavaScript consumer cannot lose
    precision by parsing them as IEEE-754 Numbers. Public/UI timing stays in
    relative millisecond/second values.
    """

    wall_ns = time.time_ns()
    monotonic_ns = time.monotonic_ns()
    synchronized_marker = Path("/run/systemd/timesync/synchronized")
    ntp_synchronized: bool | None = None
    if Path("/run/systemd").exists():
        ntp_synchronized = synchronized_marker.exists()
    timezone_name: str | None = None
    try:
        timezone_name = Path("/etc/timezone").read_text(encoding="utf-8").strip() or None
    except OSError:
        pass
    return {
        "version": TIMING_INDEX_VERSION,
        "wall_time": _iso_from_unix_ns(wall_ns),
        "wall_unix_ns": str(wall_ns),
        "monotonic_ns": str(monotonic_ns),
        "boot_id": read_boot_id(),
        "ntp_synchronized": ntp_synchronized,
        "timezone": timezone_name,
    }


def timing_row(
    *,
    sample_index: int,
    video_index: int,
    fps: float,
    anchor: Mapping[str, Any],
    recorded_wall_ns: int,
    recorded_monotonic_ns: int,
    camera_a: Any,
    camera_b: Any,
) -> dict[str, Any]:
    anchor_monotonic_ns = _integer(anchor.get("monotonic_ns"))
    anchor_wall_ns = _integer(anchor.get("wall_unix_ns"))
    if anchor_monotonic_ns is None or anchor_wall_ns is None:
        raise ValueError("recording timing anchor is incomplete")

    recorded_offset_ms = (int(recorded_monotonic_ns) - anchor_monotonic_ns) / 1_000_000.0
    observed_wall_offset_ms = (int(recorded_wall_ns) - anchor_wall_ns) / 1_000_000.0
    wall_clock_error_ms = observed_wall_offset_ms - recorded_offset_ms

    cameras: dict[str, dict[str, Any]] = {}
    engine_run_ids: set[str] = set()
    dispatch_ids: set[str] = set()
    for item in (camera_a, camera_b):
        slot = str(item.slot_id).upper()
        source_offset_ms = (int(item.captured_at_ns) - anchor_monotonic_ns) / 1_000_000.0
        published_offset_ms = (int(item.published_at_ns) - anchor_monotonic_ns) / 1_000_000.0
        metadata = item.metadata if isinstance(getattr(item, "metadata", None), Mapping) else {}
        engine_run_id = str(metadata.get("engine_run_id") or "").strip()
        dispatch_id = str(metadata.get("dispatch_id") or "").strip()
        frame_key = str(metadata.get("frame_key") or "").strip()
        if engine_run_id:
            engine_run_ids.add(engine_run_id)
        if dispatch_id:
            dispatch_ids.add(dispatch_id)
        cameras[slot] = {
            "source_offset_ms": _round_ms(source_offset_ms),
            "published_offset_ms": _round_ms(published_offset_ms),
            "frame_key": frame_key or None,
        }

    source_offsets = [camera["source_offset_ms"] for camera in cameras.values()]
    pair_source_offset_ms = max(source_offsets) if source_offsets else recorded_offset_ms
    pair_skew_ms = (
        abs(cameras["A"]["source_offset_ms"] - cameras["B"]["source_offset_ms"])
        if "A" in cameras and "B" in cameras
        else None
    )
    engine_run_id = next(iter(engine_run_ids)) if len(engine_run_ids) == 1 else None
    dispatch_id = next(iter(dispatch_ids)) if len(dispatch_ids) == 1 else None
    pairing_quality = (
        "engine_dispatch"
        if engine_run_id is not None and dispatch_id is not None
        else "legacy_latest"
    )
    return {
        "sample_index": int(sample_index),
        "video_index": int(video_index),
        "encoded_at_seconds": round(video_index / fps, 6) if fps > 0.0 else 0.0,
        "pair_source_offset_ms": _round_ms(pair_source_offset_ms),
        "pair_skew_ms": None if pair_skew_ms is None else _round_ms(pair_skew_ms),
        "engine_run_id": engine_run_id,
        "dispatch_id": dispatch_id,
        "pairing_quality": pairing_quality,
        "recorded_monotonic_offset_ms": _round_ms(recorded_offset_ms),
        "observed_wall_offset_ms": _round_ms(observed_wall_offset_ms),
        "wall_clock_error_ms": _round_ms(wall_clock_error_ms),
        "cameras": cameras,
    }


def build_timing_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    anchor: Mapping[str, Any],
    fps: float,
) -> dict[str, Any]:
    """Summarize actual saved coverage from source times, not recorder lifetime."""

    usable = [row for row in rows if _number(row.get("pair_source_offset_ms")) is not None]
    expected_hold = 1.0 / fps if fps > 0.0 else 0.0
    if not usable:
        return {
            "version": TIMING_INDEX_VERSION,
            "index_file": TIMING_INDEX_FILENAME,
            "quality": "source_indexed",
            "coverage_started_at": None,
            "coverage_duration_seconds": 0.0,
            "coverage_intervals": [],
            "coverage_gaps": [],
            "expected_hold_seconds": round(expected_hold, 6),
            "sample_count": 0,
            "wall_clock_adjusted": False,
            "max_wall_clock_error_ms": 0.0,
        }

    pair_offsets = [float(row["pair_source_offset_ms"]) for row in usable]
    first_offset_ms = pair_offsets[0]
    local_times = [(value - first_offset_ms) / 1000.0 for value in pair_offsets]
    merge_limit = max(expected_hold * 1.5, expected_hold + 0.05) if expected_hold > 0.0 else 0.05

    intervals: list[tuple[float, float]] = []
    gaps: list[dict[str, float | str]] = []
    current_start = max(0.0, local_times[0])
    current_end = current_start + expected_hold
    previous = local_times[0]
    for current in local_times[1:]:
        delta = current - previous
        if delta < 0.0:
            intervals.append((current_start, current_end))
            gap_start = current_end
            next_start = max(gap_start, current)
            gaps.append(
                {
                    "start_seconds": round(gap_start, 6),
                    "end_seconds": round(next_start, 6),
                    "duration_seconds": round(max(0.0, next_start - gap_start), 6),
                    "reason": "source_clock_discontinuity",
                }
            )
            current_start = max(0.0, current)
            current_end = current_start + expected_hold
        elif expected_hold <= 0.0 or delta <= merge_limit:
            current_end = max(current_end, current + expected_hold)
        else:
            intervals.append((current_start, current_end))
            gaps.append(
                {
                    "start_seconds": round(current_end, 6),
                    "end_seconds": round(current, 6),
                    "duration_seconds": round(max(0.0, current - current_end), 6),
                    "reason": "missing_samples",
                }
            )
            current_start = current
            current_end = current + expected_hold
        previous = current
    intervals.append((current_start, current_end))

    wall_errors = [abs(float(value)) for value in (
        _number(row.get("wall_clock_error_ms")) for row in usable
    ) if value is not None]
    max_wall_error = max(wall_errors, default=0.0)
    adjusted = max_wall_error >= WALL_CLOCK_STEP_THRESHOLD_MS
    pairing_qualities = {
        str(row.get("pairing_quality") or "legacy_latest") for row in usable
    }
    coverage_duration = max(0.0, intervals[-1][1])
    anchor_wall_ns = _integer(anchor.get("wall_unix_ns"))
    first_wall_error_ms = _number(usable[0].get("wall_clock_error_ms")) or 0.0
    coverage_started_at = (
        _iso_from_unix_ns(
            anchor_wall_ns
            + int(round((first_offset_ms + first_wall_error_ms) * 1_000_000.0))
        )
        if anchor_wall_ns is not None
        else None
    )
    return {
        "version": TIMING_INDEX_VERSION,
        "index_file": TIMING_INDEX_FILENAME,
        "quality": "source_indexed",
        "coverage_started_at": coverage_started_at,
        "coverage_duration_seconds": round(coverage_duration, 6),
        "coverage_intervals": [
            {
                "start_seconds": round(start, 6),
                "end_seconds": round(end, 6),
            }
            for start, end in intervals
        ],
        "coverage_gaps": gaps,
        "expected_hold_seconds": round(expected_hold, 6),
        "sample_count": len(usable),
        "pairing_quality": (
            next(iter(pairing_qualities)) if len(pairing_qualities) == 1 else "mixed"
        ),
        "first_sample_index": int(usable[0].get("sample_index", 0)),
        "last_sample_index": int(usable[-1].get("sample_index", len(usable) - 1)),
        "wall_mapping_source": "first_saved_sample",
        "wall_clock_adjusted": adjusted,
        "max_wall_clock_error_ms": round(max_wall_error, 3),
    }


def load_timing_rows(session_dir: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    timing = manifest.get("timing")
    timing = timing if isinstance(timing, Mapping) else {}
    name = str(timing.get("index_file") or "").strip()
    if not name or Path(name).name != name:
        return []
    path = Path(session_dir) / name
    if not path.is_file():
        return []
    output: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, TypeError):
                    continue
                if isinstance(row, dict):
                    output.append(row)
    except (OSError, UnicodeDecodeError):
        return []
    return output


class TimingIndex:
    """Keep parsed rows and build sample-time lookup once per recording."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = rows
        self._sample_times: dict[int, float | None] = {}
        first = _number(rows[0].get("pair_source_offset_ms")) if rows else None
        if first is None:
            return
        for row in rows:
            sample_index = _integer(row.get("sample_index"))
            if sample_index is None or sample_index in self._sample_times:
                continue
            current = _number(row.get("pair_source_offset_ms"))
            # The first row for a sample owns its time, even if it is missing.
            self._sample_times[sample_index] = (
                None if current is None else max(0.0, (current - first) / 1000.0)
            )

    @classmethod
    def load(cls, session_dir: Path, manifest: Mapping[str, Any]) -> TimingIndex:
        return cls(load_timing_rows(session_dir, manifest))

    def sample_time_seconds(self, sample_index: int) -> float | None:
        return self._sample_times.get(int(sample_index))

    def select(
        self,
        *,
        requested_at_seconds: float,
        slot: str,
        frame_count: int | None = None,
    ) -> TimingSelection | None:
        """Select the closest saved source observation for a public timeline time."""

        if not self.rows:
            return None
        first = _number(self.rows[0].get("pair_source_offset_ms"))
        if first is None:
            return None
        requested = max(0.0, float(requested_at_seconds))
        candidates: list[tuple[float, int, Mapping[str, Any], float]] = []
        for order, row in enumerate(self.rows):
            pair_offset = _number(row.get("pair_source_offset_ms"))
            if pair_offset is None:
                continue
            local = (pair_offset - first) / 1000.0
            video_index = _integer(row.get("video_index"))
            if video_index is None:
                video_index = order
            if frame_count is not None and frame_count > 0 and video_index >= frame_count:
                continue
            candidates.append((abs(local - requested), order, row, local))
        if not candidates:
            return None
        _, order, selected, local = min(candidates, key=lambda item: (item[0], item[1]))
        video_index = _integer(selected.get("video_index"))
        sample_index = _integer(selected.get("sample_index"))
        if video_index is None:
            video_index = order
        if sample_index is None:
            sample_index = order
        camera_local: float | None = None
        cameras = selected.get("cameras")
        cameras = cameras if isinstance(cameras, Mapping) else {}
        camera = cameras.get(str(slot).upper())
        camera = camera if isinstance(camera, Mapping) else {}
        camera_offset = _number(camera.get("source_offset_ms"))
        if camera_offset is not None:
            camera_local = (camera_offset - first) / 1000.0
        return TimingSelection(
            video_index=max(0, video_index),
            sample_index=max(0, sample_index),
            at_seconds=max(0.0, local),
            encoded_at_seconds=max(0.0, _number(selected.get("encoded_at_seconds")) or 0.0),
            camera_at_seconds=None if camera_local is None else camera_local,
            pair_skew_ms=_number(selected.get("pair_skew_ms")),
            timing_quality="source_indexed",
        )


def _iso_from_unix_ns(value: int) -> str:
    return datetime.fromtimestamp(value / 1_000_000_000.0, tz=timezone.utc).isoformat(
        timespec="milliseconds"
    )


def _round_ms(value: float) -> float:
    return round(float(value), 3)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def _integer(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
