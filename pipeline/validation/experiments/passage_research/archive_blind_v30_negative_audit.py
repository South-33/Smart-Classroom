from __future__ import annotations

"""Post-truth V30 audit for independently reviewed negative archive windows.

This intentionally handles only the zero-track case. If a reviewed unit contains
any saved person track, a full production-equivalent appearance replay is needed
and this tool fails closed for that unit instead of approximating it.
"""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from smartcampus.passage.logic import HandoffZone
from smartcampus.passage.v30_profile import V30_CANDIDATE_ID
from smartcampus.passage.v30_runtime import V30PassageRuntime


UTC = timezone.utc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timezone-aware datetime required: {value}")
    return parsed.astimezone(UTC)


def _zones(config: dict[str, Any]) -> dict[str, HandoffZone]:
    values = config["passage"]["handoff_zones"]
    result: dict[str, HandoffZone] = {}
    for role in ("inside", "outside"):
        x0, x1, min_y, max_y, min_h = [float(item) for item in values[role]]
        result[role] = HandoffZone(
            x0,
            x1,
            minimum_foot_y=min_y,
            maximum_foot_y=max_y,
            minimum_box_height=min_h,
        )
    return result


def _timing(path: Path) -> dict[int, float]:
    offsets: dict[int, float] = {}
    if not path.is_file():
        return offsets
    with path.open("r", encoding="utf-8") as handle:
        for order, raw in enumerate(handle):
            if not raw.strip():
                continue
            row = json.loads(raw)
            index = int(row.get("sample_index", row.get("video_index", order)))
            if row.get("observed_wall_offset_ms") is not None:
                offsets[index] = float(row["observed_wall_offset_ms"]) / 1000.0
            elif row.get("encoded_at_seconds") is not None:
                offsets[index] = float(row["encoded_at_seconds"])
    return offsets


def _interval_union_seconds(intervals: list[tuple[datetime, datetime]]) -> float:
    if not intervals:
        return 0.0
    merged: list[list[datetime]] = []
    for start, finish in sorted(intervals):
        if finish <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, finish])
        else:
            merged[-1][1] = max(merged[-1][1], finish)
    return sum((finish - start).total_seconds() for start, finish in merged)


def _unit_audit(
    unit: dict[str, Any],
    *,
    metadata_root: Path,
    media_root: Path,
    zones: dict[str, HandoffZone],
) -> dict[str, Any]:
    start = _time(unit["window_start_utc"])
    finish = _time(unit["window_end_utc"])
    runtime = V30PassageRuntime(zones=zones, shadow_only=False, run_id=f"archive-{unit['unit_id']}")
    missing_sessions: list[str] = []
    exact_rows = 0
    unmatched_rows = {"A": 0, "B": 0}
    track_observations = {"A": 0, "B": 0}
    emitted_events = 0
    covered_intervals: list[tuple[datetime, datetime]] = []

    for session_id in unit["session_ids"]:
        metadata = metadata_root / str(session_id)
        manifest_path = metadata / "manifest.json"
        samples_path = metadata / "samples.jsonl"
        if not manifest_path.is_file() or not samples_path.is_file():
            missing_sessions.append(str(session_id))
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        session_start = _time(manifest["started_at"])
        session_finish = _time(manifest["finished_at"])
        overlap = (max(start, session_start), min(finish, session_finish))
        if overlap[1] > overlap[0]:
            covered_intervals.append(overlap)
        fps = float(manifest.get("target_fps") or unit.get("target_fps") or 0.0)
        if fps <= 0.0:
            raise RuntimeError(f"invalid target_fps for {session_id}")
        offsets = _timing(media_root / str(session_id) / "timing.jsonl")
        with samples_path.open("r", encoding="utf-8") as handle:
            for order, raw in enumerate(handle):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                index = int(row.get("sample_index", order))
                wall = session_start + timedelta(seconds=offsets.get(index, index / fps))
                if wall < start or wall >= finish:
                    continue
                observed_slots: set[str] = set()
                row_tracks = 0
                for slot in ("A", "B"):
                    payload = ((row.get("tracks") or {}).get(slot) or {})
                    if bool(payload.get("matched")):
                        observed_slots.add(slot)
                    else:
                        unmatched_rows[slot] += 1
                    count = len(payload.get("tracks") or [])
                    track_observations[slot] += count
                    row_tracks += count
                exact_rows += 1
                if row_tracks:
                    continue
                captured = [
                    int(camera["captured_at_ns"])
                    for slot in ("A", "B")
                    if isinstance((camera := row.get(slot)), dict)
                    and camera.get("captured_at_ns") is not None
                ]
                if not captured:
                    raise RuntimeError(f"saved row has no capture timestamp: {session_id}#{index}")
                emitted_events += len(
                    runtime.observe_cycle(
                        (),
                        timestamp_ms=max(captured) / 1_000_000.0,
                        observed_slots=observed_slots,
                    )
                )

    total_tracks = track_observations["A"] + track_observations["B"]
    status = "zero_track_v30_proved" if exact_rows and total_tracks == 0 and emitted_events == 0 else "requires_full_replay"
    if not exact_rows:
        status = "metadata_unavailable"
    return {
        "unit_id": unit["unit_id"],
        "shard": unit["shard"],
        "status": status,
        "truth_window_seconds": (finish - start).total_seconds(),
        "metadata_backed_seconds": round(_interval_union_seconds(covered_intervals), 3),
        "exact_saved_rows": exact_rows,
        "missing_metadata_sessions": missing_sessions,
        "unmatched_track_rows": unmatched_rows,
        "track_observations": track_observations,
        "v30_emitted_events": emitted_events,
        "v30_snapshot": runtime.snapshot(),
    }


def audit(
    *,
    truth_path: Path,
    metadata_root: Path,
    media_root: Path,
    config_path: Path,
) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    if not bool(truth.get("frozen_before_v30_replay")):
        raise RuntimeError("truth must be frozen before V30 audit")
    if int(truth.get("summary", {}).get("truth_crossings", -1)) != 0:
        raise RuntimeError("negative audit requires a zero-crossing truth artifact")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    zones = _zones(config)
    units = [
        _unit_audit(
            unit,
            metadata_root=metadata_root,
            media_root=media_root,
            zones=zones,
        )
        for unit in truth["units"]
    ]
    proved = [unit for unit in units if unit["status"] == "zero_track_v30_proved"]
    full_replay = [unit for unit in units if unit["status"] == "requires_full_replay"]
    unavailable = [unit for unit in units if unit["status"] == "metadata_unavailable"]
    return {
        "schema_version": 1,
        "audit_id": "archive_blind_independent_negative_v30_audit_v1",
        "truth": {"path": str(truth_path), "sha256": _sha256(truth_path)},
        "candidate_id": V30_CANDIDATE_ID,
        "production_runtime": "smartcampus.passage.v30_runtime.V30PassageRuntime",
        "config": {"path": str(config_path), "sha256": _sha256(config_path)},
        "semantics": (
            "Only zero-track units are proved here. Exact saved tracker rows are fed through the "
            "production V30 runtime with no embeddings, matching production's no-person path. "
            "Any unit containing a saved person track is left for full appearance replay."
        ),
        "units": units,
        "summary": {
            "truth_units": len(units),
            "zero_track_v30_proved_units": len(proved),
            "full_replay_required_units": len(full_replay),
            "metadata_unavailable_units": len(unavailable),
            "metadata_backed_seconds": round(sum(float(unit["metadata_backed_seconds"]) for unit in proved), 3),
            "exact_saved_rows": sum(int(unit["exact_saved_rows"]) for unit in proved),
            "track_observations": sum(
                int(unit["track_observations"][slot]) for unit in units for slot in ("A", "B")
            ),
            "v30_emitted_events": sum(int(unit["v30_emitted_events"]) for unit in proved),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--metadata-root", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        truth_path=args.truth,
        metadata_root=args.metadata_root,
        media_root=args.media_root,
        config_path=args.config,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
