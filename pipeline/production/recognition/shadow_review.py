"""Join passive face evidence back to retained recording provenance.

This module is intentionally a review bridge, not an identity system. It never
reads embedding bytes or identity labels. It maps shadow observations to the
nearest saved recorder sample so a reviewing agent can inspect the existing footage
with the existing recording tools.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from pipeline.production.recording.sidecars import open_jsonl_text, samples_path
from pipeline.production.recording.timing import TimingIndex
from pipeline.production.recognition.gallery_ids import shadow_encounter_id


DEFAULT_REVIEW_UTC_OFFSET_MINUTES = 420


def _encounter_id(row: dict[str, Any]) -> str:
    return shadow_encounter_id(
        str(row["run_id"]),
        str(row["slot_id"]),
        int(row["track_id"]),
        row.get("track_epoch_frame_index"),
        str(row["backend_id"]),
    )


def _shadow_rows(path: Path) -> tuple[list[dict[str, Any]], bool]:
    if not path.is_file():
        return [], False
    with sqlite3.connect(path) as database:
        columns = {
            str(row[1])
            for row in database.execute("PRAGMA table_info(observations)").fetchall()
        }
        required = {
            "observation_id", "created_at", "run_id", "slot_id", "track_id",
            "frame_index", "timestamp_ms", "backend_id", "embedding_norm",
            "pad_status", "pad_live_score", "decision_status", "best_score",
            "second_score", "margin", "face_bbox_json", "pose_direction",
            "association_ambiguous",
        }
        if not required.issubset(columns):
            raise ValueError("shadow gallery database does not match the expected schema")
        epoch_aware = "track_epoch_frame_index" in columns
        selected = [
            "observation_id", "created_at", "run_id", "slot_id", "track_id",
            *( ["track_epoch_frame_index"] if epoch_aware else [] ),
            "frame_index", "timestamp_ms", "backend_id", "embedding_norm",
            "pad_status", "pad_live_score", "decision_status", "best_score",
            "second_score", "margin", "face_bbox_json", "pose_direction",
            "association_ambiguous",
        ]
        database.row_factory = sqlite3.Row
        rows = [
            dict(row)
            for row in database.execute(
                f"SELECT {','.join(selected)} FROM observations ORDER BY created_at, observation_id"
            ).fetchall()
        ]
    if not epoch_aware:
        for row in rows:
            row["track_epoch_frame_index"] = None
    return rows, epoch_aware


def _candidate_day_prefixes(
    rows: list[dict[str, Any]],
    *,
    utc_offset_minutes: int,
) -> set[str]:
    local_timezone = timezone(timedelta(minutes=int(utc_offset_minutes)))
    prefixes: set[str] = set()
    for row in rows:
        local = datetime.fromtimestamp(float(row["created_at"]), tz=local_timezone)
        # One day either side keeps this robust to clock/timezone corrections
        # without scanning the entire multi-month archive.
        for offset in (-1, 0, 1):
            prefixes.add((local + timedelta(days=offset)).strftime("%Y%m%d"))
    return prefixes


def _recording_rows_for_targets(
    recording_root: Path,
    targets: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    day_prefixes: set[str],
) -> dict[tuple[str, str], list[tuple[int, str, int]]]:
    """Collect source-frame positions only for engine runs we need."""
    positions: dict[tuple[str, str], list[tuple[int, str, int]]] = defaultdict(list)
    sessions = sorted(
        session
        for prefix in day_prefixes
        for session in recording_root.glob(f"{prefix}_*")
        if session.is_dir()
    )
    seen_sessions: set[Path] = set()
    target_run_ids = {run_id for run_id, _slot_id in targets}
    for session in sessions:
        if session in seen_sessions:
            continue
        seen_sessions.add(session)
        # Current recorder manifests already carry the engine run ID. Use that
        # cheap session-level provenance to avoid decoding every JSONL sidecar
        # in the surrounding days merely to discover that it cannot match.
        # Legacy manifests without the field retain the sidecar fallback.
        manifest_path = session / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, TypeError):
                manifest = None
            if isinstance(manifest, dict):
                metadata = manifest.get("metadata")
                manifest_run_id = (
                    str(metadata.get("engine_run_id") or "").strip()
                    if isinstance(metadata, dict)
                    else ""
                )
                if manifest_run_id and manifest_run_id not in target_run_ids:
                    continue
        sidecar = samples_path(session)
        if not sidecar.is_file():
            continue
        try:
            with open_jsonl_text(sidecar) as stream:
                for order, line in enumerate(stream):
                    if not line.strip():
                        continue
                    try:
                        sample = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    sample_index = int(sample.get("sample_index", order))
                    for slot_id in ("A", "B"):
                        camera = sample.get(slot_id)
                        if not isinstance(camera, dict):
                            continue
                        run_id = str(camera.get("engine_run_id") or "").strip()
                        frame_index = camera.get("frame_index")
                        key = (run_id, slot_id)
                        if key not in targets or frame_index is None:
                            continue
                        positions[key].append(
                            (int(frame_index), session.name, sample_index)
                        )
        except OSError:
            continue
    for values in positions.values():
        values.sort(key=lambda item: (item[0], item[1], item[2]))
    return positions


def _nearest_position(
    positions: list[tuple[int, str, int]],
    source_frame_index: int,
) -> tuple[int, str, int] | None:
    if not positions:
        return None
    insertion = bisect_left(
        positions,
        int(source_frame_index),
        key=lambda item: item[0],
    )
    candidates = []
    if insertion < len(positions):
        candidates.append(positions[insertion])
    if insertion > 0:
        candidates.append(positions[insertion - 1])
    return min(
        candidates,
        key=lambda item: (abs(item[0] - int(source_frame_index)), item[1], item[2]),
    )


def _sample_time(session: Path, sample_index: int) -> float | None:
    manifest_path = session / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    indexed = TimingIndex.load(session, manifest).sample_time_seconds(sample_index)
    if indexed is not None:
        return round(float(indexed), 3)
    try:
        fps = float(manifest.get("target_fps") or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    return None if fps <= 0.0 else round(max(0.0, sample_index / fps), 3)


def shadow_review_links(
    shadow_db: Path,
    recording_root: Path,
    *,
    max_source_frame_delta: int = 30,
    utc_offset_minutes: int = DEFAULT_REVIEW_UTC_OFFSET_MINUTES,
) -> dict[str, Any]:
    """Map shadow vectors to reviewable recorder moments without identity data."""
    if max_source_frame_delta < 0:
        raise ValueError("max_source_frame_delta must be non-negative")
    rows, epoch_aware = _shadow_rows(Path(shadow_db))
    if not rows:
        return {
            "observations": 0,
            "linked": 0,
            "exact": 0,
            "near": 0,
            "unlinked": 0,
            "track_epoch_aware": epoch_aware,
            "items": [],
            "privacy": "No embeddings, face pixels, or identity labels are returned.",
        }

    targets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        targets[(str(row["run_id"]), str(row["slot_id"]))].append(row)
    positions = _recording_rows_for_targets(
        Path(recording_root),
        targets,
        day_prefixes=_candidate_day_prefixes(
            rows,
            utc_offset_minutes=utc_offset_minutes,
        ),
    )

    items: list[dict[str, Any]] = []
    exact = near = 0
    sample_time_cache: dict[tuple[str, int], float | None] = {}
    for row in rows:
        key = (str(row["run_id"]), str(row["slot_id"]))
        nearest = _nearest_position(positions.get(key, []), int(row["frame_index"]))
        link: dict[str, Any] | None = None
        if nearest is not None:
            nearest_frame, session_id, sample_index = nearest
            delta = abs(nearest_frame - int(row["frame_index"]))
            if delta <= max_source_frame_delta:
                state = "exact" if delta == 0 else "near"
                if state == "exact":
                    exact += 1
                else:
                    near += 1
                session = Path(recording_root) / session_id
                time_key = (session_id, int(sample_index))
                if time_key not in sample_time_cache:
                    sample_time_cache[time_key] = _sample_time(
                        session,
                        int(sample_index),
                    )
                link = {
                    "state": state,
                    "session": session_id,
                    "sample_index": int(sample_index),
                    "at_seconds": sample_time_cache[time_key],
                    "saved_source_frame_index": int(nearest_frame),
                    "source_frame_delta": int(delta),
                }
        face_side = None
        try:
            bbox = json.loads(str(row.get("face_bbox_json") or "null"))
            if isinstance(bbox, list) and len(bbox) == 4:
                face_side = max(0, min(int(bbox[2]) - int(bbox[0]), int(bbox[3]) - int(bbox[1])))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
        items.append({
            "observation_id": str(row["observation_id"]),
            "encounter_id": _encounter_id(row),
            "slot_id": str(row["slot_id"]),
            "track_id": int(row["track_id"]),
            "source_frame_index": int(row["frame_index"]),
            "backend_id": str(row["backend_id"]),
            "decision_status": str(row.get("decision_status") or "unknown"),
            "best_score": row.get("best_score"),
            "second_score": row.get("second_score"),
            "margin": row.get("margin"),
            "embedding_norm": row.get("embedding_norm"),
            "pad_status": str(row.get("pad_status") or "untested"),
            "pad_live_score": row.get("pad_live_score"),
            "pose_direction": row.get("pose_direction"),
            "face_side_px": face_side,
            "association_ambiguous": bool(row.get("association_ambiguous")),
            "recording": link,
        })

    return {
        "observations": len(rows),
        "linked": exact + near,
        "exact": exact,
        "near": near,
        "unlinked": len(rows) - exact - near,
        "track_epoch_aware": epoch_aware,
        "max_source_frame_delta": int(max_source_frame_delta),
        "items": items,
        "privacy": "No embeddings, face pixels, or identity labels are returned.",
        "interpretation": (
            "An exact link is the same source frame saved by the recorder. A near link is navigation context only; "
            "it must not be treated as the pixels that produced the AdaFace embedding."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shadow_db", type=Path)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--max-source-frame-delta", type=int, default=30)
    parser.add_argument(
        "--utc-offset-minutes",
        type=int,
        default=DEFAULT_REVIEW_UTC_OFFSET_MINUTES,
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = shadow_review_links(
        args.shadow_db,
        args.recordings,
        max_source_frame_delta=args.max_source_frame_delta,
        utc_offset_minutes=args.utc_offset_minutes,
    )
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output is None:
        print(encoded)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
