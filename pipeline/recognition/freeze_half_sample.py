"""Freeze one immutable native candidate-gallery window for half-enrollment review.

The command is read-only with respect to production inputs. It creates a
consistent SQLite backup, derives a time-window sample, removes review topology
from that sample, and copies point-in-time registry/status evidence.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any

from pipeline.recording.library import SITE_TIME_ZONE


SCHEMA_VERSION = 1
TOOL_ID = "pipeline.recognition.freeze_half_sample/v1"
REVIEW_TABLES = ("review_actions", "deleted_encounters", "source_confirmations")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("freeze times must include an explicit UTC offset")
    return parsed


def _table_exists(database: sqlite3.Connection, table: str) -> bool:
    return (
        database.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone()
        is not None
    )


def _backup_database(source_path: Path, target_path: Path) -> None:
    source = sqlite3.connect(
        f"file:{source_path.resolve().as_posix()}?mode=ro",
        uri=True,
        timeout=5,
    )
    target = sqlite3.connect(target_path)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def _copy_valid_json(source_path: Path, target_path: Path) -> None:
    """Copy exact JSON bytes only after proving the source is complete JSON."""
    payload = source_path.read_bytes()
    json.loads(payload.decode("utf-8"))
    target_path.write_bytes(payload)


def freeze_half_sample(
    *,
    source_gallery: Path,
    registry_path: Path,
    status_path: Path,
    output_dir: Path,
    start: datetime,
    end: datetime,
) -> dict[str, Any]:
    """Create one immutable evidence packet and return its manifest payload."""
    if start.tzinfo is None or start.utcoffset() is None:
        raise ValueError("start must be timezone-aware")
    if end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("end must be timezone-aware")
    if start >= end:
        raise ValueError("start must be earlier than end")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {output_dir}")
    for source in (source_gallery, registry_path, status_path):
        if not source.is_file():
            raise FileNotFoundError(source)

    output_dir.mkdir(parents=True)
    full = output_dir / "gallery-full.sqlite3"
    sample = output_dir / "gallery-sample.sqlite3"
    registry = output_dir / "enrollment-registry.json"
    status = output_dir / "status-at-freeze.json"
    manifest = output_dir / "freeze-manifest.json"
    try:
        _backup_database(source_gallery, full)
        _backup_database(full, sample)
        with closing(sqlite3.connect(sample)) as database:
            database.execute(
                "DELETE FROM captures WHERE created_at < ? OR created_at >= ?",
                (start.timestamp(), end.timestamp()),
            )
            cleared = []
            for table in REVIEW_TABLES:
                if _table_exists(database, table):
                    database.execute(f"DELETE FROM {table}")
                    cleared.append(table)
            if _table_exists(database, "capture_scenes"):
                database.execute(
                    """
                    DELETE FROM capture_scenes
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM captures
                        WHERE captures.run_id=capture_scenes.run_id
                          AND captures.slot_id=capture_scenes.slot_id
                          AND captures.frame_index=capture_scenes.frame_index
                    )
                    """
                )
            database.commit()
            # Rebuild the derived sample after filtering. Besides making small
            # windows physically small, this prevents deleted out-of-window
            # capture bytes from remaining recoverable in SQLite free pages.
            database.execute("VACUUM")

        _copy_valid_json(registry_path, registry)
        _copy_valid_json(status_path, status)

        with closing(
            sqlite3.connect(
                f"file:{sample.resolve().as_posix()}?mode=ro",
                uri=True,
            )
        ) as database:
            captures = int(
                database.execute("SELECT count(*) FROM captures").fetchone()[0]
            )
            encounters = int(
                database.execute(
                    "SELECT count(DISTINCT encounter_id) FROM captures"
                ).fetchone()[0]
            )
            slots = {
                str(slot): int(count)
                for slot, count in database.execute(
                    "SELECT slot_id,count(*) FROM captures GROUP BY slot_id"
                )
            }
            scene_frames = (
                int(
                    database.execute(
                        "SELECT count(*) FROM capture_scenes"
                    ).fetchone()[0]
                )
                if _table_exists(database, "capture_scenes")
                else 0
            )
            first_capture, last_capture = database.execute(
                "SELECT min(created_at),max(created_at) FROM captures"
            ).fetchone()
            capture_histogram = {
                str(count): int(encounter_count)
                for count, encounter_count in database.execute(
                    """
                    SELECT n,count(*)
                    FROM (
                        SELECT encounter_id,count(*) n
                        FROM captures
                        GROUP BY encounter_id
                    )
                    GROUP BY n
                    ORDER BY n
                    """
                )
            }

        local_start = start.astimezone(SITE_TIME_ZONE)
        local_end = end.astimezone(SITE_TIME_ZONE)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "tool": TOOL_ID,
            "tool_source_sha256": _sha256(Path(__file__)),
            "created_at_local": datetime.now(SITE_TIME_ZONE).isoformat(),
            "source_gallery": str(source_gallery),
            "selection": {
                "start_local_inclusive": local_start.isoformat(),
                "end_local_exclusive": local_end.isoformat(),
                "captures": captures,
                "encounters": encounters,
                "slots": dict(sorted(slots.items())),
                "scene_frames": scene_frames,
                "captures_per_encounter": capture_histogram,
                "first_capture_local": (
                    datetime.fromtimestamp(
                        float(first_capture), SITE_TIME_ZONE
                    ).isoformat()
                    if first_capture is not None
                    else None
                ),
                "last_capture_local": (
                    datetime.fromtimestamp(
                        float(last_capture), SITE_TIME_ZONE
                    ).isoformat()
                    if last_capture is not None
                    else None
                ),
            },
            "review_topology_cleared": cleared,
            "files": {
                path.name: {
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
                for path in (full, sample, registry, status)
            },
            "notes": [
                "gallery-full.sqlite3 is a consistent SQLite backup of the live gallery at freeze time.",
                "gallery-sample.sqlite3 is derived only by the stated half-open time filter and compacted after filtering.",
                "Review/correction/confirmation topology is removed from the sample so it cannot route evaluation.",
                "The enrollment registry and runtime status are validated as complete JSON and copied byte-for-byte.",
                "The enrollment registry and runtime status are point-in-time freeze evidence, not identity truth.",
            ],
        }
        manifest.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return payload
    except Exception:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="inclusive ISO-8601 time with offset")
    parser.add_argument("--end", required=True, help="exclusive ISO-8601 time with offset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--gallery",
        type=Path,
        default=Path("data/runtime/candidate_faces.sqlite3"),
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("data/runtime/enrollment_registry.json"),
    )
    parser.add_argument(
        "--status",
        type=Path,
        default=Path("/dev/shm/smartcampus/status.json"),
    )
    args = parser.parse_args()
    start, end = _parse_time(args.start), _parse_time(args.end)
    payload = freeze_half_sample(
        source_gallery=args.gallery,
        registry_path=args.registry,
        status_path=args.status,
        output_dir=args.output,
        start=start,
        end=end,
    )
    manifest = args.output / "freeze-manifest.json"
    print(
        json.dumps(
            {
                **payload["selection"],
                "manifest_sha256": _sha256(manifest),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
