"""Measure second usable crops in one frozen window, not recall among unseen people."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from pipeline.recognition.candidate_gallery import _automatic_source_ids, _capture_rows
from pipeline.recognition.freeze_half_sample import _parse_time, _sha256
from pipeline.recognition.half_lifecycle import DEFAULT_CANDIDATE_PATH


def verified_gallery(packet: Path) -> tuple[dict, str]:
    """Return the manifest and a read-only URI for its sealed full-history backup."""
    manifest_path = packet / "freeze-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    gallery = packet / "gallery-full.sqlite3"
    if _sha256(gallery) != manifest["files"][gallery.name]["sha256"]:
        raise ValueError("frozen gallery digest mismatch")
    # A detached freeze is sealed. Never ignore later uncheckpointed writes
    # or create SQLite sidecars in the original evidence directory.
    wal = gallery.with_name(gallery.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("frozen gallery has a nonempty WAL")
    return manifest, gallery.resolve().as_uri() + "?mode=ro&immutable=1"


def measure_capture_yield(packet: Path) -> dict:
    """Use the verified full backup so boundary fragments cannot look like singletons."""
    manifest, uri = verified_gallery(packet)
    selection = manifest["selection"]
    start = _parse_time(selection["start_local_inclusive"]).timestamp()
    end = _parse_time(selection["end_local_exclusive"]).timestamp()
    if end <= start:
        raise ValueError("invalid freeze interval")
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = _capture_rows(db)
    counts = _retained_pairs(rows, start, end)
    if any(counts[key] != selection[key] for key in ("captures", "encounters")):
        raise ValueError("freeze counts disagree with the verified gallery")
    return {
        "manifest_sha256": _sha256(packet / "freeze-manifest.json"),
        "candidate_sha256": _sha256(DEFAULT_CANDIDATE_PATH),
        "start_local_inclusive": selection["start_local_inclusive"],
        "end_local_exclusive": selection["end_local_exclusive"],
        **counts,
        "scope": "Retained epochs only. Distinct source frames and stored PNG digests passing automatic "
                 "naming gates. No inference about unseen people, physical visits, identity accuracy or throughput.",
    }


def _retained_pairs(rows: list[sqlite3.Row], start: float, end: float) -> dict:
    window = defaultdict(list)
    outside = set()
    for row in rows:
        if start <= row["created_at"] < end:
            window[row["encounter_id"]].append(row)
        else:
            outside.add(row["encounter_id"])
    captures = sum(map(len, window.values()))
    crossing = outside.intersection(window)
    for encounter in crossing:
        del window[encounter]

    usable = _automatic_source_ids([row for group in window.values() for row in group])
    by_role = {
        role: {"epochs": 0, "raw_pairs": 0, "no_usable_crop": 0, "usable_pairs": 0}
        for role in ("inside", "outside", "unknown")
    }
    for group in window.values():
        role = group[0]["camera_role"]
        counts = by_role.get(role, by_role["unknown"])
        accepted = [
            r for r in group
            if r["capture_id"] in usable and r["frame_index"] is not None and r["face_sha256"]
        ]
        frames = {r["frame_index"] for r in accepted}
        images = {r["face_sha256"] for r in accepted}
        counts["epochs"] += 1
        counts["raw_pairs"] += int(len(group) >= 2)
        counts["no_usable_crop"] += int(not accepted)
        counts["usable_pairs"] += int(len(frames) >= 2 and len(images) >= 2)

    for counts in by_role.values():
        total = counts["epochs"]
        one_or_more = total - counts["no_usable_crop"]
        counts["usable_pair_fraction"] = counts["usable_pairs"] / total if total else None
        counts["first_to_second_fraction"] = counts["usable_pairs"] / one_or_more if one_or_more else None
    return {
        "captures": captures,
        "encounters": len(window) + len(crossing),
        "boundary_epochs_excluded": len(crossing),
        "by_camera_role": by_role,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path, help="Directory produced by freeze_half_sample")
    print(json.dumps(measure_capture_yield(parser.parse_args().packet), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
