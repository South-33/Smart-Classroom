from __future__ import annotations

import json
from pathlib import Path

from pipeline.validation.experiments.passage_research.archive_blind_v30_negative_audit import audit


def test_zero_track_unit_uses_production_v30_runtime(tmp_path: Path) -> None:
    metadata_root = tmp_path / "metadata"
    media_root = tmp_path / "media"
    session_id = "session-1"
    metadata = metadata_root / session_id
    media = media_root / session_id
    metadata.mkdir(parents=True)
    media.mkdir(parents=True)
    (metadata / "manifest.json").write_text(
        json.dumps(
            {
                "session_id": session_id,
                "started_at": "2026-09-01T00:00:00+00:00",
                "finished_at": "2026-09-01T00:00:02+00:00",
                "target_fps": 2.0,
            }
        ),
        encoding="utf-8",
    )
    rows = []
    for index in range(4):
        rows.append(
            {
                "sample_index": index,
                "A": {"captured_at_ns": 1_000_000_000 + index * 500_000_000},
                "B": {"captured_at_ns": 1_000_100_000 + index * 500_000_000},
                "tracks": {
                    "A": {"matched": True, "tracks": []},
                    "B": {"matched": True, "tracks": []},
                },
            }
        )
    (metadata / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (media / "timing.jsonl").write_text(
        "".join(
            json.dumps({"sample_index": index, "observed_wall_offset_ms": index * 500}) + "\n"
            for index in range(4)
        ),
        encoding="utf-8",
    )
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "frozen_before_v30_replay": True,
                "summary": {"truth_crossings": 0},
                "units": [
                    {
                        "unit_id": "W001",
                        "shard": "chronological_coverage",
                        "window_start_utc": "2026-09-01T00:00:00+00:00",
                        "window_end_utc": "2026-09-01T00:00:02+00:00",
                        "session_ids": [session_id],
                        "target_fps": 2.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "passage": {
                    "handoff_zones": {
                        "inside": [0.0, 0.45, 0.8, 1.05, 0.55],
                        "outside": [0.62, 1.0, 0.8, 1.05, 0.5],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    report = audit(
        truth_path=truth_path,
        metadata_root=metadata_root,
        media_root=media_root,
        config_path=config_path,
    )

    assert report["summary"]["zero_track_v30_proved_units"] == 1
    assert report["summary"]["track_observations"] == 0
    assert report["summary"]["v30_emitted_events"] == 0
    assert report["units"][0]["status"] == "zero_track_v30_proved"
    assert report["units"][0]["exact_saved_rows"] == 4

