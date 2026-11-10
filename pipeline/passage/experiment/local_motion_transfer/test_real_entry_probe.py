"""Guards for source-clock and truth-bound real diagnostic reporting."""

import json

import pytest

from pipeline.passage.experiment.local_motion_transfer.real_entry_probe import (
    audit_timing, match_probe,
)


def test_matching_only_counts_frozen_direction_and_window():
    probe = dict(direction="entry", physical_transfer_interval_ms=[2800, 3800])
    events = [dict(direction="exit", timestamp_ms=3000),
              dict(direction="entry", timestamp_ms=2049),
              dict(direction="entry", timestamp_ms=2050),
              dict(direction="entry", timestamp_ms=4550),
              dict(direction="entry", timestamp_ms=4551)]
    assert match_probe(events, probe, 750) == events[2:4]


def test_source_ledger_rejects_repeated_camera_frame_keys(tmp_path):
    rows = [dict(sample_index=i, video_index=i,
                 cameras={camera: dict(source_offset_ms=i * 67.0,
                                       frame_key=f"{camera}:{i}")
                          for camera in ("A", "B")}) for i in range(4)]
    path = tmp_path / "timing.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert audit_timing(tmp_path, 4)["A"]["distinct_frames"] == 4
    rows[2]["cameras"]["A"]["frame_key"] = "A:1"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated"):
        audit_timing(tmp_path, 4)


def test_source_ledger_rejects_missing_or_unordered_samples(tmp_path):
    rows = [dict(sample_index=i, video_index=i,
                 cameras={c: dict(source_offset_ms=i * 67, frame_key=f"{c}:{i}")
                          for c in ("A", "B")}) for i in range(4)]
    path = tmp_path / "timing.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows[:3]), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        audit_timing(tmp_path, 4)
    rows[2]["cameras"]["B"]["source_offset_ms"] = 67
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="unordered"):
        audit_timing(tmp_path, 4)
