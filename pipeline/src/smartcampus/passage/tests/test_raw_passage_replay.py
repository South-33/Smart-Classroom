from __future__ import annotations

import json

from smartcampus.passage.validation.replay_passage_dataset import (
    _aligned_pairs,
    duration_normalized_pairs,
)


def test_duration_alignment_keeps_inside_as_master() -> None:
    pairs = list(duration_normalized_pairs(4, 6))

    assert pairs == [(0, 0), (1, 2), (2, 3), (3, 5)]


def test_capture_timestamp_mapping_overrides_duration_alignment(tmp_path) -> None:
    inside = tmp_path / "cam_A.mp4"
    (tmp_path / "sync.json").write_text(
        json.dumps(
            {
                "follower_frame_by_master": [0, 1, 3, 4],
                "capture_skew_ms": {"mean": 4.2, "p95": 8.1, "max": 9.0},
            }
        ),
        encoding="utf-8",
    )

    pairs, metadata = _aligned_pairs(inside, inside_frames=4, outside_frames=6)

    assert pairs == [(0, 0), (1, 1), (2, 3), (3, 4)]
    assert metadata["strategy"] == "nearest_capture_timestamp"
    assert metadata["capture_skew_ms"]["max"] == 9.0


def test_invalid_capture_mapping_falls_back_to_duration(tmp_path) -> None:
    inside = tmp_path / "cam_A.mp4"
    (tmp_path / "sync.json").write_text(
        json.dumps({"follower_frame_by_master": [0]}),
        encoding="utf-8",
    )

    pairs, metadata = _aligned_pairs(inside, inside_frames=3, outside_frames=5)

    assert pairs == [(0, 0), (1, 2), (2, 4)]
    assert metadata["strategy"] == "duration_normalized_frame_position"
