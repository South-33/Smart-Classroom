from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.production.tracking.benchmark import tracker_benchmark


ROOT = Path(__file__).resolve().parents[5]


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("bytetrack_smartcampus.yaml", "bytetrack"),
        ("ocsort_smartcampus.yaml", "ocsort"),
    ],
)
def test_finalist_configs_construct_without_reid(name: str, kind: str) -> None:
    config = ROOT / "pipeline" / "production" / "tracking" / "benchmark" / "tracker_configs" / name
    loaded_kind, tracker, cfg = tracker_benchmark.new_tracker(config, 30.0)

    assert loaded_kind == kind
    assert tracker is not None
    if hasattr(cfg, "with_reid"):
        assert cfg.with_reid is False


def test_production_tracktrack_constructs() -> None:
    config = ROOT / "pipeline" / "production" / "tracking" / "tracktrack.yaml"
    loaded_kind, tracker, _ = tracker_benchmark.new_tracker(config, 30.0)

    assert loaded_kind == "tracktrack"
    assert tracker is not None


def test_manifest_has_stress_and_reviewed_controls() -> None:
    manifest = (
        ROOT
        / "pipeline" / "production" / "tracking" / "benchmark"
        / "tracker_benchmark_manifest.json"
    )
    payload = json.loads(manifest.read_text())
    clips = payload["clips"]

    assert sum(clip["role"] == "stress" for clip in clips) >= 10
    assert sum(clip["role"] == "control" for clip in clips) >= 5
    assert payload["detector"]["nms"] is False
    assert payload["detector"]["input_shape"] == [384, 640]
    assert all(
        "reviewed-hard-negative" in clip["tags"]
        for clip in clips
        if clip["role"] == "control"
    )
