from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.experiments.vision import tracker_benchmark


ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("bytetrack_smartcampus.yaml", "bytetrack"),
        ("ocsort_smartcampus.yaml", "ocsort"),
        ("tracktrack_smartcampus.yaml", "tracktrack"),
    ],
)
def test_finalist_configs_construct_without_reid(name: str, kind: str) -> None:
    config = ROOT / "pipeline" / "experiments" / "vision" / "tracker_configs" / name
    loaded_kind, tracker, cfg = tracker_benchmark.new_tracker(config, 30.0)

    assert loaded_kind == kind
    assert tracker is not None
    if hasattr(cfg, "with_reid"):
        assert cfg.with_reid is False


def test_sfsort_baseline_constructs() -> None:
    config = ROOT / "pipeline" / "src" / "smartcampus" / "person" / "sfsort.yaml"
    loaded_kind, tracker, _ = tracker_benchmark.new_tracker(config, 30.0)

    assert loaded_kind == "sfsort"
    assert tracker is not None
