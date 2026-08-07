from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "evaluation" / "enrollment_templates.py"
SPEC = importlib.util.spec_from_file_location("benchmark_enrollment_templates_test_module", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


def _frames() -> list[object]:
    vectors = np.eye(len(benchmark.POSE_BUCKETS), dtype=np.float32)
    return [
        benchmark.EnrollmentFrame(
            frame_id=f"frame-{index}",
            bucket=bucket,
            embedding=vectors[index],
            embedding_norm=20.0 + index,
            quality_score=0.8 + index * 0.01,
            detector_pose={},
            browser_pose={},
        )
        for index, bucket in enumerate(benchmark.POSE_BUCKETS)
    ]


def test_strategy_search_includes_pose_cluster_hybrid_and_all_subsets() -> None:
    strategies = benchmark._build_strategies(_frames(), None)
    names = {strategy.name for strategy in strategies}

    assert "pose_clusters3_plus_global4" in names
    assert "search_max__frontal_left_34_left_right_34_right_up_down" in names
    assert "search_centroid__frontal_left_34_left_right_34_right_up_down" in names
    assert len(names) == len(strategies)


def test_multiple_derived_template_strategy_uses_expected_comparison_count() -> None:
    strategy = next(
        item
        for item in benchmark._build_strategies(_frames(), None)
        if item.name == "pose_clusters3_plus_global4"
    )

    assert strategy.comparison_cost == 4
    assert strategy.templates.shape == (4, len(benchmark.POSE_BUCKETS))
    assert np.allclose(np.linalg.norm(strategy.templates, axis=1), 1.0)


def test_group_acceptance_counts_only_observable_groups() -> None:
    probes = [
        benchmark.Probe("a1", np.array([1.0], dtype=np.float32), 1.0, "clip-a", event_id="event-a"),
        benchmark.Probe("a2", np.array([1.0], dtype=np.float32), 1.0, "clip-a", event_id="event-a"),
        benchmark.Probe("b1", np.array([1.0], dtype=np.float32), 1.0, "clip-b", event_id="event-b"),
        benchmark.Probe("none", np.array([1.0], dtype=np.float32), 1.0, "clip-c", event_id=None),
    ]

    result = benchmark._group_acceptance_stats(
        probes,
        [0.7, 0.6, 0.4, 0.9],
        lambda probe: probe.event_id,
        threshold=0.62,
    )

    assert result["count"] == 2
    assert result["maxAccepted"] == 1
    assert result["maxAcceptanceRate"] == 0.5
    assert set(result["groups"]) == {"event-a", "event-b"}
