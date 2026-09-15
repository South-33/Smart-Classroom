from __future__ import annotations

import numpy as np
import pytest

from smartcampus.passage.features import LIFECYCLE_FEATURES, SceneFeatureConfig
from pipeline.validation.experiments.passage_research.feature_domain_audit import (
    _compare_scalar_samples,
    _compare_group,
    _event_mask,
    _even_indices,
    _feature_groups,
    _grid_aggregation_collisions,
    _summarize_lifecycle_domain,
    parse_direct_trace,
)


def test_even_indices_are_deterministic_and_cover_the_range() -> None:
    assert _even_indices(10, 4) == (0, 2, 5, 7)
    assert _even_indices(3, 8) == (0, 1, 2)


def test_event_mask_uses_occurrence_tolerance() -> None:
    timestamps = np.asarray([0.0, 500.0, 1_500.0, 2_500.0, 4_000.0])

    mask = _event_mask(timestamps, [(2_000.0, 2_000.0)], tolerance_ms=1_000.0)

    assert mask.tolist() == [False, False, True, True, False]


def test_feature_groups_compare_active_cell_values_separately_from_availability() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1)
    groups = {group.name: group for group in _feature_groups(config)}
    count_index = config.feature_names.index("inside.visible.r0c0.count")
    area_index = config.feature_names.index("inside.visible.r0c0.area")
    synthetic = np.zeros((2, config.feature_count), dtype=np.float32)
    real = np.zeros((2, config.feature_count), dtype=np.float32)
    synthetic[0, count_index] = 0.25
    synthetic[0, area_index] = 0.10
    real[:, count_index] = 0.25
    real[:, area_index] = 0.30

    row = _compare_group(synthetic, real, groups["inside.visible.area"])

    assert row["synthetic_availability"] == 0.5
    assert row["real_availability"] == 1.0
    assert row["synthetic"]["q50"] == pytest.approx(0.10)
    assert row["real"]["q50"] == pytest.approx(0.30)
    assert row["quantile_drift_score"] is not None


def test_scalar_sample_comparison_reports_out_of_domain_values() -> None:
    row = _compare_scalar_samples([0.10, 0.20, 0.30, 0.40], [0.20, 0.30, 0.90])

    assert row["quantile_drift_score"] is not None
    assert row["real_outside_synthetic_q01_q99_fraction"] == pytest.approx(1.0 / 3.0)


def test_grid_collision_audit_reports_tracks_averaged_into_one_cell() -> None:
    config = SceneFeatureConfig(grid_rows=1, grid_cols=1, count_scale=4.0)
    inside_count = config.feature_names.index("inside.visible.r0c0.count")
    features = np.zeros((3, config.feature_count), dtype=np.float32)
    features[0, inside_count] = 0.25  # one track
    features[1, inside_count] = 0.50  # two tracks, therefore averaged
    features[2, inside_count] = 0.75  # three tracks, therefore averaged

    audit = _grid_aggregation_collisions(features, config)["inside"]["visible"]

    assert audit["ticks_with_tracks"] == 3
    assert audit["ticks_with_collision"] == 2
    assert audit["collision_tick_fraction_when_active"] == pytest.approx(2.0 / 3.0)
    assert audit["collision_cells"] == 2
    assert audit["represented_track_mass"] == pytest.approx(6.0)
    assert audit["represented_track_mass_in_collided_cells"] == pytest.approx(5.0)
    assert audit["collided_track_mass_fraction"] == pytest.approx(5.0 / 6.0)
    assert audit["maximum_represented_cell_occupancy"] == pytest.approx(3.0)


def test_lifecycle_domain_audit_separates_bootstrap_from_real_transitions() -> None:
    def row(kind: str, role: str, center_x: float) -> tuple[float, ...]:
        values = [0.0] * len(LIFECYCLE_FEATURES)
        values[LIFECYCLE_FEATURES.index(f"kind.{kind}")] = 1.0
        values[LIFECYCLE_FEATURES.index(f"role.{role}")] = 1.0
        values[LIFECYCLE_FEATURES.index("center_x")] = center_x
        return tuple(values)

    audit = _summarize_lifecycle_domain(
        [row("bootstrap", "inside", 0.1), row("appeared", "inside", 0.2)],
        [1, 1, 0],
        [row("bootstrap", "inside", 0.1), row("appeared", "inside", 0.8)],
        [1, 0, 1],
    )

    assert audit["synthetic"]["events"] == 2
    assert audit["synthetic"]["nonbootstrap_events"] == 1
    assert audit["real"]["kind_counts"]["appeared"] == 1
    center = audit["nonbootstrap_feature_domain"]["center_x"]
    assert center["synthetic"]["q50"] == pytest.approx(0.2)
    assert center["real"]["q50"] == pytest.approx(0.8)


def test_direct_trace_parser_validates_all_three_files(tmp_path) -> None:
    trace = tmp_path / "trace.jsonl"
    truth = tmp_path / "truth.json"
    manifest = tmp_path / "manifest.json"
    for path in (trace, truth, manifest):
        path.write_text("{}\n", encoding="utf-8")

    source = parse_direct_trace(f"{trace}::{truth}::{manifest}")

    assert source.trace_path == trace
    assert source.truth_path == truth
    assert source.manifest_path == manifest
