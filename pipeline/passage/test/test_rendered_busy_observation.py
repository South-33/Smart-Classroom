from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.passage.training import rendered_busy_observation as busy
from pipeline.passage.training.worlds import Actor


def test_busy_window_build_adds_tracker_preroll_without_shifting_analysis(tmp_path: Path) -> None:
    asset = tmp_path / "actor.glb"
    asset.write_bytes(b"actor")
    world = SimpleNamespace(
        actors=(
            Actor("a", "entry", 2.2, 1.7, start_ms=0.0, end_ms=5_000.0),
            Actor("b", "exit", 2.7, 1.8, start_ms=0.0, end_ms=5_000.0),
        )
    )
    args = SimpleNamespace(
        fps=10.0,
        width=1920,
        height=1080,
        clip="Animation",
        phase_seed=123,
        animation_glb=asset,
        window_start_ms=3_500.0,
        window_end_ms=4_500.0,
        pre_roll_ms=3_000.0,
    )

    spec = busy._build_spec(args, world, tmp_path / "window")
    window = spec["diagnostic_window"]
    assert window["world_clock_start_ms"] == pytest.approx(500.0)
    assert window["analysis_world_start_ms"] == pytest.approx(3_500.0)
    assert window["analysis_world_end_ms"] == pytest.approx(4_500.0)
    assert window["effective_pre_roll_ms"] == pytest.approx(3_000.0)
    assert spec["duration_seconds"] == pytest.approx(4.0)
    assert len(spec["actors"][0]["trajectory"]["samples"]) == 41


def test_busy_score_window_enforces_full_causal_warmup_and_tail(tmp_path: Path) -> None:
    asset = tmp_path / "actor.glb"
    asset.write_bytes(b"actor")
    world = SimpleNamespace(
        actors=(
            Actor("a", "entry", 2.2, 1.7, start_ms=0.0, end_ms=20_000.0),
            Actor("b", "exit", 2.7, 1.8, start_ms=0.0, end_ms=20_000.0),
        )
    )
    args = SimpleNamespace(
        fps=10.0,
        width=1920,
        height=1080,
        clip="Animation",
        phase_seed=123,
        animation_glb=asset,
        window_start_ms=10_000.0,
        window_end_ms=12_000.0,
        pre_roll_ms=3_000.0,
        post_roll_ms=0.0,
        score_window=True,
    )

    spec = busy._build_spec(args, world, tmp_path / "causal-window")
    window = spec["diagnostic_window"]
    assert busy.CAUSAL_WINDOW_WARMUP_MS == pytest.approx(8_100.0)
    assert window["world_clock_start_ms"] == pytest.approx(1_900.0)
    assert window["world_clock_end_ms"] == pytest.approx(15_000.0)
    assert window["analysis_world_start_ms"] == pytest.approx(10_000.0)
    assert window["analysis_world_end_ms"] == pytest.approx(12_000.0)
    assert window["effective_pre_roll_ms"] == pytest.approx(8_100.0)
    assert window["effective_post_roll_ms"] == pytest.approx(3_000.0)
    assert window["causal_warmup_required_ms"] == pytest.approx(8_100.0)
    assert window["settlement_tail_required_ms"] == pytest.approx(3_000.0)
    assert window["passage_scoring_eligible"] is True
    assert spec["duration_seconds"] == pytest.approx(13.1)
