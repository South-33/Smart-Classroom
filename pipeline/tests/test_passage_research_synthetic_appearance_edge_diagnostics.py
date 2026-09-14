from __future__ import annotations

import numpy as np

from pipeline.validation.experiments.passage_research.synthetic_appearance_edge_diagnostics import (
    _edge_rows,
    _summarize_windows,
    _update_event_window,
)
from pipeline.validation.experiments.passage_research.synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    _GalleryState,
)


def _gallery(vector: tuple[float, float]) -> _GalleryState:
    value = np.asarray(vector, dtype=np.float32)
    value /= np.linalg.norm(value)
    return _GalleryState(exemplars=[value], last_seen_ms=1000.0)


def test_edge_diagnostic_preserves_whole_edge_rank() -> None:
    config = AppearanceWitnessConfig()
    edges = _edge_rows(
        (10, 11),
        (20, 21),
        {10: _gallery((1.0, 0.0)), 11: _gallery((0.0, 1.0))},
        {20: _gallery((1.0, 0.0)), 21: _gallery((0.2, 0.98))},
        {10: "truth", 11: "other-a"},
        {20: "truth", 21: "other-b"},
        config=config,
    )
    window = {
        "actor_id": "truth",
        "saw_motion_pair": False,
        "saw_appearance_pair": False,
        "saw_same_actor_edge": False,
        "best_same_actor_rank": None,
        "best_same_actor_margin": None,
    }

    _update_event_window(window, edges)

    assert window["saw_same_actor_edge"] is True
    assert window["best_same_actor_rank"] == 1
    assert float(window["best_same_actor_margin"]) > 0.0


def test_edge_diagnostic_does_not_make_appearance_mandatory() -> None:
    windows = [
        {
            "saw_motion_pair": True,
            "saw_appearance_pair": False,
            "saw_same_actor_edge": False,
            "best_same_actor_rank": None,
            "best_same_actor_margin": None,
        },
        {
            "saw_motion_pair": True,
            "saw_appearance_pair": True,
            "saw_same_actor_edge": True,
            "best_same_actor_rank": 2,
            "best_same_actor_margin": -0.1,
        },
    ]

    summary = _summarize_windows(windows)

    assert summary["truth_events"] == 2
    assert summary["motion_pair_present_in_causal_window"] == 2
    assert summary["same_actor_appearance_edge_present_in_causal_window"] == 1
    assert summary["same_actor_appearance_edge_fraction"] == 0.5
    assert summary["same_actor_edge_rank"]["rank_1"] == 0
    assert summary["same_actor_edge_rank"]["rank_at_most_2"] == 1
