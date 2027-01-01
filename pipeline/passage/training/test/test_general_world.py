from __future__ import annotations

import numpy as np

from pipeline.passage.training.general_world import (
    GeneralWorldConfig,
    general_world_to_tape,
    generate_general_world,
)


def test_general_world_is_deterministic_per_seed() -> None:
    cfg = GeneralWorldConfig(seed=1234, num_actors=6, duration_ms=3000.0, fps=15.0)
    w1 = generate_general_world(cfg)
    w2 = generate_general_world(cfg)
    assert w1["num_actors"] == 6
    assert len(w1["frames"]) == len(w2["frames"]) > 0
    assert w1["truth_events"] == w2["truth_events"]
    for f1, f2 in zip(w1["frames"], w2["frames"]):
        for cam in ("outside", "inside"):
            assert f1[cam]["timestamp_ms"] == f2[cam]["timestamp_ms"]
            assert np.array_equal(f1[cam]["det_rows"], f2[cam]["det_rows"])
            assert f1[cam]["det_actor_ids"] == f2[cam]["det_actor_ids"]


def test_general_world_projects_causal_boxes_and_truth_events() -> None:
    cfg = GeneralWorldConfig(
        seed=42, num_actors=16, duration_ms=4000.0, fps=15.0, crowd_density="burst"
    )
    w = generate_general_world(cfg)
    assert w["num_actors"] == 16
    assert len(w["frames"]) >= 55
    det_count = 0
    for frame in w["frames"]:
        for cam in ("outside", "inside"):
            for det in frame[cam]["det_rows"]:
                x1, y1, x2, y2, conf, cls_id = det
                assert x2 > x1 and y2 > y1
                assert 0.0 < conf <= 1.0
                assert cls_id == 0.0
                det_count += 1
    assert det_count > 100


def test_general_world_to_tape_matches_truth_actor_ids() -> None:
    cfg = GeneralWorldConfig(
        seed=42, num_actors=10, duration_ms=4000.0, fps=15.0, crowd_density="medium"
    )
    w = generate_general_world(cfg)
    bundle = general_world_to_tape(w)
    assert bundle.world_id == "gw_42"
    assert len(bundle.tape.camera_samples) == 2 * len(w["frames"])
    assert len(bundle.tape.observations) > 0
    assert len(bundle.scorer_labels) > 0
    truth_ids = {ev.actor_id for ev in bundle.truths}
    label_ids = {row["actor_id"] for row in bundle.scorer_labels}
    assert truth_ids.issubset(label_ids)


def test_extract_general_world_seq_for_doorway_flow() -> None:
    from pipeline.passage.training.train_doorway_flow import _extract_general_world_seq

    seq = _extract_general_world_seq(
        (42, 15.0, "crowded", "pipeline/tracking/hybrid_tracktrack.yaml", 300.0)
    )
    assert seq is not None
    assert seq["world_id"] == "gw_42"
    assert seq["in_toks"].ndim == 3
    assert seq["targets"].shape == (len(seq["tick_ts"]), 2)
