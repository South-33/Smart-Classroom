import numpy as np
import pytest

from pipeline.passage.experiment.doorway_flow.run import (
    FLOW_SHAPE, ridge_scores, signed_tile_flow, source_features,
    score_pairs_without_split_leakage,
)


def test_signed_flow_reports_direction_and_distinguishes_from_magnitude():
    noise = np.random.default_rng(41).integers(
        0, 256, (FLOW_SHAPE[1], FLOW_SHAPE[0]), dtype=np.uint8,
    )
    right = np.roll(noise, 2, axis=1)
    left = np.roll(noise, -2, axis=1)
    flow_right = signed_tile_flow(noise, right).reshape(3, 3, 3)
    flow_left = signed_tile_flow(noise, left).reshape(3, 3, 3)
    assert float(flow_right[..., 0].sum()) > 1
    assert float(flow_left[..., 0].sum()) < -1
    assert float(flow_right[..., 2].sum()) > 1
    assert float(flow_left[..., 2].sum()) > 1


def test_still_image_has_no_flow():
    still = np.full((FLOW_SHAPE[1], FLOW_SHAPE[0]), 120, np.uint8)
    np.testing.assert_allclose(signed_tile_flow(still, still), 0, atol=1e-5)


def test_leave_pair_out_training_has_no_access_to_held_labels():
    train = np.array([[2., 0.], [-2., 0.], [3., 0.], [-3., 0.]])
    labels = np.array([1., -1., 1., -1.])
    held = np.array([[2.5, 0.], [-2.5, 0.]])
    scores = ridge_scores(train, labels, held)
    assert scores[0] > 0 > scores[1]


def test_rejects_wrong_frame_shape():
    wrong = np.zeros((60, 100), np.uint8)
    with pytest.raises(ValueError, match="fixed grayscale"):
        signed_tile_flow(wrong, wrong)


def test_source_windows_cover_six_intervals_on_both_cameras(monkeypatch):
    from pipeline.passage.experiment.doorway_flow import run

    monkeypatch.setattr(run.cv2, "imread", lambda *_args, **_kwargs: np.zeros((360, 640), np.uint8))
    monkeypatch.setattr(run, "signed_tile_flow", lambda *_args: np.ones(27, dtype=np.float32))
    manifest = {
        "fps": 15.0, "source_frames": 71,
        "images": [
            {"role": role, "source_frame": index, "path": f"{role}-{index:04}.png"}
            for role in ("inside", "outside") for index in range(71)
        ],
    }
    vector = source_features("synthetic-test", manifest, crossing_ms=2600.0)
    assert vector.shape == (2 * 6 * 3 * 3 * 3,)
    np.testing.assert_array_equal(vector, np.ones_like(vector))


def test_reserved_synthetic_check_cannot_contaminate_development_models():
    train_rows = [
        ("a", "positive", np.array([3., 0.])),
        ("a", "control", np.array([-3., 0.])),
        ("b", "positive", np.array([2., 0.])),
        ("b", "control", np.array([-2., 0.])),
    ]
    splits = {"a": "development", "b": "development",
              "held": "untouched_synthetic_check"}
    held = [
        ("held", "positive", np.array([1000., 1000.])),
        ("held", "control", np.array([-1000., -1000.])),
    ]
    changed = [
        ("held", "positive", np.array([-1000., -1000.])),
        ("held", "control", np.array([1000., 1000.])),
    ]
    first = score_pairs_without_split_leakage(train_rows + held, splits)
    second = score_pairs_without_split_leakage(train_rows + changed, splits)
    assert first[:2] == second[:2]
    assert first[0]["training_families"] == ["b"]
    assert first[1]["training_families"] == ["a"]
    assert first[2]["training_families"] == ["a", "b"]


def test_phased_world_crossing_matches_training_truth_not_raw_world_clock():
    from pipeline.passage.experiment.doorway_flow.render_aliases import _physical_pair, _world_crossings

    positive, control, truth_ms = _physical_pair(2026111917)
    events = _world_crossings(positive)
    assert len(events) == 1
    assert events[0][0] == "entry"
    assert abs(events[0][1] - truth_ms) < 0.1
    assert _world_crossings(control) == []


def test_rendered_multi_actor_geometry_rejects_independent_same_side_activity():
    from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings

    manifest = {
        "actors": [{"actor_id": "cross"}, {"actor_id": "sweep"}],
        "samples": [
            {
                "timestamp_ms": 0,
                "actors": [
                    {"actor_id": "cross", "actor_present": True, "root_m": [0, -1, 0]},
                    {"actor_id": "sweep", "actor_present": True, "root_m": [1, 0.4, 0]},
                ],
            },
            {
                "timestamp_ms": 100,
                "actors": [
                    {"actor_id": "cross", "actor_present": True, "root_m": [0, 1, 0]},
                    {"actor_id": "sweep", "actor_present": True, "root_m": [2, 0.6, 0]},
                ],
            },
        ],
    }
    assert _manifest_crossings(manifest) == [
        {"actor_id": "cross", "direction": "entry", "timestamp_ms": 50.0}
    ]
    # Do not join across a period when this physical actor is absent.
    manifest["samples"].insert(1, {
        "timestamp_ms": 50,
        "actors": [
            {"actor_id": "cross", "actor_present": False, "root_m": [0, 0, 0]},
            {"actor_id": "sweep", "actor_present": True, "root_m": [1, 0.5, 0]},
        ],
    })
    assert _manifest_crossings(manifest) == []
