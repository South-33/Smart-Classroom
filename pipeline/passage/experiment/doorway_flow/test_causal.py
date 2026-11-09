"""Guard against restoring the forbidden oracle event anchor to inference."""

import numpy as np
import pytest

from pipeline.passage.experiment.doorway_flow import causal
from pipeline.passage.experiment.doorway_flow import run


def fake_tape(*, frames=65, fps=15.0):
    index = np.arange(frames, dtype=np.float64)
    values = np.zeros((frames, 27), dtype=np.float32)
    values[:, 0] = index.astype(np.float32)
    return causal.FlowTape(
        index * 1000.0 / fps,
        {"inside": values, "outside": values * -2.0},
    )


def test_candidate_windows_require_prior_and_following_frames():
    tape = fake_tape()
    times = causal.candidate_centers(tape)
    assert all(t >= 1200 for t in times)
    assert all(t + 1200 <= tape.frame_times_ms[-1] for t in times)
    with pytest.raises(ValueError, match="unobserved future"):
        causal.candidate_features(tape, candidate_ms=tape.frame_times_ms[-1], direction="exit")
    with pytest.raises(ValueError, match="preceding frames"):
        causal.candidate_features(tape, candidate_ms=0.0, direction="exit")


def test_cross_camera_order_flips_without_identity_matching():
    tape = fake_tape()
    exit_vector = causal.candidate_features(tape, candidate_ms=2000.0, direction="exit")
    entry_vector = causal.candidate_features(tape, candidate_ms=2000.0, direction="entry")
    np.testing.assert_allclose(entry_vector[:162], exit_vector[162:])
    np.testing.assert_allclose(entry_vector[162:], exit_vector[:162])


def test_causal_scanner_uses_no_ground_truth_and_reports_emission_delay():
    times = np.array([1200., 1333.333, 1466.667, 1600., 1733.333, 1866.667])
    scores = np.array([-0.2, 0.5, 0.7, 0.3, 0.9, 0.9])
    events = causal.emit_causal_events(times, scores)
    assert len(events) == 1
    assert events[0]["timestamp_ms"] == 1333.333
    assert events[0]["emitted_at_ms"] == 2533.333
    assert causal.event_credit(events, truth_ms=1450.0) == {
        "tp": 1, "fp": 0, "fn": 0,
    }
    assert causal.event_credit(events, truth_ms=None) == {
        "tp": 0, "fp": 1, "fn": 0,
    }


def test_fitting_requires_an_event_and_a_background_class():
    with pytest.raises(ValueError, match="positive and negative"):
        causal.fit_event_head(np.zeros((3, 12)), np.full(3, -1.0))
    x = np.array([[3., 0.], [-3., 0.], [2., 0.], [-2., 0.]])
    y = np.array([1., -1., 1., -1.])
    model = causal.fit_event_head(x, y)
    values = model.score(np.array([[2., 0.], [-2., 0.]]))
    assert values[0] > values[1]


def test_cached_full_flow_matches_original_event_centered_extraction(monkeypatch):
    frames = 65
    fps = 15.
    manifest = {
        "fps": fps, "source_frames": frames,
        "images": [
            {"role": role, "source_frame": frame,
             "path": f"{role}-{frame:04d}.png"}
            for role in ("inside", "outside") for frame in range(frames)
        ],
    }
    def fake_imread(path, _mode):
        frame = int(str(path).split("-")[-1].split(".")[0])
        image = np.zeros((90, 160), np.uint8)
        image[30:60, frame:frame+20] = 160
        return image
    monkeypatch.setattr(causal.cv2, "imread", fake_imread)
    tape = causal.build_flow_tape("synthetic", manifest)
    center_ms = 2000.0
    original = run.source_features(
        "synthetic", manifest, crossing_ms=center_ms, direction="exit",
    )
    scanned = causal.candidate_features(
        tape, candidate_ms=center_ms, direction="exit",
    )
    np.testing.assert_allclose(scanned, original, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("case_index", [0, 3])
def test_fresh_holdout_routes_have_one_physical_entry_and_no_control_crossing(
    case_index,
):
    from pipeline.passage.experiment.doorway_flow.fresh_holdout import CASES, _physical_pair
    from pipeline.passage.experiment.doorway_flow.render_aliases import _world_crossings

    positive, control, truth_ms = _physical_pair(*CASES[case_index])
    transfers = _world_crossings(positive)
    assert len(transfers) == 1
    assert transfers[0][0] == "entry"
    assert abs(transfers[0][1] - truth_ms) < 0.1
    assert _world_crossings(control) == []
