from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest
from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import BaseTrack
from ultralytics.trackers.track import YAML
from ultralytics.trackers.track_tracker import TRACKTRACK
from ultralytics.utils import IterableSimpleNamespace

from pipeline.tracking.native_tracktrack import (
    NativeDetectorRowFilter,
    NativeTrackTrack,
)
from pipeline.tracking.tracker import split_prepared_end2end_rows


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "pipeline" / "tracking" / "tracktrack.yaml"


pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None,
    reason="g++ is required for native TrackTrack parity tests",
)


def _config() -> object:
    return IterableSimpleNamespace(**YAML.load(str(CONFIG)))


def _boxes(rows: list[list[float]]) -> Boxes:
    values = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    return Boxes(values, orig_shape=(720, 960))


def _compare_sequence(sequence: list[list[list[float]]]) -> None:
    config = _config()
    BaseTrack.reset_id()
    baseline = TRACKTRACK(args=config)
    native = NativeTrackTrack(config)
    native.reset()
    try:
        for rows in sequence:
            boxes = _boxes(rows)
            expected = np.asarray(baseline.update(boxes, img=None), dtype=np.float32)
            expected = (
                expected.reshape(-1, 8)
                if expected.size
                else np.empty((0, 8), dtype=np.float32)
            )
            actual = native.update(boxes, img=None)
            assert np.array_equal(actual, expected)
            assert tuple(
                (int(track.track_id), bool(track.is_activated))
                for track in native.tracked_stracks
            ) == tuple(
                (int(track.track_id), bool(track.is_activated))
                for track in baseline.tracked_stracks
            )
            assert tuple(int(track.track_id) for track in native.lost_stracks) == tuple(
                int(track.track_id) for track in baseline.lost_stracks
            )
    finally:
        baseline.reset()
        native.close()


def test_production_profile_selects_native_core() -> None:
    config = _config()
    assert config.tracker_type == "tracktrack"
    assert config.native_core is True
    assert config.with_reid is False
    assert config.gmc_method == "none"
    assert config.lost_match_thr == 0.0


def test_native_core_matches_low_score_recovery() -> None:
    _compare_sequence(
        [
            [[100, 100, 200, 350, 0.90, 0]],
            [[102, 101, 202, 351, 0.85, 0]],
            [[104, 102, 204, 352, 0.82, 0]],
            [[106, 103, 206, 353, 0.10, 0]],
            [],
        ]
    )


def test_native_core_matches_crossing_with_dropout() -> None:
    sequence: list[list[list[float]]] = []
    for frame in range(24):
        ax = 100.0 + 28.0 * frame
        bx = 744.0 - 28.0 * frame
        actors = [
            ("A", [ax, 180.0, ax + 90.0, 430.0]),
            ("B", [bx, 185.0, bx + 90.0, 435.0]),
        ]
        visible = [
            box
            for name, box in actors
            if not (name == "A" and 10 <= frame < 15)
        ]
        if frame % 2:
            visible.reverse()
        sequence.append([box + [0.88, 0.0] for box in visible])
    _compare_sequence(sequence)


@pytest.mark.parametrize(("warmup", "stage"), [(0, "unconfirmed"), (2, "main")])
def test_native_reports_original_competition_after_iterative_assignment(warmup, stage) -> None:
    from pipeline.runtime.types import PersonTrack, track_association_is_ambiguous

    first = [[100, 100, 200, 350, .9, 0], [160, 100, 260, 350, .9, 0]]
    second = [[100, 100, 200, 350, .9, 0], [120, 100, 220, 350, .9, 0]]
    _compare_sequence([first] * (warmup + 1) + [second])
    native = NativeTrackTrack(_config())
    native.reset()
    try:
        native.update(_boxes(first))
        assert all(t.association_stage == "new" and t.association_cost is None for t in native.tracked_stracks)
        for _ in range(warmup):
            native.update(_boxes(first))
        native.update(_boxes(second))
        states = {t.track_id: t for t in native.tracked_stracks}
        assert states[1].association_stage == states[2].association_stage == stage
        assert states[1].association_reciprocal is True
        assert states[1].association_margin > 0
        assert states[2].association_reciprocal is False
        assert states[2].association_margin < 0
        assert states[2].association_cost >= 0
        # The native assignment stays intact; existing face-epoch protection
        # can now see that the later match originally preferred another track.
        track = PersonTrack(2, (120, 100, 220, 350), .9,
                            association_stage=states[2].association_stage,
                            association_margin=states[2].association_margin,
                            association_reciprocal=states[2].association_reciprocal)
        assert track_association_is_ambiguous(track, minimum_margin=0)
    finally:
        native.close()


def test_native_reports_confirmation_and_no_rival_without_nonfinite_json() -> None:
    import json
    from dataclasses import asdict

    native = NativeTrackTrack(_config())
    native.reset()
    try:
        native.update(_boxes([]))
        native.update(_boxes([[100, 100, 200, 350, .9, 0]]))
        native.update(_boxes([[101, 100, 201, 350, .9, 0]]))
        state = native.tracked_stracks[0]
        assert state.association_stage == "unconfirmed"
        assert state.association_reciprocal is True
        assert state.association_margin is None
        assert state.association_cost >= 0
        json.dumps(asdict(state), allow_nan=False)
    finally:
        native.close()


def test_native_reports_rejected_lost_predecessor_without_changing_assignment() -> None:
    config = _config()
    config.track_buffer = 12
    baseline = TRACKTRACK(args=config)
    native = NativeTrackTrack(config)
    BaseTrack.reset_id()
    native.reset()
    try:
        sequence = [
            [[100, 100, 200, 350, .90, 0]],
            [[102, 100, 202, 350, .90, 0]],
            [[104, 100, 204, 350, .90, 0]],
            [],
            # Enough overlap to remain a meaningful motion candidate, but far
            # enough from the lost prediction to fail the frozen match gate and
            # become a new local track.
            [[160, 100, 260, 350, .90, 0]],
            [[162, 100, 262, 350, .90, 0]],
            [[164, 100, 264, 350, .90, 0]],
        ]
        expected = actual = None
        for rows in sequence:
            boxes = _boxes(rows)
            expected = np.asarray(baseline.update(boxes, img=None), dtype=np.float32)
            expected = (
                expected.reshape(-1, 8)
                if expected.size
                else np.empty((0, 8), dtype=np.float32)
            )
            actual = native.update(boxes, img=None)
            assert np.array_equal(actual, expected)
        assert actual is not None
        new_states = [
            state for state in native.tracked_stracks
            if state.birth_predecessor_track_id is not None
        ]
        assert len(new_states) == 1
        state = new_states[0]
        assert state.birth_predecessor_track_id == 1
        assert state.birth_predecessor_cost is not None
        assert state.birth_predecessor_cost >= config.match_thresh
        # One lost predecessor and one new detection has no competing rival;
        # the public binding represents that infinite margin as None.
        assert state.birth_predecessor_margin is None
        assert state.birth_predecessor_reciprocal is True
    finally:
        baseline.reset()
        native.close()


def test_native_marks_refound_predecessor_as_nonreciprocal_diagnostic() -> None:
    config = _config()
    baseline = TRACKTRACK(args=config)
    native = NativeTrackTrack(config)
    BaseTrack.reset_id()
    native.reset()
    try:
        for rows in (
            [[100, 100, 200, 350, .90, 0]],
            [[100, 100, 200, 350, .90, 0]],
            [[100, 100, 200, 350, .90, 0]],
            [[100, 100, 200, 350, .90, 0]],
            [],
            # Track 1 is refound by the first detection. The second detection
            # also overlaps its original lost prediction and becomes a new
            # local track. Preserve that rejected candidate as diagnostics, but
            # its original-matrix reciprocity must show that the route was
            # actually preferred/consumed elsewhere.
            [[104, 100, 204, 350, .90, 0], [130, 100, 230, 350, .90, 0]],
        ):
            boxes = _boxes(rows)
            expected = np.asarray(baseline.update(boxes, img=None), dtype=np.float32)
            expected = (
                expected.reshape(-1, 8)
                if expected.size
                else np.empty((0, 8), dtype=np.float32)
            )
            actual = native.update(boxes, img=None)
            assert np.array_equal(actual, expected)

        states = {state.track_id: state for state in native.tracked_stracks}
        assert states[1].association_stage == "main"
        new_state = next(state for state in states.values() if state.track_id != 1)
        assert new_state.association_stage == "new"
        assert new_state.birth_predecessor_track_id == 1
        assert new_state.birth_predecessor_cost is not None
        assert new_state.birth_predecessor_cost < config.match_thresh
        assert new_state.birth_predecessor_margin is not None
        assert new_state.birth_predecessor_reciprocal is False
    finally:
        baseline.reset()
        native.close()


def test_native_core_bounds_retired_track_storage() -> None:
    config = _config()
    config.track_buffer = 1
    config.min_track_len = 1
    native = NativeTrackTrack(config)
    native.reset()
    try:
        for cycle in range(1_250):
            x = float((cycle % 20) * 25)
            native.update(_boxes([[x, 20, x + 20, 80, 0.90, 0]]), img=None)
            native.update(_boxes([]), img=None)
            native.update(_boxes([]), img=None)
        # Pinned TrackTrack removes a newly expired lost track from the lost
        # pool on the following update. Advance that exact cleanup step before
        # checking the durable retained state.
        native.update(_boxes([]), img=None)
        assert native.removed_count == 1000
        assert native.storage_count <= 1000
        assert native.tracked_stracks == ()
        assert native.lost_stracks == ()
    finally:
        native.close()


def _assert_filter_parity(
    rows: np.ndarray,
    *,
    confidence: float = 0.18,
    person_confidence: float = 0.05,
    person_iou: float | None = 0.78,
) -> None:
    expected_people, expected_auxiliary = split_prepared_end2end_rows(
        rows,
        confidence=confidence,
        person_confidence=person_confidence,
        person_iou=person_iou,
    )
    native = NativeDetectorRowFilter()
    actual_people, actual_auxiliary = native.filter(
        rows,
        confidence=confidence,
        person_confidence=person_confidence,
        person_iou=person_iou,
    )
    assert np.array_equal(actual_people, expected_people)
    assert np.array_equal(actual_auxiliary, expected_auxiliary)


def test_native_detector_row_filter_matches_thresholds_limits_and_stable_nms() -> None:
    rows = np.array(
        [
            [0, 0, 100, 100, 0.90, 0],
            [5, 5, 105, 105, 0.90, 0],
            [300, 20, 390, 220, 0.051, 0],
            [400, 20, 490, 220, 0.05, 0],
            [20, 20, 80, 80, 0.181, 67],
            [22, 22, 82, 82, 0.18, 63],
            [24, 24, 84, 84, 0.99, 62],
            [26, 26, 86, 86, 0.99, 5],
        ],
        dtype=np.float32,
    )
    _assert_filter_parity(rows)
    _assert_filter_parity(rows, person_iou=None)


def test_native_detector_row_filter_matches_random_production_tensors() -> None:
    rng = np.random.default_rng(20261011)
    for _ in range(250):
        rows = np.zeros((300, 6), dtype=np.float32)
        xy1 = rng.uniform(-40.0, 620.0, size=(300, 2)).astype(np.float32)
        wh = rng.uniform(0.0, 300.0, size=(300, 2)).astype(np.float32)
        rows[:, :2] = xy1
        rows[:, 2:4] = xy1 + wh
        rows[:, 4] = rng.uniform(0.0, 1.0, size=300).astype(np.float32)
        rows[:, 5] = rng.choice(
            np.array([0.0, 0.0, 0.0, 5.0, 62.0, 63.0, 67.0], dtype=np.float32),
            size=300,
        )
        _assert_filter_parity(rows)


def test_native_detector_row_filter_matches_zero_area_and_empty_rows() -> None:
    rows = np.array(
        [
            [100, 100, 100, 200, 0.8, 0],
            [100, 100, 200, 100, 0.7, 0],
            [100, 100, 100, 100, 0.6, 0],
        ],
        dtype=np.float32,
    )
    _assert_filter_parity(rows)
    _assert_filter_parity(np.empty((0, 6), dtype=np.float32))


def test_native_tracktrack_raw_numpy_rows_match_boxes_over_sequence() -> None:
    """Removing the Ultralytics Boxes wrapper must not change tracking."""
    rng = np.random.default_rng(20261012)
    sequence: list[np.ndarray] = []
    for _ in range(120):
        count = int(rng.integers(0, 12))
        rows = np.zeros((count, 6), dtype=np.float32)
        if count:
            xy1 = rng.uniform(0.0, 500.0, size=(count, 2)).astype(np.float32)
            wh = rng.uniform(20.0, 160.0, size=(count, 2)).astype(np.float32)
            rows[:, :2] = xy1
            rows[:, 2:4] = xy1 + wh
            rows[:, 4] = rng.uniform(0.05, 1.0, size=count).astype(np.float32)
        sequence.append(rows)

    def replay(*, wrap_boxes: bool) -> tuple[list[np.ndarray], tuple, tuple]:
        native = NativeTrackTrack(_config())
        outputs: list[np.ndarray] = []
        try:
            native.reset()
            for rows in sequence:
                value = _boxes(rows.tolist()) if wrap_boxes else rows.copy()
                outputs.append(native.update(value, img=None).copy())
            tracked = tuple(
                (item.track_id, item.is_activated)
                for item in native.tracked_stracks
            )
            lost = tuple(item.track_id for item in native.lost_stracks)
            return outputs, tracked, lost
        finally:
            native.close()

    boxed_outputs, boxed_tracked, boxed_lost = replay(wrap_boxes=True)
    raw_outputs, raw_tracked, raw_lost = replay(wrap_boxes=False)

    assert len(boxed_outputs) == len(raw_outputs)
    for boxed, raw in zip(boxed_outputs, raw_outputs, strict=True):
        np.testing.assert_array_equal(raw, boxed)
    assert raw_tracked == boxed_tracked
    assert raw_lost == boxed_lost
