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

from pipeline.production.tracking.native_tracktrack import NativeTrackTrack


ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / "pipeline" / "production" / "tracking" / "tracktrack.yaml"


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
