from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.track import YAML
from ultralytics.trackers.track_tracker import TRACKTRACK
from ultralytics.utils import IterableSimpleNamespace


ROOT = Path(__file__).resolve().parents[5]
CONFIG = ROOT / "pipeline" / "src" / "smartcampus" / "person" / "tracktrack.yaml"


def _tracker() -> TRACKTRACK:
    args = IterableSimpleNamespace(**YAML.load(str(CONFIG)))
    return TRACKTRACK(args)


def _boxes(rows: list[list[float]]) -> Boxes:
    values = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    return Boxes(values, orig_shape=(720, 960))


def _iou(a: np.ndarray, b: list[float]) -> float:
    x1, y1 = max(float(a[0]), b[0]), max(float(a[1]), b[1])
    x2, y2 = min(float(a[2]), b[2]), min(float(a[3]), b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + bb - inter
    return inter / denom if denom else 0.0


def _crossing_ids(drop_frames: int) -> tuple[dict[str, int], dict[str, int]]:
    tracker = _tracker()
    initial: dict[str, int] = {}
    final: dict[str, int] = {}

    for frame in range(24):
        ax = 100.0 + 28.0 * frame
        bx = 744.0 - 28.0 * frame
        actors = [
            ("A", [ax, 180.0, ax + 90.0, 430.0]),
            ("B", [bx, 185.0, bx + 90.0, 435.0]),
        ]
        visible = [
            (name, box)
            for name, box in actors
            if not (name == "A" and 10 <= frame < 10 + drop_frames)
        ]
        if frame % 2:
            visible.reverse()
        rows = [box + [0.88, 0.0] for _, box in visible]
        tracked = np.asarray(tracker.update(_boxes(rows), img=None), dtype=np.float32)
        if not tracked.size:
            continue
        tracked = tracked.reshape(-1, tracked.shape[-1])
        for row in tracked:
            if not visible:
                continue
            actor_index = max(
                range(len(visible)),
                key=lambda index: _iou(row[:4], visible[index][1]),
            )
            actor = visible[actor_index][0]
            track_id = int(row[4])
            if frame <= 4:
                initial.setdefault(actor, track_id)
            if frame >= 20:
                final[actor] = track_id

    return initial, final


def test_tracktrack_policy_is_identity_conservative() -> None:
    args = YAML.load(str(CONFIG))
    assert args["tracker_type"] == "tracktrack"
    assert args["with_reid"] is False
    assert args["gmc_method"] == "none"
    assert args["lost_match_thr"] == 0.0
    assert args["track_buffer"] == 45


def test_low_score_detection_recovers_but_does_not_spawn() -> None:
    tracker = _tracker()
    first = tracker.update(_boxes([[100, 100, 200, 350, 0.9, 0]]), img=None)
    assert len(first) == 1
    track_id = int(first[0, 4])

    confirmed = tracker.update(_boxes([[102, 101, 202, 351, 0.85, 0]]), img=None)
    assert len(confirmed) == 1
    assert int(confirmed[0, 4]) == track_id

    confirmed = tracker.update(_boxes([[104, 102, 204, 352, 0.82, 0]]), img=None)
    assert len(confirmed) == 1
    assert int(confirmed[0, 4]) == track_id

    recovered = tracker.update(_boxes([[106, 103, 206, 353, 0.10, 0]]), img=None)
    assert len(recovered) == 1
    assert int(recovered[0, 4]) == track_id

    empty = _tracker().update(_boxes([[400, 100, 500, 350, 0.10, 0]]), img=None)
    assert len(empty) == 0


def test_crossing_preserves_physical_ids_through_short_dropouts() -> None:
    for drop_frames in (0, 1, 2, 3, 5):
        initial, final = _crossing_ids(drop_frames)
        assert initial.keys() == {"A", "B"}
        assert final.keys() == {"A", "B"}
        assert final == initial
