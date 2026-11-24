import cv2
import numpy as np
import pytest
import torch

from pipeline.passage.benchmark.mask_observations import pack
from pipeline.passage.benchmark.mask_state_rows import (
    audit_credits,
    ideal_tracks,
    make_track,
    observation_rows,
    runtime_tracks,
)


def test_runtime_rows_preserve_unknown_and_duplicate_predictions(tmp_path):
    known = np.zeros((4, 4), dtype=bool)
    known[:2, :2] = True
    unknown = np.zeros_like(known)
    unknown[2:, 2:] = True
    assert cv2.imwrite(str(tmp_path / "truth.png"), known.astype(np.uint8) * 255)
    data = dict(
        shape=np.array([4, 4]),
        rows=[dict(role="inside", source_frame=i, timestamp_ms=i*125) for i in range(2)],
        offsets=np.array([0, 3, 3]),
        masks=np.stack([pack(known), pack(known), pack(unknown)]),
        boxes=np.zeros((3, 4), np.float32),
        confidence=np.array([.6, .9, .8], np.float32),
    )
    rows = observation_rows(data)
    credits = audit_credits(data, [
        dict(role="inside", source_frame=0, actor_id="actor", path="truth.png"),
    ], tmp_path)
    assert [r["index"] for r in rows] == [0, 1, 2]
    assert all("actor_id" not in r and "label" not in r for r in rows)
    assert credits == [("actor", 1.0), ("actor", 1.0), (None, 0.0)]
    ideal = ideal_tracks(rows, credits, [dict(role="inside", actor_id="actor", label=1)])
    assert len(ideal) == 1
    assert torch.equal(ideal[0]["features"], rows[1]["features"].unsqueeze(0))
    assert len(runtime_tracks(rows, [[0], [1], [2]])) == 3
    with pytest.raises(ValueError, match="partition"):
        runtime_tracks(rows, [[0], [1]])
    with pytest.raises(ValueError, match="partition"):
        runtime_tracks(rows, [[0], [1], [2, 2]])
    with pytest.raises(ValueError, match="timestamp"):
        runtime_tracks(rows, [[0, 1], [2]])


def test_track_order_and_camera_boundary():
    rows = [dict(role="outside", timestamp_ms=t, features=torch.zeros(18)) for t in (125, 0)]
    track = make_track(rows, [0, 1])
    assert track["timestamps_ms"].tolist() == [0, 125]
    with pytest.raises(ValueError, match="index"):
        make_track(rows, [-1])
    rows[1]["role"] = "inside"
    with pytest.raises(ValueError, match="same-camera"):
        make_track(rows, [0, 1])
