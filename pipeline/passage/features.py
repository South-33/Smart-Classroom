"""Person observations shared by live and synthetic Passage inputs."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from pipeline.production.types import PersonTrack

PERSON_DIM = 68
_FEATURE_LOW = np.asarray((-.25, -.25, 0, 0, 0, 0, 0, *(-1, -1, 0) * 17,
                           0, 0, 0, 0, 0, 0, -1, 0, 0, 0), dtype=np.float64)
_FEATURE_HIGH = np.asarray((1.25, 1.25, 1.5, 1.5, 1.5, 2, 1, *(2, 2, 1) * 17,
                            1, 1, 1, 1, 1.5, 1, 2, 1, 1, 1), dtype=np.float64)


def scene_people_features(tracks: Sequence[PersonTrack], frame_size: tuple[int, int]) -> np.ndarray:
    """Pack the unchanged 68-D contract once for a camera's live people.

    Float64 intermediate arithmetic preserves the former scalar encoder before
    the final float32 cast. Partial/missing poses keep explicit zero landmarks.
    """
    count = len(tracks)
    output = np.zeros((count, PERSON_DIM), dtype=np.float64)
    if not count:
        return output.astype(np.float32)
    boxes = np.asarray([track.bbox for track in tracks], dtype=np.float64)
    x1, y1, x2, y2 = boxes.T
    width, height = max(1.0, float(frame_size[0])), max(1.0, float(frame_size[1]))
    bw, bh = np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)
    nw, nh = bw / width, bh / height
    output[:, :7] = np.column_stack((
        (x1 + x2) * .5 / width,
        (y1 + y2) * .5 / height,
        nw, nh,
        nw * nh, (bw / bh) / 2,
        [t.confidence for t in tracks],
    ))
    pose = np.zeros((count, 17, 3), dtype=np.float64)
    for row, track in enumerate(tracks):
        points = track.pose_keypoints
        if points is None:
            continue
        try:
            candidate = np.asarray(points[:17], dtype=np.float64)
            if candidate.ndim == 2 and candidate.shape[1] >= 3:
                pose[row, :len(candidate)] = candidate[:, :3]
                continue
        except (TypeError, ValueError):
            pass
        for joint, point in enumerate(points[:17]):
            if point is not None and len(point) >= 3:
                pose[row, joint] = point[:3]
    confidence = pose[:, :, 2].copy()
    pose[:, :, 0] = (pose[:, :, 0] - x1[:, None]) / bw[:, None]
    pose[:, :, 1] = (pose[:, :, 1] - y1[:, None]) / bh[:, None]
    pose[:, :, 2] = confidence
    pose[confidence <= 0] = 0
    output[:, 7:58] = pose.reshape(count, 51)
    for row, track in enumerate(tracks):
        stage = str(track.association_stage or "")
        cost, margin, reciprocal = track.association_cost, track.association_margin, track.association_reciprocal
        output[row, 58:] = (
            stage == "new", stage == "high", stage == "low",
            cost is not None, float(cost) if cost is not None else 0,
            margin is not None, float(margin) if margin is not None else 0,
            isinstance(reciprocal, bool), reciprocal is True, reciprocal is False,
        )
    np.clip(output, _FEATURE_LOW, _FEATURE_HIGH, out=output)
    return output.astype(np.float32)
