"""Person observations shared by live and synthetic Passage inputs."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from pipeline.runtime.types import PersonTrack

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
    if not count:
        return np.zeros((0, PERSON_DIM), dtype=np.float32)
    output = np.zeros((count, PERSON_DIM), dtype=np.float64)
    boxes = np.asarray([track.bbox for track in tracks], dtype=np.float64)
    x1, y1, x2, y2 = boxes.T
    width = float(frame_size[0]) if frame_size[0] > 1.0 else 1.0
    height = float(frame_size[1]) if frame_size[1] > 1.0 else 1.0
    bw, bh = np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)
    nw, nh = bw / width, bh / height
    output[:, 0] = (x1 + x2) * (0.5 / width)
    output[:, 1] = (y1 + y2) * (0.5 / height)
    output[:, 2] = nw
    output[:, 3] = nh
    output[:, 4] = nw * nh
    output[:, 5] = (bw / bh) * 0.5
    output[:, 6] = [t.confidence for t in tracks]
    pose_rows: list[tuple[int, object]] = []
    uniform_pose = True
    for row, track in enumerate(tracks):
        points = track.pose_keypoints
        if points is not None:
            pose_rows.append((row, points))
            if len(points) < 17:
                uniform_pose = False
    if pose_rows:
        pose = np.zeros((count, 17, 3), dtype=np.float64)
        filled = False
        if uniform_pose:
            try:
                stacked = np.asarray([pts[:17] for _r, pts in pose_rows], dtype=np.float64)
                if stacked.ndim == 3 and stacked.shape[1] == 17 and stacked.shape[2] >= 3:
                    if len(pose_rows) == count:
                        pose = stacked[:, :, :3]
                    else:
                        pose[[r for r, _pts in pose_rows]] = stacked[:, :, :3]
                    filled = True
            except (TypeError, ValueError):
                pass
        if not filled:
            for row, points in pose_rows:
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
        pose[:, :, 0] = (pose[:, :, 0] - x1[:, None]) / bw[:, None]
        pose[:, :, 1] = (pose[:, :, 1] - y1[:, None]) / bh[:, None]
        pose[pose[:, :, 2] <= 0] = 0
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
