"""Person observations shared by live and synthetic Passage inputs."""
from __future__ import annotations

from ..types import PersonTrack

PERSON_DIM = 68

def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def scene_person_features(track: PersonTrack, frame_size: tuple[int, int]) -> list[float]:
    """Pack one live person using the exact 68-D synthetic scene contract."""

    x1, y1, x2, y2 = (float(value) for value in track.bbox)
    width = max(1.0, float(frame_size[0]))
    height = max(1.0, float(frame_size[1]))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    nw = bw / width
    nh = bh / height
    features = [
        _clip((x1 + x2) * 0.5 / width, -0.25, 1.25),
        _clip((y1 + y2) * 0.5 / height, -0.25, 1.25),
        _clip(nw, 0.0, 1.5),
        _clip(nh, 0.0, 1.5),
        _clip(nw * nh, 0.0, 1.5),
        _clip((bw / bh) / 2.0, 0.0, 2.0),
        _clip(float(track.confidence), 0.0, 1.0),
    ]

    pose = track.pose_keypoints if track.pose_keypoints is not None else ()
    for index in range(17):
        point = pose[index] if index < len(pose) else None
        if point is not None and len(point) >= 3:
            px, py, confidence = float(point[0]), float(point[1]), float(point[2])
            confidence = _clip(confidence, 0.0, 1.0)
            if confidence > 0.0:
                features.extend(
                    (
                        _clip((px - x1) / bw, -1.0, 2.0),
                        _clip((py - y1) / bh, -1.0, 2.0),
                        confidence,
                    )
                )
                continue
        features.extend((0.0, 0.0, 0.0))

    stage = str(track.association_stage or "")
    features.extend(
        (
            float(stage == "new"),
            float(stage == "high"),
            float(stage == "low"),
        )
    )
    cost = track.association_cost
    features.extend(
        (
            float(cost is not None),
            _clip(float(cost), 0.0, 1.5) if cost is not None else 0.0,
        )
    )
    margin = track.association_margin
    features.extend(
        (
            float(margin is not None),
            _clip(float(margin), -1.0, 2.0) if margin is not None else 0.0,
        )
    )
    reciprocal = track.association_reciprocal
    features.extend(
        (
            float(isinstance(reciprocal, bool)),
            float(reciprocal is True),
            float(reciprocal is False),
        )
    )
    if len(features) != PERSON_DIM:
        raise RuntimeError(f"scene person feature contract changed: {len(features)} != {PERSON_DIM}")
    return features
