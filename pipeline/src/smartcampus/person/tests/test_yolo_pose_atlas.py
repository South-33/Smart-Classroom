from types import SimpleNamespace

import numpy as np
import torch

from smartcampus.person.yolo_pose_atlas import (
    ATLAS_MAX_PEOPLE,
    build_pose_atlas,
    map_pose_atlas_keypoints,
)


def test_atlas_packs_people_from_different_camera_frames() -> None:
    left = np.zeros((120, 160, 3), dtype=np.uint8)
    right = np.full((120, 160, 3), 220, dtype=np.uint8)
    samples = [
        (left, (20.0, 10.0, 80.0, 110.0)),
        (right, (70.0, 5.0, 150.0, 115.0)),
    ]

    atlas, transforms = build_pose_atlas(samples, atlas_size=640)

    assert atlas.shape == (640, 640, 3)
    assert len(transforms) == 2
    assert transforms[0].atlas_rect[2] <= transforms[1].atlas_rect[0]
    assert float(atlas[:, :320].mean()) < float(atlas[:, 320:].mean())


def test_atlas_can_reuse_a_caller_owned_buffer_without_changing_pixels() -> None:
    frame = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
    samples = [(frame, (20.0, 10.0, 120.0, 115.0))]
    expected, _ = build_pose_atlas(samples, atlas_size=640)
    buffer = np.empty((640, 640, 3), dtype=np.uint8)

    atlas, _ = build_pose_atlas(samples, atlas_size=640, atlas=buffer)

    assert atlas is buffer
    np.testing.assert_array_equal(atlas, expected)


def test_atlas_maps_landmarks_back_to_the_known_source_box() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    source_box = (80.0, 30.0, 200.0, 230.0)
    _atlas, transforms = build_pose_atlas([(frame, source_box)], atlas_size=640)
    transform = transforms[0]
    expected = transform.expected_atlas_box
    source_points = np.asarray(
        [[110.0, 70.0, 0.9], [150.0, 72.0, 0.8], [130.0, 92.0, 0.95]],
        dtype=np.float32,
    )
    atlas_points = source_points.copy()
    atlas_points[:, 0] = (
        (source_points[:, 0] - transform.crop_origin[0]) * transform.scale
        + transform.offset[0]
    )
    atlas_points[:, 1] = (
        (source_points[:, 1] - transform.crop_origin[1]) * transform.scale
        + transform.offset[1]
    )
    # SimpleNamespace cannot customize len(), so use a tiny concrete wrapper.
    class Boxes:
        def __init__(self) -> None:
            self.xyxy = torch.tensor([expected], dtype=torch.float32)
            self.conf = torch.tensor([0.2], dtype=torch.float32)

        def __len__(self) -> int:
            return 1

    result = SimpleNamespace(
        boxes=Boxes(),
        keypoints=SimpleNamespace(data=torch.from_numpy(atlas_points[None].copy())),
    )

    mapped = map_pose_atlas_keypoints(result, transforms)

    assert mapped[0] is not None
    restored = np.asarray(mapped[0], dtype=np.float32)
    np.testing.assert_allclose(restored[:, :2], source_points[:, :2], atol=1e-3)
    np.testing.assert_allclose(restored[:, 2], source_points[:, 2], atol=1e-6)


def test_atlas_rejects_more_than_one_forward_can_hold() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    samples = [(frame, (10.0, 10.0, 90.0, 90.0))] * (ATLAS_MAX_PEOPLE + 1)

    try:
        build_pose_atlas(samples, atlas_size=640)
    except ValueError as exc:
        assert "1..16" in str(exc)
    else:
        raise AssertionError("expected oversized atlas chunk to fail")


def test_atlas_uses_one_grid_for_sixteen_people() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    samples = [(frame, (10.0, 10.0, 90.0, 90.0))] * ATLAS_MAX_PEOPLE

    atlas, transforms = build_pose_atlas(samples, atlas_size=640)

    assert atlas.shape == (640, 640, 3)
    assert len(transforms) == 16
    assert len({transform.atlas_rect for transform in transforms}) == 16
