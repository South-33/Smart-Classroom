from __future__ import annotations

import cv2
import numpy as np

from smartcampus.person.personvit_tensorrt import TensorRTPersonViT


def test_personvit_resize_first_crop_is_pixel_identical_to_old_order() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    bbox = (137, 51, 1043, 697)

    old_crop = frame[bbox[1] : bbox[3], bbox[0] : bbox[2]]
    old_crop = cv2.cvtColor(old_crop, cv2.COLOR_BGR2RGB)
    old_crop = cv2.resize(old_crop, (128, 256), interpolation=cv2.INTER_LINEAR)

    optimized = TensorRTPersonViT.crop(frame, bbox)

    assert optimized.shape == (256, 128, 3)
    assert optimized.dtype == np.uint8
    assert np.array_equal(optimized, old_crop)


def test_personvit_crop_clamps_bounds_and_zero_fills_empty_box() -> None:
    frame = np.full((20, 30, 3), (1, 2, 3), dtype=np.uint8)

    crop = TensorRTPersonViT.crop(frame, (-10, -20, 40, 30))
    empty = TensorRTPersonViT.crop(frame, (9, 8, 9, 12))

    assert crop.shape == (256, 128, 3)
    assert tuple(crop[0, 0]) == (3, 2, 1)
    assert empty.shape == (256, 128, 3)
    assert not np.any(empty)
