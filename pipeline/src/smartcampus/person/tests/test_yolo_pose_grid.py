from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from smartcampus.person.yolo_pose_grid import (
    GRID_MAX_DETECTIONS,
    GRID_MAX_PEOPLE,
    GRID_PERSON_CONFIDENCE,
    YoloPoseGridRunner,
    build_pose_grid,
    decode_end2end_pose_rows,
    map_pose_grid_arrays,
    map_pose_grid_keypoints,
)


def test_grid_packs_people_from_different_camera_frames() -> None:
    left = np.zeros((120, 160, 3), dtype=np.uint8)
    right = np.full((120, 160, 3), 220, dtype=np.uint8)
    samples = [
        (left, (20.0, 10.0, 80.0, 110.0)),
        (right, (70.0, 5.0, 150.0, 115.0)),
    ]

    grid, transforms = build_pose_grid(samples, grid_size=640)

    assert grid.shape == (640, 640, 3)
    assert len(transforms) == 2
    assert transforms[0].grid_rect[2] <= transforms[1].grid_rect[0]
    assert float(grid[:, :320].mean()) < float(grid[:, 320:].mean())


def test_grid_can_reuse_a_caller_owned_buffer_without_changing_pixels() -> None:
    frame = np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)
    samples = [(frame, (20.0, 10.0, 120.0, 115.0))]
    expected, _ = build_pose_grid(samples, grid_size=640)
    buffer = np.empty((640, 640, 3), dtype=np.uint8)

    grid, _ = build_pose_grid(samples, grid_size=640, grid=buffer)

    assert grid is buffer
    np.testing.assert_array_equal(grid, expected)


def test_parallel_grid_resize_matches_serial_pixels_and_transforms() -> None:
    height, width = 720, 1280
    y, x = np.indices((height, width), dtype=np.uint32)
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[..., 0] = ((x * 3 + y * 5) % 256).astype(np.uint8)
    frame[..., 1] = ((x * 7 + y * 2 + 31) % 256).astype(np.uint8)
    frame[..., 2] = ((x * 5 + y * 11 + 79) % 256).astype(np.uint8)
    samples = [
        (frame, (40.0, 50.0, 260.0, 690.0)),
        (frame, (270.0, 70.0, 470.0, 670.0)),
        (frame, (480.0, 90.0, 680.0, 650.0)),
        (frame, (690.0, 80.0, 880.0, 660.0)),
        (frame, (890.0, 100.0, 1070.0, 640.0)),
        (frame, (1080.0, 70.0, 1250.0, 675.0)),
    ]

    serial_grid, serial_transforms = build_pose_grid(samples, grid_size=640)
    parallel_buffer = np.empty_like(serial_grid)
    with ThreadPoolExecutor(max_workers=4) as executor:
        parallel_grid, parallel_transforms = build_pose_grid(
            samples,
            grid_size=640,
            grid=parallel_buffer,
            resize_executor=executor,
        )

    np.testing.assert_array_equal(parallel_grid, serial_grid)
    assert parallel_transforms == serial_transforms


def test_pinned_grid_binding_is_optional_and_reuses_the_host_tensor() -> None:
    class FakePinnedTensor:
        def __init__(self, array: np.ndarray) -> None:
            self.array = array

        def numpy(self) -> np.ndarray:
            return self.array

    class FakeTorch:
        uint8 = object()

        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.host: FakePinnedTensor | None = None

        def empty(self, shape: tuple[int, ...], *, dtype: object, pin_memory: bool) -> FakePinnedTensor:
            assert dtype is self.uint8
            assert pin_memory is True
            if self.fail:
                raise RuntimeError("pinning unavailable")
            self.host = FakePinnedTensor(np.empty(shape, dtype=np.uint8))
            return self.host

    runner = YoloPoseGridRunner.__new__(YoloPoseGridRunner)
    runner.input_size = (8, 8)
    original = np.empty((8, 8, 3), dtype=np.uint8)
    runner._grid = original
    runner._pinned_grid_tensor = None

    unavailable = FakeTorch(fail=True)
    runner._try_bind_pinned_grid(unavailable)
    assert runner._grid is original
    assert runner._pinned_grid_tensor is None

    available = FakeTorch()
    runner._try_bind_pinned_grid(available)
    assert runner._pinned_grid_tensor is available.host
    assert np.shares_memory(runner._grid, available.host.array)
    assert runner._grid.shape == original.shape


def test_prepared_input_keeps_the_same_rgb_and_range_with_host_tensor() -> None:
    runner = YoloPoseGridRunner.__new__(YoloPoseGridRunner)
    grid = np.asarray(
        [
            [[0, 10, 20], [30, 40, 50]],
            [[60, 70, 80], [90, 100, 110]],
        ],
        dtype=np.uint8,
    )
    host = torch.from_numpy(grid.copy()).unsqueeze(0)
    runner._grid = host.numpy()[0]
    runner._pinned_grid_tensor = host
    runner._prepared = {
        "uint8": torch.empty((1, 2, 2, 3), dtype=torch.uint8),
        "rgb": torch.empty((1, 3, 2, 2), dtype=torch.uint8),
        "input": torch.empty((1, 3, 2, 2), dtype=torch.float32),
        "index": torch.tensor([2, 1, 0], dtype=torch.long),
    }

    model_input = runner._prepared_model_input()

    expected = torch.from_numpy(grid[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    torch.testing.assert_close(model_input, expected)


def test_grid_maps_landmarks_back_to_the_known_source_box() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    source_box = (80.0, 30.0, 200.0, 230.0)
    _grid, transforms = build_pose_grid([(frame, source_box)], grid_size=640)
    transform = transforms[0]
    expected = transform.expected_grid_box
    source_points = np.asarray(
        [[110.0, 70.0, 0.9], [150.0, 72.0, 0.8], [130.0, 92.0, 0.95]],
        dtype=np.float32,
    )
    grid_points = source_points.copy()
    grid_points[:, 0] = (
        (source_points[:, 0] - transform.crop_origin[0]) * transform.scale
        + transform.offset[0]
    )
    grid_points[:, 1] = (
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
        keypoints=SimpleNamespace(data=torch.from_numpy(grid_points[None].copy())),
    )

    mapped = map_pose_grid_keypoints(result, transforms)

    assert mapped[0] is not None
    restored = np.asarray(mapped[0], dtype=np.float32)
    np.testing.assert_allclose(restored[:, :2], source_points[:, :2], atol=1e-3)
    np.testing.assert_allclose(restored[:, 2], source_points[:, 2], atol=1e-6)


def test_grid_rejects_more_than_one_forward_can_hold() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    samples = [(frame, (10.0, 10.0, 90.0, 90.0))] * (GRID_MAX_PEOPLE + 1)

    try:
        build_pose_grid(samples, grid_size=640)
    except ValueError as exc:
        assert "1..16" in str(exc)
    else:
        raise AssertionError("expected oversized pose grid chunk to fail")


def test_grid_uses_one_layout_for_sixteen_people() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    samples = [(frame, (10.0, 10.0, 90.0, 90.0))] * GRID_MAX_PEOPLE

    grid, transforms = build_pose_grid(samples, grid_size=640)

    assert grid.shape == (640, 640, 3)
    assert len(transforms) == 16
    assert len({transform.grid_rect for transform in transforms}) == 16


def test_decode_end2end_rows_filters_confidence_and_class() -> None:
    keypoint_count = 17
    row_shape = 6 + keypoint_count * 3

    def make_row(confidence: float, cls: float, x: float) -> np.ndarray:
        row = np.zeros(row_shape, dtype=np.float32)
        row[:4] = (x, 10.0, x + 50.0, 200.0)
        row[4] = confidence
        row[5] = cls
        row[6:] = np.arange(1, row_shape - 6 + 1, dtype=np.float32) * 0.1
        return row

    rows = np.stack(
        [
            make_row(0.9, 0.0, 100.0),
            make_row(0.005, 0.0, 200.0),  # below confidence floor
            make_row(0.8, 3.0, 300.0),  # non-person class
            make_row(0.5, 0.0, 400.0),
        ]
    )

    box_xyxy, box_conf, points = decode_end2end_pose_rows(
        rows,
        confidence=GRID_PERSON_CONFIDENCE,
        max_detections=GRID_MAX_DETECTIONS,
    )

    assert box_xyxy.shape == (2, 4)
    np.testing.assert_allclose(box_conf, (0.9, 0.5))
    assert points.shape == (2, keypoint_count, 3)
    np.testing.assert_allclose(points[0, 0], (0.1, 0.2, 0.3))


def test_decode_end2end_rows_caps_at_max_detections_by_confidence() -> None:
    row_count = GRID_MAX_DETECTIONS + 4
    rows = np.zeros((row_count, 57), dtype=np.float32)
    rows[:, 4] = np.linspace(0.1, 0.9, row_count)
    rows[:, 5] = 0.0
    rows[:, 0] = np.arange(row_count)

    box_xyxy, _box_conf, _points = decode_end2end_pose_rows(
        rows,
        confidence=GRID_PERSON_CONFIDENCE,
        max_detections=GRID_MAX_DETECTIONS,
    )

    assert box_xyxy.shape[0] == GRID_MAX_DETECTIONS
    # The kept rows must be the highest-confidence ones: linspace rises with x,
    # so descending confidence starts at the last row.
    assert box_xyxy[0, 0] == row_count - 1


def test_map_arrays_matches_the_result_based_mapper() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    source_box = (80.0, 30.0, 200.0, 230.0)
    _grid, transforms = build_pose_grid([(frame, source_box)], grid_size=640)
    transform = transforms[0]
    expected = transform.expected_grid_box
    candidate = np.asarray(
        [
            [expected[0] - 2.0, expected[1] - 2.0, expected[2] + 2.0, expected[3] + 2.0],
            [500.0, 500.0, 600.0, 620.0],
        ],
        dtype=np.float32,
    )
    conf = np.asarray([0.42, 0.77], dtype=np.float32)
    points = np.asarray(
        [
            np.full((17, 3), 55.0, dtype=np.float32),
            np.full((17, 3), 560.0, dtype=np.float32),
        ],
        dtype=np.float32,
    )

    mapped = map_pose_grid_arrays(candidate, conf, points, transforms)

    assert len(mapped) == 1
    restored = np.asarray(mapped[0], dtype=np.float32)
    # The best tile match wins on IoU even though the other row has higher
    # confidence, and the keypoints land back in the source frame.
    assert restored.mean(axis=0)[0] < 320.0
