from types import SimpleNamespace

import pytest
import torch

from pipeline.runtime.tensorrt_graph import YoloCudaGraphs, _camera_shapes, copy_to_reusable_cpu


@pytest.mark.parametrize("declared,profile,expected", [
    ((-1, 3, -1, -1), ((1, 3, 320, 320), (2, 3, 640, 640), (8, 3, 1280, 1280)), (1, 2)),
    ((-1, 3, 384, 640), ((1, 3, 384, 640), (2, 3, 384, 640), (2, 3, 384, 640)), (1, 2)),
    ((2, 3, 384, 640), None, (2,)),
    ((1, 3, 640, 640), None, ()),
])
def test_graphs_capture_only_supported_camera_shapes(declared, profile, expected):
    engine = SimpleNamespace(get_tensor_shape=lambda _: declared, get_tensor_profile_shape=lambda *_: profile)
    assert _camera_shapes(engine) == tuple((batch, 3, 384, 640) for batch in expected)


def test_unqualified_shapes_and_dtypes_fall_back_before_cuda_access():
    graphs = object.__new__(YoloCudaGraphs)
    graphs._batches = {(1, 3, 4, 4): SimpleNamespace(model_input=torch.zeros(1, 3, 4, 4, dtype=torch.float16))}
    assert graphs.forward(torch.zeros(1, 3, 8, 8)) is None
    assert graphs.forward(torch.zeros(1, 3, 4, 4, dtype=torch.float32)) is None
    assert graphs.last_gpu_execution_ms is None
    assert graphs.input_buffer((1, 3, 8, 8), dtype=torch.float16) is None
    assert graphs.input_buffer((1, 3, 4, 4), dtype=torch.float32) is None
    assert graphs.input_buffer((1, 3, 4, 4), dtype=torch.float16) is graphs._batches[(1, 3, 4, 4)].model_input
    assert graphs.input_buffers()[(1, 3, 4, 4)] is graphs._batches[(1, 3, 4, 4)].model_input


def test_pose_can_capture_b4_without_expanding_the_detector_default():
    engine = SimpleNamespace(
        get_tensor_shape=lambda _: (-1, 3, 384, 640),
        get_tensor_profile_shape=lambda *_: ((1, 3, 384, 640), (4, 3, 384, 640), (4, 3, 384, 640)),
    )
    assert [shape[0] for shape in _camera_shapes(engine)] == [1, 2]
    assert [shape[0] for shape in _camera_shapes(engine, max_batch_size=4)] == [1, 2, 3, 4]


def test_captured_conversion_rejects_foreign_normalized_storage_before_cuda_access():
    graphs = object.__new__(YoloCudaGraphs)
    normalized = torch.zeros(1, 3, 4, 4)
    raw = torch.zeros(1, 4, 4, 3, dtype=torch.uint8)
    graphs._batches = {tuple(normalized.shape): SimpleNamespace(model_input=normalized, bgr_input=raw)}
    assert graphs.bgr_input_buffer(tuple(normalized.shape), dtype=normalized.dtype) is raw
    assert graphs.bgr_input_buffer((2, 3, 4, 4), dtype=normalized.dtype) is None
    assert graphs.bgr_input_buffer(tuple(normalized.shape), dtype=torch.float16) is None
    assert graphs.launch(normalized.clone()) is None


def test_reusable_output_copy_is_complete_and_preserves_buffer() -> None:
    values = torch.arange(36, dtype=torch.float32).reshape(2, 3, 6)
    storage, rows = copy_to_reusable_cpu(values, None)
    torch.testing.assert_close(storage, values, rtol=0, atol=0)
    assert rows.shape == (2, 3, 6)
    values.fill_(7)
    repeated, repeated_rows = copy_to_reusable_cpu(values, storage)
    assert repeated.data_ptr() == storage.data_ptr()
    assert (repeated_rows == 7).all()
