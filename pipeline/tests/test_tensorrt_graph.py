from types import SimpleNamespace

import pytest
import torch

from smartcampus.tensorrt_graph import YoloCudaGraphs, _camera_shapes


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
    assert graphs.input_buffer((1, 3, 8, 8), dtype=torch.float16) is None
    assert graphs.input_buffer((1, 3, 4, 4), dtype=torch.float32) is None
    assert graphs.input_buffer((1, 3, 4, 4), dtype=torch.float16) is graphs._batches[(1, 3, 4, 4)].model_input
    assert graphs.input_buffers()[(1, 3, 4, 4)] is graphs._batches[(1, 3, 4, 4)].model_input
