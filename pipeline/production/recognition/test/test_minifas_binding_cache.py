from types import SimpleNamespace

import pytest

from pipeline.production.recognition.anti_spoof_tensorrt import TensorRTMiniFasRunner


def test_binding_cache_reuses_same_shape_and_rebinds_changed_shape():
    calls = []
    context = SimpleNamespace(
        set_input_shape=lambda name, shape: calls.append(("shape", name, shape)) or True,
        set_tensor_address=lambda name, address: calls.append(("address", name, address)) or True,
    )
    runner = object.__new__(TensorRTMiniFasRunner)
    runner._context = context
    runner._bound_batch_size = None
    input_tensor = SimpleNamespace(data_ptr=lambda: 111)
    output_tensor = SimpleNamespace(data_ptr=lambda: 222)
    runner._bind_batch(2, (2, 3, 80, 80), input_tensor, output_tensor)
    runner._bind_batch(2, (2, 3, 80, 80), input_tensor, output_tensor)
    assert len(calls) == 3
    runner._bind_batch(1, (1, 3, 80, 80), input_tensor, output_tensor)
    assert len(calls) == 6
    assert runner._bound_batch_size == 1


def test_binding_cache_never_caches_failed_binding():
    runner = object.__new__(TensorRTMiniFasRunner)
    runner._bound_batch_size = None
    runner._context = SimpleNamespace(
        set_input_shape=lambda *_: True,
        set_tensor_address=lambda *_: False,
    )
    tensor = SimpleNamespace(data_ptr=lambda: 1)
    with pytest.raises(RuntimeError, match="input binding"):
        runner._bind_batch(1, (1, 3, 80, 80), tensor, tensor)
    assert runner._bound_batch_size is None
