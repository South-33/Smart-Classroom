import json

import numpy as np
import pytest

from pipeline.passage.benchmark.mask_observations import pack, read_cache, unpack


def test_binary_mask_roundtrip_with_padding():
    mask = np.array([[True, False, True], [False, True, False], [True, True, False]])
    assert np.array_equal(mask, unpack(pack(mask), mask.shape))


def test_cache_preserves_empty_frames_and_checks_binding(tmp_path):
    path = tmp_path / "observations.npz"
    mask = np.array([[True, False], [False, True]])
    binding = {"source_sha256": "source", "model_sha256": "model"}
    rows = [{"source_frame": 0}, {"source_frame": 1}, {"source_frame": 2}]
    np.savez_compressed(path, binding=json.dumps(binding), shape=[2, 2],
                        offsets=[0, 0, 1, 1], masks=[pack(mask)],
                        boxes=[[0, 0, 2, 2]], confidence=[.9])
    data = read_cache(path, binding, rows)
    assert data["rows"] == rows
    assert data["offsets"].tolist() == [0, 0, 1, 1]
    assert np.array_equal(unpack(data["masks"][0], mask.shape), mask)
    with pytest.raises(ValueError, match="binding"):
        read_cache(path, {**binding, "model_sha256": "other"}, rows)
    with pytest.raises(ValueError, match="dimensions"):
        read_cache(path, binding, rows[:-1])


def test_invalid_offsets_rejected(tmp_path):
    path = tmp_path / "observations.npz"
    np.savez_compressed(path, binding="{}", shape=[2, 2], offsets=[0, 2, 1],
                        masks=[[1]], boxes=[[0, 0, 2, 2]], confidence=[.9])
    with pytest.raises(ValueError, match="dimensions"):
        read_cache(path, {}, [{}, {}])
