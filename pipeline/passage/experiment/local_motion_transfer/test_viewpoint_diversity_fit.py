from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.passage.experiment.local_motion_transfer.viewpoint_diversity_fit import (
    DEVELOPMENT_GATE, OLD_GATE, passes, sampling_refs,
)


def test_zero_false_positive_preservation_gates_stay_strict():
    assert passes({"tp": 8, "fp": 0}, DEVELOPMENT_GATE)
    assert not passes({"tp": 10, "fp": 1}, DEVELOPMENT_GATE)
    assert passes({"tp": 112, "fp": 1}, OLD_GATE)
    assert not passes({"tp": 111, "fp": 0}, OLD_GATE)


def test_no_weakening_gates_through_mutation():
    with pytest.raises(TypeError):
        # No adjustable threshold should be exposed to this experiment.
        passes({"tp": 10, "fp": 1}, DEVELOPMENT_GATE, threshold=.5)


def test_repeated_sample_refs_do_not_duplicate_flow_tensors():
    a = SimpleNamespace(window=np.zeros((4, 12, 32, 12, 16), np.float32))
    b = SimpleNamespace(window=np.zeros((4, 12, 32, 12, 16), np.float32))
    refs = sampling_refs([(a, np.asarray([0, 2]), 1),
                          (b, np.asarray([1, 3]), 3)])
    assert refs.tolist() == [[0, 0], [0, 2],
                             [1, 1], [1, 3], [1, 1], [1, 3],
                             [1, 1], [1, 3]]
    assert all(refs[:, 0] >= 0)
    with pytest.raises(ValueError, match="selected causal windows"):
        sampling_refs([(a, np.asarray([], dtype=np.int32), 1)])
