import pytest

from pipeline.passage.experiment.local_motion_transfer.viewpoint_diversity_fit import (
    DEVELOPMENT_GATE, OLD_GATE, passes,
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
