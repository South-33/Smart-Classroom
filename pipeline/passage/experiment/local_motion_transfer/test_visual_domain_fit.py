import pytest

from pipeline.passage.experiment.local_motion_transfer.visual_domain_fit import (
    passed, split_development,
)


def test_appearance_gate_fails_false_positive_even_with_full_recall():
    assert passed({"tp": 5, "fp": 0}, {"min_tp": 5, "max_fp": 0})
    assert not passed({"tp": 6, "fp": 1}, {"min_tp": 5, "max_fp": 0})


def test_incomplete_physical_families_cannot_enter_fit():
    with pytest.raises(ValueError, match="complete synthetic pairs"):
        split_development([], [], [])
