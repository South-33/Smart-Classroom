import pytest
import torch

from pipeline.passage.experiment.local_motion_transfer.paired_difference_fit import (
    contrastive_difference_loss, passed, split_pairs,
)


def test_pairwise_loss_demands_difference_only_where_physical_truth_differs():
    shared = contrastive_difference_loss(
        torch.tensor([6.]), torch.tensor([6.]),
        torch.ones(1), torch.ones(1))
    changed = contrastive_difference_loss(
        torch.tensor([6.]), torch.tensor([-6.]),
        torch.ones(1), torch.zeros(1))
    incorrectly_shared = contrastive_difference_loss(
        torch.tensor([6.]), torch.tensor([6.]),
        torch.ones(1), torch.zeros(1))
    assert shared.item() < 1e-8
    assert changed.item() < incorrectly_shared.item()


def test_pairwise_development_gate_rejects_false_events():
    assert passed({"tp": 5, "fp": 0}, {"min_tp": 5, "max_fp": 0})
    assert not passed({"tp": 6, "fp": 1}, {"min_tp": 5, "max_fp": 0})


def test_missing_pair_cannot_be_validated():
    class Scene:
        family = "only-one"
        arm = "positive"

    with pytest.raises(ValueError, match="twelve complete"):
        split_pairs([Scene()])
