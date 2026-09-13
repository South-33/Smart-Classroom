from __future__ import annotations

import pytest
import torch

from pipeline.validation.experiments.passage_research.archive.rejected_learning.personvit_monotonic_relation import (
    PersonViTMonotonicRelationScorer,
    relation_grids,
)
from pipeline.validation.experiments.passage_research.archive.rejected_learning.personvit_monotonic_relation_probe import (
    _training_rows,
)


def _normalized(batch: int = 4, frames: int = 4) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn(batch, frames, 384), dim=-1)


def test_monotonic_relation_is_exactly_orientation_invariant() -> None:
    torch.manual_seed(11)
    model = PersonViTMonotonicRelationScorer().eval()
    left = _normalized()
    right = _normalized()

    with torch.no_grad():
        forward = model(left, right)
        reverse = model(right, left)

    assert torch.equal(forward, reverse)


def test_relation_grids_preserve_frame_order_and_embedding_change_structure() -> None:
    torch.manual_seed(13)
    left = _normalized(batch=1)
    right = left.clone()
    ordered_appearance, ordered_motion = relation_grids(left, right)
    permuted = right[:, [0, 2, 1, 3]]
    permuted_appearance, permuted_motion = relation_grids(left, permuted)

    assert torch.allclose(torch.diagonal(ordered_appearance[0]), torch.ones(4), atol=1e-6)
    assert not torch.allclose(ordered_appearance, permuted_appearance)
    assert not torch.allclose(ordered_motion, permuted_motion)


def test_monotonic_relation_has_no_learned_embedding_projector_and_is_tiny() -> None:
    model = PersonViTMonotonicRelationScorer()
    linear_inputs = [module.in_features for module in model.modules() if isinstance(module, torch.nn.Linear)]

    assert 384 not in linear_inputs
    assert sum(parameter.numel() for parameter in model.parameters()) < 10_000


def test_monotonic_relation_requires_preregistered_four_frame_sequences() -> None:
    model = PersonViTMonotonicRelationScorer()
    with pytest.raises(ValueError, match="expected fixed sequence shape"):
        model(_normalized(frames=3), _normalized(frames=3))


def test_monotonic_training_rows_use_every_cross_identity_orientation() -> None:
    rows = _training_rows(4)

    assert tuple(rows.shape) == (16, 5)
    assert int(rows[:, 4].sum()) == 4
    negatives = rows[rows[:, 4] == 0]
    assert len(negatives) == 12
    assert torch.all(negatives[:, 0] != negatives[:, 2])
