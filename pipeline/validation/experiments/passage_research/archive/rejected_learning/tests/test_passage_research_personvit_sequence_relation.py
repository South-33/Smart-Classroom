from __future__ import annotations

import torch

from pipeline.validation.experiments.passage_research.archive.rejected_learning.personvit_sequence_relation import (
    PersonViTSequenceRelationScorer,
    oriented_negative_pairs,
    unordered_identity_pairs,
)


def _normalized(batch: int, frames: int) -> torch.Tensor:
    values = torch.randn(batch, frames, 384)
    return torch.nn.functional.normalize(values, dim=-1)


def test_sequence_relation_is_orientation_invariant() -> None:
    torch.manual_seed(3)
    model = PersonViTSequenceRelationScorer().eval()
    left = _normalized(4, 3)
    right = _normalized(4, 5)
    left_lengths = torch.tensor([3, 2, 3, 1])
    right_lengths = torch.tensor([5, 4, 2, 5])

    with torch.no_grad():
        forward = model(left, left_lengths, right, right_lengths)
        reverse = model(right, right_lengths, left, left_lengths)

    assert torch.allclose(forward, reverse, atol=1e-6, rtol=1e-6)


def test_sequence_relation_ignores_padded_embedding_values() -> None:
    torch.manual_seed(7)
    model = PersonViTSequenceRelationScorer().eval()
    left = _normalized(2, 4)
    right = _normalized(2, 4)
    left_lengths = torch.tensor([2, 3])
    right_lengths = torch.tensor([3, 1])
    changed_left = left.clone()
    changed_right = right.clone()
    changed_left[0, 2:] = 1000.0
    changed_left[1, 3:] = -1000.0
    changed_right[0, 3:] = -500.0
    changed_right[1, 1:] = 500.0

    with torch.no_grad():
        baseline = model(left, left_lengths, right, right_lengths)
        changed = model(changed_left, left_lengths, changed_right, right_lengths)

    assert torch.allclose(baseline, changed, atol=1e-6, rtol=1e-6)


def test_sequence_relation_parameter_count_is_small() -> None:
    model = PersonViTSequenceRelationScorer()
    assert sum(parameter.numel() for parameter in model.parameters()) < 40_000


def test_identity_pair_enumeration_is_complete_without_self_pairs() -> None:
    assert list(unordered_identity_pairs(4)) == [
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    ]
    oriented = oriented_negative_pairs(4)
    assert len(oriented) == 12
    assert all(first != second for first, _a, second, _b in oriented)
