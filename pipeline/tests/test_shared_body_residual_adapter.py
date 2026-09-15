from __future__ import annotations

import torch

from pipeline.validation.experiments.passage_research.shared_body_residual_adapter_loso import (
    SharedBodyResidualAdapter,
    _parameter_count,
)


def test_shared_body_residual_adapter_has_frozen_small_contract() -> None:
    torch.manual_seed(7)
    adapter = SharedBodyResidualAdapter().eval()
    assert _parameter_count(adapter) == 2685

    base_logits = torch.randn(1, 5, 5)
    relations = torch.randn(1, 5, 64, 33)
    mask = torch.zeros(1, 5, 64, dtype=torch.bool)
    with torch.inference_mode():
        output = adapter(
            base_logits=base_logits,
            relations=relations,
            relation_mask=mask,
        )
    assert torch.equal(output, base_logits)


def test_shared_body_residual_adapter_is_relation_order_invariant() -> None:
    torch.manual_seed(11)
    adapter = SharedBodyResidualAdapter().eval()
    with torch.no_grad():
        adapter.residual_head.weight.fill_(0.01)
        adapter.residual_head.bias.fill_(0.02)

    base_logits = torch.randn(1, 4, 5)
    relations = torch.randn(1, 4, 64, 33)
    mask = torch.zeros(1, 4, 64, dtype=torch.bool)
    mask[:, :, :6] = True
    permutation = torch.randperm(64)

    with torch.inference_mode():
        original = adapter(
            base_logits=base_logits,
            relations=relations,
            relation_mask=mask,
        )
        permuted = adapter(
            base_logits=base_logits,
            relations=relations[:, :, permutation],
            relation_mask=mask[:, :, permutation],
        )
    torch.testing.assert_close(original, permuted, rtol=0.0, atol=1e-7)
