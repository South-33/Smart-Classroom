import torch

from pipeline.passage.experiment.orphan_negative_relearn.event_margin import (
    hard_safe, margin_loss,
)


def test_event_level_margin_preserves_true_logit_and_penalizes_false_event():
    thresholds = ((.45, .45), (.35, .35))
    logits = torch.tensor([.5, .7], requires_grad=False)
    before, _ = margin_loss(torch.zeros(2, 2), logits,
                            torch.tensor([0, 1]), torch.tensor([True, False]),
                            thresholds, weight=6)
    after, _ = margin_loss(torch.tensor([[.3, 0.], [0., -2.]]), logits,
                           torch.tensor([0, 1]), torch.tensor([True, False]),
                           thresholds, weight=6)
    assert before > after


def test_event_gate_rejects_any_truth_loss_or_new_broad_false_event():
    base = {"total": {"tp": 60, "fp": 12}, "broad": {"tp": 60, "fp": 6},
            "negative": {"fp": 6}}
    gain = {"total": {"tp": 60, "fp": 7}, "broad": {"tp": 60, "fp": 6},
            "negative": {"fp": 1}}
    assert hard_safe(base, gain, lost=0)
    assert not hard_safe(base, gain, lost=1)
    assert not hard_safe(base, {**gain, "broad": {"tp": 60, "fp": 7}}, lost=0)
