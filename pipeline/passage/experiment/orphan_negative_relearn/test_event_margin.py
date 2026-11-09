import torch

from pipeline.passage.experiment.orphan_negative_relearn.event_margin import (
    _PeakCaptureSettlement, hard_safe, margin_loss,
)
from pipeline.passage.scene_crossing import DecodedCrossing
from pipeline.passage.training.runtime_replay import settled_events_from_snapshot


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


def test_exact_decoded_peak_survives_support_retimestamping():
    settlement = _PeakCaptureSettlement(
        run_id="peak-test", thresholds=((.45, .45), (.35, .35)),
        peak_prominence=.2,
    )
    original_peak = DecodedCrossing(
        direction="entry", evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_750.0, confidence=.82,
    )
    settlement._emit_decoded(
        lane_index=0, decoded=original_peak, emitted_at_ms=1_750.0,
        event_timestamp_ms=725.0,
    )
    event = settled_events_from_snapshot(
        {"events": list(settlement._events)}, stream_id="peak-test",
    )[0]
    assert event.evidence_timestamps_ms == (725.0,)
    assert settlement.peak_by_event_id[event.evidence_ids[0]] == (0, original_peak)
