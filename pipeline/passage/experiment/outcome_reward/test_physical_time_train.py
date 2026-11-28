"""Unit tests for physical-time mixed-cadence gradient training helpers."""

from __future__ import annotations

import torch

from pipeline.passage.experiment.outcome_reward.physical_time_train import (
    apply_input_exclusions,
    augment_training_batch,
    build_bilateral_retreat_negatives,
    build_co_occurring_entry_positives,
    build_co_occurring_exit_positives,
    build_deep_retreat_negatives,
    combine_direction_logits,
    eligible,
    extract_direction_state,
    pairwise_peak_margin_loss,
    rank_key,
    slice_direction_logits,
    zero_channel_peak_loss,
)
from pipeline.passage.scene_crossing import (
    SceneCrossingDecoder,
    SceneCrossingPhysicalTimeDirectionalModel,
)


def test_apply_input_exclusions_zeros_target_columns() -> None:
    model = SceneCrossingPhysicalTimeDirectionalModel()
    with torch.no_grad():
        model.exit_expert.person[0].weight.fill_(1.0)
    apply_input_exclusions(model, {"exit_expert.person.0.weight": [6, 68]})
    w = model.exit_expert.person[0].weight
    assert int(w[:, 6:68].count_nonzero()) == 0
    assert int(w[:, :6].count_nonzero()) > 0
    assert int(w[:, 68:].count_nonzero()) > 0


def test_eligible_enforces_per_cadence_and_negative_gates() -> None:
    base = dict(
        tp=39, fp=8, fn=35, negative_fp=8,
        cadence={"8.0": dict(tp=31, fp=4, fn=29, negative_fp=4), "15.0": dict(tp=8, fp=4, fn=6, negative_fp=4)},
    )
    good = dict(
        tp=48, fp=0, fn=26, negative_fp=0,
        cadence={"8.0": dict(tp=38, fp=0, fn=22, negative_fp=0), "15.0": dict(tp=10, fp=0, fn=4, negative_fp=0)},
    )
    bad_neg = {**good, "negative_fp": 1}
    bad_15 = {**good, "cadence": {**good["cadence"], "15.0": dict(tp=7, fp=0, fn=7, negative_fp=0)}}
    assert eligible(good, base)
    assert not eligible(bad_neg, base)
    assert not eligible(bad_15, base)
    assert rank_key(good, dict(tp=50, fp=2)) > rank_key(good, dict(tp=40, fp=2))


def test_zero_channel_peak_loss_targets_only_zero_truth_valid_peaks() -> None:
    logits = torch.full((2, 10, 2, 2), -5.0, requires_grad=True)
    targets = torch.zeros((2, 10, 2, 2))
    valid = torch.ones((2, 10), dtype=torch.bool)
    valid[0, 6:] = False
    # Batch 0, entry/primary has a positive target -> must receive zero gradient from peak loss
    targets[0, 3, 0, 0] = 1.0
    # Padded timestep has huge logit -> must be ignored
    with torch.no_grad():
        logits[0, 8, 1, 0] = 10.0
        # Valid false-positive peak on pure negative batch 1
        logits[1, 4, 0, 0] = 3.0
    loss = zero_channel_peak_loss(logits, targets, valid, topk=2, negative_scene_boost=2.0)
    loss.backward()
    assert float(logits.grad[0, :, 0, 0].abs().sum()) == 0.0
    assert float(logits.grad[0, 8, 1, 0].abs()) == 0.0
    assert float(logits.grad[1, 4, 0, 0]) > 0.0


def test_build_bilateral_retreat_negatives_are_zero_truth_multi_fps() -> None:
    exs = build_bilateral_retreat_negatives(count_per_fps=1, fps_values=(8.0, 15.0), base_seed=123)
    assert len(exs) == 2
    assert all(len(ex.truth_events) == 0 for ex in exs)
    dts = [float(ex.timestamps_ms[1] - ex.timestamps_ms[0]) for ex in exs]
    assert dts[0] > dts[1] + 20.0


def test_augment_training_batch_preserves_masked_slots_and_monotonic_time() -> None:
    p = torch.zeros((2, 12, 2, 4, 68))
    pm = torch.zeros((2, 12, 2, 4), dtype=torch.bool)
    pm[0, :8, 0, 0] = True
    ts = torch.arange(12, dtype=torch.float32).unsqueeze(0).repeat(2, 1) * 100.0
    v = torch.ones((2, 12), dtype=torch.bool)
    p2, ts2 = augment_training_batch(p, pm, ts, v, feature_jitter_std=0.02, time_jitter_ms=10.0)
    assert float(p2[~pm].abs().sum()) == 0.0
    assert float(p2[0, :8, 0, 0, :6].abs().sum()) > 0.0
    assert bool((ts2[:, 1:] >= ts2[:, :-1]).all())


def test_build_deep_retreat_negatives_are_zero_truth_multi_fps() -> None:
    exs = build_deep_retreat_negatives(count_per_fps=4, fps_values=(8.0, 15.0), base_seed=321)
    assert len(exs) == 8
    assert all(len(ex.truth_events) == 0 for ex in exs)
    assert sum(int(ex.people_mask.sum()) for ex in exs) > 200
    dts_8 = float(exs[0].timestamps_ms[1] - exs[0].timestamps_ms[0])
    dts_15 = float(exs[4].timestamps_ms[1] - exs[4].timestamps_ms[0])
    assert dts_8 > dts_15 + 20.0


def test_extract_direction_state_composes_disjoint_heads_identically() -> None:
    m_a = SceneCrossingPhysicalTimeDirectionalModel()
    m_b = SceneCrossingPhysicalTimeDirectionalModel()
    with torch.no_grad():
        for p in m_b.parameters():
            p.add_(0.25)
    e_state = extract_direction_state(m_a, "entry")
    x_state = extract_direction_state(m_b, "exit")
    assert set(e_state).isdisjoint(set(x_state))
    composed = SceneCrossingPhysicalTimeDirectionalModel()
    composed.load_state_dict({**e_state, **x_state})
    p = torch.randn((1, 8, 2, 4, composed.person[0].in_features))
    pm = torch.ones((1, 8, 2, 4), dtype=torch.bool)
    cm = torch.ones((1, 8, 2, 4), dtype=torch.float32)
    ts = torch.arange(8, dtype=torch.float32).unsqueeze(0) * 125.0
    with torch.no_grad():
        out_c = composed(p, pm, cm, timestamps_ms=ts)
        out_a = m_a(p, pm, cm, timestamps_ms=ts)
        out_b = m_b(p, pm, cm, timestamps_ms=ts)
    assert torch.allclose(out_c[:, :, 0, :], out_a[:, :, 0, :], atol=1e-6)
    assert torch.allclose(out_c[:, :, 1, :], out_b[:, :, 1, :], atol=1e-6)


def test_decoder_per_lane_thresholds_separate_entry_and_exit() -> None:
    # Primary lane threshold tuple is (t_entry, t_exit)
    dec_entry_only = SceneCrossingDecoder((0.40, 1.01), peak_prominence=0.05)
    dec_exit_only = SceneCrossingDecoder((1.01, 0.40), peak_prominence=0.05)
    frames = [(0.0, (0.05, 0.05)), (100.0, (0.60, 0.60)), (200.0, (0.05, 0.05))]
    e_ev = [ev for ts, probs in frames for ev in dec_entry_only.observe_probabilities(ts, probs)]
    x_ev = [ev for ts, probs in frames for ev in dec_exit_only.observe_probabilities(ts, probs)]
    assert [ev.direction for ev in e_ev] == ["entry"]
    assert [ev.direction for ev in x_ev] == ["exit"]


def test_zero_channel_peak_loss_negative_scenes_only_spares_positive_scene_overflow_lane() -> None:
    logits = torch.full((2, 8, 2, 2), -2.0, requires_grad=True)
    targets = torch.zeros((2, 8, 2, 2))
    valid = torch.ones((2, 8), dtype=torch.bool)
    # Scene 0 has a positive entry on primary lane 0 -> overflow lane 1 and exit lane 0 have zero truth
    targets[0, 3, 0, 0] = 1.0
    with torch.no_grad():
        logits[0, 3, 0, 1] = 2.5
        logits[0, 3, 1, 0] = 2.5
        # Scene 1 is pure negative
        logits[1, 4, 0, 0] = 2.5
        logits[1, 4, 0, 1] = 2.5
    loss = zero_channel_peak_loss(
        logits, targets, valid,
        topk=2, negative_scenes_only=True, primary_lane_only=True,
    )
    loss.backward()
    # Positive scene 0 receives zero gradient across all channels/lanes
    assert float(logits.grad[0].abs().sum()) == 0.0
    # Pure negative scene 1 receives gradient on primary lane 0, but zero on overflow lane 1
    assert float(logits.grad[1, 4, 0, 0]) > 0.0
    assert float(logits.grad[1, :, :, 1].abs().sum()) == 0.0


def test_pairwise_peak_margin_loss_separates_pos_from_pure_neg_peaks() -> None:
    logits = torch.full((2, 6, 2, 2), -3.0, requires_grad=True)
    targets = torch.zeros((2, 6, 2, 2))
    valid = torch.ones((2, 6), dtype=torch.bool)
    targets[0, 2, 0, 0] = 1.0
    with torch.no_grad():
        logits[0, 2, 0, 0] = 0.2
        logits[1, 3, 0, 0] = 0.5
    loss = pairwise_peak_margin_loss(logits, targets, valid, margin=1.0)
    loss.backward()
    # Positive peak should be pushed up (negative gradient) and negative peak pushed down (positive gradient)
    assert float(logits.grad[0, 2, 0, 0]) < 0.0
    assert float(logits.grad[1, 3, 0, 0]) > 0.0


def test_slice_and_combine_direction_logits_roundtrip() -> None:
    lg_a = [torch.randn((5, 2, 2)), torch.randn((1, 7, 2, 2))]
    lg_b = [torch.randn((5, 2, 2)), torch.randn((1, 7, 2, 2))]
    e_slice = slice_direction_logits(lg_a, "entry")
    x_slice = slice_direction_logits(lg_b, "exit")
    combined = combine_direction_logits(e_slice, x_slice)
    for c, a, b in zip(combined, lg_a, lg_b, strict=True):
        assert torch.allclose(c[..., 0, :], a[..., 0, :])
        assert torch.allclose(c[..., 1, :], b[..., 1, :])


def test_build_co_occurring_exit_positives_contain_exit_truths_across_fps() -> None:
    exs = build_co_occurring_exit_positives(count_per_fps=3, fps_values=(8.0, 15.0), base_seed=555)
    assert len(exs) == 6
    assert all(any(t.direction == "exit" for t in ex.truth_events) for ex in exs)
    assert any(any(t.direction == "entry" for t in ex.truth_events) for ex in exs)


def test_build_co_occurring_entry_positives_contain_entry_truths_across_fps() -> None:
    exs = build_co_occurring_entry_positives(count_per_fps=3, fps_values=(8.0, 15.0), base_seed=777)
    assert len(exs) == 6
    assert all(any(t.direction == "entry" for t in ex.truth_events) for ex in exs)
    assert any(any(t.direction == "exit" for t in ex.truth_events) for ex in exs)
