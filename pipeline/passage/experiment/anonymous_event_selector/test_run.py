from types import SimpleNamespace

import torch

from pipeline.passage.experiment.anonymous_event_selector.run import (
    FEATURE_DIM,
    AnonymousEventSelector,
    collate,
    criterion,
    event_descriptors,
    frozen_scene_hidden,
    select_competing_group,
)
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.settlement import SettledEvent


def _event(direction: str, emitted: float, *, lane: str = "primary"):
    return SettledEvent("world", direction, emitted,
                        (f"world:joint-scene:{lane}:1:0",),
                        (emitted - 600,), "single")


def _scene():
    return SimpleNamespace(
        people=torch.zeros((51, 2, 8, 93)),
        people_mask=torch.zeros((51, 2, 8), dtype=torch.bool),
        camera_meta=torch.zeros((51, 2, 4)),
        timestamps_ms=torch.arange(51, dtype=torch.float64) * 100,
    )


def test_frozen_hidden_matches_both_p065_directional_heads():
    model, _, _ = load_scene_crossing_checkpoint(
        "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
    )
    model.eval()
    example = _scene()
    hidden = frozen_scene_hidden(model, example, torch.device("cpu"))
    with torch.inference_mode():
        logits = model(example.people.unsqueeze(0),
                       example.people_mask.unsqueeze(0),
                       example.camera_meta.unsqueeze(0))[0]
        recovered = torch.stack((
            model.head(hidden[:, 0]).reshape(51, 2, 2)[:, 0, :],
            model.exit_expert.head(hidden[:, 1]).reshape(51, 2, 2)[:, 1, :],
        ), dim=1)
    assert tuple(hidden.shape) == (51, 2, 96)
    assert torch.allclose(recovered, logits, atol=1e-6, rtol=0)


def test_event_descriptors_are_anonymous_and_include_competition_and_lanes():
    example = _scene()
    hidden = torch.randn(51, 2, 96)
    frames = torch.zeros((51, 46))
    frames[:, 40:44] = torch.tensor((.2, .3, .6, .7))
    group = (_event("exit", 2400), _event("exit", 2800, lane="overflow"))
    descriptors = event_descriptors(example, hidden, group, frames)
    assert tuple(descriptors.shape) == (2, FEATURE_DIM)
    assert descriptors[:, 0].tolist() == [1, 1]
    assert descriptors[:, 1].tolist() == [0, 1]
    assert descriptors[0, 6] < 3.0  # next competing same-direction event
    assert descriptors[1, 5] < 3.0  # prior competing same-direction event
    assert torch.allclose(descriptors[0, 22:118], hidden[24, 1])
    assert torch.allclose(descriptors[0, 118:214], hidden[18, 1])


def test_set_attention_can_select_none_and_is_permutation_equivariant():
    torch.manual_seed(14)
    sample = (torch.randn(3, FEATURE_DIM), torch.tensor((1., 0., 1.)))
    another = (torch.randn(1, FEATURE_DIM), torch.tensor((0.,)))
    x, targets, mask = collate((sample, another))
    model = AnonymousEventSelector()
    logits = model(x, mask)
    reordered = x.clone()
    reordered[0, :3] = x[0, [2, 0, 1]]
    new_logits = model(reordered, mask)
    assert tuple(logits.shape) == (2, 3)
    assert torch.allclose(new_logits[0], logits[0, [2, 0, 1]], atol=1e-6)
    assert mask.tolist() == [[True, True, True], [True, False, False]]
    loss = criterion(logits, targets, mask, x)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_isolated_true_event_is_never_vetoed_even_with_zero_score():
    entry = _event("entry", 2000)
    assert select_competing_group((entry,), torch.tensor([0.0]),
                                  confidence=.8, margin=.1) == (entry,)


def test_competing_events_need_clear_direction_specific_score_gap():
    first, second = _event("exit", 2000), _event("exit", 2200, lane="overflow")
    pair = (first, second)
    assert select_competing_group(pair, torch.tensor([.90, .20]),
                                  confidence=.65, margin=.3) == (first,)
    assert select_competing_group(pair, torch.tensor([.52, .48]),
                                  confidence=.65, margin=.3) == pair
    # Different directions cannot suppress one another even in the same group.
    mixed = (first, _event("entry", 2200))
    assert select_competing_group(mixed, torch.tensor([.90, .02]),
                                  confidence=.65, margin=.3) == mixed


def test_very_long_groups_abstain_instead_of_waiting_indefinitely():
    group = (_event("exit", 1000), _event("exit", 7500))
    assert select_competing_group(group, torch.tensor([.90, .01]),
                                  confidence=.8, margin=.1) == group
