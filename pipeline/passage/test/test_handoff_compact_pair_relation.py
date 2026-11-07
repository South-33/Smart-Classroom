from __future__ import annotations

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_compact_pair_relation import model as compact
from pipeline.passage.experiment.handoff_transition_pair_relation import run as parent


def _lifecycle() -> torch.Tensor:
    steps = 4
    lifecycle = torch.zeros(1, steps, parent.DISPERSION_LIFECYCLE_DIM)
    shaped = lifecycle.reshape(
        1,
        steps,
        len(live.CAMERA_ROLES),
        len(live.LIFECYCLE_EVENT_KINDS),
        parent.DISPERSION_FEATURES_PER_BUCKET,
    )
    inside = live.CAMERA_ROLES.index("inside")
    outside = live.CAMERA_ROLES.index("outside")
    loss = live.LIFECYCLE_EVENT_KINDS.index("loss")
    birth = live.LIFECYCLE_EVENT_KINDS.index("birth")
    source = torch.tensor([0.125, 0.8, 0.1, 0.3, -0.2, 0.1, 0.4, 0.6, 0.3, 0.5, 0.0])
    destination = torch.tensor([0.125, 0.9, 0.2, 0.4, 0.2, 0.3, 0.7, 0.5, 0.4, 0.2, 0.0])
    shaped[0, 0, inside, loss] = source
    shaped[0, 1, outside, birth] = destination
    return lifecycle


def test_compact_pair_relation_is_strict_8801_feature_deletion() -> None:
    lifecycle = _lifecycle()
    reference = torch.zeros(1, lifecycle.shape[1], 1)
    full_model = parent.HandoffPairRelationDirectionalModel().eval()
    compact_model = compact.HandoffCompactPairRelationDirectionalModel().eval()

    full, full_gate = full_model._transition_features_and_ambiguity(lifecycle, reference)
    reduced, reduced_gate = compact_model._transition_features_and_ambiguity(lifecycle, reference)
    expected = torch.cat(
        (
            full[..., :21],
            full[..., 21:22],
            full[..., 23:24],
            full[..., 25:26],
        ),
        dim=-1,
    )

    assert compact.TRANSITION_FEATURE_NAMES == (
        *parent.TRANSITION_FEATURE_NAMES[:21],
        "abs_destination_minus_source_cx",
        "abs_destination_minus_source_height",
        "abs_destination_minus_source_vh_750",
    )
    assert reduced.shape[-1] == 24
    assert torch.equal(reduced, expected)
    assert torch.equal(reduced_gate, full_gate)


def test_compact_pair_relation_keeps_p065_epoch0_and_448_trainable_parameters() -> None:
    source = live.SceneCrossingDirectionalModel().eval()
    model = compact.candidate_model(source, 2026129992).eval()
    steps = 4
    people = torch.zeros(1, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_DIM)
    mask = torch.zeros(1, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, dtype=torch.bool)
    camera = torch.zeros(1, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM)
    lifecycle = _lifecycle()

    candidate = model(people, mask, camera, lifecycle)
    baseline = live.SceneCrossingDirectionalModel.forward(model, people, mask, camera, lifecycle)

    assert torch.equal(candidate, baseline)
    assert model.transition_input.in_features == 24 + len(live.EVENT_LANES)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 448

