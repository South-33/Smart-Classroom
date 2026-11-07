"""Compact recall-focused variant of the frozen 8801 transition representation.

This module is intentionally model-only. It reuses the exact 8801 FIFO and
ambiguity mechanics and deletes three weak deterministic relation channels.
No fresh-seed runner is exposed until the preregistered 8801 failure gate
selects this path.
"""
from __future__ import annotations

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_pair_relation import run as parent


RAW_TRANSITION_DIM = 21
PAIR_RELATION_SOURCE_INDICES = (21, 23, 25)
TRANSITION_FEATURE_NAMES = (
    *parent.TRANSITION_FEATURE_NAMES[:RAW_TRANSITION_DIM],
    parent.TRANSITION_FEATURE_NAMES[21],
    parent.TRANSITION_FEATURE_NAMES[23],
    parent.TRANSITION_FEATURE_NAMES[25],
)


class HandoffCompactPairRelationDirectionalModel(parent.HandoffPairRelationDirectionalModel):
    """8801 with only |dcx|, |dheight| and |dvh| pair relations."""

    TRANSITION_DIM = len(TRANSITION_FEATURE_NAMES)

    def _transition_features_and_ambiguity(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full, ambiguity = super()._transition_features_and_ambiguity(
            lifecycle_events, reference
        )
        compact = torch.cat(
            (
                full[..., :RAW_TRANSITION_DIM],
                *(full[..., index : index + 1] for index in PAIR_RELATION_SOURCE_INDICES),
            ),
            dim=-1,
        )
        return compact, ambiguity


def candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    """Create the preregistered 24D candidate from frozen P065 weights."""

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = HandoffCompactPairRelationDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"transition_input.weight", "transition_head.weight"}
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(f"unexpected compact pair-relation load result: {loaded}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in expected)
    return model
