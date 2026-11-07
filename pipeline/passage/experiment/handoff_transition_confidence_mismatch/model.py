"""Precommitted 9401 compact transition representation.

The model keeps the 9301 anonymous compact transition token and appends exactly
one deterministic compatibility scalar:

    abs(destination_confidence - source_confidence)

No identity, tracker-ID value, cross-camera correspondence, threshold, decoder,
FIFO, state or settlement rule changes here.
"""
from __future__ import annotations

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.handoff_transition_pair_relation import run as parent


RAW_TRANSITION_DIM = 21
COMPACT_RELATION_SOURCE_INDICES = (21, 23, 25)
SOURCE_CONFIDENCE_INDEX = 1
DESTINATION_CONFIDENCE_INDEX = 11
TRANSITION_FEATURE_NAMES = (
    *parent.TRANSITION_FEATURE_NAMES[:RAW_TRANSITION_DIM],
    parent.TRANSITION_FEATURE_NAMES[21],
    parent.TRANSITION_FEATURE_NAMES[23],
    parent.TRANSITION_FEATURE_NAMES[25],
    "abs_destination_minus_source_confidence",
)


class HandoffConfidenceMismatchDirectionalModel(
    parent.HandoffPairRelationDirectionalModel
):
    """9301 compact token plus one anonymous confidence-mismatch scalar."""

    TRANSITION_DIM = len(TRANSITION_FEATURE_NAMES)

    def _transition_features_and_ambiguity(
        self,
        lifecycle_events: torch.Tensor | None,
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full, ambiguity = super()._transition_features_and_ambiguity(
            lifecycle_events, reference
        )
        confidence_mismatch = (
            full[..., DESTINATION_CONFIDENCE_INDEX : DESTINATION_CONFIDENCE_INDEX + 1]
            - full[..., SOURCE_CONFIDENCE_INDEX : SOURCE_CONFIDENCE_INDEX + 1]
        ).abs()
        compact = torch.cat(
            (
                full[..., :RAW_TRANSITION_DIM],
                *(
                    full[..., index : index + 1]
                    for index in COMPACT_RELATION_SOURCE_INDICES
                ),
                confidence_mismatch,
            ),
            dim=-1,
        )
        return compact, ambiguity


def candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    """Create the frozen 25D 9401 residual from P065 weights."""

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    model = HandoffConfidenceMismatchDirectionalModel()
    loaded = model.load_state_dict(source.state_dict(), strict=False)
    expected = {"transition_input.weight", "transition_head.weight"}
    if set(loaded.missing_keys) != expected or loaded.unexpected_keys:
        raise RuntimeError(
            f"unexpected confidence-mismatch load result: {loaded}"
        )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in expected)
    return model
