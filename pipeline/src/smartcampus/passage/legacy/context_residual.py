"""Residual anonymous-camera context model for Passage lifecycle decisions."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from smartcampus.passage.legacy.context_sequence import (
    CONTEXT_STEP_DIM,
    ContextMode,
    PassageContextGRU,
)
from smartcampus.passage.track_sequence import DECISION_CONTEXT_DIM, PassageTrackGRU


class PassageContextResidualGRU(nn.Module):
    """Frozen local Passage model plus a zero-starting context correction."""

    CLASS_NAMES = PassageTrackGRU.CLASS_NAMES

    def __init__(
        self,
        local_model: PassageTrackGRU,
        *,
        context_hidden_size: int = 16,
        context_mode: ContextMode = "both",
        residual_boundary_mode: str = "both",
        freeze_local: bool = True,
    ) -> None:
        super().__init__()
        if context_hidden_size < 1:
            raise ValueError("Passage context_hidden_size must be positive")
        if context_mode not in {"both", "target_camera"}:
            raise ValueError(f"unsupported Passage context mode: {context_mode!r}")
        if residual_boundary_mode not in {"both", "start_only"}:
            raise ValueError(
                f"unsupported Passage residual boundary mode: {residual_boundary_mode!r}"
            )
        self.local_model = local_model
        self.hidden_size = int(local_model.hidden_size)
        self.decision_head = str(local_model.decision_head)
        self.context_hidden_size = int(context_hidden_size)
        self.context_mode = context_mode
        self.residual_boundary_mode = residual_boundary_mode
        self.freeze_local = bool(freeze_local)
        self.context_gru = nn.GRU(
            input_size=CONTEXT_STEP_DIM,
            hidden_size=self.context_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        residual_input_size = (
            self.context_hidden_size + DECISION_CONTEXT_DIM + len(self.CLASS_NAMES)
        )
        self.residual_head = nn.Linear(residual_input_size, len(self.CLASS_NAMES))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)
        if self.freeze_local:
            for parameter in self.local_model.parameters():
                parameter.requires_grad_(False)

    def forward(
        self,
        sequences: torch.Tensor,
        lengths: torch.Tensor | Sequence[int],
        *,
        decision_context: torch.Tensor | Sequence[Sequence[float]],
        context_sequences: torch.Tensor,
        context_lengths: torch.Tensor | Sequence[int],
    ) -> torch.Tensor:
        base_logits = self.local_model(
            sequences,
            lengths,
            decision_context=decision_context,
        )
        context_encoded = PassageContextGRU._encode(
            self.context_gru,
            context_sequences,
            context_lengths,
            input_dim=CONTEXT_STEP_DIM,
            name="context",
        )
        context = torch.as_tensor(
            decision_context,
            dtype=sequences.dtype,
            device=sequences.device,
        )
        if context.ndim != 2 or context.shape != (sequences.shape[0], DECISION_CONTEXT_DIM):
            raise ValueError(
                f"expected [batch, {DECISION_CONTEXT_DIM}] decision context, got {tuple(context.shape)}"
            )
        residual_input = torch.cat((context_encoded, context, base_logits.detach()), dim=1)
        residual = self.residual_head(residual_input)
        if self.residual_boundary_mode == "start_only":
            residual = residual * context[:, 0:1]
        return base_logits + residual


__all__ = ["PassageContextResidualGRU"]
