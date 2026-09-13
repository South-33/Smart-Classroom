"""Order-aware cross-camera relation model for short PersonViT sequences.

The scorer consumes only normalized appearance relations and within-sequence
change structure. It does not receive person IDs, camera IDs, passage truth,
direction, or any event-state feature. Swapping the two input sequences leaves
the final margin unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


EMBEDDING_DIM = 384
FRAME_COUNT = 4


def _normalize_sequence(sequence: torch.Tensor) -> torch.Tensor:
    return F.normalize(sequence, p=2, dim=-1)


def relation_grids(left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ordered appearance and embedding-change cosine grids."""

    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("appearance sequences must have shape [batch, frames, embedding]")
    if left.shape != right.shape:
        raise ValueError("left and right sequences must have identical shapes")
    if left.shape[1] != FRAME_COUNT or left.shape[2] != EMBEDDING_DIM:
        raise ValueError(
            f"expected fixed sequence shape [batch,{FRAME_COUNT},{EMBEDDING_DIM}], got {tuple(left.shape)}"
        )

    left_norm = _normalize_sequence(left)
    right_norm = _normalize_sequence(right)
    appearance = torch.einsum("bid,bjd->bij", left_norm, right_norm)

    left_delta = F.normalize(left_norm[:, 1:] - left_norm[:, :-1], p=2, dim=-1)
    right_delta = F.normalize(right_norm[:, 1:] - right_norm[:, :-1], p=2, dim=-1)
    motion = torch.einsum("bid,bjd->bij", left_delta, right_delta)
    return appearance, motion


def _grid_summaries(grid: torch.Tensor) -> torch.Tensor:
    size = int(grid.shape[-1])
    diagonal = torch.diagonal(grid, offset=0, dim1=-2, dim2=-1).mean(dim=-1)
    upper = torch.diagonal(grid, offset=1, dim1=-2, dim2=-1).mean(dim=-1)
    lower = torch.diagonal(grid, offset=-1, dim1=-2, dim2=-1).mean(dim=-1)
    anti_diagonal = torch.diagonal(torch.flip(grid, dims=(-1,)), dim1=-2, dim2=-1).mean(dim=-1)
    row_max = grid.max(dim=-1).values.mean(dim=-1)
    column_max = grid.max(dim=-2).values.mean(dim=-1)
    global_mean = grid.mean(dim=(-2, -1))
    global_max = grid.reshape(grid.shape[0], size * size).max(dim=-1).values
    return torch.stack(
        (
            diagonal,
            upper,
            lower,
            anti_diagonal,
            row_max,
            column_max,
            global_mean,
            global_max,
        ),
        dim=-1,
    )


def _sequence_dynamics(sequence: torch.Tensor) -> torch.Tensor:
    normalized = _normalize_sequence(sequence)
    adjacent = (normalized[:, :-1] * normalized[:, 1:]).sum(dim=-1)
    step_norm = torch.linalg.vector_norm(normalized[:, 1:] - normalized[:, :-1], dim=-1)
    return torch.cat((adjacent, step_norm), dim=-1)


class PersonViTMonotonicRelationScorer(nn.Module):
    """Tiny ordered-grid scorer with exact input-orientation symmetry."""

    def __init__(self) -> None:
        super().__init__()
        self.appearance_encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=2),
            nn.GELU(),
            nn.Conv2d(8, 8, kernel_size=2),
            nn.GELU(),
        )
        self.motion_encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=2),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(92, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def oriented_features(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        appearance, motion = relation_grids(left, right)
        appearance_encoded = self.appearance_encoder(appearance.unsqueeze(1)).flatten(1)
        motion_encoded = self.motion_encoder(motion.unsqueeze(1)).flatten(1)
        dynamics = torch.cat((_sequence_dynamics(left), _sequence_dynamics(right)), dim=-1)
        return torch.cat(
            (
                appearance_encoded,
                motion_encoded,
                _grid_summaries(appearance),
                _grid_summaries(motion),
                dynamics,
            ),
            dim=-1,
        )

    def _oriented_margin(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self.head(self.oriented_features(left, right)).squeeze(-1)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        forward = self._oriented_margin(left, right)
        reverse = self._oriented_margin(right, left)
        return 0.5 * (forward + reverse)
