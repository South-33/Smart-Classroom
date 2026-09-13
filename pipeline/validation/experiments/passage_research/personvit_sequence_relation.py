"""Research-only relation model for short cross-camera PersonViT sequences.

This component answers only whether two already-observed appearance sequences
are compatible. It never receives person IDs, camera IDs, passage truth, or
passage direction. The model is symmetric under swapping the two sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


EMBEDDING_DIM = 384


@dataclass(frozen=True, slots=True)
class MarketSequenceCache:
    embeddings: torch.Tensor
    person_ids: tuple[int, ...]
    camera_ids: tuple[tuple[int, int], ...]

    @property
    def identity_count(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def frame_count(self) -> int:
        return int(self.embeddings.shape[2])


def load_market_sequence_cache(path: Path) -> MarketSequenceCache:
    with np.load(path, allow_pickle=False) as payload:
        embeddings = np.asarray(payload["embeddings"], dtype=np.float32)
        person_ids = np.asarray(payload["person_ids"], dtype=np.int64)
        camera_ids = np.asarray(payload["camera_ids"], dtype=np.int64)
    if embeddings.ndim != 4 or embeddings.shape[1] != 2 or embeddings.shape[3] != EMBEDDING_DIM:
        raise ValueError(f"unexpected PersonViT sequence shape: {embeddings.shape}")
    if person_ids.shape != (embeddings.shape[0],):
        raise ValueError("person_ids do not align with embeddings")
    if camera_ids.shape != (embeddings.shape[0], 2):
        raise ValueError("camera_ids do not align with embeddings")
    if len(set(map(int, person_ids))) != len(person_ids):
        raise ValueError("person_ids must be unique inside a component cache")
    tensor = torch.from_numpy(embeddings)
    tensor = F.normalize(tensor, p=2, dim=-1)
    return MarketSequenceCache(
        embeddings=tensor,
        person_ids=tuple(map(int, person_ids)),
        camera_ids=tuple((int(row[0]), int(row[1])) for row in camera_ids),
    )


class PersonViTSequenceRelationScorer(nn.Module):
    """Symmetric relation network over every cross-sequence token pair."""

    def __init__(self) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, 64, bias=False),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.relation = nn.Sequential(
            nn.Linear(129, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(
        self,
        left: torch.Tensor,
        left_lengths: torch.Tensor,
        right: torch.Tensor,
        right_lengths: torch.Tensor,
    ) -> torch.Tensor:
        if left.ndim != 3 or right.ndim != 3:
            raise ValueError("appearance sequences must have shape [batch, frames, embedding]")
        if left.shape[0] != right.shape[0] or left.shape[2] != EMBEDDING_DIM or right.shape[2] != EMBEDDING_DIM:
            raise ValueError("appearance sequence batch or embedding dimensions do not match")
        if torch.any(left_lengths <= 0) or torch.any(right_lengths <= 0):
            raise ValueError("appearance sequence lengths must be positive")

        left_norm = F.normalize(left, p=2, dim=-1)
        right_norm = F.normalize(right, p=2, dim=-1)
        left_projected = self.projector(left_norm)
        right_projected = self.projector(right_norm)

        left_pair = left_projected[:, :, None, :]
        right_pair = right_projected[:, None, :, :]
        raw_cosine = torch.einsum("bid,bjd->bij", left_norm, right_norm).unsqueeze(-1)
        relation_input = torch.cat(
            (
                torch.abs(left_pair - right_pair),
                left_pair * right_pair,
                raw_cosine,
            ),
            dim=-1,
        )
        relation = self.relation(relation_input)

        left_valid = torch.arange(left.shape[1], device=left.device)[None, :] < left_lengths[:, None]
        right_valid = torch.arange(right.shape[1], device=right.device)[None, :] < right_lengths[:, None]
        valid = left_valid[:, :, None] & right_valid[:, None, :]
        valid_float = valid.to(relation.dtype).unsqueeze(-1)
        count = valid_float.sum(dim=(1, 2)).clamp_min(1.0)
        mean_pool = (relation * valid_float).sum(dim=(1, 2)) / count

        masked = relation.masked_fill(~valid.unsqueeze(-1), torch.finfo(relation.dtype).min)
        max_pool = masked.flatten(1, 2).max(dim=1).values
        return self.head(torch.cat((mean_pool, max_pool), dim=-1))


def unordered_identity_pairs(identity_count: int) -> Iterator[tuple[int, int]]:
    for first in range(identity_count):
        for second in range(first + 1, identity_count):
            yield first, second


def oriented_negative_pairs(identity_count: int) -> list[tuple[int, int, int, int]]:
    """Return both camera orientations for each unordered different identity pair."""

    rows: list[tuple[int, int, int, int]] = []
    for first, second in unordered_identity_pairs(identity_count):
        rows.append((first, 0, second, 1))
        rows.append((second, 0, first, 1))
    return rows

