"""Seeded reward-weighted parameter updates; rewards and scoring stay with the caller.

The learning rate includes the usual inverse-noise-scale factor, as in
Algorithm 2 of https://arxiv.org/html/2509.24372v3. No optimizer state or model
copy is hidden here. The caller owns parameter exclusions and causal buffers.
"""
import math
from collections.abc import Sequence

import torch


def parameter_vector(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()]).clone()


@torch.no_grad()
def restore_parameters(model: torch.nn.Module, values: torch.Tensor) -> None:
    if values.ndim != 1 or sum(p.numel() for p in model.parameters()) != values.numel():
        raise ValueError('parameter vector size differs')
    offset = 0
    for p in model.parameters():
        p.copy_(values[offset:offset+p.numel()].view_as(p))
        offset += p.numel()


def seeded_noise(seed: int, mask: torch.Tensor) -> torch.Tensor:
    """Generate one reproducible FP32 noise direction with explicit exclusions."""
    rng = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randn(mask.numel(), generator=rng, dtype=torch.float32).to(mask.device)*mask


def reward_weighted_step(parent: torch.Tensor, rewards: Sequence[float],
                         seeds: Sequence[int], mask: torch.Tensor,
                         learning_rate: float) -> torch.Tensor:
    """Return a new parent; tied rewards leave it unchanged without dividing by zero."""
    if (not rewards or len(rewards) != len(seeds) or parent.ndim != 1
            or parent.shape != mask.shape or parent.device != mask.device
            or not math.isfinite(learning_rate) or learning_rate < 0):
        raise ValueError('invalid population, mask or learning rate')
    scores = torch.tensor(rewards, dtype=torch.float64)
    if not torch.isfinite(scores).all():
        raise ValueError('nonfinite reward')
    spread = scores.std(unbiased=False)
    if spread <= 1e-12:
        return parent.clone()
    normalized = (scores-scores.mean())/spread
    step = torch.zeros_like(parent)
    for seed, weight in zip(seeds, normalized, strict=True):
        step.add_(seeded_noise(seed, mask), alpha=float(weight)*learning_rate/len(seeds))
    return parent+step
