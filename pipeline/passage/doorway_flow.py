"""Continuous-time zero-cap DoorwayFlow scene crossing model and streaming runtime.

Complements TrackPair by operating on continuous 15 Hz physical-time ticks over
ALL active and recently-lost tracks on both cameras (no MAX_PEOPLE=8 cap), using
doorway-focused multi-head attention pooling + a 4-layer causal dilated 1D TCN.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pipeline.passage.event_history import EVENT_HISTORY_LIMIT

from pipeline.passage.track_pair import TrackObs
from pipeline.runtime.types import PersonTrack


DOORWAY_FLOW_CHECKPOINT_VERSION = "doorway-flow-v1"
TICK_MS = 1_000.0 / 15.0  # 66.6667 ms fixed physical-time grid
MAX_SLOTS = 24
TOK_DIM = 14
META_DIM = 6
LOST_HOLD_MS = 350.0
CAUSAL_TARGET_DELAY_MS = 600.0
PEAK_CONFIRM_MS = 800.0
MIN_PEAK_SEP_MS = 1_100.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(slots=True)
class _FlowTrack:
    track_id: int
    first_ms: float
    last_ms: float
    censored_birth: bool
    first_obs: TrackObs
    prev_obs: TrackObs | None
    last_obs: TrackObs
    vx: float = 0.0
    vy: float = 0.0
    dlog_w: float = 0.0
    dlog_h: float = 0.0


class DoorwaySetPool(nn.Module):
    """Variable-size multi-head attention pooling over all tracks on one camera."""

    def __init__(self, tok_dim: int = TOK_DIM, hidden_dim: int = 64, heads: int = 2) -> None:
        super().__init__()
        self.heads = int(heads)
        self.hidden_dim = int(hidden_dim)
        self.enc = nn.Sequential(
            nn.Linear(tok_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.attn = nn.Linear(hidden_dim, heads)

    def forward(self, toks: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # toks: [..., S, TOK_DIM], mask: [..., S]
        h = self.enc(toks)
        logits = self.attn(h)  # [..., S, H]
        logits = logits.masked_fill(~mask.unsqueeze(-1), -1e4)
        w = torch.softmax(logits, dim=-2)
        any_valid = mask.any(dim=-1, keepdim=True).unsqueeze(-1).to(h.dtype)
        w = w * any_valid
        # Weighted sum per head -> [..., H, D] -> [..., H * D]
        pooled = torch.einsum("...sh,...sd->...hd", w, h)
        return pooled.reshape(*toks.shape[:-2], self.heads * self.hidden_dim)


class CausalTCNBlock(nn.Module):
    """Residual causal dilated 1D conv block."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.channels = int(channels)
        self.dilation = int(dilation)
        self.pad = 2 * int(dilation)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm1 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm2 = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        h = F.pad(x, (self.pad, 0))
        h = F.silu(self.norm1(self.conv1(h).transpose(1, 2)).transpose(1, 2))
        h = self.drop(h)
        h = F.pad(h, (self.pad, 0))
        h = F.silu(self.norm2(self.conv2(h).transpose(1, 2)).transpose(1, 2))
        return x + h

    def new_step_state(self, device: torch.device) -> tuple[deque[torch.Tensor], deque[torch.Tensor]]:
        z = torch.zeros((self.channels,), dtype=torch.float32, device=device)
        n = 2 * self.dilation + 1
        return (deque([z] * n, maxlen=n), deque([z] * n, maxlen=n))

    def step(
        self,
        x_t: torch.Tensor,
        state: tuple[deque[torch.Tensor], deque[torch.Tensor]],
    ) -> torch.Tensor:
        # Exact O(1) streaming step equivalent to forward() at the latest timestep.
        b1, b2 = state
        d = self.dilation
        b1.append(x_t)
        w1 = self.conv1.weight  # [C, C, 3]
        y1 = F.linear(b1[0], w1[:, :, 0]) + F.linear(b1[d], w1[:, :, 1]) + F.linear(b1[2 * d], w1[:, :, 2], self.conv1.bias)
        y1 = F.silu(self.norm1(y1))
        b2.append(y1)
        w2 = self.conv2.weight
        y2 = F.linear(b2[0], w2[:, :, 0]) + F.linear(b2[d], w2[:, :, 1]) + F.linear(b2[2 * d], w2[:, :, 2], self.conv2.bias)
        y2 = F.silu(self.norm2(y2))
        return x_t + y2


class DoorwayFlowModel(nn.Module):
    """Zero-cap continuous-time doorway crossing model predicting [entry, exit] logits."""

    def __init__(
        self,
        *,
        tok_hidden: int = 64,
        pool_heads: int = 2,
        tcn_channels: int = 128,
        dilations: Sequence[int] = (1, 2, 4, 8),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.tok_hidden = int(tok_hidden)
        self.pool_heads = int(pool_heads)
        self.tcn_channels = int(tcn_channels)
        self.dilations = tuple(int(d) for d in dilations)
        self.in_pool = DoorwaySetPool(TOK_DIM, tok_hidden, pool_heads)
        self.out_pool = DoorwaySetPool(TOK_DIM, tok_hidden, pool_heads)
        fused_dim = 2 * tok_hidden * pool_heads + META_DIM
        self.in_proj = nn.Sequential(
            nn.Linear(fused_dim, tcn_channels),
            nn.LayerNorm(tcn_channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [CausalTCNBlock(tcn_channels, d, dropout=dropout) for d in self.dilations]
        )
        self.head = nn.Linear(tcn_channels, 2)
        self.receptive_ticks = 1 + 4 * sum(self.dilations)

    def forward(
        self,
        in_toks: torch.Tensor,
        in_mask: torch.Tensor,
        out_toks: torch.Tensor,
        out_mask: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        # All inputs: [B, T, ...]
        p_in = self.in_pool(in_toks, in_mask)
        p_out = self.out_pool(out_toks, out_mask)
        x = self.in_proj(torch.cat((p_in, p_out, meta), dim=-1))  # [B, T, C]
        return self.forward_tcn(x)

    def encode_frame(
        self,
        in_toks: torch.Tensor,
        in_mask: torch.Tensor,
        out_toks: torch.Tensor,
        out_mask: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        # Inputs: [1, S, TOK_DIM], [1, S], ..., [1, META_DIM] -> [1, C]
        p_in = self.in_pool(in_toks, in_mask)
        p_out = self.out_pool(out_toks, out_mask)
        return self.in_proj(torch.cat((p_in, p_out, meta), dim=-1))

    def forward_tcn(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> [B, T, 2]
        h = x.transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h.transpose(1, 2))

    def new_step_state(self, device: torch.device) -> list[tuple[deque[torch.Tensor], deque[torch.Tensor]]]:
        return [blk.new_step_state(device) for blk in self.blocks]

    def step_tcn(
        self,
        x_t: torch.Tensor,
        state: list[tuple[deque[torch.Tensor], deque[torch.Tensor]]],
    ) -> torch.Tensor:
        h = x_t
        for blk, st in zip(self.blocks, state, strict=True):
            h = blk.step(h, st)
        return self.head(h)


class DoorwayFlowEnsembleModel(nn.Module):
    """Average-logit ensemble of DoorwayFlowModel members."""

    def __init__(self, members: Sequence[DoorwayFlowModel]) -> None:
        super().__init__()
        self.members = nn.ModuleList(members)
        self.receptive_ticks = int(members[0].receptive_ticks)

    def forward(
        self,
        in_toks: torch.Tensor,
        in_mask: torch.Tensor,
        out_toks: torch.Tensor,
        out_mask: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        acc = self.members[0](in_toks, in_mask, out_toks, out_mask, meta)
        for m in self.members[1:]:
            acc = acc + m(in_toks, in_mask, out_toks, out_mask, meta)
        return acc / float(len(self.members))


def _batched_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), eps=eps) * weight + bias


class _DoorwayFlowTcnStepKernel(nn.Module):
    """Frozen TorchScript kernel for the multi-member DoorwayFlow causal TCN step."""

    def __init__(self, members: Sequence[DoorwayFlowModel]) -> None:
        super().__init__()
        self.num_members = len(members)
        self.num_blocks = len(members[0].dilations)
        self.w1 = nn.ParameterList()
        self.b1 = nn.ParameterList()
        self.n1 = nn.ModuleList()
        self.w2 = nn.ParameterList()
        self.b2 = nn.ParameterList()
        self.n2 = nn.ModuleList()
        self.hw = nn.ParameterList()
        self.hb = nn.ParameterList()
        for m in members:
            for blk in m.blocks:
                w1 = torch.cat(
                    (blk.conv1.weight.detach()[:, :, 0], blk.conv1.weight.detach()[:, :, 1], blk.conv1.weight.detach()[:, :, 2]),
                    dim=1,
                ).contiguous()
                w2 = torch.cat(
                    (blk.conv2.weight.detach()[:, :, 0], blk.conv2.weight.detach()[:, :, 1], blk.conv2.weight.detach()[:, :, 2]),
                    dim=1,
                ).contiguous()
                self.w1.append(nn.Parameter(w1, requires_grad=False))
                self.b1.append(nn.Parameter(blk.conv1.bias.detach().contiguous(), requires_grad=False))
                self.n1.append(blk.norm1)
                self.w2.append(nn.Parameter(w2, requires_grad=False))
                self.b2.append(nn.Parameter(blk.conv2.bias.detach().contiguous(), requires_grad=False))
                self.n2.append(blk.norm2)
            self.hw.append(nn.Parameter(m.head.weight.detach().contiguous(), requires_grad=False))
            self.hb.append(nn.Parameter(m.head.bias.detach().contiguous(), requires_grad=False))

    def forward(
        self,
        h: torch.Tensor,
        t1_0: torch.Tensor,
        t1_1: torch.Tensor,
        t2_0: torch.Tensor,
        t2_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h: [M, C], t*_*: [M, B, C]
        # Returns: probs [2], new_b1_in [M, B, C], new_b2_in [M, B, C]
        all_b1: list[torch.Tensor] = []
        all_b2: list[torch.Tensor] = []
        logits_acc: torch.Tensor | None = None
        for mi in range(self.num_members):
            hm = h[mi]
            mb1: list[torch.Tensor] = []
            mb2: list[torch.Tensor] = []
            for bi in range(self.num_blocks):
                idx = mi * self.num_blocks + bi
                mb1.append(hm)
                y1 = F.silu(self.n1[idx](F.linear(torch.cat((t1_0[mi, bi], t1_1[mi, bi], hm), dim=0), self.w1[idx], self.b1[idx])))
                mb2.append(y1)
                y2 = F.silu(self.n2[idx](F.linear(torch.cat((t2_0[mi, bi], t2_1[mi, bi], y1), dim=0), self.w2[idx], self.b2[idx])))
                hm = hm + y2
            all_b1.append(torch.stack(mb1))
            all_b2.append(torch.stack(mb2))
            out = F.linear(hm, self.hw[mi], self.hb[mi])
            logits_acc = out if logits_acc is None else (logits_acc + out)
        assert logits_acc is not None
        probs = torch.sigmoid(logits_acc * (1.0 / float(self.num_members)))
        return probs, torch.stack(all_b1), torch.stack(all_b2)


_DF_JIT_CACHE: dict[tuple[Any, str], Any] = {}


class _BatchedDoorwayFlowStepper:
    """Pre-packed, active-token-sliced, batched-ensemble streaming engine for DoorwayFlow.

    Mathematically equivalent to looping over DoorwayFlowModel.encode_frame + step_tcn
    for each member, while replacing 72 strided F.linear calls with 8 contiguous bmm calls,
    skipping zero-padded token slots, and gating steady-state empty frames.
    """

    def __init__(
        self,
        members: Sequence[DoorwayFlowModel],
        device: torch.device,
        *,
        cache_key: str | None = None,
    ) -> None:
        self.device = device
        self.num_members = len(members)
        first = members[0]
        self.tok_hidden = first.tok_hidden
        self.pool_heads = first.pool_heads
        self.pool_out_dim = first.tok_hidden * first.pool_heads
        self.tcn_channels = first.tcn_channels
        self.dilations = tuple(first.dilations)
        self.receptive_ticks = int(first.receptive_ticks)

        def _pack_pool(attr: str) -> tuple[torch.Tensor, ...]:
            pools = [getattr(m, attr) for m in members]
            w0 = torch.stack([p.enc[0].weight.detach().T for p in pools]).to(device).contiguous()
            b0 = torch.stack([p.enc[0].bias.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            ln0_w = torch.stack([p.enc[1].weight.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            ln0_b = torch.stack([p.enc[1].bias.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            w1 = torch.stack([p.enc[3].weight.detach().T for p in pools]).to(device).contiguous()
            b1 = torch.stack([p.enc[3].bias.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            ln1_w = torch.stack([p.enc[4].weight.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            ln1_b = torch.stack([p.enc[4].bias.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            aw = torch.stack([p.attn.weight.detach().T for p in pools]).to(device).contiguous()
            ab = torch.stack([p.attn.bias.detach() for p in pools]).to(device).unsqueeze(1).contiguous()
            return w0, b0, ln0_w, ln0_b, w1, b1, ln1_w, ln1_b, aw, ab

        self._in_pool = _pack_pool("in_pool")
        self._out_pool = _pack_pool("out_pool")
        self._zero_pool = torch.zeros((self.num_members, self.pool_out_dim), dtype=torch.float32, device=device)

        self._in_proj_w = torch.stack([m.in_proj[0].weight.detach().T for m in members]).to(device).contiguous()
        self._in_proj_b = torch.stack([m.in_proj[0].bias.detach() for m in members]).to(device).contiguous()
        self._in_ln_w = torch.stack([m.in_proj[1].weight.detach() for m in members]).to(device).contiguous()
        self._in_ln_b = torch.stack([m.in_proj[1].bias.detach() for m in members]).to(device).contiguous()

        # Precompute exact embedding for an empty frame (0 inside, 0 outside, meta=0)
        zero_fused = torch.zeros((self.num_members, 1, 2 * self.pool_out_dim + META_DIM), dtype=torch.float32, device=device)
        self._empty_emb = F.silu(
            _batched_layer_norm(
                torch.bmm(zero_fused, self._in_proj_w).squeeze(1) + self._in_proj_b,
                self._in_ln_w,
                self._in_ln_b,
            )
        )

        self._blocks: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._b1: list[torch.Tensor] = []
        self._b2: list[torch.Tensor] = []
        self._p1: list[int] = []
        self._p2: list[int] = []
        for bi, d in enumerate(self.dilations):
            ring_len = 2 * d + 1
            self._blocks.append((d, ring_len))  # type: ignore[arg-type]
            self._b1.append(torch.zeros((self.num_members, ring_len, self.tcn_channels), dtype=torch.float32, device=device))
            self._b2.append(torch.zeros((self.num_members, ring_len, self.tcn_channels), dtype=torch.float32, device=device))
            self._p1.append(0)
            self._p2.append(0)

        jit_key = (cache_key if cache_key is not None else id(members[0]), str(device))
        cached_kernel = _DF_JIT_CACHE.get(jit_key)
        if cached_kernel is not None:
            self._tcn_kernel = cached_kernel
        else:
            with torch.inference_mode():
                h_ex = torch.zeros((self.num_members, self.tcn_channels), dtype=torch.float32, device=device)
                t_ex = torch.zeros((self.num_members, len(self.dilations), self.tcn_channels), dtype=torch.float32, device=device)
                self._tcn_kernel = torch.jit.optimize_for_inference(
                    torch.jit.freeze(
                        torch.jit.trace(
                            _DoorwayFlowTcnStepKernel(members).to(device).eval(),
                            (h_ex, t_ex, t_ex, t_ex, t_ex),
                            check_trace=False,
                        )
                    )
                )
                self._tcn_kernel(h_ex, t_ex, t_ex, t_ex, t_ex)
            if cache_key is not None:
                _DF_JIT_CACHE[jit_key] = self._tcn_kernel
        self._idle_ticks = 0
        self._idle_probs: tuple[float, float] | None = None
        self.last_step_inferred = True

    def _run_pool(
        self,
        toks_active: np.ndarray,
        n_valid: int,
        params: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        if n_valid <= 0:
            return self._zero_pool
        w0, b0, ln0_w, ln0_b, w1, b1, ln1_w, ln1_b, aw, ab = params
        x = torch.from_numpy(toks_active[:n_valid]).to(self.device).unsqueeze(0).expand(self.num_members, -1, -1)
        h = F.silu(_batched_layer_norm(torch.bmm(x, w0) + b0, ln0_w, ln0_b))
        h = F.silu(_batched_layer_norm(torch.bmm(h, w1) + b1, ln1_w, ln1_b))
        logits = torch.bmm(h, aw) + ab  # [M, K, H]
        w = torch.softmax(logits, dim=1)  # [M, K, H]
        pooled = torch.bmm(w.transpose(1, 2), h)  # [M, H, D]
        return pooled.reshape(self.num_members, self.pool_out_dim)

    def step(
        self,
        it: np.ndarray,
        n_in: int,
        ot: np.ndarray,
        n_out: int,
        mt: np.ndarray,
    ) -> tuple[float, float]:
        is_empty = n_in == 0 and n_out == 0
        if is_empty:
            self._idle_ticks += 1
            if self._idle_probs is not None and self._idle_ticks > self.receptive_ticks + 2:
                self.last_step_inferred = False
                return self._idle_probs
            h = self._empty_emb
        else:
            self._idle_ticks = 0
            p_in = self._run_pool(it, n_in, self._in_pool)
            p_out = self._run_pool(ot, n_out, self._out_pool)
            t_mt = torch.from_numpy(mt).to(self.device).unsqueeze(0).expand(self.num_members, -1)
            fused = torch.cat((p_in, p_out, t_mt), dim=-1).unsqueeze(1)
            h = F.silu(
                _batched_layer_norm(
                    torch.bmm(fused, self._in_proj_w).squeeze(1) + self._in_proj_b,
                    self._in_ln_w,
                    self._in_ln_b,
                )
            )

        t1_0_list: list[torch.Tensor] = []
        t1_1_list: list[torch.Tensor] = []
        t2_0_list: list[torch.Tensor] = []
        t2_1_list: list[torch.Tensor] = []
        for bi, (d, ring_len) in enumerate(self._blocks):
            p1 = self._p1[bi]
            t1_0_list.append(self._b1[bi][:, (p1 + 1) % ring_len, :])
            t1_1_list.append(self._b1[bi][:, (p1 + 1 + d) % ring_len, :])
            p2 = self._p2[bi]
            t2_0_list.append(self._b2[bi][:, (p2 + 1) % ring_len, :])
            t2_1_list.append(self._b2[bi][:, (p2 + 1 + d) % ring_len, :])
        probs_t, new_b1, new_b2 = self._tcn_kernel(
            h,
            torch.stack(t1_0_list, dim=1),
            torch.stack(t1_1_list, dim=1),
            torch.stack(t2_0_list, dim=1),
            torch.stack(t2_1_list, dim=1),
        )
        for bi, (_, ring_len) in enumerate(self._blocks):
            p1 = self._p1[bi]
            self._b1[bi][:, p1, :] = new_b1[:, bi, :]
            self._p1[bi] = (p1 + 1) % ring_len
            p2 = self._p2[bi]
            self._b2[bi][:, p2, :] = new_b2[:, bi, :]
            self._p2[bi] = (p2 + 1) % ring_len
        probs = probs_t.tolist()
        out = (float(probs[0]), float(probs[1]))
        self.last_step_inferred = True
        if is_empty and self._idle_ticks == self.receptive_ticks + 2:
            self._idle_probs = out
        return out


def save_doorway_flow_checkpoint(
    path: Path,
    *,
    model: DoorwayFlowModel | DoorwayFlowEnsembleModel,
    entry_threshold: float,
    exit_threshold: float,
    training_metadata: Mapping[str, Any] | None = None,
    physical_time_ema: bool = False,
    lost_hold_ms: float = LOST_HOLD_MS,
) -> str:
    if isinstance(model, DoorwayFlowEnsembleModel):
        base = model.members[0]
        ens_size = len(model.members)
    else:
        base = model
        ens_size = 1
    payload = {
        "checkpoint_version": DOORWAY_FLOW_CHECKPOINT_VERSION,
        "architecture": {
            "tok_hidden": base.tok_hidden,
            "pool_heads": base.pool_heads,
            "tcn_channels": base.tcn_channels,
            "dilations": list(base.dilations),
            "ensemble_size": ens_size,
            "tick_ms": TICK_MS,
            "causal_target_delay_ms": CAUSAL_TARGET_DELAY_MS,
            "physical_time_ema": bool(physical_time_ema),
            "lost_hold_ms": float(lost_hold_ms),
        },
        "thresholds": {"entry": float(entry_threshold), "exit": float(exit_threshold)},
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "training_metadata": dict(training_metadata or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return _sha256(path)


def load_doorway_flow_checkpoint(
    path: str | Path,
) -> tuple[DoorwayFlowModel | DoorwayFlowEnsembleModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("checkpoint_version") != DOORWAY_FLOW_CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported doorway flow checkpoint: {target}")
    arch = dict(payload["architecture"])
    ens_size = int(arch.get("ensemble_size", 1))
    kw = dict(
        tok_hidden=int(arch["tok_hidden"]),
        pool_heads=int(arch["pool_heads"]),
        tcn_channels=int(arch["tcn_channels"]),
        dilations=tuple(int(d) for d in arch["dilations"]),
        dropout=0.0,
    )
    if ens_size > 1:
        model: DoorwayFlowModel | DoorwayFlowEnsembleModel = DoorwayFlowEnsembleModel(
            [DoorwayFlowModel(**kw) for _ in range(ens_size)]
        )
    else:
        model = DoorwayFlowModel(**kw)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload), _sha256(target)


class DoorwayFlowFeatureBuilder:
    """Builds fixed-tick 15 Hz physical-time feature frames from arbitrary-FPS camera streams."""

    def __init__(
        self,
        *,
        physical_time_ema: bool = False,
        lost_hold_ms: float = LOST_HOLD_MS,
    ) -> None:
        self.physical_time_ema = bool(physical_time_ema)
        self.lost_hold_ms = float(lost_hold_ms)
        self._initialized: set[str] = set()
        self._tracks: dict[str, dict[int, _FlowTrack]] = {"inside": {}, "outside": {}}
        self._last_cam_ms: dict[str, float] = {}

    def observe(
        self,
        *,
        camera_role: str,
        timestamp_ms: float,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
    ) -> None:
        role = str(camera_role)
        if role not in self._tracks:
            return
        ts = float(timestamp_ms)
        first_frame = role not in self._initialized
        self._initialized.add(role)
        self._last_cam_ms[role] = max(ts, self._last_cam_ms.get(role, -1e12))
        bucket = self._tracks[role]
        fw = float(frame_size[0])
        inv_w = 1.0 / (fw if fw > 1.0 else 1.0)
        fh = float(frame_size[1])
        inv_h = 1.0 / (fh if fh > 1.0 else 1.0)
        for tr in person_tracks:
            tid = int(tr.track_id)
            x1, y1, x2, y2 = tr.bbox
            bw = x2 - x1
            bh = y2 - y1
            cx = (x1 + x2) * (0.5 * inv_w)
            cy = (y1 + y2) * (0.5 * inv_h)
            w = (bw if bw > 1.0 else 1.0) * inv_w
            h = (bh if bh > 1.0 else 1.0) * inv_h
            yb = y2 * inv_h
            obs = TrackObs(timestamp_ms=ts, cx=cx, cy=cy, w=w, h=h, y_bottom=yb)
            cur = bucket.get(tid)
            if cur is None:
                bucket[tid] = _FlowTrack(
                    track_id=tid,
                    first_ms=ts,
                    last_ms=ts,
                    censored_birth=first_frame,
                    first_obs=obs,
                    prev_obs=None,
                    last_obs=obs,
                )
            else:
                dt_s = (ts - cur.last_obs.timestamp_ms) / 1_000.0
                if dt_s > 1e-4:
                    last = cur.last_obs
                    vx = (obs.cx - last.cx) / dt_s
                    if vx < -3.0:
                        vx = -3.0
                    elif vx > 3.0:
                        vx = 3.0
                    vy = (obs.cy - last.cy) / dt_s
                    if vy < -3.0:
                        vy = -3.0
                    elif vy > 3.0:
                        vy = 3.0
                    ow = obs.w if obs.w > 1e-4 else 1e-4
                    lw = last.w if last.w > 1e-4 else 1e-4
                    dlw = math.log(ow / lw) / dt_s
                    if dlw < -3.0:
                        dlw = -3.0
                    elif dlw > 3.0:
                        dlw = 3.0
                    oh = obs.h if obs.h > 1e-4 else 1e-4
                    lh = last.h if last.h > 1e-4 else 1e-4
                    dlh = math.log(oh / lh) / dt_s
                    if dlh < -3.0:
                        dlh = -3.0
                    elif dlh > 3.0:
                        dlh = 3.0
                    if cur.prev_obs is not None:
                        alpha = (
                            1.0 - math.exp(-dt_s / 0.09618)
                            if self.physical_time_ema
                            else 0.5
                        )
                        keep = 1.0 - alpha
                        cur.vx = keep * cur.vx + alpha * vx
                        cur.vy = keep * cur.vy + alpha * vy
                        cur.dlog_w = keep * cur.dlog_w + alpha * dlw
                        cur.dlog_h = keep * cur.dlog_h + alpha * dlh
                    else:
                        cur.vx = vx
                        cur.vy = vy
                        cur.dlog_w = dlw
                        cur.dlog_h = dlh
                    cur.prev_obs = last
                    cur.last_obs = obs
                    cur.last_ms = ts

    def sample_tick(self, tick_ms: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out_pair: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
        hold_ms = self.lost_hold_ms
        for role in ("inside", "outside"):
            toks = np.zeros((MAX_SLOTS, TOK_DIM), dtype=np.float32)
            mask = np.zeros((MAX_SLOTS,), dtype=np.bool_)
            bucket = self._tracks[role]
            cam_now = self._last_cam_ms.get(role, tick_ms)
            # Prune expired tracks
            for tid in [k for k, v in bucket.items() if tick_ms - v.last_ms > hold_ms + 100.0]:
                bucket.pop(tid, None)
            # Collect active + recently-lost tracks, prioritize doorway proximity if > MAX_SLOTS
            items = list(bucket.values())
            if len(items) > MAX_SLOTS:
                # Inside doorway is left edge (cx~0); outside doorway is right edge (cx~1)
                if role == "inside":
                    items.sort(key=lambda t: t.last_obs.cx)
                else:
                    items.sort(key=lambda t: -t.last_obs.cx)
                items = items[:MAX_SLOTS]
            born_pulse = 0.0
            lost_pulse = 0.0
            for i, tr in enumerate(items):
                o = tr.last_obs
                aspect = max(0.0, min(2.0, (o.w / max(o.h, 1e-3)) / 2.0))
                age_s = max(0.0, (tick_ms - tr.first_ms) / 1_000.0)
                is_born = 0.0 if tr.censored_birth else math.exp(-age_s / 0.45)
                since_seen_ms = max(0.0, min(tick_ms, cam_now) - tr.last_ms)
                is_lost = 1.0 if (120.0 <= since_seen_ms <= hold_ms) else 0.0
                dx_b = max(-1.5, min(1.5, o.cx - tr.first_obs.cx))
                dlh_b = max(-2.5, min(2.5, math.log(max(o.h, 1e-4) / max(tr.first_obs.h, 1e-4))))
                toks[i] = (
                    o.cx, o.cy, o.w, o.h, o.y_bottom, aspect,
                    tr.vx, tr.vy, tr.dlog_w, tr.dlog_h,
                    is_born, is_lost, dx_b, dlh_b,
                )
                mask[i] = True
                if is_born > born_pulse:
                    born_pulse = is_born
                if is_lost > lost_pulse:
                    lost_pulse = is_lost
            out_pair.append((toks, mask, 1.0 if items else 0.0, born_pulse, lost_pulse))
        meta = np.asarray(
            (out_pair[0][2], out_pair[1][2], out_pair[0][3], out_pair[1][3], out_pair[0][4], out_pair[1][4]),
            dtype=np.float32,
        )
        return out_pair[0][0], out_pair[0][1], out_pair[1][0], out_pair[1][1], meta


class DoorwayFlowRuntime:
    """Streaming causal runtime for DoorwayFlow with exact SceneCrossingRuntime interface."""

    settle_ms = PEAK_CONFIRM_MS + CAUSAL_TARGET_DELAY_MS

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        model: DoorwayFlowModel | DoorwayFlowEnsembleModel | None = None,
        entry_threshold: float = 0.5,
        exit_threshold: float = 0.5,
        run_id: str = "doorway-flow",
        candidate_id: str | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        if checkpoint_path is not None:
            self.checkpoint_path: Path | None = Path(checkpoint_path).expanduser().resolve()
            self.model, self.metadata, self.model_sha256 = load_doorway_flow_checkpoint(self.checkpoint_path)
            self.model.to(self.device).eval()
            self.entry_threshold = float(self.metadata["thresholds"]["entry"])
            self.exit_threshold = float(self.metadata["thresholds"]["exit"])
        elif model is not None:
            self.checkpoint_path = None
            self.model = model.to(self.device).eval()
            self.metadata = {"checkpoint_version": DOORWAY_FLOW_CHECKPOINT_VERSION}
            self.model_sha256 = "in-memory"
            self.entry_threshold = float(entry_threshold)
            self.exit_threshold = float(exit_threshold)
        else:
            raise ValueError("either checkpoint_path or model must be provided")

        self.run_id = str(run_id)
        self.candidate_id = str(candidate_id or f"doorway-flow-{self.model_sha256[:12]}")
        self.thresholds = ((self.entry_threshold, self.exit_threshold), (self.entry_threshold, self.exit_threshold))
        self.peak_prominence = 0.0
        arch = self.metadata.get("architecture", {}) if isinstance(self.metadata, Mapping) else {}
        self.builder = DoorwayFlowFeatureBuilder(
            physical_time_ema=bool(arch.get("physical_time_ema", False)),
            lost_hold_ms=float(arch.get("lost_hold_ms", LOST_HOLD_MS)),
        )
        self._buf_len = int(self.model.receptive_ticks) + 2
        self._members: list[DoorwayFlowModel] = (
            list(self.model.members)
            if isinstance(self.model, DoorwayFlowEnsembleModel)
            else [self.model]
        )
        self._stepper = _BatchedDoorwayFlowStepper(
            self._members,
            self.device,
            cache_key=self.model_sha256 if self.model_sha256 != "in-memory" else None,
        )
        self._next_tick_ms: float | None = None
        self._last_advance_ms = 0.0
        self._score_hist: dict[str, deque[tuple[float, float]]] = {
            "entry": deque(maxlen=64),
            "exit": deque(maxlen=64),
        }
        self._last_emit_ms: dict[str, float] = {"entry": -1e9, "exit": -1e9}
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_LIMIT)
        self._event_count = 0
        self.inference_count = 0
        self.inference_seconds = 0.0
        self.sample_count = 0
        self._latest_scores: dict[str, Any] | None = None

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        del slot_id, frame_index, tracker_lifecycle
        self.builder.observe(
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
        )

    @torch.inference_mode()
    def _step_tick(self, tick_ms: float) -> None:
        it, im, ot, om, mt = self.builder.sample_tick(tick_ms)
        n_in = int(im.sum())
        n_out = int(om.sum())

        started = time.perf_counter()
        e_p, x_p = self._stepper.step(it, n_in, ot, n_out, mt)
        self.inference_seconds += time.perf_counter() - started
        if self._stepper.last_step_inferred:
            self.inference_count += 1

        self._latest_scores = {
            "timestamp_ms": round(float(tick_ms), 3),
            "entry_probability": round(e_p, 6),
            "exit_probability": round(x_p, 6),
            "entry_overflow_probability": 0.0,
            "exit_overflow_probability": 0.0,
            "inside_people": n_in,
            "outside_people": n_out,
            "inside_tokens": n_in,
            "outside_tokens": n_out,
            "inside_available": True,
            "outside_available": True,
        }
        self._score_hist["entry"].append((tick_ms, e_p))
        self._score_hist["exit"].append((tick_ms, x_p))
        self._decode_peaks(tick_ms, force_flush=False)

    def _decode_peaks(self, now_ms: float, *, force_flush: bool) -> None:
        for direction, thr in (("entry", self.entry_threshold), ("exit", self.exit_threshold)):
            hist = list(self._score_hist[direction])
            if not hist:
                continue
            # Find confirmed local peak at least PEAK_CONFIRM_MS in the past (or any on flush)
            best_t = None
            best_p = -1.0
            for i, (t, p) in enumerate(hist):
                if p < thr:
                    continue
                if not force_flush and now_ms - t < PEAK_CONFIRM_MS:
                    continue
                if t - self._last_emit_ms[direction] < MIN_PEAK_SEP_MS:
                    continue
                # Must be local maximum within +-500ms
                is_max = True
                for t2, p2 in hist:
                    if abs(t2 - t) <= 500.0 and p2 > p + 1e-6:
                        is_max = False
                        break
                if is_max and p > best_p:
                    best_p = p
                    best_t = t
            if best_t is not None:
                self._last_emit_ms[direction] = best_t
                self._event_count += 1
                event_ts = max(0.0, best_t - CAUSAL_TARGET_DELAY_MS)
                self._events.append(
                    {
                        "event_id": f"{self.run_id}:{self._event_count}",
                        "direction": direction,
                        "status": "confirmed",
                        "timestamp_ms": round(float(event_ts), 3),
                        "emitted_at_ms": round(float(now_ms), 3),
                        "probability": round(float(best_p), 6),
                        "confidence": round(float(best_p), 6),
                        "reason": "doorway_flow",
                        "evidence_ids": [f"doorway-flow:{direction}:{int(round(event_ts))}"],
                        "settlement": "doorway_flow",
                    }
                )

    def advance(self, timestamp_ms: float) -> None:
        now_ms = float(timestamp_ms)
        self._last_advance_ms = max(self._last_advance_ms, now_ms)
        self.sample_count += 1
        if self._next_tick_ms is None:
            self._next_tick_ms = now_ms
        # Step fixed 15 Hz physical-time ticks up to now_ms (cap catch-up to avoid long gap loops)
        if now_ms - self._next_tick_ms > 2_000.0:
            self._next_tick_ms = now_ms - 500.0
        while self._next_tick_ms <= now_ms + 1e-6:
            self._step_tick(self._next_tick_ms)
            self._next_tick_ms += TICK_MS

    def flush(self, timestamp_ms: float) -> None:
        now_ms = max(self._last_advance_ms, float(timestamp_ms))
        self._decode_peaks(now_ms, force_flush=True)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "doorway_flow",
            "candidate_id": self.candidate_id,
            "model_sha256": self.model_sha256,
            "run_id": self.run_id,
            "thresholds": [list(row) for row in self.thresholds],
            "peak_prominence": 0.0,
            "event_support_policy": "doorway_flow_v1",
            "events": list(self._events),
            "event_history_total": self._event_count,
            "inference_total": self.inference_count,
            "inference_seconds": self.inference_seconds,
            "sample_total": self.sample_count,
            "active_track_buffers": len(self.builder._tracks["inside"]) + len(self.builder._tracks["outside"]),
            "pending_boundary_evidence": 0,
            "latest_scores": self._latest_scores,
        }
