"""Track-centric continuous-time cross-camera Passage crossing model and runtime.

Instead of pooling all people on a camera into one vector before temporal
modeling, this module encodes each camera-local tracklet's continuous-time
trajectory near its lifecycle endpoint (disappearance on source camera, birth
on destination camera), scores candidate cross-camera pairs, and settles
crossings via one-to-one maximum-weight bipartite matching.

Runtime inputs are strictly anonymous camera-local bounding boxes and
timestamps (no ReID, no cross-camera IDs, no pose dependency, no person cap).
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
from pipeline.runtime.types import PersonTrack


TRACK_PAIR_CHECKPOINT_VERSION = "track-pair-v1"
STEP_DIM = 14
SUMMARY_DIM = 6
PAIR_EXTRA_DIM = 10
MAX_TRACKLET_STEPS = 24

END_WINDOW_MS = 2_500.0
START_WINDOW_MS = 1_500.0
END_CONFIRM_MS = 300.0
DEST_MIN_OBSERVE_MS = 600.0
PAIR_MIN_GAP_MS = -500.0
PAIR_MAX_GAP_MS = 2_400.0
SETTLE_COMPETE_MS = 700.0
ENDPOINT_EXPIRE_MS = 3_500.0
MAX_TRACK_HISTORY_MS = 6_000.0
MAX_TRACK_HISTORY_POINTS = 180
MIN_TRACK_OBS = 2
DST_REFRESH_INTERVAL_MS = 300.0
SRC_REEMIT_COOLDOWN_MS = 5_000.0
DST_TO_SRC_COOLDOWN_MS = 1_500.0
TRAILING_FRAGMENT_MAX_DUR_MS = 650.0
TRAILING_FRAGMENT_GAP_MS = 650.0
TRAILING_FRAGMENT_MIN_IOS = 0.50
# Symmetric 3D-perspective far-background guard (0/4,867 synthetic positives):
FAR_ZONE_INSIDE_MIN_CX = 0.50
FAR_ZONE_OUTSIDE_MAX_CX = 0.50
FAR_ZONE_MAX_HEIGHT = 0.22


def _linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[list[int], list[int]]:
    """Exact minimum-cost rectangular linear sum assignment (Jonker-Volgenant / Hungarian)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return [], []
    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows
    if n_rows == 1:
        best_col = int(np.argmin(cost[0]))
        return ([best_col], [0]) if transposed else ([0], [best_col])
    rows = cost.tolist()
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)
    inf = float("inf")
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = rows[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col_for_row = [0] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            col_for_row[p[j] - 1] = j - 1
    if transposed:
        pairs = sorted((c, r) for r, c in enumerate(col_for_row))
        return [r for r, _ in pairs], [c for _, c in pairs]
    return list(range(n_rows)), col_for_row


def _bbox_ios(inner: TrackObs, outer: TrackObs) -> float:
    """Fraction of ``inner``'s area overlapping ``outer`` (intersection over ``inner``)."""
    ix1 = max(inner.cx - 0.5 * inner.w, outer.cx - 0.5 * outer.w)
    iy1 = max(inner.cy - 0.5 * inner.h, outer.cy - 0.5 * outer.h)
    ix2 = min(inner.cx + 0.5 * inner.w, outer.cx + 0.5 * outer.w)
    iy2 = min(inner.cy + 0.5 * inner.h, outer.cy + 0.5 * outer.h)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, inner.w * inner.h)
    return inter / area


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class TrackObs:
    """One normalized bounding-box observation in physical time."""

    timestamp_ms: float
    cx: float
    cy: float
    w: float
    h: float
    y_bottom: float


def normalize_bbox(
    bbox: Sequence[float],
    frame_size: tuple[int, int],
) -> tuple[float, float, float, float, float]:
    fw = float(frame_size[0])
    if fw < 1.0:
        fw = 1.0
    fh = float(frame_size[1])
    if fh < 1.0:
        fh = 1.0
    x1 = float(bbox[0])
    y1 = float(bbox[1])
    x2 = float(bbox[2])
    y2 = float(bbox[3])
    bw = x2 - x1
    if bw < 1.0:
        bw = 1.0
    bh = y2 - y1
    if bh < 1.0:
        bh = 1.0
    cx = (x1 + x2) * 0.5 / fw
    if cx < -0.25:
        cx = -0.25
    elif cx > 1.25:
        cx = 1.25
    cy = (y1 + y2) * 0.5 / fh
    if cy < -0.25:
        cy = -0.25
    elif cy > 1.25:
        cy = 1.25
    w = bw / fw
    if w < 1e-4:
        w = 1e-4
    elif w > 1.5:
        w = 1.5
    h = bh / fh
    if h < 1e-4:
        h = 1e-4
    elif h > 1.5:
        h = 1.5
    y_bottom = y2 / fh
    if y_bottom < -0.25:
        y_bottom = -0.25
    elif y_bottom > 1.25:
        y_bottom = 1.25
    return cx, cy, w, h, y_bottom


def subsample_obs(
    obs: Sequence[TrackObs],
    *,
    max_steps: int = MAX_TRACKLET_STEPS,
) -> list[TrackObs]:
    n = len(obs)
    if n <= max_steps:
        return list(obs)
    indices = np.linspace(0, n - 1, max_steps)
    chosen = sorted({int(round(i)) for i in indices})
    return [obs[i] for i in chosen]


def pack_tracklet(
    obs_window: Sequence[TrackObs],
    *,
    anchor_ms: float,
    track_first_ms: float,
    camera_role: str,
    is_start: bool,
    max_steps: int = MAX_TRACKLET_STEPS,
    smooth_vel_ms: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack one endpoint's continuous-time trajectory into fixed-size arrays.

    Returns ``(steps[L, STEP_DIM], mask[L], summary[SUMMARY_DIM])``.
    """
    sampled = subsample_obs(obs_window, max_steps=max_steps)
    steps = np.zeros((max_steps, STEP_DIM), dtype=np.float32)
    mask = np.zeros((max_steps,), dtype=np.bool_)
    summary = np.zeros((SUMMARY_DIM,), dtype=np.float32)
    if not sampled:
        return steps, mask, summary

    is_inside = 1.0 if camera_role == "inside" else 0.0
    start_flag = 1.0 if is_start else 0.0
    prev: TrackObs | None = None
    for idx, item in enumerate(sampled):
        aspect = max(0.0, min(2.0, (item.w / max(item.h, 1e-3)) / 2.0))
        vx = vy = dlog_w = dlog_h = dt_s = 0.0
        if prev is not None:
            dt_s = max(0.0, (item.timestamp_ms - prev.timestamp_ms) / 1_000.0)
            ref = prev
            if smooth_vel_ms > 0.0 and idx > 0:
                for back in range(idx - 1, -1, -1):
                    ref = sampled[back]
                    if item.timestamp_ms - ref.timestamp_ms >= smooth_vel_ms - 1e-6:
                        break
            vel_dt_s = max(0.0, (item.timestamp_ms - ref.timestamp_ms) / 1_000.0)
            if vel_dt_s > 1e-4:
                vx = max(-3.0, min(3.0, (item.cx - ref.cx) / vel_dt_s))
                vy = max(-3.0, min(3.0, (item.cy - ref.cy) / vel_dt_s))
                dlog_w = max(-3.0, min(3.0, math.log(max(item.w, 1e-4) / max(ref.w, 1e-4)) / vel_dt_s))
                dlog_h = max(-3.0, min(3.0, math.log(max(item.h, 1e-4) / max(ref.h, 1e-4)) / vel_dt_s))
        rel_t_s = max(-3.0, min(3.0, (item.timestamp_ms - anchor_ms) / 1_000.0))
        steps[idx] = (
            item.cx,
            item.cy,
            item.w,
            item.h,
            item.y_bottom,
            aspect,
            vx,
            vy,
            dlog_w,
            dlog_h,
            rel_t_s,
            min(1.5, dt_s),
            is_inside,
            start_flag,
        )
        mask[idx] = True
        prev = item

    first = sampled[0]
    last = sampled[-1]
    del track_first_ms
    # Do not expose total track lifetime or raw frame count: in synthetic clips
    # crossing tracks are short (~1-2s) while real classroom exits can be 5-300s.
    obs_dur_s = 0.0
    win_span_s = min(3.0, max(0.0, (last.timestamp_ms - first.timestamp_ms) / 1_000.0))
    net_dx = max(-1.5, min(1.5, last.cx - first.cx))
    net_dy = max(-1.5, min(1.5, last.cy - first.cy))
    net_dlog_h = max(-2.5, min(2.5, math.log(max(last.h, 1e-4) / max(first.h, 1e-4))))
    log_n_obs = 0.0
    summary[:] = (obs_dur_s, win_span_s, net_dx, net_dy, net_dlog_h, log_n_obs)
    return steps, mask, summary


def pack_pair_extra(
    *,
    src_obs: TrackObs,
    dst_obs: TrackObs,
    dt_gap_ms: float,
    direction: str,
) -> np.ndarray:
    del dt_gap_ms
    # Inter-camera blind-zone gap differs between synthetic (~1.2s) and real
    # overlapping cameras (~0.2s). Keep gap strictly as a candidate gate and
    # Hungarian tie-breaker rather than a learned neural shortcut.
    is_entry = 1.0 if direction == "entry" else 0.0
    log_h_ratio = max(-2.5, min(2.5, math.log(max(dst_obs.h, 1e-4) / max(src_obs.h, 1e-4))))
    return np.asarray(
        (
            0.0,
            0.0,
            is_entry,
            src_obs.cx,
            src_obs.cy,
            src_obs.h,
            dst_obs.cx,
            dst_obs.cy,
            dst_obs.h,
            log_h_ratio,
        ),
        dtype=np.float32,
    )


class TrackletEncoder(nn.Module):
    """Continuous-time per-tracklet encoder with attention pooling."""

    def __init__(self, *, hidden_dim: int = 64, embed_dim: int = 64, rich_encoder: bool = False) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.rich_encoder = bool(rich_encoder)
        self.input_proj = nn.Sequential(
            nn.Linear(STEP_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.attn = nn.Linear(hidden_dim, 1)
        proj_in = (3 * hidden_dim + SUMMARY_DIM) if self.rich_encoder else (hidden_dim + SUMMARY_DIM)
        self.out_proj = nn.Sequential(
            nn.Linear(proj_in, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        steps: torch.Tensor,
        mask: torch.Tensor,
        summary: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_proj(steps)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        seq_out, _ = self.gru(x)
        scores = self.attn(seq_out).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(mask.any(dim=-1, keepdim=True), weights, torch.zeros_like(weights))
        pooled = torch.einsum("bl,bld->bd", weights, seq_out)
        if not self.rich_encoder:
            return self.out_proj(torch.cat((pooled, summary), dim=-1))
        # Extract exact first and last valid step embeddings alongside attention pool
        bsz, seq_len, _ = seq_out.shape
        idx = torch.arange(seq_len, device=seq_out.device).unsqueeze(0).expand(bsz, -1)
        first_idx = torch.where(mask, idx, torch.full_like(idx, seq_len)).min(dim=1).values.clamp(0, seq_len - 1)
        last_idx = torch.where(mask, idx, torch.full_like(idx, -1)).max(dim=1).values.clamp(0, seq_len - 1)
        b_idx = torch.arange(bsz, device=seq_out.device)
        any_valid = mask.any(dim=1, keepdim=True).to(seq_out.dtype)
        first_h = seq_out[b_idx, first_idx] * any_valid
        last_h = seq_out[b_idx, last_idx] * any_valid
        return self.out_proj(torch.cat((pooled, first_h, last_h, summary), dim=-1))


class TrackPairCrossingModel(nn.Module):
    """Score cross-camera (source-end, dest-start) tracklet pairs."""

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        embed_dim: int = 64,
        pair_hidden_dim: int = 128,
        dropout: float = 0.1,
        factorized: bool = False,
        rich_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.embed_dim = int(embed_dim)
        self.pair_hidden_dim = int(pair_hidden_dim)
        self.factorized = bool(factorized)
        self.rich_encoder = bool(rich_encoder)
        self.encoder = TrackletEncoder(hidden_dim=hidden_dim, embed_dim=embed_dim, rich_encoder=rich_encoder)
        self.src_aux_head = nn.Linear(embed_dim, 1)
        self.dst_aux_head = nn.Linear(embed_dim, 1)
        pair_in = 4 * embed_dim + PAIR_EXTRA_DIM
        self.pair_head = nn.Sequential(
            nn.Linear(pair_in, pair_hidden_dim),
            nn.LayerNorm(pair_hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_hidden_dim, pair_hidden_dim // 2),
            nn.LayerNorm(pair_hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(pair_hidden_dim // 2, 1),
        )

    def encode(
        self,
        steps: torch.Tensor,
        mask: torch.Tensor,
        summary: torch.Tensor,
    ) -> torch.Tensor:
        return self.encoder(steps, mask, summary)

    def score_embeddings(
        self,
        src_embed: torch.Tensor,
        dst_embed: torch.Tensor,
        pair_extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_logit = self.src_aux_head(src_embed).squeeze(-1)
        dst_logit = self.dst_aux_head(dst_embed).squeeze(-1)
        if self.factorized:
            p = (torch.sigmoid(src_logit) * torch.sigmoid(dst_logit)).clamp(1e-6, 1.0 - 1e-6)
            pair_logit = torch.logit(p)
            return pair_logit, src_logit, dst_logit
        pair_feat = torch.cat(
            (src_embed, dst_embed, src_embed * dst_embed, src_embed - dst_embed, pair_extra),
            dim=-1,
        )
        pair_logit = self.pair_head(pair_feat).squeeze(-1)
        return pair_logit, src_logit, dst_logit

    def forward(
        self,
        src_steps: torch.Tensor,
        src_mask: torch.Tensor,
        src_summary: torch.Tensor,
        dst_steps: torch.Tensor,
        dst_mask: torch.Tensor,
        dst_summary: torch.Tensor,
        pair_extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_embed = self.encode(src_steps, src_mask, src_summary)
        dst_embed = self.encode(dst_steps, dst_mask, dst_summary)
        return self.score_embeddings(src_embed, dst_embed, pair_extra)


class TrackPairEnsembleModel(nn.Module):
    """Average logits across N independently seeded TrackPairCrossingModels."""

    def __init__(self, members: Sequence[TrackPairCrossingModel]) -> None:
        super().__init__()
        if not members:
            raise ValueError("ensemble must have at least one member")
        self.members = nn.ModuleList(list(members))
        first = members[0]
        self.hidden_dim = first.hidden_dim
        self.embed_dim = first.embed_dim
        self.pair_hidden_dim = first.pair_hidden_dim
        self.factorized = first.factorized
        self.rich_encoder = first.rich_encoder

    def forward(
        self,
        src_steps: torch.Tensor,
        src_mask: torch.Tensor,
        src_summary: torch.Tensor,
        dst_steps: torch.Tensor,
        dst_mask: torch.Tensor,
        dst_summary: torch.Tensor,
        pair_extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p_sum = s_sum = d_sum = None
        for m in self.members:
            p, s, d = m(src_steps, src_mask, src_summary, dst_steps, dst_mask, dst_summary, pair_extra)
            p_sum = p if p_sum is None else p_sum + p
            s_sum = s if s_sum is None else s_sum + s
            d_sum = d if d_sum is None else d_sum + d
        inv = 1.0 / float(len(self.members))
        assert p_sum is not None and s_sum is not None and d_sum is not None
        return p_sum * inv, s_sum * inv, d_sum * inv


def save_track_pair_checkpoint(
    path: str | Path,
    *,
    model: TrackPairCrossingModel | TrackPairEnsembleModel,
    entry_threshold: float,
    exit_threshold: float,
    training_metadata: Mapping[str, Any],
    pair_min_gap_ms: float = PAIR_MIN_GAP_MS,
    pair_max_gap_ms: float = PAIR_MAX_GAP_MS,
    smooth_vel_ms: float = 0.0,
) -> str:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    ensemble_size = len(model.members) if isinstance(model, TrackPairEnsembleModel) else 1
    payload = {
        "checkpoint_version": TRACK_PAIR_CHECKPOINT_VERSION,
        "architecture": {
            "hidden_dim": model.hidden_dim,
            "embed_dim": model.embed_dim,
            "pair_hidden_dim": model.pair_hidden_dim,
            "factorized": bool(model.factorized),
            "rich_encoder": bool(getattr(model, "rich_encoder", False)),
            "ensemble_size": int(ensemble_size),
            "min_track_obs": MIN_TRACK_OBS,
            "step_dim": STEP_DIM,
            "summary_dim": SUMMARY_DIM,
            "pair_extra_dim": PAIR_EXTRA_DIM,
            "max_tracklet_steps": MAX_TRACKLET_STEPS,
            "end_window_ms": END_WINDOW_MS,
            "start_window_ms": START_WINDOW_MS,
            "end_confirm_ms": END_CONFIRM_MS,
            "dest_min_observe_ms": DEST_MIN_OBSERVE_MS,
            "pair_min_gap_ms": float(pair_min_gap_ms),
            "pair_max_gap_ms": float(pair_max_gap_ms),
            "settle_compete_ms": SETTLE_COMPETE_MS,
            "smooth_vel_ms": float(smooth_vel_ms),
        },
        "thresholds": {
            "entry": float(entry_threshold),
            "exit": float(exit_threshold),
        },
        "training": {
            "data_policy": "synthetic_only",
            **dict(training_metadata),
        },
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)
    return _sha256(target)


def load_track_pair_checkpoint(
    path: str | Path,
) -> tuple[TrackPairCrossingModel | TrackPairEnsembleModel, dict[str, Any], str]:
    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("checkpoint_version") != TRACK_PAIR_CHECKPOINT_VERSION:
        raise ValueError(f"not a {TRACK_PAIR_CHECKPOINT_VERSION} checkpoint: {target}")
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        raise ValueError("track-pair checkpoint must declare training.data_policy='synthetic_only'")
    arch = payload["architecture"]
    ensemble_size = int(arch.get("ensemble_size", 1))
    rich_encoder = bool(arch.get("rich_encoder", False))
    if ensemble_size > 1:
        members = [
            TrackPairCrossingModel(
                hidden_dim=int(arch["hidden_dim"]),
                embed_dim=int(arch["embed_dim"]),
                pair_hidden_dim=int(arch["pair_hidden_dim"]),
                dropout=0.0,
                factorized=bool(arch.get("factorized", False)),
                rich_encoder=rich_encoder,
            )
            for _ in range(ensemble_size)
        ]
        model: TrackPairCrossingModel | TrackPairEnsembleModel = TrackPairEnsembleModel(members)
    else:
        model = TrackPairCrossingModel(
            hidden_dim=int(arch["hidden_dim"]),
            embed_dim=int(arch["embed_dim"]),
            pair_hidden_dim=int(arch["pair_hidden_dim"]),
            dropout=0.0,
            factorized=bool(arch.get("factorized", False)),
            rich_encoder=rich_encoder,
        )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, dict(payload), _sha256(target)


@dataclass(slots=True)
class _LiveTrack:
    camera_role: str
    track_id: int
    first_ms: float
    last_ms: float
    censored_birth: bool
    obs: deque[TrackObs]
    end_emitted: bool = False
    birth_endpoint_id: str | None = None
    end_endpoint_id: str | None = None
    src_consumed_ms: float | None = None
    dst_consumed_ms: float | None = None


@dataclass(slots=True)
class _Endpoint:
    endpoint_id: str
    camera_role: str
    track_id: int
    kind: str  # "end" or "start"
    anchor_ms: float
    ready_ms: float
    track_first_ms: float
    anchor_obs: TrackObs
    steps: np.ndarray
    mask: np.ndarray
    summary: np.ndarray
    consumed: bool = False
    last_packed_obs_count: int = 0
    last_refresh_ms: float = -1e9
    cached_embeds: torch.Tensor | list[torch.Tensor] | None = None


def _batched_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = (x - mean).square().mean(dim=-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + eps) * weight + bias


class _BatchedTrackletEncoderKernel(nn.Module):
    """Fused batched-ensemble + bidirectional GRU encoder for TrackPairRuntime.

    Stacks all M ensemble members and both GRU directions (2*M streams) into
    contiguous bmm operations so CPU/Jetson inference avoids 480 tiny sequential
    BLAS calls per uncached endpoint batch while remaining numerically equivalent.
    """

    def __init__(self, members: Sequence[TrackPairCrossingModel]) -> None:
        super().__init__()
        self.num_members = len(members)
        self.in_w = nn.Parameter(
            torch.stack([m.encoder.input_proj[0].weight.detach().T for m in members], dim=0).contiguous(),
            requires_grad=False,
        )
        self.in_b = nn.Parameter(
            torch.stack([m.encoder.input_proj[0].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )
        self.in_ln_w = nn.Parameter(
            torch.stack([m.encoder.input_proj[1].weight.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )
        self.in_ln_b = nn.Parameter(
            torch.stack([m.encoder.input_proj[1].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )
        for layer_idx in (0, 1):
            wih_f = [getattr(m.encoder.gru, f"weight_ih_l{layer_idx}").detach().T for m in members]
            wih_r = [getattr(m.encoder.gru, f"weight_ih_l{layer_idx}_reverse").detach().T for m in members]
            whh_f = [getattr(m.encoder.gru, f"weight_hh_l{layer_idx}").detach().T for m in members]
            whh_r = [getattr(m.encoder.gru, f"weight_hh_l{layer_idx}_reverse").detach().T for m in members]
            bih_f = [getattr(m.encoder.gru, f"bias_ih_l{layer_idx}").detach() for m in members]
            bih_r = [getattr(m.encoder.gru, f"bias_ih_l{layer_idx}_reverse").detach() for m in members]
            bhh_f = [getattr(m.encoder.gru, f"bias_hh_l{layer_idx}").detach() for m in members]
            bhh_r = [getattr(m.encoder.gru, f"bias_hh_l{layer_idx}_reverse").detach() for m in members]
            setattr(self, f"wih_{layer_idx}", nn.Parameter(torch.stack(wih_f + wih_r, dim=0).contiguous(), requires_grad=False))
            setattr(self, f"whh_{layer_idx}", nn.Parameter(torch.stack(whh_f + whh_r, dim=0).contiguous(), requires_grad=False))
            setattr(self, f"bih_{layer_idx}", nn.Parameter(torch.stack(bih_f + bih_r, dim=0).unsqueeze(1).contiguous(), requires_grad=False))
            setattr(self, f"bhh_{layer_idx}", nn.Parameter(torch.stack(bhh_f + bhh_r, dim=0).unsqueeze(1).contiguous(), requires_grad=False))
        self.attn_w = nn.Parameter(
            torch.stack([m.encoder.attn.weight.detach().T for m in members], dim=0).contiguous(),
            requires_grad=False,
        )
        self.attn_b = nn.Parameter(
            torch.stack([m.encoder.attn.bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )
        self.out_w = nn.Parameter(
            torch.stack([m.encoder.out_proj[0].weight.detach().T for m in members], dim=0).contiguous(),
            requires_grad=False,
        )
        self.out_b = nn.Parameter(
            torch.stack([m.encoder.out_proj[0].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )
        self.out_ln_w = nn.Parameter(
            torch.stack([m.encoder.out_proj[1].weight.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )
        self.out_ln_b = nn.Parameter(
            torch.stack([m.encoder.out_proj[1].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(),
            requires_grad=False,
        )

    def _run_bidir(
        self,
        x: torch.Tensor,
        wih: torch.Tensor,
        whh: torch.Tensor,
        bih: torch.Tensor,
        bhh: torch.Tensor,
    ) -> torch.Tensor:
        m_cnt, bsz, seq_len, dim = x.shape
        h_dim = whh.shape[1]
        x_both = torch.cat((x, torch.flip(x, dims=(2,))), dim=0)
        gi = (torch.bmm(x_both.reshape(2 * m_cnt, bsz * seq_len, dim), wih) + bih).reshape(
            2 * m_cnt, bsz, seq_len, 3 * h_dim
        )
        gi = gi.permute(2, 0, 1, 3).contiguous()
        h = torch.zeros((2 * m_cnt, bsz, h_dim), dtype=x.dtype, device=x.device)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            gh = torch.bmm(h, whh) + bhh
            gi_t = gi[t]
            i_r, i_z, i_n = gi_t.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h = (1.0 - z) * n + z * h
            outs.append(h)
        out = torch.stack(outs, dim=2)
        return torch.cat((out[:m_cnt], torch.flip(out[m_cnt:], dims=(2,))), dim=-1)

    def forward(
        self,
        steps: torch.Tensor,
        mask: torch.Tensor,
        summary: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = steps.shape
        x = steps.reshape(1, bsz * seq_len, -1).expand(self.num_members, -1, -1)
        x = F.silu(_batched_layer_norm(torch.bmm(x, self.in_w) + self.in_b, self.in_ln_w, self.in_ln_b))
        x = x.reshape(self.num_members, bsz, seq_len, -1) * mask.unsqueeze(0).unsqueeze(-1).to(x.dtype)
        x1 = self._run_bidir(x, self.wih_0, self.whh_0, self.bih_0, self.bhh_0)
        seq_out = self._run_bidir(x1, self.wih_1, self.whh_1, self.bih_1, self.bhh_1)
        scores = (torch.bmm(seq_out.reshape(self.num_members, bsz * seq_len, -1), self.attn_w) + self.attn_b).reshape(
            self.num_members, bsz, seq_len
        )
        scores = scores.masked_fill(~mask.unsqueeze(0), -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(mask.any(dim=-1, keepdim=True).unsqueeze(0), weights, torch.zeros_like(weights))
        pooled = (weights.unsqueeze(-1) * seq_out).sum(dim=2)
        cat = torch.cat((pooled, summary.unsqueeze(0).expand(self.num_members, -1, -1)), dim=-1)
        return F.silu(_batched_layer_norm(torch.bmm(cat, self.out_w) + self.out_b, self.out_ln_w, self.out_ln_b))


class _BatchedPairScoreKernel(nn.Module):
    """Fused batched-ensemble pair MLP head returning ensemble-averaged pair probabilities."""

    def __init__(self, members: Sequence[TrackPairCrossingModel]) -> None:
        super().__init__()
        self.num_members = len(members)
        self.w0 = nn.Parameter(torch.stack([m.pair_head[0].weight.detach().T for m in members], dim=0).contiguous(), requires_grad=False)
        self.b0 = nn.Parameter(torch.stack([m.pair_head[0].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)
        self.ln0_w = nn.Parameter(torch.stack([m.pair_head[1].weight.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)
        self.ln0_b = nn.Parameter(torch.stack([m.pair_head[1].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)
        self.w1 = nn.Parameter(torch.stack([m.pair_head[4].weight.detach().T for m in members], dim=0).contiguous(), requires_grad=False)
        self.b1 = nn.Parameter(torch.stack([m.pair_head[4].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)
        self.ln1_w = nn.Parameter(torch.stack([m.pair_head[5].weight.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)
        self.ln1_b = nn.Parameter(torch.stack([m.pair_head[5].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)
        self.w2 = nn.Parameter(torch.stack([m.pair_head[7].weight.detach().T for m in members], dim=0).contiguous(), requires_grad=False)
        self.b2 = nn.Parameter(torch.stack([m.pair_head[7].bias.detach() for m in members], dim=0).unsqueeze(1).contiguous(), requires_grad=False)

    def forward(
        self,
        src_emb: torch.Tensor,
        dst_emb: torch.Tensor,
        pair_extra: torch.Tensor,
    ) -> torch.Tensor:
        extra = pair_extra.unsqueeze(0).expand(self.num_members, -1, -1)
        feat = torch.cat((src_emb, dst_emb, src_emb * dst_emb, src_emb - dst_emb, extra), dim=-1)
        h = F.silu(_batched_layer_norm(torch.bmm(feat, self.w0) + self.b0, self.ln0_w, self.ln0_b))
        h = F.silu(_batched_layer_norm(torch.bmm(h, self.w1) + self.b1, self.ln1_w, self.ln1_b))
        logits = (torch.bmm(h, self.w2) + self.b2).squeeze(-1)  # [M, P]
        return torch.sigmoid(logits.mean(dim=0))


_TP_JIT_CACHE: dict[tuple[Any, str], tuple[Any, Any]] = {}


class TrackPairRuntime:
    """Streaming causal runtime with exact SceneCrossingRuntime interface."""

    settle_ms = PAIR_MAX_GAP_MS

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        model: TrackPairCrossingModel | TrackPairEnsembleModel | None = None,
        entry_threshold: float = 0.5,
        exit_threshold: float = 0.5,
        run_id: str = "track-pair",
        candidate_id: str | None = None,
        device: torch.device | str = "cpu",
        cache_key: str | None = None,
        smooth_vel_ms: float = 0.0,
    ) -> None:
        self.device = torch.device(device)
        if checkpoint_path is not None:
            self.checkpoint_path: Path | None = Path(checkpoint_path).expanduser().resolve()
            self.model, self.metadata, self.model_sha256 = load_track_pair_checkpoint(self.checkpoint_path)
            self.model.to(self.device).eval()
            thresholds = self.metadata["thresholds"]
            self.entry_threshold = float(thresholds["entry"])
            self.exit_threshold = float(thresholds["exit"])
            arch = self.metadata.get("architecture", {})
            self.pair_min_gap_ms = float(arch.get("pair_min_gap_ms", PAIR_MIN_GAP_MS))
            self.pair_max_gap_ms = float(arch.get("pair_max_gap_ms", PAIR_MAX_GAP_MS))
            self.exit_pair_min_gap_ms = float(arch.get("exit_pair_min_gap_ms", self.pair_min_gap_ms))
            self.exit_pair_max_gap_ms = float(arch.get("exit_pair_max_gap_ms", self.pair_max_gap_ms))
            self.min_track_obs = int(arch.get("min_track_obs", 1))
            self.smooth_vel_ms = float(arch.get("smooth_vel_ms", smooth_vel_ms))
        elif model is not None:
            self.checkpoint_path = None
            self.model = model.to(self.device).eval()
            self.metadata = {
                "checkpoint_version": TRACK_PAIR_CHECKPOINT_VERSION,
                "thresholds": {"entry": float(entry_threshold), "exit": float(exit_threshold)},
            }
            self.model_sha256 = "in-memory"
            self.entry_threshold = float(entry_threshold)
            self.exit_threshold = float(exit_threshold)
            self.pair_min_gap_ms = PAIR_MIN_GAP_MS
            self.pair_max_gap_ms = PAIR_MAX_GAP_MS
            self.exit_pair_min_gap_ms = PAIR_MIN_GAP_MS
            self.exit_pair_max_gap_ms = PAIR_MAX_GAP_MS
            self.min_track_obs = MIN_TRACK_OBS
            self.smooth_vel_ms = float(smooth_vel_ms)
        else:
            raise ValueError("either checkpoint_path or model must be provided")

        self.run_id = str(run_id)
        self.candidate_id = str(candidate_id or f"track-pair-{self.model_sha256[:12]}")
        self._members: list[TrackPairCrossingModel] = (
            list(self.model.members)
            if isinstance(self.model, TrackPairEnsembleModel)
            else [self.model]
        )
        self._enc_kernel: Any = None
        self._score_kernel: Any = None
        first_m = self._members[0]
        if not first_m.rich_encoder and not first_m.factorized:
            resolved_key = cache_key if cache_key is not None else (
                self.model_sha256 if self.model_sha256 != "in-memory" else None
            )
            jit_key = (resolved_key if resolved_key is not None else id(first_m), str(self.device))
            cached_pair = _TP_JIT_CACHE.get(jit_key)
            if cached_pair is not None:
                self._enc_kernel, self._score_kernel = cached_pair
            else:
                with torch.inference_mode():
                    s_ex = torch.zeros((1, MAX_TRACKLET_STEPS, STEP_DIM), dtype=torch.float32, device=self.device)
                    m_ex = torch.ones((1, MAX_TRACKLET_STEPS), dtype=torch.bool, device=self.device)
                    sum_ex = torch.zeros((1, SUMMARY_DIM), dtype=torch.float32, device=self.device)
                    enc_k = torch.jit.optimize_for_inference(
                        torch.jit.freeze(
                            torch.jit.trace(
                                _BatchedTrackletEncoderKernel(self._members).to(self.device).eval(),
                                (s_ex, m_ex, sum_ex),
                                check_trace=False,
                            )
                        )
                    )
                    enc_k(s_ex, m_ex, sum_ex)
                    emb_ex = torch.zeros((len(self._members), 1, first_m.embed_dim), dtype=torch.float32, device=self.device)
                    pe_ex = torch.zeros((1, PAIR_EXTRA_DIM), dtype=torch.float32, device=self.device)
                    sc_k = torch.jit.optimize_for_inference(
                        torch.jit.freeze(
                            torch.jit.trace(
                                _BatchedPairScoreKernel(self._members).to(self.device).eval(),
                                (emb_ex, emb_ex, pe_ex),
                                check_trace=False,
                            )
                        )
                    )
                    sc_k(emb_ex, emb_ex, pe_ex)
                self._enc_kernel, self._score_kernel = enc_k, sc_k
                if resolved_key is not None:
                    _TP_JIT_CACHE[jit_key] = (enc_k, sc_k)
        self.thresholds = (
            (self.entry_threshold, self.exit_threshold),
            (self.entry_threshold, self.exit_threshold),
        )
        self.peak_prominence = 0.0

        self._camera_initialized: set[str] = set()
        self._last_camera_ms: dict[str, float] = {}
        self._tracks: dict[tuple[str, int], _LiveTrack] = {}
        self._src_endpoints: dict[str, _Endpoint] = {}
        self._dst_endpoints: dict[str, _Endpoint] = {}
        self._pair_probs: dict[tuple[str, str], float] = {}
        self._pair_ready_ms: dict[tuple[str, str], float] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_LIMIT)
        self._event_count = 0
        self.inference_count = 0
        self.inference_seconds = 0.0
        self.sample_count = 0
        self._last_advance_ms = 0.0

    @property
    def endpoint_expire_ms(self) -> float:
        return max(
            ENDPOINT_EXPIRE_MS,
            max(self.pair_max_gap_ms, self.exit_pair_max_gap_ms)
            + DEST_MIN_OBSERVE_MS
            + SETTLE_COMPETE_MS
            + 700.0,
        )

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
        role = str(camera_role)
        ts = float(timestamp_ms)
        first_camera_frame = role not in self._camera_initialized
        self._camera_initialized.add(role)
        prev_cam_ms = self._last_camera_ms.get(role)
        if prev_cam_ms is None or ts > prev_cam_ms:
            self._last_camera_ms[role] = ts

        fw = float(frame_size[0])
        inv_w = 1.0 / (fw if fw > 1.0 else 1.0)
        fh = float(frame_size[1])
        inv_h = 1.0 / (fh if fh > 1.0 else 1.0)
        active_ids: set[int] = set()
        for track in person_tracks:
            tid = int(track.track_id)
            active_ids.add(tid)
            x1, y1, x2, y2 = track.bbox
            bw = x2 - x1
            bh = y2 - y1
            cx = (x1 + x2) * (0.5 * inv_w)
            cy = (y1 + y2) * (0.5 * inv_h)
            w = (bw if bw > 1.0 else 1.0) * inv_w
            h = (bh if bh > 1.0 else 1.0) * inv_h
            y_bottom = y2 * inv_h
            obs = TrackObs(timestamp_ms=ts, cx=cx, cy=cy, w=w, h=h, y_bottom=y_bottom)
            key = (role, tid)
            live = self._tracks.get(key)
            if live is None:
                live = _LiveTrack(
                    camera_role=role,
                    track_id=tid,
                    first_ms=ts,
                    last_ms=ts,
                    censored_birth=first_camera_frame,
                    obs=deque(maxlen=MAX_TRACK_HISTORY_POINTS),
                )
                self._tracks[key] = live
                live.obs.append(obs)
                if not first_camera_frame:
                    ep_id = f"{role}:{tid}:start:{int(round(ts))}"
                    live.birth_endpoint_id = ep_id
                    steps, mask, summary = pack_tracklet(
                        (obs,),
                        anchor_ms=ts,
                        track_first_ms=ts,
                        camera_role=role,
                        is_start=True,
                        smooth_vel_ms=self.smooth_vel_ms,
                    )
                    self._dst_endpoints[ep_id] = _Endpoint(
                        endpoint_id=ep_id,
                        camera_role=role,
                        track_id=tid,
                        kind="start",
                        anchor_ms=ts,
                        ready_ms=ts + DEST_MIN_OBSERVE_MS,
                        track_first_ms=ts,
                        anchor_obs=obs,
                        steps=steps,
                        mask=mask,
                        summary=summary,
                        last_packed_obs_count=1,
                    )
            else:
                if not live.obs or ts > live.obs[-1].timestamp_ms + 1e-6:
                    live.obs.append(obs)
                live.last_ms = max(live.last_ms, ts)
                cutoff = ts - MAX_TRACK_HISTORY_MS
                while len(live.obs) > 2 and live.obs[0].timestamp_ms < cutoff:
                    live.obs.popleft()
                if live.end_emitted and live.end_endpoint_id is not None:
                    ep = self._src_endpoints.get(live.end_endpoint_id)
                    if ep is not None and not ep.consumed:
                        self._remove_src_endpoint(live.end_endpoint_id)
                    live.end_emitted = False
                    live.end_endpoint_id = None
                if live.birth_endpoint_id is not None:
                    ep = self._dst_endpoints.get(live.birth_endpoint_id)
                    if ep is not None and not ep.consumed and ts <= ep.anchor_ms + START_WINDOW_MS + 1e-6:
                        if (
                            ep.last_packed_obs_count < self.min_track_obs
                            or (
                                ts >= ep.anchor_ms + DEST_MIN_OBSERVE_MS - 1e-6
                                and (
                                    ts - ep.last_refresh_ms >= DST_REFRESH_INTERVAL_MS - 1e-6
                                    or ts >= ep.anchor_ms + START_WINDOW_MS - 60.0
                                )
                            )
                        ):
                            self._refresh_dst_endpoint(ep, live, ts)

        for key, live in list(self._tracks.items()):
            if key[0] != role:
                continue
            if live.track_id in active_ids:
                continue
            gap_ms = ts - live.last_ms
            if not live.end_emitted and gap_ms >= END_CONFIRM_MS - 1e-6:
                live.end_emitted = True
                if len(live.obs) < self.min_track_obs:
                    if live.birth_endpoint_id is not None:
                        self._dst_endpoints.pop(live.birth_endpoint_id, None)
                    continue
                end_ts = live.last_ms
                if (
                    live.src_consumed_ms is not None
                    and end_ts - live.src_consumed_ms < SRC_REEMIT_COOLDOWN_MS
                ):
                    continue
                if (
                    live.dst_consumed_ms is not None
                    and end_ts - live.dst_consumed_ms < DST_TO_SRC_COOLDOWN_MS
                ):
                    continue
                if end_ts - live.first_ms <= TRAILING_FRAGMENT_MAX_DUR_MS + 1e-6 and live.obs:
                    first_obs = live.obs[0]
                    is_trailing_fragment = any(
                        prev.camera_role == role
                        and prev.track_id != live.track_id
                        and 0.0 <= live.first_ms - prev.anchor_ms <= TRAILING_FRAGMENT_GAP_MS
                        and _bbox_ios(first_obs, prev.anchor_obs) >= TRAILING_FRAGMENT_MIN_IOS
                        for prev in self._src_endpoints.values()
                    )
                    if is_trailing_fragment:
                        if live.birth_endpoint_id is not None:
                            self._dst_endpoints.pop(live.birth_endpoint_id, None)
                        continue
                ep_id = f"{role}:{live.track_id}:end:{int(round(end_ts))}"
                live.end_endpoint_id = ep_id
                win = [o for o in live.obs if o.timestamp_ms >= end_ts - END_WINDOW_MS - 1e-6]
                if not win:
                    win = [live.obs[-1]]
                steps, mask, summary = pack_tracklet(
                    win,
                    anchor_ms=end_ts,
                    track_first_ms=live.first_ms,
                    camera_role=role,
                    is_start=False,
                    smooth_vel_ms=self.smooth_vel_ms,
                )
                self._src_endpoints[ep_id] = _Endpoint(
                    endpoint_id=ep_id,
                    camera_role=role,
                    track_id=live.track_id,
                    kind="end",
                    anchor_ms=end_ts,
                    ready_ms=ts,
                    track_first_ms=live.first_ms,
                    anchor_obs=win[-1],
                    steps=steps,
                    mask=mask,
                    summary=summary,
                    last_packed_obs_count=len(win),
                )
                if live.birth_endpoint_id is not None:
                    bep = self._dst_endpoints.get(live.birth_endpoint_id)
                    if bep is not None and not bep.consumed:
                        self._refresh_dst_endpoint(bep, live, ts)
                        bep.ready_ms = min(bep.ready_ms, ts)
            elif gap_ms > self.endpoint_expire_ms + 1_000.0:
                self._tracks.pop(key, None)

    def _refresh_dst_endpoint(self, ep: _Endpoint, live: _LiveTrack, now_ms: float) -> None:
        win = [o for o in live.obs if o.timestamp_ms <= ep.anchor_ms + START_WINDOW_MS + 1e-6]
        if len(win) == ep.last_packed_obs_count or not win:
            return
        steps, mask, summary = pack_tracklet(
            win,
            anchor_ms=ep.anchor_ms,
            track_first_ms=live.first_ms,
            camera_role=ep.camera_role,
            is_start=True,
            smooth_vel_ms=self.smooth_vel_ms,
        )
        ep.steps = steps
        ep.mask = mask
        ep.summary = summary
        ep.last_packed_obs_count = len(win)
        ep.last_refresh_ms = now_ms
        ep.cached_embeds = None
        for k in [k for k in self._pair_probs if k[1] == ep.endpoint_id]:
            self._pair_probs.pop(k, None)

    def _remove_src_endpoint(self, ep_id: str) -> None:
        self._src_endpoints.pop(ep_id, None)
        for k in [k for k in self._pair_probs if k[0] == ep_id]:
            self._pair_probs.pop(k, None)
            self._pair_ready_ms.pop(k, None)

    @staticmethod
    def _pair_direction(src: _Endpoint, dst: _Endpoint) -> str | None:
        if src.camera_role == "outside" and dst.camera_role == "inside":
            return "entry"
        if src.camera_role == "inside" and dst.camera_role == "outside":
            return "exit"
        return None

    @staticmethod
    def _is_far_zone_tiny_endpoint(ep: _Endpoint) -> bool:
        """Reject physically impossible far-background tiny endpoints.

        The doorway sits on the left of the inside view and the right of the
        outside view; a tiny box (max_h <= 0.22) on the opposite half of the
        frame is several meters away from the doorway (0/4,867 synthetic positives).
        """
        if ep.camera_role == "inside":
            if ep.anchor_obs.cx < FAR_ZONE_INSIDE_MIN_CX:
                return False
        elif ep.camera_role == "outside":
            if ep.anchor_obs.cx > FAR_ZONE_OUTSIDE_MAX_CX:
                return False
        else:
            return False
        return bool(np.any(ep.mask)) and float(ep.steps[ep.mask, 3].max()) <= FAR_ZONE_MAX_HEIGHT

    def _threshold_for(self, direction: str) -> float:
        return self.entry_threshold if direction == "entry" else self.exit_threshold

    @torch.inference_mode()
    def _score_unscored_pairs(self, now_ms: float, *, force_ready: bool = False) -> None:
        to_score: list[tuple[_Endpoint, _Endpoint, str, float]] = []
        for src in self._src_endpoints.values():
            if src.consumed:
                continue
            if src.last_packed_obs_count < self.min_track_obs:
                continue
            if not force_ready and now_ms < src.ready_ms - 1e-6:
                continue
            if self._is_far_zone_tiny_endpoint(src):
                continue
            for dst in self._dst_endpoints.values():
                if dst.consumed:
                    continue
                if dst.last_packed_obs_count < self.min_track_obs:
                    continue
                if not force_ready and now_ms < dst.ready_ms - 1e-6:
                    continue
                if self._is_far_zone_tiny_endpoint(dst):
                    continue
                direction = self._pair_direction(src, dst)
                if direction is None:
                    continue
                gap_ms = dst.anchor_ms - src.anchor_ms
                min_g = self.exit_pair_min_gap_ms if direction == "exit" else self.pair_min_gap_ms
                max_g = self.exit_pair_max_gap_ms if direction == "exit" else self.pair_max_gap_ms
                if gap_ms < min_g - 1e-6 or gap_ms > max_g + 1e-6:
                    continue
                pair_key = (src.endpoint_id, dst.endpoint_id)
                if pair_key in self._pair_probs:
                    continue
                to_score.append((src, dst, direction, gap_ms))

        if not to_score:
            return

        started = time.perf_counter()
        uncached: list[_Endpoint] = []
        seen_ids: set[str] = set()
        for src, dst, _, _ in to_score:
            if src.cached_embeds is None and src.endpoint_id not in seen_ids:
                seen_ids.add(src.endpoint_id)
                uncached.append(src)
            if dst.cached_embeds is None and dst.endpoint_id not in seen_ids:
                seen_ids.add(dst.endpoint_id)
                uncached.append(dst)
        if uncached:
            u_steps = torch.from_numpy(np.stack([ep.steps for ep in uncached])).to(self.device)
            u_mask = torch.from_numpy(np.stack([ep.mask for ep in uncached])).to(self.device)
            u_sum = torch.from_numpy(np.stack([ep.summary for ep in uncached])).to(self.device)
            if self._enc_kernel is not None:
                batched_embeds = self._enc_kernel(u_steps, u_mask, u_sum)  # [M, U, E]
                for idx, ep in enumerate(uncached):
                    ep.cached_embeds = batched_embeds[:, idx, :]
            else:
                member_embeds = [m.encode(u_steps, u_mask, u_sum) for m in self._members]
                for idx, ep in enumerate(uncached):
                    ep.cached_embeds = [me[idx] for me in member_embeds]

        pair_extra = torch.from_numpy(
            np.stack(
                [
                    pack_pair_extra(
                        src_obs=p[0].anchor_obs,
                        dst_obs=p[1].anchor_obs,
                        dt_gap_ms=p[3],
                        direction=p[2],
                    )
                    for p in to_score
                ]
            )
        ).to(self.device)
        if self._score_kernel is not None:
            src_emb = torch.stack([p[0].cached_embeds for p in to_score], dim=1)  # type: ignore[arg-type]
            dst_emb = torch.stack([p[1].cached_embeds for p in to_score], dim=1)  # type: ignore[arg-type]
            probs = self._score_kernel(src_emb, dst_emb, pair_extra).detach().cpu().tolist()
        else:
            logits_sum: torch.Tensor | None = None
            for mi, m in enumerate(self._members):
                src_emb = torch.stack([p[0].cached_embeds[mi] for p in to_score])  # type: ignore[index]
                dst_emb = torch.stack([p[1].cached_embeds[mi] for p in to_score])  # type: ignore[index]
                p_logits, _, _ = m.score_embeddings(src_emb, dst_emb, pair_extra)
                logits_sum = p_logits if logits_sum is None else (logits_sum + p_logits)
            assert logits_sum is not None
            pair_logits = logits_sum * (1.0 / float(len(self._members)))
            probs = torch.sigmoid(pair_logits).detach().cpu().tolist()
        self.inference_seconds += time.perf_counter() - started
        self.inference_count += 1

        for (src, dst, _, _), prob in zip(to_score, probs, strict=True):
            pair_key = (src.endpoint_id, dst.endpoint_id)
            self._pair_probs[pair_key] = float(prob)
            if pair_key not in self._pair_ready_ms:
                self._pair_ready_ms[pair_key] = max(src.ready_ms, dst.ready_ms)

    def _settle_direction(self, direction: str, now_ms: float, *, force_flush: bool = False) -> None:
        threshold = self._threshold_for(direction)
        short_limit = PAIR_MAX_GAP_MS if direction == "entry" else 2_800.0
        short_eligible: list[tuple[str, str, float, float]] = []
        long_eligible: list[tuple[str, str, float, float]] = []
        for (src_id, dst_id), prob in self._pair_probs.items():
            if prob < threshold:
                continue
            src = self._src_endpoints.get(src_id)
            dst = self._dst_endpoints.get(dst_id)
            if src is None or dst is None or src.consumed or dst.consumed:
                continue
            if self._pair_direction(src, dst) != direction:
                continue
            ready_ms = self._pair_ready_ms.get((src_id, dst_id), max(src.ready_ms, dst.ready_ms))
            gap_ms = dst.anchor_ms - src.anchor_ms
            if gap_ms <= short_limit + 1e-6:
                short_eligible.append((src_id, dst_id, prob, ready_ms))
            else:
                long_eligible.append((src_id, dst_id, prob, ready_ms))

        if short_eligible:
            self._settle_eligible_tier(
                direction, short_eligible, now_ms, compete_ms=SETTLE_COMPETE_MS, force_flush=force_flush
            )
        if long_eligible:
            short_claimed_src: set[str] = set()
            short_claimed_dst: set[str] = set()
            if not force_flush:
                for s_id, d_id, _, _ in short_eligible:
                    if not self._src_endpoints[s_id].consumed and not self._dst_endpoints[d_id].consumed:
                        short_claimed_src.add(s_id)
                        short_claimed_dst.add(d_id)
            rem_long = [
                row
                for row in long_eligible
                if not self._src_endpoints[row[0]].consumed
                and not self._dst_endpoints[row[1]].consumed
                and row[0] not in short_claimed_src
                and row[1] not in short_claimed_dst
            ]
            if rem_long:
                self._settle_eligible_tier(
                    direction,
                    rem_long,
                    now_ms,
                    compete_ms=SETTLE_COMPETE_MS + 600.0,
                    force_flush=force_flush,
                )

    def _settle_eligible_tier(
        self,
        direction: str,
        eligible: list[tuple[str, str, float, float]],
        now_ms: float,
        *,
        compete_ms: float,
        force_flush: bool = False,
    ) -> None:
        if not eligible:
            return

        adj_src: dict[str, list[int]] = {}
        adj_dst: dict[str, list[int]] = {}
        for idx, (s_id, d_id, _, _) in enumerate(eligible):
            adj_src.setdefault(s_id, []).append(idx)
            adj_dst.setdefault(d_id, []).append(idx)

        visited = [False] * len(eligible)
        for start_idx in range(len(eligible)):
            if visited[start_idx]:
                continue
            comp_indices: list[int] = []
            stack = [start_idx]
            visited[start_idx] = True
            while stack:
                cur = stack.pop()
                comp_indices.append(cur)
                s_id, d_id, _, _ = eligible[cur]
                for nxt in adj_src.get(s_id, ()):
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
                for nxt in adj_dst.get(d_id, ()):
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)

            comp_ready_ms = min(eligible[i][3] for i in comp_indices)
            if not force_flush and now_ms < comp_ready_ms + compete_ms - 1e-6:
                continue

            srcs = sorted({eligible[i][0] for i in comp_indices})
            dsts = sorted({eligible[i][1] for i in comp_indices})
            src_idx = {s: i for i, s in enumerate(srcs)}
            dst_idx = {d: i for i, d in enumerate(dsts)}
            cost = np.full((len(srcs), len(dsts)), 1e6, dtype=np.float64)
            prob_map: dict[tuple[int, int], float] = {}
            for i in comp_indices:
                s_id, d_id, prob, _ = eligible[i]
                r, c = src_idx[s_id], dst_idx[d_id]
                gap_s = abs(self._dst_endpoints[d_id].anchor_ms - self._src_endpoints[s_id].anchor_ms) / 1_000.0
                cost[r, c] = -float(prob) + 0.04 * gap_s
                prob_map[(r, c)] = float(prob)
            row_ind, col_ind = _linear_sum_assignment(cost)
            matched: list[tuple[float, str, str, float, float, float]] = []
            for r, c in zip(row_ind, col_ind, strict=True):
                if (r, c) not in prob_map:
                    continue
                s_id, d_id = srcs[r], dsts[c]
                src = self._src_endpoints[s_id]
                dst = self._dst_endpoints[d_id]
                src.consumed = True
                dst.consumed = True
                src_live = self._tracks.get((src.camera_role, src.track_id))
                if src_live is not None:
                    src_live.src_consumed_ms = src.anchor_ms
                dst_live = self._tracks.get((dst.camera_role, dst.track_id))
                if dst_live is not None:
                    dst_live.dst_consumed_ms = dst.anchor_ms
                    if dst_live.end_endpoint_id is not None:
                        rev_ep = self._src_endpoints.get(dst_live.end_endpoint_id)
                        if rev_ep is not None and not rev_ep.consumed and rev_ep.anchor_ms - dst.anchor_ms < DST_TO_SRC_COOLDOWN_MS:
                            self._remove_src_endpoint(dst_live.end_endpoint_id)
                event_ts = 0.5 * (src.anchor_ms + dst.anchor_ms)
                matched.append((event_ts, s_id, d_id, prob_map[(r, c)], src.anchor_ms, dst.anchor_ms))
            matched.sort(key=lambda row: (row[0], row[1], row[2]))
            for event_ts, s_id, d_id, prob, src_ms, dst_ms in matched:
                self._event_count += 1
                self._events.append(
                    {
                        "event_id": f"{self.run_id}:{self._event_count}",
                        "direction": direction,
                        "status": "confirmed",
                        "timestamp_ms": round(float(event_ts), 3),
                        "src_anchor_ms": round(float(src_ms), 3),
                        "dst_anchor_ms": round(float(dst_ms), 3),
                        "gap_ms": round(float(dst_ms - src_ms), 3),
                        "emitted_at_ms": round(float(now_ms), 3),
                        "probability": round(float(prob), 6),
                        "confidence": round(float(prob), 6),
                        "reason": "paired",
                        "evidence_ids": [s_id, d_id],
                        "settlement": "paired",
                    }
                )

    def _prune(self, now_ms: float) -> None:
        expire_ms = self.endpoint_expire_ms
        for ep_id, ep in list(self._src_endpoints.items()):
            if ep.consumed or now_ms - ep.anchor_ms > expire_ms:
                self._remove_src_endpoint(ep_id)
        for ep_id, ep in list(self._dst_endpoints.items()):
            if ep.consumed or now_ms - ep.anchor_ms > expire_ms:
                self._dst_endpoints.pop(ep_id, None)
                for k in [k for k in self._pair_probs if k[1] == ep_id]:
                    self._pair_probs.pop(k, None)
                    self._pair_ready_ms.pop(k, None)

    def advance(self, timestamp_ms: float) -> None:
        now_ms = float(timestamp_ms)
        self._last_advance_ms = max(self._last_advance_ms, now_ms)
        self.sample_count += 1
        self._score_unscored_pairs(now_ms, force_ready=False)
        self._settle_direction("entry", now_ms, force_flush=False)
        self._settle_direction("exit", now_ms, force_flush=False)
        self._prune(now_ms)

    def flush(self, timestamp_ms: float) -> None:
        now_ms = max(self._last_advance_ms, float(timestamp_ms))
        self._score_unscored_pairs(now_ms, force_ready=True)
        self._settle_direction("entry", now_ms, force_flush=True)
        self._settle_direction("exit", now_ms, force_flush=True)
        self._prune(now_ms)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "track_pair",
            "candidate_id": self.candidate_id,
            "model_sha256": self.model_sha256,
            "run_id": self.run_id,
            "thresholds": [list(row) for row in self.thresholds],
            "peak_prominence": 0.0,
            "event_support_policy": "track_pair_bipartite_v1",
            "events": list(self._events),
            "event_history_total": self._event_count,
            "inference_total": self.inference_count,
            "inference_seconds": self.inference_seconds,
            "sample_total": self.sample_count,
            "active_track_buffers": len(self._tracks),
            "pending_boundary_evidence": len(self._src_endpoints) + len(self._dst_endpoints),
            "latest_scores": None,
        }
