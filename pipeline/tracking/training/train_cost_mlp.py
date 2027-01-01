"""Train the tiny 12->32->1 C++17 CostMLP strictly on synthetic 3D general worlds.

Zero real-data leakage: generates seeded 3D crowded-doorway worlds with dynamic
behaviors (walk, run, jump, spin, backward, sidestep, pause, crouch, wave),
extracts positive (same-actor) and hard-negative (different-actor) pairwise
features matching `native_tracktrack.cpp`, trains a 449-parameter MLP, and
exports the flat float32 weight vector for `NativeTrackTrack.set_cost_mlp()`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from pipeline.passage.training.general_world import (
    GeneralWorldConfig,
    generate_general_world,
)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    ih = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = iw * ih
    aa = max(0.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ab = max(0.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / (aa + ab - inter + 1e-7)


def _expand(b: np.ndarray, pad: float) -> np.ndarray:
    w = max(1.0, float(b[2] - b[0]))
    h = max(1.0, float(b[3] - b[1]))
    return np.array([b[0] - pad * w, b[1] - pad * h, b[2] + pad * w, b[3] + pad * h], dtype=np.float32)


def _height_iou(a: np.ndarray, b: np.ndarray) -> float:
    ho = min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1]))
    hu = max(float(a[3]), float(b[3])) - min(float(a[1]), float(b[1]))
    return max(0.0, min(1.0, ho / (hu + 1e-9)))


def _pair_features(
    *,
    pred_box: np.ndarray,
    last_obs_box: np.ndarray,
    det_box: np.ndarray,
    trk_vel_dir: np.ndarray,
    trk_score: float,
    det_score: float,
    lost_age: int,
    pad: float = 0.25,
) -> np.ndarray:
    overlap = _iou(pred_box, det_box)
    h_iou = _height_iou(pred_box, det_box)
    biou = _iou(_expand(pred_box, pad), _expand(det_box, pad))
    obs_iou = _iou(last_obs_box, det_box)
    obs_biou = _iou(_expand(last_obs_box, pad), _expand(det_box, pad))

    tw = max(1.0, float(pred_box[2] - pred_box[0]))
    th = max(1.0, float(pred_box[3] - pred_box[1]))
    dw = max(1.0, float(det_box[2] - det_box[0]))
    dh = max(1.0, float(det_box[3] - det_box[1]))
    tcx = 0.5 * float(pred_box[0] + pred_box[2])
    tcy = 0.5 * float(pred_box[1] + pred_box[3])
    dcx = 0.5 * float(det_box[0] + det_box[2])
    dcy = 0.5 * float(det_box[1] + det_box[3])

    dx_norm = max(-3.0, min(3.0, (dcx - tcx) / th))
    dy_norm = max(-3.0, min(3.0, (dcy - tcy) / th))
    log_dw = max(-2.0, min(2.0, math.log(dw / tw)))
    log_dh = max(-2.0, min(2.0, math.log(dh / th)))

    # Angle consistency relative to last observed box center
    ocx = 0.5 * float(last_obs_box[0] + last_obs_box[2])
    ocy = 0.5 * float(last_obs_box[1] + last_obs_box[3])
    mdx = dcx - ocx
    mdy = dcy - ocy
    mnorm = math.hypot(mdx, mdy) + 1e-5
    dot = max(-1.0, min(1.0, float(trk_vel_dir[0]) * (mdx / mnorm) + float(trk_vel_dir[1]) * (mdy / mnorm)))
    ang_dist = (abs(math.acos(dot)) / math.pi) * float(det_score)

    conf_diff = abs(float(trk_score) - float(det_score))
    age_norm = min(1.0, float(lost_age) / 30.0)
    return np.array(
        [overlap, h_iou, biou, obs_iou, obs_biou, dx_norm, dy_norm, log_dw, log_dh, ang_dist, conf_diff, age_norm],
        dtype=np.float32,
    )


def extract_synthetic_pairs(
    *,
    base_seed: int,
    num_worlds: int,
    duration_ms: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (X, y_cost) pairs where y_cost=0 for same-actor, 1 for different-actor."""
    densities = ("light", "medium", "dense", "dense")
    fps_list = (15.0, 20.0, 24.0, 30.0)
    xs: list[np.ndarray] = []
    ys: list[float] = []

    for w_i in range(num_worlds):
        w = generate_general_world(
            GeneralWorldConfig(
                seed=base_seed + w_i * 19,
                duration_ms=duration_ms,
                fps=fps_list[w_i % len(fps_list)],
                crowd_density=densities[w_i % len(densities)],
                randomize_cameras=True,
                enable_dynamic_behaviors=True,
            )
        )
        for role in ("inside", "outside"):
            # Maintain per-actor smoothed track state (box, velocity, score, last_frame)
            tracks: dict[int, dict[str, Any]] = {}
            for f_idx, fr in enumerate(w["frames"]):
                cf = fr[role]
                rows = cf["det_rows"]
                aids = cf["det_actor_ids"]
                if len(rows) == 0:
                    continue

                # Compare active & recently lost tracks (gap <= 45) against current detections
                for tid, st in list(tracks.items()):
                    gap = f_idx - int(st["frame"])
                    if gap <= 0 or gap > 45:
                        continue
                    # Linearly predicted box (with mild velocity damping for long gaps)
                    vx, vy = st["vel"]
                    eff = gap if gap <= 3 else (1.0 - (0.90 ** gap)) / 0.10
                    lbox = st["box"]
                    pbox = np.array(
                        [lbox[0] + vx * eff, lbox[1] + vy * eff, lbox[2] + vx * eff, lbox[3] + vy * eff],
                        dtype=np.float32,
                    )
                    vnorm = math.hypot(vx, vy) + 1e-5
                    vdir = np.array([vx / vnorm, vy / vnorm], dtype=np.float32)
                    th = max(1.0, float(lbox[3] - lbox[1]))
                    tcx = 0.5 * float(pbox[0] + pbox[2])
                    tcy = 0.5 * float(pbox[1] + pbox[3])

                    for d_i in range(len(rows)):
                        det_box = rows[d_i, :4]
                        det_score = float(rows[d_i, 4])
                        det_aid = int(aids[d_i])
                        is_same = (det_aid == tid)
                        # Filter far-away trivial negatives; keep all positives + hard negatives
                        dcx = 0.5 * float(det_box[0] + det_box[2])
                        dcy = 0.5 * float(det_box[1] + det_box[3])
                        dist_h = math.hypot(dcx - tcx, dcy - tcy) / th
                        if not is_same and dist_h > 1.8:
                            continue
                        if is_same and gap > 1 and dist_h > 2.5:
                            continue
                        feat = _pair_features(
                            pred_box=pbox,
                            last_obs_box=lbox,
                            det_box=det_box,
                            trk_vel_dir=vdir,
                            trk_score=float(st["score"]),
                            det_score=det_score,
                            lost_age=gap,
                        )
                        # Keep all gap>=2 pairs & hard negatives; subsample trivial gap=1 positives slightly
                        if is_same and gap == 1 and (f_idx + tid) % 3 != 0:
                            continue
                        xs.append(feat)
                        ys.append(0.0 if is_same else 1.0)

                # Update track states from current detections
                for d_i in range(len(rows)):
                    aid = int(aids[d_i])
                    dbox = rows[d_i, :4].copy()
                    dscore = float(rows[d_i, 4])
                    if aid in tracks:
                        prev = tracks[aid]
                        dt_f = max(1, f_idx - int(prev["frame"]))
                        old_cx = 0.5 * float(prev["box"][0] + prev["box"][2])
                        old_cy = 0.5 * float(prev["box"][1] + prev["box"][3])
                        new_cx = 0.5 * float(dbox[0] + dbox[2])
                        new_cy = 0.5 * float(dbox[1] + dbox[3])
                        nvx = (new_cx - old_cx) / dt_f
                        nvy = (new_cy - old_cy) / dt_f
                        ovx, ovy = prev["vel"]
                        tracks[aid] = {
                            "box": dbox,
                            "vel": (0.65 * ovx + 0.35 * nvx, 0.65 * ovy + 0.35 * nvy),
                            "score": dscore,
                            "frame": f_idx,
                        }
                    else:
                        tracks[aid] = {"box": dbox, "vel": (0.0, 0.0), "score": dscore, "frame": f_idx}

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class CostMLPNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(12, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)

    def export_flat_weights(self) -> list[float]:
        w1 = self.fc1.weight.detach().cpu().numpy().astype(np.float32).reshape(-1)
        b1 = self.fc1.bias.detach().cpu().numpy().astype(np.float32).reshape(-1)
        w2 = self.fc2.weight.detach().cpu().numpy().astype(np.float32).reshape(-1)
        b2 = self.fc2.bias.detach().cpu().numpy().astype(np.float32).reshape(-1)
        flat = np.concatenate([w1, b1, w2, b2], axis=0)
        assert len(flat) == 449
        return [float(v) for v in flat]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-worlds", type=int, default=80)
    parser.add_argument("--val-worlds", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--neg-weight", type=float, default=1.35)
    parser.add_argument("--out", type=str, default="pipeline/tracking/output/cost_mlp_v1.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    x_tr, y_tr = extract_synthetic_pairs(base_seed=1000, num_worlds=args.train_worlds)
    x_va, y_va = extract_synthetic_pairs(base_seed=9000, num_worlds=args.val_worlds)
    print(
        f"Extracted train={len(x_tr)} (same={(y_tr==0).sum()}, diff={(y_tr==1).sum()}), "
        f"val={len(x_va)} (same={(y_va==0).sum()}, diff={(y_va==1).sum()}) in {time.perf_counter()-t0:.1f}s"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = CostMLPNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    xt = torch.from_numpy(x_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    xv = torch.from_numpy(x_va).to(device)
    yv = torch.from_numpy(y_va).to(device)
    # Balance positive (cost=0) vs negative (cost=1), slightly upweighting negatives to prevent ID merges
    n_same = max(1, int((y_tr == 0).sum()))
    n_diff = max(1, int((y_tr == 1).sum()))
    pos_w = torch.tensor([args.neg_weight * (n_same / n_diff)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_val = 1e9
    best_weights: list[float] = []
    n_samples = len(xt)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for i in range(0, n_samples, args.batch_size):
            idx = perm[i : i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v_logits = model(xv)
            v_loss = float(nn.functional.binary_cross_entropy_with_logits(v_logits, yv).item())
            v_probs = torch.sigmoid(v_logits)
            v_acc = float(((v_probs >= 0.5).float() == yv).float().mean().item())
        if v_loss < best_val:
            best_val = v_loss
            best_weights = model.export_flat_weights()
        if ep in (1, 10, 20, args.epochs):
            print(f"epoch {ep:2d} | val_bce={v_loss:.4f} | val_acc={v_acc*100:.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": "12->32->1_relu_sigmoid",
        "param_count": 449,
        "train_worlds": args.train_worlds,
        "val_worlds": args.val_worlds,
        "best_val_bce": round(best_val, 5),
        "weights": best_weights,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {out_path} (best_val_bce={best_val:.5f})")


if __name__ == "__main__":
    main()
