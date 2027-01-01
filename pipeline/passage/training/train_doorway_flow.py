"""Synthetic-only trainer for DoorwayFlowModel (zero-cap continuous-time 15 Hz TCN)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from pipeline.passage.training.source_binding import synthetic_cache_binding, require_cache_binding, artifact_binding

from pipeline.passage.doorway_flow import (
    CAUSAL_TARGET_DELAY_MS,
    MAX_SLOTS,
    META_DIM,
    MIN_PEAK_SEP_MS,
    TICK_MS,
    TOK_DIM,
    DoorwayFlowEnsembleModel,
    DoorwayFlowFeatureBuilder,
    DoorwayFlowModel,
    save_doorway_flow_checkpoint,
)
from pipeline.passage.training.curriculum import (
    CurriculumCounts,
    build_curriculum,
)
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    initialize_cpu_worker,
)
from pipeline.passage.training.general_world import (
    GeneralWorldConfig,
    general_world_to_tape,
    generate_general_world,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.train import samples_for_world
from pipeline.passage.training.train_track_pair import (
    _with_domain_randomization,
    _world_truth,
)
from pipeline.runtime.types import PersonTrack


def _extract_tape_seq(
    tape: Any,
    truths: Sequence[Any],
    world_id: str,
    sigma_ms: float,
) -> dict[str, Any] | None:
    """Replay a RuntimeTape through DoorwayFlowFeatureBuilder and build Gaussian crossing targets."""
    if tape is None or not tape.camera_samples:
        return None
    builder = DoorwayFlowFeatureBuilder()
    in_toks_l: list[np.ndarray] = []
    in_mask_l: list[np.ndarray] = []
    out_toks_l: list[np.ndarray] = []
    out_mask_l: list[np.ndarray] = []
    meta_l: list[np.ndarray] = []
    tick_ts: list[float] = []
    next_tick: list[float | None] = [None]

    class _Collector:
        settle_ms = 0.0

        def observe_stream(
            self,
            *,
            slot_id: str,
            camera_role: str,
            timestamp_ms: float,
            frame_index: int,
            frame_size: tuple[int, int],
            person_tracks: Sequence[PersonTrack],
            tracker_lifecycle: Any,
        ) -> None:
            del slot_id, frame_index, tracker_lifecycle
            builder.observe(
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                frame_size=frame_size,
                person_tracks=person_tracks,
            )

        def advance(self, timestamp_ms: float) -> None:
            now_ms = float(timestamp_ms)
            if next_tick[0] is None:
                next_tick[0] = now_ms
            while next_tick[0] <= now_ms + 1e-6:
                it, im, ot, om, mt = builder.sample_tick(next_tick[0])
                in_toks_l.append(it)
                in_mask_l.append(im)
                out_toks_l.append(ot)
                out_mask_l.append(om)
                meta_l.append(mt)
                tick_ts.append(next_tick[0])
                next_tick[0] += TICK_MS

        def flush(self, timestamp_ms: float) -> None:
            del timestamp_ms

        def snapshot(self) -> dict[str, Any]:
            return {"events": []}

    replay_runtime_tape(_Collector(), tape)
    if len(tick_ts) < 5:
        return None

    T = len(tick_ts)
    ts_arr = np.asarray(tick_ts, dtype=np.float32)
    targets = np.zeros((T, 2), dtype=np.float32)
    truth_list: list[tuple[str, float]] = []
    for tr in truths:
        d = str(tr.direction)
        t_ev = float(tr.timestamp_ms)
        truth_list.append((d, t_ev))
        col = 0 if d == "entry" else 1
        center = t_ev + CAUSAL_TARGET_DELAY_MS
        gauss = np.exp(-0.5 * ((ts_arr - center) / sigma_ms) ** 2)
        targets[:, col] = np.maximum(targets[:, col], gauss)

    return {
        "world_id": str(world_id),
        "in_toks": np.stack(in_toks_l).astype(np.float16),
        "in_mask": np.stack(in_mask_l),
        "out_toks": np.stack(out_toks_l).astype(np.float16),
        "out_mask": np.stack(out_mask_l),
        "meta": np.stack(meta_l).astype(np.float32),
        "targets": targets,
        "tick_ts": ts_arr,
        "truths": truth_list,
    }


def _extract_world_seq(task: tuple[Any, ...]) -> dict[str, Any] | None:
    item, sigma_ms = task
    build = samples_for_world(
        item,
        start_observe_seconds=1.0,
        include_pose=False,
        retain_scorer_labels=False,
    )
    return _extract_tape_seq(build.tape, _world_truth(item), str(item.world.world_id), float(sigma_ms))


def _extract_general_world_seq(task: tuple[int, float, str, str, float]) -> dict[str, Any] | None:
    seed, fps, density, tracker_yaml, sigma_ms = task
    world = generate_general_world(
        GeneralWorldConfig(
            seed=int(seed),
            duration_ms=10_000.0,
            fps=float(fps),
            crowd_density=str(density),
        )
    )
    bundle = general_world_to_tape(world, tracker_yaml=str(tracker_yaml))
    return _extract_tape_seq(bundle.tape, bundle.truths, str(bundle.world_id), float(sigma_ms))


class FlowSeqDataset(Dataset):
    def __init__(self, seqs: Sequence[dict[str, Any]], *, augment: bool = False, cam_drop_prob: float = 0.0) -> None:
        self.seqs = list(seqs)
        self.augment = augment
        self.cam_drop_prob = float(cam_drop_prob)

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.seqs[idx]
        in_toks = s["in_toks"].astype(np.float32).copy()
        in_mask = s["in_mask"].copy()
        out_toks = s["out_toks"].astype(np.float32).copy()
        out_mask = s["out_mask"].copy()
        meta = s["meta"].copy()
        targets = s["targets"].copy()

        if self.augment:
            # 1. Inject 3-10 stationary seated classroom background distractors into inside camera
            #    so the model learns to ignore 10+ seated students completely.
            if random.random() < 0.55:
                T = in_toks.shape[0]
                n_bg = random.randint(3, 10)
                for _ in range(n_bg):
                    cx0 = random.uniform(0.05, 0.95)
                    cy0 = random.uniform(0.70, 0.92)
                    h0 = random.uniform(0.10, 0.40)
                    w0 = h0 * random.uniform(0.35, 0.75)
                    yb = min(1.0, cy0 + 0.5 * h0)
                    asp = (w0 / max(h0, 1e-3)) / 2.0
                    # Find first free slot across sequence
                    free_slots = np.flatnonzero(~in_mask.any(axis=0))
                    if len(free_slots) == 0:
                        break
                    sl = int(free_slots[0])
                    in_toks[:, sl, 0] = cx0 + np.random.normal(0.0, 0.002, size=T)
                    in_toks[:, sl, 1] = cy0 + np.random.normal(0.0, 0.002, size=T)
                    in_toks[:, sl, 2] = w0
                    in_toks[:, sl, 3] = h0
                    in_toks[:, sl, 4] = yb
                    in_toks[:, sl, 5] = asp
                    in_toks[:, sl, 6:10] = np.random.normal(0.0, 0.008, size=(T, 4))
                    in_mask[:, sl] = True
                meta[:, 0] = 1.0

            # 2. Mild bbox jitter
            in_toks[:, :, :5] += np.random.normal(0.0, 0.004, size=(*in_toks.shape[:2], 5)).astype(np.float32) * in_mask[:, :, None]
            out_toks[:, :, :5] += np.random.normal(0.0, 0.004, size=(*out_toks.shape[:2], 5)).astype(np.float32) * out_mask[:, :, None]

            # 3. Partial-occlusion / close-up height augmentation (25%)
            if random.random() < 0.25:
                for toks, msk in ((in_toks, in_mask), (out_toks, out_mask)):
                    if random.random() < 0.5:
                        scale = random.uniform(0.32, 0.65)
                    else:
                        scale = random.uniform(1.15, 1.55)
                    toks[:, :, 3] = np.clip(toks[:, :, 3] * scale, 0.06, 0.99) * msk
                    toks[:, :, 5] = np.clip((toks[:, :, 2] / np.maximum(toks[:, :, 3], 1e-3)) / 2.0, 0.0, 2.0) * msk

            # 4. Optional single-camera dropout
            if self.cam_drop_prob > 0.0 and random.random() < self.cam_drop_prob:
                if random.random() < 0.6:
                    out_toks[:] = 0.0
                    out_mask[:] = False
                    meta[:, 3:6] = 0.0
                else:
                    in_toks[:] = 0.0
                    in_mask[:] = False
                    meta[:, 0:3] = 0.0

        return {
            "in_toks": in_toks,
            "in_mask": in_mask,
            "out_toks": out_toks,
            "out_mask": out_mask,
            "meta": meta,
            "targets": targets,
        }


def _collate_pad(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_t = max(b["meta"].shape[0] for b in batch)
    bsz = len(batch)
    in_toks = torch.zeros((bsz, max_t, MAX_SLOTS, TOK_DIM), dtype=torch.float32)
    in_mask = torch.zeros((bsz, max_t, MAX_SLOTS), dtype=torch.bool)
    out_toks = torch.zeros((bsz, max_t, MAX_SLOTS, TOK_DIM), dtype=torch.float32)
    out_mask = torch.zeros((bsz, max_t, MAX_SLOTS), dtype=torch.bool)
    meta = torch.zeros((bsz, max_t, META_DIM), dtype=torch.float32)
    targets = torch.zeros((bsz, max_t, 2), dtype=torch.float32)
    valid_t = torch.zeros((bsz, max_t), dtype=torch.bool)
    for i, b in enumerate(batch):
        t = b["meta"].shape[0]
        in_toks[i, :t] = torch.from_numpy(b["in_toks"])
        in_mask[i, :t] = torch.from_numpy(b["in_mask"])
        out_toks[i, :t] = torch.from_numpy(b["out_toks"])
        out_mask[i, :t] = torch.from_numpy(b["out_mask"])
        meta[i, :t] = torch.from_numpy(b["meta"])
        targets[i, :t] = torch.from_numpy(b["targets"])
        valid_t[i, :t] = True
    return {
        "in_toks": in_toks,
        "in_mask": in_mask,
        "out_toks": out_toks,
        "out_mask": out_mask,
        "meta": meta,
        "targets": targets,
        "valid_t": valid_t,
    }


def _decode_seq_peaks(ts: np.ndarray, probs: np.ndarray, thr: float) -> list[float]:
    n = len(ts)
    last_emit = -1e9
    emitted: list[float] = []
    # Offline equivalent of causal local peak decoder
    for i in range(n):
        p = float(probs[i])
        if p < thr:
            continue
        t = float(ts[i])
        if t - last_emit < MIN_PEAK_SEP_MS:
            continue
        # Local max within +-500ms
        lo = max(0, i - 8)
        hi = min(n, i + 9)
        if p >= float(probs[lo:hi].max()) - 1e-6:
            last_emit = t
            emitted.append(max(0.0, t - CAUSAL_TARGET_DELAY_MS))
    return emitted


def _match_ts(preds: list[float], truths: list[float], tol_ms: float = 3_000.0) -> tuple[int, int, int]:
    pairs = sorted(
        (abs(et - tt), ei, ti)
        for ei, et in enumerate(preds)
        for ti, tt in enumerate(truths)
        if abs(et - tt) <= tol_ms
    )
    ue: set[int] = set()
    ut: set[int] = set()
    for _, ei, ti in pairs:
        if ei not in ue and ti not in ut:
            ue.add(ei)
            ut.add(ti)
    tp = len(ut)
    return tp, len(preds) - tp, len(truths) - tp


def main(argv: Sequence[str] | None = None) -> None:
    configure_development_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--select-beta", type=float, default=0.65)
    parser.add_argument("--tcn-channels", type=int, default=128)
    parser.add_argument("--pool-heads", type=int, default=2)
    parser.add_argument("--dilations", type=str, default="1,2,4,8")
    parser.add_argument("--pos-weight", type=float, default=4.0)
    parser.add_argument("--sigma-ms", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--cam-drop-prob", type=float, default=0.0)
    parser.add_argument("--doorway-pause-count", type=int, default=0)
    parser.add_argument("--long-gap-neg-count", type=int, default=0)
    parser.add_argument("--general-world-count", type=int, default=0)
    parser.add_argument("--general-world-dev-count", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("pipeline/passage/output/doorway_flow_v1"))
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--base-cache-path", type=Path, default=None)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache_path or (args.out_dir / f"flow_cache_s{args.scale}_seed{args.seed}.pt")

    cache_binding = synthetic_cache_binding(
        {
            key: getattr(args, key)
            for key in (
                'scale', 'seed', 'sigma_ms',
                'doorway_pause_count', 'long_gap_neg_count',
                'general_world_count', 'general_world_dev_count',
            )
        }
    )

    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        require_cache_binding(cached, cache_binding)
        train_seqs = cached["train_seqs"]
        dev_seqs = cached["dev_seqs"]
        print(json.dumps({"phase": "cache_loaded", "train_seqs": len(train_seqs), "dev_seqs": len(dev_seqs)}), flush=True)
    else:
        sigma_ms = float(args.sigma_ms)
        if args.base_cache_path is not None and args.base_cache_path.is_file():
            base_cached = torch.load(args.base_cache_path, map_location="cpu", weights_only=False)
            train_seqs = list(base_cached["train_seqs"])
            dev_seqs = list(base_cached["dev_seqs"])
            print(json.dumps({"phase": "base_cache_loaded", "base_cache": str(args.base_cache_path), "train_seqs": len(train_seqs), "dev_seqs": len(dev_seqs)}), flush=True)
        else:
            t0 = time.perf_counter()
            def s(n: int) -> int:
                return max(4, int(round(n * args.scale)))
            train_counts = CurriculumCounts(
                ordinary=s(200), crowded=s(160), mirrored_crowded=s(160),
                reverse_edge_negative=s(100), slow_out_and_back=s(80),
                archive_failure_per_pattern=s(24), near_jamb_transfer=s(80),
                inside_edge_entry_transfer=s(80), multi_crossing=s(120),
                local_multiplicity=s(80), handoff_robustness=s(64),
                dense_crowd=s(200), tangential_edge_transfer=s(64),
                doorway_pause_crossing=(s(args.doorway_pause_count) if args.doorway_pause_count > 0 else 0),
                long_gap_unrelated=(s(args.long_gap_neg_count) if args.long_gap_neg_count > 0 else 0),
            )
            dev_counts = CurriculumCounts(
                ordinary=48, crowded=40, mirrored_crowded=40,
                reverse_edge_negative=24, slow_out_and_back=20,
                archive_failure_per_pattern=8, near_jamb_transfer=20,
                inside_edge_entry_transfer=20, multi_crossing=32,
                local_multiplicity=20, handoff_robustness=16,
                dense_crowd=64, tangential_edge_transfer=20,
                doorway_pause_crossing=(max(8, args.doorway_pause_count // 4) if args.doorway_pause_count > 0 else 0),
                long_gap_unrelated=(max(8, args.long_gap_neg_count // 4) if args.long_gap_neg_count > 0 else 0),
            )
            train_items = _with_domain_randomization(
                build_curriculum(split="df-train", counts=train_counts, base_seed=args.seed + 100),
                seed_salt=f"df-tr-{args.seed}",
            )
            dev_items = _with_domain_randomization(
                build_curriculum(split="df-dev", counts=dev_counts, base_seed=args.seed + 9001),
                seed_salt=f"df-dv-{args.seed}",
            )
            print(json.dumps({"phase": "curriculum_built", "train_worlds": len(train_items), "dev_worlds": len(dev_items), "seconds": round(time.perf_counter() - t0, 2)}), flush=True)
            t1 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                train_seqs = [x for x in pool.map(_extract_world_seq, [(w, sigma_ms) for w in train_items], chunksize=4) if x is not None]
                dev_seqs = [x for x in pool.map(_extract_world_seq, [(w, sigma_ms) for w in dev_items], chunksize=4) if x is not None]
            print(json.dumps({"phase": "extracted", "train_seqs": len(train_seqs), "dev_seqs": len(dev_seqs), "seconds": round(time.perf_counter() - t1, 2)}), flush=True)

        if int(args.general_world_count) > 0:
            t_gw = time.perf_counter()
            gw_densities = ("light", "medium", "dense", "mixed")
            gw_fps_choices = (15.0, 20.0, 25.0, 30.0)
            gw_tasks = [
                (
                    args.seed + 300_000 + i,
                    gw_fps_choices[i % len(gw_fps_choices)],
                    gw_densities[i % len(gw_densities)],
                    "pipeline/tracking/hybrid_tracktrack.yaml" if (i % 2 == 1) else "pipeline/tracking/tracktrack.yaml",
                    sigma_ms,
                )
                for i in range(int(args.general_world_count))
            ]
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                gw_train = [x for x in pool.map(_extract_general_world_seq, gw_tasks, chunksize=4) if x is not None]
            train_seqs.extend(gw_train)
            print(json.dumps({"phase": "general_world_train_extract", "worlds": len(gw_train), "total_train_seqs": len(train_seqs), "seconds": round(time.perf_counter() - t_gw, 2)}), flush=True)

        if int(args.general_world_dev_count) > 0:
            t_gwd = time.perf_counter()
            gw_densities = ("light", "medium", "dense", "mixed")
            gw_fps_choices = (15.0, 20.0, 25.0, 30.0)
            gwd_tasks = [
                (
                    args.seed + 700_000 + i,
                    gw_fps_choices[i % len(gw_fps_choices)],
                    gw_densities[i % len(gw_densities)],
                    "pipeline/tracking/hybrid_tracktrack.yaml" if (i % 2 == 1) else "pipeline/tracking/tracktrack.yaml",
                    sigma_ms,
                )
                for i in range(int(args.general_world_dev_count))
            ]
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_cpu_worker) as pool:
                gw_dev = [x for x in pool.map(_extract_general_world_seq, gwd_tasks, chunksize=4) if x is not None]
            dev_seqs.extend(gw_dev)
            print(json.dumps({"phase": "general_world_dev_extract", "worlds": len(gw_dev), "total_dev_seqs": len(dev_seqs), "seconds": round(time.perf_counter() - t_gwd, 2)}), flush=True)
        torch.save({"binding": cache_binding, "train_seqs": train_seqs, "dev_seqs": dev_seqs}, cache_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_loader = DataLoader(FlowSeqDataset(dev_seqs, augment=False), batch_size=32, shuffle=False, collate_fn=_collate_pad)

    ens_size = max(1, int(args.ensemble))
    dilations = tuple(int(x.strip()) for x in str(args.dilations).split(",") if x.strip())
    pos_w_extra = max(0.0, float(args.pos_weight) - 1.0)
    members: list[DoorwayFlowModel] = []
    best_losses: list[float] = []
    for m_idx in range(ens_size):
        seed = args.seed + 1009 * m_idx
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = DoorwayFlowModel(
            pool_heads=int(args.pool_heads),
            tcn_channels=int(args.tcn_channels),
            dilations=dilations,
        ).to(device)
        train_loader = DataLoader(
            FlowSeqDataset(train_seqs, augment=True, cam_drop_prob=args.cam_drop_prob),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=_collate_pad,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        best_dv = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            tr_n = 0
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(batch["in_toks"], batch["in_mask"], batch["out_toks"], batch["out_mask"], batch["meta"])
                tgt = batch["targets"]
                vt = batch["valid_t"].unsqueeze(-1).to(logits.dtype)
                bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
                p = torch.sigmoid(logits)
                w_pos = 1.0 + pos_w_extra * tgt
                focal = ((tgt - p).abs().clamp(min=1e-4) ** 1.0)
                loss = (bce * w_pos * focal * vt).sum() / vt.sum().clamp(min=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_loss += float(loss.item()) * logits.shape[0]
                tr_n += logits.shape[0]
            sched.step()

            model.eval()
            dv_loss = 0.0
            dv_n = 0
            with torch.inference_mode():
                for batch in dev_loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    logits = model(batch["in_toks"], batch["in_mask"], batch["out_toks"], batch["out_mask"], batch["meta"])
                    tgt = batch["targets"]
                    vt = batch["valid_t"].unsqueeze(-1).to(logits.dtype)
                    bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
                    loss = (bce * (1.0 + 3.0 * tgt) * vt).sum() / vt.sum().clamp(min=1.0)
                    dv_loss += float(loss.item()) * logits.shape[0]
                    dv_n += logits.shape[0]
            dv_loss /= max(1, dv_n)
            if dv_loss < best_dv:
                best_dv = dv_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(json.dumps({"phase": "epoch", "member": m_idx, "epoch": epoch, "train_loss": round(tr_loss / max(1, tr_n), 5), "dev_loss": round(dv_loss, 5)}), flush=True)
        assert best_state is not None
        model.load_state_dict(best_state)
        model.cpu().eval()
        members.append(model)
        best_losses.append(best_dv)

    ens: DoorwayFlowModel | DoorwayFlowEnsembleModel = DoorwayFlowEnsembleModel(members) if ens_size > 1 else members[0]
    ens.to(device).eval()

    # Single-pass GPU evaluation on dev_seqs for instant threshold sweep
    dev_probs: list[tuple[np.ndarray, np.ndarray, list[tuple[str, float]]]] = []
    with torch.inference_mode():
        for seq in dev_seqs:
            it = torch.from_numpy(seq["in_toks"].astype(np.float32))[None].to(device)
            im = torch.from_numpy(seq["in_mask"])[None].to(device)
            ot = torch.from_numpy(seq["out_toks"].astype(np.float32))[None].to(device)
            om = torch.from_numpy(seq["out_mask"])[None].to(device)
            mt = torch.from_numpy(seq["meta"])[None].to(device)
            pr = torch.sigmoid(ens(it, im, ot, om, mt)[0]).detach().cpu().numpy()
            dev_probs.append((seq["tick_ts"], pr, seq["truths"]))

    beta2 = float(args.select_beta) ** 2
    best_th = {"entry": 0.5, "exit": 0.5}
    dev_summary: dict[str, Any] = {}
    for col, side in ((0, "entry"), (1, "exit")):
        best_k = (-1.0, -1.0)
        for th in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70):
            tp = fp = fn = 0
            for ts_arr, pr, trs in dev_probs:
                preds = _decode_seq_peaks(ts_arr, pr[:, col], th)
                gt = [t for d, t in trs if d == side]
                a, b, c = _match_ts(preds, gt)
                tp += a; fp += b; fn += c
            p = tp / max(1, tp + fp)
            r = tp / max(1, tp + fn)
            fb = (1.0 + beta2) * p * r / max(1e-9, beta2 * p + r)
            if (round(fb, 6), round(p, 6)) > best_k:
                best_k = (round(fb, 6), round(p, 6))
                best_th[side] = th
                dev_summary[side] = {"th": th, "tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4)}
        print(json.dumps({"phase": "dev_calibrated", "side": side, **dev_summary[side]}), flush=True)

    ens.cpu().eval()
    ckpt_path = args.out_dir / "doorway_flow_v1.pt"
    sha = save_doorway_flow_checkpoint(
        ckpt_path,
        model=ens,
        entry_threshold=best_th["entry"],
        exit_threshold=best_th["exit"],
        training_metadata={"dataset_cache": artifact_binding(cache_path), "best_losses": [round(x, 5) for x in best_losses], "synthetic_dev": dev_summary},
    )
    print(json.dumps({"phase": "complete", "checkpoint": str(ckpt_path), "sha256": sha, "thresholds": best_th, "synthetic_dev": dev_summary}), flush=True)


if __name__ == "__main__":
    main()
