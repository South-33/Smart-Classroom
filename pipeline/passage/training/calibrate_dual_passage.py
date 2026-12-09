"""Calibrate DualPassageRuntime (TrackPair + SceneCrossing v60) strictly on synthetic dev worlds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

import torch

from pipeline.passage.doorway_flow import DoorwayFlowRuntime
from pipeline.passage.dual_passage import (
    DEFAULT_CORROBORATE_WINDOW_MS,
    DEFAULT_SCENE_SOLO_WAIT_MS,
    DEFAULT_SOLO_DEDUP_WINDOW_MS,
    _build_track_pair_from_payload,
    save_dual_passage_checkpoint,
    upgrade_scene_payload_to_physical_time,
)
from pipeline.passage.scene_crossing import SceneCrossingRuntime
from pipeline.passage.training.resource_policy import (
    configure_development_environment,
    initialize_cpu_worker,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import synthetic_cache_binding, require_cache_binding, artifact_binding
from pipeline.passage.training.train_track_pair import PairSample


def _run_world_chunk(
    task: tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, list[Any]],
) -> list[dict[str, Any]]:
    tp_payload, sc_payload, df_payload, chunk = task
    out: list[dict[str, Any]] = []
    sc_tmp: Path | None = None
    df_tmp: Path | None = None
    try:
        if sc_payload is not None:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                sc_tmp = Path(tmp.name)
            torch.save(dict(sc_payload), sc_tmp)
        if df_payload is not None:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                df_tmp = Path(tmp.name)
            torch.save(dict(df_payload), df_tmp)

        for tape, truths, world_id in chunk:
            if tape is None:
                continue
            tp_w = _build_track_pair_from_payload(
                tp_payload,
                entry_threshold=0.15,
                exit_threshold=0.15,
                run_id=str(world_id),
                cache_key="cal-tp",
            )
            tp_snap = replay_runtime_tape(tp_w, tape)
            sc_scores: list[tuple[float, float, float]] = []
            sc_snap: dict[str, Any] = {"events": []}
            if sc_tmp is not None:
                sc_w = SceneCrossingRuntime(checkpoint_path=sc_tmp, run_id=f"{world_id}:sc")
                orig_adv = sc_w.advance

                def _wrapped_adv(ts_ms: float) -> None:
                    orig_adv(ts_ms)
                    ls = sc_w._latest_scores
                    if ls is not None:
                        e_p = max(float(ls.get("entry_probability", 0.0)), float(ls.get("entry_overflow_probability", 0.0)))
                        x_p = max(float(ls.get("exit_probability", 0.0)), float(ls.get("exit_overflow_probability", 0.0)))
                        sc_scores.append((float(ls["timestamp_ms"]), e_p, x_p))

                sc_w.advance = _wrapped_adv  # type: ignore[method-assign]
                sc_snap = replay_runtime_tape(sc_w, tape)

            df_scores: list[tuple[float, float, float]] = []
            if df_tmp is not None:
                df_w = DoorwayFlowRuntime(checkpoint_path=df_tmp, run_id=f"{world_id}:df")
                orig_df_adv = df_w.advance

                def _wrapped_df_adv(ts_ms: float) -> None:
                    orig_df_adv(ts_ms)
                    fls = df_w._latest_scores
                    if fls is not None:
                        df_scores.append((float(fls["timestamp_ms"]) - 533.333, float(fls.get("entry_probability", 0.0)), float(fls.get("exit_probability", 0.0))))

                df_w.advance = _wrapped_df_adv  # type: ignore[method-assign]
                replay_runtime_tape(df_w, tape)
            out.append(
                {
                    "world_id": str(world_id),
                    "truths": [(str(t.direction), float(t.timestamp_ms)) for t in truths],
                    "tp_events": [
                        (
                            str(e["direction"]),
                            float(e["timestamp_ms"]),
                            float(e.get("probability", 0.0)),
                            float(e.get("src_anchor_ms", e["timestamp_ms"])),
                            float(e.get("dst_anchor_ms", e["timestamp_ms"])),
                            float(e.get("gap_ms", 0.0)),
                        )
                        for e in tp_snap.get("events", [])
                    ],
                    "sc_events": [
                        (str(e["direction"]), float(e["timestamp_ms"]), float(e.get("confidence", e.get("probability", 0.0))))
                        for e in sc_snap.get("events", [])
                    ],
                    "sc_scores": sc_scores,
                    "df_scores": df_scores,
                }
            )
    finally:
        if sc_tmp is not None:
            sc_tmp.unlink(missing_ok=True)
        if df_tmp is not None:
            df_tmp.unlink(missing_ok=True)
    return out


def _match_counts(
    pred_ts: list[float],
    truth_ts: list[float],
    *,
    tolerance_ms: float = 3_000.0,
) -> tuple[int, int, int]:
    pairs: list[tuple[float, int, int]] = []
    for ei, et in enumerate(pred_ts):
        for ti, tt in enumerate(truth_ts):
            err = abs(et - tt)
            if err <= tolerance_ms:
                pairs.append((err, ei, ti))
    pairs.sort(key=lambda x: x[0])
    used_e: set[int] = set()
    used_t: set[int] = set()
    for _, ei, ti in pairs:
        if ei in used_e or ti in used_t:
            continue
        used_e.add(ei)
        used_t.add(ti)
    tp = len(used_t)
    return tp, len(pred_ts) - tp, len(truth_ts) - tp


def _eval_side(
    records: Sequence[dict[str, Any]],
    *,
    direction: str,
    pair_corroborated_th: float,
    scene_corroborate_th: float,
    pair_solo_th: float,
    scene_solo_th: float,
    scene_weak_pair_sc_th: float = 1.01,
    flow_corroborate_th: float = 1.01,
    scene_flow_sc_th: float = 1.01,
    scene_flow_df_th: float = 1.01,
    weak_pair_th: float = 0.15,
    corroborate_window_ms: float = DEFAULT_CORROBORATE_WINDOW_MS,
    solo_dedup_window_ms: float = DEFAULT_SOLO_DEDUP_WINDOW_MS,
    long_gap_threshold_ms: float | None = None,
    long_gap_pair_corroborated_th: float | None = None,
    long_gap_pair_solo_th: float | None = None,
    long_gap_scene_corroborate_th: float | None = None,
    long_gap_flow_corroborate_th: float | None = None,
) -> tuple[int, int, int]:
    idx = 1 if direction == "entry" else 2
    tot_tp = tot_fp = tot_fn = 0
    for rec in records:
        truths = [t for d, t in rec["truths"] if d == direction]
        scores = rec["sc_scores"]
        df_scores = rec.get("df_scores", [])
        tp_side: list[tuple[float, float, float, float, float]] = []
        for ev in rec["tp_events"]:
            if ev[0] != direction:
                continue
            if len(ev) >= 6:
                _, ts, p_tp, src_ts, dst_ts, gap_ms = ev[:6]
            else:
                _, ts, p_tp = ev[:3]
                src_ts, dst_ts, gap_ms = ts, ts, 0.0
            tp_side.append((ts, p_tp, src_ts, dst_ts, gap_ms))
        emitted: list[float] = []
        for ts, p_tp, src_ts, dst_ts, gap_ms in tp_side:
            is_long = long_gap_threshold_ms is not None and gap_ms > long_gap_threshold_ms
            p_solo_eff = (
                long_gap_pair_solo_th
                if is_long and long_gap_pair_solo_th is not None
                else pair_solo_th
            )
            p_corr_eff = (
                long_gap_pair_corroborated_th
                if is_long and long_gap_pair_corroborated_th is not None
                else pair_corroborated_th
            )
            s_corr_eff = (
                long_gap_scene_corroborate_th
                if is_long and long_gap_scene_corroborate_th is not None
                else scene_corroborate_th
            )
            f_corr_eff = (
                long_gap_flow_corroborate_th
                if is_long and long_gap_flow_corroborate_th is not None
                else flow_corroborate_th
            )
            if p_tp >= p_solo_eff:
                if is_long and any(
                    min(src_ts, dst_ts) - 1_200.0 <= et <= max(src_ts, dst_ts) + 1_200.0 for et in emitted
                ):
                    continue
                emitted.append(ts)
            elif p_tp >= p_corr_eff:
                span_lo = min(src_ts, dst_ts)
                span_hi = max(src_ts, dst_ts)
                if is_long and any(span_lo - 1_200.0 <= et <= span_hi + 1_200.0 for et in emitted):
                    continue
                lo, hi = span_lo - corroborate_window_ms, span_hi + corroborate_window_ms
                peak = 0.0
                for row in scores:
                    if lo <= row[0] <= hi and row[idx] > peak:
                        peak = row[idx]
                df_peak = 0.0
                if df_scores and f_corr_eff <= 1.0:
                    for row in df_scores:
                        if lo <= row[0] <= hi and row[idx] > df_peak:
                            df_peak = row[idx]
                if peak >= s_corr_eff or df_peak >= f_corr_eff:
                    emitted.append(ts)
        for d, ts, p_sc in rec["sc_events"]:
            if d != direction:
                continue
            if any(abs(et - ts) <= solo_dedup_window_ms for et in emitted):
                continue
            if p_sc >= scene_solo_th:
                emitted.append(ts)
            elif p_sc >= scene_weak_pair_sc_th and any(
                p_tp >= weak_pair_th and abs(t_tp - ts) <= 2_000.0 for t_tp, p_tp, _, _, _ in tp_side
            ):
                emitted.append(ts)
            elif df_scores and p_sc >= scene_flow_sc_th and scene_flow_df_th <= 1.0:
                lo, hi = ts - corroborate_window_ms, ts + corroborate_window_ms
                df_peak = 0.0
                for row in df_scores:
                    if lo <= row[0] <= hi and row[idx] > df_peak:
                        df_peak = row[idx]
                if df_peak >= scene_flow_df_th:
                    emitted.append(ts)
        tp, fp, fn = _match_counts(emitted, truths)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
    return tot_tp, tot_fp, tot_fn


def main(argv: Sequence[str] | None = None) -> None:
    configure_development_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-pair-ckpt", type=Path, required=True)
    parser.add_argument(
        "--scene-ckpt",
        type=Path,
        default=Path("pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"),
    )
    parser.add_argument("--flow-ckpt", type=Path, default=None)
    parser.add_argument("--dev-cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--select-beta", type=float, default=0.65)
    parser.add_argument("--override-pair-min-gap-ms", type=float, default=None)
    parser.add_argument("--override-pair-max-gap-ms", type=float, default=None)
    parser.add_argument("--override-exit-pair-min-gap-ms", type=float, default=None)
    parser.add_argument("--override-exit-pair-max-gap-ms", type=float, default=None)
    parser.add_argument("--reuse-scene-flow-cache", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--symmetric-fusion", action="store_true", help="Share identical fusion thresholds across entry and exit.")
    parser.add_argument("--disable-weak-pair", action="store_true", help="Disable scene_weak_pair_sc_th (set 1.01).")
    parser.add_argument("--long-gap-threshold-ms", type=float, default=None, help="Enable two-tier long-gap calibration for TrackPair pairs with gap_ms > threshold.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    sys.modules["__main__"].PairSample = PairSample  # type: ignore[attr-defined]
    tp_payload = torch.load(args.track_pair_ckpt, map_location="cpu", weights_only=True)
    if any(
        x is not None
        for x in (
            args.override_pair_min_gap_ms,
            args.override_pair_max_gap_ms,
            args.override_exit_pair_min_gap_ms,
            args.override_exit_pair_max_gap_ms,
        )
    ):
        tp_payload = dict(tp_payload)
        tp_arch = dict(tp_payload["architecture"])
        if args.override_pair_min_gap_ms is not None:
            tp_arch["pair_min_gap_ms"] = float(args.override_pair_min_gap_ms)
        if args.override_pair_max_gap_ms is not None:
            tp_arch["pair_max_gap_ms"] = float(args.override_pair_max_gap_ms)
        if args.override_exit_pair_min_gap_ms is not None:
            tp_arch["exit_pair_min_gap_ms"] = float(args.override_exit_pair_min_gap_ms)
        if args.override_exit_pair_max_gap_ms is not None:
            tp_arch["exit_pair_max_gap_ms"] = float(args.override_exit_pair_max_gap_ms)
        tp_payload["architecture"] = tp_arch
    sc_raw = torch.load(args.scene_ckpt, map_location="cpu", weights_only=True)
    sc_payload = upgrade_scene_payload_to_physical_time(sc_raw)
    df_payload = (
        torch.load(args.flow_ckpt, map_location="cpu", weights_only=True)
        if args.flow_ckpt is not None
        else None
    )
    cached = torch.load(args.dev_cache, map_location="cpu", weights_only=False)
    dev_worlds = list(cached["dev_worlds"])

    n_workers = max(1, int(args.workers))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    replay_cache = args.out_dir / "dev_replay_cache.pt"
    shared_binding = synthetic_cache_binding({}, dict(scene=args.scene_ckpt, flow=args.flow_ckpt, development=args.dev_cache))
    cache_binding = synthetic_cache_binding({}, dict(track_pair=args.track_pair_ckpt,
        scene=args.scene_ckpt, flow=args.flow_ckpt, development=args.dev_cache,
        reuse=args.reuse_scene_flow_cache))
    if replay_cache.is_file():
        cached_replay = torch.load(replay_cache, map_location="cpu", weights_only=False)
        require_cache_binding(cached_replay, cache_binding)
        records = cached_replay["records"]
    else:
        reuse_sf: dict[str, dict[str, Any]] | None = None
        if args.reuse_scene_flow_cache is not None and args.reuse_scene_flow_cache.is_file():
            reused = torch.load(args.reuse_scene_flow_cache, map_location="cpu", weights_only=False)
            if not isinstance(reused, dict) or reused.get("shared_scene_flow_binding") != shared_binding:
                raise ValueError("Reused scene/flow cache inputs changed or are unbound; use a new cache")
            reuse_sf = {str(r["world_id"]): r for r in reused["records"]}
        chunk_size = max(1, (len(dev_worlds) + n_workers - 1) // n_workers)
        chunks = [dev_worlds[i : i + chunk_size] for i in range(0, len(dev_worlds), chunk_size)]
        records = []
        run_sc = None if reuse_sf is not None else sc_payload
        run_df = None if reuse_sf is not None else df_payload
        with ProcessPoolExecutor(max_workers=n_workers, initializer=initialize_cpu_worker) as pool:
            for part in pool.map(_run_world_chunk, [(tp_payload, run_sc, run_df, c) for c in chunks]):
                records.extend(part)
        if reuse_sf is not None:
            for rec in records:
                sf = reuse_sf[str(rec["world_id"])]
                rec["sc_events"] = sf["sc_events"]
                rec["sc_scores"] = sf["sc_scores"]
                rec["df_scores"] = sf["df_scores"]
        torch.save(dict(binding=cache_binding, shared_scene_flow_binding=shared_binding, records=records), replay_cache)
    print(json.dumps({"phase": "dev_replayed", "worlds": len(records), "seconds": round(time.perf_counter() - t0, 2)}), flush=True)

    for name, fn_args in (
        ("track_pair_only_0.30", (0.30, 0.0, 0.30, 1.1)),
        ("scene_v60_only", (1.1, 1.1, 1.1, 0.0)),
    ):
        tp_e, fp_e, fn_e = _eval_side(records, direction="entry", pair_corroborated_th=fn_args[0], scene_corroborate_th=fn_args[1], pair_solo_th=fn_args[2], scene_solo_th=fn_args[3])
        tp_x, fp_x, fn_x = _eval_side(records, direction="exit", pair_corroborated_th=fn_args[0], scene_corroborate_th=fn_args[1], pair_solo_th=fn_args[2], scene_solo_th=fn_args[3])
        tp, fp, fn = tp_e + tp_x, fp_e + fp_x, fn_e + fn_x
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        print(json.dumps({"phase": "baseline", "name": name, "tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(2*p*r/max(1e-9, p+r), 4)}), flush=True)

    beta2 = float(args.select_beta) ** 2
    fusion: dict[str, Any] = {
        "corroborate_window_ms": DEFAULT_CORROBORATE_WINDOW_MS,
        "solo_dedup_window_ms": DEFAULT_SOLO_DEDUP_WINDOW_MS,
        "scene_solo_wait_ms": DEFAULT_SCENE_SOLO_WAIT_MS,
    }
    summary: dict[str, Any] = {}
    weak_grid = (1.01,) if args.disable_weak_pair else (0.50, 0.60, 1.01)
    dir_groups = (("entry", "exit"),) if args.symmetric_fusion else (("entry",), ("exit",))
    lg_thr = float(args.long_gap_threshold_ms) if args.long_gap_threshold_ms is not None else None
    for dirs in dir_groups:
        direction = dirs[0]
        best_key = (-1.0, -1.0)
        best_cfg: dict[str, Any] = {}
        best_counts = (0, 0, 0)
        for p_corr in (0.25, 0.35, 0.45, 0.55):
            for s_corr in (0.35, 0.45, 0.55, 0.65):
                for p_solo in (0.92, 0.96, 0.985, 1.01):
                    for s_solo in (0.72, 0.78, 0.85, 0.92, 1.01):
                        if p_solo < p_corr:
                            continue
                        for s_weak in weak_grid:
                            tp = fp = fn = 0
                            for d_i in dirs:
                                a, b, c = _eval_side(
                                    records,
                                    direction=d_i,
                                    pair_corroborated_th=p_corr,
                                    scene_corroborate_th=s_corr,
                                    pair_solo_th=p_solo,
                                    scene_solo_th=s_solo,
                                    scene_weak_pair_sc_th=s_weak,
                                    long_gap_threshold_ms=lg_thr,
                                    long_gap_pair_corroborated_th=(1.01 if lg_thr is not None else None),
                                    long_gap_pair_solo_th=(1.01 if lg_thr is not None else None),
                                    long_gap_scene_corroborate_th=(1.01 if lg_thr is not None else None),
                                    long_gap_flow_corroborate_th=(1.01 if lg_thr is not None else None),
                                )
                                tp += a; fp += b; fn += c
                            p = tp / max(1, tp + fp)
                            r = tp / max(1, tp + fn)
                            fb = (1.0 + beta2) * p * r / max(1e-9, beta2 * p + r)
                            key = (round(fb, 6), round(p, 6))
                            if key > best_key:
                                best_key = key
                                best_counts = (tp, fp, fn)
                                best_cfg = {
                                    "pair_corroborated_th": p_corr,
                                    "scene_corroborate_th": s_corr,
                                    "pair_solo_th": p_solo,
                                    "scene_solo_th": s_solo,
                                    "scene_weak_pair_sc_th": s_weak,
                                }
        if df_payload is not None:
            base_cfg = dict(best_cfg)
            for f_corr in (0.50, 0.60, 0.70, 0.80, 1.01):
                for sf_sc in (0.45, 0.55, 0.65, 1.01):
                    for sf_df in (0.45, 0.55, 0.65, 0.75, 1.01):
                        if (sf_sc > 1.0) != (sf_df > 1.0):
                            continue
                        tp = fp = fn = 0
                        for d_i in dirs:
                            a, b, c = _eval_side(
                                records,
                                direction=d_i,
                                pair_corroborated_th=base_cfg["pair_corroborated_th"],
                                scene_corroborate_th=base_cfg["scene_corroborate_th"],
                                pair_solo_th=base_cfg["pair_solo_th"],
                                scene_solo_th=base_cfg["scene_solo_th"],
                                scene_weak_pair_sc_th=base_cfg["scene_weak_pair_sc_th"],
                                flow_corroborate_th=f_corr,
                                scene_flow_sc_th=sf_sc,
                                scene_flow_df_th=sf_df,
                                long_gap_threshold_ms=lg_thr,
                                long_gap_pair_corroborated_th=(1.01 if lg_thr is not None else None),
                                long_gap_pair_solo_th=(1.01 if lg_thr is not None else None),
                                long_gap_scene_corroborate_th=(1.01 if lg_thr is not None else None),
                                long_gap_flow_corroborate_th=(1.01 if lg_thr is not None else None),
                            )
                            tp += a; fp += b; fn += c
                        p = tp / max(1, tp + fp)
                        r = tp / max(1, tp + fn)
                        fb = (1.0 + beta2) * p * r / max(1e-9, beta2 * p + r)
                        key = (round(fb, 6), round(p, 6))
                        if key > best_key:
                            best_key = key
                            best_counts = (tp, fp, fn)
                            best_cfg = {
                                **base_cfg,
                                "flow_corroborate_th": f_corr,
                                "scene_flow_sc_th": sf_sc,
                                "scene_flow_df_th": sf_df,
                            }
        if lg_thr is not None:
            base_cfg = dict(best_cfg)
            best_cfg = {
                **base_cfg,
                "long_gap_threshold_ms": lg_thr,
                "long_gap_pair_corroborated_th": 1.01,
                "long_gap_pair_solo_th": 1.01,
                "long_gap_scene_corroborate_th": 1.01,
                "long_gap_flow_corroborate_th": 1.01,
            }
            lg_flow_grid = (0.35, 0.45, 0.55, 0.65, 1.01) if df_payload is not None else (1.01,)
            for lg_p_corr in (0.50, 0.65, 0.75, 0.85, 0.92, 1.01):
                for lg_s_corr in (0.25, 0.35, 0.45, 0.55, 1.01):
                    for lg_f_corr in lg_flow_grid:
                        for lg_p_solo in (0.90, 0.94, 0.97, 0.99, 1.01):
                            if lg_p_solo < lg_p_corr:
                                continue
                            tp = fp = fn = 0
                            for d_i in dirs:
                                a, b, c = _eval_side(
                                    records,
                                    direction=d_i,
                                    pair_corroborated_th=base_cfg["pair_corroborated_th"],
                                    scene_corroborate_th=base_cfg["scene_corroborate_th"],
                                    pair_solo_th=base_cfg["pair_solo_th"],
                                    scene_solo_th=base_cfg["scene_solo_th"],
                                    scene_weak_pair_sc_th=base_cfg["scene_weak_pair_sc_th"],
                                    flow_corroborate_th=base_cfg.get("flow_corroborate_th", 1.01),
                                    scene_flow_sc_th=base_cfg.get("scene_flow_sc_th", 1.01),
                                    scene_flow_df_th=base_cfg.get("scene_flow_df_th", 1.01),
                                    long_gap_threshold_ms=lg_thr,
                                    long_gap_pair_corroborated_th=lg_p_corr,
                                    long_gap_pair_solo_th=lg_p_solo,
                                    long_gap_scene_corroborate_th=lg_s_corr,
                                    long_gap_flow_corroborate_th=lg_f_corr,
                                )
                                tp += a; fp += b; fn += c
                            p = tp / max(1, tp + fp)
                            r = tp / max(1, tp + fn)
                            fb = (1.0 + beta2) * p * r / max(1e-9, beta2 * p + r)
                            key = (round(fb, 6), round(p, 6))
                            if key > best_key:
                                best_key = key
                                best_counts = (tp, fp, fn)
                                best_cfg = {
                                    **base_cfg,
                                    "long_gap_threshold_ms": lg_thr,
                                    "long_gap_pair_corroborated_th": lg_p_corr,
                                    "long_gap_pair_solo_th": lg_p_solo,
                                    "long_gap_scene_corroborate_th": lg_s_corr,
                                    "long_gap_flow_corroborate_th": lg_f_corr,
                                }
        for d_i in dirs:
            fusion[d_i] = dict(best_cfg)
        tp, fp, fn = best_counts
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        label = "symmetric" if len(dirs) == 2 else direction
        summary[label] = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "cfg": best_cfg}
        print(json.dumps({"phase": "calibrated_side", "direction": label, **summary[label]}), flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "dual_passage_v1.pt"
    sha = save_dual_passage_checkpoint(
        ckpt_path,
        track_pair_payload=tp_payload,
        scene_payload=sc_payload,
        flow_payload=df_payload,
        fusion=fusion,
        training_summary={"calibration_cache": artifact_binding(replay_cache), "synthetic_dev": summary, "select_beta": float(args.select_beta)},
    )
    print(json.dumps({"phase": "complete", "checkpoint": str(ckpt_path), "sha256": sha, "synthetic_dev": summary}), flush=True)


if __name__ == "__main__":
    main()
