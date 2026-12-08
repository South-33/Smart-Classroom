"""Frame-budget slack maps, anomaly autopsies, and bounded trace queries."""
from __future__ import annotations

from bisect import bisect_left
import gzip
import json
from pathlib import Path
from typing import Any


ORDERED_PIPELINE_STAGES = (
    "input_prepare",
    "input_prepare_yuyv",
    "detector",
    "pose_prelaunch",
    "tracking_cpu",
    "pose",
    "tracking_and_pose",
    "face_crop",
    "pad",
    "face_id",
    "passage",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL or gzipped JSONL file; return [] if absent."""
    gz = path.with_suffix(path.suffix + ".gz")
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if gz.is_file():
        with gzip.open(gz, "rt", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    return []


def has_raw_telemetry(root: Path) -> bool:
    """Return True when raw benchmark telemetry exists (plain or gzipped)."""
    for name in ("resources.jsonl", "resources.jsonl.gz"):
        if (root / name).is_file():
            return True
    return False


def _round_opt(value: Any, digits: int = 2) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), digits)
    return None


def _span_timing(ev: dict[str, Any]) -> tuple[int, int, float, float | None, float | None] | None:
    """Extract (start_ns, end_ns, wall_ms, cpu_ms, off_cpu_ms) from a stage event."""
    s_dict = ev.get("start") or {}
    e_dict = ev.get("end") or {}
    if "wall_ns" not in s_dict or "wall_ns" not in e_dict:
        return None
    start_ns, end_ns = int(s_dict["wall_ns"]), int(e_dict["wall_ns"])
    wall_ms = (end_ns - start_ns) / 1e6
    cpu_ms = (
        (int(e_dict["thread_cpu_ns"]) - int(s_dict["thread_cpu_ns"])) / 1e6
        if "thread_cpu_ns" in s_dict and "thread_cpu_ns" in e_dict
        else None
    )
    off_ms = (wall_ms - cpu_ms) if cpu_ms is not None else None
    return start_ns, end_ns, wall_ms, cpu_ms, off_ms


def vmstat_stall_delta(status_rows: list[dict[str, Any]]) -> dict[str, int]:
    """Compute non-negative kernel reclaim/compaction deltas across a phase."""
    snaps = [
        row["vmstat_stalls"]
        for row in status_rows
        if isinstance(row.get("vmstat_stalls"), dict) and row["vmstat_stalls"]
    ]
    if len(snaps) < 2:
        return {}
    first, last = snaps[0], snaps[-1]
    keys = ("allocstall", "pgscan_direct", "pgsteal_direct", "pgmajfault", "compact_stall")
    delta: dict[str, int] = {}
    for key in keys:
        if key in first and key in last:
            delta[key] = max(0, int(last[key]) - int(first[key]))
    return delta


def frame_budget_summary(
    phase_stages: dict[str, dict[str, Any]],
    batch_events: list[dict[str, Any]],
    *,
    target_fps: float = 30.0,
    vmstat_delta: dict[str, int] | None = None,
    oc3_delta: int = 0,
    emc_p95: float | None = None,
) -> dict[str, Any]:
    """Build a compact 33.33 ms frame-cycle budget & slack breakdown for one phase."""
    budget_ms = round(1000.0 / target_fps, 3)
    batch_walls = [
        (ev["end"]["wall_ns"] - ev["start"]["wall_ns"]) / 1e6
        for ev in batch_events
        if isinstance(ev.get("start"), dict) and isinstance(ev.get("end"), dict)
    ]
    over_budget_count = sum(1 for w in batch_walls if w > budget_ms)
    over_budget_pct = (
        round(100.0 * over_budget_count / len(batch_walls), 2)
        if batch_walls
        else None
    )

    mb = phase_stages.get("model_batch") or {}
    mb_wall = mb.get("wall_ms") or {}
    mb_cpu = mb.get("thread_cpu_ms") or {}
    mb_off = mb.get("off_cpu_ms") or {}
    p50 = _round_opt(mb_wall.get("p50"))
    p95 = _round_opt(mb_wall.get("p95"))
    p99 = _round_opt(mb_wall.get("p99"))
    headroom_p50 = round(budget_ms - p50, 2) if p50 is not None else None
    headroom_p95 = round(budget_ms - p95, 2) if p95 is not None else None

    lanes: list[dict[str, Any]] = []
    for stage in ORDERED_PIPELINE_STAGES:
        data = phase_stages.get(stage)
        if not data:
            continue
        entry: dict[str, Any] = {
            "stage": stage,
            "wall_p50_ms": _round_opt((data.get("wall_ms") or {}).get("p50")),
            "wall_p95_ms": _round_opt((data.get("wall_ms") or {}).get("p95")),
            "cpu_p50_ms": _round_opt((data.get("thread_cpu_ms") or {}).get("p50")),
            "off_cpu_p50_ms": _round_opt((data.get("off_cpu_ms") or {}).get("p50")),
        }
        gpu_p50 = _round_opt((data.get("gpu_execution_ms") or {}).get("p50"))
        if gpu_p50 is not None:
            entry["gpu_p50_ms"] = gpu_p50
        lanes.append(entry)

    reclaim_stalls = (vmstat_delta or {}).get("allocstall", 0)
    if oc3_delta > 0:
        hint = "oc3_throttled"
    elif reclaim_stalls > 0:
        hint = "memory_reclaim"
    elif emc_p95 is not None and emc_p95 >= 80.0 and p95 is not None and p95 > budget_ms:
        hint = "emc_bandwidth_saturated"
    elif p95 is None:
        hint = "unknown"
    elif p95 <= budget_ms:
        hint = "within_budget"
    else:
        cpu_p50 = _round_opt(mb_cpu.get("p50")) or 0.0
        off_p50 = _round_opt(mb_off.get("p50")) or 0.0
        hint = "over_budget_wait_or_gpu" if off_p50 > cpu_p50 else "over_budget_cpu"

    return {
        "budget_ms": budget_ms,
        "model_batch_p50_ms": p50,
        "model_batch_p95_ms": p95,
        "model_batch_p99_ms": p99,
        "over_budget_batches": over_budget_count if batch_walls else None,
        "over_budget_pct": over_budget_pct,
        "headroom_p50_ms": headroom_p50,
        "headroom_p95_ms": headroom_p95,
        "bottleneck_hint": hint,
        "stage_lanes": lanes,
    }


def _nearest_row(rows: list[dict[str, Any]], timestamps: list[int], target_ns: int) -> dict[str, Any] | None:
    if not rows:
        return None
    idx = bisect_left(timestamps, target_ns)
    if idx <= 0:
        return rows[0]
    if idx >= len(rows):
        return rows[-1]
    before, after = rows[idx - 1], rows[idx]
    return before if abs(target_ns - timestamps[idx - 1]) <= abs(timestamps[idx] - target_ns) else after


def _concurrent_stages(
    events: list[dict[str, Any]],
    start_ns: int,
    end_ns: int,
    *,
    exclude_id: int | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    overlapping: list[dict[str, Any]] = []
    for ev in events:
        if id(ev) == exclude_id:
            continue
        stage = ev.get("stage")
        if stage in {
            "preview_delivery", "client_failure", "remote_transport_sample",
            "display_power_sample", "enrollment_request",
        }:
            continue
        s = (ev.get("start") or {}).get("wall_ns")
        e = (ev.get("end") or {}).get("wall_ns")
        if s is None or e is None or e < start_ns or s > end_ns:
            continue
        overlap_ms = (min(e, end_ns) - max(s, start_ns)) / 1e6
        overlapping.append({
            "stage": stage,
            "wall_ms": round((e - s) / 1e6, 2),
            "overlap_ms": round(max(0.0, overlap_ms), 2),
        })
    overlapping.sort(key=lambda item: (item["overlap_ms"], item["wall_ms"]), reverse=True)
    return overlapping[:limit]


def anomaly_snapshots(
    phase_name: str,
    phase_events: list[dict[str, Any]],
    resources: list[dict[str, Any]],
    status_samples: list[dict[str, Any]],
    *,
    origin_ns: int,
    budget_ms: float = 33.333,
    gc_threshold_ms: float = 15.0,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Extract the top-N worst frame-spike, GC-pause, or OC3 anomalies in a phase."""
    candidates: list[tuple[float, dict[str, Any]]] = []
    for ev in phase_events:
        stage = ev.get("stage")
        timing = _span_timing(ev)
        if timing is None:
            continue
        start_ns, end_ns, wall_ms, cpu_ms, off_ms = timing
        if stage == "model_batch" and wall_ms > budget_ms:
            candidates.append((wall_ms, {
                "kind": "over_budget_batch",
                "stage": stage,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "wall_ms": round(wall_ms, 2),
                "thread_cpu_ms": _round_opt(cpu_ms),
                "off_cpu_ms": _round_opt(off_ms),
                "_ev_id": id(ev),
            }))
        elif stage == "python_gc" and wall_ms >= gc_threshold_ms:
            candidates.append((wall_ms + 50.0, {
                "kind": "python_gc_pause",
                "stage": stage,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "wall_ms": round(wall_ms, 2),
                "thread_cpu_ms": _round_opt(cpu_ms),
                "off_cpu_ms": _round_opt(off_ms),
                "collected": ev.get("collected"),
                "_ev_id": id(ev),
            }))

    phase_res = [row for row in resources if row.get("phase") == phase_name and "wall_ns" in row]
    prev_oc3: int | None = None
    for row in phase_res:
        oc3 = row.get("oc3_count")
        if isinstance(oc3, int):
            if prev_oc3 is not None and oc3 > prev_oc3:
                ts = int(row["wall_ns"])
                candidates.append((10_000.0 + (oc3 - prev_oc3), {
                    "kind": "oc3_overcurrent",
                    "stage": "oc3",
                    "start_ns": ts - 50_000_000,
                    "end_ns": ts + 50_000_000,
                    "wall_ms": None,
                    "oc3_from": prev_oc3,
                    "oc3_to": oc3,
                    "_ev_id": None,
                }))
            prev_oc3 = oc3

    if not candidates or limit <= 0:
        return []

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    res_valid = [row for row in resources if "wall_ns" in row]
    res_ts = [int(row["wall_ns"]) for row in res_valid]
    st_valid = [row for row in status_samples if "wall_ns" in row]
    st_ts = [int(row["wall_ns"]) for row in st_valid]

    snapshots: list[dict[str, Any]] = []
    for _score, item in candidates[:limit]:
        start_ns = item.pop("start_ns")
        end_ns = item.pop("end_ns")
        ev_id = item.pop("_ev_id")
        mid_ns = (start_ns + end_ns) // 2
        item["t_rel_s"] = round((start_ns - origin_ns) / 1e9, 3)
        item["concurrent_stages"] = _concurrent_stages(
            phase_events, start_ns, end_ns, exclude_id=ev_id, limit=6
        )
        near_res = _nearest_row(res_valid, res_ts, mid_ns)
        near_st = _nearest_row(st_valid, st_ts, mid_ns)
        device: dict[str, Any] = {}
        if near_res is not None:
            device["cpu_percent"] = _round_opt(near_res.get("cpu_percent"), 1)
            device["gpu_percent"] = _round_opt(near_res.get("gpu_percent"), 1)
            mem = near_res.get("memory") or {}
            used = mem.get("memory_used_bytes")
            if isinstance(used, (int, float)):
                device["memory_used_mib"] = round(used / (1024 * 1024), 1)
            if near_res.get("oc3_count") is not None:
                device["oc3_count"] = near_res["oc3_count"]
        if near_st is not None:
            if near_st.get("emc_percent") is not None:
                device["emc_percent"] = _round_opt(near_st.get("emc_percent"), 1)
            procs = near_st.get("process_cpu") or []
            if procs:
                device["top_processes"] = [
                    {
                        "role": p.get("role") or p.get("process") or p.get("name"),
                        "cpu_percent": _round_opt(p.get("cpu_percent_one_core") or p.get("cpu_percent"), 1),
                    }
                    for p in procs[:3]
                ]
        item["device"] = device
        snapshots.append(item)
    return snapshots


def query_run(
    root: Path,
    *,
    mode: str,
    phase: str | None = None,
    start_s: float | None = None,
    seconds: float = 0.2,
    stage: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Run a bounded diagnostic query on a saved compute run (plain or gzipped)."""
    root = root.resolve()
    if not has_raw_telemetry(root):
        raise ValueError(
            "No raw telemetry (resources.jsonl / resources.jsonl.gz) found in this run."
        )
    resources = read_jsonl(root / "resources.jsonl")
    status = read_jsonl(root / "status.jsonl")
    events = read_jsonl(root / "stages.jsonl")
    origin_ns = int(resources[0]["wall_ns"]) if resources else 0
    bounded_limit = max(1, min(int(limit), 100))

    if mode == "anomalies":
        phases_seen = list(dict.fromkeys(
            row["phase"] for row in resources if row.get("phase") and row["phase"] != "warmup"
        ))
        target_phases = [phase] if phase else phases_seen
        by_phase: dict[str, list[dict[str, Any]]] = {}
        for name in target_phases:
            ev_list = [ev for ev in events if ev.get("phase") == name]
            snaps = anomaly_snapshots(
                name, ev_list, resources, status, origin_ns=origin_ns, limit=bounded_limit
            )
            if snaps:
                by_phase[name] = snaps
        return {
            "run": root.name,
            "mode": "anomalies",
            "phase_filter": phase,
            "anomalies_by_phase": by_phase,
        }

    if mode == "window":
        if start_s is None:
            raise ValueError("--window requires a start offset in seconds")
        win_start = origin_ns + int(start_s * 1e9)
        win_end = win_start + int(max(0.001, seconds) * 1e9)
        win_events = []
        for ev in events:
            timing = _span_timing(ev)
            if timing is None:
                continue
            s, e, wall_ms, cpu_ms, off_ms = timing
            if e < win_start or s > win_end:
                continue
            if phase and ev.get("phase") != phase:
                continue
            win_events.append({
                "t_rel_s": round((s - origin_ns) / 1e9, 4),
                "phase": ev.get("phase"),
                "stage": ev.get("stage"),
                "wall_ms": round(wall_ms, 2),
                "thread_cpu_ms": _round_opt(cpu_ms),
                "off_cpu_ms": _round_opt(off_ms),
            })
        win_events.sort(key=lambda item: item["t_rel_s"])
        win_res = [
            {
                "t_rel_s": round((row["wall_ns"] - origin_ns) / 1e9, 3),
                "phase": row.get("phase"),
                "cpu_percent": _round_opt(row.get("cpu_percent"), 1),
                "gpu_percent": _round_opt(row.get("gpu_percent"), 1),
                "oc3_count": row.get("oc3_count"),
            }
            for row in resources
            if win_start <= row.get("wall_ns", -1) <= win_end
        ]
        win_st = [
            {
                "t_rel_s": round((row["wall_ns"] - origin_ns) / 1e9, 3),
                "phase": row.get("phase"),
                "emc_percent": _round_opt(row.get("emc_percent"), 1),
                "vmstat_stalls": row.get("vmstat_stalls"),
                "service_cgroups": row.get("service_cgroups"),
            }
            for row in status
            if win_start - 1_000_000_000 <= row.get("wall_ns", -1) <= win_end + 1_000_000_000
        ]
        return {
            "run": root.name,
            "mode": "window",
            "window_s": [round(start_s, 3), round(start_s + max(0.001, seconds), 3)],
            "total_events_in_window": len(win_events),
            "events": win_events[:bounded_limit],
            "resources": win_res[:bounded_limit],
            "status_nearby": win_st[:5],
        }

    if mode == "stage":
        if not stage:
            raise ValueError("--stage requires a stage name")
        matched = []
        for ev in events:
            if ev.get("stage") != stage:
                continue
            if phase and ev.get("phase") != phase:
                continue
            timing = _span_timing(ev)
            if timing is None:
                continue
            s, _e, wall_ms, cpu_ms, off_ms = timing
            matched.append((wall_ms, {
                "t_rel_s": round((s - origin_ns) / 1e9, 3),
                "phase": ev.get("phase"),
                "wall_ms": round(wall_ms, 2),
                "thread_cpu_ms": _round_opt(cpu_ms),
                "off_cpu_ms": _round_opt(off_ms),
                "count": ev.get("count", 1),
            }))
        matched.sort(key=lambda pair: pair[0], reverse=True)
        return {
            "run": root.name,
            "mode": "stage",
            "stage": stage,
            "phase_filter": phase,
            "total_samples": len(matched),
            "slowest": [row for _, row in matched[:bounded_limit]],
        }

    raise ValueError(f"Unsupported query mode: {mode}")
