"""Generate the old standalone HTML timing report from a replay trace.

The profiler/replay harness deliberately stores raw evidence as JSON/JSONL. This
module turns one replay run into a portable HTML file for human inspection while
leaving the source evidence unchanged. It uses only the Python standard library
and embeds no external JavaScript/CSS dependencies.

Typical usage on the Jetson after a profile run::

    python pipeline/archive/generate_timing_report.py \
        output/validation/workload_profiles/latest/hard_session4_entry__production__run01.json

The sibling ``.pairs.jsonl`` trace is discovered automatically. The generated
HTML contains every timed pair and every telemetry sample, not downsampled chart
points.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable, Sequence


MIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class TraceData:
    metadata: dict[str, Any]
    pairs: list[dict[str, Any]]
    telemetry: list[dict[str, Any]]
    run_end: dict[str, Any] | None


def _finite(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _sum_numbers(values: Iterable[object]) -> float:
    return sum(value for raw in values if (value := _finite(raw)) is not None)


def _nested(mapping: object, *keys: object, default: Any = None) -> Any:
    current = mapping
    for key in keys:
        if isinstance(key, int):
            if not isinstance(current, Sequence) or isinstance(current, (str, bytes)):
                return default
            if key < 0 or key >= len(current):
                return default
            current = current[key]
            continue
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _summary(values: Iterable[object]) -> dict[str, float | int | None]:
    clean = sorted(value for raw in values if (value := _finite(raw)) is not None)
    if not clean:
        return {
            "count": 0,
            "p50": None,
            "p95": None,
            "p99": None,
            "mean": None,
            "max": None,
        }

    def percentile(p: float) -> float:
        if len(clean) == 1:
            return clean[0]
        position = (len(clean) - 1) * p
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return clean[lower]
        weight = position - lower
        return clean[lower] * (1.0 - weight) + clean[upper] * weight

    return {
        "count": len(clean),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "mean": statistics.fmean(clean),
        "max": clean[-1],
    }


def _load_trace(path: Path) -> TraceData:
    metadata: dict[str, Any] = {}
    pairs: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    run_end: dict[str, Any] | None = None
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            record_type = record.get("record_type")
            if record_type == "metadata":
                metadata = record
            elif record_type == "pair":
                pairs.append(record)
            elif record_type == "telemetry":
                sample = record.get("sample")
                if isinstance(sample, dict):
                    telemetry.append(sample)
            elif record_type == "run_end":
                run_end = record
    if not pairs:
        raise ValueError(f"No pair records found in {path}")
    return TraceData(metadata=metadata, pairs=pairs, telemetry=telemetry, run_end=run_end)


def _trace_segments(pair: dict[str, Any], trace_name: str) -> list[dict[str, Any]]:
    value = _nested(pair, "forensic_trace", trace_name, "segments")
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _segment_ratio(pair: dict[str, Any], trace_name: str, segment_index: int, key: str) -> float:
    value = _nested(pair, "forensic_trace", trace_name, "segments", segment_index, key)
    return float(value) if _finite(value) is not None else 0.0


def _trace_sum(pair: dict[str, Any], trace_name: str, key: str) -> float:
    return _sum_numbers(segment.get(key) for segment in _trace_segments(pair, trace_name))


def _trace_migrations(pair: dict[str, Any], trace_name: str) -> int:
    return sum(segment.get("cpu_migrated") is True for segment in _trace_segments(pair, trace_name))


def _trace_cpu_pct(pair: dict[str, Any], trace_name: str) -> float:
    segments = _trace_segments(pair, trace_name)
    wall = _sum_numbers(segment.get("wall_ms") for segment in segments)
    cpu = _sum_numbers(segment.get("thread_cpu_ms") for segment in segments)
    return 0.0 if wall <= 0.0 else 100.0 * cpu / wall


def _compact_pair(pair: dict[str, Any]) -> dict[str, Any]:
    streams = pair.get("streams") if isinstance(pair.get("streams"), list) else []
    capture_positions = pair.get("capture_positions")
    first_position = capture_positions[0] if isinstance(capture_positions, list) and capture_positions else {}
    yolo = pair.get("predict_breakdown_ms") if isinstance(pair.get("predict_breakdown_ms"), dict) else {}
    pose = pair.get("topdown_pose_breakdown_ms") if isinstance(pair.get("topdown_pose_breakdown_ms"), dict) else {}
    pose_instances = pair.get("topdown_pose_instances") if isinstance(pair.get("topdown_pose_instances"), dict) else {}
    deferred = pair.get("deferred_recognition") if isinstance(pair.get("deferred_recognition"), dict) else {}

    detections = int(round(_sum_numbers(stream.get("detection_count") for stream in streams if isinstance(stream, dict))))
    tracks = int(round(_sum_numbers(stream.get("track_count") for stream in streams if isinstance(stream, dict))))
    candidates = int(round(_sum_numbers(stream.get("candidate_count") for stream in streams if isinstance(stream, dict))))
    pending_before = deferred.get("pending_before_by_stream")
    pending = int(round(_sum_numbers(pending_before if isinstance(pending_before, list) else [])))
    pose_pre = _finite(pose.get("preprocess")) or 0.0
    pose_inf = _finite(pose.get("inference")) or 0.0
    pose_post = _finite(pose.get("postprocess")) or 0.0
    y_pre = _finite(yolo.get("preprocess")) or 0.0
    y_inf = _finite(yolo.get("inference")) or 0.0
    y_post = _finite(yolo.get("postprocess")) or 0.0

    return {
        "pair": int(pair.get("pair_index") or 0),
        "time_s": round((_finite(first_position.get("time_ms")) or 0.0) / 1000.0, 6),
        "cycle_ms": round(_finite(pair.get("production_cycle_ms")) or 0.0, 6),
        "pipeline_ms": round(_finite(pair.get("pipeline_ms")) or 0.0, 6),
        "full_pair_ms": round(_finite(pair.get("full_pair_ms")) or 0.0, 6),
        "cadence_overrun_ms": round(_finite(pair.get("cadence_overrun_ms")) or 0.0, 6),
        "cadence_budget_ms": round(_finite(pair.get("cadence_budget_ms")) or 0.0, 6),
        "yolo_pre_ms": round(y_pre, 6),
        "yolo_infer_ms": round(y_inf, 6),
        "yolo_result_ms": round(y_post, 6),
        "yolo_total_ms": round(y_pre + y_inf + y_post, 6),
        "pose_pre_ms": round(pose_pre, 6),
        "pose_infer_ms": round(pose_inf, 6),
        "pose_result_ms": round(pose_post, 6),
        "pose_total_ms": round(pose_pre + pose_inf + pose_post, 6),
        "pose_fresh": int(pose_instances.get("fresh") or 0),
        "pose_cached": int(pose_instances.get("cached") or 0),
        "tracking_ms": round(_finite(pair.get("tracking_ms")) or 0.0, 6),
        "recognition_prepare_ms": round(_finite(pair.get("recognition_prepare_ms")) or 0.0, 6),
        "adaface_ms": round(_finite(deferred.get("adaface_ms")) or 0.0, 6),
        "matching_ms": round(_finite(deferred.get("matching_ms")) or 0.0, 6),
        "face_batch": int(deferred.get("batch_size") or 0),
        "pending_faces": pending,
        "detections": detections,
        "tracks": tracks,
        "face_candidates": candidates,
        "a_detections": int(_nested(streams, 0, "detection_count", default=0) or 0),
        "b_detections": int(_nested(streams, 1, "detection_count", default=0) or 0),
        "a_tracks": int(_nested(streams, 0, "track_count", default=0) or 0),
        "b_tracks": int(_nested(streams, 1, "track_count", default=0) or 0),
        "detector_thread_cpu_pct": round(100.0 * _segment_ratio(pair, "detector", 1, "thread_cpu_per_wall"), 3),
        "detector_process_cpu_pct": round(100.0 * _segment_ratio(pair, "detector", 1, "process_cpu_per_wall"), 3),
        "pipeline_thread_cpu_pct": round(100.0 * _segment_ratio(pair, "pair", 2, "thread_cpu_per_wall"), 3),
        "pipeline_process_cpu_pct": round(100.0 * _segment_ratio(pair, "pair", 2, "process_cpu_per_wall"), 3),
        "pose_thread_cpu_pct": round(_trace_cpu_pct(pair, "pose"), 3),
        "detector_cpu_migrations": _trace_migrations(pair, "detector"),
        "pose_cpu_migrations": _trace_migrations(pair, "pose"),
        "pair_cpu_migrations": _trace_migrations(pair, "pair"),
        "detector_invol_ctx": int(_trace_sum(pair, "detector", "involuntary_context_switches")),
        "pose_invol_ctx": int(_trace_sum(pair, "pose", "involuntary_context_switches")),
        "pair_invol_ctx": int(_trace_sum(pair, "pair", "involuntary_context_switches")),
        "unattributed_ms": round(_finite(pair.get("unattributed_pipeline_ms")) or 0.0, 6),
    }


def _pressure_value(pressure: object, kind: str, mode: str, field: str) -> float | None:
    value = _nested(pressure, kind, mode, field)
    return _finite(value)


def _compact_telemetry(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None
    for sample in samples:
        cpu = sample.get("cpu") if isinstance(sample.get("cpu"), dict) else {}
        memory = sample.get("memory") if isinstance(sample.get("memory"), dict) else {}
        smaps = sample.get("process_smaps_rollup") if isinstance(sample.get("process_smaps_rollup"), dict) else {}
        cuda = sample.get("cuda_allocator") if isinstance(sample.get("cuda_allocator"), dict) else {}
        power = sample.get("power") if isinstance(sample.get("power"), dict) else {}
        rails = power.get("rails") if isinstance(power.get("rails"), dict) else {}
        thermal = sample.get("thermal") if isinstance(sample.get("thermal"), dict) else {}
        clocks = sample.get("clocks") if isinstance(sample.get("clocks"), dict) else {}
        scheduler = sample.get("process_scheduler") if isinstance(sample.get("process_scheduler"), dict) else {}
        vm = sample.get("vm_counters") if isinstance(sample.get("vm_counters"), dict) else {}
        system_scheduler = sample.get("system_scheduler") if isinstance(sample.get("system_scheduler"), dict) else {}
        io = sample.get("process_io") if isinstance(sample.get("process_io"), dict) else {}
        pressure = sample.get("pressure") if isinstance(sample.get("pressure"), dict) else {}
        core_util = cpu.get("utilization_pct_by_core") if isinstance(cpu.get("utilization_pct_by_core"), dict) else {}
        core_values = [value for raw in core_util.values() if (value := _finite(raw)) is not None]

        row: dict[str, Any] = {
            "sample": int(sample.get("sample_index") or 0),
            "time_s": round(_finite(sample.get("elapsed_s")) or 0.0, 6),
            "gpu_util_pct": round(_finite(sample.get("gpu_utilization_pct")) or 0.0, 3),
            "process_cpu_pct": round(_finite(cpu.get("process_cpu_pct")) or 0.0, 3),
            "core_avg_pct": round(statistics.fmean(core_values), 3) if core_values else 0.0,
            "core_max_pct": round(max(core_values), 3) if core_values else 0.0,
            "load1": round(_finite(_nested(cpu, "load_average", 0)) or 0.0, 3),
            "gpu_clock_mhz": round((_finite(clocks.get("gpu_clock_hz")) or 0.0) / 1_000_000.0, 3),
            "emc_clock_mhz": round((_finite(clocks.get("emc_clock_hz")) or 0.0) / 1_000_000.0, 3),
            "gpu_temp_c": round(_finite(thermal.get("gpu_temp_c")) or 0.0, 3),
            "cpu_temp_c": round(_finite(thermal.get("cpu_temp_c")) or 0.0, 3),
            "oc3_count": int(thermal.get("oc3_count") or 0),
            "board_power_w": round(_finite(power.get("board_power_w")) or 0.0, 4),
            "cpu_gpu_cv_power_w": round(_finite(_nested(rails, "VDD_CPU_GPU_CV", "power_w")) or 0.0, 4),
            "soc_power_w": round(_finite(_nested(rails, "VDD_SOC", "power_w")) or 0.0, 4),
            "mem_available_mib": round((_finite(memory.get("memory_available_bytes")) or 0.0) / MIB, 3),
            "mem_used_mib": round((_finite(memory.get("memory_used_bytes")) or 0.0) / MIB, 3),
            "rss_mib": round((_finite(memory.get("process_rss_bytes")) or _finite(smaps.get("rss_bytes")) or 0.0) / MIB, 3),
            "pss_mib": round((_finite(smaps.get("pss_bytes")) or 0.0) / MIB, 3),
            "anon_rss_mib": round((_finite(memory.get("process_rss_anon_bytes")) or 0.0) / MIB, 3),
            "swap_used_mib": round((_finite(memory.get("swap_used_bytes")) or 0.0) / MIB, 3),
            "process_swap_mib": round((_finite(memory.get("process_vm_swap_bytes")) or _finite(smaps.get("swap_bytes")) or 0.0) / MIB, 3),
            "cuda_alloc_mib": round((_finite(memory.get("pytorch_cuda_allocated_bytes")) or _finite(cuda.get("allocated_bytes.all.current")) or 0.0) / MIB, 3),
            "cuda_reserved_mib": round((_finite(memory.get("pytorch_cuda_reserved_bytes")) or _finite(cuda.get("reserved_bytes.all.current")) or 0.0) / MIB, 3),
            "cuda_peak_mib": round((_finite(memory.get("pytorch_cuda_peak_allocated_bytes")) or _finite(cuda.get("allocated_bytes.all.peak")) or 0.0) / MIB, 3),
            "threads": int(scheduler.get("threads") or 0),
            "procs_running": int(system_scheduler.get("procs_running") or 0),
            "procs_blocked": int(system_scheduler.get("procs_blocked") or 0),
            "psi_cpu_some_avg10": round(_pressure_value(pressure, "cpu", "some", "avg10") or 0.0, 4),
            "psi_mem_some_avg10": round(_pressure_value(pressure, "memory", "some", "avg10") or 0.0, 4),
            "psi_io_some_avg10": round(_pressure_value(pressure, "io", "some", "avg10") or 0.0, 4),
            "cores": {str(key): round(float(value), 3) for key, value in core_util.items() if _finite(value) is not None},
        }

        cumulative = {
            "vol_ctx": int(scheduler.get("voluntary_context_switches") or 0),
            "invol_ctx": int(scheduler.get("nonvoluntary_context_switches") or 0),
            "minor_faults": int(scheduler.get("minor_faults") or 0),
            "major_faults": int(scheduler.get("major_faults") or 0),
            "system_ctx": int(system_scheduler.get("ctxt") or 0),
            "pswpin": int(vm.get("pswpin") or 0),
            "pswpout": int(vm.get("pswpout") or 0),
            "io_read": int(io.get("read_bytes") or 0),
            "io_write": int(io.get("write_bytes") or 0),
        }
        if previous is None:
            for key in cumulative:
                row[f"{key}_delta"] = 0
        else:
            elapsed = max(1e-6, row["time_s"] - float(previous["time_s"]))
            previous_cumulative = previous["_cumulative"]
            for key, value in cumulative.items():
                delta = max(0, value - int(previous_cumulative.get(key, value)))
                row[f"{key}_delta"] = delta
                row[f"{key}_per_s"] = round(delta / elapsed, 3)
        row["_cumulative"] = cumulative
        result.append(row)
        previous = row

    for row in result:
        row.pop("_cumulative", None)
    return result


def _build_stats(pairs: list[dict[str, Any]], telemetry: list[dict[str, Any]]) -> dict[str, Any]:
    stage_keys = [
        ("Production cycle", "cycle_ms"),
        ("YOLO total", "yolo_total_ms"),
        ("YOLO input prep", "yolo_pre_ms"),
        ("YOLO inference path", "yolo_infer_ms"),
        ("YOLO result", "yolo_result_ms"),
        ("RTMPose total", "pose_total_ms"),
        ("RTMPose prep", "pose_pre_ms"),
        ("RTMPose inference", "pose_infer_ms"),
        ("RTMPose result", "pose_result_ms"),
        ("Tracking", "tracking_ms"),
        ("Recognition prepare", "recognition_prepare_ms"),
        ("Deferred AdaFace", "adaface_ms"),
        ("Identity match", "matching_ms"),
        ("Unattributed", "unattributed_ms"),
    ]
    stages = [
        {"label": label, "key": key, **_summary(pair.get(key) for pair in pairs)}
        for label, key in stage_keys
    ]
    overruns = [pair for pair in pairs if float(pair.get("cadence_overrun_ms") or 0.0) > 0.0]
    identity_cycles = [pair for pair in pairs if int(pair.get("face_batch") or 0) > 0]
    non_identity_cycles = [pair for pair in pairs if int(pair.get("face_batch") or 0) == 0]
    slowest = sorted(pairs, key=lambda row: float(row.get("cycle_ms") or 0.0), reverse=True)[:30]
    return {
        "pair_count": len(pairs),
        "telemetry_count": len(telemetry),
        "cycle": _summary(pair.get("cycle_ms") for pair in pairs),
        "cycle_no_identity": _summary(pair.get("cycle_ms") for pair in non_identity_cycles),
        "cycle_with_identity": _summary(pair.get("cycle_ms") for pair in identity_cycles),
        "yolo": _summary(pair.get("yolo_total_ms") for pair in pairs),
        "yolo_inference": _summary(pair.get("yolo_infer_ms") for pair in pairs),
        "pose": _summary(pair.get("pose_total_ms") for pair in pairs if float(pair.get("pose_total_ms") or 0.0) > 0.0),
        "adaface": _summary(pair.get("adaface_ms") for pair in identity_cycles),
        "overrun_count": len(overruns),
        "overrun_ratio": (len(overruns) / len(pairs)) if pairs else 0.0,
        "max_overrun_ms": max((float(pair.get("cadence_overrun_ms") or 0.0) for pair in pairs), default=0.0),
        "identity_cycle_count": len(identity_cycles),
        "max_tracks": max((int(pair.get("tracks") or 0) for pair in pairs), default=0),
        "max_detections": max((int(pair.get("detections") or 0) for pair in pairs), default=0),
        "max_pose_fresh": max((int(pair.get("pose_fresh") or 0) for pair in pairs), default=0),
        "stages": stages,
        "slowest": slowest,
        "telemetry": {
            "gpu_util": _summary(row.get("gpu_util_pct") for row in telemetry),
            "process_cpu": _summary(row.get("process_cpu_pct") for row in telemetry),
            "board_power": _summary(row.get("board_power_w") for row in telemetry),
            "gpu_temp": _summary(row.get("gpu_temp_c") for row in telemetry),
            "cpu_temp": _summary(row.get("cpu_temp_c") for row in telemetry),
            "available_mib": _summary(row.get("mem_available_mib") for row in telemetry),
            "pss_mib": _summary(row.get("pss_mib") for row in telemetry if float(row.get("pss_mib") or 0.0) > 0.0),
            "rss_mib": _summary(row.get("rss_mib") for row in telemetry),
            "swap_mib": _summary(row.get("swap_used_mib") for row in telemetry),
            "cuda_alloc_mib": _summary(row.get("cuda_alloc_mib") for row in telemetry),
        },
    }


def _run_label(summary: dict[str, Any], metadata: dict[str, Any]) -> str:
    workload = summary.get("workload") if isinstance(summary.get("workload"), dict) else {}
    scene = workload.get("name") or _nested(metadata, "scene_name") or "forensic replay"
    face_path = summary.get("face_path") or _nested(metadata, "face_path")
    return f"{scene} · {face_path}" if face_path else str(scene)


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SmartCampus forensic replay</title>
<style>
:root{color-scheme:dark;--bg:#071018;--panel:#0d1822;--panel2:#111f2c;--line:#263746;--text:#e7eef5;--muted:#8ea3b5;--good:#4ad3ae;--warn:#f7c15d;--bad:#ff6e7a;--cyan:#55c2ff;--purple:#b88cff;--orange:#ff9f5a;--blue:#6f8cff;--grid:#1d2c38}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif} .wrap{max-width:1540px;margin:auto;padding:22px}.hero{display:flex;align-items:flex-end;justify-content:space-between;gap:20px;margin-bottom:18px}.eyebrow{text-transform:uppercase;letter-spacing:.12em;color:var(--cyan);font-size:11px;font-weight:700}.hero h1{margin:4px 0 4px;font-size:28px;letter-spacing:-.025em}.sub{color:var(--muted);max-width:900px}.pill{display:inline-flex;gap:7px;align-items:center;border:1px solid var(--line);background:#0a141e;border-radius:999px;padding:7px 11px;color:var(--muted);white-space:nowrap}.dot{width:8px;height:8px;border-radius:50%;background:var(--good)}
.grid{display:grid;gap:12px}.cards{grid-template-columns:repeat(6,minmax(130px,1fr));margin-bottom:12px}.card,.panel{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:10px;box-shadow:0 7px 24px #0003}.card{padding:13px 14px}.card .k{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.08em}.card .v{font-size:23px;font-weight:750;letter-spacing:-.03em;margin-top:3px}.card .d{font-size:11px;color:var(--muted);margin-top:1px}.panel{padding:16px;margin-bottom:12px}.panel h2{font-size:16px;margin:0 0 3px}.panel .desc{color:var(--muted);font-size:12px;margin-bottom:13px}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:12px}.chartbox{height:280px;position:relative}.chartbox.tall{height:340px}canvas{width:100%;height:100%;display:block}.legend{display:flex;gap:12px;flex-wrap:wrap;margin:5px 0 0;color:var(--muted);font-size:11px}.legend span{display:flex;align-items:center;gap:5px}.sw{width:9px;height:9px;border-radius:2px;display:inline-block}.tip{position:fixed;display:none;z-index:30;pointer-events:none;background:#050b11eF;border:1px solid #42566a;border-radius:7px;padding:8px 10px;font-size:11px;box-shadow:0 8px 28px #0009;max-width:310px}.tip b{color:#fff}.tablewrap{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 9px;border-bottom:1px solid #1b2a36;text-align:right;white-space:nowrap}th{position:sticky;top:0;background:#101d28;color:#9fb2c3;font-size:10px;text-transform:uppercase;letter-spacing:.05em;z-index:2}th:first-child,td:first-child{text-align:left}tr:hover td{background:#142430}.over td{background:#38202766}.identity td{box-shadow:inset 0 1px #806b2b44}.mini{font-size:11px;color:var(--muted)}.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-bottom:9px}.controls input[type=text]{background:#07121b;border:1px solid var(--line);color:var(--text);padding:7px 9px;border-radius:6px;width:220px}.controls label{color:var(--muted);font-size:12px}.statstable td:first-child{text-align:left;font-weight:600}.statstable td{padding:6px 9px}.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}details{border:1px solid var(--line);border-radius:8px;margin-top:10px;background:#09141d}summary{cursor:pointer;padding:10px 12px;color:#bfd0de}pre{margin:0;padding:12px;max-height:500px;overflow:auto;font-size:11px;color:#adbecb;white-space:pre-wrap;word-break:break-word;border-top:1px solid var(--line)}.footer{color:#718798;font-size:11px;margin:22px 0 8px}.note{padding:9px 11px;border-left:3px solid var(--cyan);background:#0b1923;color:#acc0d0;margin:8px 0;font-size:12px}.hot{color:#fff;font-weight:650}@media(max-width:1100px){.cards{grid-template-columns:repeat(3,1fr)}.twocol{grid-template-columns:1fr}}@media(max-width:650px){.wrap{padding:12px}.cards{grid-template-columns:repeat(2,1fr)}.hero{align-items:flex-start;flex-direction:column}.chartbox{height:240px}}
</style>
</head><body><div class="wrap">
<div class="hero"><div><div class="eyebrow">SmartCampus · forensic replay</div><h1 id="title"></h1><div class="sub" id="subtitle"></div></div><div class="pill"><span class="dot"></span><span id="qual"></span></div></div>
<div class="grid cards" id="cards"></div>
<div class="panel"><h2>Production cycle timeline</h2><div class="desc">Every timed A+B pair. The dashed line is the 33.333 ms source cadence. AdaFace spikes are intentionally deferred identity work serviced only in available slack.</div><div class="chartbox tall"><canvas id="cycleChart"></canvas></div><div class="legend" id="cycleLegend"></div></div>
<div class="twocol"><div class="panel"><h2>Detector breakdown</h2><div class="desc">Prepared-input path, synchronous TensorRT inference path, and compact result handling for every pair.</div><div class="chartbox"><canvas id="detChart"></canvas></div><div class="legend" id="detLegend"></div></div><div class="panel"><h2>RTMPose + scene load</h2><div class="desc">Pose cost follows the number of fresh pose instances. Zero means no pose work was needed on that pair.</div><div class="chartbox"><canvas id="poseChart"></canvas></div><div class="legend" id="poseLegend"></div></div></div>
<div class="twocol"><div class="panel"><h2>CPU activity during accelerator work</h2><div class="desc">Thread/process CPU time divided by stage wall time. Detector and pose spans show whether the calling CPU thread is computing, blocked, or being descheduled while accelerator work completes.</div><div class="chartbox"><canvas id="cpuOverlapChart"></canvas></div><div class="legend" id="cpuOverlapLegend"></div></div><div class="panel"><h2>People / recognition workload</h2><div class="desc">Detections, active tracks, fresh pose instances and deferred identity batch size by pair.</div><div class="chartbox"><canvas id="loadChart"></canvas></div><div class="legend" id="loadLegend"></div></div></div>
<div class="twocol"><div class="panel"><h2>CPU & GPU utilization</h2><div class="desc">High-rate system sampler. Process CPU can exceed 100% because the process has multiple active threads.</div><div class="chartbox"><canvas id="utilChart"></canvas></div><div class="legend" id="utilLegend"></div></div><div class="panel"><h2>Power & temperature</h2><div class="desc">INA3221 board input power with CPU/GPU/CV rail, plus Jetson CPU/GPU temperature.</div><div class="chartbox"><canvas id="powerChart"></canvas></div><div class="legend" id="powerLegend"></div></div></div>
<div class="twocol"><div class="panel"><h2>Memory pressure</h2><div class="desc">Available system RAM, process PSS, total swap in use, and CUDA allocation. PSS is the replay qualification memory metric.</div><div class="chartbox"><canvas id="memChart"></canvas></div><div class="legend" id="memLegend"></div></div><div class="panel"><h2>Scheduler / pressure signals</h2><div class="desc">Context-switch and major-fault rates plus Linux PSI when available. Spikes can explain latency that model timings alone cannot.</div><div class="chartbox"><canvas id="schedChart"></canvas></div><div class="legend" id="schedLegend"></div></div></div>
<div class="twocol"><div class="panel"><h2>Stage distribution</h2><div class="desc">All timed pairs. Zero-cost inactive stages are intentionally included unless noted.</div><div class="tablewrap"><table class="statstable"><thead><tr><th>Stage</th><th>p50 ms</th><th>p95 ms</th><th>p99 ms</th><th>mean ms</th><th>max ms</th></tr></thead><tbody id="stageStats"></tbody></table></div></div><div class="panel"><h2>What stands out</h2><div class="desc">Automatically derived from this run, not hard-coded benchmark lore.</div><div id="observations"></div></div></div>
<div class="panel"><h2>Slowest production cycles</h2><div class="desc">Top 30 by full production-order cycle time. Red rows crossed the camera cadence budget; gold rows include deferred AdaFace.</div><div class="tablewrap"><table><thead><tr><th>pair / time</th><th>cycle</th><th>overrun</th><th>YOLO</th><th>pose</th><th>track</th><th>AdaFace</th><th>det</th><th>tracks</th><th>pose n</th></tr></thead><tbody id="slowRows"></tbody></table></div></div>
<div class="panel"><h2>Every timed pair</h2><div class="desc">All pair records are embedded. Filter by pair/time, or show only cadence overruns / identity cycles. mig/ctx expose CPU migration and involuntary descheduling inside measured pipeline spans.</div><div class="controls"><input id="pairSearch" type="text" placeholder="pair or time…"><label><input id="onlyOver" type="checkbox"> overruns only</label><label><input id="onlyIdentity" type="checkbox"> identity cycles only</label><span class="mini" id="pairCount"></span></div><div class="tablewrap"><table><thead><tr><th>pair / time</th><th>cycle</th><th>over</th><th>YOLO pre</th><th>YOLO inf</th><th>YOLO res</th><th>pose</th><th>track</th><th>Ada</th><th>det</th><th>tracks</th><th>det CPU%</th><th>pose CPU%</th><th>mig</th><th>ctx</th></tr></thead><tbody id="pairRows"></tbody></table></div></div>
<div class="panel"><h2>Telemetry sample explorer</h2><div class="desc">Every high-rate sampler record. Heavy memory samples occur less frequently than fast counters to avoid measurement distortion.</div><div class="controls"><input id="telSearch" type="text" placeholder="sample or time…"><span class="mini" id="telCount"></span></div><div class="tablewrap"><table><thead><tr><th>sample / time</th><th>GPU%</th><th>proc CPU%</th><th>power W</th><th>GPU °C</th><th>avail MiB</th><th>PSS MiB</th><th>swap MiB</th><th>CUDA MiB</th><th>GPU MHz</th><th>majflt/s</th><th>ctx/s</th></tr></thead><tbody id="telRows"></tbody></table></div></div>
<details><summary>Run metadata and summarized JSON</summary><pre id="rawSummary"></pre></details>
<div class="footer">Generated from SmartCampus replay evidence. Charts render every embedded pair/sample; the source JSON/JSONL remains the authoritative machine-readable record.</div>
</div><div class="tip" id="tip"></div>
<script>
const DATA=__DATA__;
const P=DATA.pairs,T=DATA.telemetry,S=DATA.stats,PALETTE=['#55c2ff','#4ad3ae','#f7c15d','#ff6e7a','#b88cff','#ff9f5a','#6f8cff','#78d9d0'];
const fmt=(v,n=2)=>Number.isFinite(+v)?(+v).toFixed(n):'n/a'; const esc=s=>String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
function card(k,v,d,cls=''){return `<div class="card"><div class="k">${k}</div><div class="v ${cls}">${v}</div><div class="d">${d}</div></div>`}
function statv(o,k){return o&&Number.isFinite(+o[k])?+o[k]:null}
function initHeader(){document.getElementById('title').textContent=DATA.label;const md=DATA.metadata||{};const rm=md.run_metadata||{};const vids=(rm.input_videos||[]).map(v=>`${(v.path||'').split('/').pop()} ${v.width||'?'}×${v.height||'?'} @ ${v.native_fps||'?'} FPS`).join(' · ');document.getElementById('subtitle').textContent=`${vids} · ${S.pair_count} timed pairs · ${S.telemetry_count} telemetry samples`;const passed=DATA.qualified;document.getElementById('qual').textContent=passed?'qualification PASS':'qualification status from replay';
const c=S.cycle||{}, y=S.yolo||{}, tel=S.telemetry||{}; const ratio=100*S.overrun_ratio;document.getElementById('cards').innerHTML=[card('Cycle p95',`${fmt(c.p95)} ms`,`budget 33.333 ms`,c.p95<=33.333?'good':'warn'),card('Cycle p50',`${fmt(c.p50)} ms`,`${fmt(c.mean)} ms mean`),card('YOLO p50',`${fmt(y.p50)} ms`,`${fmt(S.yolo_inference?.p50)} ms inference path`),card('Cadence overruns',`${S.overrun_count} / ${S.pair_count}`,`${fmt(ratio,1)}% of timed pairs`,ratio<=5?'good':'bad'),card('Replay PSS max',`${fmt(tel.pss_mib?.max,0)} MiB`,`process proportional set size`),card('Board power max',`${fmt(tel.board_power?.max)} W`,`GPU max ${fmt(tel.gpu_temp?.max,1)} °C`)].join('')}
function lineChart(id,rows,xKey,series,opts={}){const cv=document.getElementById(id),ctx=cv.getContext('2d'),tip=document.getElementById('tip');const colors=series.map((s,i)=>s.color||PALETTE[i%PALETTE.length]);function draw(){const r=cv.getBoundingClientRect(),dpr=devicePixelRatio||1;cv.width=Math.max(10,r.width*dpr);cv.height=Math.max(10,r.height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);const W=r.width,H=r.height,m={l:48,r:14,t:14,b:28},pw=W-m.l-m.r,ph=H-m.t-m.b;const xs=rows.map(v=>+v[xKey]).filter(Number.isFinite);let xmin=Math.min(...xs),xmax=Math.max(...xs);if(xmin===xmax)xmax=xmin+1;let vals=[];series.forEach(s=>rows.forEach(v=>{let z=+v[s.key];if(Number.isFinite(z))vals.push(z)}));if(opts.lines)opts.lines.forEach(l=>vals.push(+l.value));let ymin=opts.ymin??Math.min(0,...vals),ymax=opts.ymax??Math.max(...vals,1);if(ymax===ymin)ymax=ymin+1;const pad=(ymax-ymin)*.06;ymax+=pad;if(opts.ymin==null&&ymin<0)ymin-=pad;ctx.clearRect(0,0,W,H);ctx.strokeStyle='#1d2c38';ctx.fillStyle='#7e93a5';ctx.font='10px system-ui';ctx.lineWidth=1;for(let j=0;j<=5;j++){const y=m.t+ph*j/5, val=ymax-(ymax-ymin)*j/5;ctx.beginPath();ctx.moveTo(m.l,y);ctx.lineTo(W-m.r,y);ctx.stroke();ctx.fillText((opts.yfmt?opts.yfmt(val):fmt(val,opts.decimals??1)),4,y+3)}for(let j=0;j<=6;j++){const x=m.l+pw*j/6,val=xmin+(xmax-xmin)*j/6;ctx.fillText(opts.xfmt?opts.xfmt(val):fmt(val,1),x-10,H-7)}const X=v=>m.l+(v-xmin)/(xmax-xmin)*pw,Y=v=>m.t+(ymax-v)/(ymax-ymin)*ph;if(opts.lines)opts.lines.forEach(l=>{ctx.save();ctx.strokeStyle=l.color||'#718798';ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(m.l,Y(l.value));ctx.lineTo(W-m.r,Y(l.value));ctx.stroke();ctx.restore()});series.forEach((s,si)=>{ctx.strokeStyle=colors[si];ctx.lineWidth=s.width||1.35;ctx.beginPath();let started=false;for(const row of rows){const x=+row[xKey],y=+row[s.key];if(!Number.isFinite(x)||!Number.isFinite(y))continue;const px=X(x),py=Y(y);if(!started){ctx.moveTo(px,py);started=true}else ctx.lineTo(px,py)}ctx.stroke()});cv._chart={rows,xKey,series,colors,X,xmin,xmax,m,pw,W,H}}draw();new ResizeObserver(draw).observe(cv);cv.addEventListener('mousemove',e=>{const c=cv._chart;if(!c)return;const rect=cv.getBoundingClientRect(),mx=e.clientX-rect.left;const xv=c.xmin+Math.max(0,Math.min(1,(mx-c.m.l)/c.pw))*(c.xmax-c.xmin);let best=null,dist=Infinity;for(const row of c.rows){const d=Math.abs(+row[c.xKey]-xv);if(d<dist){dist=d;best=row}}if(!best)return;let lines=[`<b>${opts.tipTitle?opts.tipTitle(best):`${fmt(best[xKey],2)} s`}</b>`];c.series.forEach((s,i)=>lines.push(`<span style="color:${c.colors[i]}">●</span> ${esc(s.label)}: ${fmt(best[s.key],s.decimals??2)}${s.suffix||''}`));tip.innerHTML=lines.join('<br>');tip.style.display='block';tip.style.left=Math.min(innerWidth-320,e.clientX+14)+'px';tip.style.top=Math.min(innerHeight-160,e.clientY+14)+'px'});cv.addEventListener('mouseleave',()=>tip.style.display='none');const lg=document.getElementById(id.replace('Chart','Legend'));if(lg)lg.innerHTML=series.map((s,i)=>`<span><i class="sw" style="background:${colors[i]}"></i>${esc(s.label)}</span>`).join('')}
function charts(){lineChart('cycleChart',P,'time_s',[{key:'cycle_ms',label:'production cycle',width:1.6},{key:'yolo_total_ms',label:'YOLO total'},{key:'pose_total_ms',label:'RTMPose total'},{key:'adaface_ms',label:'deferred AdaFace'}],{lines:[{value:33.333,color:'#ff6e7a'}],tipTitle:r=>`pair ${r.pair} · ${fmt(r.time_s,3)} s`});lineChart('detChart',P,'time_s',[{key:'yolo_pre_ms',label:'input prep'},{key:'yolo_infer_ms',label:'inference path'},{key:'yolo_result_ms',label:'result'}]);lineChart('poseChart',P,'time_s',[{key:'pose_total_ms',label:'RTMPose total'},{key:'pose_fresh',label:'fresh poses'}]);lineChart('cpuOverlapChart',P,'time_s',[{key:'detector_thread_cpu_pct',label:'YOLO calling-thread CPU',suffix:'%'},{key:'detector_process_cpu_pct',label:'whole-process CPU during YOLO',suffix:'%'},{key:'pose_thread_cpu_pct',label:'pose calling-thread CPU',suffix:'%'}],{ymin:0,decimals:0});lineChart('loadChart',P,'time_s',[{key:'detections',label:'detections'},{key:'tracks',label:'tracks'},{key:'pose_fresh',label:'fresh pose'},{key:'face_batch',label:'AdaFace batch'}],{ymin:0,decimals:0});lineChart('utilChart',T,'time_s',[{key:'gpu_util_pct',label:'GPU util',suffix:'%'},{key:'process_cpu_pct',label:'process CPU',suffix:'%'},{key:'core_max_pct',label:'hottest CPU core',suffix:'%'}],{ymin:0,decimals:0});lineChart('powerChart',T,'time_s',[{key:'board_power_w',label:'board W'},{key:'cpu_gpu_cv_power_w',label:'CPU/GPU/CV W'},{key:'gpu_temp_c',label:'GPU °C'},{key:'cpu_temp_c',label:'CPU °C'}]);lineChart('memChart',T,'time_s',[{key:'mem_available_mib',label:'available RAM MiB'},{key:'pss_mib',label:'process PSS MiB'},{key:'swap_used_mib',label:'system swap MiB'},{key:'cuda_alloc_mib',label:'CUDA alloc MiB'}],{ymin:0,decimals:0});lineChart('schedChart',T,'time_s',[{key:'system_ctx_per_s',label:'system ctx/s'},{key:'major_faults_per_s',label:'major faults/s'},{key:'psi_mem_some_avg10',label:'memory PSI avg10'}],{ymin:0})}
function stageTable(){document.getElementById('stageStats').innerHTML=S.stages.map(s=>`<tr><td>${esc(s.label)}</td><td>${fmt(s.p50)}</td><td>${fmt(s.p95)}</td><td>${fmt(s.p99)}</td><td>${fmt(s.mean)}</td><td>${fmt(s.max)}</td></tr>`).join('')}
function pairRow(r){const cls=(r.cadence_overrun_ms>0?'over ':'')+(r.face_batch>0?'identity':'');const mig=r.detector_cpu_migrations+r.pose_cpu_migrations+r.pair_cpu_migrations,ctx=r.detector_invol_ctx+r.pose_invol_ctx+r.pair_invol_ctx;return `<tr class="${cls}"><td>#${r.pair} · ${fmt(r.time_s,3)}s</td><td>${fmt(r.cycle_ms)}</td><td>${r.cadence_overrun_ms>0?`<span class="bad">+${fmt(r.cadence_overrun_ms)}</span>`:'n/a'}</td><td>${fmt(r.yolo_pre_ms)}</td><td>${fmt(r.yolo_infer_ms)}</td><td>${fmt(r.yolo_result_ms)}</td><td>${fmt(r.pose_total_ms)}</td><td>${fmt(r.tracking_ms)}</td><td>${r.adaface_ms?fmt(r.adaface_ms):'n/a'}</td><td>${r.detections}</td><td>${r.tracks}</td><td>${fmt(r.detector_thread_cpu_pct,0)}%</td><td>${r.pose_total_ms?fmt(r.pose_thread_cpu_pct,0)+'%':'n/a'}</td><td>${mig}</td><td>${ctx}</td></tr>`}
function tables(){document.getElementById('slowRows').innerHTML=S.slowest.map(r=>`<tr class="${r.cadence_overrun_ms>0?'over ':''}${r.face_batch>0?'identity':''}"><td>#${r.pair} · ${fmt(r.time_s,3)}s</td><td>${fmt(r.cycle_ms)}</td><td>${r.cadence_overrun_ms?`<span class="bad">+${fmt(r.cadence_overrun_ms)}</span>`:'n/a'}</td><td>${fmt(r.yolo_total_ms)}</td><td>${fmt(r.pose_total_ms)}</td><td>${fmt(r.tracking_ms)}</td><td>${r.adaface_ms?fmt(r.adaface_ms):'n/a'}</td><td>${r.detections}</td><td>${r.tracks}</td><td>${r.pose_fresh}</td></tr>`).join('');const search=document.getElementById('pairSearch'),oo=document.getElementById('onlyOver'),oi=document.getElementById('onlyIdentity');function renderPairs(){const q=search.value.trim().toLowerCase();const rows=P.filter(r=>(!oo.checked||r.cadence_overrun_ms>0)&&(!oi.checked||r.face_batch>0)&&(!q||String(r.pair).includes(q)||fmt(r.time_s,3).includes(q)));document.getElementById('pairRows').innerHTML=rows.map(pairRow).join('');document.getElementById('pairCount').textContent=`${rows.length} / ${P.length} pairs`}search.oninput=oo.onchange=oi.onchange=renderPairs;renderPairs();const ts=document.getElementById('telSearch');function renderTel(){const q=ts.value.trim().toLowerCase();const rows=T.filter(r=>!q||String(r.sample).includes(q)||fmt(r.time_s,3).includes(q));document.getElementById('telRows').innerHTML=rows.map(r=>`<tr><td>#${r.sample} · ${fmt(r.time_s,3)}s</td><td>${fmt(r.gpu_util_pct,0)}</td><td>${fmt(r.process_cpu_pct,0)}</td><td>${fmt(r.board_power_w)}</td><td>${fmt(r.gpu_temp_c,1)}</td><td>${fmt(r.mem_available_mib,0)}</td><td>${r.pss_mib?fmt(r.pss_mib,0):'n/a'}</td><td>${fmt(r.swap_used_mib,0)}</td><td>${fmt(r.cuda_alloc_mib,0)}</td><td>${fmt(r.gpu_clock_mhz,0)}</td><td>${fmt(r.major_faults_per_s||0,1)}</td><td>${fmt(r.system_ctx_per_s||0,0)}</td></tr>`).join('');document.getElementById('telCount').textContent=`${rows.length} / ${T.length} samples`}ts.oninput=renderTel;renderTel()}
function observations(){const o=[];const base=S.cycle_no_identity, id=S.cycle_with_identity, y=S.yolo_inference, p=S.pose, tr=S.telemetry;o.push(`<div class="note"><span class="hot">Base compute:</span> cycles without deferred identity are ${fmt(base.p50)} ms p50 / ${fmt(base.p95)} ms p95. Identity cycles are ${fmt(id.p50)} / ${fmt(id.p95)} ms, showing exactly where the cadence pressure comes from.</div>`);o.push(`<div class="note"><span class="hot">Detector:</span> inference-path p50/p95 is ${fmt(y.p50)} / ${fmt(y.p95)} ms. The detector inference thread averages roughly ${fmt(_mean(P.map(r=>r.detector_thread_cpu_pct)),0)}% CPU-active during that wall window, so it is not a pure GPU-idle-for-CPU interval.</div>`);if(p.count)o.push(`<div class="note"><span class="hot">Pose:</span> active RTMPose cycles are ${fmt(p.p50)} ms p50 / ${fmt(p.p95)} ms p95, with up to ${S.max_pose_fresh} fresh pose instances in this recording.</div>`);o.push(`<div class="note"><span class="hot">Cadence:</span> ${S.overrun_count} of ${S.pair_count} cycles (${fmt(100*S.overrun_ratio,1)}%) crossed 33.333 ms; worst overrun was ${fmt(S.max_overrun_ms)} ms. Compare those rows against AdaFace and pose counts below before treating them as random jitter.</div>`);o.push(`<div class="note"><span class="hot">Resources:</span> max PSS ${fmt(tr.pss_mib?.max,0)} MiB, max board power ${fmt(tr.board_power?.max)} W, max GPU temp ${fmt(tr.gpu_temp?.max,1)} °C. These are correlated telemetry samples, not values inferred from model timing.</div>`);document.getElementById('observations').innerHTML=o.join('')}
function _mean(a){const b=a.filter(Number.isFinite);return b.length?b.reduce((x,y)=>x+y,0)/b.length:0}
initHeader();charts();stageTable();tables();observations();document.getElementById('rawSummary').textContent=JSON.stringify(DATA.summary,null,2);
</script></body></html>"""


def generate_report(
    summary_path: Path,
    *,
    pair_log_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    summary_path = summary_path.expanduser().resolve()
    if pair_log_path is None:
        pair_log_path = summary_path.with_name(f"{summary_path.stem}.pairs.jsonl")
    pair_log_path = pair_log_path.expanduser().resolve()
    if output_path is None:
        output_path = summary_path.with_name(f"{summary_path.stem}.forensic.html")
    output_path = output_path.expanduser().resolve()

    with summary_path.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)
    trace = _load_trace(pair_log_path)
    pairs = [_compact_pair(pair) for pair in trace.pairs]
    telemetry = _compact_telemetry(trace.telemetry)
    stats = _build_stats(pairs, telemetry)
    workload = summary.get("workload") if isinstance(summary.get("workload"), dict) else {}
    qualified = bool(workload.get("qualified", summary.get("completed_normally", True)))
    payload = {
        "label": _run_label(summary, trace.metadata),
        "qualified": qualified,
        "pairs": pairs,
        "telemetry": telemetry,
        "stats": stats,
        "metadata": trace.metadata,
        "summary": summary,
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")
    document = HTML_TEMPLATE.replace("__DATA__", encoded)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a self-contained forensic replay HTML report.")
    parser.add_argument("summary", type=Path, help="Replay summary JSON produced by profile/replay.")
    parser.add_argument("--pair-log", type=Path, help="Override sibling .pairs.jsonl trace path.")
    parser.add_argument("--output", type=Path, help="Output HTML path. Defaults beside the summary JSON.")
    return parser


def main() -> int:
    args = _parser().parse_args()
    output = generate_report(args.summary, pair_log_path=args.pair_log, output_path=args.output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
