"""Run a benchmark or read saved results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys

from pipeline.runtime.runtime_env import configure_inference_process_environment
configure_inference_process_environment()
from pipeline.runtime.config import PRODUCTION_CONFIG_PATH
from pipeline.runtime.jetson_performance import (
    CPU_MAX_FREQUENCIES_KHZ,
    GPU_PROFILE_MHZ,
    GPU_PROFILE_RANGES,
)


BENCHMARK_OUTPUT_DIR = Path(__file__).parent / "output"


def _output_root(requested: Path | None, default_name: str) -> Path:
    """Keep named benchmark artifacts with their owner unless a path is explicit."""
    if requested is None:
        return BENCHMARK_OUTPUT_DIR / default_name
    if requested.is_absolute() or requested.parent != Path("."):
        return requested
    return BENCHMARK_OUTPUT_DIR / requested


def _resolve_run(requested: Path) -> Path:
    """Resolve either an explicit run path or a bare run name under BENCHMARK_OUTPUT_DIR."""
    if requested.exists() or requested.is_absolute() or requested.parent != Path("."):
        return requested
    candidate = BENCHMARK_OUTPUT_DIR / requested
    return candidate if candidate.exists() else requested


def show_summary(summary: dict) -> None:
    """Print the decision view; full machine-readable evidence stays in the run."""
    def number(value) -> str:
        return "?" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    root = summary["run"]
    print(f"Run: {root}")
    print(f"Evidence: {root}/summary.json ; {root}/report.html")
    if summary.get("error"):
        print(f"Error: {summary['error']}")
    print("Checks: " + "; ".join(
        f"{key}={number(summary.get(key))}" for key in (
            "workload_complete", "coverage_complete", "loaded_30fps_met",
            "compute_target_met", "services_restored",
        )
    ))
    print("Work: enrollment images="
          f"{number(summary.get('counts', {}).get('enrollment_completed'))}/"
          f"{number((summary.get('expected_enrollment_work') or {}).get('images'))}; "
          f"recorded pairs={number(summary.get('recording_written_pairs'))}; "
          f"drops={number(summary.get('recording_dropped_pairs'))}; "
          f"sealed/unsealed sessions={number(summary.get('recording_complete_sessions'))}/"
          f"{number(summary.get('recording_unsealed_sessions'))}")
    gap = summary.get("sampling_gap_ms") or {}
    print(f"Resource sampling gap ms: p95={number(gap.get('p95'))}; max={number(gap.get('max'))}")
    settings = summary.get("service_settings") or {}
    environment = (settings.get("engine") or {}).get("environment") or {}
    display = settings.get("display_power") or {}
    print(f"Device: CPU max kHz={environment.get('SMARTCAMPUS_JETSON_CPU_MAX_KHZ', '?')}; "
          f"GPU profile={environment.get('SMARTCAMPUS_JETSON_GPU_PROFILE', '?')}; "
          f"display={display.get('mode', '?')}, idle seconds={number(display.get('idle_seconds'))}")
    if summary.get("allow_oc3_fallback"):
        print("OC3 policy: stress/recovery study; clock fallback is allowed and recorded.")
    timing = summary.get("scenario_timing") or {}
    print(f"Scenario seconds: warmup={number(timing.get('warmup_seconds'))}; phase={number(timing.get('phase_seconds'))}")
    print("? = unknown. FPS basis is shown per camera. Enrollment is completed/expected images; PAD/ID are items.")
    print("Synthetic demand measures compute, not accuracy. Substitutions, omissions, frame links and viewer gaps/age stay in summary.json.")
    print("Phase | people/faces per camera | camera/LCD viewers | FPS A/B | FPS basis (A/B if different) | record FPS | enrollment | PAD/ID | viewer FPS | client failures | LCD on/off/unknown samples")
    for name, phase in summary.get("phases", {}).items():
        demand = phase["requested"]
        fps = "/".join(number(phase["throughput"].get(slot, {}).get("fps")) for slot in ("A", "B"))
        bases = [phase["throughput"].get(slot, {}).get("basis") or "?" for slot in ("A", "B")]
        basis = bases[0] if bases[0] == bases[1] else "/".join(bases)
        enrollment = phase.get("enrollment_work") or {}
        face = phase.get("face_work") or {}
        viewers = ",".join(f"{key}:{number(value.get('fps'))}" for key, value in phase.get("preview", {}).items()) or "?"
        failures = phase.get("client_failures")
        failure_count = None if failures is None else sum(failures.values())
        power = phase.get("display_power") or {}
        power_counts = (
            "/".join(number(power.get(key)) for key in ("on_samples", "off_samples", "unknown_samples"))
            if power.get("samples") else "?"
        )
        print(f"{name} | {number(demand.get('people'))}/{number(demand.get('faces'))} | "
              f"{number(demand.get('viewers'))}/{number(demand.get('lcd_viewers', 0))} | {fps} | {basis} | "
              f"{number(phase.get('recording_written_fps'))} | "
              f"{number(enrollment.get('completed_embeddings'))}/{number(enrollment.get('expected_images', enrollment.get('requested_images')))} | "
              f"{number(face.get('pad_items'))}/{number(face.get('face_id_items'))} | {viewers} | "
              f"{number(failure_count)} | {power_counts}")
    print("Costs: caller CPU/wall ms per call, then calls/interval samples (sampled or full). Nested stages overlap; do not add them.")
    print("Service CPU includes children; 100% = one core. Missing services are unknown.")
    for name, phase in summary.get("phases", {}).items():
        measured = [(stage, values) for stage, values in phase.get("stages", {}).items()
                    if stage not in {"enrollment_request", "python_gc"} and values["thread_cpu_ms"]["mean"] is not None
                    and values["wall_ms"]["mean"] is not None]
        selected = dict(sorted(measured, key=lambda item: item[1]["thread_cpu_ms"]["mean"], reverse=True)[:3]
                        + sorted(measured, key=lambda item: item[1]["wall_ms"]["mean"], reverse=True)[:3])
        costs = "; ".join(
            f"{stage}={number(values['thread_cpu_ms']['mean'])}/{number(values['wall_ms']['mean'])} "
            f"ms [{number(values['calls'])}/{number(values['interval_samples'])} "
            f"{'sampled' if values['intervals_sampled'] else 'full'}]"
            for stage, values in selected.items()
        ) or "?"
        services = ", ".join(
            f"{row['service']}={number(row['cpu_percent_one_core']['mean'])}%"
            for row in phase.get("service_cgroup_resources", [])
            if row["cpu_percent_one_core"]["mean"] is not None
        ) or "?"
        full_gc = phase.get("stages", {}).get("python_gc")
        gc_note = (
            f" | full GC: {full_gc['interval_samples']} pauses, max {number(full_gc['wall_ms']['max'])} ms"
            if full_gc else ""
        )
        collections = (full_gc or {}).get("collections") or ()
        if collections:
            longest = max(collections, key=lambda row: row["wall_ms"])
            stack = longest.get("trigger_stack") or ()
            trigger = stack[0] if stack else {}
            location = (
                f"{Path(trigger['file']).name}:{trigger.get('line', '?')} {trigger.get('function', '?')}"
                if trigger.get("file") else "?"
            )
            gc_note += f"; longest trigger={location}, collected={number(longest.get('collected'))}"
        gpu_steps = phase.get("gpu_clock_steps_hz") or ()
        gpu_mhz = "/".join(number(value / 1e6) for value in gpu_steps) or "?"
        oc3 = phase.get("oc3_counter") or {}
        conditions = f" | observed GPU MHz={gpu_mhz}; OC3={number(oc3.get('first'))}->{number(oc3.get('last'))}"
        print(f"{name}: {costs} | service CPU: {services}{gc_note}{conditions}")
    capacity_limits = set(summary.get("capacity_limits") or ())
    for label, items in (
        ("Capacity limits", summary.get("capacity_limits") or ()),
        ("Missing work", [item for item in summary.get("missing_work", []) if item not in capacity_limits]),
        ("Recording failures", summary.get("recording_failures") or ()),
    ):
        if not items:
            print(f"{label}: none recorded")
            continue
        shown = items[:6]
        more = f"; ... {len(items) - len(shown)} more in summary.json" if len(items) > len(shown) else ""
        print(f"{label}: {len(items)} recorded; " + "; ".join(str(item) for item in shown) + more)
    outside = summary.get("client_failures_outside_measured_phases") or {}
    print(f"Client failures outside measured phases: {number(outside.get('total'))}; details in summary.json")


def show_brief(summary: dict) -> None:
    """A short normal result; full detail remains saved for diagnosis."""
    from .report import brief_run
    brief = brief_run(summary)
    result = brief["result"]
    status = "met" if result["compute_target_met"] is True else (
        "not met" if result["compute_target_met"] is False else "unknown"
    )
    print(f"Run: {summary.get('run', '?')}")
    print(f"Capacity target: {status}; workload={result['workload_complete']}; "
          f"coverage={result['coverage_complete']}; services restored={result['services_restored']}")
    if brief.get("ablations"):
        print("Ablations (disabled): " + ", ".join(brief["ablations"]))
    if brief.get("probes"):
        print("Probes: " + "; ".join(
            f"{p.get('kind')}({p.get('bursts', 0)} bursts, mean={p.get('mean_burst_ms')}ms)"
            for p in brief["probes"]
        ))
    for name, phase in brief["phases"].items():
        fps = phase["fps"]
        numbers = ["?" if fps[slot] is None else f"{fps[slot]:.2f}" for slot in ("A", "B")]
        print(f"{name}: A/B={numbers[0]}/{numbers[1]} FPS; "
              f"people/faces per camera={phase['people_per_camera']}/{phase['faces_per_camera']}")
        if name in {"busy", "overload"}:
            hot = phase["top_stage_caller_cpu_per_call"]
            full = phase["top_fully_traced_stage_caller_cpu_in_phase"]
            waits = phase["top_stage_wall_per_call"]
            services = phase["top_services_cpu_percent_one_core"]
            processes = phase["top_processes_cpu_percent_one_core"]
            print("  Top caller CPU per stage call (not additive): " + (
                ", ".join(f"{row['stage']}={row['caller_cpu_ms']:.2f}ms "
                          f"({row['interval_samples']} intervals)" for row in hot) or "unknown"
            ))
            print("  Top fully traced caller CPU over phase (nested, not additive): " + (
                ", ".join(f"{row['stage']}={row['caller_cpu_ms_in_phase'] / 1000:.2f}s"
                          for row in full) or "unknown"
            ))
            print("  Top service CPU (one core=100%, includes children): " + (
                ", ".join(f"{row['service']}={row['cpu_percent_one_core']:.1f}%"
                          for row in services) or "unknown"
            ))
            print("  Top process CPU (excludes children, sampled census): " + (
                ", ".join(f"{row['role']}={row['cpu_percent_one_core']:.1f}%"
                          for row in processes) or "unknown"
            ))
            print("  Top stage wall per call (includes waits/overlap): " + (
                ", ".join(f"{row['stage']}={row['wall_ms']:.2f}ms"
                          for row in waits) or "unknown"
            ))
            if phase["camera_missing_sequences"] is not None or phase["scheduler_replaced_frames"] is not None:
                def camera_pair(values: dict | None) -> str:
                    return "/".join(str((values or {}).get(slot, "?")) for slot in ("A", "B"))

                print(f"  Camera sequence losses A/B={camera_pair(phase['camera_missing_sequences'])}; "
                      f"scheduler replacements A/B={camera_pair(phase['scheduler_replaced_frames'])}")
            budget = phase.get("frame_budget") or {}
            if budget.get("model_batch_p50_ms") is not None:
                print(
                    f"  Frame budget (33.33ms): p50={budget['model_batch_p50_ms']}ms, "
                    f"p95={budget['model_batch_p95_ms']}ms, "
                    f"over_budget={budget.get('over_budget_pct')}%, "
                    f"hint={budget.get('bottleneck_hint')}"
                )
            cond = phase.get("device_conditions") or {}
            stalls = phase.get("memory_stalls") or {}
            extras = []
            if cond.get("emc_percent_mean") is not None:
                p95 = cond.get("emc_percent_p95")
                p95_txt = f"{p95:.1f}%" if isinstance(p95, (int, float)) else "?"
                extras.append(f"EMC={cond['emc_percent_mean']:.1f}% (p95={p95_txt})")
            if stalls.get("allocstall"):
                extras.append(f"allocstall={stalls['allocstall']}")
            if phase.get("cgroup_pressure"):
                extras.append("cgroup_pressure=" + ",".join(sorted(phase["cgroup_pressure"])))
            if extras:
                print("  SoC pressure: " + "; ".join(extras))
    print(f"Enrollment: {brief['enrollment']['completed_images']}/{brief['enrollment']['expected_images']} images; "
          f"recording drops: {brief['recording']['dropped_pairs']}; "
          f"capacity-limit findings: {brief['capacity_limits']['count']} (not lost-frame count)")
    recording = brief["recording"]
    if recording["queue_peak_fill_ratio"] is not None:
        print(f"Recording queue: peak {recording['queue_peak_fill_ratio']:.0%} full; "
              f"enqueue rejections={recording['queue_full_events']}; "
              f"sessions without queue measurements={recording['queue_unknown_sessions']}")
    print("Saved: brief.json (agent), report.html (human), summary.json (detail). "
          "Use 'report <run> --detail' for exact calls.")


def main() -> int:
    # Internal client processes use the same startup settings as production.
    if len(sys.argv) == 7 and sys.argv[1] == "_worker":
        from .run import worker
        worker(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5]),int(sys.argv[6]))
        return 0
    parser = argparse.ArgumentParser(
        description="Compute: measure synthetic demand. Video: inspect real recorded results. Both pause and restore the pilot.",
        epilog="On the laptop: dev.ps1 jetson benchmark collect <run> copies and verifies a closed run before freeing duplicate device media.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="Pause, measure and restore the Jetson pilot")
    run.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    run.add_argument("--scenario", type=Path, default=Path(__file__).with_name("scenarios.json"))
    run.add_argument(
        "--output",
        type=Path,
        help="Run name under jetson/benchmark/output, or an explicit path",
    )
    run.add_argument("--phase-seconds", type=float, help="Use a short run to check the benchmark; use the saved scenario for comparisons")
    run.add_argument("--warmup-seconds", type=float)
    run.add_argument(
        "--phases",
        help="Optional comma-separated subset of scenario phases for fast targeted screens (e.g. busy,overload)",
    )
    run.add_argument("--sample-ms", type=float, help="Device resource polling period (minimum 10 ms; default from scenario). Stage events retain their own timestamps.")
    run.add_argument(
        "--gpu-profile",
        choices=sorted({*GPU_PROFILE_MHZ, *GPU_PROFILE_RANGES}),
        help="Benchmark-only Jetson GPU profile override; installed production settings are not changed",
    )
    run.add_argument(
        "--cpu-max-khz",
        type=int,
        choices=sorted(CPU_MAX_FREQUENCIES_KHZ),
        help="Benchmark-only Jetson CPU maximum override; installed production settings are not changed",
    )
    run.add_argument(
        "--allow-oc3-fallback",
        action="store_true",
        help="Stress/recovery study: record OC3 increases and continue with runtime clock fallback/recovery; fixed-profile comparisons still fail fast by default",
    )
    run.add_argument(
        "--gpu-timing",
        action="store_true",
        help="Sample detector/pose GPU intervals and host completion waits (diagnostic overhead)",
    )
    run.add_argument(
        "--recorder-io-timing",
        action="store_true",
        help="Time recorder encoder-pipe writes and fsync calls (diagnostic overhead)",
    )
    run.add_argument(
        "--disable",
        help="Ablation study: comma-separated subsystems to bypass (recording,preview,passage,pad,face_id)",
    )
    run.add_argument(
        "--probe",
        action="append",
        default=[],
        help="Inject a calibrated synthetic bubble/delay probe (repeatable), e.g. 'gpu:duration_ms=3,period_ms=33.3' or 'emc:buffer_mb=32,duty_percent=50' or 'delay:stage=tracking_cpu,delay_ms=2'",
    )
    run.add_argument(
        "--keep-media",
        action="store_true",
        help="Keep disposable synthetic MP4s instead of compacting to gzipped telemetry after reporting",
    )
    video = commands.add_parser("video", help="Replay frozen real windows; no synthetic outputs or accuracy claims without labels")
    from .video import DEFAULT_MANIFEST
    from pipeline.runtime.run import DEFAULT_REGISTRY_PATH
    video.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    video.add_argument("--case", help="One selected case; default runs all windows")
    video.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    video.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    video.add_argument(
        "--target-label",
        help=(
            "Optional enrolled label for replay accounting. This records candidate/accepted "
            "frames and tracks for that label; it does not create identity ground truth."
        ),
    )
    video.add_argument(
        "--output",
        type=Path,
        help="Run name under jetson/benchmark/output, or an explicit path",
    )
    report = commands.add_parser("report", help="Build a compact report; optionally generate full diagnostics")
    report.add_argument("run", type=Path)
    report.add_argument("--detail", action="store_true", help="Also generate detail.html with every recorded stage call")
    brief = commands.add_parser("brief", help="Read saved brief evidence without parsing raw traces")
    brief.add_argument("run", type=Path)
    query_cmd = commands.add_parser("query", help="Drill into anomalies, time windows, or slowest stage calls from a saved compute run")
    query_cmd.add_argument("run", type=Path)
    query_mode = query_cmd.add_mutually_exclusive_group(required=True)
    query_mode.add_argument("--anomalies", action="store_true", help="Return worst over-budget batches, GC pauses, and OC3 events")
    query_mode.add_argument("--window", type=float, metavar="START_S", help="Inspect stage spans and resources starting at START_S seconds from trace origin")
    query_mode.add_argument("--stage", help="Return the slowest recorded calls for a specific stage name")
    query_cmd.add_argument("--seconds", type=float, default=0.2, help="Window duration in seconds for --window (default 0.2)")
    query_cmd.add_argument("--phase", help="Optional phase filter")
    query_cmd.add_argument("--limit", type=int, default=10, help="Maximum rows to return (default 10)")
    audit = commands.add_parser("inventory", help="Count run folders and evidence sizes without opening raw traces")
    audit.add_argument("--root", type=Path, default=BENCHMARK_OUTPUT_DIR)
    audit.add_argument("--limit", type=int, default=5, help="Show up to this many large, collectable compute runs")

    compare = commands.add_parser("compare", help="Compare two saved runs with the same workload")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    recover = commands.add_parser("recover", help="Restore service state after a killed benchmark")
    recover.add_argument("run", type=Path)
    trace = commands.add_parser("trace", help="Observe the whole Jetson with Perfetto; keep raw data")
    trace_actions = trace.add_subparsers(dest="trace_action", required=True)
    record = trace_actions.add_parser("record", help="Observe live services or launch a command under Perfetto")
    record.add_argument(
        "--output",
        type=Path,
        help="Run name under jetson/benchmark/output, or an explicit path",
    )
    record.add_argument("--seconds", type=float, help="Default: 15 seconds live, or until the launched command exits")
    record.add_argument("--buffer-seconds", type=float, default=3, help="Observe before and after a launched command; default 3 seconds each, separate from workload warmup")
    record.add_argument("--config", type=Path, help="Optional native Perfetto config for a targeted diagnosis; saved with the trace")
    record.add_argument("--detail", nargs="+", choices=("memory", "io", "stacks", "python"), help="Optional diagnostic detail; Python needs external py-spy; costs more to collect")
    record.add_argument("--pid", type=int, help="Existing process for native/Python stack detail; other sources observe the whole device")
    record.add_argument("--no-job-links", dest="job_links", action="store_false", default=True,
                        help="Disable benchmark job/output lineage in a launched workload; intended only for matched observer-cost controls")
    gpu_detail = record.add_mutually_exclusive_group()
    gpu_detail.add_argument(
        "--gpu",
        action="store_true",
        help="CUDA graph envelopes and other GPU work/APIs/flows/allocations; privileged diagnostic on Jetson",
    )
    gpu_detail.add_argument("--gpu-nodes", action="store_true", help="Record each graph kernel/copy for an internal GPU diagnosis; costs more than --gpu")
    record.add_argument("command", nargs=argparse.REMAINDER, help="Optional command after --")
    inspect = trace_actions.add_parser("inspect", help="Read a bounded window offline; raw SQLite remains available")
    inspect.add_argument("run", type=Path)
    inspect.add_argument("--start", type=float, default=0, help="Seconds from trace origin")
    inspect.add_argument("--seconds", type=float)
    inspect.add_argument("--pid", type=int)
    inspect.add_argument("--python-thread", help="Read saved Python samples whose profile names contain this text; separate from timestamp/PID windows")
    inspect.add_argument("--work", type=Path, help="Compute run with saved call IDs and clock anchors; join caller states")
    inspect.add_argument("--limit", type=int, default=12, help="Maximum rows per ranked table")
    inspect.add_argument("--events", action="store_true", help="Ordered text events with original timing and recorded links; --seconds is required")
    query = trace_actions.add_parser(
        "query",
        help="Read native SQLite or .pftrace with one read-only SQL query; bound output",
    )
    query.add_argument("database", type=Path)
    query.add_argument("sql", help="One read-only SQL statement")
    query.add_argument("--limit", type=int, default=20)
    trace_report = trace_actions.add_parser("report", help="Write a whole-device timeline and an exact detail window from saved evidence")
    trace_report.add_argument("run", type=Path)
    trace_report.add_argument("--work", type=Path, help="Related compute run; default: run/workload when present")
    trace_report.add_argument("--start", type=float, help="Detail start from trace origin; default chooses a p95 camera call or active CPU bin")
    trace_report.add_argument("--seconds", type=float, default=0.1, help="Exact detail window duration; default 100 ms")
    trace_report.add_argument("--html", action="store_true", help="Also render the human graph; default output is a compact text diagnosis")
    args = parser.parse_args()
    if args.action == "trace":
        from .system_trace import capture, inspect as inspect_trace, query as query_trace
        if args.trace_action == "inspect":
            print(json.dumps(inspect_trace(args.run, args.start, args.seconds, args.pid, args.limit, args.work, events=args.events, python_thread=args.python_thread), indent=None if args.events else 2))
        elif args.trace_action == "query":
            print(json.dumps(query_trace(args.database, args.sql, args.limit), indent=2))
        elif args.trace_action == "report":
            from .trace_report import report_trace
            print(json.dumps(report_trace(args.run, args.work, args.start, args.seconds, html=args.html), separators=(",", ":")))
        else:
            root = _output_root(
                args.output,
                datetime.now(timezone.utc).strftime("system-%Y%m%dT%H%M%S.%fZ"),
            )
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            # The launched workload may own the camera lock itself. The Windows
            # front door serializes hardware actions; capture checks ftrace use.
            print(json.dumps(capture(root, args.seconds, command, args.config, gpu=args.gpu or args.gpu_nodes,
                                     details=args.detail, pid=args.pid, buffer_seconds=args.buffer_seconds,
                                     gpu_nodes=args.gpu_nodes, job_links=args.job_links), indent=2))
    elif args.action == "video":
        from .video import run_video
        if not hasattr(os, "setsid"):
            parser.error("Run production model evaluation on the Jetson")
        if os.getpgrp() != os.getpid():
            os.setsid()
        output = _output_root(
            args.output,
            datetime.now(timezone.utc).strftime("video-%Y%m%dT%H%M%S.%fZ"),
        )
        print(json.dumps(run_video(
            args.manifest.resolve(),
            output.resolve(),
            args.config.resolve(),
            args.registry.resolve(),
            args.case,
            args.target_label,
        ), indent=2))
    elif args.action == "inventory":
        from .collect import inventory
        print(json.dumps(inventory(args.root, args.limit), indent=2))
    elif args.action == "brief":
        from .report import brief_run
        run_dir = _resolve_run(args.run)
        saved = run_dir / "brief.json"
        if saved.is_file():
            print(saved.read_text(encoding="utf-8"))
        else:
            source = run_dir / "summary.json"
            if not source.is_file():
                parser.error("No brief.json or summary.json found in this run")
            print(json.dumps(brief_run(json.loads(source.read_text(encoding="utf-8"))), indent=2))
    elif args.action == "query":
        from .diagnostics import query_run
        run_dir = _resolve_run(args.run)
        mode = "anomalies" if args.anomalies else ("window" if args.window is not None else "stage")
        print(json.dumps(query_run(
            run_dir,
            mode=mode,
            phase=args.phase,
            start_s=args.window,
            seconds=args.seconds,
            stage=args.stage,
            limit=args.limit,
        ), indent=2))
    elif args.action == "report":
        run_dir = _resolve_run(args.run)
        saved = run_dir / "summary.json"
        if saved.exists() and json.loads(saved.read_text()).get("purpose") == "video":
            print(saved.read_text())
            return 0
        from .report import report_run
        show_brief(report_run(run_dir, detail=args.detail))
    elif args.action == "compare":
        from .report import compare_runs
        print(json.dumps(compare_runs(_resolve_run(args.reference), _resolve_run(args.candidate)), indent=2))
    elif args.action == "recover":
        from .run import recover, device_lock
        with device_lock():
            recover(_resolve_run(args.run).resolve())
    else:
        from .run import run
        from .report import report_run
        from .collect import OUTPUT, discard_synthetic_bulk
        definition = json.loads(args.scenario.read_text())
        if args.phases:
            requested_phases = [item for item in args.phases.replace(",", " ").split() if item]
            available = {phase.get("name") for phase in definition.get("phases", [])}
            unknown = [name for name in requested_phases if name not in available]
            if unknown:
                parser.error(f"Unknown phase(s): {', '.join(unknown)}. Available: {', '.join(sorted(n for n in available if n))}")
            wanted = set(requested_phases)
            definition["phases"] = [phase for phase in definition["phases"] if phase.get("name") in wanted]
        if args.phase_seconds is not None:
            definition["phase_seconds"] = args.phase_seconds
        if args.warmup_seconds is not None:
            definition["warmup_seconds"] = args.warmup_seconds
        if args.sample_ms is not None:
            definition["sample_ms"] = args.sample_ms
        if (not all(math.isfinite(definition[key]) for key in ("phase_seconds","warmup_seconds","sample_ms"))
                or definition["phase_seconds"] <= 0 or definition["warmup_seconds"] < 0 or definition["sample_ms"] < 10):
            parser.error("Durations must be finite: phase positive, warmup nonnegative, sampling at least 10 ms")
        nominal_phase_seconds = definition.get(
            "nominal_phase_seconds",
            definition["phase_seconds"],
        )
        if not isinstance(nominal_phase_seconds, (int, float)) or not math.isfinite(
            nominal_phase_seconds
        ) or nominal_phase_seconds <= 0:
            parser.error("nominal_phase_seconds must be finite and positive")
        names = [phase.get("name") for phase in definition["phases"]]
        if any(not isinstance(name,str) or not name.strip() for name in names) or len(set(names)) != len(names):
            parser.error("Phase names must be unique and nonempty")
        for phase in definition["phases"]:
            if (any(not isinstance(phase[key],int) or phase[key] < 0 for key in ("people","faces","enrollment_images","enrollment_requests","viewers"))
                    or type(phase.get("lcd_viewers", 0)) is not int
                    or phase.get("lcd_viewers", 0) < 0
                    or phase["faces"] > phase["people"]):
                parser.error("Scenario counts must be nonnegative integers; faces cannot exceed people")
            if bool(phase["enrollment_images"]) != bool(phase["enrollment_requests"]):
                parser.error(
                    "Enrollment phases must declare both positive enrollment_images "
                    "and enrollment_requests, or set both to zero"
                )
        if not definition["phases"]:
            parser.error("The scenario needs at least one phase")
        if not hasattr(os,"setsid"):
            parser.error("Run appliance measurements on the Jetson")
        # A distinct session lets recover remove orphan camera/client workers.
        if os.getpgrp() != os.getpid():
            os.setsid()
        root = _output_root(
            args.output,
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ"),
        )
        if args.gpu_timing:
            os.environ["SMARTCAMPUS_BENCHMARK_GPU_TIMING"] = "1"
        performance_overrides = {}
        if args.gpu_profile is not None:
            performance_overrides["SMARTCAMPUS_JETSON_GPU_PROFILE"] = args.gpu_profile
        if args.cpu_max_khz is not None:
            performance_overrides["SMARTCAMPUS_JETSON_CPU_MAX_KHZ"] = str(args.cpu_max_khz)
        try:
            run(
                args.config.resolve(),
                root.resolve(),
                definition,
                performance_overrides=performance_overrides,
                allow_oc3_fallback=args.allow_oc3_fallback,
                recorder_io_timing=args.recorder_io_timing,
                disable=args.disable,
                probes=args.probe,
            )
        except Exception:
            # The runner closes its evidence and restores services before
            # raising. Keep that failure visible and make its evidence readable.
            if (root / "result.json").is_file():
                try:
                    show_brief(report_run(root))
                    if (not args.keep_media and OUTPUT.resolve() in root.resolve().parents
                            and "SMARTCAMPUS_BENCHMARK_JOB_TRACE" not in os.environ):
                        discard_synthetic_bulk(root.resolve())
                except Exception as report_error:
                    print(f"Could not report stopped benchmark {root}: {report_error}", file=sys.stderr)
            raise
        summary = report_run(root)
        show_brief(summary)
        if (not args.keep_media and OUTPUT.resolve() in root.resolve().parents
                and "SMARTCAMPUS_BENCHMARK_JOB_TRACE" not in os.environ):
            discard_synthetic_bulk(root.resolve())
        # Coverage and capacity are benchmark results, not process failures.
        # Short diagnostic runs intentionally leave work incomplete. Keep
        # operational failure as the shell signal and qualification in JSON.
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
