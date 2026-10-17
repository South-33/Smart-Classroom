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


def show_summary(summary: dict) -> None:
    # Full source manifests and stage measurements stay in the saved files.
    output = {
        key:summary.get(key) for key in (
            "run", "purpose", "coverage_complete", "workload_complete", "capacity_limits",
            "loaded_30fps_met", "compute_target_met", "missing_work",
            "services_restored", "sampling_gap_ms",
            "scenario_timing",
        )
    }
    capacity_limits = set(summary.get("capacity_limits") or ())
    output["missing_work"] = [item for item in summary.get("missing_work", []) if item not in capacity_limits]
    output["cost_basis"] = (
        "Largest measured caller CPU/wall means per call, not additive device costs. "
        "Nested stages overlap; sampled intervals are not total calls. Service CPU "
        "includes child processes, with 100% equal to one core. Client requests "
        "include end-to-end waiting and are separate from camera work. Missing costs are unknown."
    )
    output["phases"] = {
        name: {
            "demand":phase["requested"],
            "processed_fps":{slot:values["fps"] for slot,values in phase["throughput"].items()},
            "fps_basis":{slot:values["basis"] for slot,values in phase["throughput"].items()},
            "recording_fps":phase["recording_written_fps"],
            "preview_delivery":{
                key: {"frames": delivery["frames"], "fps": delivery["fps"],
                      "max_gap_ms": delivery["gap_ms"]["max"],
                      "source_age_p95_ms": delivery["source_age_ms"]["p95"]}
                for key, delivery in phase.get("preview", {}).items()
            },
            "client_failures":phase.get("client_failures"),
            "display_power":phase.get("display_power"),
            "enrollment_work":phase.get("enrollment_work"),
            "face_work":{key:phase["face_work"][key] for key in ("pad_items", "face_id_items")},
            "frame_links": {key: value for key, value in phase.get("frame_links", {}).items()
                            if key != "limits"},
        }
        for name, phase in summary.get("phases", {}).items()
    }
    for name, phase in summary.get("phases", {}).items():
        measured = [(stage, values) for stage, values in phase.get("stages", {}).items()
                    if values["thread_cpu_ms"]["mean"] is not None and values["wall_ms"]["mean"] is not None]
        requests = {stage: values for stage, values in measured if stage == "enrollment_request"}
        measured = [(stage, values) for stage, values in measured if stage not in requests]
        # Expose both CPU-heavy calls and calls that mostly wait. Keep their
        # recorded scope/counts instead of converting them into a fake CPU budget.
        selected = dict(sorted(measured, key=lambda item: item[1]["thread_cpu_ms"]["mean"], reverse=True)[:3]
                        + sorted(measured, key=lambda item: item[1]["wall_ms"]["mean"], reverse=True)[:3])
        for category, costs in (("call_costs_ms", selected), ("client_request_costs_ms", requests)):
            output["phases"][name][category] = {
                stage: {"wall": round(values["wall_ms"]["mean"], 3),
                        "caller_cpu": round(values["thread_cpu_ms"]["mean"], 3),
                        "calls": values["calls"], "interval_samples": values["interval_samples"],
                        "sampled": values["intervals_sampled"]}
                for stage, values in costs.items()
            }
        output["phases"][name]["service_cpu_percent_one_core"] = {
            service["service"]: round(service["cpu_percent_one_core"]["mean"], 2)
            for service in phase.get("service_cgroup_resources", [])[:4]
            if service["cpu_percent_one_core"]["mean"] is not None
        }
    print(json.dumps(output, indent=2))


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
        help="Clock-sweep mode: record OC3 increases and allow the runtime clock fallback/recovery policy to continue; normal benchmarks still fail fast",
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
    video = commands.add_parser("video", help="Replay frozen real windows; no synthetic outputs or accuracy claims without labels")
    from .video import DEFAULT_MANIFEST
    from pipeline.runtime.run import DEFAULT_REGISTRY_PATH
    video.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    video.add_argument("--case", help="One selected case; default runs all windows")
    video.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    video.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    video.add_argument(
        "--output",
        type=Path,
        help="Run name under jetson/benchmark/output, or an explicit path",
    )
    report = commands.add_parser("report", help="Read a saved run; write summary.json and report.html")
    report.add_argument("run", type=Path)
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
            print(json.dumps(inspect_trace(args.run, args.start, args.seconds, args.pid, args.limit, args.work, events=args.events), indent=None if args.events else 2))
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
        print(json.dumps(run_video(args.manifest.resolve(), output.resolve(),
                                  args.config.resolve(), args.registry.resolve(), args.case), indent=2))
    elif args.action == "report":
        saved = args.run / "summary.json"
        if saved.exists() and json.loads(saved.read_text()).get("purpose") == "video":
            print(saved.read_text())
            return 0
        from .report import report_run
        show_summary(report_run(args.run))
    elif args.action == "compare":
        from .report import compare_runs
        print(json.dumps(compare_runs(args.reference,args.candidate), indent=2))
    elif args.action == "recover":
        from .run import recover, device_lock
        with device_lock():
            recover(args.run.resolve())
    else:
        from .run import run
        from .report import report_run
        definition = json.loads(args.scenario.read_text())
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
            )
        except Exception:
            # The runner closes its evidence and restores services before
            # raising. Keep that failure visible and make its evidence readable.
            if (root / "result.json").is_file():
                try:
                    show_summary(report_run(root))
                except Exception as report_error:
                    print(f"Could not report stopped benchmark {root}: {report_error}", file=sys.stderr)
            raise
        summary = report_run(root)
        show_summary(summary)
        # Coverage and capacity are benchmark results, not process failures.
        # Short diagnostic runs intentionally leave work incomplete. Keep
        # operational failure as the shell signal and qualification in JSON.
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
