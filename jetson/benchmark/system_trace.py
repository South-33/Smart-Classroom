"""Record one Perfetto system trace and expose bounded, read-only views."""
from __future__ import annotations

import csv
from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time

from .collect import save


def _hardware_samples(path: Path, stop: threading.Event) -> None:
    from pipeline.runtime.system_resources import jetson_clock_snapshot, jetson_power_snapshot, jetson_thermal_snapshot
    gpu_path = Path("/sys/devices/platform/17000000.gpu/load")
    gpu_root = Path("/sys/devices/platform/17000000.gpu/devfreq_dev")
    controls = {name: gpu_root / source for name, source in
                (("gpu_selected_min_hz", "min_freq"), ("gpu_selected_max_hz", "max_freq"), ("gpu_observed_hz", "cur_freq"))}
    oc_paths = {f"oc{index}_count": tuple(Path("/sys/class/hwmon").glob(f"hwmon*/oc{index}_event_cnt")) for index in (1, 2, 3)}
    slow_at = 0.0
    with ExitStack() as resources, path.open("w", encoding="utf-8") as output:
        # Sysfs counters are seekable. Open stable sources once rather than
        # opening/closing every counter at each observation.
        inputs = {}
        for source in (gpu_path, *controls.values(), *(p for paths in oc_paths.values() for p in paths)):
            try:
                inputs[source] = resources.enter_context(source.open(encoding="utf-8"))
            except OSError:
                pass

        def read(source):
            handle = inputs.get(source)
            if handle is None:
                return None
            try:
                handle.seek(0)
                return int(handle.read())
            except (OSError, ValueError):
                return None

        while not stop.is_set():
            started = time.thread_time_ns()
            row = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
            row["gpu_load_raw"] = read(gpu_path)
            row["gpu_control"] = {name: read(source) for name, source in controls.items()}
            row["oc_events"] = {}
            for name, paths in oc_paths.items():
                values = [value for source in paths if (value := read(source)) is not None]
                row["oc_events"][name] = sum(values) if values else None
            if time.monotonic() - slow_at >= 1:
                row.update(clocks=jetson_clock_snapshot(), thermal=jetson_thermal_snapshot(), power=jetson_power_snapshot())
                slow_at = time.monotonic()
            row["sampler_read_thread_cpu_ms"] = (time.thread_time_ns()-started)/1e6
            row["read_end_monotonic_ns"] = time.monotonic_ns()
            output.write(json.dumps(row, separators=(",", ":"))+"\n")
            output.flush()
            stop.wait(0.1)


def _buffer_size(value: str) -> str:
    # tracefs can display "7 (expanded: 1408)" before first use. Only the
    # current numeric size can be written back; the annotation is read-only.
    size = value.split()[0] if value.split() else ""
    if not size.isdigit():
        raise RuntimeError("Trace buffers have unequal or unknown sizes; restore them before capturing")
    return size


CPU_CONFIG = '''
buffers { size_kb: 65536 fill_policy: RING_BUFFER }
write_into_file: true
file_write_period_ms: 1000
data_sources { config { name: "linux.ftrace" ftrace_config {
  ftrace_events: "sched/sched_switch"
  ftrace_events: "sched/sched_waking"
  ftrace_events: "sched/sched_wakeup_new"
  ftrace_events: "sched/sched_process_exit"
  ftrace_events: "sched/sched_process_free"
  ftrace_events: "task/task_newtask"
  ftrace_events: "task/task_rename"
  ftrace_events: "power/cpu_frequency"
  ftrace_events: "power/cpu_idle"
  buffer_size_kb: 8192
  drain_period_ms: 100
} } }
data_sources { config { name: "linux.process_stats" process_stats_config {
  scan_all_processes_on_start: true
  proc_stats_poll_ms: 1000
} } }
data_sources { config { name: "linux.sys_stats" sys_stats_config {
  meminfo_period_ms: 1000
  vmstat_period_ms: 1000
  stat_period_ms: 1000
  cpufreq_period_ms: 1000
} } }
'''

GPU_CONFIG = CPU_CONFIG.replace(
    "buffers { size_kb: 65536 fill_policy: RING_BUFFER }",
    # Perfetto V1 file streaming can lose multithreaded TrackEvent packets
    # without exhausting its buffer. V2 is qualified with the installed tool.
    "buffers { size_kb: 262144 fill_policy: RING_BUFFER experimental_mode: TRACE_BUFFER_V2 }",
).replace("file_write_period_ms: 1000", "file_write_period_ms: 250") + '''
flush_period_ms: 1000
data_sources { config { name: "gpu.renderstages.nv" } }
data_sources { config { name: "gpu.track_event" track_event_config {
  enabled_categories: "cuda_runtime"
  enabled_categories: "cuda_driver"
  enabled_categories: "cuda_memory"
} } }
'''

CUDA_PRODUCER_NAME = "libperfetto_cuda_injection.so"
CUDA_PRODUCER_MANIFEST = Path(__file__).with_name("perfetto_cuda_producer.json")


def _detail_config(text: str, details: list[str], pid: int | None) -> tuple[str, dict]:
    """Use native sources for expensive zooms; keep the default trace small."""
    scope = {}
    if "memory" in details:
        text = text.replace("proc_stats_poll_ms: 1000", "proc_stats_poll_ms: 1000\n  scan_smaps_rollup: true")
        scope["memory"] = "1 Hz smaps proportional resident memory; shared pages apportioned, not exclusive ownership or exact peaks."
    if "io" in details:
        events = ["block/block_rq_issue", "block/block_rq_complete", "net/net_dev_queue", "net/netif_receive_skb"]
        calls = ["read", "write", "pread64", "pwrite64", "readv", "writev", "sendto", "recvfrom", "sendmsg", "recvmsg", "poll", "ppoll", "epoll_pwait", "ioctl", "futex", "fsync", "fdatasync"]
        extra = "\n".join([f'  ftrace_events: "{name}"' for name in events] +
                          [f'  syscall_events: "sys_{name}"' for name in calls])
        text = text.replace("drain_period_ms: 100", "drain_period_ms: 100\n" + extra)
        scope["io"] = "Whole-device selected syscalls, block requests and packet events. Calls can overlap; packet/block events do not prove which application owns the bytes."
    if "stacks" in details:
        tids = sorted(int(path.name) for path in Path(f"/proc/{pid}/task").iterdir())
        switch_filter = " || ".join(f"prev_pid == {tid}" for tid in tids)
        for timebase in ('frequency: 49 counter: SW_CPU_CLOCK name: "cpu_stack"',
                         'period: 8 name: "switch_out_stack" tracepoint { name: "sched/sched_switch" filter: "' + switch_filter + '" }'):
            text += '''\ndata_sources { config { name: "linux.perf" perf_event_config {
  ring_buffer_pages: 1024
  timebase { ''' + timebase + ''' }
  callstack_sampling { scope { target_pid: ''' + str(pid) + ''' } kernel_frames: true }
} } }\n'''
        scope["stacks"] = {"pid": pid, "switch_out_tids": tids, "limits":
            "49 Hz CPU stacks and every eighth switch-out of threads present at start. New threads have CPU samples but no switch-out filter. Samples are not wait durations; unwinding and symbols can be partial."}
    return text, scope


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cuda_producer() -> tuple[Path, dict]:
    manifest = json.loads(CUDA_PRODUCER_MANIFEST.read_text(encoding="utf-8-sig"))
    repo = Path(__file__).resolve().parents[2]
    patch = repo / manifest["patch"]
    if _sha256(patch) != manifest["patch_sha256"]:
        raise RuntimeError("Perfetto CUDA producer patch changed; requalify it before tracing")
    override = os.environ.get("SMARTCAMPUS_PERFETTO_CUDA_PRODUCER")
    path = Path(override).expanduser() if override else Path.home() / ".local/lib/smartcampus" / CUDA_PRODUCER_NAME
    if not path.is_file():
        raise RuntimeError(
            "Install the SmartCampus Perfetto CUDA producer first; "
            "see jetson/jetson.md#whole-device-tracing"
        )
    actual = _sha256(path)
    if actual != manifest["qualified_binary_sha256"]:
        raise RuntimeError(
            "Installed Perfetto CUDA producer is not the qualified binary; "
            f"expected {manifest['qualified_binary_sha256']}, got {actual}"
        )
    return path.resolve(), {**manifest, "path": str(path.resolve()), "binary_sha256": actual}


def _cupti_health(application_log: Path) -> dict:
    text = application_log.read_text(encoding="utf-8", errors="replace") if application_log.exists() else ""
    matches = re.findall(
        r"activity loss summary: dropped_records=(\d+) query_errors=(\d+)",
        text,
    )
    if not matches:
        return {
            "dropped_records": None,
            "query_errors": None,
            "errors": ["CUPTI activity loss summary is missing"],
        }
    summaries = [
        {"dropped_records": int(dropped), "query_errors": int(query_errors)}
        for dropped, query_errors in matches
    ]
    dropped = sum(item["dropped_records"] for item in summaries)
    query_errors = sum(item["query_errors"] for item in summaries)
    errors = []
    # A producer can discard invalid records without CUPTI reporting a buffer
    # overflow. Preserve its explicit diagnostics alongside the loss counters.
    diagnostics = sorted(set(line.strip() for line in text.splitlines()
                             if "==INJECTION==" in line and
                             re.search(r"WARNING:|ERROR:|Failed to (enable|register)", line)))
    errors.extend(diagnostics)
    if dropped:
        errors.append(f"CUPTI dropped {dropped} activity records")
    if query_errors:
        errors.append(f"CUPTI loss accounting failed {query_errors} times")
    return {
        "process_summaries": summaries,
        "dropped_records": dropped,
        "query_errors": query_errors,
        "errors": errors,
    }


def _tool(name: str) -> str:
    path = shutil.which(name) or Path.home() / ".local/bin" / name
    if not Path(path).is_file():
        raise RuntimeError(f"Install {name}; see jetson/jetson.md#whole-device-tracing")
    return str(path)


def _privileged_gpu_command(command: list[str], producer: Path, *, graph_envelopes: bool = False,
                            job_links: bool = True) -> tuple[list[str], str]:
    import pwd

    user = pwd.getpwuid(os.getuid()).pw_name
    executable = shutil.which(command[0])
    if executable is None:
        candidate = Path(command[0]).resolve()
        if not candidate.is_file():
            raise RuntimeError(f"Launched executable does not exist: {command[0]}")
        executable = str(candidate)
    safe_environment = [
        f"HOME={Path.home()}",
        f"XDG_RUNTIME_DIR=/run/user/{os.getuid()}",
        f"SMARTCAMPUS_BENCHMARK_SERVICE_USER={user}",
        f"SMARTCAMPUS_BENCHMARK_JOB_TRACE={int(job_links)}",
        f"CUDA_INJECTION64_PATH={producer}",
        f"SMARTCAMPUS_CUDA_GRAPH_ENVELOPES={int(graph_envelopes)}",
    ]
    for name in ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME"):
        value = os.environ.get(name)
        if value:
            safe_environment.append(f"{name}={value}")
    return [
        "sudo",
        "-n",
        "setpriv",
        f"--regid={os.getgid()}",
        "--clear-groups",
        "env",
        *safe_environment,
        "/bin/sh",
        "-c",
        'umask 0002; exec "$@"',
        "smartcampus-gpu-trace",
        executable,
        *command[1:],
    ], user


def capture(
    root: Path,
    seconds: float | None,
    command: list[str],
    config_path: Path | None = None,
    gpu: bool = False,
    details: list[str] | None = None,
    pid: int | None = None,
    buffer_seconds: float = 3,
    gpu_nodes: bool = False,
    job_links: bool = True,
) -> dict:
    if os.name != "posix":
        raise RuntimeError("Record on the Jetson; inspect the exports on either machine")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Capture seconds must be finite and positive")
    if gpu and not command:
        raise ValueError("Deep GPU tracing requires a launched command")
    if gpu_nodes and not gpu:
        raise ValueError("GPU node detail needs GPU tracing")
    if command and seconds is not None:
        raise ValueError("Launched-command traces end when the command exits; bound the workload itself")
    if not math.isfinite(buffer_seconds) or buffer_seconds < 0:
        raise ValueError("Buffer seconds must be finite and nonnegative")
    details = sorted(set(details or []))
    if set(details) - {"memory", "io", "stacks", "python"}:
        raise ValueError("Detail must be memory, io, stacks or python")
    if details and config_path:
        raise ValueError("Use either built-in detail or a native config; do not mix them")
    if bool({"stacks", "python"} & set(details)) != (pid is not None):
        raise ValueError("Native/Python stack detail needs --pid for an existing process")
    if pid is not None and (pid <= 0 or not Path(f"/proc/{pid}/task").is_dir()):
        raise ValueError("Stack target process does not exist")
    tracebox, processor = (_tool(name) for name in ("tracebox", "trace_processor"))
    python_tool = _tool("py-spy") if "python" in details else None
    producer, producer_receipt = _cuda_producer() if gpu else (None, None)
    trace_dir = Path("/sys/kernel/debug/tracing")

    def setting(name: str) -> str:
        return subprocess.check_output(["sudo", "-n", "cat", str(trace_dir / name)], text=True).strip()

    previous = {name: setting(name) for name in ("tracing_on", "buffer_size_kb", "current_tracer", "set_event", "trace_clock")}
    buffer_size = _buffer_size(previous["buffer_size_kb"])
    previous["trace_clock"] = next(value[1:-1] for value in previous["trace_clock"].split() if value.startswith("["))
    if previous["set_event"] or previous["current_tracer"] != "nop":
        raise RuntimeError("Kernel tracing is already configured; finish that trace first")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    from pipeline.recording.policy import AutomaticRecordingPolicy
    reserve = AutomaticRecordingPolicy.from_config().recording_reserve_bytes
    if shutil.disk_usage(root).free < reserve + 512 * 1024**2:
        raise RuntimeError("Collect old benchmark output first; tracing needs 512 MiB above the recording reserve")
    config_text = config_path.read_text(encoding="utf-8") if config_path else (GPU_CONFIG if gpu else CPU_CONFIG)
    config_text, detail_scope = _detail_config(config_text, details, pid)
    if python_tool:
        detail_scope["python"] = {"pid": pid, "rate_hz": 49, "scope": "Optional external nonblocking Python stack observations; not a lossless timeline"}
    if gpu and config_path and (
        'name: "gpu.renderstages.nv"' not in config_text or 'name: "gpu.track_event"' not in config_text
    ):
        raise ValueError("A custom deep-GPU config must include gpu.renderstages.nv and gpu.track_event")
    config = root / "trace.cfg"
    config.write_text(config_text, encoding="utf-8")
    result = {
        "purpose": "system_trace", "scope": "whole-device system trace", "complete": False,
        "seconds_requested": seconds, "application_launched": bool(command),
        "buffer_seconds_requested": buffer_seconds if command else 0,
        "gpu_mode": "deep" if gpu else "none",
        "application_job_links": "enabled" if command and job_links else "disabled",
        "cuda_execution_detail": ("kernel_nodes" if gpu_nodes else "graph_envelopes") if gpu else None,
        "import_sort": "full timestamp sort" if gpu else "streaming sort window",
        "detail": detail_scope,
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "kernel_settings_before": previous,
        "versions": {name: subprocess.check_output([path, "--version"], text=True).strip()
                     for name, path in (("tracebox", tracebox), ("trace_processor", processor))},
        "cpu": "Perfetto kernel scheduling, wakeups, CPU frequency/idle and process lifetime",
        "gpu": (
            "Perfetto CUDA render stages, runtime APIs, causal flows, copies and logical allocation/free activity; "
            "hardware performance counters disabled."
            if gpu else
            "Sysfs device load only. Deep CUDA evidence is absent, not zero work."
        ),
        "memory": "Perfetto 1 Hz process/system counters; deep GPU mode adds logical CUDA allocation/free activity",
        "limits": (
            "Deep GPU tracing is privileged and changes throughput. Observer-cost comparisons are recorded in "
            "jetson/receipts/system-tracing-20261012.json; the cost is workload-dependent. Do not correct FPS or use it as capacity."
            if gpu else
            "Diagnostic overhead is included. Shared pages overlap and sampled memory can miss peaks. No corrected FPS."
        ),
        "hardware": "100 ms GPU load/selected bounds/observed frequency and OC1/2/3 latched counters; CPU/EMC clocks, power and temperature once per second. Counter changes are observation brackets, not spike waveforms or exact event timestamps.",
        "start_wall_ns": time.time_ns(),
    }
    if gpu:
        result["cuda_producer"] = producer_receipt
        result["gpu_privilege"] = (
            "NVIDIA CUPTI tracing on Tegra requires root/sudo. The diagnostic child runs as uid 0 with the "
            "calling user's primary gid, HOME/XDG runtime, and SmartCampus user-service policy; this is not "
            "a normal-identity capacity run."
        )
        result["gpu_categories"] = [
            "gpu.renderstages.nv", *re.findall(r'enabled_categories\s*:\s*"([^"]+)"', config_text)
        ]
        result["cuda_callback_scope"] = "Full runtime/driver callback domains; native trace categories control emitted detail, including optional debug APIs."
    metadata = root / "result.json"
    save(metadata, result)
    capture_pid = None
    stop = threading.Event()
    sampler = threading.Thread(target=_hardware_samples, args=(root/"hardware.jsonl", stop), daemon=True)
    sampler.start()
    python_guard = ExitStack()
    try:
        trace_command = ["sudo", "-n", tracebox]
        if gpu:
            trace_command.append("--system-sockets")
        trace_command += ["--background-wait", "--txt", "-c", str(config), "-o", str(root / "system.pftrace")]
        with (root / "collector.log").open("w", encoding="utf-8") as log:
            started = subprocess.run(trace_command, check=True, stdout=subprocess.PIPE,
                                     stderr=log, text=True)
        capture_pid = int(started.stdout.strip())
        result["collector_pid"] = capture_pid
        result["collector_ready_monotonic_ns"] = time.monotonic_ns()
        if python_tool:
            from .python_profile import sample
            result["python_profile"] = python_guard.enter_context(sample(root, pid, python_tool))
        save(metadata, result)
        if command:
            # Observe the pilot before launch and after the command restores it.
            # These buffers are not benchmark warmup or measured workload time.
            stop.wait(buffer_seconds)
            launched, diagnostic_user = (
                _privileged_gpu_command(command, producer, graph_envelopes=not gpu_nodes, job_links=job_links) if gpu else (command, None)
            )
            if diagnostic_user:
                result["diagnostic_service_user"] = diagnostic_user
            result["application_start_monotonic_ns"] = time.monotonic_ns()
            save(metadata, result)
            with (root / "application.log").open("w", encoding="utf-8") as log:
                launched_env = None if gpu else {**os.environ, "SMARTCAMPUS_BENCHMARK_JOB_TRACE": "1" if job_links else "0"}
                completed = subprocess.run(launched, check=False, stdout=log, stderr=subprocess.STDOUT,
                                           env=launched_env)
            result["application_exit"] = completed.returncode
            result["application_end_monotonic_ns"] = time.monotonic_ns()
            save(metadata, result)
            stop.wait(buffer_seconds)
        else:
            stop.wait(seconds if seconds is not None else 15)
    finally:
        try:
            python_guard.close()
        except Exception as exc:
            result.setdefault("python_profile", {"errors": []})["errors"].append(f"Python collector cleanup failed: {type(exc).__name__}")
        stop.set()
        sampler.join()
        if capture_pid is not None:
            # Perfetto documents TERM as a graceful flush for --background-wait.
            stopped = subprocess.run(["sudo", "-n", "kill", "-TERM", str(capture_pid)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            # A native config may stop the collector before the command exits.
            # An already-exited collector still needs settings/ownership cleanup.
            if stopped.returncode and Path(f"/proc/{capture_pid}").exists():
                raise RuntimeError(f"Could not stop Perfetto: {stopped.stderr.strip()}")
            for _ in range(300):
                try:
                    state = Path(f"/proc/{capture_pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                    if state == "Z":
                        break
                except FileNotFoundError:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("Perfetto did not finish flushing; preserve this output and check its collector PID")
        for name in ("buffer_size_kb", "trace_clock", "tracing_on"):
            subprocess.run(["sudo", "-n", "tee", str(trace_dir / name)], input=buffer_size if name == "buffer_size_kb" else previous[name], text=True,
                           check=True, stdout=subprocess.DEVNULL)
        if gpu:
            # The Tegra CUPTI child must be privileged, so its nested benchmark
            # output can be root-owned. Return the entire newly-created trace
            # directory to the caller without following any symlink targets.
            subprocess.run(
                ["sudo", "-n", "chown", "-R", "-h", f"{os.getuid()}:{os.getgid()}", str(root)],
                check=True,
            )
        elif (root / "system.pftrace").exists():
            subprocess.run(
                ["sudo", "-n", "chown", f"{os.getuid()}:{os.getgid()}", str(root / "system.pftrace")],
                check=True,
            )
        result["end_wall_ns"] = time.time_ns()
        with (root/"kernel.jsonl").open("w", encoding="utf-8") as log:
            subprocess.run(["sudo", "-n", "journalctl", "-k", "--no-pager", "-o", "json",
                            f"--since=@{result['start_wall_ns']/1e9:.6f}", f"--until=@{result['end_wall_ns']/1e9:.6f}"],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
    with (root / "export.log").open("w", encoding="utf-8") as log:
        # Native scheduling/counters stay in SQLite; typed ftrace fields remain
        # in the original trace instead of being duplicated into another index.
        export_options = [] if "io" in details else ["--no-ftrace-raw"]
        # CUPTI delivers completed activity in batches. Import the original
        # timestamps even when they arrive outside the streaming sort window.
        if gpu:
            export_options.append("--full-sort")
        subprocess.run([processor, *export_options, "export", "sqlite", "-o", str(root / "system.sqlite"), str(root / "system.pftrace")],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
        bounds = subprocess.check_output([processor, *(["--full-sort"] if gpu else []), "-Q", "select start_ts,end_ts from trace_bounds",
                                          str(root / "system.pftrace")], text=True, stderr=log)
        result["trace_bounds_ns"] = [int(value) for value in next(csv.reader(io.StringIO(bounds.splitlines()[1])))]
    result["closed"] = True
    result["perfetto_health"] = _perfetto_health(root / "system.sqlite")
    if details:
        with _read(root / "system.sqlite") as db:
            result["detail_health"] = {}
            if "memory" in details:
                result["detail_health"]["pss_samples"] = db.execute("select count(*) from counter c join track t on c.track_id=t.id where t.name='mem.smaps.pss'").fetchone()[0]
            if "io" in details:
                result["detail_health"]["syscall_intervals"] = db.execute("select count(*) from slice where name glob 'sys_*'").fetchone()[0]
            if "stacks" in details:
                result["detail_health"]["target_stack_samples"] = db.execute("select count(*) from perf_sample s join thread t using(utid) join process p using(upid) where p.pid=? and s.callsite_id is not null", (pid,)).fetchone()[0]
        # Native configs can be accepted even when a requested source produces
        # no data. Do not describe that as complete diagnostic coverage.
        missing = [name for name, count in result["detail_health"].items() if count == 0]
        if missing:
            save(metadata, result)
            raise RuntimeError("Requested detail produced no evidence: " + ", ".join(missing))
    if gpu:
        result["cupti_health"] = _cupti_health(root / "application.log")
    if result.get("python_profile", {}).get("errors"):
        save(metadata, result)
        raise RuntimeError("Python stack detail failed; preserve the native trace and inspect python-collector.log")
    if result["perfetto_health"]["errors"]:
        save(metadata, result)
        raise RuntimeError(
            "Perfetto reported trace loss/errors; preserve this run and increase or split trace buffers"
        )
    if command and result.get("application_exit") != 0:
        save(metadata, result)
        raise RuntimeError(f"Launched command exited with status {result['application_exit']}; trace preserved")
    if gpu and result["cupti_health"]["errors"]:
        save(metadata, result)
        raise RuntimeError("CUPTI reported missing/lost activity records; preserve this run")
    result["complete"] = True
    save(metadata, result)
    # Rank costs and build views after collection on the laptop. Running that
    # analysis here needlessly competes with the restored production services.
    return {"purpose": "system_trace", "complete": True, "closed": True,
            "gpu_mode": result["gpu_mode"], "trace_bounds_ns": result["trace_bounds_ns"],
            "capture_health": {key: result.get(key) for key in
                               ("application_exit", "perfetto_health", "cupti_health", "detail_health", "python_profile")},
            "buffers": {key: result.get(key) for key in
                        ("buffer_seconds_requested", "collector_ready_monotonic_ns",
                         "application_start_monotonic_ns", "application_end_monotonic_ns")},
            "run": str(root), "next": "Collect this closed run, then use benchmark trace report on the laptop",
            "limits": result["limits"]}


def _read(path: Path) -> closing[sqlite3.Connection]:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def _perfetto_health(database: Path) -> dict:
    """Keep Perfetto loss/error counters explicit in every closed trace."""
    with _read(database) as db:
        warnings = [
            dict(row)
            for row in db.execute(
                """
                select name,severity,value,description
                from stats
                where value!=0 and severity!='info'
                order by severity desc,name
                """
            )
        ]
    return {
        "warnings": warnings,
        "errors": [
            row
            for row in warnings
            if row["severity"] in {"error", "data_loss"}
        ],
    }


def query(database: Path, sql: str, limit: int = 20) -> dict:
    """Keep the native schema accessible without dumping an entire table."""
    if not 1 <= limit <= 1000:
        raise ValueError("Limit must be between 1 and 1000")
    statement = sql.strip().rstrip(";")
    includes = re.match(r"(?is)^((?:include\s+perfetto\s+module\s+[a-z0-9_.]+;\s*)*)(.*)$", statement)
    modules, statement = includes.groups()
    if not re.match(r"(?is)^(select|with)\b", statement) or ";" in statement:
        raise ValueError("Trace queries must be one read-only SELECT/WITH statement")
    if modules and database.suffix != ".pftrace":
        raise ValueError("Perfetto modules need the original .pftrace")
    if database.suffix == ".pftrace":
        processor = _tool("trace_processor")
        with Path(processor).open("rb") as executable:
            first_line = executable.readline(128)
        launcher = [sys.executable, processor] if first_line.startswith(b"#!") and b"python" in first_line else [processor]
        # The official launcher can download on its first invocation. Keep its
        # bootstrap output out of CSV, and identify the parser used offline.
        version = subprocess.check_output([*launcher, "--version"], text=True, stderr=subprocess.PIPE).strip()
        version = "\n".join(line for line in version.splitlines() if not line.startswith("Downloading "))
        bounded = f"{modules}select * from ({statement}) limit {limit + 1}"
        completed = subprocess.run(
            [*launcher, "--full-sort", "-Q", bounded, str(database.resolve())],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        parsed = list(csv.reader(io.StringIO(completed.stdout)))
        if not parsed:
            return {
                "source": str(database.resolve()), "sql": sql, "columns": [], "rows": [],
                "processor_version": version,
                "truncated": False,
                "limits": "Read-only native Perfetto query. Row limit bounds output, not query cost.",
            }
        columns, rows = parsed[0], parsed[1:]
        return {
            "source": str(database.resolve()), "sql": sql, "columns": columns,
            "processor_version": version,
            "rows": rows[:limit], "truncated": len(rows) > limit,
            "limits": (
                "Read-only native Perfetto query on the original trace. Row limit bounds output, "
                "not query cost; native functions such as extract_arg remain available."
            ),
        }
    with _read(database) as db:
        cursor = db.execute(statement)
        if cursor.description is None:
            raise ValueError("Use a query that returns rows")
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchmany(limit + 1)
    return {"source": str(database.resolve()), "sql": sql, "columns": columns,
            "rows": [list(row) for row in rows[:limit]], "truncated": len(rows) > limit,
            "limits": "Read-only native export. Row limit bounds output, not query cost. Units and clock origin follow the native schema."}


def _gpu_memory_lifetimes(
    db: sqlite3.Connection,
    begin: int,
    end: int,
    pid: int | None,
    origin: int,
    limit: int,
) -> tuple[list[dict], int]:
    counter_rows = list(db.execute(
        """
        select t.id as track_id,t.name,p.pid,c.ts,c.value
        from counter c join track t on t.id=c.track_id
        left join args owner on owner.arg_set_id=t.dimension_arg_set_id and owner.key='upid'
        left join process p on p.upid=owner.int_value
        where t.name like 'CUDA allocation 0x%'
        order by t.id,c.ts
        """
    ))
    if counter_rows:
        pattern = re.compile(
            r"^CUDA allocation 0x([0-9a-fA-F]+) kind=(\d+) device=(\d+) context=(\d+)$"
        )
        metadata: dict[int, dict] = {}
        active: dict[int, dict] = {}
        counter_lifetimes: list[dict] = []
        for event in counter_rows:
            row = dict(event)
            match = pattern.match(row["name"] or "")
            if not match:
                continue
            track = metadata.setdefault(
                row["track_id"],
                {
                    "pid": row["pid"],
                    "address": int(match.group(1), 16),
                    "memory_kind": int(match.group(2)),
                    "device_id": int(match.group(3)),
                    "context_id": int(match.group(4)),
                },
            )
            if row["value"] > 0 and row["track_id"] not in active:
                active[row["track_id"]] = {
                    **track,
                    "allocated_ts": row["ts"],
                    "free_ts": None,
                    "bytes": int(row["value"]),
                }
            elif row["value"] == 0 and row["track_id"] in active:
                lifetime = active.pop(row["track_id"])
                lifetime["free_ts"] = row["ts"]
                counter_lifetimes.append(lifetime)

        counter_lifetimes.extend(active.values())

        selected = []
        for row in counter_lifetimes:
            allocated_ts = row["allocated_ts"]
            free_ts = row["free_ts"]
            if allocated_ts >= end or (free_ts is not None and free_ts <= begin):
                continue
            if pid is not None and row["pid"] != pid:
                continue
            selected.append({
                "pid": row["pid"],
                "address": f"0x{row['address']:x}",
                "bytes": row["bytes"],
                "memory_kind": row["memory_kind"],
                "device_id": row["device_id"],
                "context_id": row["context_id"],
                "stream_id": None,
                "is_async": None,
                "allocated_seconds": round((allocated_ts - origin) / 1e9, 9),
                "freed_seconds": None if free_ts is None else round((free_ts - origin) / 1e9, 9),
                "lifetime_ms": None if free_ts is None else round((free_ts - allocated_ts) / 1e6, 3),
            })
        if selected:
            selected.sort(
                key=lambda row: (row["bytes"] or 0, math.inf if row["lifetime_ms"] is None else row["lifetime_ms"]),
                reverse=True,
            )
            open_count = sum(1 for row in selected if row["freed_seconds"] is None)
            return selected[:limit], open_count

    return [], 0


def _event_window(db, begin, end, gpu, pid=None, limit=30000, *, active_only=False):
    """One bounded reader for text and human views; intervals keep original bounds."""
    def rows(sql, params=None):
        return [dict(row) for row in db.execute(sql, params if params is not None else (end, begin, pid, pid, limit+1))]

    state_prefix, state_filter, state_params = "", "", []
    if active_only:
        # Omit dormant sleepers from the text view, not from the raw capture.
        # A caller sleeping throughout a CUDA API remains relevant.
        state_prefix = """with active(utid) as (
            select utid from sched where dur>=0 and ts<? and ts+dur>?"""
        state_params = [end, begin]
        if gpu:
            state_prefix += """ union select owner.int_value from slice api_slice
                join track tr on tr.id=api_slice.track_id
                join args api on api.arg_set_id=api_slice.arg_set_id and api.key='gpu_api'
                join args owner on owner.arg_set_id=tr.dimension_arg_set_id and owner.key='utid'
                where coalesce(api.string_value,api.display_value)='GPU_API_CUDA'
                and api_slice.dur>=0 and api_slice.ts<? and api_slice.ts+api_slice.dur>?"""
            state_params += [end, begin]
        state_prefix += """ union select owner.int_value from slice syscall_slice
            join track tr on tr.id=syscall_slice.track_id
            join args owner on owner.arg_set_id=tr.dimension_arg_set_id and owner.key='utid'
            where syscall_slice.name glob 'sys_*' and syscall_slice.dur>=0
            and syscall_slice.ts<? and syscall_slice.ts+syscall_slice.dur>?"""
        state_params += [end, begin]
        state_prefix += ") "
        state_filter = " and (s.state in ('R','R+') or s.utid in (select utid from active)) "

    result = {
        "cpu": rows("""select s.ts,s.dur,s.cpu,t.utid,t.tid,t.name,p.pid,p.upid
            from sched s join thread t using(utid) left join process p using(upid)
            where t.is_idle=0 and s.dur>=0 and s.ts<? and s.ts+s.dur>?
            and (? is null or p.pid=?) order by s.ts limit ?"""),
        "states": rows(state_prefix + """select s.ts,s.dur,s.state,t.utid,t.tid,t.name,p.pid,p.upid,
            w.tid as waker_tid,w.name as waker_name,w.utid as waker_utid
            from thread_state s join thread t using(utid) left join process p using(upid)
            left join thread w on w.utid=s.waker_utid
            where t.is_idle=0 and s.state!='Running' and s.dur>=0 and s.ts<? and s.ts+s.dur>?
            and (? is null or p.pid=?)""" + state_filter + " order by s.ts limit ?",
            (*state_params, end, begin, pid, pid, limit+1)),
        "syscalls": rows("""select s.id,s.ts,s.dur,s.name,th.tid,th.utid,th.name as thread,p.pid,p.upid
            from slice s join track tr on tr.id=s.track_id
            join args owner on owner.arg_set_id=tr.dimension_arg_set_id and owner.key='utid'
            join thread th on th.utid=owner.int_value left join process p on p.upid=th.upid
            where s.name glob 'sys_*' and s.dur>=0 and s.ts<? and s.ts+s.dur>?
            and (? is null or p.pid=?) order by s.ts limit ?"""),
        "gpu": [], "cuda_api": [], "flows": [],
    }
    if gpu:
        result["gpu"] = rows("""select s.id,s.ts,s.dur,s.name,t.name as track,
            stream.int_value as stream,context.int_value as context,owner.int_value as upid,p.pid
            from slice s join track t on t.id=s.track_id
            left join args stream on stream.arg_set_id=s.arg_set_id and stream.key='stream'
            left join args context on context.arg_set_id=s.arg_set_id and context.key='context_id'
            left join args owner on owner.arg_set_id=s.arg_set_id and owner.key='upid'
            left join process p on p.upid=owner.int_value
            where t.type='gpu_render_stage' and s.dur>=0 and s.ts<? and s.ts+s.dur>?
            and (? is null or p.pid=?) order by s.ts limit ?""")
        result["cuda_api"] = rows("""select s.id,s.ts,s.dur,s.name,th.tid,th.utid,p.pid,p.upid
            from slice s join track t on t.id=s.track_id
            join args api on api.arg_set_id=s.arg_set_id and api.key='gpu_api'
            left join args owner on owner.arg_set_id=t.dimension_arg_set_id and owner.key='utid'
            left join thread th on th.utid=owner.int_value left join process p on p.upid=th.upid
            where coalesce(api.string_value,api.display_value)='GPU_API_CUDA' and s.dur>=0
            and s.ts<? and s.ts+s.dur>? and (? is null or p.pid=?) order by s.ts limit ?""")
        result["flows"] = rows("""select src.id as source_id,src.ts as source_ts,
            src.name as source,dst.id as destination_id,dst.ts as destination_ts,dst.name as destination
            from flow f join slice src on src.id=f.slice_out join slice dst on dst.id=f.slice_in
            join track t on t.id=dst.track_id
            left join args owner on owner.arg_set_id=dst.arg_set_id and owner.key='upid'
            left join process p on p.upid=owner.int_value
            where t.type='gpu_render_stage' and dst.ts<? and dst.ts+max(dst.dur,0)>?
            and (? is null or p.pid=?) order by dst.ts limit ?""")
    truncated = [kind for kind, items in result.items() if len(items)>limit]
    return {**{kind: items[:limit] for kind, items in result.items()}, "truncated_kinds": truncated}


def _text_events(db, begin, end, gpu, pid, limit):
    window = _event_window(db, begin, end, gpu, pid, limit, active_only=True)
    owners, names, events = {}, {}, []

    def owner(row):
        if "context" in row:
            key = f"gpu:{row['upid']}:{row['context']}:{row['stream']}"
            owners[key] = {k: row.get(k) for k in ("upid", "pid", "context", "stream", "track")}
        else:
            key = f"thread:{row['utid']}"
            owners[key] = {k: row.get(k) for k in ("upid", "pid", "utid", "tid", "name")}
        return key

    def name(value):
        if value not in names:
            names[value] = len(names)
        return names[value]

    # Names once, original durations, integer ns: less noise without rounding events away.
    for kind in ("cpu", "states", "syscalls", "cuda_api", "gpu"):
        for row in window[kind]:
            detail = row["cpu"] if kind == "cpu" else row["state"] if kind == "states" else name(row["name"])
            event_kind = "syscall" if kind == "syscalls" else kind
            events.append([row["ts"]-begin, row["dur"], event_kind, owner(row), detail,
                           row.get("id"), row.get("waker_utid")])
    events.sort(key=lambda row: row[0])
    used_processes = {item["upid"] for item in owners.values()}
    return {
        "origin_perfetto_ns": begin, "units": "integer nanoseconds; starts relative to selected window",
        "owners": owners, "names": {index: value for value, index in names.items()},
        "processes": {row["upid"]: {k: row[k] for k in ("pid", "name", "cmdline")}
                      for row in db.execute("select upid,pid,name,cmdline from process")
                      if row["upid"] in used_processes},
        "columns": ["start_ns", "duration_ns", "kind", "owner", "cpu/state/name_id", "slice_id", "waker_utid"],
        "rows": events,
        "flow_columns": ["api_slice_id", "gpu_slice_id", "api_start_ns", "gpu_start_ns"],
        "flows": [[r["source_id"], r["destination_id"], r["source_ts"]-begin, r["destination_ts"]-begin] for r in window["flows"]],
        "row_limit_per_kind": limit, "truncated_kinds": window["truncated_kinds"],
        "limits": "Closed intervals only. Starts can be negative for crossing intervals. Durations are original, not clipped. Dormant sleepers omitted: states cover runnable threads and threads with CPU, recorded syscall or CUDA API work in this window; linked application calls retain their caller states. Syscall wall time can include sleep/contention and does not prove byte ownership. Missing GPU data is unknown. Recorded flows are links; overlap is not. Each kind has its own row budget; zoom or query if truncated.",
    }


def _cuda_call_links(events, work):
    """Recorded GPU flows plus strict same-thread call enclosure; no overlap guesses."""
    anchors = work["clock_anchors"]
    known = bool(anchors) and all("monotonic_uncertainty_ns" in a and "perf_counter_uncertainty_ns" in a for a in anchors)
    uncertainty = max((a["monotonic_uncertainty_ns"]+a["perf_counter_uncertainty_ns"] for a in anchors)) if known else None
    calls = work["intervals"] if work["boot_identity_verified"] and known else []
    destinations = {}
    for api_id, gpu_id, *_times in events["flows"]:
        destinations.setdefault(api_id, []).append(gpu_id)
    links = []
    for start, duration, kind, owner, _name, api_id, _waker in events["rows"]:
        if kind != "cuda_api" or api_id not in destinations:
            continue
        thread = events["owners"][owner]
        a = events["origin_perfetto_ns"]+start
        enclosed = [call for call in calls if call["pid"] == thread["pid"] and call["tid"] == thread["tid"]
                    and call["bounds_perfetto_ns"][0]+uncertainty <= a
                    and a+duration <= call["bounds_perfetto_ns"][1]-uncertainty]
        enclosed.sort(key=lambda call: call["bounds_perfetto_ns"][1]-call["bounds_perfetto_ns"][0])
        if enclosed:
            call = enclosed[0]
            source = next((item for item in enclosed if item.get("frame_ids") is not None), None)
            links.append({"api_slice_id": api_id, "gpu_slice_ids": destinations[api_id],
                          "call_id": call["work_id"], "stage": call["stage"],
                          "frame_source_call_id": source["work_id"] if source else None,
                          "dispatch_id": source["dispatch_id"] if source else call["dispatch_id"],
                          "frame_ids": source["frame_ids"] if source else None,
                          "enrollment_items": call.get("enrollment_items"),
                          "job_ids": call.get("job_ids"),
                          "enrollment_gpu_job_id": call.get("enrollment_gpu_job_id"),
                          "enrollment_request_id": call.get("enrollment_request_id"),
                          "frame_context_scope": source["frame_context_scope"] if source else None})
    return {"rows": links, "clock_anchor_uncertainty_ns": uncertainty,
            "limits": "GPU links are recorded flows. Call ownership is derived from complete API enclosure on the same PID/TID, with anchor margin and verified boot identity. Application job IDs, when present, come from exact submitted benchmark inputs rather than temporal overlap. Uses bounded selected events/calls only; absent links are unknown. Camera frame context is not physical exposure proof."}


def inspect(root: Path, start: float = 0, seconds: float | None = None,
            pid: int | None = None, limit: int = 12, work: Path | None = None, *, events: bool = False,
            python_thread: str | None = None) -> dict:
    if not math.isfinite(start) or start < 0 or (seconds is not None and (not math.isfinite(seconds) or seconds <= 0)):
        raise ValueError("Window start must be nonnegative; seconds must be positive and finite")
    if limit < 1:
        raise ValueError("Limit must be positive")
    if python_thread is not None:
        if start != 0 or seconds is not None or pid is not None or work is not None or events:
            raise ValueError("Python stack samples have no source timestamps or native TIDs; inspect them without window/PID/work/event options")
        from .python_profile import summarize
        return {"purpose": "python_profile", **summarize(root.resolve(), limit, thread=python_thread)}
    if events and seconds is None:
        raise ValueError("Text events need --seconds to bound the selected window")
    root = root.resolve()
    metadata = json.loads((root / "result.json").read_text())
    if "trace_bounds_ns" not in metadata:
        raise ValueError("This reader needs the combined Perfetto export; use the native viewer for an older trace")
    origin, stop = metadata["trace_bounds_ns"]
    begin, end = origin + int(start * 1e9), min(stop, origin + int((start + seconds) * 1e9)) if seconds is not None else stop
    if begin >= end:
        raise ValueError("Window is outside the captured trace")
    result = {"purpose": "system_trace", "window_seconds": [(begin-origin)/1e9, (end-origin)/1e9],
              "complete": metadata.get("complete"),
              "gpu_mode": metadata.get("gpu_mode", "none"),
              "cuda_execution_detail": metadata.get("cuda_execution_detail", "kernel_nodes" if metadata.get("gpu_mode") == "deep" else None),
              "closed": metadata.get("closed", metadata.get("complete")),
              "capture_health": {key: metadata.get(key) for key in ("application_exit", "perfetto_health", "cupti_health", "detail_health", "python_profile")},
              "detail": metadata.get("detail", {}),
              "limits": "Diagnostic run, not unprofiled capacity. Closed intervals only; incomplete boundary tails excluded. Memory samples are not ownership or exact peaks. Sleep states/wakers are evidence, not a lock or driver cause.",
              "raw_files": [str(root / name) for name in ("system.pftrace", "system.sqlite", "hardware.jsonl", "kernel.jsonl", "application.log", "python.speedscope.json", "python-collector.log") if (root/name).exists()]}
    with _read(root / "system.sqlite") as db:
        if events:
            result["gpu_limits"] = (
                "Injected CUDA processes only; deep capture is observer-heavy and privileged on Tegra. No corrected FPS."
                if metadata.get("gpu_mode") == "deep" else "CUDA not collected; empty GPU events are unknown, not zero work."
            )
            result["events"] = _text_events(db, begin, end, metadata.get("gpu_mode") == "deep", pid, limit)
            work = work or (root / "workload" if (root / "workload/result.json").exists() else None)
            if work:
                clock = db.execute("select clock_value-ts from clock_snapshot where clock_name='MONOTONIC' order by ts limit 1").fetchone()
                result["work_intervals"] = _work_intervals(db, work, clock, origin, begin, end, pid, limit, metadata.get("boot_id"))
                result["cuda_call_links"] = _cuda_call_links(result["events"], result["work_intervals"])
            return result
        def rows(sql, args=()):
            return [dict(row) for row in db.execute(sql, args)]
        params = (end, begin, end, begin, pid, pid)
        # Native Perfetto process epochs (upid) keep PID reuse distinct.
        result["cpu_processes"] = rows("""
            select p.upid,p.pid,p.name,round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as running_ms
            from sched s join thread t using(utid) left join process p using(upid)
            where s.dur>=0 and s.ts<? and s.ts+s.dur>? and t.is_idle=0 and (? is null or p.pid=?)
            group by p.upid,p.pid,p.name order by running_ms desc limit ?
        """, (*params, limit))
        result["cpu_cores"] = rows("""
            select s.cpu,round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as running_ms
            from sched s join thread t using(utid) left join process p using(upid)
            where s.dur>=0 and s.ts<? and s.ts+s.dur>? and t.is_idle=0 and (? is null or p.pid=?)
            group by s.cpu order by s.cpu
        """, params)
        result["thread_states"] = rows("""
            select p.pid,t.tid,t.name,s.state,w.tid as waker_tid,w.name as waker_name,
                   count(*) as intervals,round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as interval_ms
            from thread_state s join thread t using(utid) left join process p using(upid)
            left join thread w on w.utid=s.waker_utid
            where s.dur>=0 and s.ts<? and s.ts+s.dur>? and t.is_idle=0 and (? is null or p.pid=?)
                  and (? is not null or s.state in ('R','R+'))
            group by p.upid,t.utid,s.state,w.utid order by interval_ms desc limit ?
        """, (*params, pid, limit))
        # Track dimensions are exported directly; avoid processor-specific SQL functions.
        result["memory_counters"] = rows("""
            select t.name,p.pid,p.upid,'bytes' as unit,count(*) as samples,min(c.value) as min_value,max(c.value) as max_value
            from counter c join track t on t.id=c.track_id
            left join args a on a.arg_set_id=t.dimension_arg_set_id and a.key='upid'
            left join process p on p.upid=a.int_value
            where c.ts>=? and c.ts<? and t.name in ('mem.rss','mem.swap','mem.smaps.pss','mem.smaps.pss.anon','mem.smaps.pss.file','mem.smaps.pss.smem','MemAvailable','SwapFree','Dirty','Writeback')
                  and (? is null or p.pid=?)
            group by t.id order by max_value desc limit ?
        """, (begin, end, pid, pid, limit))
        if "io" in metadata.get("detail", {}):
            result["syscalls"] = rows("""
                select p.pid,p.name as process,t.tid,t.name as thread,s.name,count(*) as calls,
                       round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as summed_interval_ms
                from slice s join track tr on tr.id=s.track_id
                join args owner on owner.arg_set_id=tr.dimension_arg_set_id and owner.key='utid'
                join thread t on t.utid=owner.int_value left join process p using(upid)
                where s.name glob 'sys_*' and s.dur>=0 and s.ts<? and s.ts+s.dur>? and (? is null or p.pid=?)
                group by p.upid,t.utid,s.name order by summed_interval_ms desc limit ?
            """, (*params, limit))
            result["io_limits"] = "Selected syscall wall intervals include sleep and contention. Device packet/block events remain in the raw trace; they are not per-process byte ownership."
        if "stacks" in metadata.get("detail", {}):
            stack_pid = pid if pid is not None else metadata["detail"]["stacks"]["pid"]
            result["stack_samples"] = rows("""
                select p.pid,t.tid,s.perf_session_id,count(*) as samples,
                       sum(s.callsite_id is not null) as with_stack,
                       sum(s.unwind_error is not null) as partial_unwinds
                from perf_sample s join thread t using(utid) left join process p using(upid)
                where s.ts>=? and s.ts<? and (? is null or p.pid=?)
                group by p.upid,t.utid,s.perf_session_id order by samples desc limit ?
            """, (begin, end, stack_pid, stack_pid, limit))
            chains = rows("""
                with ranked as (
                    select s.callsite_id,s.perf_session_id,p.pid,count(*) as samples,
                           sum(s.unwind_error is not null) as partial_unwinds,
                           row_number() over(partition by s.perf_session_id order by count(*) desc) as rank
                    from perf_sample s join thread t using(utid) left join process p using(upid)
                    where s.ts>=? and s.ts<? and p.pid=? and s.callsite_id is not null
                    group by p.upid,s.perf_session_id,s.callsite_id
                )
                select callsite_id,perf_session_id,pid,samples,partial_unwinds
                from ranked order by rank,perf_session_id limit ?
            """, (begin, end, stack_pid, limit))
            for chain in chains:
                source = db.execute("select tr.name from track tr join args a on a.arg_set_id=tr.dimension_arg_set_id and a.key='perf_session_id' where tr.type='perf_cpu_counter' and a.int_value=? limit 1", (chain["perf_session_id"],)).fetchone()
                chain["source"] = source[0] if source else None
                chain["frames"] = rows("""
                    with recursive path(id,parent_id,frame_id,depth) as (
                        select id,parent_id,frame_id,0 from stack_profile_callsite where id=?
                        union all
                        select c.id,c.parent_id,c.frame_id,path.depth+1
                        from stack_profile_callsite c join path on c.id=path.parent_id where path.depth<15
                    )
                    select f.name,m.name as mapping,f.rel_pc,path.parent_id
                    from path join stack_profile_frame f on f.id=path.frame_id
                    left join stack_profile_mapping m on m.id=f.mapping order by path.depth
                """, (chain["callsite_id"],))
                chain["frames_truncated"] = bool(chain["frames"] and chain["frames"][-1]["parent_id"] is not None)
            result["stack_callchains"] = chains
            result["stack_limits"] = "Sample counts, not duration. Up to 16 frames from leaf to callers; callsite IDs allow deeper native queries. Unwinding/symbols can be partial; unnamed frames remain addresses. Switch-out can mean sleep or preemption: join thread_state to distinguish them."
        result["cpu_warnings"] = rows("select name,severity,value,description from stats where value!=0 and severity!='info'")
        clock = db.execute("select clock_value-ts from clock_snapshot where clock_name='REALTIME' order by ts limit 1").fetchone()
        monotonic_clock = db.execute("select clock_value-ts from clock_snapshot where clock_name='MONOTONIC' order by ts limit 1").fetchone()
        if work is not None:
            result["work_intervals"] = _work_intervals(db, work, monotonic_clock, origin, begin, end, pid, limit, metadata.get("boot_id"))
            result["work_limits"] = "Recorded caller spans joined through saved monotonic anchors. IDs identify calls, not source frames or downstream lineage. Sampled spans omit some calls. Clock anchor bounds and trace drops remain in the work result. Overlapping GPU work is not attributed by timing alone."
        if metadata.get("gpu_mode") == "deep":
            result["gpu_work"] = rows("""
                select p.upid,p.pid,s.name,stream.int_value as stream_id,context.int_value as context_id,
                       count(*) as intervals,
                       round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as summed_interval_ms
                from slice s join track tr on tr.id=s.track_id
                left join args stream on stream.arg_set_id=s.arg_set_id and stream.key='stream'
                left join args context on context.arg_set_id=s.arg_set_id and context.key='context_id'
                left join args owner on owner.arg_set_id=s.arg_set_id and owner.key='upid'
                left join process p on p.upid=owner.int_value
                where tr.type='gpu_render_stage' and s.dur>=0 and s.ts<? and s.ts+s.dur>?
                      and (? is null or p.pid=?)
                group by p.upid,s.name,stream.int_value,context.int_value
                order by summed_interval_ms desc limit ?
            """, (end, begin, end, begin, pid, pid, limit))
            result["cuda_api"] = rows("""
                select p.pid,t.tid,s.name as operation,count(*) as calls,
                       round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as summed_interval_ms
                from slice s join track tr on tr.id=s.track_id
                join args api on api.arg_set_id=s.arg_set_id and api.key='gpu_api'
                left join args owner on owner.arg_set_id=tr.dimension_arg_set_id and owner.key='utid'
                left join thread t on t.utid=owner.int_value
                left join process p on p.upid=t.upid
                where coalesce(api.string_value,api.display_value)='GPU_API_CUDA' and s.dur>=0
                      and s.ts<? and s.ts+s.dur>? and (? is null or p.pid=?)
                group by p.upid,t.utid,s.name order by summed_interval_ms desc limit ?
            """, (end, begin, end, begin, pid, pid, limit))
            result["gpu_flows"] = rows("""
                select p.pid,src.name as source,dst.name as destination,count(*) as flows,
                       round(avg(dst.ts-(src.ts+max(src.dur,0)))/1e6,3) as mean_start_minus_api_end_ms,
                       round(avg(dst.ts-src.ts)/1e6,3) as mean_start_minus_api_start_ms
                from flow f join slice src on src.id=f.slice_out join slice dst on dst.id=f.slice_in
                join track tr on tr.id=src.track_id
                left join args owner on owner.arg_set_id=tr.dimension_arg_set_id and owner.key='utid'
                left join thread t on t.utid=owner.int_value
                left join process p on p.upid=t.upid
                where dst.ts<? and dst.ts+max(dst.dur,0)>? and (? is null or p.pid=?)
                group by p.upid,src.name,dst.name order by flows desc limit ?
            """, (end, begin, pid, pid, limit))
            lifetimes, open_allocations = _gpu_memory_lifetimes(db, begin, end, pid, origin, limit)
            result["gpu_memory_lifetimes"] = lifetimes
            result["gpu_memory_unreleased_at_trace_end"] = open_allocations
            result["gpu_memory_limits"] = "Logical allocations observed in this trace only. Unreleased means no recorded free by trace end, not a leak. Future recorded frees can lie beyond the selected window."
            result["gpu_clock"] = "CPU scheduling, CUDA APIs, flows and GPU render stages share this Perfetto trace clock."
            result["gpu_flow_limits"] = "Signed time differences follow recorded flows. GPU work can start before the host API returns; these are not isolated queue-delay measurements."
    result["hardware_samples"], result["kernel_warnings"] = {}, None
    result["hardware_clock"] = "Recorded MONOTONIC snapshot preferred; UTC snapshot used only for older samples without a monotonic clock. Missing anchors leave samples unaligned."
    result["hardware_limits"] = "GPU load is raw tenths of a percent. New captures sample GPU selected/observed clocks and OC1/2/3 every 100 ms; other clocks, temperature and INA power once per second. Older captures retain their recorded cadence. Reader CPU excludes writing. Hardware can throttle/recover between samples; counter changes bound an observation interval, not the electrical waveform."
    if clock is not None or monotonic_clock is not None:
        values, messages = {}, Counter()
        hardware = root / "hardware.jsonl"
        if hardware.exists():
            with hardware.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if monotonic_clock is not None and "monotonic_ns" in row:
                        timestamp = row["monotonic_ns"] - monotonic_clock[0]
                    elif clock is not None:
                        timestamp = row["wall_ns"] - clock[0]
                    else:
                        continue
                    if not begin <= timestamp < end:
                        continue
                    for key, value in {"gpu_load_raw": row.get("gpu_load_raw"),
                                       "sampler_read_thread_cpu_ms": row.get("sampler_read_thread_cpu_ms"),
                                       **row.get("gpu_control", {}), **row.get("oc_events", {}),
                                       **row.get("clocks", {}), **row.get("thermal", {}),
                                       "board_power_w": row.get("power", {}).get("board_power_w")}.items():
                        if value is not None:
                            values.setdefault(key, []).append(value)
            result["hardware_samples"] = {key: {"samples": len(v), "mean": round(sum(v)/len(v),3), "min": min(v), "max": max(v)}
                                          for key,v in values.items()}
        kernel = root / "kernel.jsonl"
        if kernel.exists() and clock is not None:
            with kernel.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if begin <= int(row["__REALTIME_TIMESTAMP"])*1000-clock[0] < end and int(row.get("PRIORITY", 6)) <= 4:
                        messages[row["MESSAGE"]] += 1
            result["kernel_warnings"] = [{"message": message, "count": count} for message,count in messages.items()]
    if metadata.get("gpu_mode") != "deep":
        result["gpu_limits"] = "Live/default trace has device load only. Missing CUDA details are not zero work; record an explicit --gpu launched-command trace."
    else:
        result["gpu_limits"] = (
            "Deep GPU mode is observer-heavy and privileged on Tegra. GPU intervals are execution time, "
            "CUDA API intervals are host calls, and recorded flows are causal links; do not sum overlapping "
            "intervals or treat logical CUDA allocations as physical RSS/PSS. CUDA covers injected applications "
            "not all existing GPU processes or graphics work. Native categories select displayed APIs. Loss summaries are not tagged by PID."
        )
    return result


def _work_intervals(db, root, clock, origin, begin, end, pid, limit, boot_id):
    metadata = json.loads((root / "result.json").read_text())
    anchors = metadata.get("clock_alignment", {}).get("anchors", [])
    if clock is None or not anchors:
        raise ValueError("Work links need recorded Perfetto MONOTONIC and benchmark clock anchors")
    work_boot = metadata["clock_alignment"].get("boot_id")
    if boot_id and work_boot and boot_id != work_boot:
        raise ValueError("Trace and work clocks come from different device boots")
    offset = anchors[0]["monotonic_ns"] - anchors[0]["perf_counter_ns"] - clock[0]
    spans = []
    missing = 0
    with (root / "stages.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            first, last = row.get("start"), row.get("end")
            if not isinstance(first, dict) or not isinstance(last, dict):
                continue
            if "work_id" not in row or "pid" not in row or "tid" not in row:
                missing += 1
                continue
            a, b = first["wall_ns"] + offset, last["wall_ns"] + offset
            if b <= begin or a >= end or (pid is not None and row["pid"] != pid):
                continue
            spans.append({"work_id": row["work_id"], "pid": row["pid"], "tid": row["tid"],
                          "stage": row["stage"], "phase": row.get("phase"), "items": row.get("count"),
                          "dispatch_id": row.get("dispatch_id"), "frame_ids": row.get("frame_ids"),
                          "frame_context_scope": row.get("frame_context_scope"),
                          "enrollment_items": row.get("enrollment_items"),
                          "job_ids": row.get("job_ids"),
                          "enrollment_gpu_job_id": row.get("enrollment_gpu_job_id"),
                          "enrollment_request_id": row.get("enrollment_request_id"),
                          "request_id": row.get("request_id"),
                          "job_context_scope": row.get("job_context_scope"),
                          "start_seconds": (a-origin)/1e9, "end_seconds": (b-origin)/1e9,
                          "bounds_perfetto_ns": [a, b],
                          "window_ms": (min(b,end)-max(a,begin))/1e6})
    spans.sort(key=lambda row: row["window_ms"], reverse=True)
    for span in spans[:limit]:
        a = max(begin, span["bounds_perfetto_ns"][0])
        b = min(end, span["bounds_perfetto_ns"][1])
        span["caller_states_ms"] = [dict(row) for row in db.execute("""
            select s.state,round(sum(min(s.ts+s.dur,?)-max(s.ts,?))/1e6,3) as interval_ms
            from thread_state s join thread t using(utid) join process p using(upid)
            where p.pid=? and t.tid=? and s.dur>=0 and s.ts<? and s.ts+s.dur>?
            group by s.state
        """, (b,a,span["pid"],span["tid"],b,a))]
    return {"source": str(root.resolve()), "intervals": spans[:limit], "truncated": len(spans)>limit,
            "older_spans_without_ids": missing, "trace_drops": metadata.get("counts", {}).get("trace_drops", 0),
            "boot_identity_verified": bool(boot_id and work_boot),
            "clock_anchors": anchors}
