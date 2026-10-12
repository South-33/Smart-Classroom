"""Use vendor collectors; expose bounded, read-only views of their raw exports."""
from __future__ import annotations

import csv
from collections import Counter
from contextlib import closing
import io
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import threading
import time

from .collect import save


def _hardware_samples(path: Path, stop: threading.Event) -> None:
    from pipeline.production.system_resources import jetson_clock_snapshot, jetson_power_snapshot, jetson_thermal_snapshot
    gpu_path = Path("/sys/devices/platform/17000000.gpu/load")
    slow_at = 0.0
    with path.open("w", encoding="utf-8") as output:
        while not stop.is_set():
            started = time.thread_time_ns()
            row = {"wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns()}
            try:
                row["gpu_load_raw"] = int(gpu_path.read_text())
            except (OSError, ValueError):
                row["gpu_load_raw"] = None
            if time.monotonic() - slow_at >= 1:
                row.update(clocks=jetson_clock_snapshot(), thermal=jetson_thermal_snapshot(), power=jetson_power_snapshot())
                slow_at = time.monotonic()
            row["sampler_read_thread_cpu_ms"] = (time.thread_time_ns()-started)/1e6
            output.write(json.dumps(row, separators=(",", ":"))+"\n")
            output.flush()
            stop.wait(0.1)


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


def _tool(name: str) -> str:
    path = shutil.which(name) or Path.home() / ".local/bin" / name
    if not Path(path).is_file():
        raise RuntimeError(f"Install {name} on the Jetson; see jetson/jetson.md#whole-device-tracing")
    return str(path)


def capture(root: Path, seconds: float | None, command: list[str], config_path: Path | None = None) -> dict:
    if os.name != "posix":
        raise RuntimeError("Record on the Jetson; inspect the exports on either machine")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Capture seconds must be finite and positive")
    tracebox, processor = (_tool(name) for name in ("tracebox", "trace_processor"))
    nsys = _tool("nsys") if command else None
    trace_dir = Path("/sys/kernel/debug/tracing")
    def setting(name: str) -> str:
        return subprocess.check_output(["sudo", "-n", "cat", str(trace_dir / name)], text=True).strip()
    previous = {name: setting(name) for name in ("tracing_on", "buffer_size_kb", "current_tracer", "set_event", "trace_clock")}
    previous["trace_clock"] = next(value[1:-1] for value in previous["trace_clock"].split() if value.startswith("["))
    if previous["set_event"] or previous["current_tracer"] != "nop":
        raise RuntimeError("Kernel tracing is already configured; finish that trace first")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    from pipeline.production.recording.policy import AutomaticRecordingPolicy
    reserve = AutomaticRecordingPolicy.from_config().recording_reserve_bytes
    if shutil.disk_usage(root).free < reserve + 512 * 1024**2:
        raise RuntimeError("Collect old benchmark output first; tracing needs 512 MiB above the recording reserve")
    config = root / "cpu.cfg"
    config.write_text(config_path.read_text(encoding="utf-8") if config_path else CPU_CONFIG, encoding="utf-8")
    result = {
        "purpose": "system_trace", "scope": "whole-device system trace", "complete": False,
        "seconds_requested": seconds, "application_launched": bool(command),
        "kernel_settings_before": previous,
        "versions": {name: subprocess.check_output([path, "--version"], text=True).strip()
                     for name, path in (("nsys", nsys), ("tracebox", tracebox), ("trace_processor", processor)) if path},
        "cpu": "Perfetto kernel scheduling, wakeups, CPU frequency/idle and process lifetime",
        "gpu": "Sysfs device load; launched-command Nsight CUDA APIs/kernels and GPU contexts only when requested. Hardware performance counters disabled.",
        "memory": "Perfetto 1 Hz process and system counters; CUDA allocations for launched application",
        "limits": "Diagnostic overhead is included. Shared memory overlaps; sampled memory is not an exact peak. Context selection is not kernel execution. No corrected FPS.",
        "hardware": "100 ms sysfs GPU load (raw tenths of a percent); clocks/power/thermal/OC3 once per second through existing readers",
        "start_wall_ns": time.time_ns(),
    }
    metadata = root / "result.json"
    save(metadata, result)
    prefix = root / "device"
    args = ["sudo", "-n", nsys or "nsys", "profile", "--sample=none", "--cpuctxsw=none",
            "--gpuctxsw=true", "--gpu-metrics-devices=none", "--soc-metrics=false", "--kill=none", f"--output={prefix}",
            "--trace=cuda,osrt" if command else "--trace=none"]
    if seconds is not None or not command:
        args.append(f"--duration={seconds if seconds is not None else 15}")
    if command:
        import pwd
        # Keep the application in the normal user's session. Do not dump its environment.
        args += [f"--run-as={pwd.getpwuid(os.getuid()).pw_name}",
                 f"--env-var=XDG_RUNTIME_DIR=/run/user/{os.getuid()},HOME={Path.home()}",
                 "--cuda-memory-usage=true", "--cuda-graph-trace=node", *command]
    capture_pid = None
    stop = threading.Event()
    sampler = threading.Thread(target=_hardware_samples, args=(root/"hardware.jsonl", stop), daemon=True)
    sampler.start()
    try:
        with (root / "cpu.log").open("w", encoding="utf-8") as log:
            started = subprocess.run(["sudo", "-n", tracebox, "--background-wait", "--txt", "-c", str(config),
                                      "-o", str(root / "cpu.pftrace")], check=True, stdout=subprocess.PIPE,
                                     stderr=log, text=True)
        capture_pid = int(started.stdout.strip())
        result["collector_pid"] = capture_pid
        save(metadata, result)
        if command:
            with (root / "profiler.log").open("w", encoding="utf-8") as log:
                subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)
        else:
            stop.wait(seconds if seconds is not None else 15)
    finally:
        stop.set()
        sampler.join()
        if capture_pid is not None:
            # Perfetto documents TERM as a graceful flush for --background-wait.
            subprocess.run(["sudo", "-n", "kill", "-TERM", str(capture_pid)], check=True)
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
            subprocess.run(["sudo", "-n", "tee", str(trace_dir / name)], input=previous[name], text=True,
                           check=True, stdout=subprocess.DEVNULL)
        if (root / "cpu.pftrace").exists():
            subprocess.run(["sudo", "-n", "chown", f"{os.getuid()}:{os.getgid()}", str(root / "cpu.pftrace")], check=True)
        result["end_wall_ns"] = time.time_ns()
        with (root/"kernel.jsonl").open("w", encoding="utf-8") as log:
            subprocess.run(["sudo", "-n", "journalctl", "-k", "--no-pager", "-o", "json",
                            f"--since=@{result['start_wall_ns']/1e9:.6f}", f"--until=@{result['end_wall_ns']/1e9:.6f}"],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
    with (root / "export.log").open("w", encoding="utf-8") as log:
        # Native scheduling/counters stay in SQLite; typed ftrace fields remain
        # in the original trace instead of being duplicated into another index.
        subprocess.run([processor, "--no-ftrace-raw", "export", "sqlite", "-o", str(root / "cpu.sqlite"), str(root / "cpu.pftrace")],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
        bounds = subprocess.check_output([processor, "-Q", "select start_ts,end_ts from trace_bounds",
                                          str(root / "cpu.pftrace")], text=True, stderr=log)
        result["cpu_bounds_ns"] = [int(value) for value in next(csv.reader(io.StringIO(bounds.splitlines()[1])))]
        if nsys:
            subprocess.run([nsys, "export", "--type=sqlite", f"--output={prefix}.sqlite", f"{prefix}.nsys-rep"],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
    result["complete"] = True
    save(metadata, result)
    return inspect(root, limit=6)


def _read(path: Path) -> closing[sqlite3.Connection]:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return closing(db)


def query(database: Path, sql: str, limit: int = 20) -> dict:
    """Keep the native schema accessible without dumping an entire table."""
    if not 1 <= limit <= 1000:
        raise ValueError("Limit must be between 1 and 1000")
    with _read(database) as db:
        cursor = db.execute(sql)
        if cursor.description is None:
            raise ValueError("Use a query that returns rows")
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchmany(limit + 1)
    return {"source": str(database.resolve()), "sql": sql, "columns": columns,
            "rows": [list(row) for row in rows[:limit]], "truncated": len(rows) > limit,
            "limits": "Read-only native export. Row limit bounds output, not query cost. Units and clock origin follow the native schema."}


def inspect(root: Path, start: float = 0, seconds: float | None = None,
            pid: int | None = None, limit: int = 12) -> dict:
    if not math.isfinite(start) or start < 0 or (seconds is not None and (not math.isfinite(seconds) or seconds <= 0)):
        raise ValueError("Window start must be nonnegative; seconds must be positive and finite")
    if limit < 1:
        raise ValueError("Limit must be positive")
    root = root.resolve()
    metadata = json.loads((root / "result.json").read_text())
    if "cpu_bounds_ns" not in metadata:
        raise ValueError("This read needs paired Perfetto/Nsight exports; use the native viewer for an older trace")
    origin, stop = metadata["cpu_bounds_ns"]
    begin, end = origin + int(start * 1e9), min(stop, origin + int((start + seconds) * 1e9)) if seconds is not None else stop
    if begin >= end:
        raise ValueError("Window is outside the captured trace")
    result = {"purpose": "system_trace", "window_seconds": [(begin-origin)/1e9, (end-origin)/1e9],
              "limits": "Diagnostic run, not unprofiled capacity. Closed intervals only; incomplete boundary tails excluded. Memory samples are not ownership or exact peaks. Sleep states/wakers are evidence, not a lock or driver cause.",
              "raw_files": [str(root / name) for name in ("cpu.pftrace", "cpu.sqlite", "device.nsys-rep", "device.sqlite", "hardware.jsonl", "kernel.jsonl") if (root/name).exists()]}
    with _read(root / "cpu.sqlite") as db:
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
            where c.ts>=? and c.ts<? and t.name in ('mem.rss','mem.swap','MemAvailable','SwapFree','Dirty','Writeback')
                  and (? is null or p.pid=?)
            group by t.id order by max_value desc limit ?
        """, (begin, end, pid, pid, limit))
        result["cpu_warnings"] = rows("select name,severity,value,description from stats where value!=0 and severity!='info'")
        # Align distinct native traces from recorded clocks, never from sampler startup.
        clock = db.execute("select clock_value-ts from clock_snapshot where clock_name='REALTIME' order by ts limit 1").fetchone()
    result["hardware_samples"], result["kernel_warnings"] = {}, None
    result["hardware_limits"] = "GPU load is raw tenths of a percent, sampled every 100 ms; clocks/thermal/OC3/power once per second. Reader CPU excludes writing. No shared-memory ownership or hidden interpolation."
    if clock is not None:
        values, messages = {}, Counter()
        hardware = root / "hardware.jsonl"
        if hardware.exists():
            with hardware.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if not begin <= row["wall_ns"]-clock[0] < end:
                        continue
                    for key, value in {"gpu_load_raw": row.get("gpu_load_raw"),
                                       "sampler_read_thread_cpu_ms": row.get("sampler_read_thread_cpu_ms"),
                                       **row.get("clocks", {}), **row.get("thermal", {}),
                                       "board_power_w": row.get("power", {}).get("board_power_w")}.items():
                        if value is not None:
                            values.setdefault(key, []).append(value)
            result["hardware_samples"] = {key: {"samples": len(v), "mean": round(sum(v)/len(v),3), "min": min(v), "max": max(v)}
                                          for key,v in values.items()}
        kernel = root / "kernel.jsonl"
        if kernel.exists():
            with kernel.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if begin <= int(row["__REALTIME_TIMESTAMP"])*1000-clock[0] < end and int(row.get("PRIORITY", 6)) <= 4:
                        messages[row["MESSAGE"]] += 1
            result["kernel_warnings"] = [{"message": message, "count": count} for message,count in messages.items()]
    result["cuda_calls"] = {}
    if not (root/"device.sqlite").exists():
        result["gpu_limits"] = "Live trace has device load only; CUDA kernels/APIs and GPU contexts need a launched-command trace. Missing GPU details are not zero work."
        return result
    with _read(root / "device.sqlite") as db:
        tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
        result["gpu_warnings"] = [dict(row) for row in db.execute("select text,count(*) as count from DIAGNOSTIC_EVENT where severity>=2 group by text")]
        epoch = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
        if clock is None or epoch is None:
            result["gpu_clock"] = "Missing recorded clock anchor; GPU data is available only in the raw export"
            return result
        gpu_begin, gpu_end = begin + clock[0] - epoch[0], end + clock[0] - epoch[0]
        result["gpu_clock"] = "Aligned from Perfetto REALTIME snapshot and Nsight session UTC; no inferred offset"
        gpu_origin = epoch[0] - clock[0] - origin
        gpu_duration = db.execute("select max(duration) from ANALYSIS_DETAILS").fetchone()[0]
        result["gpu_capture_window_seconds"] = [gpu_origin / 1e9, (gpu_origin + gpu_duration) / 1e9]
        result["gpu_window_limits"] = "GPU sampling has its own capture bounds. CPU tracing also covers Nsight startup/report processing; absent GPU samples outside its bounds are not idle time."
        for table, name_field, owner in (
            ("CUPTI_ACTIVITY_KIND_KERNEL", "shortName", "a.globalPid"),
            ("CUPTI_ACTIVITY_KIND_RUNTIME", "nameId", "(a.globalTid & ~16777215)"),
            ("OSRT_API", "nameId", "(a.globalTid & ~16777215)"),
        ):
            if table in tables:
                result["cuda_calls"][table] = [dict(row) for row in db.execute(f"""
                    select p.pid,s.value as operation,count(*) as overlapping_calls,
                           round(sum(min(a.end,?)-max(a.start,?))/1e6,3) as summed_interval_ms
                    from {table} a join StringIds s on s.id=a.{name_field}
                    left join PROCESSES p on p.globalPid={owner}
                    where a.start<? and a.end>? and (? is null or p.pid=?)
                    group by {owner},a.{name_field} order by summed_interval_ms desc limit ?
                """, (gpu_end, gpu_begin, gpu_end, gpu_begin, pid, pid, limit))]
        result["gpu_limits"] = "Device percentages are not process ownership. CUDA/OSRT sums can overlap; they are not CPU time or GPU utilization. Missing tables mean not captured. Full correlations and allocations stay in the raw export."
    return result
