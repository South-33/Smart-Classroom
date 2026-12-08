"""Behavior tests for SoC pressure probes, Bubble Lab, frame budgets, and queries."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import time

import pytest

from jetson.benchmark import diagnostics, probes, process_cpu_probe, report


def test_cgroup_pressure_and_vmstat_stall_parsers(tmp_path: Path) -> None:
    cg = tmp_path / "user.slice" / "engine.service"
    cg.mkdir(parents=True)
    (cg / "memory.events").write_text("low 0\nhigh 12\nmax 3\noom 0\noom_kill 0\n", encoding="utf-8")
    (cg / "cpu.stat").write_text("usage_usec 5000\nnr_throttled 4\nthrottled_usec 2500\n", encoding="utf-8")

    pressure = process_cpu_probe.cgroup_pressure_sample("/user.slice/engine.service", cgroup_root=tmp_path)
    assert pressure == {
        "memory_low": 0,
        "memory_high": 12,
        "memory_max": 3,
        "memory_oom": 0,
        "memory_oom_kill": 0,
        "cpu_nr_throttled": 4,
        "cpu_throttled_usec": 2500,
    }

    vmstat = tmp_path / "vmstat"
    vmstat.write_text(
        "allocstall_dma 1\nallocstall_dma32 0\nallocstall_normal 10\n"
        "allocstall_movable 5\npgscan_direct 200\npgsteal_direct 190\n"
        "pgmajfault 7\ncompact_stall 3\nirrelevant 99\n",
        encoding="utf-8",
    )
    snap = process_cpu_probe.vmstat_stall_snapshot(vmstat)
    assert snap["allocstall"] == 16
    assert snap["pgscan_direct"] == 200
    assert snap["compact_stall"] == 3
    assert "irrelevant" not in snap


def test_emc_sampler_reads_direct_files_and_handles_missing(tmp_path: Path) -> None:
    mc = tmp_path / "mc_all"
    rate = tmp_path / "rate"
    mc.write_text("639800\n", encoding="utf-8")
    rate.write_text("3199000000\n", encoding="utf-8")
    with process_cpu_probe.EmcSampler(activity_path=mc, rate_path=rate) as sampler:
        sample = sampler.read()
        assert sample == {"emc_percent": 20.0, "emc_clock_hz": 3199000000}
    with process_cpu_probe.EmcSampler(activity_path=tmp_path / "missing", rate_path=rate) as missing:
        assert missing.read() is None


def test_probe_parsing_validation_and_execution() -> None:
    assert probes.parse_ablation_list("recording, pad ,recording") == ["pad", "recording"]
    with pytest.raises(ValueError, match="Unknown --disable"):
        probes.parse_ablation_list("unknown_subsystem")

    parsed = probes.validate_probes(
        [
            "gpu:duration_ms=3.5,period_ms=33.3,phases=busy+overload",
            "gpu:duration_ms=4 period_ms=33.3",  # PowerShell unquoted comma-split form
            "cpu:threads=1,duty_percent=30,period_ms=10",
            "emc:buffer_mb=8,duty_percent=40,period_ms=10",
            "ram:mb=16",
            '{"kind": "delay", "stage": "tracking_cpu", "delay_ms": 5}',
        ],
        valid_phases={"busy", "overload"},
    )
    assert parsed[0] == {"kind": "gpu", "phases": ["busy", "overload"], "duration_ms": 3.5, "period_ms": 33.3}
    assert parsed[1] == {"kind": "gpu", "duration_ms": 4.0, "period_ms": 33.3}
    assert parsed[5] == {"kind": "delay", "stage": "tracking_cpu", "delay_ms": 5.0}

    with pytest.raises(ValueError, match="period_ms"):
        probes.validate_probes(["gpu:duration_ms=50,period_ms=10"])
    with pytest.raises(ValueError, match="unknown phase"):
        probes.validate_probes(["cpu:phases=nonexistent"], valid_phases={"busy"})

    # Live execution test for cpu, emc, ram, and Coz-style delay probes (gated by phase).
    active_phase = {"name": "warmup"}
    live_specs = probes.validate_probes([
        "cpu:threads=1,duty_percent=30,period_ms=10",
        "emc:buffer_mb=8,duty_percent=30,period_ms=10",
        "ram:mb=16",
        "delay:stage=tracking_cpu,delay_ms=5",
    ])
    with probes.ProbeController(live_specs, lambda: active_phase["name"]) as controller:
        # During warmup, delay must be a no-op.
        t0 = time.perf_counter()
        controller.maybe_delay_stage("tracking_cpu")
        assert (time.perf_counter() - t0) < 0.004

        active_phase["name"] = "busy"
        t1 = time.perf_counter()
        controller.maybe_delay_stage("tracking_cpu")
        assert (time.perf_counter() - t1) >= 0.0045
        time.sleep(0.08)

    summary = controller.summary()
    by_kind = {row["kind"]: row for row in summary}
    assert by_kind["cpu"]["bursts"] >= 1
    assert by_kind["emc"]["bursts"] >= 1
    assert by_kind["emc"]["achieved_dram_gb_s"] > 0
    assert by_kind["ram"]["bursts"] >= 1
    assert by_kind["delay"]["bursts"] == 1


def test_frame_budget_anomalies_and_gzipped_query(tmp_path: Path) -> None:
    origin = 1_000_000_000
    resources = [
        {"wall_ns": origin + i * 100_000_000, "phase": "overload", "cpu_percent": 72.0, "gpu_percent": 85.0,
         "memory": {"memory_used_bytes": 4 * 1024**3, "memory_total_bytes": 8 * 1024**3},
         "oc3_count": 0 if i < 2 else 1}
        for i in range(4)
    ]
    status = [
        {"wall_ns": origin, "phase": "overload", "emc_percent": 65.0,
         "vmstat_stalls": {"allocstall": 10, "pgscan_direct": 100, "pgsteal_direct": 90, "pgmajfault": 5, "compact_stall": 1},
         "process_cpu": [{"role": "engine", "cpu_percent_one_core": 140.0}],
         "service_cgroups": [{"service": "recorder", "unit": "r.service", "cpu_percent_one_core": 25.0, "memory_mib": 300.0,
                              "pressure": {"memory_high": 0, "memory_max": 0, "cpu_throttled_usec": 0}}]},
        {"wall_ns": origin + 300_000_000, "phase": "overload", "emc_percent": 88.0,
         "vmstat_stalls": {"allocstall": 12, "pgscan_direct": 140, "pgsteal_direct": 120, "pgmajfault": 6, "compact_stall": 2},
         "process_cpu": [{"role": "engine", "cpu_percent_one_core": 150.0}],
         "service_cgroups": [{"service": "recorder", "unit": "r.service", "cpu_percent_one_core": 28.0, "memory_mib": 310.0,
                              "pressure": {"memory_high": 5, "memory_max": 0, "cpu_throttled_usec": 4000}}]},
    ]
    stages = [
        {"stage": "model_batch", "phase": "overload",
         "start": {"wall_ns": origin + 50_000_000, "thread_cpu_ns": 10_000_000},
         "end": {"wall_ns": origin + 95_000_000, "thread_cpu_ns": 25_000_000}, "count": 2},
        {"stage": "detector", "phase": "overload",
         "start": {"wall_ns": origin + 52_000_000, "thread_cpu_ns": 11_000_000},
         "end": {"wall_ns": origin + 64_000_000, "thread_cpu_ns": 14_000_000}, "count": 2},
        {"stage": "python_gc", "phase": "overload",
         "start": {"wall_ns": origin + 120_000_000, "thread_cpu_ns": 30_000_000},
         "end": {"wall_ns": origin + 148_000_000, "thread_cpu_ns": 58_000_000}, "count": 1, "collected": 42},
    ]
    for name, payload in (("resources.jsonl.gz", resources), ("status.jsonl.gz", status), ("stages.jsonl.gz", stages)):
        with gzip.open(tmp_path / name, "wt", encoding="utf-8") as fh:
            for row in payload:
                fh.write(json.dumps(row) + "\n")

    # Verify cgroup pressure deltas in report.service_cgroup_summary
    cg_summary = report.service_cgroup_summary(status)
    assert cg_summary[0]["pressure_deltas"]["memory_high_events"] == 5
    assert cg_summary[0]["pressure_deltas"]["cpu_throttled_ms"] == 4.0

    # Verify vmstat delta & frame budget hint
    delta = diagnostics.vmstat_stall_delta(status)
    assert delta == {"allocstall": 2, "pgscan_direct": 40, "pgsteal_direct": 30, "pgmajfault": 1, "compact_stall": 1}
    budget = diagnostics.frame_budget_summary(
        {"model_batch": {"wall_ms": {"p50": 45.0, "p95": 45.0, "p99": 45.0},
                         "thread_cpu_ms": {"p50": 15.0}, "off_cpu_ms": {"p50": 30.0}}},
        [stages[0]],
        vmstat_delta=delta,
        oc3_delta=0,
        emc_p95=88.0,
    )
    assert budget["over_budget_batches"] == 1
    assert budget["bottleneck_hint"] == "memory_reclaim"

    # Verify query_run works directly over gzipped telemetry in all 3 modes
    anoms = diagnostics.query_run(tmp_path, mode="anomalies", phase="overload", limit=5)
    kinds = [row["kind"] for row in anoms["anomalies_by_phase"]["overload"]]
    assert kinds == ["oc3_overcurrent", "python_gc_pause", "over_budget_batch"]
    batch_anom = anoms["anomalies_by_phase"]["overload"][2]
    assert batch_anom["concurrent_stages"][0]["stage"] == "detector"
    assert batch_anom["device"]["emc_percent"] == 65.0

    win = diagnostics.query_run(tmp_path, mode="window", start_s=0.04, seconds=0.06, limit=10)
    assert [ev["stage"] for ev in win["events"]] == ["model_batch", "detector"]

    st = diagnostics.query_run(tmp_path, mode="stage", stage="detector", limit=5)
    assert st["total_samples"] == 1 and st["slowest"][0]["wall_ms"] == 12.0
