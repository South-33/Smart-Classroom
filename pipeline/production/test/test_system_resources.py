from pathlib import Path
from types import SimpleNamespace

from pipeline.production.system_resources import _linux_memory_snapshot, jetson_clock_snapshot


def test_jetson_clock_snapshot_reports_cpu_rate_and_ceiling(tmp_path: Path) -> None:
    for name, current, maximum in (
        ("policy0", 1_420_800, 1_497_600),
        ("policy4", 1_344_000, 1_497_600),
    ):
        policy = tmp_path / name
        policy.mkdir()
        (policy / "scaling_cur_freq").write_text(f"{current}\n", encoding="utf-8")
        (policy / "scaling_max_freq").write_text(f"{maximum}\n", encoding="utf-8")

    snapshot = jetson_clock_snapshot(cpufreq_root=tmp_path)

    assert snapshot["cpu_clock_khz"] == 1_420_800
    assert snapshot["cpu_max_khz"] == 1_497_600


def test_thermal_snapshot_reads_fresh_temperatures_and_all_oc3_counters(tmp_path, monkeypatch):
    from pipeline.production import system_resources

    thermal, hwmon = tmp_path / "thermal", tmp_path / "hwmon"
    for name, kind, value in (("thermal_zone0", "cpu-thermal", "55000"),
                              ("thermal_zone1", "gpu-thermal", "60000"),
                              ("thermal_zone2", "soc-thermal", "42000")):
        zone = thermal / name
        zone.mkdir(parents=True)
        (zone / "type").write_text(kind)
        (zone / "temp").write_text(value)
    for name, value in (("hwmon0", "3"), ("hwmon1", "7"), ("hwmon2", "unreadable")):
        device = hwmon / name
        device.mkdir(parents=True)
        (device / "oc3_event_cnt").write_text(value)
    roots = {"/sys/devices/virtual/thermal": thermal, "/sys/class/hwmon": hwmon}
    monkeypatch.setattr(system_resources, "Path", lambda path: roots[path])

    assert system_resources.jetson_thermal_snapshot() == {
        "cpu_temp_c": 55.0, "gpu_temp_c": 60.0, "oc3_count": 10,
    }
    (thermal / "thermal_zone0" / "temp").write_text("56500")
    (thermal / "thermal_zone1" / "temp").unlink()
    (hwmon / "hwmon0" / "oc3_event_cnt").write_text("4")
    assert system_resources.jetson_thermal_snapshot() == {
        "cpu_temp_c": 56.5, "gpu_temp_c": None, "oc3_count": 11,
    }


def test_linux_memory_snapshot_reads_nested_cuda_allocator_stats_once(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    status = tmp_path / "status"
    meminfo.write_text(
        "MemTotal: 8000000 kB\nMemAvailable: 3000000 kB\n"
        "SwapTotal: 4000000 kB\nSwapFree: 2500000 kB\n",
        encoding="utf-8",
    )
    status.write_text(
        "VmRSS: 1000 kB\nRssAnon: 600 kB\nRssFile: 300 kB\n"
        "RssShmem: 100 kB\nVmSwap: 50 kB\n",
        encoding="utf-8",
    )
    calls = []

    class FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def memory_stats_as_nested_dict():
            calls.append("memory_stats_as_nested_dict")
            return {
                "allocated_bytes": {"all": {"current": 11, "peak": 33}},
                "reserved_bytes": {"all": {"current": 22, "peak": 44}},
            }

    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        SimpleNamespace(cuda=FakeCuda()),
    )

    snapshot = _linux_memory_snapshot(meminfo, status)

    assert calls == ["memory_stats_as_nested_dict"]
    assert snapshot["pytorch_cuda_allocated_bytes"] == 11
    assert snapshot["pytorch_cuda_reserved_bytes"] == 22
    assert snapshot["pytorch_cuda_peak_allocated_bytes"] == 33
    assert snapshot["pytorch_cuda_peak_reserved_bytes"] == 44
