from pathlib import Path

from pipeline.production.system_resources import jetson_clock_snapshot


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
