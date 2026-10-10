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
