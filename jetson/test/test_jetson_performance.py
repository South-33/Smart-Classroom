from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

import pytest

from pipeline.production import jetson_performance
from jetson.benchmark.process_cpu_probe import process_deltas


def test_process_cpu_probe_ranks_unowned_interval_cpu() -> None:
    before = {
        10: (100, 1000, 10 * 1024 * 1024, "owned"),
        20: (200, 2000, 20 * 1024 * 1024, "system-heavy"),
        30: (300, 3000, 30 * 1024 * 1024, "system-light"),
        40: (400, 4000, 40 * 1024 * 1024, "old-process"),
    }
    after = {
        10: (300, 1000, 11 * 1024 * 1024, "owned"),
        20: (350, 2000, 21 * 1024 * 1024, "system-heavy"),
        30: (350, 3000, 31 * 1024 * 1024, "system-light"),
        40: (900, 9999, 42 * 1024 * 1024, "reused-pid"),
    }

    rows = process_deltas(before, after, 1.0, excluded={10})

    assert [row["pid"] for row in rows] == [20, 30]
    assert rows[0]["cpu_percent_one_core"] == pytest.approx(150 / 100 * 100)
    assert rows[1]["cpu_percent_one_core"] == pytest.approx(50 / 100 * 100)


def test_production_service_uses_qualified_clock_profile() -> None:
    install_script = (
        Path(__file__).resolve().parents[2] / "jetson" / "deploy" / "install_services.sh"
    ).read_text(encoding="utf-8")

    assert "Environment=SMARTCAMPUS_JETSON_GPU_PROFILE=boosted" in install_script
    assert "Environment=SMARTCAMPUS_JETSON_CPU_MAX_KHZ=1728000" in install_script


def test_recorder_service_is_explicitly_headless() -> None:
    install_script = (
        Path(__file__).resolve().parents[2] / "jetson" / "deploy" / "install_services.sh"
    ).read_text(encoding="utf-8")
    recorder_block = install_script.split(
        'cat >"$unit_dir/smartcampus-recorder.service" <<EOF', 1
    )[1].split("\nEOF", 1)[0]

    assert (
        "UnsetEnvironment=DISPLAY XAUTHORITY WAYLAND_DISPLAY QT_QPA_PLATFORM"
        in recorder_block
    )
    assert "CPUSchedulingPolicy=idle" in recorder_block
    assert "IOSchedulingClass=idle" in recorder_block
    assert "Nice=19" in recorder_block


def test_user_services_do_not_claim_undelegated_cpu_or_io_cgroup_controls() -> None:
    install_script = (
        Path(__file__).resolve().parents[2] / "jetson" / "deploy" / "install_services.sh"
    ).read_text(encoding="utf-8")

    assert "CPUQuota=" not in install_script
    assert "CPUWeight=" not in install_script
    assert "IOWeight=" not in install_script
    assert "delegates only the memory and pids cgroup" in install_script
    assert "systemd/user.control" in install_script
    assert "smartcampus-*.service.d" in install_script


def test_terminal_uses_minimal_gdm_session_with_existing_service_owner() -> None:
    repo = Path(__file__).resolve().parents[2]
    session_script = (repo / "jetson" / "deploy" / "configure_terminal_session.sh").read_text(
        encoding="utf-8"
    )
    deploy_script = (repo / "jetson" / "deploy" / "jetson.ps1").read_text(
        encoding="utf-8"
    )

    assert "session_name=smartcampus-terminal" in session_script
    assert "/usr/share/xsessions/${session_name}.desktop" in session_script
    assert "systemctl --user restart smartcampus-terminal.service" in session_script
    assert "systemctl --user stop smartcampus-terminal.service" in session_script
    assert "trap cleanup EXIT" in session_script
    assert "trap 'exit 0' HUP INT TERM" in session_script
    assert '"Set${property}" s "$session_name"' in session_script
    assert "GNOME Shell is still running" in session_script
    assert "configure_terminal_session.sh --activate" in deploy_script


def test_non_jetson_does_not_invoke_helper(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("unused", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: False)
    monkeypatch.setattr(jetson_performance.subprocess, "run", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))

    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.acquire() is False
    assert lease.acquired is False


def test_jetson_lease_uses_noninteractive_sudo_and_releases(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.acquire() is True
    assert lease.acquire() is True
    assert lease.release() is True
    assert lease.release() is False
    assert calls == [
        ["sudo", "-n", str(helper), "activate", "--owner-pid", str(lease.owner_pid)],
        ["sudo", "-n", str(helper), "boost", "--owner-pid", str(lease.owner_pid)],
        ["sudo", "-n", str(helper), "restore", "--owner-pid", str(lease.owner_pid)],
    ]


def test_failed_activation_is_nonfatal(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(
        jetson_performance.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="permission denied"),
    )

    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.acquire() is False
    assert lease.acquired is False


def test_failed_fixed_boost_restores_the_lease(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        action = command[3]
        return SimpleNamespace(
            returncode=1 if action == "boost" else 0,
            stdout="",
            stderr="boost failed" if action == "boost" else "",
        )

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.acquire() is False
    assert lease.acquired is False
    assert [call[3] for call in calls] == ["activate", "boost", "restore"]


def test_activation_restores_if_board_power_is_already_over_limit(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(
        jetson_performance,
        "jetson_power_snapshot",
        lambda: {"board_power_w": 25.5},
    )
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.acquire() is False
    assert lease.acquired is False
    assert [call[3] for call in calls] == ["activate", "boost", "restore"]
    assert calls[-1][-2:] == ["--owner-pid", str(lease.owner_pid)]


def test_runtime_power_limit_releases_active_lease(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    power = {"watts": 10.0}
    monkeypatch.setattr(
        jetson_performance,
        "jetson_power_snapshot",
        lambda: {"board_power_w": power["watts"]},
    )
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        monitor_interval_seconds=0.01,
    )

    assert lease.acquire() is True
    power["watts"] = 25.1
    deadline = time.monotonic() + 1.0
    while lease.acquired and time.monotonic() < deadline:
        time.sleep(0.01)

    assert lease.acquired is False
    assert [call[3] for call in calls] == ["activate", "boost", "restore"]
    assert calls[-1][-2:] == ["--owner-pid", str(lease.owner_pid)]


def test_jetson_clock_lease_is_opt_in(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.delenv(jetson_performance.ENABLE_ENV, raising=False)
    monkeypatch.setattr(
        jetson_performance.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("helper must stay idle")),
    )

    lease = jetson_performance.JetsonPerformanceLease(helper=helper)

    assert lease.acquire() is False
    assert lease.acquired is False


def test_jetson_clock_lease_accepts_environment_opt_in(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setenv(jetson_performance.ENABLE_ENV, "yes")
    monkeypatch.setattr(
        jetson_performance.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    lease = jetson_performance.JetsonPerformanceLease(helper=helper)

    assert lease.acquire() is True
    assert lease.release() is True


def test_gpu_profile_can_be_selected_from_environment(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setenv(jetson_performance.GPU_PROFILE_ENV, "turbo")
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": 10.0})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.initial_gpu_profile == "turbo"
    assert lease.acquire() is True
    assert calls[1][-2:] == ["--mhz", "918"]
    assert lease.release() is True


@pytest.mark.parametrize("frequency_khz", [1_497_600, 1_728_000])
def test_cpu_max_can_be_selected_from_environment(monkeypatch, tmp_path: Path, frequency_khz: int) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setenv(jetson_performance.CPU_MAX_ENV, str(frequency_khz))
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": 10.0})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.cpu_max_khz == frequency_khz
    assert lease.acquire() is True
    assert calls[2] == [
        "sudo", "-n", str(helper), "cpu-set", "--owner-pid", str(lease.owner_pid),
        "--max-khz", str(frequency_khz),
    ]
    assert lease.release() is True


def test_cpu_max_environment_rejects_unsupported_frequency(monkeypatch) -> None:
    monkeypatch.setenv(jetson_performance.CPU_MAX_ENV, "1500000")

    try:
        jetson_performance.JetsonPerformanceLease(enabled=True)
    except ValueError as error:
        assert "supported frequencies" in str(error)
    else:
        raise AssertionError("unsupported CPU maximum should fail during configuration")


def test_default_lease_holds_fixed_boost_until_release(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(helper=helper, enabled=True)

    assert lease.acquire() is True
    assert lease.boosted is True
    assert lease.release() is True
    assert [call[3] for call in calls] == ["activate", "boost", "restore"]


def test_balanced_profile_remains_available_for_controlled_benchmarks(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        initial_gpu_profile="balanced",
    )

    assert lease.acquire() is True
    assert lease.boosted is False
    assert lease.release() is True
    assert [call[3] for call in calls] == ["activate", "restore"]


def test_turbo_profile_uses_explicit_gpu_set(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": 10.0})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        initial_gpu_profile="turbo",
    )

    assert lease.acquire() is True
    assert lease.boosted is True
    assert calls[1] == [
        "sudo", "-n", str(helper), "gpu-set", "--owner-pid", str(lease.owner_pid), "--mhz", "918"
    ]
    assert lease.release() is True


def test_adaptive_profile_uses_816_to_918_governor_range(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": 10.0})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        initial_gpu_profile="adaptive",
    )

    assert lease.acquire() is True
    assert calls[1] == [
        "sudo", "-n", str(helper), "gpu-range",
        "--owner-pid", str(lease.owner_pid), "--min-mhz", "816", "--max-mhz", "918",
    ]
    assert lease.release() is True


def test_adaptive_wmark_profile_selects_governor(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": 10.0})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        initial_gpu_profile="adaptive-wmark",
    )

    assert lease.acquire() is True
    assert calls[1][-2:] == ["--governor", "tegra_wmark"]
    assert lease.release() is True


def test_jetson_lease_falls_back_after_new_overcurrent_event(monkeypatch, tmp_path: Path) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("4\n", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        monitor_interval_seconds=0.01,
        overcurrent_paths=(counter,),
    )

    assert lease.acquire() is True
    counter.write_text("5\n", encoding="utf-8")
    deadline = time.monotonic() + 1.0
    while not lease._oc3_balanced_fallback_active and time.monotonic() < deadline:
        time.sleep(0.01)

    assert lease.acquired is True
    assert lease._oc3_balanced_fallback_active is True
    assert lease.oc3_fallback_mhz == 612
    assert [call[3] for call in calls[:3]] == ["activate", "boost", "gpu-set"]
    assert calls[2][-2:] == ["--mhz", "612"]
    assert lease.release() is True


def test_turbo_lease_steps_918_to_816_to_612_before_restore(
    monkeypatch,
    tmp_path: Path,
) -> None:
    helper = tmp_path / "helper"
    helper.write_text("installed", encoding="utf-8")
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("4\n", encoding="utf-8")
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": 10.0})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {})
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", fake_run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper,
        enabled=True,
        initial_gpu_profile="turbo",
        monitor_interval_seconds=0.01,
        overcurrent_paths=(counter,),
    )

    assert lease.acquire() is True
    counter.write_text("5\n", encoding="utf-8")
    fallback_deadline = time.monotonic() + 1.0
    while not lease._oc3_fallback_active and time.monotonic() < fallback_deadline:
        time.sleep(0.01)

    assert lease.acquired is True
    assert lease._oc3_fallback_active is True
    assert lease.oc3_fallback_mhz == 816
    assert [call[3] for call in calls[:3]] == ["activate", "gpu-set", "boost"]

    counter.write_text("6\n", encoding="utf-8")
    balanced_deadline = time.monotonic() + 1.0
    while not lease._oc3_balanced_fallback_active and time.monotonic() < balanced_deadline:
        time.sleep(0.01)

    assert lease.acquired is True
    assert lease._oc3_balanced_fallback_active is True
    assert lease.oc3_fallback_mhz == 612
    assert calls[-1][3] == "gpu-set"
    assert calls[-1][-2:] == ["--mhz", "612"]

    counter.write_text("7\n", encoding="utf-8")
    restore_deadline = time.monotonic() + 1.0
    while lease.acquired and time.monotonic() < restore_deadline:
        time.sleep(0.01)

    assert lease.acquired is False
    assert lease.oc3_fallback_mhz is None
    assert calls[-1][3] == "restore"
    assert calls[-1][-2:] == ["--owner-pid", str(lease.owner_pid)]


@pytest.mark.parametrize("profile", ["turbo", "adaptive-wmark"])
def test_oc3_recovers_in_steps_with_margin_and_slower_retries(monkeypatch, tmp_path, profile):
    helper = tmp_path / "helper"
    helper.touch()
    counter = tmp_path / "oc3_event_cnt"
    counter.write_text("0")
    now = [0.0]
    power = [10.0]
    calls = []
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setattr(jetson_performance.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(jetson_performance, "jetson_power_snapshot", lambda: {"board_power_w": power[0]})
    monkeypatch.setattr(jetson_performance, "jetson_thermal_snapshot", lambda: {"gpu_temp_c": 60.0})
    monkeypatch.setattr(jetson_performance.JetsonPerformanceLease, "_start_monitor", lambda self: None)

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(jetson_performance.subprocess, "run", run)
    lease = jetson_performance.JetsonPerformanceLease(
        helper=helper, enabled=True, initial_gpu_profile=profile, overcurrent_paths=(counter,),
    )
    assert lease.acquire()
    calls.clear()
    # First event reduces clocks. Near-limit power postpones recovery. Further
    # events reduce another step and extend the next quiet period to 120 seconds.
    samples = iter([
        (0, 1, 10, 816), (29, 1, 10, 816), (30, 1, 24, 816),
        (59, 1, 10, 816), (60, 1, 10, None),
        (61, 2, 10, 816), (62, 3, 10, 612),
        (181, 3, 10, 612), (182, 3, 10, 816),
        (301, 3, 10, 816), (302, 3, 10, None),
    ])
    expected = [None]

    def tick(_interval):
        assert lease.oc3_fallback_mhz == expected[0]
        sample = next(samples, None)
        if sample is None:
            return True
        now[0], count, power[0], expected[0] = sample
        counter.write_text(str(count))
        return False

    monkeypatch.setattr(lease._monitor_stop, "wait", tick)
    lease._monitor_safety()
    assert [call[3] for call in calls] == [
        "boost", "gpu-set" if profile == "turbo" else "gpu-range",
        "boost", "gpu-set", "boost",
        "gpu-set" if profile == "turbo" else "gpu-range",
    ]
    assert lease.acquired
    assert lease.release()
