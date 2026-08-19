from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

from smartcampus import jetson_performance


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


def test_person_activity_boosts_then_returns_to_balanced_profile(monkeypatch, tmp_path: Path) -> None:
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
        activity_poll_seconds=0.01,
        activity_hold_seconds=0.05,
    )

    assert lease.acquire() is True
    lease.notify_person_activity(True)
    boost_deadline = time.monotonic() + 1.0
    while not lease.boosted and time.monotonic() < boost_deadline:
        time.sleep(0.01)
    assert lease.boosted is True

    balance_deadline = time.monotonic() + 1.0
    while lease.boosted and time.monotonic() < balance_deadline:
        time.sleep(0.01)
    assert lease.boosted is False
    assert lease.release() is True
    assert [call[3] for call in calls] == ["activate", "boost", "balance", "restore"]


def test_benchmark_performance_lease_restores_hold_environment(monkeypatch) -> None:
    calls: list[str] = []

    class FakeLease:
        boosted = True

        def __init__(self, *, enabled: bool) -> None:
            assert enabled is True

        def acquire(self) -> bool:
            calls.append("acquire")
            return True

        def release(self) -> bool:
            calls.append("release")
            return True

    monkeypatch.setattr(jetson_performance, "JetsonPerformanceLease", FakeLease)
    monkeypatch.setattr(jetson_performance, "is_jetson", lambda: True)
    monkeypatch.setenv(jetson_performance.HOLD_ENV, "previous")

    with jetson_performance.benchmark_performance_lease(enabled=True) as (lease, acquired):
        assert acquired is True
        assert lease.boosted is True
        assert jetson_performance.os.environ[jetson_performance.HOLD_ENV] == "1"

    assert jetson_performance.os.environ[jetson_performance.HOLD_ENV] == "previous"
    assert calls == ["acquire", "release"]


def test_jetson_lease_releases_itself_after_new_overcurrent_event(monkeypatch, tmp_path: Path) -> None:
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
    while lease.acquired and time.monotonic() < deadline:
        time.sleep(0.01)

    assert lease.acquired is False
    assert [call[3] for call in calls] == ["activate", "restore"]
