from __future__ import annotations

from types import SimpleNamespace

from pipeline.production.jetson_performance import JetsonPerformanceLease


class _OneMonitorTick:
    def __init__(self) -> None:
        self.calls = 0

    def wait(self, _seconds: float) -> bool:
        self.calls += 1
        return self.calls > 1


def test_boosted_profile_falls_to_balanced_on_oc3(monkeypatch) -> None:
    lease = JetsonPerformanceLease(enabled=True, initial_gpu_profile="boosted")
    lease.acquired = True
    lease._boosted = True
    lease._monitor_stop = _OneMonitorTick()  # type: ignore[assignment]
    monkeypatch.setattr(
        lease,
        "_safety_violation",
        lambda: ("oc3", "counter increased"),
    )
    selected: list[int] = []
    monkeypatch.setattr(
        lease,
        "_read_overcurrent_count",
        lambda: 84,
    )
    monkeypatch.setattr(
        lease,
        "_run_gpu_set",
        lambda mhz: selected.append(mhz) or SimpleNamespace(returncode=0),
    )

    lease._monitor_safety()

    assert selected == [612]
    assert lease.oc3_fallback_mhz == 612
    assert lease._oc3_fallback_active
    assert lease._oc3_balanced_fallback_active
    assert not lease.boosted
    assert lease._overcurrent_baseline == 84


def test_boosted_profile_recovers_from_balanced_after_cooldown(monkeypatch) -> None:
    lease = JetsonPerformanceLease(enabled=True, initial_gpu_profile="boosted")
    lease.acquired = True
    lease._oc3_fallback_active = True
    lease._oc3_balanced_fallback_active = True
    lease._oc3_retry_at = 0.0
    lease._overcurrent_baseline = 84
    monkeypatch.setattr(lease, "_read_overcurrent_count", lambda: 84)
    monkeypatch.setattr(
        "pipeline.production.jetson_performance.jetson_power_snapshot",
        lambda: {"board_power_w": 10.0},
    )
    monkeypatch.setattr(
        "pipeline.production.jetson_performance.jetson_thermal_snapshot",
        lambda: {"cpu_temp_c": 55.0, "gpu_temp_c": 54.0},
    )
    actions: list[str] = []
    monkeypatch.setattr(
        lease,
        "_run",
        lambda action: actions.append(action) or SimpleNamespace(returncode=0),
    )

    lease._recover_gpu_after_oc3()

    assert actions == ["boost"]
    assert lease.boosted
    assert not lease._oc3_fallback_active
    assert not lease._oc3_balanced_fallback_active
    assert lease.oc3_fallback_mhz is None
