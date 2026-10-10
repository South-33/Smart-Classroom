from __future__ import annotations

from types import SimpleNamespace

from pipeline.production.jetson_performance import JetsonPerformanceLease


class _OneMonitorTick:
    def __init__(self) -> None:
        self.calls = 0

    def wait(self, _seconds: float) -> bool:
        self.calls += 1
        return self.calls > 1


def test_boosted_profile_releases_lease_on_oc3(monkeypatch) -> None:
    lease = JetsonPerformanceLease(enabled=True, initial_gpu_profile="boosted")
    lease.acquired = True
    lease._boosted = True
    lease._monitor_stop = _OneMonitorTick()  # type: ignore[assignment]
    monkeypatch.setattr(
        lease,
        "_safety_violation",
        lambda: ("oc3", "counter increased"),
    )
    restored: list[bool] = []
    monkeypatch.setattr(
        lease,
        "_restore_all",
        lambda: restored.append(True) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(
        lease,
        "_run_gpu_set",
        lambda _mhz: (_ for _ in ()).throw(
            AssertionError("qualified boosted profile must fail closed on OC3")
        ),
    )

    lease._monitor_safety()

    assert restored == [True]
    assert not lease.acquired
    assert not lease.boosted
    assert lease.oc3_fallback_mhz is None
