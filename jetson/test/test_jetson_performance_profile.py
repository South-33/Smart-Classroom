from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


if importlib.util.find_spec("fcntl") is None:
    fcntl_stub = ModuleType("fcntl")
    fcntl_stub.LOCK_EX = 1  # type: ignore[attr-defined]
    fcntl_stub.LOCK_UN = 2  # type: ignore[attr-defined]
    fcntl_stub.flock = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
    sys.modules["fcntl"] = fcntl_stub


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "jetson" / "hardware" / "performance_profile.py"
SPEC = importlib.util.spec_from_file_location("smartcampus_jetson_performance_profile", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PROFILE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROFILE
SPEC.loader.exec_module(PROFILE)


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cpu_root = tmp_path / "cpufreq"
    policy0 = cpu_root / "policy0"
    policy4 = cpu_root / "policy4"
    policy0.mkdir(parents=True)
    policy4.mkdir(parents=True)
    (policy0 / "scaling_governor").write_text("schedutil\n", encoding="utf-8")
    (policy4 / "scaling_governor").write_text("ondemand\n", encoding="utf-8")
    for policy in (policy0, policy4):
        (policy / "scaling_max_freq").write_text("1344000\n", encoding="utf-8")
        (policy / "scaling_available_frequencies").write_text(
            "729600 960000 1344000 1420800 1497600 1574400 1651200 1728000\n",
            encoding="utf-8",
        )

    gpu_root = tmp_path / "gpu"
    gpu_root.mkdir()
    (gpu_root / "min_freq").write_text("306000000\n", encoding="utf-8")
    (gpu_root / "max_freq").write_text("918000000\n", encoding="utf-8")
    (gpu_root / "available_frequencies").write_text(
        "306000000 612000000 816000000 918000000\n",
        encoding="utf-8",
    )
    (gpu_root / "governor").write_text("nvhost_podgov\n", encoding="utf-8")
    emc_root = tmp_path / "emc"
    emc_root.mkdir()
    emc_cap = emc_root / "cap"
    emc_rate = emc_root / "rate"
    emc_lock = emc_root / "lock"
    bwmgr_halt = emc_root / "halt"
    emc_cap.write_text("3199000000\n", encoding="utf-8")
    emc_rate.write_text("2133000000\n", encoding="utf-8")
    emc_lock.write_text("0\n", encoding="utf-8")
    bwmgr_halt.write_text("0\n", encoding="utf-8")

    monkeypatch.setattr(PROFILE, "GPU_MIN", gpu_root / "min_freq")
    monkeypatch.setattr(PROFILE, "GPU_MAX", gpu_root / "max_freq")
    monkeypatch.setattr(PROFILE, "GPU_AVAILABLE", gpu_root / "available_frequencies")
    monkeypatch.setattr(PROFILE, "GPU_GOVERNOR", gpu_root / "governor")
    monkeypatch.setattr(PROFILE, "EMC_CAP", emc_cap)
    monkeypatch.setattr(PROFILE, "EMC_RATE", emc_rate)
    monkeypatch.setattr(PROFILE, "EMC_LOCK", emc_lock)
    monkeypatch.setattr(PROFILE, "BWMGR_HALT", bwmgr_halt)
    monkeypatch.setattr(PROFILE, "CPUFREQ_ROOT", cpu_root)
    monkeypatch.setattr(
        PROFILE.JetsonPerformanceProfile,
        "_require_root",
        staticmethod(lambda: None),
    )
    monkeypatch.setattr(
        PROFILE.JetsonPerformanceProfile,
        "_live_owners",
        staticmethod(lambda state: [int(value) for value in state.get("owners", [])]),
    )
    return PROFILE.JetsonPerformanceProfile(tmp_path / "performance-profile.json")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def test_parse_nvpmodel_query_extracts_label_and_mode() -> None:
    parsed = PROFILE.JetsonPerformanceProfile._parse_nvpmodel_query(
        "NV Power Mode: MODE_25W\n1\n"
    )

    assert parsed["label"] == "MODE_25W"
    assert parsed["mode_id"] == 1


def test_activation_and_final_restore_are_exact(profile) -> None:
    profile.activate(101)

    assert _read(PROFILE.GPU_MIN) == "612000000"
    assert _read(PROFILE.GPU_MAX) == "612000000"
    assert _read(PROFILE.EMC_RATE) == "3199000000"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor") == "performance"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_governor") == "performance"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_max_freq") == "1344000"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_max_freq") == "1344000"

    profile.set_boost(101, enabled=True)
    assert _read(PROFILE.GPU_MIN) == "816000000"
    assert _read(PROFILE.GPU_MAX) == "816000000"

    profile.restore(101)

    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"
    assert _read(PROFILE.EMC_RATE) == "2133000000"
    assert _read(PROFILE.EMC_LOCK) == "0"
    assert _read(PROFILE.BWMGR_HALT) == "0"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor") == "schedutil"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_governor") == "ondemand"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_max_freq") == "1344000"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_max_freq") == "1344000"
    assert not profile.state_path.exists()


def test_restore_one_owner_preserves_another_active_owner(profile) -> None:
    profile.activate(101)
    profile.activate(202)
    profile.set_boost(202, enabled=True)

    profile.restore(101)

    status = profile.status()
    assert status["owners"] == [202]
    assert status["boost_owners"] == [202]
    assert _read(PROFILE.GPU_MIN) == "816000000"
    assert _read(PROFILE.GPU_MAX) == "816000000"
    assert _read(PROFILE.EMC_RATE) == "3199000000"
    assert _read(PROFILE.EMC_LOCK) == "1"

    profile.restore(202)
    assert not profile.state_path.exists()
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"


def test_maxn_super_ceiling_still_selects_816_mhz_boost(profile) -> None:
    PROFILE.GPU_MAX.write_text("1020000000\n", encoding="utf-8")
    PROFILE.GPU_AVAILABLE.write_text(
        "306000000 612000000 816000000 918000000 1020000000\n",
        encoding="utf-8",
    )

    profile.activate(101)
    assert _read(PROFILE.GPU_MIN) == "612000000"
    assert _read(PROFILE.GPU_MAX) == "612000000"

    profile.set_boost(101, enabled=True)
    assert _read(PROFILE.GPU_MIN) == "816000000"
    assert _read(PROFILE.GPU_MAX) == "816000000"

    profile.restore(101)
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "1020000000"


def test_experimental_gpu_frequency_requires_owner_and_allowlisted_step(profile) -> None:
    profile.activate(101)

    with pytest.raises(RuntimeError, match="does not own"):
        profile.set_experimental_gpu_frequency(202, 918)
    with pytest.raises(ValueError, match="not allowlisted"):
        profile.set_experimental_gpu_frequency(101, 1111)

    profile.set_experimental_gpu_frequency(101, 918)
    assert _read(PROFILE.GPU_MIN) == "918000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"


def test_1020_gpu_frequency_requires_maxn_super(profile, monkeypatch) -> None:
    PROFILE.GPU_AVAILABLE.write_text(
        "306000000 612000000 816000000 918000000 1020000000\n",
        encoding="utf-8",
    )
    profile.activate(101)
    monkeypatch.setattr(profile, "query_nvpmodel", lambda: {"mode_id": 1})
    with pytest.raises(RuntimeError, match="requires MAXN_SUPER"):
        profile.set_experimental_gpu_frequency(101, 1020)

    monkeypatch.setattr(profile, "query_nvpmodel", lambda: {"mode_id": 2})
    profile.set_experimental_gpu_frequency(101, 1020)
    assert _read(PROFILE.GPU_MIN) == "1020000000"
    assert _read(PROFILE.GPU_MAX) == "1020000000"


def test_experimental_gpu_range_leaves_devfreq_room_between_816_and_918(profile) -> None:
    profile.activate(101)

    profile.set_experimental_gpu_range(101, 816, 918)

    assert _read(PROFILE.GPU_MIN) == "816000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"

    profile.restore(101)
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"


def test_experimental_cpu_max_is_reversible(profile) -> None:
    profile.activate(101)

    profile.set_experimental_cpu_max(101, 1_651_200)
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_max_freq") == "1651200"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_max_freq") == "1651200"

    profile.restore(101)
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_max_freq") == "1344000"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_max_freq") == "1344000"


def test_experimental_gpu_range_can_swap_and_restore_governor(profile) -> None:
    profile.activate(101)

    profile.set_experimental_gpu_range(101, 816, 918, governor="tegra_wmark")

    assert _read(PROFILE.GPU_GOVERNOR) == "tegra_wmark"
    profile.restore(101)
    assert _read(PROFILE.GPU_GOVERNOR) == "nvhost_podgov"
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"


def test_activation_uses_highest_frequency_allowed_by_current_nvpmodel(profile) -> None:
    for policy_name in ("policy0", "policy4"):
        (PROFILE.CPUFREQ_ROOT / policy_name / "scaling_available_frequencies").write_text(
            "729600 960000 1344000\n",
            encoding="utf-8",
        )

    profile.activate(101)
    assert profile.state_path.exists()
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_max_freq") == "1344000"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_max_freq") == "1344000"

    profile.restore(101)
    assert not profile.state_path.exists()


def test_power_mode_switch_refuses_an_active_clock_lease(profile) -> None:
    profile.activate(101)

    with pytest.raises(RuntimeError, match="release the SmartCampus performance lease"):
        profile.set_nvpmodel_mode(2)


def test_power_mode_switch_refuses_reboot_prompt(
    profile, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nvpmodel = tmp_path / "nvpmodel"
    nvpmodel.write_text("stub", encoding="utf-8")
    monkeypatch.setattr(PROFILE, "NVP_MODEL", nvpmodel)
    monkeypatch.setattr(
        PROFILE.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="NVPM WARN: Reboot required for changing to this power mode\n",
            stderr="",
        ),
    )

    with pytest.raises(RuntimeError, match="refusing an automated benchmark mode switch"):
        profile.set_nvpmodel_mode(2)


def test_multiple_owners_restore_only_on_final_release(profile) -> None:
    profile.activate(101)
    profile.activate(202)

    profile.restore(101)

    assert profile.state_path.exists()
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor") == "performance"
    assert _read(PROFILE.GPU_MIN) == "612000000"

    profile.restore(202)

    assert not profile.state_path.exists()
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor") == "schedutil"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_governor") == "ondemand"


def test_partial_cpu_write_rolls_back_the_entire_activation(profile, monkeypatch: pytest.MonkeyPatch) -> None:
    original_write = PROFILE.JetsonPerformanceProfile._write
    failing_path = PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_governor"

    def flaky_write(path: Path, value: str) -> None:
        original_write(path, value)
        if path == failing_path and value == "performance":
            raise OSError("injected CPU governor failure")

    monkeypatch.setattr(PROFILE.JetsonPerformanceProfile, "_write", staticmethod(flaky_write))

    with pytest.raises(OSError, match="injected CPU governor failure"):
        profile.activate(101)

    assert not profile.state_path.exists()
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"
    assert _read(PROFILE.EMC_RATE) == "2133000000"
    assert _read(PROFILE.EMC_LOCK) == "0"
    assert _read(PROFILE.BWMGR_HALT) == "0"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor") == "schedutil"
    assert _read(failing_path) == "ondemand"


def test_cpu_policy_topology_change_rolls_back_activation(profile, monkeypatch: pytest.MonkeyPatch) -> None:
    original_paths = PROFILE.JetsonPerformanceProfile._cpu_governor_paths
    calls = 0

    def changed_paths() -> tuple[Path, ...]:
        nonlocal calls
        calls += 1
        paths = original_paths()
        return paths if calls == 1 else paths[:1]

    monkeypatch.setattr(
        PROFILE.JetsonPerformanceProfile,
        "_cpu_governor_paths",
        staticmethod(changed_paths),
    )

    with pytest.raises(RuntimeError, match="CPU policy topology changed"):
        profile.activate(101)

    assert not profile.state_path.exists()
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.GPU_MAX) == "918000000"
    assert _read(PROFILE.EMC_RATE) == "2133000000"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor") == "schedutil"
    assert _read(PROFILE.CPUFREQ_ROOT / "policy4" / "scaling_governor") == "ondemand"


def test_nonfinal_transition_failure_restores_the_previous_active_profile(profile, monkeypatch: pytest.MonkeyPatch) -> None:
    profile.activate(101)
    profile.activate(202)
    profile.set_boost(101, enabled=True)

    original_apply = PROFILE.JetsonPerformanceProfile._apply_profile

    def flaky_apply(self, **kwargs) -> None:
        original_apply(self, **kwargs)
        if kwargs.get("set_cpu_governors", True) is False and not kwargs["boosted"]:
            raise OSError("injected active-profile transition failure")

    monkeypatch.setattr(PROFILE.JetsonPerformanceProfile, "_apply_profile", flaky_apply)

    with pytest.raises(OSError, match="injected active-profile transition failure"):
        profile.restore(101)

    saved = profile._load_state()
    assert saved is not None
    assert saved["owners"] == [101, 202]
    assert saved["boost_owners"] == [101]
    assert _read(PROFILE.GPU_MIN) == "816000000"
    assert _read(PROFILE.GPU_MAX) == "816000000"


def test_no_cpu_policy_is_a_successful_noop(profile, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_root = profile.state_path.parent / "empty-cpufreq"
    empty_root.mkdir()
    monkeypatch.setattr(PROFILE, "CPUFREQ_ROOT", empty_root)

    profile.activate(101)
    status = profile.status()

    assert status["values"]["cpu_governors"] == {}
    profile.restore(101)
    assert _read(PROFILE.GPU_MIN) == "306000000"
    assert _read(PROFILE.EMC_RATE) == "2133000000"


def test_restore_failure_preserves_recovery_state(profile, monkeypatch: pytest.MonkeyPatch) -> None:
    profile.activate(101)
    original_write = PROFILE.JetsonPerformanceProfile._write
    failing_path = PROFILE.CPUFREQ_ROOT / "policy0" / "scaling_governor"

    def flaky_write(path: Path, value: str) -> None:
        if path == failing_path and value == "schedutil":
            raise OSError("injected restore failure")
        original_write(path, value)

    monkeypatch.setattr(PROFILE.JetsonPerformanceProfile, "_write", staticmethod(flaky_write))

    with pytest.raises(RuntimeError, match="restoration failed"):
        profile.restore(101)

    assert profile.state_path.exists()
    saved = profile._load_state()
    assert saved is not None
    assert "restore_error" in saved

    monkeypatch.setattr(PROFILE.JetsonPerformanceProfile, "_write", staticmethod(original_write))
    profile.restore(all_owners=True)
    assert not profile.state_path.exists()
    assert _read(failing_path) == "schedutil"
