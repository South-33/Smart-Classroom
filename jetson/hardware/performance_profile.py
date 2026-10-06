#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Iterator


GPU_MIN = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/min_freq")
GPU_MAX = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/max_freq")
GPU_AVAILABLE = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/available_frequencies")
GPU_GOVERNOR = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/governor")
EMC_CAP = Path("/sys/kernel/nvpmodel_clk_cap/emc")
EMC_RATE = Path("/sys/kernel/debug/bpmp/debug/clk/emc/rate")
EMC_LOCK = Path("/sys/kernel/debug/bpmp/debug/clk/emc/mrq_rate_locked")
BWMGR_HALT = Path("/sys/kernel/debug/bpmp/debug/bwmgr/bwmgr_halt")
CPUFREQ_ROOT = Path("/sys/devices/system/cpu/cpufreq")
CPU_GOVERNOR = "performance"
DEFAULT_STATE = Path("/run/smartcampus/performance-profile.json")
NVP_MODEL = Path("/usr/sbin/nvpmodel")
NVP_MODEL_ALLOWED_MODES = {0, 1, 2}
EXPERIMENTAL_GPU_FREQUENCIES_MHZ = {612, 714, 816, 918, 1020}
EXPERIMENTAL_GPU_GOVERNORS = {"nvhost_podgov", "tegra_wmark", "simple_ondemand"}
EXPERIMENTAL_CPU_MAX_FREQUENCIES_KHZ = {
    1_344_000,
    1_420_800,
    1_497_600,
    1_574_400,
    1_651_200,
    1_728_000,
}


class JetsonPerformanceProfile:
    def __init__(self, state_path: Path = DEFAULT_STATE) -> None:
        self.state_path = state_path
        self.lock_path = state_path.with_suffix(".lock")

    def activate(self, owner_pid: int) -> dict[str, object]:
        self._require_root()
        self._validate_interfaces()
        with self._locked():
            state = self._load_state()
            if state is None:
                state = {
                    "version": 2,
                    "original": self._snapshot(),
                    "owners": [],
                    "boost_owners": [],
                }
                self._save_state(state)
                try:
                    self._apply_profile(
                        boosted=False,
                        gpu_cap=self._profile_gpu_cap(state),
                        cpu_governor_paths=self._snapshot_cpu_governor_paths(state["original"]),
                    )
                except Exception as exc:
                    self._rollback_transaction(state, exc, phase="activation")
                state["owners"] = [int(owner_pid)]
                state["boost_owners"] = []
                try:
                    self._save_state(state)
                except Exception as exc:
                    self._rollback_transaction(state, exc, phase="activation state commit")
                return self.status(state=state)

            if isinstance(state.get("original"), dict):
                state["original"].setdefault("gpu_max", self._read(GPU_MAX))
            owners = self._live_owners(state)
            # A state file with no live owners is a recoverable profile left by
            # a process that exited without running its cleanup hook. Reapply
            # the saved profile transactionally before claiming it again.
            if not owners:
                state["owners"] = []
                state["boost_owners"] = []
                self._save_state(state)
                try:
                    self._apply_profile(
                        boosted=False,
                        gpu_cap=self._profile_gpu_cap(state),
                        cpu_governor_paths=self._snapshot_cpu_governor_paths(state["original"]),
                    )
                except Exception as exc:
                    self._rollback_transaction(state, exc, phase="stale-profile activation")
            if owner_pid not in owners:
                owners.append(owner_pid)
            state["owners"] = sorted(owners)
            state["boost_owners"] = self._live_boost_owners(state, owners)
            self._save_state(state)
            return self.status(state=state)

    def restore(self, owner_pid: int | None = None, *, all_owners: bool = False) -> dict[str, object]:
        self._require_root()
        with self._locked():
            state = self._load_state()
            if state is None:
                return self.status()
            owners = [] if all_owners else self._live_owners(state)
            if owner_pid is not None and owner_pid in owners:
                owners.remove(owner_pid)
            boost_owners = self._live_boost_owners(state, owners)
            if owner_pid is not None and owner_pid in boost_owners:
                boost_owners.remove(owner_pid)
            if owners:
                next_state = dict(state)
                next_state["owners"] = sorted(owners)
                next_state["boost_owners"] = sorted(boost_owners)
                try:
                    self._apply_profile(
                        boosted=bool(boost_owners),
                        gpu_cap=self._profile_gpu_cap(state),
                        set_cpu_governors=False,
                    )
                    self._save_state(next_state)
                except Exception as exc:
                    self._rollback_active_transaction(state, exc, phase="owner release")
                return self.status(state=next_state)
            try:
                self._restore_snapshot(state["original"])
            except Exception as exc:
                self._preserve_recovery_state(state, "restore_error", exc)
                raise
            self.state_path.unlink(missing_ok=True)
            return self.status()

    def set_boost(self, owner_pid: int, *, enabled: bool) -> dict[str, object]:
        """Select the measured activity clock floor for one active owner."""
        self._require_root()
        self._validate_interfaces()
        with self._locked():
            state = self._load_state()
            if state is None:
                raise RuntimeError("The Jetson performance profile is not active")
            owners = self._live_owners(state)
            if owner_pid not in owners:
                raise RuntimeError(f"PID {owner_pid} does not own the performance profile")
            boost_owners = self._live_boost_owners(state, owners)
            if enabled and owner_pid not in boost_owners:
                boost_owners.append(owner_pid)
            elif not enabled and owner_pid in boost_owners:
                boost_owners.remove(owner_pid)
            next_state = dict(state)
            next_state["owners"] = sorted(owners)
            next_state["boost_owners"] = sorted(boost_owners)
            try:
                self._apply_profile(
                    boosted=bool(boost_owners),
                    gpu_cap=self._profile_gpu_cap(state),
                    set_cpu_governors=False,
                )
                self._save_state(next_state)
            except Exception as exc:
                self._rollback_active_transaction(state, exc, phase="boost transition")
            return self.status(state=next_state)

    def set_experimental_gpu_frequency(self, owner_pid: int, frequency_mhz: int) -> dict[str, object]:
        """Lock one allowlisted GPU step for controlled benchmark experiments."""
        self._require_root()
        self._validate_interfaces()
        frequency_mhz = int(frequency_mhz)
        if frequency_mhz not in EXPERIMENTAL_GPU_FREQUENCIES_MHZ:
            raise ValueError(f"GPU frequency {frequency_mhz} MHz is not allowlisted")
        if frequency_mhz == 1020:
            power = self.query_nvpmodel()
            if int(power.get("mode_id", -1)) != 2:
                raise RuntimeError("1020 MHz GPU testing requires MAXN_SUPER (nvpmodel mode 2)")
        frequency_hz = frequency_mhz * 1_000_000
        available = {
            int(value)
            for value in GPU_AVAILABLE.read_text(encoding="utf-8").split()
            if value.isdigit()
        }
        if frequency_hz not in available:
            raise RuntimeError(f"GPU frequency {frequency_mhz} MHz is unavailable on this Jetson")
        with self._locked():
            state = self._load_state()
            if state is None:
                raise RuntimeError("The Jetson performance profile is not active")
            owners = self._live_owners(state)
            if owner_pid not in owners:
                raise RuntimeError(f"PID {owner_pid} does not own the performance profile")
            self._lock_gpu_frequency(frequency_hz)
            return self.status(state=state)

    def set_experimental_cpu_max(self, owner_pid: int, frequency_khz: int) -> dict[str, object]:
        """Set one allowlisted CPU maximum while preserving lease restoration."""
        self._require_root()
        self._validate_interfaces()
        frequency_khz = int(frequency_khz)
        if frequency_khz not in EXPERIMENTAL_CPU_MAX_FREQUENCIES_KHZ:
            raise ValueError(f"CPU maximum {frequency_khz} kHz is not allowlisted")
        with self._locked():
            state = self._load_state()
            if state is None:
                raise RuntimeError("The Jetson performance profile is not active")
            owners = self._live_owners(state)
            if owner_pid not in owners:
                raise RuntimeError(f"PID {owner_pid} does not own the performance profile")
            paths = self._cpu_max_frequency_paths()
            if not paths:
                raise RuntimeError("CPU frequency policies are unavailable")
            for path in paths:
                available_path = path.parent / "scaling_available_frequencies"
                available = {
                    int(value)
                    for value in available_path.read_text(encoding="utf-8").split()
                    if value.isdigit()
                }
                if frequency_khz not in available:
                    raise RuntimeError(
                        f"CPU maximum {frequency_khz} kHz is unavailable for {path.parent.name}"
                    )
            for path in paths:
                self._write(path, str(frequency_khz))
            return self.status(state=state)

    def set_experimental_gpu_range(
        self,
        owner_pid: int,
        minimum_mhz: int,
        maximum_mhz: int,
        governor: str | None = None,
    ) -> dict[str, object]:
        """Allow the stock GPU devfreq governor to scale inside an allowlisted range."""
        self._require_root()
        self._validate_interfaces()
        minimum_mhz = int(minimum_mhz)
        maximum_mhz = int(maximum_mhz)
        if minimum_mhz not in EXPERIMENTAL_GPU_FREQUENCIES_MHZ:
            raise ValueError(f"GPU minimum {minimum_mhz} MHz is not allowlisted")
        if maximum_mhz not in EXPERIMENTAL_GPU_FREQUENCIES_MHZ:
            raise ValueError(f"GPU maximum {maximum_mhz} MHz is not allowlisted")
        if minimum_mhz > maximum_mhz:
            raise ValueError("GPU minimum cannot exceed maximum")
        if governor is not None and governor not in EXPERIMENTAL_GPU_GOVERNORS:
            raise ValueError(f"GPU governor {governor!r} is not allowlisted")
        minimum_hz = minimum_mhz * 1_000_000
        maximum_hz = maximum_mhz * 1_000_000
        available = {
            int(value)
            for value in GPU_AVAILABLE.read_text(encoding="utf-8").split()
            if value.isdigit()
        }
        missing = [value for value in (minimum_hz, maximum_hz) if value not in available]
        if missing:
            raise RuntimeError(
                "GPU range contains unavailable frequencies: "
                + ", ".join(f"{value // 1_000_000} MHz" for value in missing)
            )
        with self._locked():
            state = self._load_state()
            if state is None:
                raise RuntimeError("The Jetson performance profile is not active")
            owners = self._live_owners(state)
            if owner_pid not in owners:
                raise RuntimeError(f"PID {owner_pid} does not own the performance profile")
            if governor is not None:
                if not GPU_GOVERNOR.exists():
                    raise RuntimeError("GPU governor control is unavailable")
                self._write(GPU_GOVERNOR, governor)
            self._set_gpu_bounds(minimum_hz, maximum_hz)
            return self.status(state=state)

    def status(self, *, state: dict[str, object] | None = None) -> dict[str, object]:
        if state is None:
            state = self._load_state()
        values: dict[str, object] = {}
        for name, path in self._managed_paths().items():
            values[name] = self._read(path) if path.exists() else None
        values["cpu_governors"] = {
            str(path): self._read(path)
            for path in self._cpu_governor_paths()
            if path.exists()
        }
        values["cpu_max_freq_khz"] = {
            str(path): self._read(path)
            for path in self._cpu_max_frequency_paths()
            if path.exists()
        }
        return {
            "active": state is not None,
            "owners": [] if state is None else self._live_owners(state),
            "boosted": bool(state is not None and self._live_boost_owners(state)),
            "boost_owners": [] if state is None else self._live_boost_owners(state),
            "values": values,
        }

    def query_nvpmodel(self) -> dict[str, object]:
        self._require_root()
        if not NVP_MODEL.is_file():
            raise RuntimeError(f"nvpmodel is missing: {NVP_MODEL}")
        completed = subprocess.run(
            [str(NVP_MODEL), "-q"],
            capture_output=True,
            check=False,
            text=True,
            timeout=6.0,
        )
        output = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "nvpmodel query failed: " + (output or f"exit {completed.returncode}")
            )
        return self._parse_nvpmodel_query(output)

    def set_nvpmodel_mode(self, mode_id: int) -> dict[str, object]:
        """Select only the stock Orin Nano Super modes needed for experiments/restore."""
        self._require_root()
        mode_id = int(mode_id)
        if mode_id not in NVP_MODEL_ALLOWED_MODES:
            raise ValueError(
                f"nvpmodel mode {mode_id} is not allowlisted for SmartCampus experiments"
            )
        if self._load_state() is not None:
            raise RuntimeError(
                "release the SmartCampus performance lease before changing nvpmodel mode"
            )
        if not NVP_MODEL.is_file():
            raise RuntimeError(f"nvpmodel is missing: {NVP_MODEL}")
        completed = subprocess.run(
            [str(NVP_MODEL), "-m", str(mode_id)],
            input="NO\n",
            capture_output=True,
            check=False,
            text=True,
            timeout=20.0,
        )
        output = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
        )
        lowered = output.casefold()
        if "reboot required" in lowered or "do you want to reboot" in lowered:
            raise RuntimeError(
                "nvpmodel requested a reboot; refusing an automated benchmark mode switch"
            )
        if completed.returncode != 0:
            raise RuntimeError(
                "nvpmodel mode switch failed: " + (output or f"exit {completed.returncode}")
            )
        snapshot = self.query_nvpmodel()
        if snapshot.get("mode_id") != mode_id:
            raise RuntimeError(
                f"nvpmodel verification failed: expected {mode_id}, got {snapshot.get('mode_id')}"
            )
        snapshot["switch_output"] = output
        return snapshot

    @staticmethod
    def _parse_nvpmodel_query(text: str) -> dict[str, object]:
        mode_id: int | None = None
        label: str | None = None
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            if line.casefold().startswith("nv power mode:"):
                label = line.split(":", 1)[1].strip() or None
        for line in reversed(lines):
            if line.isdigit():
                mode_id = int(line)
                break
        if mode_id is None:
            raise RuntimeError(f"could not parse nvpmodel mode id from: {text.strip()!r}")
        return {"mode_id": mode_id, "label": label, "raw": text.strip()}

    @staticmethod
    def _managed_paths() -> dict[str, Path]:
        return {
            "gpu_min": GPU_MIN,
            "gpu_max": GPU_MAX,
            "gpu_governor": GPU_GOVERNOR,
            "emc_cap": EMC_CAP,
            "emc_rate": EMC_RATE,
            "emc_lock": EMC_LOCK,
            "bwmgr_halt": BWMGR_HALT,
        }

    def _snapshot(self) -> dict[str, object]:
        snapshot = {
            "gpu_min": self._read(GPU_MIN),
            "gpu_max": self._read(GPU_MAX),
            "gpu_governor": self._read(GPU_GOVERNOR) if GPU_GOVERNOR.exists() else None,
            "emc_lock": self._read(EMC_LOCK),
            "cpu_governors": {
                str(path): self._read(path)
                for path in self._cpu_governor_paths()
            },
            "cpu_max_freq_khz": {
                str(path): self._read(path)
                for path in self._cpu_max_frequency_paths()
            },
        }
        if EMC_RATE.exists():
            snapshot["emc_rate"] = self._read(EMC_RATE)
        if BWMGR_HALT.exists():
            snapshot["bwmgr_halt"] = self._read(BWMGR_HALT)
        return snapshot

    def _apply_profile(
        self,
        *,
        boosted: bool = False,
        gpu_cap: int | None = None,
        set_cpu_governors: bool = True,
        cpu_governor_paths: tuple[Path, ...] | None = None,
    ) -> None:
        gpu_max = int(gpu_cap if gpu_cap is not None else self._read(GPU_MAX))
        emc_cap = self._read(EMC_CAP)
        paths: tuple[Path, ...] = ()
        if set_cpu_governors:
            paths = self._cpu_governor_paths() if cpu_governor_paths is None else cpu_governor_paths
            discovered_paths = self._cpu_governor_paths()
            if set(paths) != set(discovered_paths):
                raise RuntimeError(
                    "CPU policy topology changed during performance-profile activation"
                )
            cpu_target = self._cpu_activation_target(paths)
        # Derive the balanced/boosted control points from the active BSP's
        # frequency table. Super and normal Orin Nano flashes expose different
        # legal clocks, so production must not hard-code a flash-specific step.
        floor = (
            self._activity_gpu_floor(gpu_max)
            if boosted
            else self._balanced_gpu_floor(gpu_max)
        )
        self._lock_gpu_frequency(floor)
        self._write(EMC_LOCK, "1")
        if BWMGR_HALT.exists():
            self._write(BWMGR_HALT, "1")
        self._write(EMC_RATE, emc_cap)
        if set_cpu_governors:
            for path in paths:
                self._write(path.parent / "scaling_max_freq", str(cpu_target))
                self._write(path, CPU_GOVERNOR)

    @staticmethod
    def _balanced_gpu_floor(gpu_max: int) -> int:
        if not GPU_AVAILABLE.exists():
            return max(1, gpu_max // 2)
        frequencies = sorted(
            int(value)
            for value in GPU_AVAILABLE.read_text(encoding="utf-8").split()
            if value.isdigit() and 0 < int(value) <= gpu_max
        )
        if not frequencies:
            return max(1, gpu_max // 2)
        target = (gpu_max * 2) // 3
        candidates = [frequency for frequency in frequencies if frequency <= target]
        return candidates[-1] if candidates else frequencies[0]

    @staticmethod
    def _activity_gpu_floor(gpu_max: int) -> int:
        """Return the deterministic boosted control/fallback step below the cap."""
        if not GPU_AVAILABLE.exists():
            return max(1, (gpu_max * 3) // 4)
        frequencies = sorted(
            int(value)
            for value in GPU_AVAILABLE.read_text(encoding="utf-8").split()
            if value.isdigit() and 0 < int(value) < gpu_max
        )
        if not frequencies:
            return max(1, (gpu_max * 3) // 4)
        target = (gpu_max * 8) // 9
        candidates = [frequency for frequency in frequencies if frequency <= target]
        return candidates[-1] if candidates else frequencies[0]

    def _restore_snapshot(self, snapshot: object) -> None:
        if not isinstance(snapshot, dict):
            raise RuntimeError("Invalid saved Jetson performance state")
        errors: list[str] = []

        cpu_max_freq_khz = snapshot.get("cpu_max_freq_khz", {})
        if not isinstance(cpu_max_freq_khz, dict):
            raise RuntimeError("Invalid saved CPU max-frequency snapshot")
        for raw_path, value in reversed(sorted(cpu_max_freq_khz.items())):
            try:
                self._write(Path(str(raw_path)), str(value))
            except Exception as exc:
                errors.append(f"CPU max frequency {raw_path}: {exc}")

        cpu_governors = snapshot.get("cpu_governors", {})
        if not isinstance(cpu_governors, dict):
            raise RuntimeError("Invalid saved CPU governor snapshot")
        for raw_path, value in reversed(sorted(cpu_governors.items())):
            try:
                self._write(Path(str(raw_path)), str(value))
            except Exception as exc:
                errors.append(f"CPU governor {raw_path}: {exc}")

        if "emc_rate" in snapshot:
            try:
                self._write(EMC_RATE, str(snapshot["emc_rate"]))
            except Exception as exc:
                errors.append(f"EMC rate: {exc}")
        if "bwmgr_halt" in snapshot:
            try:
                self._write(BWMGR_HALT, str(snapshot["bwmgr_halt"]))
            except Exception as exc:
                errors.append(f"BWMGR halt: {exc}")
        try:
            self._write(EMC_LOCK, str(snapshot["emc_lock"]))
        except Exception as exc:
            errors.append(f"EMC lock: {exc}")
        original_min = int(snapshot["gpu_min"])
        original_max = int(snapshot.get("gpu_max", self._read(GPU_MAX)))
        try:
            self._set_gpu_bounds(original_min, original_max)
        except Exception as exc:
            errors.append(f"GPU bounds: {exc}")
        original_governor = snapshot.get("gpu_governor")
        if original_governor is not None and GPU_GOVERNOR.exists():
            try:
                self._write(GPU_GOVERNOR, str(original_governor))
            except Exception as exc:
                errors.append(f"GPU governor: {exc}")
        if errors:
            raise RuntimeError("Jetson performance restoration failed: " + "; ".join(errors))

    @staticmethod
    def _cpu_governor_paths() -> tuple[Path, ...]:
        policy_dirs = sorted(
            path for path in CPUFREQ_ROOT.glob("policy*")
            if path.is_dir()
        )
        return tuple(path / "scaling_governor" for path in policy_dirs)

    @classmethod
    def _cpu_max_frequency_paths(cls) -> tuple[Path, ...]:
        return tuple(path.parent / "scaling_max_freq" for path in cls._cpu_governor_paths())

    @classmethod
    def _cpu_activation_target(cls, governor_paths: tuple[Path, ...]) -> int:
        """Return the highest CPU step allowed by every active cpufreq policy.

        JetPack updates can legitimately change the available clock table.  The
        lease must never assume a Super-mode frequency that the currently
        flashed nvpmodel/BSP does not expose.
        """
        if not governor_paths:
            return 0
        targets: list[int] = []
        for governor_path in governor_paths:
            policy = governor_path.parent
            max_path = policy / "scaling_max_freq"
            available_path = policy / "scaling_available_frequencies"
            if not max_path.exists() or not available_path.exists():
                raise RuntimeError(
                    f"CPU frequency controls are missing for {policy}"
                )
            available = {
                int(value)
                for value in available_path.read_text(encoding="utf-8").split()
                if value.isdigit()
            }
            current_max = int(cls._read(max_path))
            eligible = [value for value in available if value <= current_max]
            if not eligible:
                raise RuntimeError(
                    f"No CPU frequency is allowed by the current nvpmodel for {policy}"
                )
            targets.append(max(eligible))
        return min(targets)

    @staticmethod
    def _snapshot_cpu_governor_paths(snapshot: object) -> tuple[Path, ...]:
        if not isinstance(snapshot, dict):
            raise RuntimeError("Invalid saved Jetson performance snapshot")
        values = snapshot.get("cpu_governors", {})
        if not isinstance(values, dict):
            raise RuntimeError("Invalid saved CPU governor snapshot")
        return tuple(Path(str(path)) for path in sorted(values))

    def _rollback_transaction(
        self,
        state: dict[str, object],
        error: Exception,
        *,
        phase: str,
    ) -> None:
        try:
            self._restore_snapshot(state["original"])
        except Exception as rollback_error:
            state["owners"] = []
            state["boost_owners"] = []
            state["recovery_error"] = f"{phase}: {error}; rollback: {rollback_error}"
            self._save_state(state)
            raise RuntimeError(
                f"{phase} failed and rollback also failed; state preserved at {self.state_path}"
            ) from rollback_error
        self.state_path.unlink(missing_ok=True)
        raise error

    def _rollback_active_transaction(
        self,
        state: dict[str, object],
        error: Exception,
        *,
        phase: str,
    ) -> None:
        """Restore the already-active profile after a non-final lease failure."""
        try:
            self._apply_profile(
                boosted=bool(self._live_boost_owners(state)),
                gpu_cap=self._profile_gpu_cap(state),
                set_cpu_governors=False,
            )
        except Exception as rollback_error:
            state["recovery_error"] = f"{phase}: {error}; rollback: {rollback_error}"
            try:
                self._save_state(state)
            except Exception as save_error:
                raise RuntimeError(
                    f"{phase} failed and active-profile recovery state could not be saved: {save_error}"
                ) from rollback_error
            raise RuntimeError(
                f"{phase} failed and active-profile rollback also failed; state preserved at {self.state_path}"
            ) from rollback_error
        raise error

    def _preserve_recovery_state(
        self,
        state: dict[str, object],
        key: str,
        error: Exception,
    ) -> None:
        state["owners"] = []
        state["boost_owners"] = []
        state[key] = str(error)
        try:
            self._save_state(state)
        except Exception as save_error:
            raise RuntimeError(
                f"{key} and preserving recovery state failed: {save_error}"
            ) from error

    def _lock_gpu_frequency(self, frequency: int) -> None:
        self._set_gpu_bounds(frequency, frequency)

    def _set_gpu_bounds(self, minimum: int, maximum: int) -> None:
        if minimum > maximum:
            raise ValueError("GPU minimum cannot exceed maximum")
        current_min = int(self._read(GPU_MIN))
        if maximum < current_min:
            self._write(GPU_MIN, str(minimum))
            self._write(GPU_MAX, str(maximum))
        else:
            self._write(GPU_MAX, str(maximum))
            self._write(GPU_MIN, str(minimum))

    def _profile_gpu_cap(self, state: dict[str, object]) -> int:
        original = state.get("original")
        if isinstance(original, dict) and "gpu_max" in original:
            return int(original["gpu_max"])
        return int(self._read(GPU_MAX))

    def _validate_interfaces(self) -> None:
        missing = [str(path) for path in (GPU_MIN, GPU_MAX, EMC_CAP, EMC_RATE, EMC_LOCK) if not path.exists()]
        if missing:
            raise RuntimeError(f"Required Jetson clock interfaces are missing: {', '.join(missing)}")

    @staticmethod
    def _require_root() -> None:
        if os.geteuid() != 0:
            raise PermissionError("Jetson performance profile must run as root")

    def _load_state(self) -> dict[str, object] | None:
        if not self.state_path.exists():
            return None
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") not in {1, 2}:
            raise RuntimeError(f"Invalid performance state at {self.state_path}")
        return payload

    def _save_state(self, state: dict[str, object]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.state_path.parent,
            prefix=f".{self.state_path.name}.",
            delete=False,
        ) as handle:
            json.dump(state, handle, indent=2, sort_keys=True)
            handle.write("\n")
            temp_path = Path(handle.name)
        temp_path.replace(self.state_path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _live_owners(state: dict[str, object]) -> list[int]:
        owners = state.get("owners", [])
        if not isinstance(owners, list):
            return []
        live: list[int] = []
        for value in owners:
            try:
                pid = int(value)
            except (TypeError, ValueError):
                continue
            if Path(f"/proc/{pid}").exists():
                live.append(pid)
        return live

    @classmethod
    def _live_boost_owners(
        cls,
        state: dict[str, object],
        owners: list[int] | None = None,
    ) -> list[int]:
        live_owners = set(cls._live_owners(state) if owners is None else owners)
        values = state.get("boost_owners", [])
        if not isinstance(values, list):
            return []
        boost_owners: list[int] = []
        for value in values:
            try:
                pid = int(value)
            except (TypeError, ValueError):
                continue
            if pid in live_owners:
                boost_owners.append(pid)
        return boost_owners

    @staticmethod
    def _read(path: Path) -> str:
        return path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _write(path: Path, value: str) -> None:
        path.write_text(f"{value.strip()}\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage the reversible SmartCampus Jetson performance profile.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("activate", "restore", "boost", "balance"):
        command = subparsers.add_parser(action)
        command.add_argument("--owner-pid", type=int)
        if action == "restore":
            command.add_argument("--all", action="store_true", dest="all_owners")
    subparsers.add_parser("status")
    subparsers.add_parser("power-query")
    power_set = subparsers.add_parser("power-set")
    power_set.add_argument("--mode-id", type=int, choices=sorted(NVP_MODEL_ALLOWED_MODES), required=True)
    gpu_set = subparsers.add_parser("gpu-set")
    gpu_set.add_argument("--owner-pid", type=int, required=True)
    gpu_set.add_argument("--mhz", type=int, choices=sorted(EXPERIMENTAL_GPU_FREQUENCIES_MHZ), required=True)
    gpu_range = subparsers.add_parser("gpu-range")
    gpu_range.add_argument("--owner-pid", type=int, required=True)
    gpu_range.add_argument("--min-mhz", type=int, choices=sorted(EXPERIMENTAL_GPU_FREQUENCIES_MHZ), required=True)
    gpu_range.add_argument("--max-mhz", type=int, choices=sorted(EXPERIMENTAL_GPU_FREQUENCIES_MHZ), required=True)
    gpu_range.add_argument("--governor", choices=sorted(EXPERIMENTAL_GPU_GOVERNORS))
    cpu_set = subparsers.add_parser("cpu-set")
    cpu_set.add_argument("--owner-pid", type=int, required=True)
    cpu_set.add_argument(
        "--max-khz",
        type=int,
        choices=sorted(EXPERIMENTAL_CPU_MAX_FREQUENCIES_KHZ),
        required=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = JetsonPerformanceProfile()
    if args.action == "activate":
        if args.owner_pid is None or args.owner_pid <= 1:
            raise SystemExit("activate requires --owner-pid greater than 1")
        result = profile.activate(args.owner_pid)
    elif args.action in {"boost", "balance"}:
        if args.owner_pid is None or args.owner_pid <= 1:
            raise SystemExit(f"{args.action} requires --owner-pid greater than 1")
        result = profile.set_boost(args.owner_pid, enabled=args.action == "boost")
    elif args.action == "restore":
        if not args.all_owners and (args.owner_pid is None or args.owner_pid <= 1):
            raise SystemExit("restore requires --owner-pid greater than 1 or --all")
        result = profile.restore(args.owner_pid, all_owners=args.all_owners)
    elif args.action == "power-query":
        result = profile.query_nvpmodel()
    elif args.action == "power-set":
        result = profile.set_nvpmodel_mode(args.mode_id)
    elif args.action == "gpu-set":
        if args.owner_pid <= 1:
            raise SystemExit("gpu-set requires --owner-pid greater than 1")
        result = profile.set_experimental_gpu_frequency(args.owner_pid, args.mhz)
    elif args.action == "gpu-range":
        if args.owner_pid <= 1:
            raise SystemExit("gpu-range requires --owner-pid greater than 1")
        result = profile.set_experimental_gpu_range(
            args.owner_pid,
            args.min_mhz,
            args.max_mhz,
            governor=args.governor,
        )
    elif args.action == "cpu-set":
        if args.owner_pid <= 1:
            raise SystemExit("cpu-set requires --owner-pid greater than 1")
        result = profile.set_experimental_cpu_max(args.owner_pid, args.max_khz)
    else:
        result = profile.status()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
