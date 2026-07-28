#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile
from typing import Iterator


GPU_MIN = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/min_freq")
GPU_MAX = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/max_freq")
GPU_AVAILABLE = Path("/sys/devices/platform/17000000.gpu/devfreq_dev/available_frequencies")
EMC_CAP = Path("/sys/kernel/nvpmodel_clk_cap/emc")
EMC_RATE = Path("/sys/kernel/debug/bpmp/debug/clk/emc/rate")
EMC_LOCK = Path("/sys/kernel/debug/bpmp/debug/clk/emc/mrq_rate_locked")
BWMGR_HALT = Path("/sys/kernel/debug/bpmp/debug/bwmgr/bwmgr_halt")
DEFAULT_STATE = Path("/run/smartcampus/performance-profile.json")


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
            elif isinstance(state.get("original"), dict):
                state["original"].setdefault("gpu_max", self._read(GPU_MAX))
            owners = self._live_owners(state)
            if owner_pid not in owners:
                owners.append(owner_pid)
            state["owners"] = sorted(owners)
            state["boost_owners"] = self._live_boost_owners(state, owners)
            self._save_state(state)
            try:
                self._apply_profile(
                    boosted=bool(state["boost_owners"]),
                    gpu_cap=self._profile_gpu_cap(state),
                )
            except Exception:
                if len(owners) == 1:
                    self._restore_snapshot(state["original"])
                    self.state_path.unlink(missing_ok=True)
                raise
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
                state["owners"] = sorted(owners)
                state["boost_owners"] = sorted(boost_owners)
                self._save_state(state)
                self._apply_profile(
                    boosted=bool(boost_owners),
                    gpu_cap=self._profile_gpu_cap(state),
                )
                return self.status(state=state)
            self._restore_snapshot(state["original"])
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
            state["owners"] = sorted(owners)
            state["boost_owners"] = sorted(boost_owners)
            self._save_state(state)
            self._apply_profile(
                boosted=bool(boost_owners),
                gpu_cap=self._profile_gpu_cap(state),
            )
            return self.status(state=state)

    def status(self, *, state: dict[str, object] | None = None) -> dict[str, object]:
        if state is None:
            state = self._load_state()
        values: dict[str, str | None] = {}
        for name, path in self._managed_paths().items():
            values[name] = self._read(path) if path.exists() else None
        return {
            "active": state is not None,
            "owners": [] if state is None else self._live_owners(state),
            "boosted": bool(state is not None and self._live_boost_owners(state)),
            "boost_owners": [] if state is None else self._live_boost_owners(state),
            "values": values,
        }

    @staticmethod
    def _managed_paths() -> dict[str, Path]:
        return {
            "gpu_min": GPU_MIN,
            "gpu_max": GPU_MAX,
            "emc_cap": EMC_CAP,
            "emc_rate": EMC_RATE,
            "emc_lock": EMC_LOCK,
            "bwmgr_halt": BWMGR_HALT,
        }

    def _snapshot(self) -> dict[str, str]:
        snapshot = {
            "gpu_min": self._read(GPU_MIN),
            "gpu_max": self._read(GPU_MAX),
            "emc_lock": self._read(EMC_LOCK),
        }
        if BWMGR_HALT.exists():
            snapshot["bwmgr_halt"] = self._read(BWMGR_HALT)
        return snapshot

    def _apply_profile(self, *, boosted: bool = False, gpu_cap: int | None = None) -> None:
        gpu_max = int(gpu_cap if gpu_cap is not None else self._read(GPU_MAX))
        emc_cap = self._read(EMC_CAP)
        # The pilot's 918 MHz ceiling produced OC3 overcurrent events. Lock both
        # bounds to the selected advertised step so a sustained workload cannot
        # silently climb above the validated 612/816 MHz profiles.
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
        """Return 816 MHz on the 918 MHz pilot cap, never the unsafe ceiling."""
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
        original_min = int(snapshot["gpu_min"])
        original_max = int(snapshot.get("gpu_max", self._read(GPU_MAX)))
        self._set_gpu_bounds(original_min, original_max)
        self._write(EMC_LOCK, str(snapshot["emc_lock"]))
        if "bwmgr_halt" in snapshot and BWMGR_HALT.exists():
            self._write(BWMGR_HALT, str(snapshot["bwmgr_halt"]))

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
    parser = argparse.ArgumentParser(description="Manage the reversible SmartCampus Jetson GPU+EMC profile.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("activate", "restore", "boost", "balance"):
        command = subparsers.add_parser(action)
        command.add_argument("--owner-pid", type=int)
        if action == "restore":
            command.add_argument("--all", action="store_true", dest="all_owners")
    subparsers.add_parser("status")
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
    else:
        result = profile.status()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
