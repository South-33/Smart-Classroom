from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


# The probe itself runs on Linux, but benchmark unit tests import its reusable
# cgroup helpers on Windows. Keep import side effects portable; Linux replaces
# these fallbacks with the real kernel values.
CLOCK_TICKS = os.sysconf(os.sysconf_names["SC_CLK_TCK"]) if hasattr(os, "sysconf") else 100
PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
SERVICE_UNITS = {
    "telemetry": "smartcampus-telemetry.service",
    "engine": "smartcampus-engine.service",
    "recorder": "smartcampus-recorder.service",
    "remote": "smartcampus-remote.service",
    "media": "smartcampus-media.service",
    "shared": "smartcampus-shared.service",
    "terminal": "smartcampus-terminal.service",
}


def unit_pid(unit: str) -> int:
    output = subprocess.check_output(
        ["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"],
        text=True,
    ).strip()
    return int(output or 0)


def unit_control_group(unit: str, *, manager_command: list[str] | None = None) -> str | None:
    result = subprocess.run(
        [*(manager_command or ["systemctl", "--user"]), "show", unit, "-p", "ControlGroup", "--value"],
        check=False,
        capture_output=True,
        text=True,
    )
    output = result.stdout.strip()
    return output or None


def cgroup_sample(control_group: str) -> tuple[int, int | None] | None:
    root = Path("/sys/fs/cgroup") / control_group.lstrip("/")
    try:
        cpu_stat = {}
        for line in (root / "cpu.stat").read_text().splitlines():
            key, value = line.split(None, 1)
            cpu_stat[key] = int(value)
        memory_bytes = int((root / "memory.current").read_text().strip())
        return int(cpu_stat["usage_usec"]), memory_bytes
    except (OSError, ValueError, KeyError):
        return None


def cgroup_pressure_sample(
    control_group: str,
    *,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> dict[str, int] | None:
    """Read cgroup v2 memory pressure events and CPU throttle counters."""
    root = cgroup_root / control_group.lstrip("/")
    result: dict[str, int] = {}
    try:
        events_path = root / "memory.events"
        if events_path.is_file():
            for line in events_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] in {"low", "high", "max", "oom", "oom_kill"}:
                    result[f"memory_{parts[0]}"] = int(parts[1])
        cpu_path = root / "cpu.stat"
        if cpu_path.is_file():
            for line in cpu_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] in {"nr_throttled", "throttled_usec"}:
                    result[f"cpu_{parts[0]}"] = int(parts[1])
    except (OSError, ValueError):
        return None
    return result or None


VMSTAT_STALL_KEYS = (
    "allocstall_dma",
    "allocstall_dma32",
    "allocstall_normal",
    "allocstall_movable",
    "pgscan_direct",
    "pgsteal_direct",
    "pgmajfault",
    "compact_stall",
)


def vmstat_stall_snapshot(path: Path = Path("/proc/vmstat")) -> dict[str, int]:
    """Read kernel memory reclaim, compaction, and major-fault counters."""
    wanted = set(VMSTAT_STALL_KEYS)
    counts: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in wanted:
                counts[parts[0]] = int(parts[1])
    except (OSError, ValueError):
        return {}
    if not counts:
        return {}
    counts["allocstall"] = sum(
        counts.get(key, 0)
        for key in ("allocstall_dma", "allocstall_dma32", "allocstall_normal", "allocstall_movable")
    )
    return counts


_EMC_ACTIVITY_PATH = Path("/sys/kernel/debug/cactmon/mc_all")
_EMC_RATE_PATH = Path("/sys/kernel/debug/bpmp/debug/clk/emc/rate")


def _parse_emc_values(mc_all_raw: str, rate_raw: str) -> dict[str, float | int] | None:
    try:
        mc_all = int(mc_all_raw.strip())
        rate_hz = int(rate_raw.strip())
    except (ValueError, TypeError):
        return None
    if rate_hz <= 0 or mc_all < 0:
        return None
    rate_khz = rate_hz / 1000.0
    percent = min(100.0, round((mc_all / rate_khz) * 100.0, 2))
    return {"emc_percent": percent, "emc_clock_hz": rate_hz}


class EmcSampler:
    """Read Tegra External Memory Controller (EMC) load % without per-tick forks.

    Tries direct debugfs read first; if permission-denied (standard on L4T),
    keeps a single persistent ``sudo -n sh`` reader open for <0.2 ms ticks.
    """

    def __init__(
        self,
        *,
        activity_path: Path = _EMC_ACTIVITY_PATH,
        rate_path: Path = _EMC_RATE_PATH,
    ) -> None:
        self._activity_path = activity_path
        self._rate_path = rate_path
        self._direct_ok: bool | None = None
        self._proc: subprocess.Popen[str] | None = None
        self._disabled = False

    def __enter__(self) -> "EmcSampler":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1.0)

    def _start_sudo_reader(self) -> bool:
        script = (
            f'while IFS= read -r _; do '
            f'a=$(cat "{self._activity_path}" 2>/dev/null || echo -1); '
            f'r=$(cat "{self._rate_path}" 2>/dev/null || echo -1); '
            f'printf "%s %s\\n" "$a" "$r"; '
            f'done'
        )
        try:
            self._proc = subprocess.Popen(
                ["sudo", "-n", "sh", "-c", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self._disabled = True
            return False
        return True

    def read(self) -> dict[str, float | int] | None:
        if self._disabled:
            return None
        if self._direct_ok is not False:
            try:
                parsed = _parse_emc_values(
                    self._activity_path.read_text(encoding="utf-8"),
                    self._rate_path.read_text(encoding="utf-8"),
                )
                self._direct_ok = True
                return parsed
            except PermissionError:
                self._direct_ok = False
            except OSError:
                self._disabled = True
                return None
        if self._proc is None or self._proc.poll() is not None:
            self.close()
            if not self._start_sudo_reader():
                return None
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write("\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        except OSError:
            self.close()
            self._disabled = True
            return None
        parts = line.split()
        if len(parts) != 2:
            self.close()
            self._disabled = True
            return None
        parsed = _parse_emc_values(parts[0], parts[1])
        if parsed is None:
            self.close()
            self._disabled = True
        return parsed


def pgrep_oldest(name: str) -> int | None:
    try:
        return int(subprocess.check_output(["pgrep", "-o", name], text=True).strip())
    except (subprocess.CalledProcessError, ValueError):
        return None


def process_children(pid: int) -> list[int]:
    if pid <= 0:
        return []  # A stopped service has PID 0; PPID 0 belongs to kernel workers.
    result: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text()
            right = raw.rfind(")")
            fields = raw[right + 2 :].split()
            parent = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
        if parent == pid:
            result.append(int(entry.name))
    return sorted(result)


def process_sample(pid: int) -> tuple[int, int, int, str] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        right = raw.rfind(")")
        comm = raw[raw.find("(") + 1 : right]
        fields = raw[right + 2 :].split()
        ticks = int(fields[11]) + int(fields[12])
        start_ticks = int(fields[19])
        rss_bytes = int(fields[21]) * PAGE_SIZE
        command = (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode(errors="replace")
            .strip()
        )
        if not command:
            # Kernel threads have an empty cmdline. Keep their comm visible so
            # a system-wide CPU ranking is actionable instead of anonymous.
            command = f"[{comm}]"
    except (OSError, ValueError, IndexError):
        return None
    return ticks, start_ticks, rss_bytes, command


def all_process_samples() -> dict[int, tuple[int, int, int, str]]:
    """Snapshot every readable process without invoking ps for each PID."""

    result: dict[int, tuple[int, int, int, str]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        sample = process_sample(pid)
        if sample is not None:
            result[pid] = sample
    return result


def cgroup_processes(control_group: str) -> set[int]:
    """Return processes owned by one service cgroup, including child cgroups."""

    root = Path("/sys/fs/cgroup") / control_group.lstrip("/")
    output: set[int] = set()
    try:
        process_files = [root / "cgroup.procs", *root.glob("**/cgroup.procs")]
        for path in process_files:
            try:
                output.update(int(line) for line in path.read_text().splitlines() if line)
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return output


def process_deltas(
    before: dict[int, tuple[int, int, int, str]],
    after: dict[int, tuple[int, int, int, str]],
    elapsed: float,
    *,
    excluded: set[int] | None = None,
) -> list[dict[str, object]]:
    """Rank processes that survived the sample interval by actual CPU delta."""

    omitted = excluded or set()
    rows: list[dict[str, object]] = []
    for pid in before.keys() & after.keys():
        if pid in omitted:
            continue
        first, last = before[pid], after[pid]
        if first[1] != last[1]:
            # Linux can recycle a PID during the interval. Do not attribute
            # the replacement process's CPU to the process seen at the start.
            continue
        cpu_percent = (last[0] - first[0]) / CLOCK_TICKS / elapsed * 100.0
        if cpu_percent <= 0:
            continue
        rows.append(
            {
                "pid": pid,
                "cpu_percent_one_core": round(cpu_percent, 2),
                "rss_mib": round(last[2] / (1024 * 1024), 1),
                "command": last[3],
            }
        )
    return sorted(rows, key=lambda row: float(row["cpu_percent_one_core"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure process CPU over an interval instead of ps lifetime averages."
    )
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument(
        "--system-top",
        type=int,
        default=15,
        help="Also report this many highest-CPU processes outside SmartCampus service cgroups.",
    )
    args = parser.parse_args()
    sample_seconds = max(0.25, min(300.0, float(args.seconds)))

    roots = {
        label: unit_pid(unit)
        for label, unit in SERVICE_UNITS.items()
        if label != "telemetry"
    }
    service_groups = {
        label: unit_control_group(unit)
        for label, unit in SERVICE_UNITS.items()
    }
    service_before = {
        label: cgroup_sample(group)
        for label, group in service_groups.items()
        if group is not None
    }
    service_pids = set().union(
        *(cgroup_processes(group) for group in service_groups.values() if group is not None)
    )
    system_before = all_process_samples() if args.system_top > 0 else {}
    if (xorg := pgrep_oldest("Xorg")) is not None:
        roots["xorg"] = xorg
    if (shell := pgrep_oldest("gnome-shell")) is not None:
        roots["gnome-shell"] = shell

    owners = dict(roots)
    for label in ("engine", "recorder"):
        for index, child in enumerate(process_children(roots[label])):
            owners[f"{label}.child{index}"] = child

    start = {label: process_sample(pid) for label, pid in owners.items()}
    started = time.monotonic()
    time.sleep(sample_seconds)
    elapsed = time.monotonic() - started
    system_after = all_process_samples() if args.system_top > 0 else {}
    service_pids.update(pid for group in service_groups.values() if group is not None
                        for pid in cgroup_processes(group))

    rows = []
    for label, pid in owners.items():
        before = start.get(label)
        after = process_sample(pid)
        if before is None or after is None or before[1] != after[1]:
            continue
        cpu_percent = (after[0] - before[0]) / CLOCK_TICKS / elapsed * 100.0
        rows.append(
            {
                "owner": label,
                "pid": pid,
                "cpu_percent_one_core": round(cpu_percent, 2),
                "rss_mib": round(after[2] / (1024 * 1024), 1),
                "command": after[3],
            }
        )
    services = []
    for label, group in service_groups.items():
        before = service_before.get(label)
        after = None if group is None else cgroup_sample(group)
        if before is None or after is None:
            continue
        cpu_percent = (after[0] - before[0]) / 1_000_000.0 / elapsed * 100.0
        services.append(
            {
                "service": label,
                "unit": SERVICE_UNITS[label],
                "cpu_percent_one_core": round(cpu_percent, 2),
                "memory_mib": round(after[1] / (1024 * 1024), 1),
            }
        )
    print(
        json.dumps(
            {
                "sample_seconds": round(elapsed, 3),
                "cpu_semantics": "interval delta; 100% equals one fully busy CPU core",
                "services": sorted(
                    services,
                    key=lambda row: row["cpu_percent_one_core"],
                    reverse=True,
                ),
                "processes": sorted(
                    rows,
                    key=lambda row: row["cpu_percent_one_core"],
                    reverse=True,
                ),
                "unowned_system_processes": process_deltas(
                    system_before,
                    system_after,
                    elapsed,
                    excluded=service_pids | {os.getpid()},
                )[: max(0, int(args.system_top))],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
