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
    "terminal": "smartcampus-terminal.service",
}


def unit_pid(unit: str) -> int:
    output = subprocess.check_output(
        ["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"],
        text=True,
    ).strip()
    return int(output or 0)


def unit_control_group(unit: str) -> str | None:
    result = subprocess.run(
        ["systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value"],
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


def pgrep_oldest(name: str) -> int | None:
    try:
        return int(subprocess.check_output(["pgrep", "-o", name], text=True).strip())
    except (subprocess.CalledProcessError, ValueError):
        return None


def process_children(pid: int) -> list[int]:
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


def process_sample(pid: int) -> tuple[int, int, str] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        right = raw.rfind(")")
        fields = raw[right + 2 :].split()
        ticks = int(fields[11]) + int(fields[12])
        rss_bytes = int(fields[21]) * PAGE_SIZE
        command = (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode(errors="replace")
            .strip()
        )
    except (OSError, ValueError, IndexError):
        return None
    return ticks, rss_bytes, command


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure process CPU over an interval instead of ps lifetime averages."
    )
    parser.add_argument("--seconds", type=float, default=15.0)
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

    rows = []
    for label, pid in owners.items():
        before = start.get(label)
        after = process_sample(pid)
        if before is None or after is None:
            continue
        cpu_percent = (after[0] - before[0]) / CLOCK_TICKS / elapsed * 100.0
        rows.append(
            {
                "owner": label,
                "pid": pid,
                "cpu_percent_one_core": round(cpu_percent, 2),
                "rss_mib": round(after[1] / (1024 * 1024), 1),
                "command": after[2],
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
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
