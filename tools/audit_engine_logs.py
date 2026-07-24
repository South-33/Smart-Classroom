from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit SmartCampus engine logs for errors, restarts, and performance dips.")
    parser.add_argument("--hours", type=float, default=12.0, help="Number of hours back to inspect (default: 12)")
    parser.add_argument("--ssh", type=str, default="jetsonnum@100.80.147.100", help="SSH target (or 'local')")
    parser.add_argument("--ssh-key", type=str, default=r"C:\Users\Venom\.ssh\jetson_orin_nano_codex_ed25519")
    parser.add_argument("--unit", type=str, default="user@1000.service", help="Systemd unit to audit")
    return parser.parse_args()


def fetch_journal_logs(ssh_target: str, ssh_key: str, unit: str, hours: float) -> str:
    cmd_str = f"sudo journalctl -u {unit} --since \"{hours} hours ago\" --no-pager"
    if ssh_target.lower() == "local":
        res = subprocess.run(cmd_str, shell=True, capture_output=True, text=True)
        return res.stdout
    else:
        ssh_cmd = [
            "ssh",
            "-i", ssh_key,
            ssh_target,
            cmd_str
        ]
        res = subprocess.run(ssh_cmd, capture_output=True, text=True)
        return res.stdout


def analyze_logs(log_text: str, hours: float) -> dict:
    lines = log_text.splitlines()
    restarts: list[str] = []
    failures: list[str] = []
    tracebacks: list[list[str]] = []
    fps_dips: list[str] = []
    current_traceback: list[str] = []
    in_traceback = False

    for line in lines:
        if "Started SmartCampus" in line or "Starting engine" in line:
            restarts.append(line)
        if "Failed with result" in line or "Main process exited" in line or "ERROR" in line:
            failures.append(line)
        if "combined AI" in line:
            m = re.search(r"combined AI ([\d\.]+) FPS", line)
            if m:
                fps_val = float(m.group(1))
                if fps_val < 20.0:
                    fps_dips.append(line)

        if "Traceback (most recent call last):" in line or "RuntimeError:" in line or "NameError:" in line:
            if not in_traceback:
                in_traceback = True
                current_traceback = [line]
            else:
                current_traceback.append(line)
        elif in_traceback:
            current_traceback.append(line)
            if line.strip().startswith("RuntimeError:") or line.strip().startswith("NameError:") or line.strip().startswith("ValueError:") or line.strip().startswith("Exception:"):
                tracebacks.append(current_traceback)
                current_traceback = []
                in_traceback = False

    return {
        "hours_inspected": hours,
        "total_log_lines": len(lines),
        "service_restarts_count": len(restarts),
        "restart_events": restarts,
        "failure_lines_count": len(failures),
        "failures": failures[:20],
        "traceback_count": len(tracebacks),
        "tracebacks": tracebacks,
        "low_fps_dip_count": len(fps_dips),
        "fps_dips_sample": fps_dips[:10],
    }


def main() -> None:
    args = parse_args()
    print(f"=== Fetching {args.unit} logs for last {args.hours} hours from {args.ssh} ===")
    raw_logs = fetch_journal_logs(args.ssh, args.ssh_key, args.unit, args.hours)
    analysis = analyze_logs(raw_logs, args.hours)

    print("\n=======================================================")
    print(f"  SMARTCAMPUS LOG AUDIT REPORT ({args.hours} HOURS)")
    print("=======================================================")
    print(f"Total Log Lines       : {analysis['total_log_lines']}")
    print(f"Service Restarts      : {analysis['service_restarts_count']}")
    print(f"Failure / Error Lines : {analysis['failure_lines_count']}")
    print(f"Unique Tracebacks     : {analysis['traceback_count']}")
    print(f"Low FPS Dips (<20)    : {analysis['low_fps_dip_count']}")

    if analysis['service_restarts_count'] > 0:
        print("\n--- Service Restart Timestamps ---")
        for r in analysis['restart_events']:
            print(f"  * {r}")

    if analysis['traceback_count'] > 0:
        print("\n--- Traceback Exceptions Found ---")
        for i, tb in enumerate(analysis['tracebacks'], 1):
            print(f"\n[Traceback #{i}]")
            print("\n".join(tb[:15]))

    if analysis['failures']:
        print("\n--- Sample Error Lines ---")
        for f in analysis['failures'][:10]:
            print(f"  ! {f}")

    print("\n=======================================================")


if __name__ == "__main__":
    main()
