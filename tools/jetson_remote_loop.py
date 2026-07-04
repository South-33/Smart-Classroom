from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "jetson_remote_loop"
DEFAULT_REMOTE_CWD = "~/SmartCampus2"
PRESETS = {
    "bringup-fast": "python tools/jetson_bringup_check.py --camera 0 --camera 1 --skip-benchmarks --keep-going",
    "bringup-full": "python tools/jetson_bringup_check.py --camera 0 --camera 1 --keep-going",
    "acceleration": "python tools/check_runtime_acceleration.py --json",
    "prepare-runtime": "python tools/jetson_prepare_yolo_engine.py --model yolo26s.pt --imgsz 800 --batch 2 --write-config --face-det-size 320",
    "yolo": "python tools/benchmark_yolo_only.py --max-frames 120",
    "full-pipeline": "python tools/benchmark_full_pipeline.py --max-frames 120 --output output/jetson_full_pipeline_loop.json",
    "full-pipeline-optimized": "python tools/benchmark_full_pipeline.py --config .codex/jetson_runtime_config.json --max-frames 120 --output output/jetson_full_pipeline_optimized_loop.json",
}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _safe_label(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value).strip("_") or "run"


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _quote_remote_path(value: str) -> str:
    if value == "~":
        return "~"
    if value.startswith("~/"):
        rest = value[2:]
        if not rest:
            return "~/"
        return "~/" + _shell_quote(rest)
    return _shell_quote(value)


def build_remote_command(remote_cwd: str, command: str) -> str:
    return f"cd {_quote_remote_path(remote_cwd)} && {command}"


def build_preset_command(preset_or_command: str, *, git_pull: bool) -> str:
    command = PRESETS.get(preset_or_command, preset_or_command)
    if git_pull:
        command = f"git pull --ff-only && {command}"
    return command


def build_ssh_command(
    host: str,
    remote_command: str,
    *,
    ssh_option: list[str] | None = None,
    identity_file: str | None = None,
    port: int | None = None,
) -> list[str]:
    command = ["ssh"]
    if port is not None:
        command.extend(["-p", str(port)])
    if identity_file:
        command.extend(["-i", identity_file])
    for option in ssh_option or []:
        command.extend(["-o", option])
    command.extend([host, remote_command])
    return command


def build_scp_command(
    host: str,
    remote_path: str,
    local_path: Path,
    *,
    ssh_option: list[str] | None = None,
    identity_file: str | None = None,
    port: int | None = None,
) -> list[str]:
    command = ["scp"]
    if port is not None:
        command.extend(["-P", str(port)])
    if identity_file:
        command.extend(["-i", identity_file])
    for option in ssh_option or []:
        command.extend(["-o", option])
    command.extend(["-r", f"{host}:{_quote_remote_path(remote_path)}", str(local_path)])
    return command


def _run_remote_process(command: list[str], *, timeout_seconds: int | None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            command,
            cwd=ROOT_DIR,
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        if stderr and not stderr.endswith("\n"):
            stderr += "\n"
        stderr += f"Command timed out after {timeout_seconds} seconds."
        return subprocess.CompletedProcess(command, 124, stdout, stderr)


def run_once(
    *,
    host: str,
    remote_cwd: str,
    command: str,
    output_dir: Path,
    label: str,
    attempt: int,
    timeout_seconds: int | None,
    ssh_option: list[str] | None = None,
    identity_file: str | None = None,
    port: int | None = None,
    dry_run: bool = False,
    pull_remote_output: bool = False,
    remote_output_path: str = "output",
) -> dict[str, Any]:
    started = datetime.now()
    remote_command = build_remote_command(remote_cwd, command)
    ssh_command = build_ssh_command(
        host,
        remote_command,
        ssh_option=ssh_option,
        identity_file=identity_file,
        port=port,
    )
    stem = f"{attempt:03d}_{_safe_label(label)}_{_timestamp()}"
    stdout_path = output_dir / f"{stem}.stdout.txt"
    stderr_path = output_dir / f"{stem}.stderr.txt"
    meta_path = output_dir / f"{stem}.json"
    pulled_output_path = output_dir / f"{stem}.remote_output"

    if dry_run:
        result_payload = {
            "attempt": attempt,
            "label": label,
            "host": host,
            "remote_cwd": remote_cwd,
            "remote_command": remote_command,
            "ssh_command": ssh_command,
            "returncode": 0,
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": started.isoformat(timespec="seconds"),
            "duration_seconds": 0.0,
            "dry_run": True,
            "stdout_path": None,
            "stderr_path": None,
            "pull_remote_output": pull_remote_output,
            "pulled_output_path": str(pulled_output_path) if pull_remote_output else None,
        }
        meta_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
        return result_payload

    completed = _run_remote_process(
        ssh_command,
        timeout_seconds=timeout_seconds,
    )
    finished = datetime.now()
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    scp_command: list[str] | None = None
    scp_returncode: int | None = None
    if pull_remote_output:
        scp_command = build_scp_command(
            host,
            f"{remote_cwd.rstrip('/')}/{remote_output_path.strip('/')}",
            pulled_output_path,
            ssh_option=ssh_option,
            identity_file=identity_file,
            port=port,
        )
        scp_result = _run_remote_process(
            scp_command,
            timeout_seconds=timeout_seconds,
        )
        scp_returncode = scp_result.returncode
        (output_dir / f"{stem}.scp.stdout.txt").write_text(scp_result.stdout, encoding="utf-8")
        (output_dir / f"{stem}.scp.stderr.txt").write_text(scp_result.stderr, encoding="utf-8")
    result_payload = {
        "attempt": attempt,
        "label": label,
        "host": host,
        "remote_cwd": remote_cwd,
        "remote_command": remote_command,
        "ssh_command": ssh_command,
        "returncode": completed.returncode,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "duration_seconds": round((finished - started).total_seconds(), 3),
        "dry_run": False,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "pull_remote_output": pull_remote_output,
        "pulled_output_path": str(pulled_output_path) if pull_remote_output else None,
        "scp_command": scp_command,
        "scp_returncode": scp_returncode,
    }
    meta_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    return result_payload


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SmartCampus Jetson commands over SSH in a repeatable loop.")
    parser.add_argument("--host", required=True, help="SSH target, for example user@jetson-tailnet-name.")
    parser.add_argument("--remote-cwd", default=DEFAULT_REMOTE_CWD, help="SmartCampus checkout path on the Jetson.")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="Known SmartCampus command to run.")
    parser.add_argument("--command", help="Custom remote command to run from --remote-cwd.")
    parser.add_argument("--count", type=_positive_int, default=1)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--git-pull", action="store_true", help="Run git pull --ff-only before each remote command.")
    parser.add_argument("--pull-remote-output", action="store_true", help="Copy the Jetson output directory after each run.")
    parser.add_argument("--remote-output-path", default="output", help="Remote path, relative to --remote-cwd, to copy back.")
    parser.add_argument("--ssh-option", action="append", default=[])
    parser.add_argument("--identity-file")
    parser.add_argument("--port", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if bool(args.preset) == bool(args.command):
        raise SystemExit("Pass exactly one of --preset or --command.")

    command = build_preset_command(args.preset if args.preset else args.command, git_pull=args.git_pull)
    label = args.preset or "custom"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for attempt in range(1, args.count + 1):
        result = run_once(
            host=args.host,
            remote_cwd=args.remote_cwd,
            command=command,
            output_dir=args.output_dir,
            label=label,
            attempt=attempt,
            timeout_seconds=args.timeout_seconds,
            ssh_option=args.ssh_option,
            identity_file=args.identity_file,
            port=args.port,
            dry_run=args.dry_run,
            pull_remote_output=args.pull_remote_output,
            remote_output_path=args.remote_output_path,
        )
        results.append(result)
        print(
            f"[{result['finished_at']}] attempt {attempt}/{args.count} "
            f"{label} exit={result['returncode']}"
        )
        if result["returncode"] != 0 and not args.keep_going:
            break
        if attempt < args.count and args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    summary = {
        "host": args.host,
        "remote_cwd": args.remote_cwd,
        "label": label,
        "command": command,
        "ok": all(result["returncode"] == 0 for result in results),
        "results": results,
    }
    summary_path = args.output_dir / "remote_loop_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved summary to {summary_path}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
