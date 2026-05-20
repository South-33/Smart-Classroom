from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output" / "jetson_bringup"
SUMMARY_TAIL_CHARS = 4000


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _command_to_text(command: list[str]) -> str:
    return " ".join(command)


def _tail_text(value: str, limit: int = SUMMARY_TAIL_CHARS) -> str:
    if len(value) <= limit:
        return value
    return value[-limit:]


def _safe_step_name(name: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name)


def _run_step(name: str, command: list[str], *, dry_run: bool, output_dir: Path) -> dict[str, Any]:
    started = datetime.now()
    if dry_run:
        print(f"[{_timestamp()}] dry-run {name}: {_command_to_text(command)}")
        return {
            "name": name,
            "command": command,
            "command_text": _command_to_text(command),
            "returncode": 0,
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": started.isoformat(timespec="seconds"),
            "dry_run": True,
            "stdout_tail": "",
            "stderr_tail": "",
            "stdout_path": None,
            "stderr_path": None,
        }

    print(f"[{_timestamp()}] running {name}: {_command_to_text(command)}")
    result = subprocess.run(command, cwd=ROOT_DIR, text=True, capture_output=True)
    finished = datetime.now()
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
    print(f"[{_timestamp()}] {name} exit={result.returncode}")
    stdout_path = output_dir / f"{_safe_step_name(name)}.stdout.txt"
    stderr_path = output_dir / f"{_safe_step_name(name)}.stderr.txt"
    stdout_path.write_text(result.stdout, encoding="utf-8")
    stderr_path.write_text(result.stderr, encoding="utf-8")
    return {
        "name": name,
        "command": command,
        "command_text": _command_to_text(command),
        "returncode": result.returncode,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "dry_run": False,
        "stdout_tail": _tail_text(result.stdout),
        "stderr_tail": _tail_text(result.stderr),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
    }


def build_steps(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    python = sys.executable
    output_dir = args.output_dir
    steps: list[tuple[str, list[str]]] = [
        (
            "smoke",
            [
                python,
                "tools/jetson_smoke_test.py",
                "--json-output",
                str(output_dir / "smoke.json"),
            ],
        ),
        (
            "acceleration",
            [
                python,
                "tools/check_runtime_acceleration.py",
                "--allow-cpu",
                "--json",
                "--json-output",
                str(output_dir / "acceleration.json"),
            ],
        ),
    ]
    for camera_index in args.camera or []:
        steps.append(
            (
                f"camera-{camera_index}",
                [
                    python,
                    "tools/camera_diagnostics.py",
                    "--camera",
                    str(camera_index),
                    "--preview-frames",
                    str(args.camera_frames),
                    "--warmup-frames",
                    str(args.camera_warmup_frames),
                    "--log-every",
                    str(args.camera_log_every),
                    "--json-output",
                    str(output_dir / f"camera_{camera_index}.json"),
                    "--fail-on-error",
                ],
            )
        )
    if not args.skip_benchmarks:
        steps.extend(
            [
                (
                    "yolo-only",
                    [
                        python,
                        "tools/benchmark_yolo_only.py",
                        "--max-frames",
                        str(args.yolo_frames),
                        "--warmup-frames",
                        str(args.yolo_warmup_frames),
                        "--output",
                        str(output_dir / "yolo_only.json"),
                    ],
                ),
                (
                    "full-pipeline",
                    [
                        python,
                        "tools/benchmark_full_pipeline.py",
                        "--max-frames",
                        str(args.full_pipeline_frames),
                        "--output",
                        str(output_dir / "full_pipeline.json"),
                    ],
                ),
            ]
        )
    return steps


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the SmartCampus Jetson bring-up check sequence.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--camera", type=int, action="append", help="Camera index to probe. Can be passed multiple times.")
    parser.add_argument("--camera-frames", type=_positive_int, default=120)
    parser.add_argument("--camera-warmup-frames", type=int, default=20)
    parser.add_argument("--camera-log-every", type=int, default=30)
    parser.add_argument("--yolo-frames", type=_positive_int, default=120)
    parser.add_argument("--yolo-warmup-frames", type=int, default=20)
    parser.add_argument("--full-pipeline-frames", type=_positive_int, default=120)
    parser.add_argument("--skip-benchmarks", action="store_true")
    parser.add_argument("--keep-going", action="store_true", help="Continue after a failed step.")
    parser.add_argument("--dry-run", action="store_true", help="Print and summarize commands without running them.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    step_results: list[dict[str, Any]] = []
    for name, command in build_steps(args):
        result = _run_step(name, command, dry_run=args.dry_run, output_dir=args.output_dir)
        step_results.append(result)
        if result["returncode"] != 0 and not args.keep_going:
            break

    summary = {
        "started_at": step_results[0]["started_at"] if step_results else datetime.now().isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(args.output_dir),
        "ok": all(result["returncode"] == 0 for result in step_results),
        "steps": step_results,
    }
    summary_path = args.output_dir / "bringup_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{_timestamp()}] saved bring-up summary to {summary_path}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
