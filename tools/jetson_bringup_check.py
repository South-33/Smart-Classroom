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
DEFAULT_CONFIG_PATH = ROOT_DIR / ".codex" / "jetson_runtime_config.json"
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


def _step_status_label(result: dict[str, Any]) -> str:
    if result.get("dry_run"):
        return "DRY-RUN"
    return "PASS" if result.get("returncode") == 0 else "FAIL"


def _format_tail_block(label: str, value: str) -> list[str]:
    if not value.strip():
        return []
    return [
        f"<details><summary>{label}</summary>",
        "",
        "```text",
        value.rstrip(),
        "```",
        "",
        "</details>",
        "",
    ]


def _display_path(value: Any) -> str:
    return f"`{value}`" if value else "`n/a`"


def write_markdown_report(summary: dict[str, Any], report_path: Path) -> None:
    lines = [
        "# SmartCampus Jetson Bring-up Report",
        "",
        f"- Status: {'PASS' if summary.get('ok') else 'FAIL'}",
        f"- Started: {summary.get('started_at')}",
        f"- Finished: {summary.get('finished_at')}",
        f"- Output directory: `{summary.get('output_dir')}`",
        "",
        "## Steps",
        "",
        "| Step | Status | Exit | Command |",
        "| --- | --- | ---: | --- |",
    ]
    for result in summary.get("steps", []):
        command = result.get("command_text") or " ".join(result.get("command") or [])
        lines.append(
            f"| {result.get('name')} | {_step_status_label(result)} | "
            f"{result.get('returncode')} | `{command}` |"
        )

    lines.extend(["", "## Details", ""])
    for result in summary.get("steps", []):
        lines.extend(
            [
                f"### {result.get('name')}",
                "",
                f"- Status: {_step_status_label(result)}",
                f"- Exit code: {result.get('returncode')}",
                f"- Started: {result.get('started_at')}",
                f"- Finished: {result.get('finished_at')}",
                f"- Stdout: {_display_path(result.get('stdout_path'))}",
                f"- Stderr: {_display_path(result.get('stderr_path'))}",
                "",
            ]
        )
        lines.extend(_format_tail_block("stdout tail", result.get("stdout_tail") or ""))
        lines.extend(_format_tail_block("stderr tail", result.get("stderr_tail") or ""))

    if not summary.get("ok"):
        lines.extend(
            [
                "## Next Checks",
                "",
                "- Open the first failed step above and inspect its stderr/stdout file.",
                "- If acceleration failed on Jetson, verify JetPack-matched PyTorch and ONNX Runtime before changing SmartCampus code.",
                "- If camera checks failed, verify `v4l2-ctl --list-devices`, negotiated format, USB bandwidth, and power.",
                "",
            ]
        )

    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def build_steps(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    python = sys.executable
    output_dir = args.output_dir
    config_path = getattr(args, "config", DEFAULT_CONFIG_PATH)
    config_args = ["--config", str(config_path)] if config_path is not None and config_path.is_file() else []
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
    camera_indices = args.camera
    if camera_indices is None:
        steps.append(
            (
                "cameras",
                [
                    python,
                    "tools/camera_diagnostics.py",
                    *config_args,
                    "--max-index",
                    "8",
                    "--preview-frames",
                    str(args.camera_frames),
                    "--warmup-frames",
                    str(args.camera_warmup_frames),
                    "--log-every",
                    str(args.camera_log_every),
                    "--json-output",
                    str(output_dir / "cameras.json"),
                    "--fail-on-error",
                ],
            )
        )
    for camera_index in camera_indices or []:
        steps.append(
            (
                f"camera-{camera_index}",
                [
                    python,
                    "tools/camera_diagnostics.py",
                    *config_args,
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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--camera",
        type=int,
        action="append",
        help="Camera index to probe. Omit to discover and check all primary capture devices.",
    )
    parser.add_argument("--camera-frames", type=_positive_int, default=30)
    parser.add_argument("--camera-warmup-frames", type=int, default=5)
    parser.add_argument("--camera-log-every", type=int, default=15)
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
    report_path = args.output_dir / "bringup_report.md"
    write_markdown_report(summary, report_path)
    print(f"[{_timestamp()}] saved bring-up summary to {summary_path}")
    print(f"[{_timestamp()}] saved bring-up report to {report_path}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
