"""Run fixed easy/hard replay workloads through the production benchmark.

This is deliberately an orchestrator, not another inference implementation.
Each workload runs in a fresh process through ``benchmark_active_full_pipeline``
so CUDA state is not shared between variants. The optional systemd guard stops
the live engine before the first run and restores it in a ``finally`` block.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.edge.batch_processing import PRODUCTION_BATCH_EXECUTION_CONTRACT  # noqa: E402

# Keep the profiler pointed at the canonical replay adapter.  The production
# model path lives in ``smartcampus.edge.batch_processing`` and replay.py owns
# the recorded-video edges around it; there is intentionally no second
# benchmark implementation under a legacy tools directory.
BENCHMARK = ROOT / "pipeline" / "evaluation" / "replay.py"


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(value: str, *, manifest_path: Path) -> Path:
    raw = Path(value).expanduser()
    candidates = [
        raw,
        ROOT / raw,
        manifest_path.parent / raw,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"workload input does not exist: {value}")


def load_manifest(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("workloads") if isinstance(payload, dict) else payload
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest must contain a non-empty 'workloads' list")
    seen: set[str] = set()
    workloads: list[dict[str, object]] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"manifest workload {index} must be an object")
        name = str(entry.get("name", "")).strip()
        scene_class = str(entry.get("scene_class", "")).strip().lower()
        if not name or name in seen:
            raise ValueError(f"manifest workload {index} has a missing or duplicate name")
        if scene_class not in {"easy", "hard", "mixed", "unlabelled"}:
            raise ValueError(f"manifest workload {name} has invalid scene_class")
        video_a = _resolve_path(str(entry.get("video_a", "")), manifest_path=path)
        video_b = _resolve_path(str(entry.get("video_b", "")), manifest_path=path)
        seen.add(name)
        workloads.append(
            {
                "name": name,
                "scene_class": scene_class,
                "description": str(entry.get("description", "")),
                "video_a": video_a,
                "video_b": video_b,
                "tags": [str(tag) for tag in entry.get("tags", [])]
                if isinstance(entry.get("tags", []), list)
                else [],
            }
        )
    return workloads


def _service_active() -> bool:
    if not Path("/run/systemd/system").exists():
        return False
    result = subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", "smartcampus-engine.service"],
        check=False,
        timeout=3.0,
    )
    return result.returncode == 0


def _service_state() -> str:
    if not Path("/run/systemd/system").exists():
        return "unmanaged"
    result = subprocess.run(
        ["systemctl", "--user", "show", "smartcampus-engine.service", "-p", "ActiveState", "--value"],
        check=False,
        capture_output=True,
        text=True,
        timeout=3.0,
    )
    return result.stdout.strip() or "unknown"


class _EngineGuard:
    def __init__(self, *, manage_engine: bool) -> None:
        self.manage_engine = manage_engine
        self.was_active = False
        self.restored = False

    def __enter__(self) -> "_EngineGuard":
        self.was_active = _service_active()
        if not self.was_active:
            return self
        if not self.manage_engine:
            raise RuntimeError(
                "smartcampus-engine.service is active; use --manage-engine or stop it before profiling"
            )
        try:
            result = subprocess.run(
                ["systemctl", "--user", "stop", "smartcampus-engine.service"],
                check=False,
                timeout=90.0,
            )
        except subprocess.TimeoutExpired as exc:
            # A systemd stop job can continue after the client-side wait ends.
            # Observe the unit before deciding that the guard failed, and make
            # a best-effort restore if it never reaches a stopped state.
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and _service_state() in {"active", "deactivating"}:
                time.sleep(0.25)
            if _service_state() in {"active", "deactivating"}:
                self._restore_after_failed_enter()
                raise RuntimeError("could not stop smartcampus-engine.service safely") from exc
            return self
        if result.returncode != 0 or _service_active():
            self._restore_after_failed_enter()
            raise RuntimeError("could not stop smartcampus-engine.service safely")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if not self.was_active:
            self.restored = True
            return
        result = subprocess.run(
            ["systemctl", "--user", "start", "smartcampus-engine.service"],
            check=False,
            timeout=90.0,
        )
        self.restored = result.returncode == 0 and _service_active()
        if not self.restored:
            raise RuntimeError("profiling finished but smartcampus-engine.service did not restore")

    def _restore_after_failed_enter(self) -> None:
        try:
            subprocess.run(
                ["systemctl", "--user", "start", "smartcampus-engine.service"],
                check=False,
                timeout=90.0,
            )
        except (OSError, subprocess.TimeoutExpired):
            return


def _metric(report: dict[str, object], *path: str) -> float | None:
    value: object = report
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _aggregate(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "median": round(statistics.median(values), 3),
        "max": round(max(values), 3),
        "mean": round(statistics.fmean(values), 3),
    }


def _trace_summary(path: Path | None) -> dict[str, object]:
    if path is None or not path.is_file():
        return {"available": False}
    records: list[dict[str, object]] = []
    terminal_record: dict[str, object] | None = None
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if len(records) >= 50_000:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("record_type") == "pair":
                records.append(record)
            elif isinstance(record, dict) and record.get("record_type") == "run_end":
                terminal_record = record
    slowest = sorted(
        records,
        key=lambda record: float(record.get("full_pair_ms") or 0.0),
        reverse=True,
    )[:10]
    telemetry_samples = [] if terminal_record is None else terminal_record.get("telemetry_samples") or []

    def telemetry_value(sample: object, *keys: str) -> float | None:
        value = sample
        for key in keys:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    def telemetry_extreme(*keys: str, maximum: bool) -> float | None:
        values = [
            value
            for sample in telemetry_samples
            for value in [telemetry_value(sample, *keys)]
            if value is not None
        ]
        if not values:
            return None
        return round((max if maximum else min)(values), 3)

    process_rss_bytes_max = telemetry_extreme(
        "memory", "process_rss_bytes", maximum=True
    )
    memory_available_bytes_min = telemetry_extreme(
        "memory", "memory_available_bytes", maximum=False
    )
    terminal_telemetry = (
        None
        if not telemetry_samples
        else {
            "sample_count": len(telemetry_samples),
            "last_elapsed_s": telemetry_samples[-1].get("elapsed_s")
            if isinstance(telemetry_samples[-1], dict)
            else None,
            "process_rss_mib_max": (
                None
                if process_rss_bytes_max is None
                else round(process_rss_bytes_max / (1024**2), 3)
            ),
            "memory_available_mib_min": (
                None
                if memory_available_bytes_min is None
                else round(memory_available_bytes_min / (1024**2), 3)
            ),
            "gpu_temp_c_max": telemetry_extreme("thermal", "gpu_temp_c", maximum=True),
            "gpu_utilization_pct_max": telemetry_extreme(
                "gpu_utilization_pct", maximum=True
            ),
        }
    )
    return {
        "available": True,
        "record_count": len(records),
        "terminal": (
            None
            if terminal_record is None
            else {
                "completed_normally": terminal_record.get("completed_normally"),
                "error": terminal_record.get("error"),
                "telemetry_sample_count": len(terminal_record.get("telemetry_samples") or []),
                "tegrastats_line_count": len(
                    (terminal_record.get("tegrastats") or {}).get("lines") or []
                ),
                "telemetry": terminal_telemetry,
            }
        ),
        "slowest_pairs": [
            {
                "pair_index": record.get("pair_index"),
                "full_pair_ms": record.get("full_pair_ms"),
                "pipeline_ms": record.get("pipeline_ms"),
                "tracker_call_ms": record.get("tracker_call_ms"),
                "face_batch_size": record.get("face_batch_size"),
                "streams": record.get("streams"),
            }
            for record in slowest
        ],
    }


def _comparison(run_records: list[dict[str, object]]) -> dict[str, object]:
    groups: dict[str, list[dict[str, object]]] = {}
    for record in run_records:
        effective_face_path = str(
            record.get("effective_face_path") or record["face_path"]
        )
        key = f"{record['scene_class']}::{effective_face_path}"
        groups.setdefault(key, []).append(record)
    summary: dict[str, object] = {}
    for key, records in sorted(groups.items()):
        reports = [record["report"] for record in records if isinstance(record.get("report"), dict)]
        execution_contracts = sorted(
            {
                str(report.get("pipeline_execution_contract"))
                for report in reports
                if report.get("pipeline_execution_contract") is not None
            }
        )
        contract_reports_valid = bool(reports) and all(
            report.get("model_batch_contract", {}).get("contract_ok") is True
            and report.get("model_batch_contract", {}).get("adapter_name")
            == "offline-replay"
            and list(report.get("model_batch_contract", {}).get("stream_order") or [])
            == ["A", "B"]
            for report in reports
        )
        summary[key] = {
            "scene_class": records[0]["scene_class"],
            "face_path": records[0].get("effective_face_path") or records[0]["face_path"],
            "runs": len(records),
            "successful_processes": sum(record.get("exit_code") == 0 for record in records),
            "execution_contracts": execution_contracts,
            "execution_contract_ok": (
                execution_contracts == [PRODUCTION_BATCH_EXECUTION_CONTRACT]
                and contract_reports_valid
            ),
            "pipeline_pairs_per_second": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "pipeline_pairs_per_second")]
                    if value is not None
                ]
            ),
            "replay_pairs_per_second_including_read": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "replay_pairs_per_second_including_read")]
                    if value is not None
                ]
            ),
            "cycle_p95_ms": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "cycle_ms", "p95_ms")]
                    if value is not None
                ]
            ),
            "full_pair_p95_ms": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "full_pair_ms_including_replay_read", "p95_ms")]
                    if value is not None
                ]
            ),
            "max_gpu_temp_c": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "profile", "telemetry_summary", "gpu_temp_c", "max")]
                    if value is not None
                ]
            ),
            "max_process_rss_mib": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "profile", "telemetry_summary", "process_rss_mib", "max")]
                    if value is not None
                ]
            ),
            "failure_runs": [
                {
                    "run_index": record.get("run_index"),
                    "exit_code": record.get("exit_code"),
                    "stderr_path": record.get("stderr_path"),
                    "error": (
                        record.get("report", {}).get("error")
                        if isinstance(record.get("report"), dict)
                        else None
                    ),
                    "trace_terminal": (record.get("trace") or {}).get("terminal"),
                }
                for record in records
                if record.get("exit_code") != 0
            ],
        }
    return summary


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile fixed easy/hard video workloads through the production replay benchmark."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--workload-names",
        nargs="+",
        help="Run only these manifest names; by default all manifest workloads run.",
    )
    parser.add_argument(
        "--face-paths",
        nargs="+",
        choices=("production", "scrfd", "three-point-scrfd", "pose", "hybrid"),
        default=["production"],
    )
    parser.add_argument("--runs-per-workload", type=int, default=1)
    parser.add_argument("--sample-fps", type=float, default=0.0)
    parser.add_argument("--warmup-pairs", type=int, default=15)
    parser.add_argument("--max-pairs", type=int, default=600)
    parser.add_argument("--target-label")
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--pose-max-nose-offset-ratio", type=float)
    parser.add_argument("--pose-max-calibration-disagreement-ratio", type=float)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument(
        "--tegrastats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt into raw tegrastats capture; it is useful for utilization detail but can add diagnostic contention.",
    )
    parser.add_argument(
        "--performance-lease",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the same held Jetson performance lease as production (disable only for DVFS diagnostics).",
    )
    parser.add_argument("--profile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manage-engine", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs_per_workload <= 0 or args.max_pairs <= 0 or args.warmup_pairs < 0:
        parser.error("runs, max pairs, and warmup must be valid positive values")
    if args.telemetry_interval < 0:
        parser.error("--telemetry-interval cannot be negative")
    return args


def run(args: argparse.Namespace) -> dict[str, object]:
    workloads = load_manifest(args.manifest)
    if args.workload_names:
        selected = set(args.workload_names)
        workloads = [workload for workload in workloads if workload["name"] in selected]
        missing = selected - {str(workload["name"]) for workload in workloads}
        if missing:
            raise ValueError(f"unknown workload name(s): {', '.join(sorted(missing))}")
        if not workloads:
            raise ValueError("--workload-names selected no workloads")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_records: list[dict[str, object]] = []
    started_at = datetime.now(timezone.utc).isoformat()
    with _EngineGuard(manage_engine=bool(args.manage_engine)) as engine_guard:
        for workload in workloads:
            for face_path in args.face_paths:
                for run_index in range(1, args.runs_per_workload + 1):
                    stem = f"{workload['name']}__{face_path.replace('-', '_')}__run{run_index:02d}"
                    report_path = args.output_dir / f"{stem}.json"
                    pair_log_path = args.output_dir / f"{stem}.pairs.jsonl"
                    stdout_path = args.output_dir / f"{stem}.stdout.log"
                    stderr_path = args.output_dir / f"{stem}.stderr.log"
                    command = [
                        sys.executable,
                        str(BENCHMARK),
                        str(workload["video_a"]),
                        str(workload["video_b"]),
                        "--config",
                        str(args.config),
                        "--registry",
                        str(args.registry),
                        "--face-path",
                        face_path,
                        "--scene-name",
                        str(workload["name"]),
                        "--scene-class",
                        str(workload["scene_class"]),
                        "--sample-fps",
                        str(args.sample_fps),
                        "--warmup-pairs",
                        str(args.warmup_pairs),
                        "--max-pairs",
                        str(args.max_pairs),
                        "--output",
                        str(report_path),
                    ]
                    if args.profile:
                        command.extend(
                            [
                                "--profile",
                                "--telemetry-interval",
                                str(args.telemetry_interval),
                                "--pair-log",
                                str(pair_log_path),
                            ]
                        )
                    if args.tegrastats:
                        command.append("--tegrastats")
                    command.append(
                        "--performance-lease"
                        if args.performance_lease
                        else "--no-performance-lease"
                    )
                    if args.target_label:
                        command.extend(["--target-label", args.target_label])
                    if args.calibration_json:
                        command.extend(["--calibration-json", str(args.calibration_json)])
                    if args.pose_max_nose_offset_ratio is not None:
                        command.extend(["--pose-max-nose-offset-ratio", str(args.pose_max_nose_offset_ratio)])
                    if args.pose_max_calibration_disagreement_ratio is not None:
                        command.extend(
                            [
                                "--pose-max-calibration-disagreement-ratio",
                                str(args.pose_max_calibration_disagreement_ratio),
                            ]
                        )
                    started = time.monotonic()
                    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
                        "w", encoding="utf-8"
                    ) as stderr:
                        completed = subprocess.run(
                            command,
                            cwd=ROOT,
                            stdout=stdout,
                            stderr=stderr,
                            check=False,
                        )
                    report: dict[str, object] | None = None
                    if report_path.is_file():
                        try:
                            payload = json.loads(report_path.read_text(encoding="utf-8"))
                            if isinstance(payload, dict):
                                report = payload
                        except json.JSONDecodeError:
                            report = None
                    effective_face_path = (
                        str(report.get("face_path"))
                        if isinstance(report, dict) and report.get("face_path")
                        else face_path
                    )
                    run_records.append(
                        {
                            "workload": workload["name"],
                            "scene_class": workload["scene_class"],
                            "face_path": face_path,
                            "effective_face_path": effective_face_path,
                            "run_index": run_index,
                            "exit_code": completed.returncode,
                            "duration_seconds": round(time.monotonic() - started, 3),
                            "command": command,
                            "report_path": str(report_path),
                            "pair_log_path": str(pair_log_path) if args.profile else None,
                            "stdout_path": str(stdout_path),
                            "stderr_path": str(stderr_path),
                            "report": report,
                            "trace": _trace_summary(pair_log_path if args.profile else None),
                        }
                    )
                    print(
                        f"{workload['name']} {face_path} run {run_index}: exit={completed.returncode} "
                        f"duration={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
    result = {
        "schema_version": 1,
        "pipeline_execution_contract": PRODUCTION_BATCH_EXECUTION_CONTRACT,
        "started_at_utc": started_at,
        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "manifest_sha256": _sha256(args.manifest),
        "config": str(args.config),
        "registry": str(args.registry),
        "output_dir": str(args.output_dir),
        "workload_count": len(workloads),
        "run_count": len(run_records),
        "profile_enabled": bool(args.profile),
        "service": {
            "was_active": engine_guard.was_active,
            "restored_and_verified": engine_guard.restored,
        },
        "runs": [
            {key: value for key, value in record.items() if key not in {"report"}}
            for record in run_records
        ],
        "comparison": _comparison(run_records),
        "limitations": [
            "The orchestrator compares the exact replay benchmark; it does not add live camera, preview, exposure, passage, or UI coverage.",
            "Unpaced native-rate replay processes every decoded pair but is a capacity measurement, not a live scheduler simulation.",
            "Registry outcomes remain registry outcomes, not identity or liveness ground truth.",
            "A fixed FPS threshold is not the optimization decision rule: a change is worth keeping when total benefit outweighs added complexity and it introduces no meaningful quality, stability, memory, or maintenance drawback.",
        ],
    }
    return result


def main() -> None:
    args = _arguments()
    result = run(args)
    output = args.output or args.output_dir / "comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
