"""Run fixed easy/hard replay workloads through the production benchmark.

This is deliberately an orchestrator, not another inference implementation.
Each workload runs in a fresh process through the canonical replay adapter so
CUDA state is not shared between variants. The optional systemd guard stops the
live engine before the first run and restores it in a ``finally`` block.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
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

_REQUIREMENT_KEYS = {
    "min_timed_pairs",
    "min_peak_tracks_per_stream",
    "min_overlap_pairs_iou_0_25",
    "min_overlap_pairs_iou_0_50",
    "min_peak_face_batch_size",
    "min_face_candidate_pairs",
    "min_pipeline_pairs_per_second",
    "min_target_candidate_frames",
    "min_target_accepted_frames",
    "min_target_accepted_tracks",
    "max_cycle_p95_ms",
    "max_process_rss_mib",
    "min_memory_available_mib",
    "max_gpu_temp_c",
}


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
        requirements = entry.get("requirements", {})
        if not isinstance(requirements, dict):
            raise ValueError(f"manifest workload {name} requirements must be an object")
        unknown_requirements = set(requirements) - _REQUIREMENT_KEYS
        if unknown_requirements:
            raise ValueError(
                f"manifest workload {name} has unknown requirement(s): "
                + ", ".join(sorted(unknown_requirements))
            )
        normalized_requirements: dict[str, float] = {}
        for key, value in requirements.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(
                    f"manifest workload {name} requirement {key} must be numeric"
                )
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0.0:
                raise ValueError(
                    f"manifest workload {name} requirement {key} must be finite and non-negative"
                )
            normalized_requirements[str(key)] = numeric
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
                "requirements": normalized_requirements,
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
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("record_type") == "pair":
                if len(records) < 50_000:
                    records.append(record)
            elif isinstance(record, dict) and record.get("record_type") == "run_end":
                terminal_record = record
    slowest = sorted(
        records,
        key=lambda record: float(record.get("full_pair_ms") or 0.0),
        reverse=True,
    )[:10]
    telemetry_samples = [] if terminal_record is None else terminal_record.get("telemetry_samples") or []

    def box_iou(first: object, second: object) -> float:
        if not (
            isinstance(first, list)
            and isinstance(second, list)
            and len(first) == 4
            and len(second) == 4
        ):
            return 0.0
        ax1, ay1, ax2, ay2 = (float(value) for value in first)
        bx1, by1, bx2, by2 = (float(value) for value in second)
        intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
            0.0, min(ay2, by2) - max(ay1, by1)
        )
        first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = first_area + second_area - intersection
        return 0.0 if union <= 0.0 else intersection / union

    timed_records = [record for record in records if record.get("phase") == "timed"]
    total_track_counts: list[float] = []
    peak_tracks_per_stream = 0
    face_batch_sizes: list[float] = []
    maximum_person_box_iou = 0.0
    overlap_pairs_iou_0_25 = 0
    overlap_pairs_iou_0_50 = 0
    for record in timed_records:
        streams = record.get("streams")
        streams = streams if isinstance(streams, list) else []
        pair_track_count = 0
        pair_maximum_iou = 0.0
        for stream in streams:
            if not isinstance(stream, dict):
                continue
            tracks = stream.get("tracks")
            tracks = tracks if isinstance(tracks, list) else []
            pair_track_count += len(tracks)
            peak_tracks_per_stream = max(peak_tracks_per_stream, len(tracks))
            boxes = [track.get("bbox") for track in tracks if isinstance(track, dict)]
            for first_index, first in enumerate(boxes):
                for second in boxes[first_index + 1 :]:
                    pair_maximum_iou = max(pair_maximum_iou, box_iou(first, second))
        total_track_counts.append(float(pair_track_count))
        face_batch = record.get("face_batch_size")
        face_batch_sizes.append(
            float(face_batch) if isinstance(face_batch, (int, float)) else 0.0
        )
        maximum_person_box_iou = max(maximum_person_box_iou, pair_maximum_iou)
        overlap_pairs_iou_0_25 += pair_maximum_iou >= 0.25
        overlap_pairs_iou_0_50 += pair_maximum_iou >= 0.50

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
        "coverage": {
            "timed_pair_count": len(timed_records),
            "total_tracks_per_pair": _aggregate(total_track_counts),
            "peak_tracks_per_stream": peak_tracks_per_stream,
            "face_batch_size": _aggregate(face_batch_sizes),
            "peak_face_batch_size": int(max(face_batch_sizes, default=0.0)),
            "face_candidate_pair_count": sum(value > 0.0 for value in face_batch_sizes),
            "maximum_person_box_iou": round(maximum_person_box_iou, 6),
            "overlap_pairs_iou_0_25": overlap_pairs_iou_0_25,
            "overlap_pairs_iou_0_50": overlap_pairs_iou_0_50,
        },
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


def _execution_contract_ok(report: object) -> bool:
    if not isinstance(report, dict):
        return False
    contract = report.get("model_batch_contract")
    return bool(
        report.get("pipeline_execution_contract")
        == PRODUCTION_BATCH_EXECUTION_CONTRACT
        and isinstance(contract, dict)
        and contract.get("contract_ok") is True
        and contract.get("adapter_name") == "offline-replay"
        and list(contract.get("stream_order") or []) == ["A", "B"]
    )


def _nested_number(payload: object, *path: str) -> float | None:
    value = payload
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _nested_number_sum(payload: object, *path: str) -> float | None:
    value = payload
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if not isinstance(value, list) or not all(
        isinstance(item, (int, float)) and not isinstance(item, bool)
        for item in value
    ):
        return None
    return float(sum(value))


def _qualification(
    *,
    requirements: object,
    exit_code: int,
    report: object,
    trace: object,
) -> dict[str, object]:
    configured = requirements if isinstance(requirements, dict) else {}
    execution_contract_ok = _execution_contract_ok(report)
    checks: dict[str, dict[str, object]] = {
        "process_succeeded": {
            "actual": int(exit_code),
            "expected": 0,
            "operator": "eq",
            "passed": int(exit_code) == 0,
        },
        "production_execution_contract": {
            "actual": execution_contract_ok,
            "expected": True,
            "operator": "eq",
            "passed": execution_contract_ok,
        },
    }
    measurements = {
        "min_timed_pairs": _nested_number(trace, "coverage", "timed_pair_count"),
        "min_peak_tracks_per_stream": _nested_number(
            trace, "coverage", "peak_tracks_per_stream"
        ),
        "min_overlap_pairs_iou_0_25": _nested_number(
            trace, "coverage", "overlap_pairs_iou_0_25"
        ),
        "min_overlap_pairs_iou_0_50": _nested_number(
            trace, "coverage", "overlap_pairs_iou_0_50"
        ),
        "min_peak_face_batch_size": _nested_number(
            trace, "coverage", "peak_face_batch_size"
        ),
        "min_face_candidate_pairs": _nested_number(
            trace, "coverage", "face_candidate_pair_count"
        ),
        "min_pipeline_pairs_per_second": _nested_number(
            report, "pipeline_pairs_per_second"
        ),
        "min_target_candidate_frames": _nested_number_sum(
            report,
            "identity_outcomes",
            "target_candidate_frames_by_stream",
        ),
        "min_target_accepted_frames": _nested_number_sum(
            report,
            "identity_outcomes",
            "target_accepted_frames_by_stream",
        ),
        "min_target_accepted_tracks": _nested_number_sum(
            report,
            "identity_outcomes",
            "target_accepted_track_counts_by_stream",
        ),
        "max_cycle_p95_ms": _nested_number(report, "cycle_ms", "p95_ms"),
        "max_process_rss_mib": _nested_number(
            report, "profile", "telemetry_summary", "process_rss_mib", "max"
        ),
        "min_memory_available_mib": _nested_number(
            report, "profile", "telemetry_summary", "memory_available_mib", "min"
        ),
        "max_gpu_temp_c": _nested_number(
            report, "profile", "telemetry_summary", "gpu_temp_c", "max"
        ),
    }
    for name, raw_threshold in configured.items():
        threshold = float(raw_threshold)
        actual = measurements.get(str(name))
        operator = "le" if str(name).startswith("max_") else "ge"
        passed = actual is not None and (
            actual <= threshold if operator == "le" else actual >= threshold
        )
        checks[str(name)] = {
            "actual": actual,
            "expected": threshold,
            "operator": operator,
            "passed": passed,
        }
    return {
        "requirements_configured": bool(configured),
        "passed": all(bool(check["passed"]) for check in checks.values()),
        "checks": checks,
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
            _execution_contract_ok(report) for report in reports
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
    parser.add_argument(
        "--enforce-gates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Exit nonzero after saving the report when a run, production-contract, "
            "scene-coverage, performance, or resource gate fails."
        ),
    )
    parser.add_argument(
        "--print-full-report",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print the complete JSON evidence instead of the concise terminal summary.",
    )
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
                    trace = _trace_summary(pair_log_path if args.profile else None)
                    qualification = _qualification(
                        requirements=workload.get("requirements"),
                        exit_code=completed.returncode,
                        report=report,
                        trace=trace,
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
                            "trace": trace,
                            "qualification": qualification,
                        }
                    )
                    print(
                        f"{workload['name']} {face_path} run {run_index}: exit={completed.returncode} "
                        f"qualified={qualification['passed']} "
                        f"duration={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
    qualification_passed = bool(run_records) and all(
        bool((record.get("qualification") or {}).get("passed"))
        for record in run_records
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
        "gates_enforced": bool(args.enforce_gates),
        "qualification": {
            "passed": qualification_passed,
            "failed_runs": [
                {
                    "workload": record.get("workload"),
                    "face_path": record.get("effective_face_path"),
                    "run_index": record.get("run_index"),
                    "checks": (record.get("qualification") or {}).get("checks"),
                }
                for record in run_records
                if not bool((record.get("qualification") or {}).get("passed"))
            ],
        },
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
            "Configured gates are regression bounds, not an optimization decision rule: a change is worth keeping only when total benefit outweighs complexity and it introduces no meaningful quality, stability, memory, or maintenance drawback.",
        ],
    }
    return result


def _console_summary(result: dict[str, object], output: Path) -> dict[str, object]:
    runs = result.get("runs")
    run_summaries: list[dict[str, object]] = []
    for run in runs if isinstance(runs, list) else []:
        if not isinstance(run, dict):
            continue
        trace = run.get("trace") if isinstance(run.get("trace"), dict) else {}
        qualification = (
            run.get("qualification")
            if isinstance(run.get("qualification"), dict)
            else {}
        )
        checks = (
            qualification.get("checks")
            if isinstance(qualification.get("checks"), dict)
            else {}
        )
        run_summaries.append(
            {
                "workload": run.get("workload"),
                "face_path": run.get("effective_face_path"),
                "run_index": run.get("run_index"),
                "process_exit_code": run.get("exit_code"),
                "qualified": qualification.get("passed"),
                "duration_seconds": run.get("duration_seconds"),
                "coverage": trace.get("coverage"),
                "failed_checks": {
                    name: check
                    for name, check in checks.items()
                    if isinstance(check, dict) and check.get("passed") is not True
                },
            }
        )
    return {
        "qualification": result.get("qualification"),
        "service": result.get("service"),
        "runs": run_summaries,
        "comparison": result.get("comparison"),
        "full_report": str(output),
    }


def main() -> None:
    args = _arguments()
    result = run(args)
    output = args.output or args.output_dir / "comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    terminal_result = result if args.print_full_report else _console_summary(result, output)
    print(json.dumps(terminal_result, indent=2))
    print(f"\nSaved {output}")
    if args.enforce_gates and not bool(
        (result.get("qualification") or {}).get("passed")
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
