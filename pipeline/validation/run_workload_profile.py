"""Run the named easy and hard workloads through production replay.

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
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = ROOT / "pipeline"
SRC = PIPELINE_ROOT / "src"
for path in (ROOT, PIPELINE_ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smartcampus.runtime.inference_batch import (  # noqa: E402
    DEFERRED_RECOGNITION_BATCH_SIZE,
    PRODUCTION_BATCH_EXECUTION_CONTRACT,
)
from smartcampus.passage.production_profile import (  # noqa: E402
    PRODUCTION_PASSAGE_MODE,
    PRODUCTION_PASSAGE_PROFILE_SHA256,
)
from smartcampus.runtime_provenance import compare_runtime_provenance  # noqa: E402
from smartcampus.runtime.recorder_status import read_recorder_status  # noqa: E402
from smartcampus.jetson_performance import DEFAULT_HELPER, HELPER_ENV  # noqa: E402

# Keep workload profiling on the same recorded-video path used by direct replay.
BENCHMARK = PIPELINE_ROOT / "validation" / "run_production_replay.py"
JETSON_RECLAIM_SETTLE_SECONDS = 3.0
_NVP_MODEL_PROFILES = {
    "25w": {"mode_id": 1, "label_tokens": ("25W",)},
    "maxn-super": {"mode_id": 2, "label_tokens": ("MAXN_SUPER", "MAXN SUPER")},
}


def _performance_helper() -> Path:
    configured = os.environ.get(HELPER_ENV, "").strip()
    return Path(configured) if configured else DEFAULT_HELPER

_REQUIREMENT_KEYS = {
    "min_timed_pairs",
    "min_peak_tracks_per_stream",
    "min_overlap_pairs_iou_0_25",
    "min_overlap_pairs_iou_0_50",
    "min_peak_face_batch_size",
    "min_face_candidate_pairs",
    "min_pipeline_pairs_per_second",
    "min_body_reid_active_pairs",
    "min_body_reid_embedded_images",
    "min_target_candidate_frames",
    "min_target_accepted_frames",
    "min_target_accepted_tracks",
    "max_cycle_p95_ms",
    "max_cadence_overrun_ratio",
    "max_body_reid_prepare_p95_ms",
    "max_body_reid_inference_p95_ms",
    "max_body_reid_peak_pending",
    "max_body_reid_dropped_stale",
    "max_body_reid_dropped_capacity",
    "max_process_rss_mib",
    "max_process_pss_mib",
    "min_memory_available_mib",
    "max_gpu_temp_c",
    "max_board_power_w",
}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_state(root: Path = ROOT) -> dict[str, object]:
    """Describe source control without treating deploy drift as benchmark drift.

    Git cleanliness and runtime-input equivalence are intentionally separate:
    replay provenance hashes the code/config/artifacts actually executed, while
    this records whether the checkout itself has local edits.
    """

    git_dir = root / ".git"
    if not git_dir.exists():
        return {"available": False, "reason": "not a Git checkout"}

    def run_git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
            text=True,
            timeout=5.0,
        )

    try:
        head = run_git("rev-parse", "HEAD")
        branch = run_git("branch", "--show-current")
        status = run_git("status", "--porcelain=v1", "--untracked-files=all")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": str(exc)}
    if head.returncode != 0 or status.returncode != 0:
        return {
            "available": False,
            "reason": (head.stderr or status.stderr or "git query failed").strip(),
        }
    status_lines = [line for line in status.stdout.splitlines() if line.strip()]
    return {
        "available": True,
        "head": head.stdout.strip() or None,
        "branch": (branch.stdout.strip() or None) if branch.returncode == 0 else None,
        "dirty": bool(status_lines),
        "status": status_lines,
        "note": (
            "Git dirty state is recorded independently from per-run runtime provenance; "
            "runtime provenance decides whether compared variants executed equivalent inputs."
        ),
    }


def _service_states() -> dict[str, str]:
    services = (
        "smartcampus-engine.service",
        "smartcampus-recorder.service",
        "smartcampus-telemetry.service",
        "smartcampus-remote.service",
        "smartcampus-terminal.service",
    )
    if not Path("/run/systemd/system").exists():
        return {service: "unmanaged" for service in services}
    states: dict[str, str] = {}
    for service in services:
        try:
            completed = subprocess.run(
                ["systemctl", "--user", "show", service, "-p", "ActiveState", "--value"],
                capture_output=True,
                check=False,
                text=True,
                timeout=3.0,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            states[service] = f"error:{type(exc).__name__}"
            continue
        states[service] = (completed.stdout.strip() or "unknown") if completed.returncode == 0 else "error"
    return states


def _production_runtime_health(*, wait_seconds: float = 45.0) -> dict[str, object]:
    if not Path("/run/systemd/system").exists():
        return {"status": "unmanaged", "checked": False}
    command = [
        sys.executable,
        str(ROOT / "jetson" / "services" / "check_production_runtime.py"),
        "--wait-seconds",
        str(float(wait_seconds)),
        "--json",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=max(10.0, float(wait_seconds) + 15.0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "failed", "checked": True, "error": str(exc)}
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError:
        report = {
            "status": "failed",
            "error": (completed.stderr or completed.stdout or "invalid health JSON").strip(),
        }
    if not isinstance(report, dict):
        report = {"status": "failed", "error": "health output was not an object"}
    report = dict(report)
    report["checked"] = True
    report["exit_code"] = completed.returncode
    return report


def _input_hashes(args: argparse.Namespace) -> dict[str, object]:
    tracker = None if args.tracker_config is None else Path(args.tracker_config)
    return {
        "manifest_sha256": _sha256(Path(args.manifest)),
        "config_sha256": _sha256(Path(args.config)),
        "registry_sha256": _sha256(Path(args.registry)),
        "tracker_config_sha256": None if tracker is None else _sha256(tracker),
    }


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
    # PowerShell/Windows tooling commonly emits a UTF-8 BOM.  Accept it at the
    # validation boundary so a portable manifest does not fail only after the
    # Jetson service has been stopped for an offline replay.
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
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
        passage_ground_truth = (
            None
            if entry.get("passage_ground_truth") in {None, ""}
            else _resolve_path(str(entry["passage_ground_truth"]), manifest_path=path)
        )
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
                "passage_ground_truth": passage_ground_truth,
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


def _assert_recorder_allows_engine_outage(status: dict[str, object] | None) -> None:
    """Refuse offline profiling while independent validation capture can be harmed."""
    if not status:
        raise RuntimeError("recorder status is unavailable or stale; refusing offline profiling")
    nested = status.get("validation_audit")
    audit = nested if isinstance(nested, dict) else {}
    active = bool(audit.get("active", status.get("validation_audit_active", False)))
    in_scope = bool(
        audit.get(
            "current_time_in_scope",
            status.get("validation_audit_current_time_in_scope", False),
        )
    )
    if active:
        raise RuntimeError("refusing offline profiling while a validation audit is active")
    if in_scope:
        raise RuntimeError(
            "refusing offline profiling during the validation-audit collection window"
        )


def _wait_for_jetson_cuda_reclaim() -> None:
    """Let Jetson unified-memory/CUDA teardown finish between fresh owners.

    The 8 GiB production device can report the old process as exited before
    NvMap/CUDA allocations are fully reclaimable. Back-to-back model owners
    reproduced late TensorRT/AdaFace OOMs; a three-second device-local settle
    reliably restored several GiB of available memory. This is benchmark-only
    latency and must never be added to the production frame loop.
    """

    if Path("/etc/nv_tegra_release").is_file():
        time.sleep(JETSON_RECLAIM_SETTLE_SECONDS)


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
        _assert_recorder_allows_engine_outage(read_recorder_status(max_age_seconds=15.0))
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
        _wait_for_jetson_cuda_reclaim()
        return self

    def __exit__(self, _exc_type: object, exc: object, traceback: object) -> None:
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


def _query_nvpmodel() -> dict[str, object]:
    helper = _performance_helper()
    completed = subprocess.run(
        ["sudo", "-n", str(helper), "power-query"],
        capture_output=True,
        check=False,
        text=True,
        timeout=6.0,
    )
    if completed.returncode != 0:
        output = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RuntimeError(
            "Jetson performance helper power-query failed: "
            + (output or f"exit {completed.returncode}")
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Jetson performance helper returned invalid power-query JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("mode_id"), int):
        raise RuntimeError("Jetson performance helper returned incomplete power-query state")
    return payload


def _set_nvpmodel_mode(mode_id: int) -> dict[str, object]:
    helper = _performance_helper()
    completed = subprocess.run(
        [
            "sudo",
            "-n",
            str(helper),
            "power-set",
            "--mode-id",
            str(int(mode_id)),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=20.0,
    )
    if completed.returncode != 0:
        output = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
        )
        raise RuntimeError(
            "Jetson performance helper power-set failed: "
            + (output or f"exit {completed.returncode}")
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Jetson performance helper returned invalid power-set JSON") from exc
    if not isinstance(payload, dict) or payload.get("mode_id") != int(mode_id):
        raise RuntimeError("Jetson performance helper returned incomplete power-set state")
    return payload


class _NvpmodelGuard:
    """Temporarily select one known Orin Nano Super power mode and restore it."""

    def __init__(self, *, profile: str) -> None:
        self.profile = str(profile)
        self.before: dict[str, object] | None = None
        self.active: dict[str, object] | None = None
        self.after: dict[str, object] | None = None
        self.changed = False
        self.restored = False

    def __enter__(self) -> "_NvpmodelGuard":
        if self.profile == "current":
            helper = _performance_helper()
            if helper.is_file():
                try:
                    self.before = _query_nvpmodel()
                    self.active = dict(self.before)
                except RuntimeError as exc:
                    self.before = {"available": False, "reason": str(exc)}
                    self.active = dict(self.before)
            return self
        if self.profile not in _NVP_MODEL_PROFILES:
            raise ValueError(f"unknown nvpmodel profile: {self.profile}")
        helper = _performance_helper()
        if not helper.is_file():
            raise RuntimeError(
                "--nvpmodel-profile requires the installed SmartCampus Jetson performance helper"
            )

        expected = _NVP_MODEL_PROFILES[self.profile]
        expected_mode = int(expected["mode_id"])
        self.before = _query_nvpmodel()
        try:
            if int(self.before["mode_id"]) != expected_mode:
                self.changed = True
                _set_nvpmodel_mode(expected_mode)
            self.active = _query_nvpmodel()
            self._verify_expected(self.active)
        except Exception:
            if self.changed:
                self._restore_original(best_effort=True)
            raise
        return self

    def __exit__(self, _exc_type: object, exc: object, traceback: object) -> None:
        if not self.changed:
            self.restored = True
            self.after = dict(self.active or self.before or {}) or None
            return
        self._restore_original(best_effort=False)

    def _verify_expected(self, snapshot: dict[str, object]) -> None:
        expected = _NVP_MODEL_PROFILES[self.profile]
        expected_mode = int(expected["mode_id"])
        actual_mode = snapshot.get("mode_id")
        if actual_mode != expected_mode:
            raise RuntimeError(
                f"nvpmodel mode verification failed: expected {expected_mode}, got {actual_mode}"
            )
        label = str(snapshot.get("label") or "").upper()
        tokens = tuple(str(token).upper() for token in expected["label_tokens"])
        if not label or not any(token in label for token in tokens):
            raise RuntimeError(
                f"nvpmodel label verification failed for {self.profile}: {snapshot.get('label')!r}"
            )

    def _restore_original(self, *, best_effort: bool) -> None:
        if self.before is None:
            return
        original_mode = int(self.before["mode_id"])
        try:
            _set_nvpmodel_mode(original_mode)
            self.after = _query_nvpmodel()
            if self.after.get("mode_id") != original_mode:
                raise RuntimeError(
                    f"nvpmodel restore verification failed: expected {original_mode}, "
                    f"got {self.after.get('mode_id')}"
                )
            self.restored = True
        except Exception:
            self.restored = False
            if not best_effort:
                raise

    def summary(self) -> dict[str, object]:
        return {
            "requested_profile": self.profile,
            "before": self.before,
            "active": self.active,
            "after": self.after,
            "changed": self.changed,
            "restored": self.restored,
        }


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


def _pose_flicker_summary(records: list[dict[str, object]]) -> dict[str, object]:
    """Measure bounded pose-availability gaps on continuously visible eligible tracks.

    Production replay fixes stream A as inside and B as outside. The inside
    close-person gate is the direct bottom-edge gate used by the live pose
    scheduler. This intentionally excludes indirect rear-neighbor eligibility,
    so the metric stays conservative and reproducible from the pair log alone.
    A tracker disappearance or a step outside the direct gate splits the run and
    can never be counted as pose flicker.
    """

    inside_floor_ratio = 0.99
    by_track: dict[tuple[int, int], list[tuple[int, float, bool]]] = {}
    for record in records:
        pair_index = record.get("pair_index")
        if not isinstance(pair_index, int):
            continue
        streams = record.get("streams")
        captures = record.get("capture_positions")
        batch_input = record.get("model_batch_input")
        if not isinstance(streams, list) or not isinstance(captures, list):
            continue
        frame_specs = (
            batch_input.get("frame_specs")
            if isinstance(batch_input, dict)
            else None
        )
        for stream_index, stream in enumerate(streams):
            if not isinstance(stream, dict) or stream_index >= len(captures):
                continue
            capture = captures[stream_index]
            if not isinstance(capture, dict):
                continue
            time_ms = capture.get("time_ms")
            if not isinstance(time_ms, (int, float)):
                continue
            frame_height: float | None = None
            if isinstance(frame_specs, list) and stream_index < len(frame_specs):
                spec = frame_specs[stream_index]
                shape = spec.get("shape") if isinstance(spec, dict) else None
                if isinstance(shape, list) and shape and isinstance(shape[0], (int, float)):
                    frame_height = float(shape[0])
            tracks = stream.get("tracks")
            if not isinstance(tracks, list):
                continue
            for track in tracks:
                if not isinstance(track, dict):
                    continue
                track_id = track.get("track_id")
                bbox = track.get("bbox")
                if not isinstance(track_id, int) or not (
                    isinstance(bbox, list) and len(bbox) == 4
                ):
                    continue
                eligible = stream_index != 0
                if stream_index == 0 and frame_height is not None:
                    eligible = float(bbox[3]) >= inside_floor_ratio * frame_height
                if not eligible:
                    continue
                by_track.setdefault((stream_index, track_id), []).append(
                    (pair_index, float(time_ms), track.get("pose_keypoints") is not None)
                )

    gaps: list[dict[str, object]] = []
    for (stream_index, track_id), rows in by_track.items():
        rows.sort(key=lambda row: row[0])
        segment: list[tuple[int, float, bool]] = []
        segments: list[list[tuple[int, float, bool]]] = []
        for row in rows:
            if segment and row[0] != segment[-1][0] + 1:
                segments.append(segment)
                segment = []
            segment.append(row)
        if segment:
            segments.append(segment)
        for segment in segments:
            index = 0
            while index < len(segment):
                if segment[index][2]:
                    index += 1
                    continue
                end = index
                while end < len(segment) and not segment[end][2]:
                    end += 1
                if index > 0 and end < len(segment) and segment[index - 1][2] and segment[end][2]:
                    before = segment[index - 1]
                    after = segment[end]
                    gaps.append(
                        {
                            "stream_index": stream_index,
                            "track_id": track_id,
                            "missing_pair_count": end - index,
                            "gap_ms": round(after[1] - before[1], 3),
                            "before_pair_index": before[0],
                            "after_pair_index": after[0],
                        }
                    )
                index = end

    gaps.sort(key=lambda gap: float(gap["gap_ms"]), reverse=True)
    return {
        "bounded_gap_count": len(gaps),
        "max_gap_ms": None if not gaps else max(float(gap["gap_ms"]) for gap in gaps),
        "max_missing_pair_count": (
            0 if not gaps else max(int(gap["missing_pair_count"]) for gap in gaps)
        ),
        "direct_inside_floor_ratio": inside_floor_ratio,
        "largest_gaps": gaps[:10],
    }


def _trace_summary(path: Path | None) -> dict[str, object]:
    if path is None or not path.is_file():
        return {"available": False}
    records: list[dict[str, object]] = []
    telemetry_samples: list[dict[str, object]] = []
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
            elif isinstance(record, dict) and record.get("record_type") == "telemetry":
                sample = record.get("sample")
                if isinstance(sample, dict):
                    telemetry_samples.append(sample)
            elif isinstance(record, dict) and record.get("record_type") == "run_end":
                terminal_record = record
    slowest = sorted(
        records,
        key=lambda record: float(record.get("full_pair_ms") or 0.0),
        reverse=True,
    )[:10]
    slowest_pipeline = sorted(
        records,
        key=lambda record: float(
            record.get("production_cycle_ms") or record.get("pipeline_ms") or 0.0
        ),
        reverse=True,
    )[:10]
    if not telemetry_samples and terminal_record is not None:
        legacy_samples = terminal_record.get("telemetry_samples") or []
        telemetry_samples = [sample for sample in legacy_samples if isinstance(sample, dict)]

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
    body_reid_batch_sizes: list[float] = []
    body_reid_times: list[float] = []
    body_reid_prepare_times: list[float] = []
    body_reid_peak_pending = 0
    stage_cpu_samples: dict[str, dict[str, list[float]]] = {}
    stage_core_counts: dict[str, dict[int, int]] = {}
    stage_thread_counts: dict[str, dict[int, int]] = {}

    def collect_stage_trace(trace_name: str, trace: object) -> None:
        segments = trace.get("segments") if isinstance(trace, dict) else None
        if not isinstance(segments, list):
            return
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            start = segment.get("from")
            end = segment.get("to")
            if not isinstance(start, str) or not isinstance(end, str):
                continue
            key = f"{trace_name}:{start}->{end}"
            values = stage_cpu_samples.setdefault(
                key,
                {
                    "wall_ms": [],
                    "process_cpu_ms": [],
                    "thread_cpu_ms": [],
                    "cpu_migrated": [],
                    "voluntary_context_switches": [],
                    "involuntary_context_switches": [],
                    "minor_faults": [],
                    "major_faults": [],
                },
            )
            for metric in values:
                value = segment.get(metric)
                if isinstance(value, bool):
                    values[metric].append(float(value))
                elif isinstance(value, (int, float)):
                    values[metric].append(float(value))
            core = segment.get("cpu_core_start")
            if isinstance(core, int):
                counts = stage_core_counts.setdefault(key, {})
                counts[core] = counts.get(core, 0) + 1
            native_thread_id = segment.get("native_thread_id")
            if isinstance(native_thread_id, int):
                counts = stage_thread_counts.setdefault(key, {})
                counts[native_thread_id] = counts.get(native_thread_id, 0) + 1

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
        body_reid_batch = record.get("body_reid_batch_size")
        body_reid_batch_sizes.append(
            float(body_reid_batch) if isinstance(body_reid_batch, (int, float)) else 0.0
        )
        body_reid_ms = record.get("body_reid_ms")
        if isinstance(body_reid_ms, (int, float)) and float(body_reid_ms) > 0.0:
            body_reid_times.append(float(body_reid_ms))
        body_reid_prepare_ms = record.get("body_reid_prepare_ms")
        if isinstance(body_reid_prepare_ms, (int, float)):
            body_reid_prepare_times.append(float(body_reid_prepare_ms))
        for field in ("body_reid_pending_before", "body_reid_pending_after"):
            pending = record.get(field)
            if isinstance(pending, (int, float)):
                body_reid_peak_pending = max(body_reid_peak_pending, int(pending))
        forensic = record.get("forensic_trace")
        if isinstance(forensic, dict):
            for trace_name in (
                "pair",
                "model_batch",
                "detector",
                "pose",
                "deferred_recognition",
                "adaface_owner",
            ):
                collect_stage_trace(trace_name, forensic.get(trace_name))
            pose_workers = forensic.get("pose_preprocess_workers")
            if isinstance(pose_workers, list):
                for trace in pose_workers:
                    collect_stage_trace("pose_preprocess_worker", trace)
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

    def summarize_pair(record: dict[str, object]) -> dict[str, object]:
        streams = record.get("streams") or []
        streams = streams if isinstance(streams, list) else []
        stream_dicts = [stream for stream in streams if isinstance(stream, dict)]
        return {
            "pair_index": record.get("pair_index"),
            "full_pair_ms": record.get("full_pair_ms"),
            "pipeline_ms": record.get("pipeline_ms"),
            "production_cycle_ms": record.get("production_cycle_ms"),
            "cadence_budget_ms": record.get("cadence_budget_ms"),
            "cadence_overrun_ms": record.get("cadence_overrun_ms"),
            "deferred_recognition": record.get("deferred_recognition"),
            "body_reid_prepare_ms": record.get("body_reid_prepare_ms"),
            "body_reid_added": record.get("body_reid_added"),
            "body_reid_ms": record.get("body_reid_ms"),
            "body_reid_batch_size": record.get("body_reid_batch_size"),
            "body_reid_pending_before": record.get("body_reid_pending_before"),
            "body_reid_pending_after": record.get("body_reid_pending_after"),
            "read_ms_by_stream": record.get("read_ms_by_stream"),
            "stage_sum_ms": record.get("stage_sum_ms"),
            "unattributed_pipeline_ms": record.get("unattributed_pipeline_ms"),
            "recognition_prepare_ms": record.get("recognition_prepare_ms"),
            "tracker_call_ms": record.get("tracker_call_ms"),
            "predict_breakdown_ms": record.get("predict_breakdown_ms"),
            "pose_decode_ms": record.get("pose_decode_ms"),
            "tracking_ms": record.get("tracking_ms"),
            "tracking_ms_by_stream": record.get("tracking_ms_by_stream"),
            "adaface_embed_ms": record.get("adaface_embed_ms"),
            "matching_ms": record.get("matching_ms"),
            "face_batch_size": record.get("face_batch_size"),
            "scrfd_ms_by_stream": [stream.get("scrfd_ms") for stream in stream_dicts],
            "quality_ms_by_stream": [stream.get("quality_ms") for stream in stream_dicts],
            "face_checks_by_stream": [stream.get("face_checks") for stream in stream_dicts],
            "candidate_count_by_stream": [
                stream.get("candidate_count") for stream in stream_dicts
            ],
            "streams": streams,
            "forensic_trace": record.get("forensic_trace"),
        }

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
            "body_reid_active_pair_count": sum(
                value > 0.0 for value in body_reid_batch_sizes
            ),
            "body_reid_batch_size": _aggregate(body_reid_batch_sizes),
            "body_reid_inference_ms": _aggregate(body_reid_times),
            "body_reid_prepare_ms": _aggregate(body_reid_prepare_times),
            "body_reid_peak_pending": body_reid_peak_pending,
            "maximum_person_box_iou": round(maximum_person_box_iou, 6),
            "overlap_pairs_iou_0_25": overlap_pairs_iou_0_25,
            "overlap_pairs_iou_0_50": overlap_pairs_iou_0_50,
            "pose_flicker": _pose_flicker_summary(timed_records),
        },
        "stage_cpu": {
            name: {
                metric: _aggregate(values)
                for metric, values in metrics.items()
            }
            | {
                "mean_process_cpu_per_wall": (
                    None
                    if not metrics["wall_ms"]
                    else round(
                        sum(metrics["process_cpu_ms"])
                        / max(1e-9, sum(metrics["wall_ms"])),
                        4,
                    )
                ),
                "mean_thread_cpu_per_wall": (
                    None
                    if not metrics["wall_ms"]
                    else round(
                        sum(metrics["thread_cpu_ms"])
                        / max(1e-9, sum(metrics["wall_ms"])),
                        4,
                    )
                ),
                "cpu_migration_ratio": (
                    None
                    if not metrics["cpu_migrated"]
                    else round(statistics.fmean(metrics["cpu_migrated"]), 4)
                ),
                "total_voluntary_context_switches": int(
                    sum(metrics["voluntary_context_switches"])
                ),
                "total_involuntary_context_switches": int(
                    sum(metrics["involuntary_context_switches"])
                ),
                "total_minor_faults": int(sum(metrics["minor_faults"])),
                "total_major_faults": int(sum(metrics["major_faults"])),
                "cpu_core_counts": {
                    str(core): count
                    for core, count in sorted(stage_core_counts.get(name, {}).items())
                },
                "native_thread_counts": {
                    str(thread_id): count
                    for thread_id, count in sorted(stage_thread_counts.get(name, {}).items())
                },
            }
            for name, metrics in sorted(stage_cpu_samples.items())
        },
        "terminal": (
            None
            if terminal_record is None
            else {
                "completed_normally": terminal_record.get("completed_normally"),
                "error": terminal_record.get("error"),
                "telemetry_sample_count": len(telemetry_samples),
                "tegrastats_line_count": len(
                    (terminal_record.get("tegrastats") or {}).get("lines") or []
                ),
                "telemetry": terminal_telemetry,
            }
        ),
        "slowest_pairs": [summarize_pair(record) for record in slowest],
        "slowest_pipeline_pairs": [
            summarize_pair(record) for record in slowest_pipeline
        ],
    }


def _execution_contract_ok(report: object) -> bool:
    if not isinstance(report, dict):
        return False
    contract = report.get("model_batch_contract")
    body_reid = report.get("body_reid")
    body_reid_contract_ok = isinstance(body_reid, dict)
    if body_reid_contract_ok and body_reid.get("enabled") is True:
        queue = body_reid.get("queue")
        owner = body_reid.get("execution_owner")
        runtime_name = body_reid.get("runtime_name")
        runtime_ok = isinstance(runtime_name, str) and bool(runtime_name.strip())
        if owner == "v32_passage":
            production_passage = report.get("production_passage")
            body_reid_contract_ok = bool(
                runtime_ok
                and queue is None
                and isinstance(production_passage, dict)
                and production_passage.get("runtime_mode") == PRODUCTION_PASSAGE_MODE
                and production_passage.get("runtime_profile_sha256")
                == PRODUCTION_PASSAGE_PROFILE_SHA256
            )
        elif owner == "shared_slack_queue":
            body_reid_contract_ok = bool(
                runtime_ok
                and isinstance(queue, dict)
                and queue.get("refresh_ms") == body_reid.get("refresh_ms")
                and queue.get("max_request_age_ms") == body_reid.get("max_request_age_ms")
                and queue.get("max_pending") == body_reid.get("max_pending")
            )
        else:
            body_reid_contract_ok = False
    passage = report.get("passage")
    passage_contract_ok = True
    if isinstance(passage, dict) and passage.get("enabled") is True:
        production_passage = report.get("production_passage")
        passage_contract_ok = bool(
            isinstance(production_passage, dict)
            and production_passage.get("runtime_mode") == PRODUCTION_PASSAGE_MODE
            and production_passage.get("runtime_profile_sha256")
            == PRODUCTION_PASSAGE_PROFILE_SHA256
        )
    return bool(
        report.get("pipeline_execution_contract")
        == PRODUCTION_BATCH_EXECUTION_CONTRACT
        and isinstance(contract, dict)
        and contract.get("contract_ok") is True
        and contract.get("adapter_name") == "offline-replay"
        and list(contract.get("stream_order") or []) == ["A", "B"]
        and body_reid_contract_ok
        and passage_contract_ok
    )


def _nested_number(payload: object, *path: str) -> float | None:
    value = payload
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _nested_number_sum(payload: object, *path: str) -> float | None:
    value = payload
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    if not isinstance(value, list):
        return None
    numeric: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return None
        converted = float(item)
        if not math.isfinite(converted):
            return None
        numeric.append(converted)
    return float(sum(numeric))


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
        "min_body_reid_active_pairs": _nested_number(
            report, "body_reid", "active_pair_count"
        ),
        "min_body_reid_embedded_images": _nested_number(
            report, "body_reid", "embedded_images"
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
        "max_cadence_overrun_ratio": _nested_number(
            report, "cadence", "overrun_ratio"
        ),
        "max_body_reid_prepare_p95_ms": _nested_number(
            report, "body_reid", "prepare_ms", "p95_ms"
        ),
        "max_body_reid_inference_p95_ms": _nested_number(
            report, "body_reid", "inference_ms", "p95_ms"
        ),
        "max_body_reid_peak_pending": _nested_number(
            report, "body_reid", "peak_pending"
        ),
        "max_body_reid_dropped_stale": _nested_number(
            report, "body_reid", "queue", "dropped_stale"
        ),
        "max_body_reid_dropped_capacity": _nested_number(
            report, "body_reid", "queue", "dropped_capacity"
        ),
        "max_process_rss_mib": _nested_number(
            report, "profile", "telemetry_summary", "process_rss_mib", "max"
        ),
        "max_process_pss_mib": _nested_number(
            report, "profile", "telemetry_summary", "process_pss_mib", "max"
        ),
        "min_memory_available_mib": _nested_number(
            report, "profile", "telemetry_summary", "memory_available_mib", "min"
        ),
        "max_gpu_temp_c": _nested_number(
            report, "profile", "telemetry_summary", "gpu_temp_c", "max"
        ),
        "max_board_power_w": _nested_number(
            report, "profile", "telemetry_summary", "board_power_w", "max"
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
    execution_passed = bool(
        checks["process_succeeded"]["passed"]
        and checks["production_execution_contract"]["passed"]
    )
    requirement_checks = [checks[str(name)] for name in configured]
    requirements_passed = bool(configured) and all(
        bool(check["passed"]) for check in requirement_checks
    )
    passed = execution_passed and requirements_passed
    status = (
        "qualified"
        if passed
        else "unqualified"
        if execution_passed and not configured
        else "failed"
    )
    return {
        "requirements_configured": bool(configured),
        "execution_passed": execution_passed,
        "requirements_passed": requirements_passed,
        "status": status,
        "passed": passed,
        "checks": checks,
    }


def _comparison(run_records: list[dict[str, object]]) -> dict[str, object]:
    groups: dict[str, list[dict[str, object]]] = {}
    for record in run_records:
        effective_face_path = str(
            record.get("effective_face_path") or record["face_path"]
        )
        gpu_profile = str(record.get("gpu_profile") or "boosted")
        key = f"{record['scene_class']}::{effective_face_path}"
        if gpu_profile != "boosted":
            key += f"::{gpu_profile}"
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
            "gpu_profile": str(records[0].get("gpu_profile") or "boosted"),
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
            "body_reid_active_pair_ratio": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "body_reid", "active_pair_ratio")]
                    if value is not None
                ]
            ),
            "body_reid_prepare_p95_ms": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "body_reid", "prepare_ms", "p95_ms")]
                    if value is not None
                ]
            ),
            "body_reid_inference_p95_ms": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "body_reid", "inference_ms", "p95_ms")]
                    if value is not None
                ]
            ),
            "body_reid_peak_pending": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "body_reid", "peak_pending")]
                    if value is not None
                ]
            ),
            "body_reid_embedded_images": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "body_reid", "embedded_images")]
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
            "max_board_power_w": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "profile", "telemetry_summary", "board_power_w", "max")]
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
            "max_process_pss_mib": _aggregate(
                [
                    value
                    for report in reports
                    for value in [_metric(report, "profile", "telemetry_summary", "process_pss_mib", "max")]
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
    default_config = ROOT / "config.json"
    default_output_dir = (
        ROOT
        / "output"
        / "validation"
        / "workload_profiles"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "pipeline" / "validation" / "production_workloads.json",
    )
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument(
        "--registry",
        type=Path,
        default=ROOT / "data" / "runtime" / "enrollment_registry.json",
    )
    parser.add_argument(
        "--tracker-config",
        type=Path,
        help=(
            "Optional tracker YAML override forwarded to the canonical replay. "
            "The detector, face path, and workload inputs remain unchanged."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument(
        "--workload-names",
        nargs="+",
        help="Run only these manifest names; by default all manifest workloads run.",
    )
    parser.add_argument(
        "--face-paths",
        nargs="+",
        choices=("production", "scrfd", "three-point-scrfd", "pose", "hybrid", "scene"),
        default=["production"],
    )
    parser.add_argument(
        "--face-scan-hz",
        type=float,
        default=10.0,
        help="Scene-face detector cadence per camera when --face-paths includes scene.",
    )
    parser.add_argument(
        "--face-scan-max-edge",
        type=int,
        default=320,
        help="Maximum YuNet scene-crop input edge when --face-paths includes scene.",
    )
    parser.add_argument(
        "--gpu-profiles",
        nargs="+",
        choices=(
            "balanced", "boosted", "adaptive", "adaptive-wmark", "adaptive-ondemand", "turbo",
            "maxn-gpu",
        ),
        default=["turbo"],
        help=(
            "Run the canonical full workload under the requested GPU clock profiles; "
            "boosted locks 816 MHz; adaptive variants test 816-918 MHz governors; "
            "turbo locks 918 MHz; maxn-gpu locks 1020 MHz and requires MAXN_SUPER."
        ),
    )
    parser.add_argument(
        "--cpu-max-khz",
        type=int,
        default=1_497_600,
        help="CPU maximum-frequency ceiling used by the reversible benchmark lease.",
    )
    parser.add_argument(
        "--nvpmodel-profile",
        choices=("current", "25w", "maxn-super"),
        default="current",
        help=(
            "Temporarily select a known Orin Nano Super nvpmodel profile for the whole "
            "benchmark and restore the exact prior mode afterward. 'maxn-super' is an "
            "experimental CPU-headroom probe; the SmartCampus GPU lease still applies "
            "the requested GPU profile. The 1020 MHz maxn-gpu profile is only valid "
            "with MAXN_SUPER."
        ),
    )
    parser.add_argument("--runs-per-workload", type=int, default=1)
    parser.add_argument("--sample-fps", type=float, default=0.0)
    parser.add_argument("--warmup-pairs", type=int, default=15)
    parser.add_argument("--max-pairs", type=int, default=600)
    parser.add_argument("--target-label")
    parser.add_argument(
        "--passage-successor-model",
        type=Path,
        help=(
            "Optional feature-only passage checkpoint forwarded to every canonical replay "
            "as a shadow. Per-workload passage_ground_truth may be supplied in the manifest."
        ),
    )
    parser.add_argument(
        "--deferred-recognition-batch-size",
        type=int,
        default=DEFERRED_RECOGNITION_BATCH_SIZE,
        help=(
            "Deferred AdaFace batch serviced after each replay model batch. "
            "The default matches live production B2; B1-B4 can be compared without changing production."
        ),
    )
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--pose-max-nose-offset-ratio", type=float)
    parser.add_argument("--pose-max-calibration-disagreement-ratio", type=float)
    parser.add_argument(
        "--topdown-pose",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override the shared top-down pose stage for architecture comparisons. "
            "Leave unset to use production config; --no-topdown-pose measures a "
            "genuinely pose-free detector/tracker/face path."
        ),
    )
    parser.add_argument(
        "--telemetry-interval",
        type=float,
        default=0.05,
        help=(
            "Asynchronous forensic host sampling interval in seconds. Pair/stage wall and CPU clocks are recorded "
            "separately on every cycle, so this sampler is for resource correlation rather than stage timing."
        ),
    )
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
    if args.deferred_recognition_batch_size < 0:
        parser.error("--deferred-recognition-batch-size cannot be negative")
    if args.face_scan_hz <= 0.0 or args.face_scan_max_edge <= 0:
        parser.error("scene face scan cadence and max edge must be positive")
    return args


def _replay_command(
    *,
    args: argparse.Namespace,
    workload: dict[str, object],
    gpu_profile: str,
    face_path: str,
    report_path: Path,
    pair_log_path: Path,
) -> list[str]:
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
        "--gpu-profile",
        gpu_profile,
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
        "--cpu-max-khz",
        str(args.cpu_max_khz),
        "--deferred-recognition-batch-size",
        str(args.deferred_recognition_batch_size),
        "--summary-only",
        "--output",
        str(report_path),
    ]
    if face_path == "scene":
        command.extend(
            [
                "--face-scan-hz",
                str(args.face_scan_hz),
                "--face-scan-max-edge",
                str(args.face_scan_max_edge),
            ]
        )
    elif face_path == "scrfd":
        # Canonical PAD-enabled SCRFD comparison must keep detector work out of
        # the mandatory A+B camera batch.  The replay rejects synchronous
        # SCRFD+PAD, so make the production-valid scheduling mode implicit here
        # instead of requiring a second easy-to-forget profiler flag.
        command.append("--deferred-face-search")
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
    if set(getattr(args, "gpu_profiles", [])) == {"balanced", "boosted"}:
        command.append("--require-gpu-profile")
    command.append(
        "--performance-lease"
        if args.performance_lease
        else "--no-performance-lease"
    )
    if args.target_label:
        command.extend(["--target-label", args.target_label])
    passage_successor_model = getattr(args, "passage_successor_model", None)
    if passage_successor_model is not None:
        command.extend(["--passage-successor-model", str(passage_successor_model)])
    passage_ground_truth = workload.get("passage_ground_truth")
    if passage_ground_truth is not None:
        command.extend(["--passage-ground-truth", str(passage_ground_truth)])
    if args.tracker_config is not None:
        command.extend(["--tracker-config", str(args.tracker_config)])
    if args.calibration_json:
        command.extend(["--calibration-json", str(args.calibration_json)])
    if args.pose_max_nose_offset_ratio is not None:
        command.extend(
            [
                "--pose-max-nose-offset-ratio",
                str(args.pose_max_nose_offset_ratio),
            ]
        )
    if args.pose_max_calibration_disagreement_ratio is not None:
        command.extend(
            [
                "--pose-max-calibration-disagreement-ratio",
                str(args.pose_max_calibration_disagreement_ratio),
            ]
        )
    if args.topdown_pose is not None:
        command.append("--topdown-pose" if args.topdown_pose else "--no-topdown-pose")
    return command


def _run_variant(
    *,
    args: argparse.Namespace,
    workload: dict[str, object],
    gpu_profile: str,
    face_path: str,
    run_index: int,
) -> dict[str, object]:
    profile_stem = "" if gpu_profile == "boosted" else f"__{gpu_profile}"
    stem = (
        f"{workload['name']}__{face_path.replace('-', '_')}"
        f"{profile_stem}__run{run_index:02d}"
    )
    report_path = args.output_dir / f"{stem}.json"
    pair_log_path = args.output_dir / f"{stem}.pairs.jsonl"
    stdout_path = args.output_dir / f"{stem}.stdout.log"
    stderr_path = args.output_dir / f"{stem}.stderr.log"
    command = _replay_command(
        args=args,
        workload=workload,
        gpu_profile=gpu_profile,
        face_path=face_path,
        report_path=report_path,
        pair_log_path=pair_log_path,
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
    _wait_for_jetson_cuda_reclaim()
    duration_seconds = round(time.monotonic() - started, 3)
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
    actual_gpu_profile = gpu_profile
    if isinstance(report, dict) and isinstance(report.get("gpu_profile"), dict):
        actual_gpu_profile = str(
            report["gpu_profile"].get("actual_profile")
            or report["gpu_profile"].get("requested_profile")
            or gpu_profile
        )
    trace = _trace_summary(pair_log_path if args.profile else None)
    qualification = _qualification(
        requirements=workload.get("requirements"),
        exit_code=completed.returncode,
        report=report,
        trace=trace,
    )
    record = {
        "workload": workload["name"],
        "scene_class": workload["scene_class"],
        "face_path": face_path,
        "effective_face_path": effective_face_path,
        "gpu_profile": gpu_profile,
        "gpu_profile_actual": actual_gpu_profile,
        "run_index": run_index,
        "exit_code": completed.returncode,
        "duration_seconds": duration_seconds,
        "command": command,
        "report_path": str(report_path),
        "pair_log_path": str(pair_log_path) if args.profile else None,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "report": report,
        "trace": trace,
        "qualification": qualification,
    }
    print(
        f"{workload['name']} {face_path} {gpu_profile} "
        f"run {run_index}: exit={completed.returncode} "
        f"qualification={qualification['status']} "
        f"duration={duration_seconds:.1f}s",
        flush=True,
    )
    return record


def _gpu_profile_order(profiles: list[str], run_index: int) -> list[str]:
    requested = list(dict.fromkeys(profiles))
    if set(requested) != {"balanced", "boosted"}:
        return requested
    return (
        ["balanced", "boosted"]
        if run_index % 2 == 1
        else ["boosted", "balanced"]
    )


def _gpu_sensitivity_evidence(
    balanced_report: dict[str, object],
    boosted_report: dict[str, object],
) -> dict[str, object]:
    mismatches: list[str] = []

    def metadata(report: dict[str, object]) -> dict[str, object]:
        value = report.get("run_metadata")
        return value if isinstance(value, dict) else {}

    def state(report: dict[str, object]) -> dict[str, object]:
        value = report.get("gpu_profile")
        return value if isinstance(value, dict) else {}

    def snapshot(report: dict[str, object], phase: str) -> dict[str, object]:
        value = state(report).get(phase)
        return value if isinstance(value, dict) else {}

    for label, report, expected_profile, expected_clock in (
        ("balanced", balanced_report, "balanced", 612),
        ("boosted", boosted_report, "boosted", 816),
    ):
        profile_state = state(report)
        expected_values = {
            "requested_profile": expected_profile,
            "actual_profile": expected_profile,
            "requested_clock_mhz": expected_clock,
            "actual_clock_mhz": expected_clock,
            "clock_mhz_at_timed_start": expected_clock,
            "clock_mhz_at_timed_end": expected_clock,
            "reached_at_timed_end": True,
            "timed_interval_verified": True,
            "verification_required": True,
            "emc_locked_at_timed_start": True,
            "emc_locked_at_timed_end": True,
        }
        for field, expected in expected_values.items():
            if profile_state.get(field) != expected:
                mismatches.append(f"{label} GPU profile {field} differs")
        if report.get("completed_normally") is not True:
            mismatches.append(f"{label} run did not complete normally")
        if profile_state.get("reached_before_timed") is not True:
            mismatches.append(f"{label} GPU profile was not verified before timed inference")
        if profile_state.get("emc_locked") is not True:
            mismatches.append(f"{label} EMC lock was not verified")
        if not profile_state.get("cpu_governors"):
            mismatches.append(f"{label} CPU governor state was not captured")
        if not profile_state.get("cpu_max_mhz"):
            mismatches.append(f"{label} CPU max-frequency state was not captured")
        timed_start = snapshot(report, "timed_start")
        timed_end = snapshot(report, "timed_end")
        for phase, timed_snapshot in (("start", timed_start), ("end", timed_end)):
            if timed_snapshot.get("gpu_clock_mhz") != expected_clock:
                mismatches.append(f"{label} timed {phase} GPU clock differs")
            if timed_snapshot.get("emc_locked") is not True:
                mismatches.append(f"{label} timed {phase} EMC lock was not verified")
            if not isinstance(timed_snapshot.get("emc_clock_mhz"), (int, float)):
                mismatches.append(f"{label} timed {phase} EMC clock was not captured")
            if not timed_snapshot.get("cpu_governors"):
                mismatches.append(f"{label} timed {phase} CPU state was not captured")
            if not timed_snapshot.get("cpu_max_mhz"):
                mismatches.append(
                    f"{label} timed {phase} CPU max-frequency state was not captured"
                )
        if timed_start.get("emc_clock_mhz") != timed_end.get("emc_clock_mhz"):
            mismatches.append(f"{label} EMC clock changed during timed inference")
        if timed_start.get("cpu_governors") != timed_end.get("cpu_governors"):
            mismatches.append(f"{label} CPU governors changed during timed inference")
        if timed_start.get("cpu_max_mhz") != timed_end.get("cpu_max_mhz"):
            mismatches.append(f"{label} CPU max frequencies changed during timed inference")

    balanced_metadata = metadata(balanced_report)
    boosted_metadata = metadata(boosted_report)
    provenance_comparison = compare_runtime_provenance(
        balanced_metadata.get("runtime_provenance"),
        boosted_metadata.get("runtime_provenance"),
    )
    if provenance_comparison.get("status") != "equivalent":
        reason = provenance_comparison.get("reason") or "runtime provenance differs"
        mismatches.append(f"runtime provenance is not equivalent: {reason}")
    for field in ("detector_model", "detector_task", "workload", "face_path"):
        if balanced_report.get(field) != boosted_report.get(field):
            mismatches.append(f"{field} differs")

    def video_digests(value: object) -> list[object]:
        if not isinstance(value, list):
            return []
        return [item.get("sha256") if isinstance(item, dict) else None for item in value]

    balanced_digests = video_digests(balanced_report.get("input_videos"))
    boosted_digests = video_digests(boosted_report.get("input_videos"))
    if (
        not balanced_digests
        or not all(isinstance(value, str) and value for value in balanced_digests)
        or balanced_digests != boosted_digests
    ):
        mismatches.append("input video digests differ or are missing")

    sampling_fields = (
        "warmup_pairs",
        "timed_pairs",
        "sample_every",
        "requested_sample_fps",
        "effective_sample_fps",
        "tracker_frame_rates",
    )
    for field in sampling_fields:
        left = balanced_report.get(field)
        right = boosted_report.get(field)
        if left != right:
            mismatches.append(f"sampling {field} differs")
    for label, report in (("balanced", balanced_report), ("boosted", boosted_report)):
        timed_pairs = report.get("timed_pairs")
        cycle = report.get("cycle_ms")
        accounting = report.get("frame_accounting")
        if not isinstance(timed_pairs, int) or timed_pairs <= 0:
            mismatches.append(f"{label} timed pair count is incomplete")
        if not isinstance(cycle, dict) or cycle.get("count") != timed_pairs:
            mismatches.append(f"{label} cycle timing count does not equal timed pairs")
        expected_accounting = {
            "processed_pairs": report.get("warmup_pairs", 0) + report.get("timed_pairs", 0),
            "warmup_pairs": report.get("warmup_pairs"),
            "timed_pairs": report.get("timed_pairs"),
            "sample_every_by_stream": report.get("sample_every"),
        }
        if not isinstance(accounting, dict) or any(
            accounting.get(field) != expected for field, expected in expected_accounting.items()
        ):
            mismatches.append(f"{label} frame accounting does not match sampling")
    for phase in ("timed_start", "timed_end"):
        for field in ("emc_clock_mhz", "cpu_governors", "cpu_max_mhz"):
            if snapshot(balanced_report, phase).get(field) != snapshot(
                boosted_report, phase
            ).get(field):
                mismatches.append(f"{phase} {field} differs")

    balanced_cycle = balanced_report.get("cycle_ms")
    boosted_cycle = boosted_report.get("cycle_ms")
    balanced_mean = balanced_cycle.get("mean_ms") if isinstance(balanced_cycle, dict) else None
    boosted_mean = boosted_cycle.get("mean_ms") if isinstance(boosted_cycle, dict) else None
    balanced_p95 = balanced_cycle.get("p95_ms") if isinstance(balanced_cycle, dict) else None
    boosted_p95 = boosted_cycle.get("p95_ms") if isinstance(boosted_cycle, dict) else None
    balanced_throughput = balanced_report.get("pipeline_pairs_per_second")
    boosted_throughput = boosted_report.get("pipeline_pairs_per_second")
    if not all(
        isinstance(value, (int, float))
        for value in (
            balanced_mean,
            boosted_mean,
            balanced_p95,
            boosted_p95,
            balanced_throughput,
            boosted_throughput,
        )
    ):
        mismatches.append("throughput or latency metrics are incomplete")
    if mismatches:
        return {
            "status": "unavailable",
            "label": "gpu-clock-sensitivity",
            "mismatches": mismatches,
            "runtime_provenance": provenance_comparison,
            "reason": (
                "GPU-clock sensitivity requires verified 612/816 MHz states, "
                "complete equivalent runtime provenance, identical input, equal sampling counts, and matching "
                "CPU/EMC invariants."
            ),
        }
    return {
        "status": "available",
        "label": "gpu-clock-sensitivity",
        "runtime_provenance": provenance_comparison,
        "balanced_clock_mhz": 612,
        "boosted_clock_mhz": 816,
        "balanced_pipeline_pairs_per_second": float(balanced_throughput),
        "boosted_pipeline_pairs_per_second": float(boosted_throughput),
        "throughput_delta_pct": round(
            (float(boosted_throughput) / float(balanced_throughput) - 1.0) * 100.0,
            3,
        )
        if float(balanced_throughput) != 0.0
        else None,
        "balanced_cycle_mean_ms": float(balanced_mean),
        "boosted_cycle_mean_ms": float(boosted_mean),
        "cycle_mean_delta_ms": round(float(boosted_mean) - float(balanced_mean), 3),
        "balanced_cycle_p95_ms": float(balanced_p95),
        "boosted_cycle_p95_ms": float(boosted_p95),
        "cycle_p95_delta_ms": round(float(boosted_p95) - float(balanced_p95), 3),
    }


def _gpu_clock_sensitivity(
    run_records: list[dict[str, object]],
    *,
    requested_profiles: list[str] | tuple[str, ...] = ("balanced", "boosted"),
    expected_pairs: list[tuple[object, object, object]] | None = None,
) -> dict[str, object]:
    requested = list(dict.fromkeys(str(profile) for profile in requested_profiles))
    if set(requested) != {"balanced", "boosted"}:
        return {
            "status": "unavailable",
            "label": "gpu-clock-sensitivity",
            "requested_profiles": requested,
            "pairs": [],
            "expected_pair_count": 0,
            "available_pair_count": 0,
            "reason": "Both balanced and boosted profiles must be requested for A/B evidence.",
        }

    grouped: dict[tuple[object, object, object], dict[str, dict[str, object]]] = {}
    for record in run_records:
        profile = str(record.get("gpu_profile") or "boosted")
        if profile not in requested:
            continue
        key = (
            record.get("workload"),
            record.get("run_index"),
            record.get("face_path") or record.get("effective_face_path"),
        )
        grouped.setdefault(key, {})[profile] = record

    pairs: list[dict[str, object]] = []
    pair_keys = set(grouped)
    if expected_pairs is not None:
        pair_keys.update(expected_pairs)
    for workload, run_index, face_path in sorted(
        pair_keys, key=lambda item: tuple(str(value) for value in item)
    ):
        records = grouped.get((workload, run_index, face_path), {})
        missing_profiles = [profile for profile in requested if profile not in records]
        if missing_profiles:
            evidence: dict[str, object] = {
                "status": "unavailable",
                "label": "gpu-clock-sensitivity",
                "reason": "The A/B pair is missing a requested profile run.",
                "missing_profiles": missing_profiles,
            }
        else:
            reports = {
                profile: records[profile].get("report") for profile in requested
            }
            missing_reports = [
                profile for profile, report in reports.items() if not isinstance(report, dict)
            ]
            if missing_reports:
                evidence = {
                    "status": "unavailable",
                    "label": "gpu-clock-sensitivity",
                    "reason": "The A/B pair has a missing or unreadable replay report.",
                    "missing_reports": missing_reports,
                }
            else:
                evidence = _gpu_sensitivity_evidence(
                    reports["balanced"],
                    reports["boosted"],
                )
        pairs.append(
            {
                "workload": workload,
                "face_path": face_path,
                "run_index": run_index,
                "profiles_present": sorted(records),
                "evidence": evidence,
            }
        )

    available_pair_count = sum(
        pair["evidence"].get("status") == "available" for pair in pairs
    )
    return {
        "status": (
            "available"
            if pairs and available_pair_count == len(pairs)
            else "unavailable"
        ),
        "label": "gpu-clock-sensitivity",
        "requested_profiles": requested,
        "pairs": pairs,
        "expected_pair_count": len(pairs),
        "available_pair_count": available_pair_count,
        "reason": (
            None
            if pairs and available_pair_count == len(pairs)
            else "Every requested balanced/boosted A/B pair must have valid evidence."
        ),
        "limitations": [
            "This is a GPU-clock sensitivity result, not a complete CPU/GPU/RAM/EMC ranking.",
            "It does not establish recognition quality equivalence beyond the unchanged full pipeline workload.",
        ],
    }


def _continuity_rescue_evidence(run_records: list[dict[str, object]]) -> dict[str, object]:
    evidence_runs: list[dict[str, object]] = []
    missing_runs: list[str] = []
    coverage_states: dict[str, int] = {}
    coverage_totals = {
        "track_observations": 0,
        "unique_track_count": 0,
        "accepted_face_truth_observations": 0,
        "accepted_face_truth_track_count": 0,
    }
    totals = {
        "candidate_events": 0,
        "later_face_proven_events": 0,
        "same_person": 0,
        "different_person": 0,
        "cpu_abstentions": 0,
        "cpu_wrong_links": 0,
        "promotion_eligible_residuals": 0,
        "hard_negatives": 0,
    }
    for record in run_records:
        report = record.get("report")
        if not isinstance(report, dict):
            missing_runs.append(str(record.get("workload") or "unknown"))
            continue
        evidence = report.get("continuity_rescue_evidence")
        if not isinstance(evidence, dict):
            missing_runs.append(str(record.get("workload") or "unknown"))
            continue
        summary = evidence.get("summary")
        if not isinstance(summary, dict):
            missing_runs.append(str(record.get("workload") or "unknown"))
            continue
        coverage = evidence.get("coverage")
        coverage = coverage if isinstance(coverage, dict) else {}
        state = str(coverage.get("state") or "missing_coverage")
        coverage_states[state] = coverage_states.get(state, 0) + 1
        for key in coverage_totals:
            coverage_totals[key] += int(coverage.get(key, 0) or 0)
        for key in totals:
            totals[key] += int(summary.get(key, 0) or 0)
        evidence_runs.append(
            {
                "workload": record.get("workload"),
                "face_path": record.get("effective_face_path"),
                "gpu_profile": record.get("gpu_profile_actual"),
                "run_index": record.get("run_index"),
                "tracker_lineage": evidence.get("tracker_lineage"),
                "input_videos": report.get("input_videos"),
                "model_batch_contract": report.get("model_batch_contract"),
                "coverage": coverage,
                "summary": summary,
                "events": evidence.get("events") if isinstance(evidence.get("events"), list) else [],
            }
        )
    return {
        "schema_version": 1,
        "mode": "current_tracker_continuity_rescue_replay_suite",
        "qualification_eligible": False,
        "decision_support": "coverage_diagnostic_only",
        "promotion_gate_source": "live_continuity_harvest",
        "run_count": len(evidence_runs),
        "missing_run_count": len(missing_runs),
        "missing_runs": missing_runs,
        "coverage": {
            **coverage_totals,
            "states": dict(sorted(coverage_states.items())),
            "truth_covered_run_count": sum(
                count
                for state, count in coverage_states.items()
                if state
                not in {
                    "no_current_tracks",
                    "current_tracks_without_face_truth",
                    "missing_coverage",
                }
            ),
            "insufficient_truth_run_count": sum(
                count
                for state, count in coverage_states.items()
                if state in {"no_current_tracks", "current_tracks_without_face_truth"}
            ),
            "interpretation": (
                "Archive replay is diagnostic only. A run without current accepted face truth "
                "cannot support a negative continuity claim, and archive replay never opens the "
                "learned-rescue promotion gate. Live tagged harvest with later independent face "
                "truth is the promotion-evidence source."
            ),
        },
        "summary": totals,
        "runs": evidence_runs,
    }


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
    git_before = _git_state()
    services_before = _service_states()
    with _EngineGuard(manage_engine=bool(args.manage_engine)) as engine_guard:
        with _NvpmodelGuard(profile=str(args.nvpmodel_profile)) as nvpmodel_guard:
            for workload in workloads:
                for face_path in args.face_paths:
                    for run_index in range(1, args.runs_per_workload + 1):
                        for gpu_profile in _gpu_profile_order(args.gpu_profiles, run_index):
                            run_records.append(
                                _run_variant(
                                    args=args,
                                    workload=workload,
                                    gpu_profile=gpu_profile,
                                    face_path=face_path,
                                    run_index=run_index,
                                )
                            )
    post_health = (
        _production_runtime_health()
        if engine_guard.was_active
        else {"status": "not_checked", "checked": False, "reason": "engine was not active before experiment"}
    )
    services_after = _service_states()
    service_restored = bool(
        engine_guard.restored
        and (not engine_guard.was_active or post_health.get("status") == "ok")
    )
    qualification_passed = bool(run_records) and service_restored and all(
        bool((record.get("qualification") or {}).get("passed"))
        for record in run_records
    )
    qualification_status = (
        "failed"
        if not service_restored
        else "qualified"
        if qualification_passed
        else "unqualified"
        if run_records
        and all(
            bool((record.get("qualification") or {}).get("execution_passed"))
            for record in run_records
        )
        and any(
            (record.get("qualification") or {}).get("status") == "unqualified"
            for record in run_records
        )
        else "failed"
    )
    gpu_sensitivity = _gpu_clock_sensitivity(
        run_records,
        requested_profiles=args.gpu_profiles,
        expected_pairs=[
            (workload["name"], run_index, face_path)
            for workload in workloads
            for face_path in args.face_paths
            for run_index in range(1, args.runs_per_workload + 1)
        ],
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
        "input_hashes": _input_hashes(args),
        "workspace": {
            "git_before": git_before,
            "git_after": _git_state(),
            "runtime_equivalence_source": "per-run runtime_provenance",
        },
        "tracker_config": (
            None if args.tracker_config is None else str(args.tracker_config)
        ),
        "output_dir": str(args.output_dir),
        "workload_count": len(workloads),
        "run_count": len(run_records),
        "gpu_profiles": list(args.gpu_profiles),
        "nvpmodel": nvpmodel_guard.summary(),
        "profile_enabled": bool(args.profile),
        "gates_enforced": bool(args.enforce_gates),
        "qualification": {
            "status": qualification_status,
            "passed": qualification_passed,
            "service_restoration_passed": service_restored,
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
            "restored_and_verified": service_restored,
            "states_before": services_before,
            "states_after": services_after,
            "post_restore_health": post_health,
        },
        "runs": [
            {key: value for key, value in record.items() if key not in {"report"}}
            for record in run_records
        ],
        "continuity_rescue_evidence": _continuity_rescue_evidence(run_records),
        "comparison": _comparison(run_records),
        "gpu_clock_sensitivity": gpu_sensitivity,
        "limitations": [
            (
                "The orchestrator compares the exact replay benchmark; it does not "
                "add live camera, preview, exposure, passage, or UI coverage."
            ),
            (
                "Unpaced native-rate replay processes every decoded pair but is a "
                "capacity measurement, not a live scheduler simulation."
            ),
            "Registry outcomes remain registry outcomes, not identity or liveness ground truth.",
            (
                "Configured gates are regression bounds, not an optimization decision "
                "rule: a change is worth keeping only when total benefit outweighs "
                "complexity and it introduces no meaningful quality, stability, memory, "
                "or maintenance drawback."
            ),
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
                "gpu_profile": run.get("gpu_profile"),
                "run_index": run.get("run_index"),
                "process_exit_code": run.get("exit_code"),
                "qualified": qualification.get("passed"),
                "qualification_status": qualification.get("status"),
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
        "continuity_rescue_evidence": result.get("continuity_rescue_evidence"),
        "runs": run_summaries,
        "comparison": result.get("comparison"),
        "gpu_clock_sensitivity": result.get("gpu_clock_sensitivity"),
        "full_report": str(output),
    }


def _should_exit_nonzero(
    result: dict[str, object],
    *,
    enforce_gates: bool,
    gpu_profile_count: int,
) -> bool:
    if not enforce_gates:
        return False
    if not bool((result.get("qualification") or {}).get("passed")):
        return True
    return bool(
        gpu_profile_count > 1
        and (result.get("gpu_clock_sensitivity") or {}).get("status") != "available"
    )


def main() -> None:
    args = _arguments()
    result = run(args)
    output = args.output or args.output_dir / "comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    terminal_result = result if args.print_full_report else _console_summary(result, output)
    print(json.dumps(terminal_result, indent=2))
    print(f"\nSaved {output}")
    if _should_exit_nonzero(
        result,
        enforce_gates=bool(args.enforce_gates),
        gpu_profile_count=len(args.gpu_profiles),
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
