"""Safely measure Camera A low-light signal at longer shutters.

This is an acquisition diagnostic, not a production exposure change.  It is
designed to run between independently scheduled validation audits.  The probe
refuses to start during an audit or when the next audit is too close, stops only
the engine while it owns Camera A, restores the original UVC controls in a
finally block, restarts the engine, and verifies that the recorder's audit
miss/reset counters did not change.

The signal rule intentionally matches the candidate-blind saved-media
observability gate used by the passage pilot: a frame is sufficient when p75
luma reaches the configured resume luma OR p95-p5 coherent contrast reaches the
configured resume contrast.  More than N-1 consecutive insufficient frames
means the sample would not support an absence claim.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.cameras.camera_controls import (  # noqa: E402
    read_camera_control,
    write_camera_control,
)
from smartcampus.cameras.linux_camera_capture import gstreamer_mjpeg_pipeline  # noqa: E402
from smartcampus.config import load_config, load_production_config  # noqa: E402
from smartcampus.passage.production_profile import (  # noqa: E402
    PRODUCTION_PASSAGE_CANDIDATE_ID,
    PRODUCTION_PASSAGE_PROFILE_SHA256,
)
from smartcampus.runtime.frame_signal import sparse_luma_signal  # noqa: E402
from smartcampus.runtime.preview_ipc import read_status  # noqa: E402
from smartcampus.runtime.recorder_status import read_recorder_status  # noqa: E402


ENGINE_SERVICE = "smartcampus-engine.service"
PRODUCTION_RUNTIME_CHECK = ROOT_DIR / "jetson" / "services" / "check_production_runtime.py"
CONTROL_NAMES = (
    "auto_exposure",
    "exposure_time_absolute",
    "gain",
    "backlight_compensation",
)


@dataclass(frozen=True, slots=True)
class SignalPolicy:
    minimum_luma: float
    minimum_contrast: float
    maximum_consecutive_insufficient_frames: int


def _audit_fields(status: Mapping[str, Any]) -> dict[str, Any]:
    nested = status.get("validation_audit")
    audit = nested if isinstance(nested, Mapping) else {}
    return {
        "active": bool(audit.get("active", status.get("validation_audit_active", False))),
        "next_seconds": audit.get("next_seconds", status.get("next_validation_audit_seconds")),
        "interval_seconds": float(
            audit.get("interval_seconds", status.get("validation_audit_interval_seconds", 0.0))
            or 0.0
        ),
        "missed_count": int(
            audit.get("missed_count", status.get("validation_audit_missed_count", 0)) or 0
        ),
        "reset_count": int(
            audit.get(
                "reset_count",
                status.get("validation_audit_schedule_reset_count", 0),
            )
            or 0
        ),
        "schedule_persisted": bool(
            audit.get("schedule_persisted", status.get("validation_audit_schedule_persisted", False))
        ),
    }


def assert_probe_window(
    status: Mapping[str, Any] | None,
    *,
    minimum_audit_margin_seconds: float,
) -> dict[str, Any]:
    if not status:
        raise RuntimeError("recorder status is unavailable or stale")
    audit = _audit_fields(status)
    if audit["active"]:
        raise RuntimeError("validation audit is active")
    next_seconds = audit["next_seconds"]
    if not isinstance(next_seconds, (int, float)):
        if audit["interval_seconds"] <= 0.0:
            return {**audit, "guard_state": "audit_schedule_paused"}
        raise RuntimeError("recorder did not publish the next validation-audit deadline")
    if float(next_seconds) < float(minimum_audit_margin_seconds):
        raise RuntimeError(
            "next validation audit is too close for an exclusive camera probe: "
            f"{float(next_seconds):.1f}s < {float(minimum_audit_margin_seconds):.1f}s"
        )
    return {**audit, "guard_state": "scheduled_with_safe_margin"}


def _longest_insufficient_run(
    samples: Sequence[tuple[float, float]],
    policy: SignalPolicy,
) -> tuple[int, int]:
    longest = 0
    current = 0
    sufficient_count = 0
    for luma, contrast in samples:
        sufficient = luma >= policy.minimum_luma or contrast >= policy.minimum_contrast
        if sufficient:
            sufficient_count += 1
            current = 0
        else:
            current += 1
            longest = max(longest, current)
    return sufficient_count, longest


def summarize_signal_samples(
    *,
    requested_shutter: int,
    readback_shutter: int,
    readback_gain: int,
    samples: Sequence[tuple[float, float]],
    timestamps: Sequence[float],
    policy: SignalPolicy,
) -> dict[str, Any]:
    if len(samples) != len(timestamps):
        raise ValueError("samples and timestamps must have the same length")
    sufficient_count, longest = _longest_insufficient_run(samples, policy)
    lumas = [value[0] for value in samples]
    contrasts = [value[1] for value in samples]
    fresh_fps = None
    if len(timestamps) >= 2 and timestamps[-1] > timestamps[0]:
        fresh_fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    frame_count = len(samples)
    return {
        "requested_shutter": int(requested_shutter),
        "readback_shutter": int(readback_shutter),
        "readback_gain": int(readback_gain),
        "frame_count": frame_count,
        "fresh_fps": None if fresh_fps is None else round(float(fresh_fps), 3),
        "luma_median": None if not lumas else round(float(statistics.median(lumas)), 3),
        "luma_min": None if not lumas else round(float(min(lumas)), 3),
        "contrast_median": (
            None if not contrasts else round(float(statistics.median(contrasts)), 3)
        ),
        "contrast_min": None if not contrasts else round(float(min(contrasts)), 3),
        "signal_sufficient_frame_count": sufficient_count,
        "signal_sufficient_fraction": (
            round(sufficient_count / frame_count, 6) if frame_count else 0.0
        ),
        "longest_consecutive_insufficient_frames": longest,
        "sample_observable_for_absence": bool(
            frame_count > 0
            and longest <= policy.maximum_consecutive_insufficient_frames
        ),
    }


def choose_smallest_observable_shutter(
    rows: Iterable[Mapping[str, Any]],
    *,
    minimum_fresh_fps: float,
) -> int | None:
    candidates = [
        int(row["readback_shutter"])
        for row in rows
        if bool(row.get("sample_observable_for_absence"))
        and isinstance(row.get("fresh_fps"), (int, float))
        and float(row["fresh_fps"]) >= float(minimum_fresh_fps)
    ]
    return min(candidates) if candidates else None


def _primary_video_devices() -> list[tuple[int, str]]:
    devices: list[tuple[int, str]] = []
    for node in Path("/sys/class/video4linux").glob("video*"):
        suffix = node.name.removeprefix("video")
        if not suffix.isdigit():
            continue
        try:
            if int((node / "index").read_text(encoding="utf-8").strip()) != 0:
                continue
            name = (node / "name").read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            continue
        devices.append((int(suffix), name))
    return sorted(devices)


def _inside_camera() -> tuple[int, str, Any]:
    config = load_config(ROOT_DIR / "config.json")
    for camera_index, name in _primary_video_devices():
        resolved = config.camera.resolved_for_device(name)
        if resolved.active_profile().role == "inside_cam":
            return camera_index, name, resolved
    raise RuntimeError("could not find the configured inside camera")


def _signal_policy() -> SignalPolicy:
    engine = load_production_config(ROOT_DIR / "config.json").engine
    return SignalPolicy(
        minimum_luma=float(engine.inside_detector_resume_luma),
        minimum_contrast=float(engine.inside_detector_resume_contrast),
        maximum_consecutive_insufficient_frames=max(
            0, int(engine.inside_detector_signal_frames) - 1
        ),
    )


def _capture_controls(camera_index: int) -> dict[str, int]:
    result: dict[str, int] = {}
    for name in CONTROL_NAMES:
        try:
            result[name] = int(round(float(read_camera_control(camera_index, name))))
        except Exception:  # noqa: BLE001
            continue
    return result


def _restore_controls(camera_index: int, controls: Mapping[str, int]) -> None:
    try:
        write_camera_control(camera_index, "auto_exposure", 1)
    except Exception:  # noqa: BLE001
        pass
    for name in ("exposure_time_absolute", "gain", "backlight_compensation"):
        if name not in controls:
            continue
        try:
            write_camera_control(camera_index, name, int(controls[name]))
        except Exception:  # noqa: BLE001
            pass
    if "auto_exposure" in controls:
        try:
            write_camera_control(camera_index, "auto_exposure", int(controls["auto_exposure"]))
        except Exception:  # noqa: BLE001
            pass


def _service_active(name: str) -> bool:
    result = subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", name],
        check=False,
        timeout=10.0,
    )
    return result.returncode == 0


def _service_action(action: str, name: str) -> None:
    result = subprocess.run(
        ["systemctl", "--user", action, name],
        check=False,
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"systemctl --user {action} {name} failed: "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def _check_production_runtime(*, wait_seconds: float) -> tuple[bool, str]:
    result = subprocess.run(
        [
            sys.executable,
            str(PRODUCTION_RUNTIME_CHECK),
            "--wait-seconds",
            str(float(wait_seconds)),
            "--summary",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=max(20.0, float(wait_seconds) + 15.0),
    )
    message = result.stdout.strip() or result.stderr.strip()
    return result.returncode == 0, message


def _verify_live_passage_profile() -> dict[str, str]:
    """Require the restored engine to publish the exact production passage profile."""
    status = read_status(max_age_seconds=5.0)
    if not status:
        raise RuntimeError("engine status is unavailable or stale after camera probe")
    passage = status.get("passage")
    passage = passage if isinstance(passage, Mapping) else {}
    candidate = str(passage.get("candidate_id") or "")
    profile_sha256 = str(passage.get("profile_sha256") or "")
    mode = str(passage.get("mode") or "")
    if candidate != PRODUCTION_PASSAGE_CANDIDATE_ID:
        raise RuntimeError(
            "restored passage candidate mismatch: "
            f"live={candidate!r} expected={PRODUCTION_PASSAGE_CANDIDATE_ID!r}"
        )
    if profile_sha256 != PRODUCTION_PASSAGE_PROFILE_SHA256:
        raise RuntimeError(
            "restored passage profile mismatch: "
            f"live={profile_sha256!r} expected={PRODUCTION_PASSAGE_PROFILE_SHA256!r}"
        )
    return {
        "candidate_id": candidate,
        "profile_sha256": profile_sha256,
        "mode": mode,
    }


def _checked_restored_runtime(*, wait_seconds: float) -> tuple[bool, str, dict[str, str] | None]:
    ok, message = _check_production_runtime(wait_seconds=wait_seconds)
    if not ok:
        return False, message, None
    try:
        profile = _verify_live_passage_profile()
    except RuntimeError as exc:
        detail = f"{message}; {exc}" if message else str(exc)
        return False, detail, None
    return True, message, profile


def _restore_engine_health(*, wait_seconds: float) -> dict[str, Any]:
    """Restore the engine and require the normal production contract.

    A Jetson restart can transiently fail to deserialize a TensorRT engine when
    unified memory is tight. One clean restart is allowed as recovery, but the
    probe must never report success while production is left on a fallback
    runtime or before cameras/recorder have recovered.
    """

    if not _service_active(ENGINE_SERVICE):
        _service_action("start", ENGINE_SERVICE)
    first_ok, first_message, first_profile = _checked_restored_runtime(
        wait_seconds=wait_seconds
    )
    if first_ok:
        return {
            "attempts": 1,
            "recovery_restart": False,
            "summary": first_message,
            "passage_profile": first_profile,
        }

    _service_action("restart", ENGINE_SERVICE)
    second_ok, second_message, second_profile = _checked_restored_runtime(
        wait_seconds=wait_seconds
    )
    if not second_ok:
        raise RuntimeError(
            "production runtime did not recover after Camera A probe; "
            f"first check: {first_message!r}; second check: {second_message!r}"
        )
    return {
        "attempts": 2,
        "recovery_restart": True,
        "first_failure": first_message,
        "summary": second_message,
        "passage_profile": second_profile,
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    status_before = read_recorder_status(max_age_seconds=10.0)
    audit_before = assert_probe_window(
        status_before,
        minimum_audit_margin_seconds=float(args.minimum_audit_margin_seconds),
    )
    camera_index, camera_name, camera_config = _inside_camera()
    profile = camera_config.active_profile()
    policy = _signal_policy()
    shutters = sorted({int(value) for value in args.shutters})
    if not shutters or shutters[0] <= 0:
        raise RuntimeError("at least one positive shutter is required")

    engine_was_active = _service_active(ENGINE_SERVICE)
    if not engine_was_active:
        raise RuntimeError(f"{ENGINE_SERVICE} is not active before the probe")
    _service_action("stop", ENGINE_SERVICE)
    capture: cv2.VideoCapture | None = None
    snapshot: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    engine_restore: dict[str, Any] | None = None
    try:
        time.sleep(float(args.camera_release_seconds))
        snapshot = _capture_controls(camera_index)
        pipeline = gstreamer_mjpeg_pipeline(
            camera_index,
            int(profile.preferred_resolutions[0][0]),
            int(profile.preferred_resolutions[0][1]),
            int(profile.forced_fps or profile.preferred_fps[0]),
        )
        capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not capture.isOpened():
            raise RuntimeError(f"could not open Camera A ({camera_name}) for the low-light probe")
        for _ in range(12):
            capture.read()
        write_camera_control(camera_index, "auto_exposure", 1)
        write_camera_control(camera_index, "backlight_compensation", 0)
        write_camera_control(camera_index, "gain", int(args.gain))
        for shutter in shutters:
            write_camera_control(camera_index, "exposure_time_absolute", shutter)
            write_camera_control(camera_index, "gain", int(args.gain))
            settle_until = time.monotonic() + float(args.settle_seconds)
            while time.monotonic() < settle_until:
                capture.read()
            samples: list[tuple[float, float]] = []
            timestamps: list[float] = []
            sample_until = time.monotonic() + float(args.sample_seconds)
            while time.monotonic() < sample_until:
                ok, frame = capture.read()
                if not ok or frame is None:
                    continue
                timestamps.append(time.monotonic())
                samples.append(tuple(float(value) for value in sparse_luma_signal(frame)))
            rows.append(
                summarize_signal_samples(
                    requested_shutter=shutter,
                    readback_shutter=int(
                        round(float(read_camera_control(camera_index, "exposure_time_absolute")))
                    ),
                    readback_gain=int(round(float(read_camera_control(camera_index, "gain")))),
                    samples=samples,
                    timestamps=timestamps,
                    policy=policy,
                )
            )
    finally:
        if capture is not None:
            capture.release()
        if snapshot:
            _restore_controls(camera_index, snapshot)
        if engine_was_active:
            engine_restore = _restore_engine_health(
                wait_seconds=float(args.runtime_recovery_wait_seconds)
            )

    status_after = read_recorder_status(max_age_seconds=10.0)
    if not status_after:
        raise RuntimeError("recorder status unavailable after the probe")
    audit_after = _audit_fields(status_after)
    if audit_after["missed_count"] != audit_before["missed_count"]:
        raise RuntimeError("validation-audit missed counter changed during the probe")
    if audit_after["reset_count"] != audit_before["reset_count"]:
        raise RuntimeError("validation-audit reset counter changed during the probe")

    return {
        "schema_version": 1,
        "purpose": "inside-camera low-light acquisition-only shutter probe",
        "candidate_or_passage_output_consulted": False,
        "production_configuration_changed": False,
        "camera": {
            "index": camera_index,
            "name": camera_name,
            "control_snapshot": snapshot,
            "gain": int(args.gain),
        },
        "signal_policy": {
            "minimum_luma": policy.minimum_luma,
            "minimum_contrast": policy.minimum_contrast,
            "maximum_consecutive_insufficient_frames": (
                policy.maximum_consecutive_insufficient_frames
            ),
        },
        "audit_guard": {
            "minimum_margin_seconds": float(args.minimum_audit_margin_seconds),
            "before": audit_before,
            "after": audit_after,
        },
        "engine_restore": engine_restore,
        "rows": rows,
        "smallest_sample_observable_shutter": choose_smallest_observable_shutter(
            rows,
            minimum_fresh_fps=float(args.minimum_fresh_fps),
        ),
        "note": (
            "A passing static-scene sample only qualifies the next shutter for a moving-person "
            "experiment; it is not evidence that face or passage accuracy is unchanged."
        ),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shutters", type=int, nargs="+", default=[200, 225, 250, 313])
    parser.add_argument("--gain", type=int, default=100)
    parser.add_argument("--sample-seconds", type=float, default=2.4)
    parser.add_argument("--settle-seconds", type=float, default=1.2)
    parser.add_argument("--camera-release-seconds", type=float, default=2.0)
    parser.add_argument("--minimum-audit-margin-seconds", type=float, default=180.0)
    parser.add_argument("--minimum-fresh-fps", type=float, default=29.0)
    parser.add_argument("--runtime-recovery-wait-seconds", type=float, default=45.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = run_probe(args)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, **payload}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
