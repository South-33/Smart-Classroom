"""Read-only field-pilot preflight for the frozen Passage qualification candidate."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from smartcampus.runtime.preview_ipc import read_status  # noqa: E402
from smartcampus.runtime.recorder_status import read_recorder_status  # noqa: E402
from smartcampus.runtime.recording_sessions import RECORDING_COMPLETE_MARKER  # noqa: E402


DEFAULT_RECEIPT = Path("pipeline/validation/receipts/passage-h025-qualification.json")
PASSAGE_HASH_FIELDS = {
    "parent_model": "parent_model_sha256",
    "proposer_model": "rolling_proposer_model_sha256",
    "pair_scorer": "pair_scorer_sha256",
}


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _inside_perception_availability(streams: Mapping[str, Any]) -> dict[str, Any]:
    """Return the camera-evidence state needed by a field-pilot preflight.

    Keep this helper local. ``pilot-preflight`` streams this script from the
    developer checkout, while ordinary imports resolve against the remote Jetson
    tree. Depending on a freshly changed diagnostic helper would make the
    preflight itself sensitive to source-sync timing.
    """
    inside = _mapping(streams.get("A"))
    signal = _mapping(inside.get("detector_signal"))
    exposure = _mapping(inside.get("exposure"))
    signal_enabled = signal.get("enabled") is True
    signal_usable = signal.get("usable") if signal_enabled else None
    at_exposure_endpoint = str(exposure.get("adaptive_exposure_decision") or "") == "endpoint"
    if signal_enabled and signal_usable is False:
        state = "unavailable"
        reason = "inside detector signal gate is closed"
    elif signal_enabled and signal_usable is True and at_exposure_endpoint:
        state = "degraded"
        reason = "inside detector signal is currently usable but exposure headroom is exhausted"
    elif signal_enabled and signal_usable is True:
        state = "available"
        reason = "inside detector signal gate is open"
    elif signal_enabled:
        state = "unknown"
        reason = "inside detector signal state is missing"
    else:
        state = "unknown"
        reason = "inside detector signal gate is not reported"
    return {
        "state": state,
        "reason": reason,
        "inside_exposure_measured_luma": exposure.get("adaptive_exposure_measured_luma"),
        "inside_exposure_target_luma": exposure.get("adaptive_exposure_target_luma"),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_candidate(receipt: Mapping[str, Any]) -> dict[str, Any]:
    candidate = _mapping(receipt.get("candidate"))
    hashes: dict[str, str] = {}
    paths: dict[str, str] = {}
    for receipt_key, live_key in PASSAGE_HASH_FIELDS.items():
        artifact = _mapping(candidate.get(receipt_key))
        if artifact.get("sha256") not in (None, ""):
            hashes[live_key] = str(artifact["sha256"])
        if artifact.get("path") not in (None, ""):
            paths[live_key] = str(artifact["path"])
    if "parent_model_sha256" in hashes:
        hashes["model_sha256"] = hashes["parent_model_sha256"]
    return {
        "candidate_id": candidate.get("id"),
        "mode": candidate.get("mode"),
        "qualification_only": candidate.get("qualification_only"),
        "hashes": hashes,
        "paths": paths,
    }


def _passage_provenance_matches(
    passage: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    failures: list[str] = []
    for field in ("candidate_id", "mode", "qualification_only"):
        if passage.get(field) != expected.get(field):
            failures.append(
                f"Passage {field} mismatch: {passage.get(field)!r} != {expected.get(field)!r}"
            )
    for field, expected_hash in _mapping(expected.get("hashes")).items():
        if passage.get(field) != expected_hash:
            failures.append(
                f"Passage {field} mismatch: {passage.get(field)!r} != {expected_hash!r}"
            )
    return failures


def _latest_completed_recording(root: Path) -> dict[str, Any] | None:
    if not root.is_dir():
        return None
    newest: tuple[float, Path] | None = None
    for child in root.iterdir():
        if not child.is_dir() or not (child / RECORDING_COMPLETE_MARKER).is_file():
            continue
        manifest_path = child / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            modified = manifest_path.stat().st_mtime
        except OSError:
            continue
        if newest is None or modified > newest[0]:
            newest = (modified, child)
    if newest is None:
        return None
    session_dir = newest[1]
    try:
        manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {
            "session": session_dir.name,
            "manifest_error": True,
        }
    metadata = _mapping(manifest.get("metadata"))
    samples_name = str(manifest.get("samples_file") or "samples.jsonl").strip()
    media_count = sum(
        1
        for child in session_dir.iterdir()
        if child.is_file() and child.suffix.lower() in {".mp4", ".avi"}
    )
    return {
        "session": session_dir.name,
        "state": manifest.get("state"),
        "paired_samples": manifest.get("paired_samples"),
        "target_fps": manifest.get("target_fps"),
        "pairing_policy": metadata.get("pairing_policy"),
        "passage": dict(_mapping(metadata.get("passage"))),
        "timing_quality": _mapping(manifest.get("timing")).get("quality"),
        "samples_index_exists": (session_dir / samples_name).is_file(),
        "media_file_count": media_count,
        "recording_complete": True,
    }


def evaluate_preflight(
    *,
    status: Mapping[str, Any] | None,
    recorder: Mapping[str, Any] | None,
    config_passage: Mapping[str, Any],
    expected: Mapping[str, Any],
    artifact_hashes: Mapping[str, str | None],
    latest_recording: Mapping[str, Any] | None,
    ordinary_window_seconds: float,
) -> dict[str, Any]:
    failures: list[str] = []
    warnings: list[str] = []
    status = _mapping(status)
    recorder = _mapping(recorder)
    passage = _mapping(status.get("passage"))
    health = _mapping(status.get("health"))
    streams = _mapping(status.get("streams"))
    inside_perception = _inside_perception_availability(streams)

    if not status:
        failures.append("engine status is unavailable or stale")
    elif status.get("state") != "running":
        failures.append(f"engine state is {status.get('state')!r}, not 'running'")

    expected_id = expected.get("candidate_id")
    if config_passage.get("candidate_id") != expected_id:
        failures.append("tracked config candidate_id does not match the qualification receipt")
    if config_passage.get("mode") != expected.get("mode"):
        failures.append("tracked config Passage mode does not match the qualification receipt")
    if config_passage.get("qualification_only") is not True:
        failures.append("tracked config must keep Passage qualification_only=true")
    failures.extend(_passage_provenance_matches(passage, expected))

    for field, expected_hash in _mapping(expected.get("hashes")).items():
        if field == "model_sha256":
            continue
        actual_hash = artifact_hashes.get(field)
        if actual_hash != expected_hash:
            failures.append(
                f"tracked Passage artifact {field} hash mismatch: {actual_hash!r} != {expected_hash!r}"
            )

    worker = _mapping(passage.get("qualification_worker"))
    if worker.get("state") != "running":
        failures.append(f"Passage qualification worker is {worker.get('state')!r}, not 'running'")
    if worker.get("error") not in (None, ""):
        failures.append(f"Passage qualification worker error: {worker.get('error')}")
    if int(worker.get("dropped_batches") or 0) != 0:
        failures.append(
            f"Passage qualification worker dropped {int(worker.get('dropped_batches') or 0)} batch(es)"
        )
    queue_depth = worker.get("queue_depth")
    queue_capacity = worker.get("queue_capacity")
    if isinstance(queue_depth, (int, float)) and isinstance(queue_capacity, (int, float)):
        if queue_depth >= queue_capacity:
            failures.append("Passage qualification worker queue is full")

    target_pair_fps = health.get("target_pair_fps")
    minimum_pair_fps = (
        float(target_pair_fps) * 0.90
        if isinstance(target_pair_fps, (int, float)) and target_pair_fps > 0
        else None
    )
    processed_fps: dict[str, float | None] = {}
    for slot_id in ("A", "B"):
        stream = _mapping(streams.get(slot_id))
        rate = _mapping(stream.get("processed")).get("current_30s")
        processed_fps[slot_id] = float(rate) if isinstance(rate, (int, float)) else None
        if minimum_pair_fps is not None and (
            processed_fps[slot_id] is None or processed_fps[slot_id] < minimum_pair_fps
        ):
            failures.append(
                f"stream {slot_id} processed FPS {processed_fps[slot_id]!r} is below {minimum_pair_fps:.1f}"
            )

    inside_state = str(inside_perception.get("state") or "unknown")
    inside_reason = str(inside_perception.get("reason") or "inside perception state is unknown")
    if inside_state in {"unavailable", "unknown"}:
        failures.append(f"inside perception is {inside_state}: {inside_reason}")
    elif inside_state == "degraded":
        measured = inside_perception.get("inside_exposure_measured_luma")
        target = inside_perception.get("inside_exposure_target_luma")
        detail = ""
        if isinstance(measured, (int, float)) and isinstance(target, (int, float)):
            detail = f" (luma {float(measured):.1f}/{float(target):.1f})"
        warnings.append(f"inside perception is degraded: {inside_reason}{detail}")

    if not recorder:
        failures.append("recorder status is unavailable or stale")
    else:
        if recorder.get("mode") in (None, "", "starting", "stopped"):
            failures.append(f"recorder mode is not ready: {recorder.get('mode')!r}")
        if recorder.get("health_allowed") is not True:
            failures.append("recorder health policy currently blocks recording")
        source_age = recorder.get("source_age_seconds")
        if not isinstance(source_age, (int, float)) or float(source_age) > 2.0:
            failures.append(f"recorder source is stale: {source_age!r} seconds")
        if int(recorder.get("writer_drops") or 0) != 0:
            failures.append(f"recorder writer_drops is {recorder.get('writer_drops')!r}, not 0")
        if recorder.get("last_error") not in (None, ""):
            failures.append(f"recorder last_error: {recorder.get('last_error')}")
        retention = _mapping(recorder.get("retention"))
        if retention.get("storage_pressure") is True:
            failures.append("recorder storage reserve is under pressure")

        if recorder.get("validation_audit_active") is True:
            failures.append("validation audit currently owns the recorder")
        next_audit = recorder.get("next_validation_audit_seconds")
        audit_interval = recorder.get("validation_audit_interval_seconds")
        if ordinary_window_seconds > 0 and isinstance(next_audit, (int, float)):
            if float(next_audit) < ordinary_window_seconds:
                failures.append(
                    "next validation audit begins before the requested ordinary recording "
                    f"window ends ({float(next_audit):.1f}s < {ordinary_window_seconds:.1f}s); "
                    "pause it with `dev.ps1 jetson recorder-audit-policy drain-pause`, "
                    "then rerun this preflight"
                )
        elif isinstance(audit_interval, (int, float)) and float(audit_interval) > 0:
            warnings.append(
                "independent validation audits are scheduled; pass --ordinary-window-seconds "
                "to require an uninterrupted ordinary-recording window"
            )

    if latest_recording is None:
        failures.append("no completed recording is available for recorder provenance verification")
    else:
        if latest_recording.get("manifest_error"):
            failures.append("latest completed recording manifest cannot be read")
        if latest_recording.get("state") != "complete":
            failures.append("latest completed recording manifest state is not 'complete'")
        if not latest_recording.get("recording_complete"):
            failures.append("latest completed recording lacks recording.complete")
        if int(latest_recording.get("paired_samples") or 0) <= 0:
            failures.append("latest completed recording has no paired samples")
        if latest_recording.get("pairing_policy") != "same_engine_dispatch_when_available":
            failures.append("latest completed recording has an unexpected pairing policy")
        if latest_recording.get("timing_quality") != "source_indexed":
            failures.append("latest completed recording is not source-indexed")
        if latest_recording.get("samples_index_exists") is not True:
            failures.append("latest completed recording samples sidecar is missing")
        if int(latest_recording.get("media_file_count") or 0) < 2:
            failures.append("latest completed recording does not contain both camera media files")
        failures.extend(
            f"latest completed recording: {failure}"
            for failure in _passage_provenance_matches(
                _mapping(latest_recording.get("passage")), expected
            )
        )

    return {
        "passed": not failures,
        "failures": failures,
        "warnings": warnings,
        "candidate": {
            "id": expected_id,
            "mode": expected.get("mode"),
            "qualification_only": expected.get("qualification_only"),
            "hashes": dict(_mapping(expected.get("hashes"))),
        },
        "live": {
            "processed_fps": processed_fps,
            "target_pair_fps": target_pair_fps,
            "inside_perception": dict(inside_perception),
            "passage_worker": {
                key: worker.get(key)
                for key in (
                    "state",
                    "queue_depth",
                    "queue_capacity",
                    "dropped_batches",
                    "last_completed_age_seconds",
                    "error",
                )
            },
        },
        "recorder": {
            "mode": recorder.get("mode"),
            "source_age_seconds": recorder.get("source_age_seconds"),
            "writer_drops": recorder.get("writer_drops"),
            "storage_pressure": _mapping(recorder.get("retention")).get("storage_pressure"),
            "disk_free_bytes": _mapping(recorder.get("retention")).get("disk_free_bytes"),
            "validation_audit_active": recorder.get("validation_audit_active"),
            "next_validation_audit_seconds": recorder.get("next_validation_audit_seconds"),
            "validation_audit_interval_seconds": recorder.get("validation_audit_interval_seconds"),
            "ordinary_window_seconds": ordinary_window_seconds,
        },
        "latest_completed_recording": dict(latest_recording or {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify that the frozen Passage qualification candidate and recording "
            "evidence path are ready for a field-pilot collection window."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument(
        "--receipt-json-base64",
        help="Optional base64-encoded qualification receipt supplied by the local harness.",
    )
    parser.add_argument(
        "--ordinary-window-seconds",
        type=float,
        default=0.0,
        help=(
            "Require this many seconds before the next independent validation audit. "
            "Use when deliberate pilot evidence must stay in ordinary event/background recording."
        ),
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.receipt_json_base64:
        receipt = json.loads(
            base64.b64decode(args.receipt_json_base64.encode("ascii")).decode("utf-8-sig")
        )
    else:
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    expected = _expected_candidate(receipt)
    artifact_hashes: dict[str, str | None] = {}
    for field, relative in _mapping(expected.get("paths")).items():
        path = ROOT_DIR / relative
        artifact_hashes[field] = _sha256(path) if path.is_file() else None

    recorder = read_recorder_status(max_age_seconds=5.0)
    recording_root = Path(
        str(_mapping(recorder).get("root") or "output/automatic_recordings")
    )
    if not recording_root.is_absolute():
        recording_root = ROOT_DIR / recording_root
    result = evaluate_preflight(
        status=read_status(max_age_seconds=5.0),
        recorder=recorder,
        config_passage=_mapping(config.get("passage")),
        expected=expected,
        artifact_hashes=artifact_hashes,
        latest_recording=_latest_completed_recording(recording_root),
        ordinary_window_seconds=max(0.0, float(args.ordinary_window_seconds)),
    )

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        state = "PASS" if result["passed"] else "FAIL"
        print(
            f"Pilot preflight: {state} candidate={result['candidate']['id']} "
            f"mode={result['candidate']['mode']} qualification_only="
            f"{result['candidate']['qualification_only']}"
        )
        live = result["live"]
        print(
            "live: "
            f"A={live['processed_fps']['A']} FPS B={live['processed_fps']['B']} FPS "
            f"passage_queue={live['passage_worker']['queue_depth']}/"
            f"{live['passage_worker']['queue_capacity']} "
            f"passage_drops={live['passage_worker']['dropped_batches']} "
            f"inside={live['inside_perception'].get('state')}"
        )
        rec = result["recorder"]
        disk_free = rec.get("disk_free_bytes")
        disk_free_gib = (
            None if not isinstance(disk_free, (int, float)) else round(float(disk_free) / 2**30, 1)
        )
        print(
            "recorder: "
            f"mode={rec['mode']} source_age={rec['source_age_seconds']}s "
            f"writer_drops={rec['writer_drops']} storage_pressure={rec['storage_pressure']} "
            f"free={disk_free_gib} GiB"
        )
        latest = result["latest_completed_recording"]
        print(
            "evidence: "
            f"latest_complete={latest.get('session')} paired_samples={latest.get('paired_samples')} "
            f"timing={latest.get('timing_quality')}"
        )
        if rec.get("validation_audit_active"):
            print("audit: active")
        elif rec.get("next_validation_audit_seconds") is not None:
            print(
                "audit: next in "
                f"{rec.get('next_validation_audit_seconds')}s "
                f"requested ordinary window={rec.get('ordinary_window_seconds')}s"
            )
        for warning in result["warnings"]:
            print(f"WARNING: {warning}")
        for failure in result["failures"]:
            print(f"FAIL: {failure}")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
