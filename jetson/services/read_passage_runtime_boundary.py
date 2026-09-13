#!/usr/bin/env python3
"""Print the privacy-safe live passage runtime/acquisition boundary.

The engine status document contains semantic runtime state that must stay out of
candidate-blind passage validation.  This helper intentionally exposes only the
deployed passage configuration and nonsemantic camera acquisition scalars.  It
must never copy tracks, identities, occupancy, passage events, or trigger
reasons into its output.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.passage.production_profile import (  # noqa: E402
    PRODUCTION_PASSAGE_CANDIDATE_ID,
    PRODUCTION_PASSAGE_MODE,
    PRODUCTION_PASSAGE_MODEL_SHA256,
    PRODUCTION_PASSAGE_PROFILE_SHA256,
)


DEFAULT_STATUS_PATH = Path("/dev/shm/smartcampus/status.json")


def _number(value: Any) -> int | float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _stream_boundary(stream: Any) -> dict[str, Any]:
    source = stream if isinstance(stream, Mapping) else {}
    processed = source.get("processed")
    processed = processed if isinstance(processed, Mapping) else {}
    capture_health = source.get("capture_health")
    capture_health = capture_health if isinstance(capture_health, Mapping) else {}
    capture = capture_health.get("capture")
    capture = capture if isinstance(capture, Mapping) else {}
    signal = source.get("detector_signal")
    signal = signal if isinstance(signal, Mapping) else {}
    return {
        "processed_fps_2s": _number(processed.get("current_2s")),
        "capture_fps_2s": _number(capture.get("current_2s")),
        "detector_signal": {
            "enabled": signal.get("enabled") if isinstance(signal.get("enabled"), bool) else None,
            "usable": signal.get("usable") if isinstance(signal.get("usable"), bool) else None,
            "luma": _number(signal.get("luma")),
            "contrast": _number(signal.get("contrast")),
        },
    }


def safe_runtime_boundary(
    status: Mapping[str, Any],
    *,
    monotonic_ns: int | None = None,
    expected_binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    passage = status.get("passage")
    passage = passage if isinstance(passage, Mapping) else {}
    # V30/V32 share one live coordinator. Its public snapshot calls this
    # ``personvit_schedule`` and uses the runtime's own field names. Keep this
    # reader aligned with that actual public contract instead of inventing a
    # second schema and then treating absent invented fields as drift.
    schedule = passage.get("personvit_schedule")
    schedule = schedule if isinstance(schedule, Mapping) else {}
    streams = status.get("streams")
    streams = streams if isinstance(streams, Mapping) else {}

    published_ns = status.get("published_at_monotonic_ns")
    now_ns = time.monotonic_ns() if monotonic_ns is None else monotonic_ns
    age_seconds = None
    if isinstance(published_ns, int) and published_ns >= 0:
        age_seconds = round(max(0.0, (now_ns - published_ns) / 1_000_000_000.0), 3)

    expected = dict(
        expected_binding
        or {
            "mode": PRODUCTION_PASSAGE_MODE,
            "candidate_id": PRODUCTION_PASSAGE_CANDIDATE_ID,
            "profile_sha256": PRODUCTION_PASSAGE_PROFILE_SHA256,
        }
    )
    live_binding = {
        "mode": passage.get("mode"),
        "candidate_id": passage.get("candidate_id"),
        "profile_sha256": passage.get("profile_sha256"),
    }
    binding_matches = all(live_binding.get(key) == value for key, value in expected.items())
    live_model_sha = passage.get("personvit_model_sha256")
    model_status_confirms = (
        live_model_sha == PRODUCTION_PASSAGE_MODEL_SHA256
        if isinstance(live_model_sha, str) and live_model_sha
        else None
    )

    return {
        "schema_version": 1,
        "record_type": "passage_runtime_boundary",
        "read_at_utc": datetime.now(timezone.utc).isoformat(),
        "status_age_seconds": age_seconds,
        "engine": {
            "state": status.get("state"),
            "error": status.get("error"),
        },
        "production_binding": {
            "expected": expected,
            "live": live_binding,
            "matches": binding_matches,
        },
        "personvit_model_contract": {
            # TensorRTPersonViT validates this frozen ONNX hash, the TensorRT
            # manifest's model hash, and the engine hash during engine startup.
            # The current engine status does not publish the model hash, so do
            # not turn that absence into a false runtime mismatch.
            "expected_sha256": PRODUCTION_PASSAGE_MODEL_SHA256,
            "live_status_sha256": live_model_sha,
            "live_status_confirms": model_status_confirms,
            "enforced_on_engine_initialization": True,
        },
        "passage": {
            "enabled": passage.get("enabled") if isinstance(passage.get("enabled"), bool) else None,
            "shadow_only": (
                passage.get("shadow_only") if isinstance(passage.get("shadow_only"), bool) else None
            ),
            "mode": passage.get("mode"),
            "candidate_id": passage.get("candidate_id"),
            "profile_sha256": passage.get("profile_sha256"),
            "personvit_model_sha256": passage.get("personvit_model_sha256"),
            "inference_schedule": {
                "schedule_id": schedule.get("schedule_id"),
                "hot_refresh_ms": _number(schedule.get("hot_refresh_ms")),
                "hold_ms": _number(schedule.get("hot_hold_ms")),
                "cold_refresh_ms": _number(schedule.get("cold_refresh_ms")),
                "max_batch_size": _number(schedule.get("maximum_batch")),
            },
        },
        "streams": {
            "A": _stream_boundary(streams.get("A")),
            "B": _stream_boundary(streams.get("B")),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS_PATH)
    args = parser.parse_args()
    try:
        payload = json.loads(args.status.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"could not read live engine status: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("live engine status is not a JSON object")
    print(json.dumps(safe_runtime_boundary(payload), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
