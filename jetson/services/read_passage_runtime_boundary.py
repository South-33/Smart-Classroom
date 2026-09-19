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
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "pipeline" / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


DEFAULT_STATUS_PATH = Path("/dev/shm/smartcampus/status.json")
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def production_expected_binding(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Resolve the one live Passage binding from root config.json.

    The root production config owns the active Passage mode/candidate/model. Retired
    V30/V32 profile modules are historical research inputs and must not define this
    operational boundary.
    """

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"production config is not a JSON object: {config_path}")
    raw_passage = payload.get("passage")
    passage = raw_passage if isinstance(raw_passage, Mapping) else {}
    enabled = passage.get("enabled")
    enabled = enabled if isinstance(enabled, bool) else False
    expected: dict[str, Any] = {
        "enabled": enabled,
        "mode": passage.get("mode"),
        "candidate_id": passage.get("candidate_id"),
    }
    model_path = passage.get("model_path")
    if enabled:
        if not isinstance(model_path, str) or not model_path.strip():
            raise RuntimeError("enabled production Passage is missing passage.model_path")
        resolved_model = Path(model_path)
        if not resolved_model.is_absolute():
            resolved_model = config_path.parent / resolved_model
        if not resolved_model.is_file():
            raise RuntimeError(f"production Passage model is missing: {resolved_model}")
        expected["model_sha256"] = _sha256(resolved_model)
    return expected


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

    expected = dict(expected_binding or production_expected_binding())
    live_binding = {
        "enabled": passage.get("enabled") if isinstance(passage.get("enabled"), bool) else None,
        "mode": passage.get("mode"),
        "candidate_id": passage.get("candidate_id"),
        "model_sha256": passage.get("model_sha256"),
        "profile_sha256": passage.get("profile_sha256"),
    }
    binding_matches = all(live_binding.get(key) == value for key, value in expected.items())
    live_model_sha = passage.get("personvit_model_sha256")
    expected_personvit_sha = expected.get("personvit_model_sha256")
    model_status_confirms = (
        live_model_sha == expected_personvit_sha
        if isinstance(live_model_sha, str)
        and live_model_sha
        and isinstance(expected_personvit_sha, str)
        and expected_personvit_sha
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
            # Historical V30/V32 compatibility only. The current anonymous
            # pilot binds its own model_sha256 in production_binding above.
            "expected_sha256": expected_personvit_sha,
            "live_status_sha256": live_model_sha,
            "live_status_confirms": model_status_confirms,
            "enforced_on_engine_initialization": None,
        },
        "passage": {
            "enabled": passage.get("enabled") if isinstance(passage.get("enabled"), bool) else None,
            "shadow_only": (
                passage.get("shadow_only") if isinstance(passage.get("shadow_only"), bool) else None
            ),
            "mode": passage.get("mode"),
            "candidate_id": passage.get("candidate_id"),
            "model_sha256": passage.get("model_sha256"),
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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    try:
        payload = json.loads(args.status.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"could not read live engine status: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit("live engine status is not a JSON object")
    try:
        expected_binding = production_expected_binding(args.config)
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"could not resolve production Passage binding: {exc}") from exc
    print(
        json.dumps(
            safe_runtime_boundary(payload, expected_binding=expected_binding),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
