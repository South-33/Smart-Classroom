#!/usr/bin/env python3
"""Read the candidate-blind validation-audit opportunity boundary.

This is intentionally narrower than exposing recorder files directly. It emits
only scheduler/accounting fields, Camera A signal scalars sampled before any
candidate outcome is consulted, and the frozen passage runtime binding. It must
never expose tracks, identities, occupancy, passage events, trigger reasons, or
recording pixels.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_COLLECTOR_SOURCE = ROOT_DIR / "pipeline" / "src" / "smartcampus" / "runtime" / "automatic_recording.py"
PASSAGE_BINDING_FIELDS = (
    "mode",
    "candidate_id",
    "qualification_only",
    "model_sha256",
    "profile_sha256",
    "parent_model_sha256",
    "rolling_proposer_model_sha256",
    "pair_scorer_sha256",
)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _safe_row(row: Mapping[str, Any]) -> dict[str, Any]:
    input_state = row.get("input")
    input_state = input_state if isinstance(input_state, Mapping) else {}
    runtime = row.get("runtime_binding")
    runtime = runtime if isinstance(runtime, Mapping) else {}
    safe = {
        "schema_version": _integer(row.get("schema_version")),
        "opportunity_id": row.get("opportunity_id"),
        "observed_at_utc": row.get("observed_at_utc"),
        "boot_id": row.get("boot_id"),
        "scheduled_monotonic_seconds": _finite_number(row.get("scheduled_monotonic_seconds")),
        "lateness_seconds": _finite_number(row.get("lateness_seconds")),
        "disposition": row.get("disposition"),
        "input": {
            "camera": input_state.get("camera"),
            "signal_gate_enabled": (
                input_state.get("signal_gate_enabled")
                if isinstance(input_state.get("signal_gate_enabled"), bool)
                else None
            ),
            "usable": input_state.get("usable") if isinstance(input_state.get("usable"), bool) else None,
            "luma": _finite_number(input_state.get("luma")),
            "contrast": _finite_number(input_state.get("contrast")),
        },
        "runtime_binding": {
            field: runtime.get(field)
            for field in PASSAGE_BINDING_FIELDS
            if runtime.get(field) not in (None, "")
        },
    }
    session_id = row.get("session_id")
    if isinstance(session_id, str) and session_id:
        safe["session_id"] = session_id
    return safe


def _safe_counter_state(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "boot_id": row.get("validation_audit_schedule_boot_id", row.get("boot_id")),
        "next_monotonic_seconds": _finite_number(
            row.get("next_validation_audit_monotonic_seconds", row.get("next_monotonic_seconds"))
        ),
        "missed_count": _integer(row.get("validation_audit_missed_count", row.get("missed_count"))),
        "reset_count": _integer(
            row.get("validation_audit_schedule_reset_count", row.get("reset_count"))
        ),
        "opportunity_count": _integer(
            row.get("validation_audit_opportunity_count", row.get("opportunity_count"))
        ),
        "input_usable_count": _integer(
            row.get("validation_audit_input_usable_count", row.get("input_usable_count"))
        ),
        "input_unavailable_count": _integer(
            row.get("validation_audit_input_unavailable_count", row.get("input_unavailable_count"))
        ),
        "input_unknown_count": _integer(
            row.get("validation_audit_input_unknown_count", row.get("input_unknown_count"))
        ),
        "operational_missed_count": _integer(
            row.get("validation_audit_operational_missed_count", row.get("operational_missed_count"))
        ),
    }


def safe_snapshot(
    status: Mapping[str, Any],
    schedule: Mapping[str, Any],
    ledger_bytes: bytes | None,
    *,
    collector_source_sha256: str | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if ledger_bytes:
        for line_number, line in enumerate(ledger_bytes.decode("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"opportunity ledger line {line_number} is invalid JSON") from exc
            if not isinstance(raw, Mapping):
                raise RuntimeError(f"opportunity ledger line {line_number} is not an object")
            rows.append(_safe_row(raw))

    return {
        "schema_version": 1,
        "record_type": "validation_audit_opportunity_boundary",
        "input_contract": (
            "recorder scheduler counters plus pre-outcome Camera A signal scalars and passage runtime binding only; "
            "no tracks, identities, occupancy, passage events, trigger reasons, manifests, samples, or pixels"
        ),
        "collector": {
            "pid": _integer(status.get("pid")),
            "implementation_sha256": status.get("implementation_sha256"),
            "source_file_sha256": collector_source_sha256,
            "mode": status.get("mode"),
            "validation_audit_active": bool(status.get("validation_audit_active")),
            "duration_seconds": _finite_number(status.get("validation_audit_duration_seconds")),
            "interval_seconds": _finite_number(status.get("validation_audit_interval_seconds")),
            "jitter_seconds": _finite_number(status.get("validation_audit_jitter_seconds")),
            "require_passage_input_usable": bool(
                status.get("validation_audit_require_passage_input_usable")
            ),
            "schedule_persisted": bool(status.get("validation_audit_schedule_persisted")),
            **_safe_counter_state(status),
        },
        "persisted_schedule": _safe_counter_state(schedule),
        "ledger": {
            "present": ledger_bytes is not None,
            "bytes": len(ledger_bytes or b""),
            "sha256": hashlib.sha256(ledger_bytes or b"").hexdigest(),
            "row_count": len(rows),
            "rows": rows,
        },
    }


def main() -> int:
    state_dir = Path.home() / ".local" / "state" / "smartcampus" / "recorder"
    status_path = state_dir / "status.json"
    schedule_path = state_dir / "validation_audit_schedule.json"
    ledger_path = state_dir / "validation_audit_opportunities.jsonl"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    if not isinstance(status, Mapping) or not isinstance(schedule, Mapping):
        raise RuntimeError("recorder status and schedule must be JSON objects")
    ledger_bytes = ledger_path.read_bytes() if ledger_path.is_file() else None
    print(
        json.dumps(
            safe_snapshot(
                status,
                schedule,
                ledger_bytes,
                collector_source_sha256=_sha256_file(DEFAULT_COLLECTOR_SOURCE),
            ),
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
