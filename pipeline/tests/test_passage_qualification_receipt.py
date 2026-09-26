from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = ROOT / "pipeline/validation/receipts/passage-h025-qualification.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_passage_qualification_receipt_source_parity_matches_main() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8-sig"))
    parity = receipt["source_parity"]
    expected_paths = {
        "active_residual_runtime_sha256": "pipeline/src/smartcampus/passage/active_residual_runtime.py",
        "crosscamera_sha256": "pipeline/src/smartcampus/passage/crosscamera.py",
        "engine_sha256": "pipeline/src/smartcampus/runtime/engine.py",
        "scheduler_sha256": "pipeline/src/smartcampus/runtime/scheduler.py",
        "passage_publish_sha256": "pipeline/src/smartcampus/runtime/passage_publish.py",
        "config_sha256": "config.json",
        "config_parser_sha256": "pipeline/src/smartcampus/config.py",
        "production_runtime_check_sha256": "jetson/services/check_production_runtime.py",
    }

    assert set(parity) == set(expected_paths)
    for field, relative in expected_paths.items():
        assert parity[field] == _sha256(ROOT / relative), field


def test_passage_qualification_receipt_keeps_candidate_fenced() -> None:
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8-sig"))
    candidate = receipt["candidate"]

    assert candidate["id"] == "active-residual-h025-s421"
    assert candidate["mode"] == "active_residual"
    assert candidate["qualification_only"] is True
    assert receipt["jetson_qualification"]["standard_soak"]["all_gates_passed"] is True
    assert (
        receipt["jetson_qualification"]["recording_stress_soak"]["all_gates_passed"]
        is True
    )
