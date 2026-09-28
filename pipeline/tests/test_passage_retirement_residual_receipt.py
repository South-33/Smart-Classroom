from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = (
    ROOT
    / "pipeline/validation/receipts/passage-retirement-residual-synthetic-20260927.json"
)
RECEIPT_SOURCE_REVISION = "bc3173454359bb847f71088b60509c18332262a3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _receipt() -> dict:
    return json.loads(RECEIPT.read_text(encoding="utf-8-sig"))


def test_retirement_residual_receipt_artifact_hashes_match() -> None:
    receipt = _receipt()
    candidate = receipt["candidate"]
    for key in ("parent_model", "retirement_start_model"):
        artifact = candidate[key]
        assert artifact["sha256"] == _sha256(ROOT / artifact["path"]), key


def test_historical_retirement_receipt_matches_its_recorded_source() -> None:
    # The Sep-27 receipt describes this committed runtime, not every future
    # implementation. Keep the historical claim reproducible without freezing main.
    available = subprocess.run(
        ["git", "cat-file", "-e", f"{RECEIPT_SOURCE_REVISION}^{{commit}}"],
        cwd=ROOT, capture_output=True, check=False,
    )
    if available.returncode:
        pytest.skip("historical receipt source is unavailable in this shallow checkout")
    receipt = _receipt()
    parity = receipt["source_parity"]
    expected_paths = {
        "retirement_residual_runtime_sha256": (
            "pipeline/src/smartcampus/passage/retirement_residual_runtime.py"
        ),
        "pilot_runtime_sha256": "pipeline/src/smartcampus/passage/pilot_runtime.py",
        "settlement_sha256": "pipeline/src/smartcampus/passage/settlement.py",
        "track_sequence_sha256": "pipeline/src/smartcampus/passage/track_sequence.py",
        "engine_sha256": "pipeline/src/smartcampus/runtime/engine.py",
        "config_sha256": "pipeline/src/smartcampus/config.py",
    }
    assert set(parity) == set(expected_paths)
    for field, relative in expected_paths.items():
        source = subprocess.check_output(
            ["git", "show", f"{RECEIPT_SOURCE_REVISION}:{relative}"], cwd=ROOT,
        )
        # These two receipt hashes were taken from Windows working-tree bytes;
        # Git stores their LF-normalized source. Reconstruct those exact bytes.
        if field in {"engine_sha256", "config_sha256"}:
            source = source.replace(b"\n", b"\r\n")
        assert parity[field] == hashlib.sha256(source).hexdigest(), field


def test_retirement_residual_receipt_keeps_candidate_shadowed_until_field_accuracy() -> None:
    receipt = _receipt()
    candidate = receipt["candidate"]
    verification = receipt["verification"]

    assert candidate["id"] == "retirement-residual-h512-h025-s421"
    assert candidate["mode"] == "retirement_residual"
    assert candidate["shadow"] is True
    assert candidate["data_origin"] == "synthetic_only"
    assert verification["jetson_performance_qualified"] is True
    assert verification["exact_hash_runtime_evidence_collected"] is True
    assert verification["field_accuracy_evidence_collected"] is False
    assert verification["canonical_promotion_complete"] is False

    soak = receipt["live_jetson_shadow_soak"]
    assert soak["passed"] is True
    assert soak["candidate_id"] == candidate["id"]
    assert soak["parent_model_sha256"] == candidate["parent_model"]["sha256"]
    assert soak["retirement_start_model_sha256"] == candidate["retirement_start_model"]["sha256"]
    assert soak["shadow_worker"]["dropped_batches_end"] == 0


def test_retirement_residual_receipt_aggregate_matches_population_rows() -> None:
    gate = _receipt()["production_runtime_synthetic_gate"]
    rows = gate["populations"]

    assert gate["population_count"] == len(rows)
    assert gate["worlds"] == sum(row["worlds"] for row in rows)
    assert gate["truth_events"] == sum(row["truth_events"] for row in rows)
    for side in ("candidate", "baseline"):
        aggregate_key = "candidate" if side == "candidate" else "baseline_active_residual"
        aggregate = gate[aggregate_key]
        for metric in ("tp", "fp", "fn"):
            assert aggregate[metric] == sum(row[side][metric] for row in rows)

    delta = gate["delta_candidate_minus_baseline"]
    baseline = gate["baseline_active_residual"]
    candidate = gate["candidate"]
    assert delta["tp"] == candidate["tp"] - baseline["tp"]
    assert delta["fp"] == candidate["fp"] - baseline["fp"]
    assert delta["fn"] == candidate["fn"] - baseline["fn"]
