from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.frozen_plan_integrity import (
    verify_frozen_implementation,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    source = tmp_path / "candidate.py"
    source.write_text("candidate-v1\n", encoding="utf-8")
    other = tmp_path / "policy.py"
    other.write_text("policy-v1\n", encoding="utf-8")
    plan = _write_json(
        tmp_path / "plan.json",
        {
            "frozen_implementation": {
                "candidate": {"path": "candidate.py", "sha256": "bad-digest"},
                "policy": {"path": "policy.py", "sha256": _sha256(other)},
            }
        },
    )
    correction = _write_json(
        tmp_path / "correction.json",
        {
            "schema_version": 1,
            "mode": "frozen_plan_sha256_correction",
            "original_plan": {"path": "plan.json", "sha256": _sha256(plan)},
            "correction": {
                "json_path": "frozen_implementation.candidate.sha256",
                "path": "candidate.py",
                "recorded_sha256": "bad-digest",
                "corrected_sha256": _sha256(source),
            },
            "invariants": {
                "candidate_semantics_changed": False,
                "candidate_source_changed_after_plan_freeze": False,
                "candidate_output_opened_before_correction": False,
                "original_plan_left_unchanged": True,
            },
        },
    )
    return source, other, plan, correction


def test_frozen_plan_verifier_fails_closed_without_correction(tmp_path: Path) -> None:
    _source, _other, plan, _correction = _fixture(tmp_path)

    with pytest.raises(RuntimeError, match="SHA changed for candidate"):
        verify_frozen_implementation(plan_path=plan, repo_root=tmp_path)


def test_frozen_plan_verifier_accepts_one_hash_bound_digest_correction(tmp_path: Path) -> None:
    source, _other, plan, correction = _fixture(tmp_path)

    result = verify_frozen_implementation(
        plan_path=plan,
        repo_root=tmp_path,
        correction_path=correction,
    )

    assert result["verified"] is True
    candidate = next(item for item in result["checks"] if item["key"] == "candidate")
    assert candidate["sha256"] == _sha256(source)
    assert candidate["corrected_digest"] is True


def test_frozen_plan_verifier_rejects_correction_bound_to_other_plan(tmp_path: Path) -> None:
    _source, _other, plan, correction = _fixture(tmp_path)
    payload = json.loads(correction.read_text(encoding="utf-8"))
    payload["original_plan"]["sha256"] = "0" * 64
    _write_json(correction, payload)

    with pytest.raises(RuntimeError, match="binds a different plan"):
        verify_frozen_implementation(
            plan_path=plan,
            repo_root=tmp_path,
            correction_path=correction,
        )


def test_frozen_plan_verifier_rejects_path_or_semantic_changes(tmp_path: Path) -> None:
    _source, _other, plan, correction = _fixture(tmp_path)
    payload = json.loads(correction.read_text(encoding="utf-8"))
    payload["correction"]["path"] = "other.py"
    _write_json(correction, payload)

    with pytest.raises(RuntimeError, match="may not change"):
        verify_frozen_implementation(
            plan_path=plan,
            repo_root=tmp_path,
            correction_path=correction,
        )

    _source, _other, plan, correction = _fixture(tmp_path)
    payload = json.loads(correction.read_text(encoding="utf-8"))
    payload["invariants"]["candidate_semantics_changed"] = True
    _write_json(correction, payload)
    with pytest.raises(RuntimeError, match="cannot change candidate semantics"):
        verify_frozen_implementation(
            plan_path=plan,
            repo_root=tmp_path,
            correction_path=correction,
        )
