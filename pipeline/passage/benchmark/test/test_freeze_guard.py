from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from pipeline.passage.benchmark.freeze_guard import (
    _git_helper_state,
    verify_freeze_helper,
    verify_helper_preflight,
    verify_imported_module_attributes,
)


def _git(tmp_path: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _commit_helper(tmp_path: Path, helper: Path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "Passage Test")
    _git(tmp_path, "config", "user.email", "passage-test@example.invalid")
    _git(tmp_path, "add", helper.name)
    _git(tmp_path, "commit", "-qm", "freeze helper")


def _write_receipt(path: Path, helper_sha256: str) -> None:
    path.write_text(
        json.dumps({"bindings": {"helper_sha256": helper_sha256}}),
        encoding="utf-8",
    )


def test_verify_freeze_helper_matches_exact_bytes(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_bytes(b"print('frozen')\n")
    receipt = tmp_path / "freeze.json"
    _write_receipt(receipt, hashlib.sha256(helper.read_bytes()).hexdigest())

    result = verify_freeze_helper(receipt, helper)

    assert result["matched"] is True
    assert result["valid"] is True
    assert result["helper_exists"] is True
    assert result["actual_sha256"] == result["expected_sha256"]


def test_verify_freeze_helper_detects_changed_bytes(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_bytes(b"print('frozen')\n")
    receipt = tmp_path / "freeze.json"
    _write_receipt(receipt, hashlib.sha256(helper.read_bytes()).hexdigest())
    helper.write_bytes(b"print('changed')\n")

    result = verify_freeze_helper(receipt, helper)

    assert result["matched"] is False
    assert result["valid"] is False
    assert result["helper_exists"] is True


def test_verify_freeze_helper_detects_missing_helper(tmp_path: Path) -> None:
    receipt = tmp_path / "freeze.json"
    _write_receipt(receipt, "0" * 64)

    result = verify_freeze_helper(receipt, tmp_path / "missing.py")

    assert result["matched"] is False
    assert result["valid"] is False
    assert result["helper_exists"] is False
    assert result["actual_sha256"] is None


def test_verify_freeze_helper_rejects_missing_binding(tmp_path: Path) -> None:
    receipt = tmp_path / "freeze.json"
    receipt.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="bindings object"):
        verify_freeze_helper(receipt, tmp_path / "probe.py")


def test_imported_module_attribute_guard_accepts_resolvable_chain(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text(
        "import pathlib as paths\n\n"
        "def probe():\n"
        "    return paths.Path.cwd()\n",
        encoding="utf-8",
    )

    result = verify_imported_module_attributes(helper)

    assert result["valid"] is True
    assert result["checked"] >= 2
    assert result["errors"] == []


def test_imported_module_attribute_guard_rejects_missing_chain(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text(
        "import pathlib as paths\n\n"
        "def probe():\n"
        "    return paths.Path._definitely_missing_passage_helper()\n",
        encoding="utf-8",
    )

    result = verify_imported_module_attributes(helper)

    assert result["valid"] is False
    assert result["errors"] == [
        {
            "line": 4,
            "chain": "paths.Path._definitely_missing_passage_helper",
            "missing_after": "paths.Path",
            "missing_attribute": "_definitely_missing_passage_helper",
        }
    ]


def test_helper_preflight_needs_no_freeze_receipt(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("import pathlib as paths\nVALUE = paths.Path.cwd()\n", encoding="utf-8")

    result = verify_helper_preflight(helper)

    assert result["receipt"] is None
    assert result["helper_exists"] is True
    assert result["valid"] is True


def test_committed_helper_state_accepts_clean_head_blob(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    _commit_helper(tmp_path, helper)

    result = _git_helper_state(helper)

    assert result["tracked"] is True
    assert result["clean_against_head"] is True
    assert result["valid"] is True


def test_freeze_helper_commit_seal_rejects_post_commit_edit(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    _commit_helper(tmp_path, helper)
    receipt = tmp_path / "freeze.json"
    _write_receipt(receipt, hashlib.sha256(helper.read_bytes()).hexdigest())
    helper.write_text("VALUE = 2\n", encoding="utf-8")
    _write_receipt(receipt, hashlib.sha256(helper.read_bytes()).hexdigest())

    result = verify_freeze_helper(receipt, helper, require_committed=True)

    assert result["matched"] is True
    assert result["committed_helper"]["tracked"] is True
    assert result["committed_helper"]["clean_against_head"] is False
    assert result["valid"] is False


def test_freeze_helper_commit_seal_accepts_committed_frozen_bytes(tmp_path: Path) -> None:
    helper = tmp_path / "probe.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    _commit_helper(tmp_path, helper)
    receipt = tmp_path / "freeze.json"
    _write_receipt(receipt, hashlib.sha256(helper.read_bytes()).hexdigest())

    result = verify_freeze_helper(receipt, helper, require_committed=True)

    assert result["matched"] is True
    assert result["committed_helper"]["valid"] is True
    assert result["valid"] is True
