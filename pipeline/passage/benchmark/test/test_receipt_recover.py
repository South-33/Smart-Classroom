import hashlib
from pathlib import Path
import subprocess

import pytest

from pipeline.passage.benchmark.receipt_recover import locate


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_locate_exact_revision_after_edit_and_delete(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "core.autocrlf", "false")
    name = "probe.py"
    path = tmp_path / name
    original = b"one\n"
    path.write_bytes(original)
    git(tmp_path, "add", name)
    git(tmp_path, "commit", "-qm", "original")
    first = git(tmp_path, "rev-parse", "HEAD")
    assert locate(tmp_path, name, digest(original))["status"] == "worktree"
    path.write_bytes(b"two\n")
    git(tmp_path, "commit", "-qam", "edit")
    git(tmp_path, "rm", name)
    git(tmp_path, "commit", "-qm", "retire")
    result = locate(tmp_path, name, digest(original))
    assert result["status"] == "git"
    assert result["revision"] == first
    assert result["line_endings"] == "blob"
    assert not path.exists()
    crlf = locate(tmp_path, name, digest(b"one\r\n"))
    assert crlf["revision"] == first
    assert crlf["line_endings"] == "crlf"
    assert locate(tmp_path, name, digest(b"wrong"))["status"] == "not_found"
    assert locate(tmp_path, "absent.py", digest(original))["status"] == "not_found"


@pytest.mark.parametrize("name", ["../probe.py", "/probe.py", "C:/probe.py", "a\\b", "."])
def test_reject_nonrelative_paths(tmp_path, name):
    with pytest.raises(ValueError):
        locate(tmp_path, name, "a" * 64)


def test_reject_invalid_digest(tmp_path):
    with pytest.raises(ValueError):
        locate(tmp_path, "probe.py", "invalid")
