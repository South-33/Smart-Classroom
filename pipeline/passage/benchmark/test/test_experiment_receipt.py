import json
import subprocess
import sys

import pytest

from pipeline.passage.benchmark import experiment_receipt as receipt
from pipeline.passage.training.source_binding import sha256_file


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    helper = tmp_path / "probe.py"
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    test = tmp_path / "test_probe.py"
    test.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    source = tmp_path / "source.json"
    write(source, {"data": 1})
    draft = tmp_path / "draft.json"
    write(draft, dict(kind="demo_freeze", date="2026-11-26",
                      helper_path="probe.py", result_path="result.json",
                      bindings={"files": {"source.json": sha256_file(source)}},
                      scope="demo", target="demo failure", method="demo test",
                      gate="demo acceptance rule", limits="synthetic only"))
    monkeypatch.setattr(receipt, "preflight",
                        lambda **kwargs: {"valid": True,
                                          "guard": {"committed_helper": {"head": "a" * 40}}})
    monkeypatch.setattr(receipt.subprocess, "check_output", lambda *a, **k: "a" * 40)
    return tmp_path, draft, test


def test_seal_and_verify_exact_bindings(experiment):
    root, draft, test = experiment
    freeze = root / "freeze.json"
    sealed = receipt.seal(root, draft, freeze, [test])
    f = json.loads(freeze.read_bytes())
    assert f["bindings"]["files"]["test_probe.py"] == sha256_file(test)
    assert f["bindings"]["files"]["source.json"] == sha256_file(root / "source.json")
    assert f["revision"] == "a" * 40
    assert sealed["freeze_sha256"] == sha256_file(freeze)
    assert b"\r\n" not in freeze.read_bytes()
    write(root / "result.json", dict(freeze_sha256=sealed["freeze_sha256"],
                                     bindings=f["bindings"], decision="rejected",
                                     summary={"tp": 1}))
    verified = receipt.verify(root, freeze, expected_sha256=sealed["freeze_sha256"])
    assert verified["valid"]
    assert verified["raw_decision"] == "rejected"
    assert verified["summary"] == {"tp": 1}
    assert verified["result_sha256"] == sha256_file(root / "result.json")
    with pytest.raises(FileExistsError):
        receipt.seal(root, draft, freeze, [test])


def test_drift_rejected_before_preflight(experiment, monkeypatch):
    root, draft, test = experiment
    write(root / "source.json", {"data": 2})
    monkeypatch.setattr(receipt, "preflight", lambda **k: pytest.fail("preflight ran"))
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.seal(root, draft, root / "freeze.json", [test])
    assert not (root / "freeze.json").exists()


def test_failed_preflight_never_writes_freeze(experiment, monkeypatch):
    root, draft, test = experiment
    monkeypatch.setattr(receipt, "preflight", lambda **k: {"valid": False})
    with pytest.raises(ValueError, match="preflight failed"):
        receipt.seal(root, draft, root / "freeze.json", [test])
    assert not (root / "freeze.json").exists()


def test_inputs_changed_during_preflight_are_rejected(experiment, monkeypatch):
    root, draft, test = experiment

    def preflight(**kwargs):
        test.write_text("def test_ok():\n    assert False\n", encoding="utf-8")
        return {"valid": True, "guard": {"committed_helper": {"head": "a" * 40}}}

    monkeypatch.setattr(receipt, "preflight", preflight)
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.seal(root, draft, root / "freeze.json", [test])
    assert not (root / "freeze.json").exists()


@pytest.mark.parametrize("field", ["bindings", "freeze_sha256", "decision"])
def test_verify_rejects_invalid_result_contract(experiment, field):
    root, draft, test = experiment
    freeze = root / "freeze.json"
    sealed = receipt.seal(root, draft, freeze, [test])
    f = json.loads(freeze.read_bytes())
    raw = dict(freeze_sha256=sealed["freeze_sha256"], bindings=f["bindings"],
               decision="passed")
    raw[field] = None
    write(root / "result.json", raw)
    with pytest.raises(ValueError):
        receipt.verify(root, freeze)


def test_verify_rejects_changed_input(experiment):
    root, draft, test = experiment
    freeze = root / "freeze.json"
    sealed = receipt.seal(root, draft, freeze, [test])
    f = json.loads(freeze.read_bytes())
    write(root / "result.json", dict(freeze_sha256=sealed["freeze_sha256"],
                                     bindings=f["bindings"], decision="passed"))
    write(root / "source.json", {"data": 2})
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.verify(root, freeze)


@pytest.fixture
def completed(experiment):
    root, draft, test = experiment
    freeze = root / "freeze.json"
    sealed = receipt.seal(root, draft, freeze, [test])
    f = json.loads(freeze.read_bytes())
    checkpoint = root / "scene.json"
    write(checkpoint, {"measurement": 1})
    raw = dict(freeze_sha256=sealed["freeze_sha256"], bindings=f["bindings"],
               decision="passed", cases=[{"source": checkpoint.name,
                                         "sha256": sha256_file(checkpoint)}],
               scores={"tp": 1, "fp": 0, "fn": 0})
    write(root / "result.json", raw)
    authored = root / "decision-draft.json"
    write(authored, dict(kind="demo_result", date="2026-11-26",
                         decision="accepted", reason="fixture passed",
                         next_action="next test"))
    return root, freeze, sealed["freeze_sha256"], authored


def test_record_and_derive_verified_parent(completed):
    root, freeze, digest, authored = completed
    decision = root / "decision.json"
    r = receipt.record(root, freeze, digest, authored, decision,
                       copy_fields=["scores", "cases"], case_path="source")
    assert r["verified_cases"] == 1
    parent = json.loads(decision.read_bytes())
    assert parent["scores"] == {"tp": 1, "fp": 0, "fn": 0}
    assert parent["raw_decision"] == "passed"
    assert parent["decision"] == "accepted"
    assert parent["limits"] == "synthetic only"
    child = root / "child.json"
    derived = root / "derived.json"
    write(root / "extra.json", {"data": 2})
    write(child, dict(kind="child", bindings={"files": {"extra.json": None}}))
    receipt.derive(root, decision, child, derived, case_path="source")
    files = json.loads(derived.read_bytes())["bindings"]["files"]
    assert set(files) == {"source.json", "test_probe.py", "probe.py",
                          "freeze.json", "result.json", "decision.json",
                          "scene.json", "extra.json"}
    assert all(sha256_file(root / name) == digest for name, digest in files.items())
    with pytest.raises(FileExistsError):
        receipt.derive(root, decision, child, derived, case_path="source")


def test_record_rejects_checkpoint_drift_and_authored_header(completed):
    root, freeze, digest, authored = completed
    decision = root / "decision.json"
    original = (root / "scene.json").read_bytes()
    write(root / "scene.json", {"measurement": 2})
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.record(root, freeze, digest, authored, decision, case_path="source")
    (root / "scene.json").write_bytes(original)
    draft = json.loads(authored.read_bytes())
    write(authored, dict(draft, raw_decision="invented"))
    with pytest.raises(ValueError, match="must not supply"):
        receipt.record(root, freeze, digest, authored, decision)
    assert not decision.exists()


def test_derive_rejects_parent_drift_and_binding_override(completed):
    root, freeze, digest, authored = completed
    decision = root / "decision.json"
    receipt.record(root, freeze, digest, authored, decision)
    child = root / "child.json"
    derived = root / "derived.json"
    parent = json.loads(decision.read_bytes())
    write(child, {"bindings": {"files": {"source.json": "0" * 64}}})
    with pytest.raises(ValueError, match="cannot change inherited"):
        receipt.derive(root, decision, child, derived)
    write(child, {})
    write(decision, dict(parent, result_sha256="0" * 64))
    with pytest.raises(ValueError, match="parent receipt differs"):
        receipt.derive(root, decision, child, derived)
    write(decision, parent)
    write(root / "source.json", {"data": 2})
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.derive(root, decision, child, derived)
    assert not derived.exists()


def test_derive_merges_standard_and_explicit_legacy_parents(completed):
    root, freeze, digest, authored = completed
    decision = root / "decision.json"
    receipt.record(root, freeze, digest, authored, decision, case_path="source")
    legacy_freeze = root / "legacy-freeze.json"
    legacy_result = root / "legacy-result.json"
    legacy = root / "legacy-receipt.json"
    payload = json.loads(freeze.read_bytes())
    payload.pop("revision")
    extra = root / "legacy-input.json"
    write(extra, {"legacy": 1})
    payload["bindings"]["files"][extra.name] = sha256_file(extra)
    payload["result_path"] = legacy_result.name
    write(legacy_freeze, payload)
    write(legacy_result, dict(freeze_sha256=sha256_file(legacy_freeze),
                              bindings=payload["bindings"], decision="old_result"))
    write(legacy, dict(freeze_path=legacy_freeze.name, freeze_sha256=sha256_file(legacy_freeze),
                       result_path=legacy_result.name, result_sha256=sha256_file(legacy_result),
                       helper_sha256=payload["bindings"]["helper_sha256"], scope=payload["scope"],
                       verification={"bound_files": len(payload["bindings"]["files"])}))
    draft, output = root / "child.json", root / "derived.json"
    write(draft, {})
    result = receipt.derive(root, [decision], draft, output, legacy_parents=[legacy])
    assert [p["legacy"] for p in result["parents"]] == [False, True]
    files = json.loads(output.read_bytes())["bindings"]["files"]
    assert set(files) == {"source.json", "test_probe.py", "probe.py",
                          "freeze.json", "result.json", "decision.json",
                          "legacy-freeze.json", "legacy-result.json",
                          "legacy-receipt.json", "legacy-input.json"}
    assert all(sha256_file(root / name) == digest for name, digest in files.items())
    # A missing historical revision is not a standardized sealed receipt.
    with pytest.raises(KeyError, match="revision"):
        receipt.derive(root, legacy, draft, root / "strict.json")
    parent = json.loads(legacy.read_bytes())
    write(legacy, dict(parent, result_sha256="0" * 64))
    with pytest.raises(ValueError, match="parent receipt differs: result_sha256"):
        receipt.derive(root, [decision], draft, root / "bad.json", legacy_parents=[legacy])
    write(legacy, parent)
    write(extra, {"legacy": 2})
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.derive(root, [decision], draft, root / "bad.json", legacy_parents=[legacy])
    assert not (root / "bad.json").exists()


def test_derive_rejects_duplicate_and_conflicting_parents(completed, monkeypatch):
    root, freeze, digest, authored = completed
    decision = root / "decision.json"
    receipt.record(root, freeze, digest, authored, decision)
    draft, output = root / "child.json", root / "derived.json"
    write(draft, {})
    with pytest.raises(ValueError, match="duplicate parent"):
        receipt.derive(root, [decision, decision], draft, output)
    # Model two parent checks succeeding at different moments while a shared
    # dependency changes. Never silently choose either expected digest.
    other = root / "other.json"
    monkeypatch.setattr(receipt, "_parent_files",
                        lambda root, path, **kw: {"source.json": "a" * 64 if path == decision else "b" * 64})
    with pytest.raises(ValueError, match="conflicting parent binding"):
        receipt.derive(root, [decision, other], draft, output)
    assert not output.exists()


def test_legacy_claimed_revision_must_match_committed_helper(completed, monkeypatch):
    root, freeze, digest, authored = completed
    decision = root / "decision.json"
    receipt.record(root, freeze, digest, authored, decision)
    payload = json.loads(freeze.read_bytes())
    payload.pop("revision")
    write(freeze, payload)
    raw = json.loads((root / "result.json").read_bytes())
    write(root / "result.json", dict(raw, freeze_sha256=sha256_file(freeze)))
    parent = json.loads(decision.read_bytes())
    write(decision, dict(parent, freeze_sha256=sha256_file(freeze),
                         result_sha256=sha256_file(root / "result.json")))
    draft = root / "child.json"
    write(draft, {})
    monkeypatch.setattr(receipt.subprocess, "check_output", lambda *a, **k: b"wrong helper bytes")
    with pytest.raises(ValueError, match="historical helper revision differs"):
        receipt.derive(root, [], draft, root / "bad.json", legacy_parents=[decision])
    monkeypatch.setattr(receipt.subprocess, "check_output", lambda *a, **k: (root / "probe.py").read_bytes())
    assert receipt.derive(root, [], draft, root / "derived.json", legacy_parents=[decision])["valid"]


def test_existing_result_and_path_collision_refused(experiment):
    root, draft, test = experiment
    write(root / "result.json", {"decision": "done"})
    with pytest.raises(FileExistsError):
        receipt.seal(root, draft, root / "freeze.json", [test])
    with pytest.raises(ValueError, match="collide"):
        f = json.loads(draft.read_bytes())
        f["result_path"] = "freeze.json"
        write(draft, f)
        receipt.seal(root, draft, root / "freeze.json", [test])


def test_noncanonical_path_refused(experiment):
    root, draft, test = experiment
    f = json.loads(draft.read_bytes())
    f["bindings"]["files"]["sub/../source.json"] = None
    write(draft, f)
    with pytest.raises(ValueError, match="canonical repo-relative"):
        receipt.seal(root, draft, root / "freeze.json", [test])


def test_invalid_json_serialization_does_not_leave_partial_freeze(experiment):
    root, draft, test = experiment
    f = json.loads(draft.read_bytes())
    f["bad"] = float("nan")
    write(draft, f)
    with pytest.raises(ValueError, match="Out of range"):
        receipt.seal(root, draft, root / "freeze.json", [test])
    assert not (root / "freeze.json").exists()


def test_run_derives_command_and_verifies_existing_without_launch(experiment, monkeypatch):
    root, draft, test = experiment
    freeze = root / "demo-freeze-20261126.json"
    sealed = receipt.seal(root, draft, freeze, [test])
    frozen = json.loads(freeze.read_bytes())
    calls = []

    def launch(**kwargs):
        calls.append(kwargs)
        write(root / "result.json", dict(freeze_sha256=sealed["freeze_sha256"],
                                         bindings=frozen["bindings"], decision="passed",
                                         summary={"rows": list(range(100))}))

    monkeypatch.setattr(receipt, "run_scientific_command", launch)
    result = receipt.run_or_verify(root, freeze, expected_sha256=sealed["freeze_sha256"])
    assert result["disposition"] == "ran"
    assert result["result_sha256"] == sha256_file(root / "result.json")
    assert "summary" not in result
    assert calls == [dict(root=root, action="demo", helper=root / "probe.py",
                          receipt=freeze, result=root / "result.json",
                          command=[sys.executable, "-m", "probe", "--freeze", freeze.name])]
    again = receipt.run_or_verify(root, freeze, expected_sha256=sealed["freeze_sha256"])
    assert again == dict(result, disposition="verified_existing")
    assert len(calls) == 1


def test_run_rejects_drift_and_incomplete_result(experiment, monkeypatch):
    root, draft, test = experiment
    freeze = root / "demo-freeze-20261126.json"
    sealed = receipt.seal(root, draft, freeze, [test])
    monkeypatch.setattr(receipt, "run_scientific_command", lambda **kwargs: pytest.fail("child launched"))
    with pytest.raises(ValueError, match="freeze digest differs"):
        receipt.run_or_verify(root, freeze, expected_sha256="0" * 64)
    source = root / "source.json"
    original = source.read_bytes()
    write(source, {"data": 2})
    with pytest.raises(ValueError, match="bound input changed"):
        receipt.run_or_verify(root, freeze, expected_sha256=sealed["freeze_sha256"])
    source.write_bytes(original)
    result = root / "result.json"
    result.write_bytes(b'{"decision":')
    with pytest.raises(ValueError):
        receipt.run_or_verify(root, freeze, expected_sha256=sealed["freeze_sha256"])
    assert result.read_bytes() == b'{"decision":'


def test_run_real_child_and_recovery(tmp_path):
    """Exercise the actual Git guard, lock, child process and strict verifier."""
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    helper = tmp_path / "probe.py"
    helper.write_text(
        "import hashlib, json, sys\n"
        "from pathlib import Path\n"
        "p = Path(sys.argv[2])\n"
        "raw = p.read_bytes()\n"
        "f = json.loads(raw)\n"
        "assert Path('.codex/passage-heavy-job.lock').is_file()\n"
        "result = dict(freeze_sha256=hashlib.sha256(raw).hexdigest(), "
        "bindings=f['bindings'], decision='fixture_pass')\n"
        "with Path(f['result_path']).open('x') as h: json.dump(result, h)\n",
        encoding="utf-8",
    )
    git("add", "probe.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    source = tmp_path / "source.json"
    write(source, {"data": 1})
    freeze = tmp_path / "demo-freeze-20261126.json"
    write(freeze, dict(helper_path="probe.py", result_path="result.json", revision="fixture",
                       scope="fixture only", bindings=dict(helper_sha256=sha256_file(helper),
                       files={"source.json": sha256_file(source)})))
    digest = sha256_file(freeze)
    result = receipt.run_or_verify(tmp_path, freeze, expected_sha256=digest)
    assert result["raw_decision"] == "fixture_pass"
    assert result["disposition"] == "ran"
    assert result["result_sha256"] == sha256_file(tmp_path / "result.json")
    assert not (tmp_path / ".codex/passage-heavy-job.lock").exists()
    assert receipt.run_or_verify(tmp_path, freeze, expected_sha256=digest) == dict(
        result, disposition="verified_existing")
