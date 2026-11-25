import json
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
