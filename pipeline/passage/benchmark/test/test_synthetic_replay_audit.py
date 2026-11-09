"""Exercise saved-event gate integrity without a model, GPU or camera."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from pipeline.passage.benchmark.synthetic_replay_audit import AuditFailure, audit
from pipeline.passage.benchmark.synthetic_actor_credit import credit_events


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _fixture(tmp_path):
    truth = {"actor_id": "a0", "direction": "entry", "timestamp_ms": 1500.0}
    source = {
        "kind": "synthetic_doorway_flow_source_freeze_v1",
        "groups": [{
            "name": "held_001", "direction": "entry",
            "arms": {
                "positive": {
                    "manifest_sha256": "1" * 64, "frames_sha256": "2" * 64,
                    "scene": "nonexistent/test/positive",
                    "source_frames": 42, "fps": 15.0, "truth": truth,
                },
                "control": {
                    "manifest_sha256": "3" * 64, "frames_sha256": "4" * 64,
                    "scene": "nonexistent/test/control",
                    "source_frames": 42, "fps": 15.0, "truth": None,
                },
            },
        }],
    }
    source_path = _write(tmp_path / "source.json", source)
    source_sha = sha256(source_path.read_bytes()).hexdigest()
    gate_path = _write(tmp_path / "gate.json", {
        "previously_reviewed_synthetic_holdout_freeze_sha256": source_sha,
        "holdout_families": ["held_001"],
    })
    rows = []
    for arm in ("positive", "control"):
        physical = [truth] if arm == "positive" else []
        expected = source["groups"][0]["arms"][arm]
        versions = {}
        for model, events in (
            ("original", []),
            ("challenger", [{"direction": "entry", "timestamp_ms": 1533.333}]
             if arm == "positive" else []),
        ):
            versions[model] = {
                "synthetic_case": "held_001",
                "physical_arm": arm,
                "source_manifest_sha256": expected["manifest_sha256"],
                "source_rgb_sha256": expected["frames_sha256"],
                "model_sha256": ("5" if model == "original" else "6") * 64,
                "events": deepcopy(events),
                "actor_truth": deepcopy(physical),
                "actor_credit": credit_events(events, physical),
            }
        rows.append({"family": "held_001", "arm": arm, **versions})
    replay = {
        "source_freeze_sha256": source_sha,
        "rows": rows,
        "counts": {
            "original": {"tp": 0, "fp": 0, "fn": 1},
            "challenger": {"tp": 1, "fp": 0, "fn": 0},
        },
    }
    result_path = _write(tmp_path / "replay.json", replay)
    return source_path, gate_path, result_path, replay


def test_recomputes_exact_credit_and_accepts_genuine_synthetic_gain(tmp_path):
    source, gate, replay, _ = _fixture(tmp_path)
    result = audit(source, [replay], gate_path=gate)
    assert result["paired_scenes"] == 2
    assert result["counts"] == {
        "original": {"tp": 0, "fp": 0, "fn": 1},
        "challenger": {"tp": 1, "fp": 0, "fn": 0},
    }
    assert result["preservation"]["passed"] is True
    assert result["reviewed_real_accuracy_claim_allowed"] is False


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda d: d["rows"][0]["challenger"]["actor_credit"].update(fp=7),
         "stored actor credit differs"),
        (lambda d: d["counts"]["challenger"].update(fp=1),
         "reported total"),
        (lambda d: d["rows"].pop(), "missing physical arms"),
        (lambda d: d["rows"].append(deepcopy(d["rows"][0])),
         "duplicate physical scene"),
        (lambda d: d["rows"][0]["challenger"].update(
            source_rgb_sha256="0" * 64), "source manifest or RGB hash changed"),
        (lambda d: d["rows"][0]["challenger"]["actor_truth"][0].update(
            timestamp_ms=1490.0), "physical truth changed"),
        (lambda d: d["rows"][0]["challenger"]["events"][0].update(
            timestamp_ms=float("nan")), "invalid event timestamp"),
        (lambda d: d["rows"][0]["challenger"]["events"][0].update(
            timestamp_ms=9000.0), "invalid event timestamp"),
        (lambda d: d.update(source_freeze_sha256="0" * 64),
         "replay not bound"),
    ],
)
def test_detects_research_claim_corruption(tmp_path, mutation, message):
    source, gate, path, saved = _fixture(tmp_path)
    mutation(saved)
    _write(path, saved)
    with pytest.raises(AuditFailure, match=message):
        audit(source, [path], gate_path=gate)


def test_rejects_posthoc_family_selection_and_split_replay(tmp_path):
    source, gate, replay, _ = _fixture(tmp_path)
    with pytest.raises(AuditFailure, match="predeclared gate"):
        audit(source, [replay], gate_path=gate, families={"something_else"})
    with pytest.raises(AuditFailure, match="duplicate physical scene"):
        audit(source, [replay, replay], gate_path=gate)


def test_all_events_in_hard_negative_controls_count_as_fp(tmp_path):
    source, gate, replay, saved = _fixture(tmp_path)
    control = saved["rows"][1]["challenger"]
    control["events"] = [{"direction": "exit", "timestamp_ms": 1250.0}]
    control["actor_credit"] = credit_events(control["events"], [])
    saved["counts"]["challenger"]["fp"] = 1
    _write(replay, saved)
    result = audit(source, [replay], gate_path=gate)
    assert result["counts"]["challenger"] == {"tp": 1, "fp": 1, "fn": 0}
    assert result["preservation"]["no_new_false_events"] is False
    assert result["preservation"]["passed"] is False


def test_existing_oracle_replay_shape_uses_declared_family_and_checks_credit(tmp_path):
    source, _, replay, saved = _fixture(tmp_path)
    saved["family"] = "held_001"
    saved["counts"]["oracle_visible_person"] = saved["counts"].pop("challenger")
    for row in saved["rows"]:
        row.pop("family")
        row["oracle_visible_person"] = row.pop("challenger")
    _write(replay, saved)
    result = audit(source, [replay], families={"held_001"})
    assert result["counts"]["challenger"] == {"tp": 1, "fp": 0, "fn": 0}


def test_rejects_mixed_passage_checkpoints_and_detector_envelope(tmp_path):
    source, gate, replay, saved = _fixture(tmp_path)
    saved["p065_checkpoint_sha256"] = "a" * 64
    _write(replay, saved)
    duplicate = deepcopy(saved)
    duplicate["rows"] = [duplicate["rows"][1]]
    duplicate["p065_checkpoint_sha256"] = "b" * 64
    saved["rows"] = [saved["rows"][0]]
    saved.pop("counts")
    duplicate.pop("counts")
    _write(replay, saved)
    second = _write(tmp_path / "second.json", duplicate)
    with pytest.raises(AuditFailure, match="different Passage checkpoints"):
        audit(source, [replay, second], gate_path=gate)

    saved["detector_baseline_sha256"] = "0" * 64
    _write(replay, saved)
    with pytest.raises(AuditFailure, match="model hash disagrees"):
        audit(source, [replay, second], gate_path=gate)
