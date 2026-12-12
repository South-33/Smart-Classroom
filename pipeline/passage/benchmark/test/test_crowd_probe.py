import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from pipeline.passage.benchmark import crowd_probe as probe


@pytest.fixture
def cohort(tmp_path):
    (tmp_path / "labels").mkdir()
    groups = {}
    cases = []
    for group in ("close", "negative", "single"):
        groups[group] = []
        for i in range(5):
            stem = f"local-private-{group}-{i}"
            label = tmp_path / "labels" / f"passage_{stem}_blind.json"
            label.write_text(stem)
            trace = tmp_path / "data" / "reviews" / stem / "observations"
            trace.mkdir(parents=True)
            for file in ("report.json", "camera_A.samples.jsonl.gz", "camera_B.samples.jsonl.gz"):
                (trace / file).write_text(file + stem)
            groups[group].append(hashlib.sha256(label.name.encode()).hexdigest())
            cases.append((group, label, trace))
    profile = {"label_filename_sha256": groups, "purpose": "diagnostic",
               "input_sha256": probe._input_hash(cases)}
    return cases, profile


def test_audit_reads_only_pinned_inputs_without_loading_model(cohort, tmp_path, monkeypatch, capsys):
    cases, profile = cohort
    (tmp_path / "labels" / "passage_unrelated_blind.json").write_text("unrelated")
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(profile))
    monkeypatch.setattr(probe, "_PROFILE", path)
    monkeypatch.setattr(probe, "_score", lambda *_: pytest.fail("audit must not run the model"))
    probe.main(["--audit", "--review-root", str(tmp_path)])
    assert json.loads(capsys.readouterr().out) == {
        "purpose": "diagnostic", "sessions": 15, "input_sha256": profile["input_sha256"],
    }
    assert probe._resolve_cases(tmp_path, profile) == cases


@pytest.mark.parametrize("file", ["label", "report.json", "camera_A.samples.jsonl.gz", "camera_B.samples.jsonl.gz"])
def test_changed_or_missing_input_cannot_be_substituted(cohort, tmp_path, file):
    cases, profile = cohort
    _, label, trace = cases[1]
    path = label if file == "label" else trace / file
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        probe._resolve_cases(tmp_path, profile)
    path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        probe._resolve_cases(tmp_path, profile)


def test_duplicate_member_rejected_even_across_groups(cohort, tmp_path):
    _, profile = cohort
    groups = profile["label_filename_sha256"]
    groups["single"][0] = groups["negative"][0]
    with pytest.raises(ValueError, match="distinct"):
        probe._resolve_cases(tmp_path, profile)


def test_count_only_output_and_mixed_model_guard(cohort, tmp_path, monkeypatch):
    cases, _ = cohort
    model = tmp_path / "local.pt"
    model.write_bytes(b"fixed")
    bindings = {"model": {"sha256": probe.sha256_file(model)}, "runtime_source_sha256": {}}

    def evaluate(**kwargs):
        return {
            "timing": {"cross_camera_timing_usable": True},
            "bindings": bindings,
            "metrics": {**dict.fromkeys(probe._METRICS, 0), "tp": 1, "unlabelled_emitted_events": 2,
                        "missed_truth_event_ids": ["local-private-event"]},
            "session_id": kwargs["ground_truth_path"].name,
        }

    monkeypatch.setitem(sys.modules, "pipeline.passage.benchmark.installed_evaluation",
                        SimpleNamespace(evaluate_installed_scene_crossing=evaluate))
    result, _ = probe._score(cases, model, {})
    assert "local-private-" not in json.dumps(result)
    for counts in result["by_group"].values():
        assert (counts["tp"], counts["fp"], counts["unlabelled_emitted_events"]) == (5, 0, 10)
    model.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="changed"):
        probe._score(cases, model, {})


def test_equal_totals_do_not_hide_changed_truth_or_shifted_duplicates():
    old = [(frozenset({"a"}), 0), (frozenset(), 1)]
    new = [(frozenset({"b"}), 1), (frozenset(), 0)]
    assert probe._paired_changes(old, new) == {
        "recovered_truths": 1, "newly_missed_truths": 1,
        "removed_fp_by_clip": 1, "added_fp_by_clip": 1,
    }
    with pytest.raises(ValueError):
        probe._paired_changes(old, new[:1])


def test_wrapper_pairs_custom_models_and_rejects_mid_run_mutation(cohort, tmp_path, monkeypatch, capsys):
    cases, profile = cohort
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(profile))
    monkeypatch.setattr(probe, "_PROFILE", recipe)
    monkeypatch.setattr("pipeline.passage.training.resource_policy.initialize_cpu_worker", lambda: None)
    monkeypatch.setattr(probe, "source_bindings", lambda **_: {})
    monkeypatch.setattr(probe, "require_stable_source_binding", lambda *_args, **_kwargs: None)

    def score(rows, model, _sources):
        assert rows == cases
        misses = frozenset({"local-private-truth"}) if model.name == "before" else frozenset()
        if model.name == "mutated":
            rows[0][1].write_text("changed")
        return {"checkpoint": model.name}, [(misses, 0)] * len(rows)

    monkeypatch.setattr(probe, "_score", score)
    args = ["--review-root", str(tmp_path), "--scene-crossing-model", "before", "--scene-crossing-model"]
    probe.main([*args, "after"])
    output = capsys.readouterr().out
    assert "local-private-" not in output
    assert json.loads(output)["models"][1]["vs_first"]["recovered_truths"] == 15
    with pytest.raises(RuntimeError, match="changed during replay"):
        probe.main([*args, "mutated"])
    assert not capsys.readouterr().out
