from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from pipeline.passage.experiment.harness.evidence_coverage import (
    CoverageContract,
    audit_helpful_echo_population,
    audit_pre_independent_receipt,
    binomial_probability_at_least,
    exploratory_power_plan,
    require_pre_independent_qualification,
    UnqualifiedValidation,
)


ROOT = Path(__file__).resolve().parents[5]
HISTORICAL = (
    ROOT / "pipeline/passage/benchmark/receipts/helpful-echo-guard-v2-result-20261108.json"
)


def _powered() -> dict:
    return {
        "validation_population_gate": True,
        "validation": {
            "gate": {"pass": True, "checks": {"no_lost_tp": True}},
            "population": {"eligible_echo_worlds": {
                "local_double_exit": 32, "local_exit_single_confuser": 25,
            }},
            "helpful": {"helpful_ghost_cases": 3, "by_family": {
                "echo_local_double_exit_ghost": 1,
                "echo_local_double_exit_jitter": 2,
            }},
            "event_effects": {"causal_cases": 10, "births": {
                "echo_local_double_exit_ghost_caused_fp": 3,
                "echo_local_double_exit_jitter_caused_fp": 2,
                "echo_local_exit_single_confuser_ghost_caused_fp": 2,
                "echo_local_exit_single_confuser_jitter_caused_fp": 3,
            }},
        },
    }


def test_real_retrospective_receipt_would_have_stopped_independent_trial():
    assert HISTORICAL.is_file()
    receipt = json.loads(HISTORICAL.read_text(encoding="utf-8"))
    report = audit_pre_independent_receipt(receipt)
    assert report["baseline_validation_gate_pass"] is True
    assert report["population_gate_pass"] is True
    assert report["hard_case_coverage"]["observed"]["helpful_exact"] == 0
    assert report["hard_case_coverage"]["observed"]["helpful_jitter"] == 0
    assert report["hard_case_coverage"]["checks"]["harmful_exact"] is True
    assert report["hard_case_coverage"]["checks"]["harmful_jitter"] is True
    assert report["safe_to_open_independent"] is False


def test_sufficient_causal_hard_cases_pass_population_check():
    evidence = _powered()
    report = audit_pre_independent_receipt(evidence)
    assert report["hard_case_coverage"]["qualified"] is True
    assert report["safe_to_open_independent"] is True


@pytest.mark.parametrize("family", ["echo_local_double_exit_ghost", "echo_local_double_exit_jitter"])
def test_vacuous_helpful_coverage_fails_in_each_arm(family: str):
    receipt = _powered()
    removed = receipt["validation"]["helpful"]["by_family"].pop(family)
    receipt["validation"]["helpful"]["helpful_ghost_cases"] -= removed
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False


def test_insufficient_harmful_coverage_fails_even_with_helpful_cases():
    receipt = _powered()
    receipt["validation"]["event_effects"]["births"]["echo_local_double_exit_jitter_caused_fp"] = 0
    receipt["validation"]["event_effects"]["births"]["echo_local_exit_single_confuser_jitter_caused_fp"] = 0
    report = audit_pre_independent_receipt(receipt)
    assert report["hard_case_coverage"]["checks"]["harmful_jitter"] is False
    assert report["safe_to_open_independent"] is False


def test_helpful_passby_cannot_substitute_for_double_exit_rescue_case():
    receipt = _powered()
    rescue = receipt["validation"]["helpful"]["by_family"].pop(
        "echo_local_double_exit_jitter"
    )
    receipt["validation"]["helpful"]["by_family"]["echo_local_exit_single_confuser_jitter"] = rescue
    report = audit_pre_independent_receipt(receipt)
    assert report["hard_case_coverage"]["checks"]["valid_source_evidence"] is True
    assert report["hard_case_coverage"]["checks"]["helpful_jitter"] is False
    assert report["safe_to_open_independent"] is False


def test_missing_and_inconsistent_counts_fail_closed():
    receipt = _powered()
    receipt["validation"]["helpful"]["helpful_ghost_cases"] = 100
    assert audit_pre_independent_receipt(receipt)["hard_case_coverage"]["checks"]["valid_source_evidence"] is False
    receipt = _powered()
    receipt["validation"]["helpful"]["by_family"] = {"echo_local_double_exit_ghost": True}
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False
    receipt = _powered()
    del receipt["validation"]["event_effects"]["births"]
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False
    receipt = _powered()
    receipt["validation"]["event_effects"]["causal_cases"] = 99
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False
    receipt = _powered()
    receipt["validation"]["event_effects"]["births"]["echo_local_double_exit_ghost_caused_fp"] = 500
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False


def test_independent_information_does_not_affect_validation_qualification():
    receipt = _powered()
    before = audit_pre_independent_receipt(receipt)
    receipt["independent"] = {"helpful": {"helpful_ghost_cases": 999}, "gate": {"pass": False}}
    receipt["independent_generated"] = True
    assert audit_pre_independent_receipt(receipt) == before


def test_coverage_cannot_override_a_failed_candidate_gate():
    receipt = _powered()
    receipt["validation"]["gate"]["pass"] = False
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False


def test_population_contract_is_not_relaxed_by_low_quality_data():
    receipt = _powered()
    receipt["validation"]["population"]["eligible_echo_worlds"]["local_double_exit"] = 3
    assert audit_pre_independent_receipt(receipt)["safe_to_open_independent"] is False
    with pytest.raises(ValueError):
        CoverageContract(minimum_helpful_exact=0)


def test_binomial_planner_shows_rare_train_helpful_cases_are_underpowered():
    plan = exploratory_power_plan(
        pilot_helpful=1, pilot_worlds=57, planned_worlds=29, minimum_helpful=1,
    )
    assert plan["training_frequency_estimate"] == pytest.approx(1 / 57)
    assert 0.35 < plan["illustrative_probability_at_least_minimum"] < 0.45
    assert binomial_probability_at_least(29, 1 / 57, 2) < 0.10
    assert binomial_probability_at_least(100, 0.0, 1) == 0.0
    assert binomial_probability_at_least(100, 1.0, 1) == 1.0


def test_coverage_api_can_be_used_before_validation_scoring():
    evidence = _powered()["validation"]
    source_only = audit_helpful_echo_population(
        validation_population=evidence["population"],
        validation_helpful=evidence["helpful"],
        validation_event_effects=evidence["event_effects"],
    )
    assert source_only["qualified"] is True


def test_future_runner_barrier_raises_before_independent_on_empty_helpful_class():
    with pytest.raises(UnqualifiedValidation, match="helpful_exact"):
        require_pre_independent_qualification(json.loads(HISTORICAL.read_text(encoding="utf-8")))
    assert require_pre_independent_qualification(_powered())["safe_to_open_independent"] is True


def test_cli_end_to_end_returns_useful_success_and_failure_exit_codes(tmp_path: Path):
    passing = tmp_path / "passing.json"
    passing.write_text(json.dumps(_powered()), encoding="utf-8")
    command = [sys.executable, "-m", "pipeline.passage.experiment.harness.evidence_coverage", "--receipt"]
    good = subprocess.run([*command, str(passing)], cwd=ROOT, text=True, capture_output=True, check=False)
    assert good.returncode == 0, good.stderr
    assert json.loads(good.stdout)["safe_to_open_independent"] is True
    rejected = subprocess.run([*command, str(HISTORICAL)], cwd=ROOT, text=True, capture_output=True, check=False)
    assert rejected.returncode == 2, rejected.stderr
    assert json.loads(rejected.stdout)["safe_to_open_independent"] is False
