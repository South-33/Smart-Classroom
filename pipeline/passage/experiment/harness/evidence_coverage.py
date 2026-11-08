"""Fail closed when a model validation split cannot test its stated failure.

Passage experiments repeatedly reduced duplicate exits on synthetic echo
cases, yet lost genuine close crossings on independent seeds. One validation
cohort had *zero* TP-helping echo cases and therefore passed a vacuous
"preserve every helpful echo" check. This harness qualifies evidence
*before* the independent split is opened. It does not inspect the candidate
model or independent labels to decide population adequacy.

An unqualified cohort stays unqualified. Do not append cases or retune on the
same validation seed after this check. Freeze a separately designed trial.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class CoverageContract:
    """Predeclared minimum hard-case opportunities, not accuracy thresholds."""

    minimum_helpful_exact: int = 1
    minimum_helpful_jitter: int = 1
    minimum_harmful_exact: int = 2
    minimum_harmful_jitter: int = 2
    minimum_double_exit_worlds: int = 20

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("coverage requirements must be positive integers")


def _count(mapping: Mapping[str, Any], key: str) -> int | None:
    value = mapping.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _submap(mapping: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    result = mapping.get(key)
    return result if isinstance(result, Mapping) else None


def _sum_prefix_suffix(mapping: Mapping[str, Any], prefix: str, suffix: str) -> int | None:
    selected = [value for name, value in mapping.items()
                if isinstance(name, str) and name.startswith(prefix) and name.endswith(suffix)]
    if not selected:
        return None
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in selected):
        return None
    return sum(selected)


def audit_helpful_echo_population(
    *,
    validation_population: Mapping[str, Any],
    validation_helpful: Mapping[str, Any],
    validation_event_effects: Mapping[str, Any],
    contract: CoverageContract = CoverageContract(),
) -> dict[str, Any]:
    """Inspect baseline physical truth coverage, without model predictions.

    ``validation_helpful`` is computed from paired P065 replay with the same
    physical truth. A helpful echo *adds a true positive*. ``event_effects``
    counts echo fragments which add an FP without adding any TP.

    Missing, inconsistent, or non-integer evidence fails closed. Do not use
    model output or an independent result to choose a better cohort.
    """

    helpful_family = _submap(validation_helpful, "by_family")
    effect_family = _submap(validation_event_effects, "births")
    world_family = _submap(validation_population, "eligible_echo_worlds")
    total_helpful = _count(validation_helpful, "helpful_ghost_cases")

    # The known failure is a *double exit* helped by a false source fragment.
    # A helpful event in another family cannot qualify this hard-case gate.
    helpful_exact = (_count(helpful_family, "echo_local_double_exit_ghost")
                     if helpful_family is not None else None)
    helpful_jitter = (_count(helpful_family, "echo_local_double_exit_jitter")
                      if helpful_family is not None else None)
    # An empty map is a real zero, as long as a recorded total is present.
    if helpful_family == {} and total_helpful is not None:
        helpful_exact = helpful_jitter = 0
    elif helpful_family is not None:
        if helpful_exact is None and total_helpful is not None:
            helpful_exact = 0
        if helpful_jitter is None and total_helpful is not None:
            helpful_jitter = 0

    harmful_exact = (_sum_prefix_suffix(effect_family, "echo_", "_ghost_caused_fp")
                     if effect_family is not None else None)
    harmful_jitter = (_sum_prefix_suffix(effect_family, "echo_", "_jitter_caused_fp")
                      if effect_family is not None else None)
    double_exit_worlds = (_count(world_family, "local_double_exit")
                          if world_family is not None else None)

    observed = {
        "helpful_exact": helpful_exact,
        "helpful_jitter": helpful_jitter,
        "harmful_exact": harmful_exact,
        "harmful_jitter": harmful_jitter,
        "double_exit_worlds": double_exit_worlds,
    }
    required = {
        "helpful_exact": contract.minimum_helpful_exact,
        "helpful_jitter": contract.minimum_helpful_jitter,
        "harmful_exact": contract.minimum_harmful_exact,
        "harmful_jitter": contract.minimum_harmful_jitter,
        "double_exit_worlds": contract.minimum_double_exit_worlds,
    }
    checks = {key: observed[key] is not None and observed[key] >= minimum
              for key, minimum in required.items()}
    if total_helpful is None or helpful_family is None or effect_family is None:
        checks["valid_source_evidence"] = False
    else:
        count_sum = sum(helpful_family.values()) if all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0
            for v in helpful_family.values()
        ) else None
        valid_family_names = all(
            isinstance(name, str) and name.startswith("echo_")
            and name.endswith(("_ghost", "_jitter"))
            for name in helpful_family
        )
        effect_total = _count(validation_event_effects, "causal_cases")
        valid_effect_counts = all(
            isinstance(name, str) and name.endswith("_caused_fp")
            and isinstance(value, int) and not isinstance(value, bool) and value >= 0
            for name, value in effect_family.items()
        )
        effect_sum = sum(effect_family.values()) if valid_effect_counts else None
        valid_world_counts = (
            world_family is not None and bool(world_family)
            and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    for v in world_family.values())
        )
        # Counted cases cannot outnumber eligible physical worlds in the
        # corresponding arm. This catches accidentally merged/misaligned
        # cohorts that otherwise look like good coverage.
        within_population = bool(valid_world_counts)
        if within_population:
            for name, count in helpful_family.items():
                pattern = name.removeprefix("echo_").removesuffix("_ghost").removesuffix("_jitter")
                if count > world_family.get(pattern, -1):
                    within_population = False
            for name, count in effect_family.items():
                if not name.startswith("echo_"):
                    continue
                pattern = name.removeprefix("echo_").removesuffix("_caused_fp")
                for arm in ("_clean", "_ghost", "_jitter"):
                    if pattern.endswith(arm):
                        pattern = pattern.removesuffix(arm)
                        break
                if count > world_family.get(pattern, -1):
                    within_population = False
        checks["valid_source_evidence"] = (
            count_sum == total_helpful and valid_family_names
            and effect_total is not None and effect_sum == effect_total
            and within_population
        )
    return {
        "qualified": all(checks.values()),
        "observed": observed,
        "required": required,
        "checks": checks,
        "disposition": "eligible_to_score_frozen_validation" if all(checks.values())
                       else "underpowered_or_invalid_do_not_open_independent",
    }


def audit_pre_independent_receipt(
    receipt: Mapping[str, Any], *, contract: CoverageContract = CoverageContract(),
) -> dict[str, Any]:
    """Audit a frozen validation result. Ignore independent fields completely.

    The accepted schema is the 2026-11-08 Passage helpful-echo result format.
    The same function can be called with the validation payload before the
    independent tool is allowed to open that split.
    """
    validation = _submap(receipt, "validation") or {}
    population = _submap(validation, "population") or {}
    helpful = _submap(validation, "helpful") or {}
    effects = _submap(validation, "event_effects") or {}
    coverage = audit_helpful_echo_population(
        validation_population=population, validation_helpful=helpful,
        validation_event_effects=effects, contract=contract,
    )
    gate = _submap(validation, "gate") or {}
    baseline_gate = gate.get("pass") is True
    valid_population = receipt.get("validation_population_gate") is True
    return {
        "baseline_validation_gate_pass": baseline_gate,
        "population_gate_pass": valid_population,
        "hard_case_coverage": coverage,
        "safe_to_open_independent": baseline_gate and valid_population and coverage["qualified"],
        "action": (
            "freeze_selected_model_then_open_reserved_independent"
            if baseline_gate and valid_population and coverage["qualified"]
            else "reject_current_validation_do_not_extend_or_reselect_this_cohort"
        ),
    }


class UnqualifiedValidation(RuntimeError):
    """The reserved independent split must remain unopened."""


def require_pre_independent_qualification(
    receipt: Mapping[str, Any], *, contract: CoverageContract = CoverageContract(),
) -> dict[str, Any]:
    """Execution barrier for future runners, before independent generation.

    Check this immediately after selecting a model on validation. Persist the
    failing report and stop, rather than treating an empty hard-case class as
    a successful zero-regression check. Never retry this validation seed.
    """
    report = audit_pre_independent_receipt(receipt, contract=contract)
    if not report["safe_to_open_independent"]:
        raise UnqualifiedValidation(json.dumps(report, sort_keys=True))
    return report


def binomial_probability_at_least(n: int, p: float, minimum: int) -> float:
    """Illustrative planning probability, assuming independent Bernoulli cases."""
    if n < 0 or minimum <= 0 or not 0.0 <= p <= 1.0 or not math.isfinite(p):
        raise ValueError("invalid binomial inputs")
    if n < minimum:
        return 0.0
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    # Small useful counts: sum P(0..minimum-1) with a stable recurrence.
    probability = (1.0 - p) ** n
    below = probability
    for k in range(1, minimum):
        probability *= (n - k + 1) / k * p / (1.0 - p)
        below += probability
    return max(0.0, min(1.0, 1.0 - below))


def exploratory_power_plan(
    *, pilot_helpful: int, pilot_worlds: int, planned_worlds: int,
    minimum_helpful: int = 1,
) -> dict[str, Any]:
    """Plan a new frozen cohort from *training* incidence only.

    These frequencies are estimates, not proof that a new fixed-seed cohort
    contains the necessary cases. Do not resample after seeing validation.
    """
    if (
        isinstance(pilot_helpful, bool) or isinstance(pilot_worlds, bool)
        or isinstance(planned_worlds, bool) or isinstance(minimum_helpful, bool)
        or not all(isinstance(v, int) for v in (pilot_helpful, pilot_worlds, planned_worlds, minimum_helpful))
        or pilot_worlds <= 0 or not 0 <= pilot_helpful <= pilot_worlds
        or planned_worlds < 0 or minimum_helpful <= 0
    ):
        raise ValueError("invalid training incidence or target cohort")
    p = pilot_helpful / pilot_worlds
    return {
        "training_helpful_cases": pilot_helpful,
        "training_eligible_worlds": pilot_worlds,
        "training_frequency_estimate": p,
        "planned_worlds": planned_worlds,
        "minimum_helpful_cases": minimum_helpful,
        "illustrative_probability_at_least_minimum": binomial_probability_at_least(
            planned_worlds, p, minimum_helpful,
        ),
        "interpretation": "exploratory_train_only_estimate_not_validation_qualification",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True,
                        help="Frozen experiment result to audit; independent results are ignored")
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    report = audit_pre_independent_receipt(receipt)
    training = _submap(receipt, "train_helpful") or {}
    train_population = _submap(receipt, "train_population") or {}
    eligible = _submap(train_population, "eligible_echo_worlds") or {}
    pilot_count = _count(training, "helpful_ghost_cases")
    pilot_worlds = _count(eligible, "local_double_exit")
    validation = _submap(receipt, "validation") or {}
    validation_population = _submap(validation, "population") or {}
    validation_eligible = _submap(validation_population, "eligible_echo_worlds") or {}
    planned = _count(validation_eligible, "local_double_exit")
    if pilot_count is not None and pilot_worlds and planned is not None:
        report["train_only_power_diagnostic"] = exploratory_power_plan(
            pilot_helpful=pilot_count, pilot_worlds=pilot_worlds,
            planned_worlds=planned,
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["safe_to_open_independent"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
