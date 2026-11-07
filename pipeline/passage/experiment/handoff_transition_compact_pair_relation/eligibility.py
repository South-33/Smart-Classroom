"""Precommitted launch gate for the 9001 compact pair-relation fallback."""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


EXPECTED_REJECTION_DECISION = "intentional_early_reject_before_independent_dev"


def evaluate_8801_rejection(receipt: Mapping[str, Any]) -> tuple[bool, str]:
    """Return whether the frozen 9001 failure-mode gate is satisfied."""

    if receipt.get("decision") != EXPECTED_REJECTION_DECISION:
        return False, "8801 is not a recorded validation rejection"
    if receipt.get("reviewed_real_used") is not False:
        return False, "8801 rejection touched reviewed real"
    if receipt.get("independent_dev_generated") is not False:
        return False, "8801 rejection opened independent dev"

    observations = receipt.get("epoch_observations")
    if not isinstance(observations, Mapping) or not observations:
        return False, "8801 rejection has no epoch observations"

    numeric_observations = [
        value for value in observations.values() if isinstance(value, Mapping)
    ]
    if not numeric_observations:
        return False, "8801 rejection has no aggregate moving-epoch evidence"

    if any(
        int(value.get("handoff_tp_gain", 0)) >= 1
        and int(value.get("safety_budget_excess_max", 0)) >= 1
        for value in numeric_observations
    ):
        return False, "8801 recall-plus-safety failure selects 8901, not 9001"

    return True, "8801 failed without recall-plus-safety debt; 9001 is eligible"


def load_and_evaluate(path: Path) -> tuple[bool, str]:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, Mapping):
        return False, "8801 rejection receipt is not a JSON object"
    return evaluate_8801_rejection(receipt)
