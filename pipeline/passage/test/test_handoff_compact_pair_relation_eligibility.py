from __future__ import annotations

from pipeline.passage.experiment.handoff_transition_compact_pair_relation import eligibility


def _receipt(*epochs: object) -> dict[str, object]:
    return {
        "decision": "intentional_early_reject_before_independent_dev",
        "reviewed_real_used": False,
        "independent_dev_generated": False,
        "epoch_observations": {
            f"epoch_{index}": value for index, value in enumerate(epochs)
        },
    }


def test_9001_gate_accepts_recall_flat_8801_failure() -> None:
    allowed, reason = eligibility.evaluate_8801_rejection(
        _receipt(
            "exact P065 settled-event surface",
            {"handoff_tp_gain": 0, "safety_budget_excess_max": 0},
            {"handoff_tp_gain": 0, "safety_budget_excess_max": 0},
        )
    )

    assert allowed is True
    assert "9001 is eligible" in reason


def test_9001_gate_accepts_safe_but_insufficient_recall() -> None:
    allowed, _ = eligibility.evaluate_8801_rejection(
        _receipt({"handoff_tp_gain": 1, "safety_budget_excess_max": 0})
    )

    assert allowed is True


def test_9001_gate_rejects_recall_plus_safety_failure() -> None:
    allowed, reason = eligibility.evaluate_8801_rejection(
        _receipt({"handoff_tp_gain": 1, "safety_budget_excess_max": 1})
    )

    assert allowed is False
    assert "selects 8901" in reason


def test_9001_gate_requires_protected_sets_to_remain_closed() -> None:
    receipt = _receipt({"handoff_tp_gain": 0, "safety_budget_excess_max": 0})
    receipt["independent_dev_generated"] = True

    allowed, reason = eligibility.evaluate_8801_rejection(receipt)

    assert allowed is False
    assert "independent dev" in reason


def test_9001_gate_requires_aggregate_epoch_evidence() -> None:
    allowed, reason = eligibility.evaluate_8801_rejection(
        _receipt("exact P065 settled-event surface")
    )

    assert allowed is False
    assert "aggregate moving-epoch evidence" in reason
