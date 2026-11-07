from pipeline.passage.experiment.handoff_transition_compact_pair_relation import run as compact
from pipeline.passage.experiment.handoff_transition_compact_guaranteed_negative import run as negative


def test_9301_changes_only_seeds_namespace_and_guaranteed_negative_supervision():
    base = dict(compact.PROTOCOL)
    candidate = dict(negative.PROTOCOL)
    for key in ("train_seed", "validation_seed", "independent_dev_seed", "model_seed", "split_namespace"):
        base.pop(key)
        candidate.pop(key)
    assert candidate.pop("guaranteed_negative_transition_supervision_policy") == (
        "active_exit_transition_farther_than_event_association_from_all_physical_exit_truth_v1"
    )
    assert candidate == base
    assert negative.VALIDATION_GATE == compact.VALIDATION_GATE
    assert negative.ACCEPTANCE == compact.ACCEPTANCE
    assert negative.POPULATION_GATE == compact.POPULATION_GATE
    assert [negative.PROTOCOL[k] for k in ("train_seed", "validation_seed", "independent_dev_seed", "model_seed")] == [
        2026129301, 2026129302, 2026129303, 2026129304
    ]
