from pipeline.passage.training.observation_aliases import audit_pairs


def test_physically_distinct_p034_entry_and_retreat_are_model_observation_identical():
    audit = audit_pairs(seed=2026111281, count=2, checkpoint=False)
    assert audit["all_model_and_settlement_inputs_identical"]
    assert all(row["positive_truths"] == 1 and row["negative_truths"] == 0
               and row["identical_endpoint_lifecycles"]
               for row in audit["rows"])
