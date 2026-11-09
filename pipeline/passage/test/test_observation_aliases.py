from pipeline.passage.training.observation_aliases import audit_pairs, audit_projected_visibility


def test_physically_distinct_p034_entry_and_retreat_are_model_observation_identical():
    audit = audit_pairs(seed=2026111281, count=2, checkpoint=False)
    assert audit["all_model_and_settlement_inputs_identical"]
    assert all(row["positive_truths"] == 1 and row["negative_truths"] == 0
               and row["identical_endpoint_lifecycles"]
               for row in audit["rows"])


def test_ideal_geometry_can_expose_a_hidden_actor_but_does_not_change_model_inputs():
    audit = audit_projected_visibility(seed=2026111281, count=1)
    assert audit["still_exactly_identical_p065_inputs"]
    assert audit["pairs"] == 1
    assert audit["visible_count_discriminable_pairs_per_variant"]["nominal"] == 1
    samples = audit["rows"][0]["camera_variants"]["nominal"]["samples"]
    assert any(sample["distinct"] for sample in samples)


def test_varied_physical_p034_alias_is_rechecked_before_projected_count_claim():
    audit = audit_projected_visibility(seed=2026111605, count=1, varied_physical=True)
    assert audit['varied_physical_paths']
    assert audit['physical_variants'][0] == (2.42, 1.52, 0.85)
    assert audit['still_exactly_identical_p065_inputs']
