from pipeline.passage.experiment.transfer_feasibility.shared_scale_training_gate import needs_refinement


def test_refinement_depends_on_certificate_not_truth():
    for exact in (True,False):
        assert needs_refinement(dict(score=dict(scored=True,margin=-.1,exact_partition=exact)))
        assert not needs_refinement(dict(score=dict(scored=True,margin=.1,exact_partition=exact)))
    assert not needs_refinement(dict(score=dict(scored=False)))
