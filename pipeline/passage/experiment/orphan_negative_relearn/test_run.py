from pipeline.passage.experiment.orphan_negative_relearn.run import safe_gain


def test_reducing_negative_false_entries_cannot_hide_broad_event_regressions():
    baseline = {"broad": {"tp": 40, "fp": 3}, "negative": {"tp": 0, "fp": 10}}
    accepted = {"broad": {"tp": 40, "fp": 3}, "negative": {"tp": 0, "fp": 7}}
    assert safe_gain(baseline, accepted, lost_truths=0,
                     minimum_negative_fp_reduction=3)
    assert not safe_gain(baseline, accepted, lost_truths=1,
                         minimum_negative_fp_reduction=3)
    assert not safe_gain(baseline, {**accepted, "broad": {"tp": 39, "fp": 3}},
                         lost_truths=0, minimum_negative_fp_reduction=3)
    assert not safe_gain(baseline, {**accepted, "broad": {"tp": 40, "fp": 4}},
                         lost_truths=0, minimum_negative_fp_reduction=3)
    assert not safe_gain(baseline, {**accepted, "negative": {"tp": 0, "fp": 8}},
                         lost_truths=0, minimum_negative_fp_reduction=3)
