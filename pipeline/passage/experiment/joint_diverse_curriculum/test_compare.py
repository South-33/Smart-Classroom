import torch

from pipeline.passage.experiment.joint_diverse_curriculum.compare import evaluate


def test_frozen_gate_requires_timed_multiplicity_and_clean_negatives():
    gate = dict(event_tp_min=2, event_fp_max=2, event_fn_max=0,
                exact_scene_min=4, standalone_negative_fp_max=0,
                simultaneous_positive_both_matched=True)
    test = [dict(scene="double", arm="positive", y=torch.tensor([[2, 0]]))]
    test.extend(dict(scene=f"negative-{i}", arm="negative", y=torch.zeros((1, 2))) for i in range(4))

    def rows(second_time=1000., negative_fp=False):
        result = [dict(scene="double", truth=dict(entry=2, exit=0),
                       counts=dict(entry=2, exit=0),
                       target=[[1000., 1000.], []], ends=[[1000., second_time], []])]
        for i in range(4):
            false_entry = int(i == 0 and negative_fp)
            result.append(dict(scene=f"negative-{i}", truth=dict(entry=0, exit=0),
                               counts=dict(entry=false_entry, exit=0),
                               target=[[], []], ends=[[1000.] * false_entry, []]))
        return result

    assert evaluate(rows(), test, gate)["passed"]
    late = evaluate(rows(second_time=1501.), test, gate)
    assert late["exact"] == 5 and late["simultaneous_tp"] == 1 and not late["passed"]
    negative = evaluate(rows(negative_fp=True), test, gate)
    assert negative["standalone_negative_fp"] == 1 and not negative["passed"]
