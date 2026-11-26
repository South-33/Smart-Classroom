from pipeline.passage.experiment.transfer_feasibility.dense_region_motion import SCORES, passes


def test_dense_gate_requires_both_scores_and_all_strict_runs():
    for kind, tp in (('negative', 0), ('positive', 2), ('counterflow', 2)):
        arm = dict(strict=3, runs=3, joint={k: dict(tp=tp, fp=0, fn=0) for k in SCORES})
        case = dict(key=['continuation-01', kind], region_flow=arm)
        assert passes(case)
        arm['joint'][SCORES[0]]['fp'] = 1
        assert not passes(case)
        arm['joint'][SCORES[0]]['fp'] = 0
        arm['strict'] = 2
        assert not passes(case)
        arm['strict'] = 3
        del arm['joint'][SCORES[1]]
        assert not passes(case)
