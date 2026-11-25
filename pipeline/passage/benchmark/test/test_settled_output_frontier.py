import pytest

from pipeline.passage.benchmark.settled_output_frontier import frontier


def score(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn)


def test_frontier_preserves_indivisible_scene_outputs():
    a,b=("a","positive"),("b","positive")
    rows={a:{"a":score(2,2,0),"b":score(1,0,1)},
          b:{"a":score(1,0,1),"b":score(2,1,0)}}
    r=frontier(rows,{a:2,b:2})
    assert r["frontier"]==[score(4,3,0),score(3,1,1),score(2,0,2)]
    assert r["minimum_scene_error"]==2


def test_regression_and_negative_constraints_are_joint():
    a,b=("a","counterflow"),("b","negative")
    rows={a:{"a":score(2,1,0),"b":score(1,0,1)},
          b:{"a":score(0,1,0),"b":score(0,0,0)}}
    assert frontier(rows,{a:2,b:0},zero_negative=True,
                    counterflow_min_tp=2,counterflow_max_fp=0)["frontier"]==[]
    assert frontier(rows,{a:2,b:0},zero_negative=True,
                    counterflow_min_tp=2,counterflow_max_fp=1)["frontier"]==[score(2,1,0)]
    with pytest.raises(ValueError,match="different scene scope"):
        frontier(rows,{a:2})
    with pytest.raises(ValueError,match="common truth"):
        frontier(rows,{a:3,b:0})
