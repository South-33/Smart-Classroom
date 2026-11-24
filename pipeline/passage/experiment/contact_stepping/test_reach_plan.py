import numpy as np

from pipeline.passage.experiment.contact_stepping.reach_plan import solve


def test_reach_search_keeps_support_and_terminal_stance():
    x=np.clip(np.arange(24)-5,0,10)*.07
    samples=[dict(position_m=[float(v),0,0],heading_xy=[1,0]) for v in x]
    hips=np.array([[[v,.1,.8],[v,-.1,.8]] for v in x])
    offsets={'l':(0,.1,.09),'r':(0,-.1,.09)}
    result,info=solve(samples,offsets,hips,np.full((len(x),2),.78),beam=12)
    assert result is not None and info['examined']>0
    rows,_=result
    assert len(rows)==len(x)
    for a,b in zip(rows,rows[1:]):
        assert any(a[n]['position']==b[n]['position'] and b[n]['stance'] for n in offsets)
    assert all(abs(rows[-1][n]['position'][0]-.7)<1e-9 for n in offsets)


def test_unreachable_geometry_is_not_a_schedule():
    samples=[dict(position_m=[i*.1,0,0],heading_xy=[1,0]) for i in range(8)]
    result,_=solve(samples,{'l':(0,.1,.09),'r':(0,-.1,.09)},np.full((8,2,3),10.),np.full((8,2),.7),beam=4)
    assert result is None
