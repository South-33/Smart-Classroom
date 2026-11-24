import math

from pipeline.passage.experiment.contact_stepping.plan import plan


def test_plan_preserves_support_and_gathers_feet():
    samples=[dict(position_m=[min(max(t-3,0),12)*.08,0,0],heading_xy=[1,0]) for t in range(20)]
    rows,bounds=plan(samples,{'l':(0,.1,.09),'r':(0,-.1,.09)})
    assert len(rows)==len(samples) and len(bounds)>2
    for a,b in zip(rows,rows[1:]):
        assert any(a[n]['position']==b[n]['position'] and b[n]['stance'] for n in ('l','r'))
        assert any(b[n]['stance'] for n in ('l','r'))
    assert math.isclose(rows[-1]['l']['position'][0],.96)
    assert math.isclose(rows[-1]['r']['position'][0],.96)
