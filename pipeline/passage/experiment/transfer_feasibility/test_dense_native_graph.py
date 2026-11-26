from copy import deepcopy

from pipeline.passage.experiment.transfer_feasibility.dense_native_graph import gates, summarize


def make_case(arm, i):
    n=0 if arm=='negative' else 2
    visible=n-(arm=='counterflow' and i==2)
    controls=[{'arms':{k:{'score':dict(tp=v,fp=n-v,fn=n-v)} for k,v in
                       [('visible_role',visible),('visible_root',n),
                        ('credited_role',visible),('credited_root',n)]}}]
    base=dict(paths=4,mixed_paths=0,rows=12,proposals=visible,matched=visible,
              maximum_all=visible,maximum_same_owner=visible,extra_all=0,extra_same_owner=0)
    return dict(key=[str(i),arm],events=[{}]*n,frames=258 if arm=='negative' else 130,
                mask_rows=12,controls=controls,arms={a:dict(base) for a in
                    ('original','exact_owner','row_125','row_300','row_4000','row_125_keep_null')},
                links={h:dict(candidate_edges=10,available=4,missing=1,
                              competing_wrong_or_unknown=2) for h in ('125','300','4000')},
                discarded={'duplicate':1},desired_links=5)


def test_gate_distinguishes_short_link_loss_and_negative_overcount():
    cases=[make_case(arm,i) for arm in ('positive','counterflow','negative') for i in range(4)]
    s=summarize(cases)
    assert all(gates(s).values())
    assert s['all']['frames']==2072 and s['all']['desired_links']==60
    assert s['all']['discarded']=={'duplicate':12}
    broken=deepcopy(s)
    broken['positive']['arms']['row_125']['matched']-=1
    assert not gates(broken)['short_capacity']
    broken=deepcopy(s)
    broken['negative']['arms']['row_125']['maximum_all']=1
    assert not gates(broken)['negative']
    broken=deepcopy(s)
    broken['all']['arms']['row_125']['extra_same_owner']=2
    assert not gates(broken)['short_excess']
    broken=deepcopy(s)
    broken['positive']['controls']['credited_root']['tp']=6
    assert not gates(broken)['credited_capacity']
