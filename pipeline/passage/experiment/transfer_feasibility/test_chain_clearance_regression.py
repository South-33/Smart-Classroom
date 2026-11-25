from pipeline.passage.experiment.transfer_feasibility import chain_clearance_regression as c


def test_selection_does_not_require_actor_credit():
    obs=[dict(role=r,tick=t,logit=v) for r,t,v in
         [('inside',0,1),('inside',4,-1),('outside',5,-1),
          ('outside',6,-1),('outside',10,1)]]
    _,_,_,_,old,new,_,_=c.compare([[0,1],[2],[3,4]],obs)
    assert old==((1,2),)
    assert new==((0,1),(1,2))


def test_gate_rejects_negative_false_event_and_counterflow_loss():
    s=dict(all=dict(old=dict(tp=10,fp=1),new=dict(tp=13,fp=1)),
           counterflow=dict(old=dict(tp=4,fp=1),new=dict(tp=4,fp=1)),
           negative=dict(new=dict(fp=0)))
    assert c.gate(s)
    s['negative']['new']['fp']=1
    assert not c.gate(s)
    s['negative']['new']['fp']=0
    s['counterflow']['new']['tp']=3
    assert not c.gate(s)
