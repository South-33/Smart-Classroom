from pipeline.passage.experiment.transfer_feasibility.correlated_transfer import passes


def test_transfer_gate_rejects_count_parity_without_partition_certificate():
    for kind,tp in (('positive',2),('negative',0),('counterflow',2)):
        score=dict(scored=True,exact_partition=True,margin=1.,
                   actor_interval125=dict(tp=tp,fp=0,fn=0),
                   midpoint500=dict(tp=tp,fp=0,fn=0))
        assert passes(score,kind)
        score['exact_partition']=False
        assert not passes(score,kind)
        score['exact_partition']=True
        score['margin']=-.1
        assert not passes(score,kind)
        score['margin']=1.
        score['actor_interval125']['fp']=1
        assert not passes(score,kind)
    assert not passes(dict(scored=False),'negative')
