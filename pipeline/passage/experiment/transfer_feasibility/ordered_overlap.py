"""Diagnostic: ordered visibility lifetimes can overlap during a transfer."""

from pipeline.passage.experiment.transfer_feasibility import count_bound


def edges(records):
    return [(i,j) for i,(a,_,_) in enumerate(records) for j,(b,_,_) in enumerate(records)
            if a[0]!=b[0] and a[1]<b[1] and a[2]<b[2] and abs(b[1]-a[2])<=24]


def evaluate(case,obs,events):
    records=case['records']; groups=case['groups']; candidates=edges(records)
    oracle={(i,j) for i,j in candidates if obs[groups[i][-1]]['owner'] is not None
            and obs[groups[i][-1]]['owner']==obs[groups[j][0]]['owner']}
    # Preserve cardinality-first then minimum absolute boundary separation.
    # The common assignment helper computes gap from these synthetic records;
    # use a separate cost matrix here, since signed overlap is not a cost.
    import lap
    import numpy as np
    n=len(records); penalty=(n+1)*25
    result={}
    for mode in ('root','mlp'):
        def clear(k): return obs[k]['root_clear'] if mode=='root' else obs[k]['logit']>=0
        eligible=[(i,j) for i,j in candidates if clear(groups[i][0]) and clear(groups[j][-1])]
        if n:
            cost=np.full((n,2*n),2*penalty,dtype=np.float64); cost[:,n:]=penalty
            for i,j in eligible: cost[i,j]=abs(records[j][0][1]-records[i][0][2])
            _,right,_=lap.lapjv(cost,extend_cost=True)
            selected=sorted((i,int(j)) for i,j in enumerate(right) if (i,int(j)) in eligible)
        else: selected=[]
        result[mode]=dict(eligible=eligible,selected=selected,score=count_bound.score(records,selected,oracle,events))
    return result
