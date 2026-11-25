"""Privileged local physical approach and departure ablation."""

import lap
import numpy as np

from pipeline.passage.experiment.transfer_feasibility import count_bound, ordered_overlap, probe



def progress(group,obs,roots,source):
    """Observed-tick signed root progress, not unobserved continuation."""
    r=obs[group[-1 if source else 0]]; t=r['tick']; sign=1 if r['role']=='inside' else -1
    window=round(probe.WINDOW/.125)
    inside=[obs[i] for i in group if abs(obs[i]['tick']-t)<=window]
    if r['owner'] is None or any(v['owner']!=r['owner'] for v in inside): return None
    y=roots[r['owner']]; a,b=inside[0]['tick'],inside[-1]['tick']
    return float(sign*(y[a]-y[b])*(1 if source else -1))


def evaluate(case,obs,roots,events):
    groups=case['groups']; records=case['records']; candidates=ordered_overlap.edges(records)
    motion=[dict(approach=progress(g,obs,roots,True),departure=progress(g,obs,roots,False)) for g in groups]
    oracle={(i,j) for i,j in candidates if obs[groups[i][-1]]['owner'] is not None and obs[groups[i][-1]]['owner']==obs[groups[j][0]]['owner']}
    result={}; n=len(records); penalty=(n+1)*25
    for mode in ('root','mlp'):
        def clear(k): return obs[k]['root_clear'] if mode=='root' else obs[k]['logit']>=0
        def supported(v): return v is not None and v>=probe.RADIUS-probe.EPS
        eligible=[(i,j) for i,j in candidates if clear(groups[i][0]) and clear(groups[j][-1]) and supported(motion[i]['approach']) and supported(motion[j]['departure'])]
        if n:
            cost=np.full((n,2*n),2*penalty,dtype=np.float64); cost[:,n:]=penalty
            for i,j in eligible: cost[i,j]=abs(records[j][0][1]-records[i][0][2])
            _,right,_=lap.lapjv(cost,extend_cost=True)
            selected=sorted((i,int(j)) for i,j in enumerate(right) if (i,int(j)) in eligible)
        else: selected=[]
        result[mode]=dict(eligible=eligible,selected=selected,score=count_bound.score(records,selected,oracle,events))
    return dict(motion=motion,**result)
