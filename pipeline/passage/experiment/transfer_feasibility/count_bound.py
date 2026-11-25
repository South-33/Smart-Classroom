"""Count capacity after physical feasibility, on consumed ideal-run inputs."""

import lap
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.experiment.transfer_feasibility.probe import witnesses, WINDOW


def assignment(records,edges):
    """Same maximum-cardinality then minimum-gap rule as the time-only control."""
    n=len(records)
    if not n: return []
    gap={(i,j):records[j][0][1]-records[i][0][2] for i,j in edges}
    penalty=(n+1)*(1+max(gap.values(),default=0))
    cost=np.full((n,2*n),2*penalty,dtype=np.float64); cost[:,n:]=penalty
    for (i,j),g in gap.items(): cost[i,j]=g
    _,right,_=lap.lapjv(cost,extend_cost=True)
    return sorted((i,int(j)) for i,j in enumerate(right) if (i,int(j)) in gap)


def score(records,selected,oracle,events):
    predicted=[('entry' if records[j][0][0]==0 else 'exit',125*(records[i][0][2]+records[j][0][1])/2)
               for i,j in selected]
    tp=sum(match([e['timestamp_ms'] for e in events if e['direction']==d],
                 [t for k,t in predicted if k==d],-500,500) for d in ('entry','exit'))
    return dict(tp=tp,fp=len(predicted)-tp,fn=len(events)-tp,
                correct_links=len(set(selected)&oracle),wrong_links=len(set(selected)-oracle),
                count_exact=all(sum(k==d for k,_ in predicted)==sum(e['direction']==d for e in events)
                                for d in ('entry','exit')))


def edge_results(records,candidates,rays,floor,doorway):
    result=[]
    for i,j in candidates:
        end=records[i][0][2]*.125; start=records[j][0][1]*.125
        trace=[r for r in rays[i] if r[0]>end-WINDOW]+[r for r in rays[j] if r[0]<start+WINDOW]
        found=witnesses(trace,floor,doorway)
        direction='entry' if records[j][0][0]==0 else 'exit'
        result.append(dict(edge=[i,j],direction=direction,ray_count=len(trace),
                           desired_witness=direction+'_once' in found,
                           no_cross_witness=bool({'inside_zero','outside_zero'}&found.keys()),
                           hypotheses=found))
    return result


def evaluate(records,edges,oracle,events):
    eligible=[tuple(e['edge']) for e in edges if e['desired_witness'] and not e['no_cross_witness']]
    selected=assignment(records,eligible)
    return dict(selected=selected,eligible=eligible,score=score(records,selected,oracle,events),edges=edges)
