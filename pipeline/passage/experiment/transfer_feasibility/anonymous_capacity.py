"""Finite episode capacity on real predicted masks from consumed synthetic scenes."""
from collections import defaultdict

from pipeline.passage.experiment.temporal_transfer_state.probe import ROLES
from pipeline.passage.experiment.transfer_feasibility import count_bound


from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match

HORIZON=24  # unchanged role-run 3s horizon at 8Hz


def split_credit(groups,owners):
    """Audit only: remove mixed ownership without repairing fragmentation."""
    result=[]
    for group in groups:
        by=defaultdict(list)
        for i in group:
            by[owners[i] if owners[i] is not None else ('unknown',i)].append(i)
        result.extend(by.values())
    return result


def graph(rows,groups):
    # Retain all masks, even unknown and singleton fragments. The partition is
    # checked without credit. No minimum fragment length or clipping veto.
    if sorted(i for g in groups for i in g)!=list(range(len(rows))):
        raise ValueError('group coverage differs')
    ordered=[]
    for group in groups:
        g=sorted(group,key=lambda i:rows[i]['source_frame']); r=[rows[i] for i in g]
        if len({v['role'] for v in r})!=1 or len({v['source_frame'] for v in r})!=len(r):
            raise ValueError('invalid local partition')
        ordered.append((g,(ROLES.index(r[0]['role']),r[0]['source_frame'],r[-1]['source_frame'])))
    ordered.sort(key=lambda p:(p[1][1],p[1][2],p[1][0],p[0][0]))
    ids=[g for g,_ in ordered]; records=[(r,None,0) for _,r in ordered]
    edges=[(i,j) for i,(a,_,_) in enumerate(records) for j,(b,_,_) in enumerate(records)
           if a[0]!=b[0] and 0<b[1]-a[2]<=HORIZON]
    return ids,records,edges


def evaluate(rows,groups,owners,clear,logits,events):
    ids,records,edges=graph(rows,groups)
    # Identity credit is only an audit referent, never used for selecting edges.
    oracle={(i,j) for i,j in edges if owners[ids[i][-1]] is not None
            and owners[ids[i][-1]]==owners[ids[j][0]]}
    result={}
    for mode in ('role','root','mlp'):
        def supported(k):
            if mode=='role': return True
            if mode=='root': return bool(clear[k])
            return bool(logits[k]>=0)
        eligible=[(i,j) for i,j in edges if supported(ids[i][0]) and supported(ids[j][-1])]
        selected=count_bound.assignment(records,eligible)
        # Relaxed temporal coverage: each eligible edge is independently usable,
        # even if edges share endpoints. This upper bound is not a realizable count.
        coverage=sum(match([e['timestamp_ms'] for e in events if e['direction']==d],
            [125*(records[i][0][2]+records[j][0][1])/2 for i,j in eligible if
             ('entry' if records[j][0][0]==0 else 'exit')==d],-500,500) for d in ('entry','exit'))
        score=count_bound.score(records,selected,oracle,events)
        result[mode]=dict(eligible=eligible,selected=selected,score=score,relaxed_tp=coverage)
    return dict(groups=ids,records=records,candidates=edges,
                mixed_groups=sum(len({owners[i] for i in g if owners[i] is not None})>1 for g in ids),
                unknown_rows=sum(owners[i] is None for g in ids for i in g),results=result)
