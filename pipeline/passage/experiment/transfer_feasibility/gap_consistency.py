"""Enumerate competing episode covers and test relaxed observed-space feasibility."""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import probe, count_bound
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-gap-consistency-v1-freeze-20261125.json'
RESULT=P/'experiment/transfer_feasibility/output/gap-consistency-v1.json'
QUAD=16
# Circumscribe the reachability disk; the polygon is deliberately an outer bound.
OUTER=1/math.cos(math.pi/(4*QUAD))


def covers(n,edges):
    """All finite covers; no choice by distance or physical identity."""
    for k in range(min(n,len(edges)),-1,-1):
        for selected in combinations(edges,k):
            if len({i for i,j in selected})==len({j for i,j in selected})==k:
                yield selected


def paths(n,selected):
    next_node=dict(selected); incoming={j for i,j in selected}; result=[]
    for i in range(n):
        if i in incoming: continue
        chain=[i]
        while chain[-1] in next_node:
            chain.append(next_node[chain[-1]])
            if len(chain)>n: raise ValueError('cycle')
        result.append(chain)
    if sorted(i for chain in result for i in chain)!=list(range(n)): raise ValueError('invalid cover')
    return result


def chain_samples(chain,observed):
    result={}
    for i in chain:
        for tick,xy in observed[i].items():
            if tick in result and math.dist(result[tick],xy)>probe.EPS: return None
            result[tick]=xy
    return result


def feasible(samples,floor):
    """Necessary conditions only; no claim of a continuous collision-free witness."""
    if any(s is None for s in samples): return 'conflicting_observation'
    for s in samples:
        ticks=sorted(s)
        for a,b in zip(ticks,ticks[1:]):
            if math.dist(s[a],s[b])>probe.SPEED*(b-a)*.125+probe.EPS: return 'chain_speed'
    for i,s in enumerate(samples):
        # Only use another chain as an obstacle if two distinct exact roots
        # were observed simultaneously. Otherwise these might be duplicate views.
        distinct=[v for j,v in enumerate(samples) if i!=j and any(math.dist(s[t],v[t])>probe.EPS for t in s.keys()&v.keys())]
        ticks=sorted(s)
        for a,b in zip(ticks,ticks[1:]):
            if b==a+1: continue
            region=Point(s[a]); target=Point(s[b])
            for t in range(a+1,b+1):
                region=region.buffer(probe.SPEED*.125*OUTER+probe.EPS,quad_segs=QUAD).intersection(floor)
                if t==b:
                    if not region.covers(target): return 'gap_reachability'
                    continue
                region=region.intersection(target.buffer(probe.SPEED*(b-t)*.125*OUTER+probe.EPS,quad_segs=QUAD))
                for v in distinct:
                    if t in v:
                        # Inscribed exclusion disk, slightly shrunken, so it
                        # cannot exclude a physically legal boundary contact.
                        region=region.difference(Point(v[t]).buffer(2*probe.RADIUS-probe.EPS,quad_segs=QUAD))
                if region.is_empty: return 'gap_occupied_or_unreachable'
    return None


def evaluate(case,obs,roots,eligible,events,floor):
    groups=case['groups']; records=case['records']; observed=[]
    for g in groups:
        samples={}
        for i in g:
            r=obs[i]
            if r['owner'] is None: continue
            samples[r['tick']]=roots[r['owner']][r['tick']]
        if not samples: raise ValueError('unknown-only group needs separate treatment')
        observed.append(samples)
    oracle={(i,j) for i,j in eligible if obs[groups[i][-1]]['owner'] is not None and obs[groups[i][-1]]['owner']==obs[groups[j][0]]['owner']}
    result=[]; max_feasible=None
    for selected in covers(len(groups),eligible):
        if max_feasible is not None and len(selected)<max_feasible: break
        chains=paths(len(groups),selected)
        reason=feasible([chain_samples(chain,observed) for chain in chains],floor)
        transfer=[(i,j) for i,j in selected if records[i][0][0]!=records[j][0][0]]
        count=[sum(records[j][0][0]==role for i,j in transfer) for role in (0,1)]
        result.append(dict(selected=selected,chains=chains,reason=reason,count=count,score=count_bound.score(records,transfer,oracle,events)))
        if reason is None: max_feasible=len(selected)
    if max_feasible is None: raise ValueError('no feasible cover')
    kept=[r for r in result if r['reason'] is None and len(r['selected'])==max_feasible]
    truth=[sum(e['direction']==d for e in events) for d in ('entry','exit')]
    counts=sorted({tuple(r['count']) for r in kept})
    return dict(max_feasible=max_feasible,truth=truth,counts=counts,forced=counts==[tuple(truth)],truth_possible=tuple(truth) in counts,covers=result)


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    spatial=load('spatial_result'); continuity=load('continuity_result'); anonymous=load('anonymous_result'); plan=load('plan')
    by={tuple(c['binding']['key']):c for c in anonymous['cases']}; groups={tuple(c['key']):c for c in continuity['cases']}; rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}; results={tuple(c['key']):c for c in spatial['cases']}
    scene,_=reference_classroom(); floor=walkable_floor(scene); cases=[]
    for key in map(tuple,f['cases']):
        row=rows[key]; spec=read_bound(Path(row['spec_path']),row['spec_sha256']); roots={a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        eligible=[tuple(e) for e in results[key]['local']['root_joint']['eligible']]
        r=evaluate(groups[key]['local'],by[key]['observations'],roots,eligible,row['events'],floor)
        cases.append(dict(key=key,**r)); print(key,r['truth'],r['counts'],flush=True)
    summary=dict(scenes=len(cases),forced_correct=sum(c['forced'] for c in cases),truth_possible=sum(c['truth_possible'] for c in cases),ambiguous=sum(len(c['counts'])>1 for c in cases),covers_examined=sum(len(c['covers']) for c in cases),rejected_covers=sum(r['reason'] is not None for c in cases for r in c['covers']))
    publish(RESULT,dict(summary=summary,cases=cases,decision='gate_passed' if summary['forced_correct']==len(cases) else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
