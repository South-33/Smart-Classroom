"""Consumed-training diagnostic: anonymous assignment of ideal role runs."""
import json
from pathlib import Path

import cv2
import lap
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum import compare, compact_control
from pipeline.passage.experiment.temporal_transfer_state import probe as prior
from pipeline.passage.training.source_binding import sha256_file as h

P = prior.P
FREEZE = P / 'benchmark/receipts/role-run-conservation-v1-freeze-20261125.json'
RESULT = P / 'experiment/role_run_conservation/output/v1.json'
HORIZON = 24  # existing 3s support horizon, 125ms ticks


def runs(visible):
    result = []
    for t in np.flatnonzero(visible.sum(axis=1) == 1):
        role = int(np.argmax(visible[t])); t = int(t)
        if result and result[-1][0] == role:
            result[-1] = (role, result[-1][1], t)
        else:
            result.append((role, t, t))
    return result


def assign(episodes):
    """Maximize finite links, then minimize total gap. Each endpoint used once."""
    n = len(episodes)
    candidates = {(i,j) for i,a in enumerate(episodes) for j,b in enumerate(episodes)
                  if a[0]!=b[0] and 0<b[1]-a[2]<=HORIZON}
    if not n:
        return candidates, set(), set()
    penalty = n*HORIZON+1
    cost = np.full((n,2*n),2*penalty,dtype=np.int64)
    cost[:,n:] = penalty
    for i,j in candidates:
        cost[i,j] = episodes[j][1]-episodes[i][2]
    _,right,_ = lap.lapjv(cost,extend_cost=True)
    selected = {(i,int(j)) for i,j in enumerate(right) if (i,int(j)) in candidates}
    mutual = {(i,j) for i,j in candidates if sum(a==i for a,_ in candidates)==1
              and sum(b==j for _,b in candidates)==1}
    return candidates,selected,mutual


def evaluate(scene):
    records = [(r,actor,seq) for actor,x in zip(scene['actors'],scene['x'],strict=True)
               for seq,r in enumerate(runs(x[...,0].astype(bool)))]
    records.sort(key=lambda row:(row[0][1],row[0][2],row[0][0]))
    episodes = [r for r,_,_ in records]
    index = {(actor,seq):i for i,(_,actor,seq) in enumerate(records)}
    oracle = {(i,index[actor,seq+1]) for i,(_,actor,seq) in enumerate(records) if (actor,seq+1) in index}
    candidates,selected,mutual = assign(episodes)

    def score(links):
        events = [('entry' if episodes[j][0]==0 else 'exit',125*(episodes[i][2]+episodes[j][1])/2)
                  for i,j in sorted(links)]
        tp = sum(compact_control.match([e['timestamp_ms'] for e in scene['events'] if e['direction']==d],
                 [t for k,t in events if k==d],-500,500) for d in ('entry','exit'))
        return dict(tp=tp,fp=len(links)-tp,fn=len(scene['events'])-tp,correct_links=len(links&oracle),
                    wrong_links=len(links-oracle),missing_oracle_links=len(oracle-links))

    return dict(group=scene['group'],arm=scene['arm'],records=records,candidates=sorted(candidates),
                oracle=sorted(oracle),assigned=sorted(selected),mutual=sorted(mutual),
                outside_horizon=len(oracle-candidates),ambiguous=len((oracle&candidates)-mutual),
                score={k:score(v) for k,v in [('oracle',oracle),('assignment',selected),('mutual',mutual)]})


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    freeze=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=freeze['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in freeze['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    cv2.setNumThreads(1)
    receipt,plan,acquired=compare.bound_sources(json.loads(compare.FREEZE.read_bytes()))
    rows=[r for r in plan['rows'] if r['split']=='train']
    assert len(rows)==104 and sum(len(r['events']) for r in rows)==160
    results=[]; hashes={}
    for i,row in enumerate(rows):
        scene=prior.build_scene(row,acquired[row['group'],row['arm']],receipt['bindings'])
        results.append(evaluate(scene)); hashes[row['group']+'/'+row['arm']]=scene['cache_sha256']
        if (i+1)%8==0: print(f'loaded {i+1}/104',flush=True)
    old=json.loads(prior.RESULT.read_bytes()); assert old['audit_cache_sha256']==hashes
    counts={k:sum(len(r[k]) for r in results) for k in ('oracle','candidates')}
    counts.update({k:sum(r[k] for r in results) for k in ('outside_horizon','ambiguous')})
    assert counts['oracle']==old['summary']['role']['tp']+old['summary']['role']['fp']
    summary={}
    for method in ('oracle','assignment','mutual'):
        summary[method]={k:sum(r['score'][method][k] for r in results) for k in results[0]['score'][method]}
        summary[method]['exact_scenes']=sum(r['score'][method]['fp']==r['score'][method]['fn']==0 for r in results)
        summary[method]['standalone_negative_fp']=sum(r['score'][method]['fp'] for r in results if r['arm']=='negative')
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    prior.publish(RESULT,dict(bindings=freeze['bindings'],summary=summary,counts=counts,cache_hashes=hashes,scenes=results))
    print(json.dumps(dict(summary=summary,counts=counts),indent=2),flush=True)


if __name__=='__main__': main()
