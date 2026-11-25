"""Count capacity after physical feasibility, on consumed ideal-run inputs."""
import json
from pathlib import Path

import lap
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.experiment.transfer_feasibility.probe import exact_rays, witnesses, WINDOW
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.source_binding import sha256_file as h

OUT=P/'experiment/transfer_feasibility/output/count-v1'
FREEZE=P/'benchmark/receipts/transfer-feasibility-count-v1-freeze-20261125.json'
RESULT=OUT/'result.json'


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


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    freeze=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=freeze['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in freeze['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=freeze[key]; return read_bound(Path(path),freeze['bindings']['files'][path])
    role=load('role_result'); plan=load('plan'); v1=load('bearing_v1'); v2=load('bearing_v2'); prior=load('feasibility_v1')
    histories={tuple(c['binding']['key']):c['history'] for c in v1['cases']+v2['cases']}
    prior_cases={tuple(c['binding']['key']):c for c in prior['cases']}
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    if len(rows)!=104 or set(histories)!=set(rows) or len(prior_cases)!=9: raise ValueError('scope differs')
    scene,_=reference_classroom(); floor=walkable_floor(scene); doorway=(scene.doorway_min_x,scene.doorway_max_x)
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for s in role['scenes']:
        key=(s['group'],s['arm']); row=rows[key]; records=s['records']; candidates=s['candidates']
        oracle={tuple(e) for e in s['oracle']}; events=row['events']; out=OUT/('-'.join(key)+'.json')
        binding=dict(freeze_sha256=h(FREEZE),key=list(key))
        if out.exists():
            saved=json.loads(out.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint differs')
        else:
            hist=histories[key]
            control=assignment(records,map(tuple,candidates))
            if [list(e) for e in control]!=s['assigned']: raise ValueError('time-only control drift')
            if key in prior_cases:
                old=prior_cases[key]
                if old['records']!=records or old['events']!=events or [e['edge'] for e in old['edges']]!=candidates:
                    raise ValueError('prior exact witness input differs')
                exact=old['edges']
            else:
                spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
                exact=edge_results(records,candidates,exact_rays(records,hist,spec),floor,doorway)
            observed=edge_results(records,candidates,[[r[:5] for r in run['predicted']] for run in hist],floor,doorway)
            saved=dict(binding=binding,baseline=score(records,control,oracle,events),
                       exact=evaluate(records,exact,oracle,events),observed=evaluate(records,observed,oracle,events))
            publish(out,saved)
        results.append(saved)
        if len(results)%8==0 or any(saved[k]['score']['fp'] or saved[k]['score']['fn'] for k in ('exact','observed')):
            print(len(results),key,{k:(saved[k]['score'] if k!='baseline' else saved[k]) for k in ('baseline','exact','observed')},flush=True)
    summary={}
    for k in ('baseline','exact','observed'):
        scores=[c[k] if k=='baseline' else c[k]['score'] for c in results]
        summary[k]={name:sum(s[name] for s in scores) for name in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
        summary[k]['exact_event_scenes']=sum(s['fp']==s['fn']==0 for s in scores)
        summary[k]['standalone_negative_fp']=sum(s['fp'] for c,s in zip(results,scores,strict=True) if c['binding']['key'][1]=='negative')
    publish(RESULT,dict(summary=summary,cases=results,bindings=freeze['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
