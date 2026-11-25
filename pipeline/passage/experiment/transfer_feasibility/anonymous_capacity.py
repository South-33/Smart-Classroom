"""Finite episode capacity on real predicted masks from consumed synthetic scenes."""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark import verified_mask_scene, mask_state_rows
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.experiment.temporal_transfer_state.probe import mask_row, ROLES
from pipeline.passage.experiment.transfer_feasibility import count_bound, observable_clearance, probe
from pipeline.passage.experiment.transfer_feasibility.motion_groups import motion_groups
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-anonymous-capacity-v1-freeze-20261125.json'
OUT=P/'experiment/transfer_feasibility/output/anonymous-capacity-v1'
RESULT=OUT/'result.json'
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


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    plan=load('plan'); acquired=load('acquisition'); source=load('source_receipt'); prior=load('clearance_receipt'); temporal=load('temporal_result'); ideal=load('clearance_result')
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    acq={(r['group'],r['arm']):r for r in acquired['rows'] if r['split']=='train'}
    ideal_cases={tuple(c['key']):c for c in ideal['cases']}
    cache={Path(q['path']).stem:q for q in prior['feature_cache']}; scenes=[]
    for key,row in rows.items():
        q=cache['-'.join(key)]
        if h(Path(q['path']))!=q['sha256']: raise ValueError('feature cache drift')
        with np.load(q['path'],allow_pickle=False) as z:
            scenes.append(dict(key=key,fold=int(key[0].rsplit('-',1)[1])%4,x=z['x'],y=z['y'],actors=z['actors'].tolist()))
    if len(scenes)!=104 or set(rows)!=set(acq) or set(rows)!=set(ideal_cases): raise ValueError('scope differs')
    torch.set_num_threads(2); cv2.setNumThreads(1); OUT.mkdir(parents=True,exist_ok=True)
    producer=source['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']; paths=verified_mask_scene.audit_paths(); cases=[]
    for fold in range(4):
        model,mean,std,_=observable_clearance.fit([s for s in scenes if s['fold']!=fold],'mlp')
        for s in (s for s in scenes if s['fold']==fold):
            key=s['key']; row=rows[key]; a=acq[key]; out=OUT/('-'.join(key)+'.json'); binding=dict(freeze_sha256=h(FREEZE),key=list(key))
            if out.exists():
                saved=json.loads(out.read_bytes())
                if saved['binding']!=binding: raise ValueError('checkpoint drift')
            else:
                spec=read_bound(Path(row['spec_path']),row['spec_sha256']); folder=Path(spec['output_dir'])
                data=verified_mask_scene.observations(folder,a['source']['source_sha256'],Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer)
                obs=mask_state_rows.observation_rows(data); groups=motion_groups(data)
                features=np.asarray([np.r_[mask_row(o,spec['cameras'][o['role']],data['shape'])[1:],ROLES.index(o['role'])] for o in obs],dtype=np.float32)
                with torch.no_grad(): logits=model((torch.from_numpy(features)-mean)/std).squeeze(-1).numpy() if len(obs) else np.empty(0)
                # Only now open synthetic credit, for diagnostic controls.
                digest=temporal['audit_cache_sha256']['/'.join(key)]; credit=verified_mask_scene.frozen_credit(paths[digest],digest,data,a['observation_sha256'])['credits']
                owners=[name if name is not None and share>=.5 else None for name,share in credit]
                clear=[name is not None and (1 if o['role']=='inside' else -1)*s['y'][s['actors'].index(name),o['source_frame']]>=probe.RADIUS-probe.EPS for o,name in zip(obs,owners,strict=True)]
                # Reproduce every prior ideal endpoint logit on the same feature.
                prior_case=ideal_cases[key]
                for e in prior_case['endpoints']:
                    r,t=e['role'],e['tick']; possible=[i for i,o in enumerate(obs) if o['source_frame']==t and ROLES.index(o['role'])==r and owners[i] is not None and np.array_equal(features[i,:-1],s['x'][s['actors'].index(owners[i]),t,r,1:])]
                    if not any(abs(float(logits[i])-e['logits']['mlp'])<1e-4 for i in possible): raise ValueError('held endpoint logit parity failed')
                saved=dict(binding=binding,observations=[dict(index=o['index'],role=o['role'],tick=o['source_frame'],owner=owners[i],root_clear=bool(clear[i]),logit=float(logits[i])) for i,o in enumerate(obs)],
                           runtime=evaluate(obs,groups,owners,clear,logits,row['events']),split=evaluate(obs,split_credit(groups,owners),owners,clear,logits,row['events']))
                publish(out,saved)
            cases.append(saved)
            print(len(cases),key,{k:saved[k]['results']['root']['score'] for k in ('runtime','split')},flush=True)
    summary={}
    for arm in ('runtime','split'):
        summary[arm]={}
        for mode in ('role','root','mlp'):
            scores=[c[arm]['results'][mode]['score'] for c in cases]
            summary[arm][mode]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
            summary[arm][mode]['relaxed_tp']=sum(c[arm]['results'][mode]['relaxed_tp'] for c in cases)
            summary[arm][mode]['exact_scenes']=sum(s['fp']==s['fn']==0 for s in scores)
        summary[arm]['groups']=sum(len(c[arm]['groups']) for c in cases)
        summary[arm]['mixed_groups']=sum(c[arm]['mixed_groups'] for c in cases)
    primary=summary['runtime']['root']; passed=primary['tp']>=157 and primary['fp']==0 and primary['fn']<=3
    publish(RESULT,dict(summary=summary,cases=cases,decision='gate_passed' if passed else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
