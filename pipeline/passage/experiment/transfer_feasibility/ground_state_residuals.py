"""Privileged decomposition of frozen point-state errors on held scenes.

These substitutions diagnose measurement requirements, not deployable fixes.
No fit, threshold selection, or change to the joint motion decoder.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import observable_ground_state as ground
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import joint_state_dynamics as dynamics
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


def decompose(ids,rows,credits,exact,pred):
    """Orthogonal constant owner/view bias and within-view residual."""
    groups=defaultdict(list)
    for i in ids:groups[credits[i][0],rows[i]['camera_role']].append(i)
    bias={};centered={}
    for group in groups.values():
        mu=np.mean([pred[i]-exact[i] for i in group],axis=0)
        for i in group:
            bias[i]=exact[i]+mu
            centered[i]=pred[i]-mu
    residual=np.stack([pred[i]-exact[i] for i in ids])
    b=np.stack([bias[i]-exact[i] for i in ids])
    c=np.stack([centered[i]-exact[i] for i in ids])
    energy=dict(total=float(np.square(residual).sum()),bias=float(np.square(b).sum()),
                centered=float(np.square(c).sum()))
    if not np.isclose(energy['total'],energy['bias']+energy['centered']):
        raise ValueError('residual decomposition differs')
    return bias,centered,energy


def displacement(ids,rows,credits,exact,pred,dt):
    """Consecutive canonical same-owner rows; same-view vs cross-view."""
    groups=defaultdict(list)
    for i in ids:groups[credits[i][0]].append(i)
    values=defaultdict(list)
    for group in groups.values():
        group.sort(key=lambda i:rows[i]['frame_index'])
        for i,j in zip(group,group[1:]):
            gap=(rows[j]['frame_index']-rows[i]['frame_index'])*dt
            if not 0<gap<=125:continue
            d=exact[j]-exact[i];p=pred[j]-pred[i]
            if np.linalg.norm(d)>joint.SPEED*gap/1000+1e-8:continue
            if (exact[i][1]>0)!=(exact[j][1]>0):continue
            name='same_view' if rows[i]['camera_role']==rows[j]['camera_role'] else 'cross_view'
            values[name].append((float(np.linalg.norm(p-d)),bool(np.linalg.norm(p)>joint.SPEED*gap/1000+1e-8)))
    return {name:dict(pairs=len(pairs),errors_m=[p[0] for p in pairs],
                      speed_rejected=sum(p[1] for p in pairs)) for name,pairs in values.items()}


def evaluate(ids,rows,credits,exact,side,pred,truth,dt):
    biased,centered,energy=decompose(ids,rows,credits,exact,pred)
    exact_fragments,_=dynamics.short_partition(ids,rows,exact,side,dt)
    arms={}
    for label,pos in [('raw',pred),('bias_only',biased),('centered',centered),('exact',exact)]:
        arms[label]=ground.settle(ids,rows,pos,side,credits,truth,dt)
        arms[label+'_fixed_partition']=dynamics.settle(exact_fragments,rows,pos,side,credits,truth,dt,True)
    return dict(energy=energy,displacement=displacement(ids,rows,credits,exact,pred,dt),arms=arms)


def summarize(cases):
    result={}
    for scope in ('all','dense'):
        scoped=[c for c in cases if scope=='all' or c['key'][0].startswith('continuation')]
        result[scope]={}
        for mode in ground.MODES:
            cs=[c['modes'][mode] for c in scoped]
            energy={k:sum(c['energy'][k] for c in cs) for k in ('total','bias','centered')}
            disp={}
            for k in ('same_view','cross_view'):
                ds=[c['displacement'][k] for c in cs if k in c['displacement']]
                errors=[e for d in ds for e in d['errors_m']]
                disp[k]=dict(pairs=len(errors),speed_rejected=sum(d['speed_rejected'] for d in ds),
                    median_m=float(np.median(errors)) if errors else None,p90_m=float(np.quantile(errors,.9)) if errors else None)
            arms={}
            for name in cs[0]['arms']:
                vals=[c['arms'][name] for c in cs]
                arms[name]={k:{m:sum(x[k][m] for x in vals) for m in ('tp','fp','fn')}
                            for k in ('midpoint500','actor_interval125')}
                if 'fragments' in vals[0]:arms[name]['fragments']=sum(x['fragments'] for x in vals)
            result[scope][mode]=dict(energy=energy,displacement=disp,arms=arms)
    return result


def run(path):
    f=json.loads(path.read_bytes())
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    previous=json.loads(Path(f['prior_raw']).read_bytes())
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    _,held=ground.split(cohort)
    if [list(s.key) for s in held]!=previous['held_keys']:raise ValueError('held extent differs')
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    prior={tuple(c['key']):c for c in previous['cases']}
    torch.set_num_threads(2);cv2.setNumThreads(1)
    models={}
    for mode,mp in f['models'].items():
        saved=torch.load(mp,map_location='cpu',weights_only=False)
        model=ground.Model(len(saved['mean']))
        model.load_state_dict(saved['model']);model.eval()
        models[mode]=(model,saved['mean'],saved['std'],saved['loss'])
    cases=[]
    for scene in held:
        data=cohort.observations(scene);rows=v.observation_index(data,scene.source.fps)
        spec=json.loads(Path(specs[scene.key]).read_bytes());dt=1000/scene.source.fps
        features,_=ground.extract(data,rows,spec['cameras'],dt)
        credits=cohort.audit(scene,data)['credits'];y,admit=ground.targets(data,rows,credits,spec['actors'])
        ids=ground.exact_admission(rows,y,admit);exact,side=joint.state_measurements(rows,credits,spec['actors'],ids)
        modes={}
        for mode in ground.MODES:
            pred,selected=ground.infer(models[mode],features[mode])
            if ground.measurement(pred,y,admit,selected)!=prior[scene.key]['metrics'][mode]:
                raise ValueError('measurement replay differs')
            m=evaluate(ids,rows,credits,exact,side,pred,cohort.truth(scene),dt)
            for name,old in [('raw',mode+'_exact_side'),('exact','exact')]:
                if json.loads(json.dumps(m['arms'][name]))!=prior[scene.key]['arms'][old]:
                    raise ValueError('settlement replay differs: '+str(scene.key)+' '+name)
            modes[mode]=m
        cases.append(dict(key=scene.key,admitted=len(ids),modes=modes))
        print(scene.key,{m:{k:x['actor_interval125'] for k,x in r['arms'].items()} for m,r in modes.items()},flush=True)
    summary=summarize(cases)
    # Same frozen dense gate; all arms use privileged side and row admission.
    gates={}
    for mode,r in summary['dense'].items():
        for name,s in r['arms'].items():
            counter=[c['modes'][mode]['arms'][name]['actor_interval125'] for c in cases if c['key'][0].startswith('continuation') and c['key'][1]=='counterflow']
            neg=[c['modes'][mode]['arms'][name]['actor_interval125'] for c in cases if c['key'][0].startswith('continuation') and c['key'][1]=='negative']
            gates[mode+'_'+name]=dict(truth=s['actor_interval125']['tp']==8 and s['midpoint500']['tp']==8,
                excess=s['actor_interval125']['fp']<=1 and s['midpoint500']['fp']<=1,
                counterflow=sum(c['tp'] for c in counter)==4 and sum(c['fp'] for c in counter)==0,
                negative=sum(c['fp'] for c in neg)==0)
    publish(Path(f['result_path']),dict(freeze_sha256=sha256_file(path),bindings=f['bindings'],summary=summary,
        gate=gates,cases=cases,decision='residual_decomposition_complete'))
    print(json.dumps(dict(summary=summary,gate=gates),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
