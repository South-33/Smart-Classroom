"""Joint absolute/relative trajectory translation on privileged observed runs.

Keep all displacements fixed. Solve a single offset using all absolute
observations rather than choosing one start point. Exact relative motion
is a diagnostic control for the remaining absolute evidence.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import observable_ground_state as ground
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import relative_ground_motion as relative
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


MODES=('exact_relative',*relative.MODES[1:])
ALIGN=('mean','median')


def align(groups,exact,pred,measured,method):
    """Fixed-shape trajectory, optimal translation under L2 or separable L1."""
    p,missing=relative.integrated(groups,exact,pred,measured,'point')
    for g in groups:
        residual=np.stack([pred[i]-p[i] for i in g])
        offset=np.mean(residual,axis=0) if method=='mean' else np.median(residual,axis=0)
        if method not in ALIGN:raise ValueError('unknown alignment')
        for i in g:p[i]=p[i]+offset
    return p,missing


def score(ids,rows,pos,side,credits,truth,dt,exact,groups):
    a=ground.settle(ids,rows,pos,side,credits,truth,dt)
    errors=np.stack([pos[i]-exact[i] for i in ids])
    ep=np.stack([pos[i]-exact[i] for g in groups for i in (g[0],g[-1])])
    a['position_median_m']=float(np.median(np.linalg.norm(errors,axis=1)))
    a['position_p90_m']=float(np.quantile(np.linalg.norm(errors,axis=1),.9))
    a['endpoint_p90_m']=float(np.quantile(np.linalg.norm(ep,axis=1),.9))
    return a


def evaluate(scene,data,credits,actors,truth,pred,prior):
    dt=1000/scene.source.fps;rows=v.observation_index(data,scene.source.fps)
    y,admit=ground.targets(data,rows,credits,actors)
    ids=ground.exact_admission(rows,y,admit);exact,side=joint.state_measurements(rows,credits,actors,ids)
    groups=relative.runs(ids,rows,credits,side,dt)
    pairs={(i,j) for g in groups for i,j in zip(g,g[1:])}
    if len(groups)!=prior['runs'] or pairs!={tuple(x['edge']) for x in prior['pairs']}:
        raise ValueError('run extent differs')
    measures={'exact_relative':{(i,j):exact[j]-exact[i] for i,j in pairs}}
    for mode in MODES[1:]:
        measures[mode]={tuple(x['edge']):np.asarray(x['values'][mode]['delta'])
                        for x in prior['pairs'] if x['values'][mode] is not None}
    arms={}
    for mode in MODES:
        measured=measures[mode]
        for anchor in ('exact','point'):
            p,missing=relative.integrated(groups,exact,pred,measured,anchor)
            a=score(ids,rows,p,side,credits,truth,dt,exact,groups)
            if mode!='exact_relative':
                old=prior['arms'][mode+'_'+anchor]
                for k in ('midpoint500','actor_interval125','events','link_counts','fragments'):
                    if json.loads(json.dumps(a[k]))!=old[k]:raise ValueError('integration parity differs: '+k)
                if missing!=old['fallback_pairs']:raise ValueError('fallback differs')
            arms[mode+'_'+anchor]=a
        for method in ALIGN:
            p,missing=align(groups,exact,pred,measured,method)
            arms[mode+'_'+method]=score(ids,rows,p,side,credits,truth,dt,exact,groups)
    for k in ('midpoint500','actor_interval125','events','link_counts','fragments'):
        if json.loads(json.dumps(arms['exact_relative_exact'][k]))!=prior['arms']['exact'][k]:
            raise ValueError('exact relative parity differs: '+k)
    return dict(key=scene.key,frames=len(data['rows']),runs=len(groups),arms=arms)


def summarize(cases):
    arms={}
    for name in cases[0]['arms']:
        a=[c['arms'][name] for c in cases]
        arms[name]={k:{m:sum(x[k][m] for x in a) for m in ('tp','fp','fn')} for k in ('midpoint500','actor_interval125')}
        arms[name]['fragments']=sum(x['fragments'] for x in a)
        arms[name]['negative_fp']=sum(c['arms'][name]['actor_interval125']['fp'] for c in cases if c['key'][1]=='negative')
        arms[name]['counterflow']={k:sum(c['arms'][name]['actor_interval125'][k] for c in cases if c['key'][1]=='counterflow') for k in ('tp','fp','fn')}
        arms[name]['median_scene_endpoint_p90_m']=float(np.median([x['endpoint_p90_m'] for x in a]))
    return arms


def run(path):
    f=json.loads(path.read_bytes())
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    _,held=ground.split(cohort);scenes=[s for s in held if s.key[0].startswith('continuation')]
    prior={tuple(c['key']):c for c in json.loads(Path(f['relative_raw']).read_bytes())['cases']}
    previous={tuple(c['key']):c for c in json.loads(Path(f['ground_raw']).read_bytes())['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    torch.set_num_threads(2);cv2.setNumThreads(1)
    saved=torch.load(f['model'],map_location='cpu',weights_only=False)
    model=ground.Model(len(saved['mean']));model.load_state_dict(saved['model']);model.eval()
    fitted=(model,saved['mean'],saved['std'],saved['loss'])
    cases=[]
    for s in scenes:
        data=cohort.observations(s);rows=v.observation_index(data,s.source.fps)
        spec=json.loads(Path(specs[s.key]).read_bytes());credit=cohort.audit(s,data)['credits']
        pred,selected=ground.infer(fitted,ground.describe(data,rows,spec['cameras']))
        y,admit=ground.targets(data,rows,credit,spec['actors'])
        if ground.measurement(pred,y,admit,selected)!=previous[s.key]['metrics']['single']:raise ValueError('frozen prediction differs')
        c=evaluate(s,data,credit,spec['actors'],cohort.truth(s),pred,prior[s.key])
        cases.append(c)
        print(s.key,{k:a['actor_interval125'] for k,a in c['arms'].items()},flush=True)
    if len(cases)!=6:raise ValueError('scope differs')
    arms=summarize(cases);gates={}
    for name,a in arms.items():
        gates[name]=dict(truth=a['actor_interval125']['tp']==a['midpoint500']['tp']==8,
            excess=a['actor_interval125']['fp']<=1 and a['midpoint500']['fp']<=1,
            negative=a['negative_fp']==0,counterflow=a['counterflow']==dict(tp=4,fp=0,fn=0))
    passing=[k for k,g in gates.items() if all(g.values())]
    publish(Path(f['result_path']),dict(freeze_sha256=sha256_file(path),bindings=f['bindings'],
        arms=arms,gates=gates,passing=passing,cases=cases,decision='trajectory_alignment_diagnostic_complete'))
    print(json.dumps(dict(arms=arms,passing=passing),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
