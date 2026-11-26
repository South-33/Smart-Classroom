"""Extend the frozen region-scale control without recalibrating on held data."""
import argparse
import copy
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    coherent_region_motion as coherent, ground_region_capacity as region,
    region_scaled_motion as scaled, relative_ground_motion as relative,
    state_evidence as tape, surface_height_capacity as height, visible_geometry as v,
)
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file


SCORES = ('actor_interval125', 'midpoint500')


def passes(case):
    arm = case['region_flow']
    expected = dict(tp=0 if case['key'][1]=='negative' else 2, fp=0, fn=0)
    return arm['strict']==arm['runs'] and all(
        arm.get('joint', {}).get(k)==expected for k in SCORES)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    bindings=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in bindings.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    co=v.NativeMaskCohort(Path(f['cohort']),bindings[f['cohort']])
    if any(bindings.get(k)!=h for k,h in co.data_bindings().items()):
        raise ValueError('cohort differs')
    def load(name):
        return json.loads(Path(f[name]).read_bytes())
    hp=load('height_raw');radius=np.asarray(hp['radius'])
    motion={tuple(c['key']):c for c in load('relative_raw')['cases']}
    material={tuple(c['key']):c for c in load('material_raw')['cases']}
    expansion=load('region_raw')['expansion']
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    prior=load('positive_raw')
    cases=prior['cases'].copy()
    if len(cases)!=2 or not all(passes(c) for c in cases):
        raise ValueError('positive control differs')
    remaining=set(motion)-{tuple(c['key']) for c in cases}
    if remaining!={(layout,kind) for layout in ('continuation-01','continuation-03')
                   for kind in ('negative','counterflow')}:
        raise ValueError('scope differs')
    blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']:raise ValueError('Blender differs')
    out=Path(f['result_path']).parent
    cv2.setNumThreads(1)
    for s in co.scenes:
        if s.key not in remaining:continue
        folder=out/s.key[0]/s.key[1]
        checkpoint=folder/'case.json'
        folder.mkdir(parents=True,exist_ok=True)
        worker=folder/'surface'
        worker_checkpoint=folder/'worker-checkpoint.json'
        data=co.observations(s)
        if worker_checkpoint.exists():
            saved=json.loads(worker_checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
                raise ValueError('worker checkpoint differs')
            files=saved['files']
            for p,h in files.items():
                if sha256_file(Path(p))!=h:raise ValueError('worker bytes differ')
        else:
            if worker.exists():raise FileExistsError('preserve incomplete worker: '+str(worker))
            with (folder/'blender.log').open('w',encoding='utf-8') as log:
                subprocess.run([str(blender),'-b','--factory-startup','--python-exit-code','1',
                    '--python',f['worker'],'--','--renderer',f['renderer'],'--proxy',f['proxy'],
                    '--base',f['base'],'--spec',specs[s.key],'--output',str(worker),
                    '--mode','measure'],stdout=log,stderr=subprocess.STDOUT,check=True)
            files={p.as_posix():sha256_file(p) for p in worker.iterdir() if p.is_file()}
            publish(worker_checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,files=files))
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['case']['worker_files']!=files:
                raise ValueError('case checkpoint differs')
            case=saved['case']
        else:
            meta=json.loads((worker/'result.json').read_bytes())
            if (meta['spec_sha256']!=s.source.spec_sha256 or not meta['pose_replay']
                    or meta['mode']!='measure' or meta['edges']!=height.EDGES.tolist()):
                raise ValueError('surface provenance differs')
            credit=co.audit(s,data);variants,_=v.variants(s,data,credit)
            old=next(p for p in material[s.key]['worker_files'] if p.endswith('/result.json'))
            if bindings[old]!=material[s.key]['worker_files'][old]:
                raise ValueError('material census differs')
            hits=height.read_hits(worker,meta,*variants['visible_exact'],json.loads(Path(old).read_bytes()))
            spec=json.loads(Path(specs[s.key]).read_bytes())
            rows=v.observation_index(data,s.source.fps)
            obs,aud=[tape.read(Path(p),bindings[p]) for p in f['tapes']['/'.join(s.key)]]
            if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:
                raise ValueError('tape differs')
            ids,_,_,credits,_,_,_=tape.supervision(obs,aud)
            shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
            b=region.bounds(data,rows,spec['cameras'])+expansion
            supported=0
            for i in ids:
                r=rows[i];role=r['camera_role'];p,z=hits[role,r['frame_index'],credits[i][0]]
                mask=unpack(data['masks'][i],shape).ravel();keep=mask[p]
                if keep.sum()<10 or keep.sum()<.2*mask.sum():continue
                bound=height.height_support(p[keep],z[keep],shape,cal[role],radius,'height')
                if bound is not None:b[i]=bound;supported+=1
            fixed=region.evaluate(obs,aud,b,motion[s.key])
            measurement=scaled.measure(s,data,obs,aud,b,spec['cameras'],motion[s.key])
            substitute=copy.deepcopy(motion[s.key])
            m={tuple(x['edge']):x['values']['flow_region_depth'] for x in measurement['pairs']}
            for x in substitute['pairs']:x['values']['flow_estimated_depth']=m[tuple(x['edge'])]
            arms=coherent.evaluate(obs,aud,b,substitute,24000)
            case=dict(key=s.key,worker_files=files,supported=supported,fixed=fixed,
                      measurement=measurement,region_flow=arms.pop('flow_estimated_depth'),controls=arms)
            publish(checkpoint,dict(freeze_sha256=digest,case=case))
        cases.append(case)
        arm=case['region_flow']
        print(s.key,arm['strict'],arm['runs'],arm.get('joint',{}).get(SCORES[0]),flush=True)
        if not passes(case):break
    arms=[c['region_flow'] for c in cases]
    summary=dict(scenes=len(cases),strict=sum(a['strict'] for a in arms),
                 runs=sum(a['runs'] for a in arms),
                 scores={k:{n:sum(a['joint'][k][n] for a in arms if 'joint' in a)
                            for n in ('tp','fp','fn')} for k in SCORES},
                 unscored=[c['key'] for c in cases if 'joint' not in c['region_flow']],
                 not_run=sorted(set(motion)-{tuple(c['key']) for c in cases}))
    gate=len(cases)==6 and all(passes(c) for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,gate=gate,cases=cases,decision='dense_region_scale_qualified' if gate else 'dense_region_scale_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
