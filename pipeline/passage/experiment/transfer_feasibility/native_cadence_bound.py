"""Native rendering cadence qualification, paired at identical mask anchors."""
import argparse
import hashlib
import json
import subprocess
import types
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_audit_evidence
from pipeline.passage.benchmark.mask_observations import observe, unpack
from pipeline.passage.experiment.joint_diverse_curriculum import plan
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import validate_physical, source_digest
from pipeline.passage.experiment.transfer_feasibility.edge_geometry_capacity import camera
from pipeline.passage.experiment.transfer_feasibility.mask_cohort import MaskCohort
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.rendered_observation import discover_blender, _run_blender
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.source_binding import sha256_file


def paired_spec(old,new):
    if old['fps']!=8 or new['fps']!=16:raise ValueError('clock differs')
    if {k:v for k,v in old.items() if k not in ('fps','actors')}!={k:v for k,v in new.items() if k not in ('fps','actors')}:
        raise ValueError('scene metadata differs')
    for a,b in zip(old['actors'],new['actors'],strict=True):
        if {k:v for k,v in a.items() if k!='trajectory'}!={k:v for k,v in b.items() if k!='trajectory'}:raise ValueError('actor metadata differs')
        x,y=a['trajectory'],b['trajectory']
        if {k:v for k,v in x.items() if k!='samples'}!={k:v for k,v in y.items() if k!='samples'}:raise ValueError('trajectory metadata differs')
        for u,v in zip(x['samples'],y['samples'][::2],strict=True):
            if u!={**v,'source_frame':v['source_frame']//2}:raise ValueError('even sample differs')
    return True


def index(manifest,key):
    return {tuple(r[k] for k in key):r['path'] for r in manifest}


def pixel_parity(old_folder,new_folder,old,new):
    summary={}
    for name,keys in [('images',('role','source_frame')),('actor_masks',('role','source_frame','actor_id'))]:
        a=index(old[name],keys);b=index(new[name],keys);different=0;max_diff=0;pixels=0;changed=0
        for k,path in a.items():
            q=(k[0],k[1]*2,*k[2:]);x=cv2.imread(str(old_folder/path),cv2.IMREAD_UNCHANGED);y=cv2.imread(str(new_folder/b[q]),cv2.IMREAD_UNCHANGED)
            if x is None or y is None or x.shape!=y.shape:raise ValueError('pixel extent differs')
            diff=np.abs(x.astype(np.int32)-y.astype(np.int32));n=int(np.count_nonzero(diff));different+=bool(n);changed+=n;pixels+=diff.size;max_diff=max(max_diff,int(diff.max()))
        summary[name]=dict(frames=len(a),different_frames=different,changed_values=changed,values=pixels,max_difference=max_diff)
    return summary


def old_motion(f):
    source=subprocess.check_output(['git','show',f"{f['motion_revision']}:{f['motion_path']}"])
    if hashlib.sha256(source).hexdigest()!=f['motion_sha256']:raise ValueError('historical motion helper differs')
    mod=types.ModuleType('historical_anchored_motion');exec(compile(source,f['motion_path'],'exec'),mod.__dict__);return mod


def compare(data,credit,folder,manifest,spec,prior,motion):
    h,w=map(int,data['shape']);cams={r:camera(r,v,w,h) for r,v in spec['cameras'].items()};img=index(manifest['images'],('role','source_frame'));masks=index(manifest['actor_masks'],('role','source_frame','actor_id'));gray={};truth={};rows=[]
    def read(cache,key,paths):
        if key not in cache:
            m=cv2.imread(str(folder/paths[key]),cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape!=(h,w):raise ValueError('render image differs')
            cache[key]=m
        return cache[key]
    by={(r['role'],r['source_frame']):i for i,r in enumerate(data['rows'])};windows=set().union(*(motion.phase_windows(a) for a in prior['actors']))
    # Same newly observed mask at the same physical anchor in both arms.
    for role in cams:
        for t in sorted(windows):
            for reverse in (False,True):
                full=list(range(2*t,2*t+9));full=full[::-1] if reverse else full;fr=by[role,full[0]]
                for i in range(int(data['offsets'][fr]),int(data['offsets'][fr+1])):
                    mask=unpack(data['masks'][i],(h,w));arms={}
                    for rate,times in [('8',full[::2]),('16',full)]:
                        n,hist=motion.trajectories([read(gray,(role,u),img) for u in times],mask);estimate,count,dy=motion.direction(cams[role],hist,reverse);kept=hist.shape[1]
                        arms[rate]=dict(points=n,retained=kept,estimate=estimate,valid_rays=count,dy=dy,history=hist,times=times,measured=kept>=10 and kept>=.2*n and count>=10)
                    rows.append(dict(index=i,role=role,t=t,reverse=reverse,arms=arms))
    roots={a['actor_id']:[v['position_m'][1] for v in a['trajectory']['samples']] for a in spec['actors']};actors=[]
    for a in prior['actors']:
        name=a['actor'];selected=[]
        for row in rows:
            owner,share=credit['credits'][row['index']]
            if owner!=name or share<.8 or row['t'] not in motion.phase_windows(a):continue
            t=row['t'];dy=roots[name][2*t+8]-roots[name][2*t];sign=1 if dy>=.1 else -1 if dy<=-.1 else 0;out=dict(index=row['index'],role=row['role'],t=t,reverse=row['reverse'],sign=sign,arms={})
            for rate,arm in row['arms'].items():
                hist=arm['history'];kept=arm['retained'];owned=motion.owned_points(hist,[read(truth,(row['role'],u,name),masks)>0 for u in arm['times']]) if kept else 0
                out['arms'][rate]={k:v for k,v in arm.items() if k not in ('history','times')};out['arms'][rate].update(owned=owned,faithful=kept>=10 and kept>=.2*arm['points'] and owned>=10 and owned>=.5*kept)
            selected.append(out)
        summary={}
        for rate in ('8','16'):
            rr=[dict(t=x['t'],sign=x['sign'],**x['arms'][rate]) for x in selected]
            summary[rate]=dict(faithful=motion.support(rr,a,'faithful'),measured=motion.support([dict(x,sign=x['estimate']) for x in rr],a,'measured'))
        actors.append(dict(actor=name,retreat=a['retreat'],summary=summary,rows=selected))
    return actors


def run(path):
    cv2.setNumThreads(1);f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    old_plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'};prior={tuple(c['key']):c for c in load('prior_phase')['cases']}
    selected=[tuple(k) for k in f['selected']];cohort=MaskCohort(f);scenes={s.key:s for s in cohort.scenes};motion=old_motion(f)
    builder=plan.build_owned_world_render_spec
    def native(*args,**kw):
        if Path(kw['output_dir']).parent.name in {k[0] for k in selected}:kw['fps']=16.
        return builder(*args,**kw)
    plan.build_owned_world_render_spec=native
    try:specs,_,_=plan.build()
    finally:plan.build_owned_world_render_spec=builder
    new={(r['group'],r['arm']):r for r in specs};cases=[];out=Path(f['result_path']).parent
    for k in selected:
        scene=scenes[k];cohort.read(scene);old=cohort.spec(scene);r=new[k];spec=r['spec'];paired_spec(old,spec)
        a=sorted(old_plan[k]['events'],key=lambda e:(e['actor_id'],e['direction']));b=sorted(r['events'],key=lambda e:(e['actor_id'],e['direction']))
        if len(a)!=len(b) or any(x['actor_id']!=y['actor_id'] or x['direction']!=y['direction'] or abs(x['timestamp_ms']-y['timestamp_ms'])>.001 for x,y in zip(a,b)):raise ValueError('truth differs')
        spec_path=out/k[0]/k[1]/'render-spec.json';spec_path.parent.mkdir(parents=True,exist_ok=True);folder=spec_path.parent/'render';spec['output_dir']=str(folder.resolve())
        spec_path.write_bytes((json.dumps(spec,sort_keys=True,indent=2)+'\n').encode());spec_sha=sha256_file(spec_path);print('render',k,flush=True)
        _run_blender(discover_blender(),spec_path);manifest=json.loads((folder/'render-manifest.json').read_bytes());physical=validate_physical(dict(spec_sha256=spec_sha,events=old_plan[k]['events']),spec,manifest)
        old_folder=Path(old['output_dir']);old_manifest=json.loads((old_folder/'render-manifest.json').read_bytes());pose_equal=all(x['actors']==y['actors'] for x,y in zip(old_manifest['samples'],manifest['samples'][::2],strict=True));parity=pixel_parity(old_folder,folder,old_manifest,manifest)
        if any(a['animation_phase_evaluation']!='direct_action_sampled_bone_basis_on_world_frame' for a in manifest['actors']):raise ValueError('corrected pose mechanism absent')
        if any(a['animation_phase_evaluation']!='keyframed_strip_time_on_world_frame' for a in old_manifest['actors']):raise ValueError('historical renderer mechanism differs')
        integrity=validate_visible_actor_masks(folder,manifest);integrity.pop('visible_boxes')
        c=dict(key=list(k),spec_path=spec_path.as_posix(),spec_sha256=spec_sha,source_sha256=source_digest(folder,manifest),physical=physical,requested_pose_equal=pose_equal,historical_pixel_comparison=parity,mask_integrity=integrity);cases.append(c);print(k,'historical pixels',pose_equal,parity,flush=True)
        # Old NLA pixels are not a clean cadence control. Both arms use the
        # exact same corrected native render and newly acquired mask anchors.
        model=Path(f['model']);model_sha=f['bindings']['files'][f['model']]
        data,_,observation=observe(folder,model,c['source_sha256'],model_sha)
        credit,_,cache=mask_audit_evidence.evidence(folder,c['source_sha256'],observation,sha256_file(observation),model_sha)
        c.update(observation_path=observation.as_posix(),observation_sha256=sha256_file(observation),audit_path=cache.as_posix(),audit_sha256=sha256_file(cache),actors=compare(data,credit,folder,manifest,spec,prior[k],motion))
        print(k,[(a['actor'],a['summary']) for a in c['actors']],flush=True)
    actors=[a for c in cases for a in c.get('actors',[])];complete=len(cases)==len(selected) and all('actors' in c for c in cases);focus=[a for a in actors if a['actor']=='first'];retreat=[a for a in actors if a['retreat']]
    summary=dict(scenes=len(cases),matched_scenes=sum('actors' in c for c in cases),focus=len(focus),retreats=len(retreat),
                 **{rate:dict(faithful=sum(a['summary'][rate]['faithful']['expected'] for a in focus),measured=sum(a['summary'][rate]['measured']['expected'] for a in focus),retreat=sum(a['summary'][rate]['measured']['expected'] for a in retreat),retreat_same_sign=sum(a['summary'][rate]['measured']['same_direction'] for a in retreat)) for rate in ('8','16')})
    gate=dict(source=complete,faithful=complete and summary['16']['faithful']>=4 and summary['16']['faithful']>=summary['8']['faithful']+2,measured=complete and summary['16']['measured']>=3 and summary['16']['measured']>=summary['8']['measured']+2,retreat=complete and summary['16']['retreat']>=summary['8']['retreat'] and summary['16']['retreat_same_sign']==0)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,decision='native_cadence_bound_pass' if all(gate.values()) else 'native_cadence_bound_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
