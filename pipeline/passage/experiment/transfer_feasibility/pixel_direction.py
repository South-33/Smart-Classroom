"""Diagnostic: camera-local horizontal direction from transported pixels.

Use a unit-height plane below the camera; direction (not metric speed)
is invariant to unknown point height if that height stays constant.
No cross-camera pixel matching or appearance descriptors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import verified_mask_scene
from pipeline.passage.experiment.transfer_feasibility import (
    chain_clearance as cc, count_bound, edge_geometry_capacity,
    local_mask_transport, local_pair_evidence as pe, mask_memory_scope,
    ordered_overlap, presence_settlement_audit as ps,
)
from pipeline.passage.training.source_binding import sha256_file


def plane(cam, xy):
    """Intersect rays with the plane one unit below the camera."""
    xy=np.asarray(xy,dtype=np.float64)
    ray=(np.asarray(cam.forward)+(xy[:,0:1]-cam.width/2)/cam.focal_x*np.asarray(cam.right)
         -(xy[:,1:2]-cam.height/2)/cam.focal_y*np.asarray(cam.up))
    valid=ray[:,2]<-.2*np.linalg.norm(ray,axis=1)
    result=np.zeros((len(ray),2))
    result[valid]=-ray[valid,:2]/ray[valid,2:3]
    return result,valid


def unit_direction(v):
    lengths=np.linalg.norm(v,axis=1)
    if not len(v):
        return None
    good=lengths>1e-8
    if not good.any():
        return None
    m=np.mean(v[good]/lengths[good,None],axis=0)
    if np.linalg.norm(m)<.7:
        return None
    return (m/np.linalg.norm(m)).tolist()


def pixels(cam, mask, target, forward, backward):
    y,x=np.nonzero(mask)
    uv=forward[y,x]; xy=np.column_stack((x,y)).astype(np.float32)
    end=xy+uv; h,w=mask.shape
    in_view=(end[:,0]>=0)&(end[:,0]<=w-1)&(end[:,1]>=0)&(end[:,1]<=h-1)
    reverse=np.empty_like(uv)
    for k in range(0,len(x),16000):
        s=slice(k,k+16000)
        reverse[s]=cv2.remap(backward,end[s,0][None,:],end[s,1][None,:],cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)[0]
    residual=np.linalg.norm(uv+reverse,axis=1)
    length=np.linalg.norm(uv,axis=1)
    q=np.rint(end).astype(int)
    hits=target[q[:,1].clip(0,h-1),q[:,0].clip(0,w-1)]
    a,valid_a=plane(cam,xy); b,valid_b=plane(cam,end)
    valid=in_view&hits&valid_a&valid_b&(length>=1)&(residual<=1.5+.05*length)
    support=int(valid.sum())
    direction=unit_direction(b[valid]-a[valid]) if support>=max(20,.1*len(x)) else None
    return dict(direction=direction,pixels=len(x),supported=support)


def box_direction(cam, boxes):
    xy=(boxes[:,:2]+boxes[:,2:])/2
    a,valid=plane(cam,xy)
    if not valid.all() or np.linalg.norm(xy[1]-xy[0])<1:
        return None
    return unit_direction(np.diff(a,axis=0))


def contrary(direction, role, source):
    if direction is None:
        return None
    x,y=direction
    expected=(-1 if role=='inside' else 1)*(1 if source else -1)
    # Strong sideways evidence or motion away from the expected direction.
    return bool(abs(x)>=2*abs(y) or expected*y<0)


def boundary(rows, role, source):
    if not rows:
        return False
    tick=rows[-1]['end'] if source else rows[0]['start']
    values=[contrary(r['direction'],role,source) for r in rows
            if abs((r['end'] if source else r['start'])-tick)<=12]
    values=[v for v in values if v is not None]
    return len(values)>=3 and 3*sum(values)>=2*len(values)


def read_episode(group, obs, scene_motion, cameras, roots):
    role=obs[group[0]]['role']; cam=cameras[role]
    result={m:[] for m in ('pixel','box','root')}
    for i,j in zip(group,group[1:]):
        a,b=obs[i],obs[j]; t,u=a['tick'],b['tick']
        if a['role']!=b['role'] or u-t not in (1,2):
            raise ValueError('local pair extent differs')
        # Only the union of the first/last 12-tick windows is required.
        if t-obs[group[0]]['tick']>12 and obs[group[-1]]['tick']-u>12:
            continue
        fi,fj=int(scene_motion.frame[i]),int(scene_motion.frame[j])
        if scene_motion.data['rows'][fi]['source_frame']!=t or scene_motion.data['rows'][fj]['source_frame']!=u:
            raise ValueError('source frame alignment differs')
        measure=pixels(cam,scene_motion.mask(i),scene_motion.mask(j),
                       scene_motion.motion(fi,fj),scene_motion.motion(fj,fi))
        box=box_direction(cam,scene_motion.data['boxes'][[i,j]])
        root=None
        if a['owner'] is not None and a['owner']==b['owner']:
            v=roots[a['owner']][u]-roots[a['owner']][t]
            if np.linalg.norm(v)>=.02:
                root=unit_direction(v[None,:])
        for mode,d in [('pixel',measure),('box',dict(direction=box)),('root',dict(direction=root))]:
            result[mode].append(dict(start=t,end=u,**d))
    return result


def evaluate(scene, obs, spec, data, folder, events):
    # Exact retained links isolate the observable direction cue; ownership
    # only enters this privileged partition and diagnostic root/score arms.
    groups=mask_memory_scope.scoped_exact(scene,set(),mask_memory_scope.temporal_edges(scene))
    observed=[{k:o[k] for k in ('role','tick','logit')} for o in obs]
    ids,records=ps.episode_graph(groups,observed)
    nodes=[dict(role=observed[g[0]]['role'],start=observed[g[0]]['tick'],end=observed[g[-1]]['tick'],
                start_clear=observed[g[0]]['logit']>=0,end_clear=observed[g[-1]]['logit']>=0) for g in ids]
    h,w=data['shape']
    cameras={role:edge_geometry_capacity.camera(role,row,int(w),int(h)) for role,row in spec['cameras'].items()}
    roots={a['actor_id']:np.array([s['position_m'][:2] for s in a['trajectory']['samples']]) for a in spec['actors']}
    motion=local_mask_transport.SceneMotion(folder,data,scene)
    if len(motion.frame)!=len(obs):
        raise ValueError('anonymous observation extent differs')
    for i,f in enumerate(motion.frame):
        r=data['rows'][f]
        if r['role']!=obs[i]['role'] or r['source_frame']!=obs[i]['tick']:
            raise ValueError('anonymous observation order differs')
    traces=[read_episode(g,obs,motion,cameras,roots) for g in ids]
    cross=set(ordered_overlap.edges(records)); old,costs=ps.time_graph(ids,records,observed)
    same=set(costs)-old
    oracle={(i,j) for i,j in cross if obs[ids[i][-1]]['owner'] is not None
            and obs[ids[i][-1]]['owner']==obs[ids[j][0]]['owner']}
    arms={}
    for mode in ('baseline','pixel','box','root'):
        rejected=set()
        if mode!='baseline':
            rejected={(i,j) for i,j in cross if boundary(traces[i][mode],nodes[i]['role'],True)
                      or boundary(traces[j][mode],nodes[j]['role'],False)}
        valid,maximal,chosen=cc.choose(nodes,(cross-rejected)|same)
        def score(c):return count_bound.score(records,sorted(set(c)&cross),oracle,events)
        arms[mode]=dict(score=score(chosen),selected=chosen,rejected=sorted(rejected),
                        valid_covers=len(valid),maximal_covers=len(maximal),
                        oracle_best_tp=max(score(c)['tp'] for c in maximal))
    return dict(groups=nodes,ids=ids,traces=traces,arms=arms)


def summarize(rows):
    result={}
    for part in ('all','negative','counterflow','retreat','positive'):
        cs=[c for c in rows if part=='all' or c['key'][1]==part]
        result[part]=dict(scenes=len(cs),**{mode:{k:sum(c['arms'][mode]['score'][k] for c in cs)
            for k in ('tp','fp','fn','correct_links','wrong_links')} for mode in ('baseline','pixel','box','root')})
    return result


def run(freeze):
    cv2.setNumThreads(1)
    f=json.loads(freeze.read_bytes()); files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper binding differs')
    for name,digest in files.items():
        if sha256_file(Path(name))!=digest:
            raise ValueError('bound input differs: '+name)
    def load(k):return cc.read(f[k],files[f[k]])
    prior={tuple(c['key']):c['exact'] for c in load('capacity')['cases']}
    obs={tuple(c['binding']['key']):c['observations'] for c in load('anonymous')['cases']}
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acq={(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    producer=load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    keys={k for k in plan if k[0] in f['families'] or k[1]=='negative'}
    if len(keys)!=26:
        raise ValueError('frozen scope differs')
    cases=[]
    for scene in pe.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if key not in keys:continue
        row=plan[key]; a=acq[key]
        spec=json.loads(pe.bound_bytes(Path(row['spec_path']),row['spec_sha256']))
        folder=Path(spec['output_dir'])
        if a['source']['spec_sha256']!=row['spec_sha256']:
            raise ValueError('acquisition source spec differs')
        data=verified_mask_scene.observations(folder,a['source']['source_sha256'],
                    Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer)
        c=evaluate(scene,obs[key],spec,data,folder,row['events'])
        if c['arms']['baseline']['score']!=prior[key]['chosen'] or c['arms']['baseline']['valid_covers']!=prior[key]['valid_covers']:
            raise ValueError('prior exact grouping control differs')
        cases.append(dict(key=key,**c))
        print(key,'done',flush=True)
    if {tuple(c['key']) for c in cases}!=keys or sum(c['arms']['baseline']['score']['tp']+c['arms']['baseline']['score']['fn'] for c in cases)!=30:
        raise ValueError('scope or truth extent differs')
    summary=summarize(cases); base=summary['all']['baseline']; new=summary['all']['pixel']
    passed=(new['tp']>=base['tp'] and new['fp']<=base['fp']-2 and summary['negative']['pixel']['fp']==0
            and summary['counterflow']['pixel']['tp']>=summary['counterflow']['baseline']['tp']
            and summary['counterflow']['pixel']['fp']<=summary['counterflow']['baseline']['fp'])
    out=Path(f['result_path']);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(dict(freeze_sha256=sha256_file(freeze),bindings=f['bindings'],
            decision='pixel_direction_gate_passed' if passed else 'pixel_direction_gate_failed',
            summary=summary,cases=cases),indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
