"""Remove physical-side-derived run splits while retaining owner admission."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_row_motion as model, correlated_row_solver as solver,
    correlated_transfer as transfer, relative_ground_motion as relative,
    region_scaled_motion as scaled, side_free_geometry as side,
    visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def edges(groups):
    return {(i,j) for g in groups for i,j in zip(g,g[1:])}


def merge(e):
    groups=relative.runs(sorted(map(int,e['exact'])),e['rows'],e['credits'],
                         [None]*len(e['rows']),e['dt'])
    old=edges(e['groups']);new=edges(groups)
    if not old<=new:raise ValueError('side removal split an old run')
    return groups,sorted(new-old)


def acquire(scene,data,e,cameras,new):
    shape=tuple(data['shape']);rows=e['rows'];b=e['bounds']
    cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    frames={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    result=[]
    for i,j in new:
        role=rows[i]['camera_role']
        if role!=rows[j]['camera_role']:raise ValueError('cross-view flow')
        a,c=[unpack(data['masks'][k],shape) for k in (i,j)]
        aa,bb=[cv2.imread(str(scene.source.folder/frames[role,rows[k]['frame_index']]),
                         cv2.IMREAD_GRAYSCALE) for k in (i,j)]
        if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:
            raise ValueError('source image differs')
        fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None)
        f=relative.flow_pairs(a,c,fw,bw);g=relative.flow_pairs(c,a,bw,fw)
        depths=[sum(scaled.depth_interval(np.asarray(b[k]),cal[role]))/2 for k in (i,j)]
        value=relative.bidirectional(a,c,f,g,cal[role],*depths)
        exact=np.asarray(e['exact'][str(j)])-e['exact'][str(i)]
        result.append(dict(edge=[i,j],exact=exact.tolist(),values={side.MODE:value}))
    return result


def evaluate(e,pairs,scale,cal):
    prepared=model.prepare(e,pairs,side.MODE)
    ids=sorted(prepared['compact'],key=prepared['compact'].get)
    prepared['geometry']=side.geometry(np.asarray(e['bounds'])[ids])
    result,score,info=solver.settle_certified(prepared,scale,cal,False)
    if score['scored']:
        score.update(side.readout(score['paths'],e,side.states_from_geometry(e)))
    return dict(result=result,score=score,solver=info)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    acq=load('evidence_raw');material=load('material_raw');trained=load('calibration_raw')
    prior=load('side_raw')
    if not prior['gate'] or not trained['gate'] or trained['mode']!=side.MODE or trained['coupled']:
        raise ValueError('control differs')
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes={s.key:s for s in co.scenes}
    evidence={tuple(c['key']):c for c in acq['cases']}
    measured={tuple(c['key']):c for c in material['scene_receipts']}
    controls={tuple(c['key']):c for c in prior['cases']}
    if len(controls)!=6 or set(controls)!=set(evidence) or set(controls)!=set(measured):
        raise ValueError('scope differs')
    out=Path(f['result_path']).parent;cases=[];cv2.setNumThreads(1)
    for key,old in controls.items():
        a=evidence[key];m=measured[key]
        if files[a['evidence_path']]!=a['evidence_sha256'] or files[m['path']]!=m['sha256']:
            raise ValueError('evidence differs')
        e=json.loads(Path(a['evidence_path']).read_bytes())
        if tuple(e['key'])!=key or e['layout_sha256']!=a['layout_sha256']:raise ValueError('source differs')
        groups,new=merge(e)
        if not new:
            if groups!=e['groups']:raise ValueError('unchanged groups differ')
            if files[old['checkpoint']]!=old['sha256']:raise ValueError('control checkpoint differs')
            c=dict(key=key,old_runs=len(groups),runs=len(groups),new_edges=[],reused=True,
                   score=old['score'],target_supported=old['target_supported'],unresolved=old['unresolved'],
                   source=old['checkpoint'],sha256=old['sha256'])
        else:
            checkpoint=out/('-'.join(key)+'.json')
            if checkpoint.exists():
                saved=json.loads(checkpoint.read_bytes())
                if saved['freeze_sha256']!=digest or tuple(saved['key'])!=key:
                    raise ValueError('checkpoint differs')
            else:
                s=scenes[key];data=co.observations(s);audit=co.audit(s,data)
                if (e['rows']!=v.observation_index(data,s.source.fps) or
                    e['credits']!=audit['credits'] or e['observation_binding']!=data['binding']):
                    raise ValueError('source evidence differs')
                spec=json.loads(Path(specs[key]).read_bytes())
                extra=acquire(s,data,e,spec['cameras'],new)
                pairs=json.loads(Path(m['path']).read_bytes())['pairs']+extra
                if {tuple(p['edge']) for p in pairs}!=edges(groups):raise ValueError('pair extent differs')
                changed=dict(e,groups=groups)
                r=evaluate(changed,pairs,trained['scale'],trained['calibration'])
                saved=dict(freeze_sha256=digest,key=key,groups=groups,extra=extra,**r)
                publish(checkpoint,saved)
            c=dict(key=key,old_runs=len(e['groups']),runs=len(groups),new_edges=saved['extra'],
                   reused=False,score=saved['score'],target_supported=saved['result']['target_supported'],
                   unresolved=saved['result']['unresolved_paths'],source=checkpoint.as_posix(),
                   sha256=sha256_file(checkpoint))
        cases.append(c)
        print(key,'runs',c['old_runs'],c['runs'],'new edges',len(c['new_edges']),c['score'],flush=True)
    scored=[c['score'] for c in cases if c['score']['scored']]
    scores={k:{n:sum(s[k][n] for s in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    gate=len(cases)==6 and all(transfer.passes(c['score'],c['key'][1]) for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        cases=cases,scores=scores,gate=gate,decision='side_split_removal_qualified' if gate
        else 'side_split_removal_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
