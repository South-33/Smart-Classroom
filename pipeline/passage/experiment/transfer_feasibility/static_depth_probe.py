"""Frozen static-only depth correction and within-view ordinal audit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.transfer_feasibility.metric_depth_probe import bound, sha, write, slice_two, score_reference
from pipeline.passage.training.rendered_observation import discover_blender

P=Path('pipeline/passage'); EX=P/'experiment/transfer_feasibility'; OUT=EX/'output/static-depth-v1'
PRIOR=P/'benchmark/receipts/transfer-metric-depth-v2-result-20261126.json'
MESH=P/'benchmark/receipts/transfer-edge-mesh-confirmation-v1-result-20261125.json'
WORKER=Path(__file__).with_name('static_depth_reference_blender.py')


def pixels(path):
    a=cv2.imread(str(path),0)
    if a is None: raise ValueError(f'missing mask: {path}')
    return a


def prepare():
    prior=json.loads(PRIOR.read_bytes()); pf=bound(prior['freeze_path'],prior['freeze_sha256']); previous=bound(prior['result_path'],prior['result_sha256']); old=bound(pf['plan'],pf['bindings']['files'][pf['plan']])
    mesh=json.loads(MESH.read_bytes()); mf=bound(mesh['freeze_path'],mesh['freeze_sha256']); mp=bound(mf['plan'],mf['bindings']['files'][mf['plan']]); mr=bound(mesh['result_path'],mesh['result_sha256']); by={tuple(c['key']):c for c in mr['cases']}
    prepared=[]
    def add(key,kind,spec,source_manifest,source_folder,tick,role,actors):
        folder=OUT/kind/key[0]/key[1]; s,local=slice_two(spec,tick,folder/'render'); s['static_depth_probe']=dict(role=role,source_frame=local,actors=actors); s.pop('depth_probe',None)
        records=[]
        for actor in actors:
            m=next(v for v in source_manifest['actor_masks'] if (v['source_frame'],v['role'],v['actor_id'])==(tick,role,actor)); a=pixels(source_folder/m['path']); root=next(v for v in source_manifest['samples'][tick]['actors'] if v['actor_id']==actor)
            records.append(dict(actor=actor,mask_pixel_sha256=hashlib.sha256(a.tobytes()).hexdigest(),root_m=root['root_m'],clipped=bool(a[0].any() or a[-1].any() or a[:,0].any() or a[:,-1].any())))
        im=next(v for v in source_manifest['images'] if (v['source_frame'],v['role'])==(tick,role)); path=folder/'spec.json'; prepared.append((path,s,dict(key=key,kind=kind,probe=s['static_depth_probe'],actors=records,original_rgb_sha256=sha(source_folder/im['path']))))
    for r,c in zip(old['rows'],previous['cases'],strict=True):
        spec=bound(r['spec_path'],r['spec_sha256']); folder=Path(spec['output_dir']); q=r['probe']; assert sha(c['rgb_path'])==c['rgb_sha256']
        add(r['key'],'original',spec,json.loads((folder/'render-manifest.json').read_bytes()),folder,q['source_frame'],q['role'],[q['actor']])
    for group in sorted({r['key'][0] for r in mp['rows']}):
        chosen=False
        for arm in ('counterflow','retreat','positive'):
            r=next(r for r in mp['rows'] if r['key']==[group,arm]); spec=bound(r['spec_path'],r['spec_sha256']); folder=Path(spec['output_dir']); source_rows(folder,by[group,arm]['source_sha256']); m=json.loads((folder/'render-manifest.json').read_bytes()); candidates={}
            for v in m['actor_masks']:
                if v['actor_id'] not in ('first','second'): continue
                a=pixels(folder/v['path']); interior=cv2.erode(a,np.ones((3,3),np.uint8))
                if np.count_nonzero(a)>=100 and np.count_nonzero(interior)>=16: candidates.setdefault((v['source_frame'],v['role']),set()).add(v['actor_id'])
            eligible=sorted(k for k,v in candidates.items() if v=={'first','second'})
            if eligible:
                t,role=eligible[0]; add([group,arm],'pair',spec,m,folder,t,role,['first','second']); chosen=True; break
        if not chosen: raise ValueError(f'no pair in {group}')
    if len(prepared)!=12: raise ValueError('scope differs')
    rows=[]
    for path,s,r in prepared:
        write(path,s); r.update(spec_path=path.as_posix(),spec_sha256=sha(path)); rows.append(r)
    write(OUT/'plan.json',dict(prior_sha256=sha(PRIOR),mesh_sha256=sha(MESH),rows=rows)); print('prepared',len(rows),sha(OUT/'plan.json'))


def static_fit(anchors,depth):
    train=[p for p in anchors if not p['held']]; held=[p for p in anchors if p['held']]
    def values(rows): return np.array([depth[p['y'],p['x']] for p in rows]),np.array([p['axial_m'] for p in rows])
    if len(train)<12 or len(held)<6: return dict(valid=False,reason='anchor_count',train=len(train),held=len(held))
    x,y=values(train); u,v=values(held)
    if not np.isfinite(np.r_[x,y,u,v]).all() or np.ptp(y)<.5 or np.ptp(x)<1e-6: return dict(valid=False,reason='anchor_span',train=len(train),held=len(held))
    slope,offset=np.linalg.lstsq(np.column_stack((x,np.ones(len(x)))),y,rcond=None)[0]
    return dict(valid=bool(slope>0),reason='positive_slope' if slope>0 else 'nonpositive_slope',train=len(train),held=len(held),slope=float(slope),offset=float(offset),span_m=float(np.ptp(y)),held_raw_median_error_m=float(np.median(abs(u-v))),held_corrected_median_error_m=float(np.median(abs(slope*u+offset-v))))


def ordinal(a,b):
    diff=b['truth_median_m']-a['truth_median_m']; pred=b['predicted_median_m']-a['predicted_median_m']
    return dict(truth_delta_m=diff,predicted_delta_m=pred,separated=bool(abs(diff)>=.25),correct=bool(diff*pred>0))


def run(freeze_path):
    import torch
    from transformers import AutoImageProcessor,AutoModelForDepthEstimation
    from PIL import Image
    raw=freeze_path.read_bytes(); f=json.loads(raw)
    for path,digest in f['bindings']['files'].items():
        if sha(path)!=digest: raise ValueError(f'file binding differs: {path}')
    rows=bound(f['plan'],f['bindings']['files'][f['plan']])['rows']; cases=[]; blender=discover_blender()
    for r in rows:
        path=Path(r['spec_path']); spec=bound(path,r['spec_sha256']); folder=Path(spec['output_dir']); refpath=folder/'static-reference.json'
        if not refpath.exists():
            with (path.parent/'blender.log').open('x',encoding='utf-8') as log: subprocess.run([str(blender),'--background','--factory-startup','--python-exit-code','1','--python',str(WORKER),'--','--spec',str(path)],stdout=log,stderr=subprocess.STDOUT,check=True)
        ref=json.loads(refpath.read_bytes()); m=json.loads((folder/'render-manifest.json').read_bytes()); q=r['probe']
        if ref['spec_sha256']!=r['spec_sha256'] or m['spec_sha256']!=r['spec_sha256'] or {v['actor'] for v in ref['actors']}!=set(q['actors']): raise ValueError('reference binding differs')
        for a in ref['actors']:
            expected=next(v for v in r['actors'] if v['actor']==a['actor']); mask=next(v for v in m['actor_masks'] if (v['source_frame'],v['role'],v['actor_id'])==(q['source_frame'],q['role'],a['actor'])); root=next(v for v in m['samples'][q['source_frame']]['actors'] if v['actor_id']==a['actor'])
            if sha(folder/mask['path'])!=a['mask_sha256'] or hashlib.sha256(pixels(folder/mask['path']).tobytes()).hexdigest()!=expected['mask_pixel_sha256'] or not np.allclose(root['root_m'],expected['root_m'],rtol=0,atol=1e-6) or a['clipped']!=expected['clipped'] or sum(v['owned_hit'] for v in a['points'])/len(a['points'])<.9: raise ValueError('actor reference parity differs')
        im=next(v for v in m['images'] if (v['source_frame'],v['role'])==(q['source_frame'],q['role'])); cases.append(dict(row=r,reference_sha256=sha(refpath),reference=ref,rgb_path=str(folder/im['path']),rgb_sha256=sha(folder/im['path']))); print('reference',r['kind'],r['key'],len(ref['anchors']),flush=True)
    weights=Path(f['weights']); processor=AutoImageProcessor.from_pretrained(weights,local_files_only=True); model=AutoModelForDepthEstimation.from_pretrained(weights,local_files_only=True,use_safetensors=True).eval().cuda()
    for c in cases:
        with Image.open(c['rgb_path']) as im:
            im=im.convert('RGB'); inputs=processor(images=im,return_tensors='pt').to('cuda')
            with torch.inference_mode(): depth=torch.nn.functional.interpolate(model(**inputs).predicted_depth.unsqueeze(1),size=im.size[::-1],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        ref=c['reference']; fit=static_fit(ref['anchors'],depth); c['fit']=fit; c['actors']=[]
        for a in ref['actors']:
            raw_score=score_reference(a,depth); corrected=None
            if fit['valid']:
                corrected_depth=fit['slope']*depth+fit['offset']
                if all(corrected_depth[p['y'],p['x']]>0 for p in a['points'] if p['owned_hit']): corrected=score_reference(a,corrected_depth)
            c['actors'].append(dict(actor=a['actor'],clipped=a['clipped'],raw=raw_score,corrected=corrected))
        if c['row']['kind']=='pair': c['ordinal']=ordinal(*[a['raw'] for a in c['actors']])
        print(c['row']['kind'],c['row']['key'],fit,[(a['raw']['model_median_abs_error_m'],None if a['corrected'] is None else a['corrected']['model_median_abs_error_m']) for a in c['actors']],flush=True)
    def passing(a): return a['corrected'] is not None and a['corrected']['model_median_abs_error_m']<=.25
    original=[a for c in cases if c['row']['kind']=='original' for a in c['actors']]; pairs=[a for c in cases if c['row']['kind']=='pair' for a in c['actors']]; separated=[c['ordinal'] for c in cases if c.get('ordinal',{}).get('separated')]; correct=sum(o['correct'] for o in separated)
    summary=dict(original_pass=sum(map(passing,original)),pair_pass=sum(map(passing,pairs)),original_clipped_pass=sum(passing(a) for a in original if a['clipped']),original_unclipped_pass=sum(passing(a) for a in original if not a['clipped']),separated_pairs=len(separated),correct_pairs=correct,valid_static_fits=sum(c['fit']['valid'] for c in cases),held_static_pass=sum(c['fit']['valid'] and c['fit']['held_corrected_median_error_m']<=.25 for c in cases))
    passed=summary['original_pass']>=5 and min(summary['original_clipped_pass'],summary['original_unclipped_pass'])>=2 and summary['pair_pass']>=10 and len(separated)>=4 and correct>=len(separated)-1 and summary['held_static_pass']>=10
    write(Path(f['result_path']),dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],decision='static_depth_gate_passed' if passed else 'static_depth_gate_failed',summary=summary,cases=cases)); print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); g=parser.add_mutually_exclusive_group(required=True); g.add_argument('--prepare',action='store_true'); g.add_argument('--freeze',type=Path); a=parser.parse_args()
    if a.prepare: prepare()
    else: run(a.freeze)
