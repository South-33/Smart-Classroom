"""Frozen local depth observation pilot on consumed synthetic mesh slices."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.training.rendered_observation import discover_blender


P=Path('pipeline/passage')
BASE=P/'experiment/transfer_feasibility/output/metric-depth-v1'
PRIOR=P/'benchmark/receipts/transfer-edge-mesh-confirmation-v1-result-20261125.json'
WORKER=Path(__file__).with_name('depth_reference_blender.py')
SELECTION=(('train-04','positive',False),('train-07','counterflow',False),('train-23','retreat',False),
           ('train-11','retreat',True),('train-11','counterflow',True),('train-31','counterflow',True))


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bound(p,h):
    raw=Path(p).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=h: raise ValueError(f'binding differs: {p}')
    return json.loads(raw)


def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8',newline='\n') as stream: stream.write(json.dumps(x,indent=2,allow_nan=False)+'\n')


def slice_two(spec,tick,output):
    """Rebase local indices, preserve original world clock and animation phase."""
    result=copy.deepcopy(spec); fps=spec['fps']; n=len(spec['actors'][0]['trajectory']['samples']); start=min(tick,n-2)
    if not 0<=tick<n or n<2: raise ValueError('invalid selected tick')
    result['output_dir']=str(output.resolve()); result['duration_seconds']=1/fps
    for actor in result['actors']:
        traj=actor['trajectory']; samples=traj['samples'][start:start+2]
        for i,s in enumerate(samples): s['source_frame']=i; s['timestamp_ms']=round(i/fps*1000,6)
        traj['samples']=samples; traj['duration_seconds']=1/fps; actor['start_y_m']=samples[0]['position_m'][1]
    result['diagnostic_window']=dict(purpose='metric_depth_reference_only',world_source_frame_first=result['actors'][0]['trajectory']['samples'][0]['world_source_frame'],world_source_frame_last=result['actors'][0]['trajectory']['samples'][-1]['world_source_frame'])
    return result,tick-start


def prepare():
    prior=json.loads(PRIOR.read_bytes()); freeze=bound(prior['freeze_path'],prior['freeze_sha256']); old=bound(prior['result_path'],prior['result_sha256'])
    plan=bound(freeze['plan'],freeze['bindings']['files'][freeze['plan']]); by={tuple(r['key']):r for r in plan['rows']}; sources={tuple(c['key']):c for c in old['cases']}; rows=[]
    for g,arm,unclipped in SELECTION:
        r=by[g,arm]; spec=bound(r['spec_path'],r['spec_sha256']); folder=Path(spec['output_dir']); source_rows(folder,sources[g,arm]['source_sha256']); manifest=json.loads((folder/'render-manifest.json').read_bytes()); chosen=None
        for m in manifest['actor_masks']:
            if m['actor_id'] not in ('first','second'): continue
            mask=cv2.imread(str(folder/m['path']),0)>0; clipped=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            if int(mask.sum())>=100 and clipped!=unclipped: chosen=m; break
        if chosen is None: raise ValueError('selected stratum absent')
        root=BASE/g/arm; sliced,tick=slice_two(spec,chosen['source_frame'],root/'render'); sliced['depth_probe']=dict(actor=chosen['actor_id'],role=chosen['role'],source_frame=tick)
        path=root/'spec.json'; write(path,sliced); old_image=next(v for v in manifest['images'] if v['role']==chosen['role'] and v['source_frame']==chosen['source_frame']); old_root=next(a for a in manifest['samples'][chosen['source_frame']]['actors'] if a['actor_id']==chosen['actor_id']); rows.append(dict(key=[g,arm],unclipped=unclipped,spec_path=path.as_posix(),spec_sha256=sha(path),source_sha256=sources[g,arm]['source_sha256'],original_mask_sha256=sha(folder/chosen['path']),original_rgb_sha256=sha(folder/old_image['path']),root_m=old_root['root_m'],probe=sliced['depth_probe']))
    write(BASE/'plan.json',dict(prior_receipt_sha256=sha(PRIOR),rows=rows)); print('prepared',len(rows),sha(BASE/'plan.json'))


def score_reference(reference,depth):
    points=[p for p in reference['points'] if p['owned_hit']]; coverage=len(points)/len(reference['points'])
    if coverage<.9: raise ValueError(f'first-hit ownership coverage below .9: {coverage}')
    actual=np.array([p['axial_m'] for p in points]); predicted=np.array([depth[p['y'],p['x']] for p in points]); baseline=reference['focal_y']*1.6/reference['mask_height']
    if not np.isfinite(predicted).all() or (predicted<=0).any() or (actual<=0).any(): raise ValueError('invalid metric depth')
    return dict(samples=len(points),coverage=coverage,truth_median_m=float(np.median(actual)),predicted_median_m=float(np.median(predicted)),mask_height_m=baseline,model_median_abs_error_m=float(np.median(abs(predicted-actual))),mask_median_abs_error_m=float(np.median(abs(baseline-actual))),model_signed_median_error_m=float(np.median(predicted-actual)),surface_points=points,predicted_depth_m=predicted.tolist())


def run(freeze_path):
    import torch
    from transformers import AutoImageProcessor,AutoModelForDepthEstimation
    from PIL import Image
    raw=freeze_path.read_bytes(); f=json.loads(raw)
    for path,digest in f['bindings']['files'].items():
        if sha(path)!=digest: raise ValueError(f'file binding differs: {path}')
    rows=bound(f['plan'],f['bindings']['files'][f['plan']])['rows']; blender=discover_blender(); cases=[]
    # Finish and verify reference acquisition before opening depth predictions.
    for r in rows:
        path=Path(r['spec_path']); spec=bound(path,r['spec_sha256']); folder=Path(spec['output_dir']); reference_path=folder/'depth-reference.json'
        if not reference_path.exists():
            with (path.parent/'blender.log').open('x',encoding='utf-8') as log:
                subprocess.run([str(blender),'--background','--factory-startup','--python-exit-code','1','--python',str(WORKER),'--','--spec',str(path)],stdout=log,stderr=subprocess.STDOUT,check=True)
        ref=json.loads(reference_path.read_bytes()); m=json.loads((folder/'render-manifest.json').read_bytes()); q=r['probe']; a=ref['reference']; root=next(v for v in m['samples'][q['source_frame']]['actors'] if v['actor_id']==q['actor']); mask=next(v for v in m['actor_masks'] if (v['role'],v['source_frame'],v['actor_id'])==(q['role'],q['source_frame'],q['actor'])); im=next(v for v in m['images'] if (v['role'],v['source_frame'])==(q['role'],q['source_frame']));
        if ref['spec_sha256']!=r['spec_sha256'] or m['spec_sha256']!=r['spec_sha256'] or not np.allclose(root['root_m'],r['root_m'],atol=1e-6,rtol=0) or a['clipped']==r['unclipped'] or sha(folder/mask['path'])!=a['mask_sha256'] or (a['role'],a['source_frame'],a['actor'])!=(q['role'],q['source_frame'],q['actor']): raise ValueError('render reference binding differs')
        if sum(v['owned_hit'] for v in a['points'])/len(a['points'])<.9: raise ValueError('reference ownership insufficient')
        mask_pixels=cv2.imread(str(folder/mask['path']),0)
        if mask_pixels is None or hashlib.sha256(mask_pixels.tobytes()).hexdigest()!=r['original_mask_pixel_sha256']:
            raise ValueError('decoded selected mask differs from original render')
        cases.append(dict(row=r,reference=a,reference_sha256=sha(reference_path),rgb_path=str(folder/im['path']),rgb_sha256=sha(folder/im['path']),mask_pixel_parity=True)); print('reference',r['key'],len(a['points']),flush=True)
    weights=BASE/'weights'; processor=AutoImageProcessor.from_pretrained(weights,local_files_only=True); model=AutoModelForDepthEstimation.from_pretrained(weights,local_files_only=True,use_safetensors=True).eval().cuda()
    for c in cases:
        with Image.open(c['rgb_path']) as im:
            im=im.convert('RGB'); inputs=processor(images=im,return_tensors='pt').to('cuda')
            with torch.inference_mode(): depth=torch.nn.functional.interpolate(model(**inputs).predicted_depth.unsqueeze(1),size=im.size[::-1],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        c['score']=score_reference(c['reference'],depth); print(c['row']['key'],c['score']['model_median_abs_error_m'],c['score']['mask_median_abs_error_m'],flush=True)
    passed=sum(c['score']['model_median_abs_error_m']<=.25 for c in cases); improved=sum(c['score']['model_median_abs_error_m']<c['score']['mask_median_abs_error_m'] for c in cases); qualified=passed>=5 and improved>=4 and all(sum(c['score']['model_median_abs_error_m']<=.25 for c in cases if c['row']['unclipped']==v)>=2 for v in (True,False))
    result=dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],decision='depth_measurement_gate_passed' if qualified else 'depth_measurement_gate_failed',passed=passed,improved=improved,cases=cases)
    write(Path(f['result_path']),result); print('gate',result['decision'],passed,improved)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); g=parser.add_mutually_exclusive_group(required=True); g.add_argument('--prepare',action='store_true'); g.add_argument('--freeze',type=Path); a=parser.parse_args()
    if a.prepare: prepare()
    else: run(a.freeze)
