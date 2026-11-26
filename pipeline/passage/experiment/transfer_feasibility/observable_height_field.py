"""Training-family capacity test for mask-conditioned metric surface heights.

Only native detector masks and calibrated camera geometry enter prediction.
Ray hits supervise training; exact admission, side, runs and the previous
height-scaled flow are deliberately held privileged for this first gate.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_row_motion as model, correlated_row_solver as solver,
    ground_region_capacity as region, observable_ground_state as ground,
    path_continuity as pc, relative_ground_motion as relative,
    region_scaled_motion as scaled, surface_height_capacity as height,
    visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


SAMPLES=128
EPOCHS=40
SEED=261126
MODE='flow_region_depth'


def sampled_pixels(mask):
    pixels=np.flatnonzero(mask)
    if not len(pixels):raise ValueError('empty detector mask')
    if len(pixels)<=SAMPLES:return pixels
    return pixels[np.floor((np.arange(SAMPLES)+.5)*len(pixels)/SAMPLES).astype(int)]


def features(mask,pixels,descriptor,cal):
    h,w=mask.shape
    yy,xx=np.nonzero(mask)
    xy=np.column_stack((pixels%w,pixels//w)).astype(np.float64)+.5
    lo=np.array([xx.min(),yy.min()])
    span=np.array([xx.max()-xx.min()+1,yy.max()-yy.min()+1])
    origin,f,r,u,c,k=cal
    q=(xy-c)/k
    rays=f+q[:,0,None]*r-q[:,1,None]*u
    return np.column_stack((
        np.broadcast_to(descriptor,(len(pixels),len(descriptor))),
        xy/[w,h],(xy-lo)/span,rays,
        np.broadcast_to(origin,(len(pixels),3)),
    )).astype(np.float32)


def targets(pixels,hit_pixels,xyz):
    result=np.full(len(pixels),np.nan,np.float32)
    if not len(hit_pixels):return result
    idx=np.searchsorted(hit_pixels,pixels)
    safe=np.minimum(idx,len(hit_pixels)-1)
    good=(idx<len(hit_pixels))&(hit_pixels[safe]==pixels)
    result[good]=xyz[safe[good],2]
    return result


class HeightNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,128),nn.SiLU(),
            nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self,x):
        return self.net(x).squeeze(-1)


def fit(items):
    torch.manual_seed(SEED)
    x=np.concatenate([r['x'] for item in items for r in item['samples']])
    y=np.concatenate([r['y'] for item in items for r in item['samples']])
    valid=np.isfinite(y);x=x[valid];y=y[valid]
    mean=x.mean(0);std=np.maximum(x.std(0),.05)
    x=torch.from_numpy((x-mean)/std);y=torch.from_numpy(y)
    net=HeightNet(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    gen=torch.Generator().manual_seed(SEED);losses=[]
    for _ in range(EPOCHS):
        total=0.
        for ix in torch.randperm(len(x),generator=gen).split(512):
            loss=nn.functional.smooth_l1_loss(net(x[ix]),y[ix],beta=.1)
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(ix)
        losses.append(total/len(x))
    net.eval()
    return net,mean,std,dict(samples=len(x),losses=losses)


def predict(fitted,x):
    net,mean,std,_=fitted
    with torch.no_grad():
        z=net(torch.from_numpy((x-mean)/std)).numpy()
    return np.clip(z,height.EDGES[0],height.EDGES[-1]).astype(np.float64)


def support(pixels,z,shape,cal,radius,coarse):
    # Only height is used by this existing ray projection. XY is deliberately
    # zero, not copied from a privileged surface.
    xyz=np.column_stack((np.zeros((len(z),2)),z))
    b=height.height_support(pixels,xyz,shape,cal,radius,'height')
    if b is None or not len(region.region(b)):return coarse.copy(),False
    return b,True


def expansion(items,raw):
    """Calibrate one nonnegative directional region margin on training roots."""
    residual=[]
    for item,b in zip(items,raw,strict=True):
        e=item['e']
        for i,p in e['exact'].items():
            residual.append(np.asarray(p)@region.NORMALS.T-b[int(i)])
    return np.maximum(0,np.max(residual,axis=0))+1e-5


def measure(item,fitted,radius):
    b=item['coarse'].copy();errors=[];supported=0
    for row in item['samples']:
        i=row['i'];z=predict(fitted,row['x'])
        valid=np.isfinite(row['y']);errors.extend(np.abs(z[valid]-row['y'][valid]).tolist())
        b[i],ok=support(row['pixels'],z,item['shape'],row['cal'],radius,b[i])
        supported+=ok
    return b,dict(supported=int(supported),pixel_mae=float(np.mean(errors)),
                  pixel_p90=float(np.quantile(errors,.9)),pixels=len(errors))


def geometry_metrics(item,b):
    e=item['e'];areas=[];coverage=0;definite=0;wrong=0;depth_errors=[]
    for r in item['samples']:
        i=r['i'];root=np.asarray(e['exact'][str(i)])
        p=region.region(b[i])
        if not len(p):continue
        coverage+=bool(np.all(root@region.NORMALS.T<=b[i]+1e-8))
        areas.append(region.area(p))
        if p[:,1].min()>0 or p[:,1].max()<0:
            definite+=1;wrong+=bool((p[:,1].min()>0)!=(root[1]>0))
        d=scaled.depth_interval(b[i],r['cal'])
        depth_errors.append(abs(sum(d)/2-relative.depth(root,r['cal'])))
    return dict(rows=len(item['samples']),root_coverage=int(coverage),definite_side=int(definite),
                wrong_side=int(wrong),median_area_m2=float(np.median(areas)),
                median_depth_error_m=float(np.median(depth_errors)))


def settle(item,b,scale,cal):
    e=dict(item['e'],bounds=b.tolist())
    prepared=model.prepare(e,item['pairs'],MODE)
    result=solver.evaluate(prepared,scale,False)
    score=pc.settle(result,cal,e)
    return dict(score=score,target_supported=result['target_supported'],
                unresolved=result['unresolved_paths'],geometry=geometry_metrics(item,b))


def load_items(f):
    files=f['bindings']['files']
    acq=json.loads(Path(f['evidence_raw']).read_bytes())
    prior=json.loads(Path(f['material_raw']).read_bytes())
    material=json.loads(Path(f['material_map_raw']).read_bytes())
    measured={tuple(c['key']):c for c in prior['scene_receipts']}
    workers={tuple(c['key']):c['worker_files'] for c in material['cases']}
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    cases={tuple(c['key']):c for c in acq['cases']}
    items=[]
    for s in co.scenes:
        if s.key not in cases:continue
        c=cases[s.key];p=c['evidence_path']
        if files[p]!=c['evidence_sha256']:raise ValueError('evidence differs')
        e=json.loads(Path(p).read_bytes());data=co.observations(s)
        rows=v.observation_index(data,s.source.fps);audit=co.audit(s,data)
        if (e['rows']!=rows or e['credits']!=audit['credits'] or
                e['observation_binding']!=data['binding']):raise ValueError('observation differs')
        variants,_=v.variants(s,data,audit)
        spec=json.loads(Path(specs[s.key]).read_bytes())
        shape=tuple(data['shape'])
        cameras={r:relative.basis(a,shape) for r,a in spec['cameras'].items()}
        descriptors=ground.describe(data,rows,spec['cameras'])
        coarse=region.bounds(data,rows,spec['cameras'])+f['expansion']
        w=c['worker_files']
        if any(files.get(k)!=h for k,h in w.items()):raise ValueError('worker differs')
        meta=Path(next(k for k in w if k.endswith('/result.json')))
        old=next(k for k in workers[s.key] if k.endswith('/result.json'))
        if files[old]!=workers[s.key][old]:raise ValueError('material census differs')
        hits=height.read_hits(meta.parent,json.loads(meta.read_bytes()),*variants['visible_exact'],
                              json.loads(Path(old).read_bytes()))
        samples=[]
        for i in sorted(map(int,e['exact'])):
            r=rows[i];cal=cameras[r['camera_role']]
            mask=unpack(data['masks'][i],shape)
            pixels=sampled_pixels(mask)
            hp,xyz=hits[r['camera_role'],r['frame_index'],e['credits'][i][0]]
            samples.append(dict(i=i,pixels=pixels,cal=cal,
                x=features(mask,pixels,descriptors[i],cal),y=targets(pixels,hp,xyz)))
        m=measured[s.key]
        if files[m['path']]!=m['sha256']:raise ValueError('measurement differs')
        pairs=json.loads(Path(m['path']).read_bytes())['pairs']
        items.append(dict(e=e,shape=shape,coarse=coarse,samples=samples,pairs=pairs))
        print(s.key,'rows',len(samples),'labeled pixels',sum(np.isfinite(r['y']).sum() for r in samples),flush=True)
    if len(items)!=6 or {a['e']['key'][0] for a in items}!={'continuation-00','continuation-02'}:
        raise ValueError('training scope differs')
    return items


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    trained=json.loads(Path(f['calibration_raw']).read_bytes())
    if not trained['gate'] or trained['mode']!=MODE or trained['coupled']:raise ValueError('control differs')
    scale=trained['scale'];cal=trained['calibration'];radius=np.asarray(f['radius'])
    torch.set_num_threads(2);cv2.setNumThreads(1)
    items=load_items(f);out=Path(f['result_path']).parent
    prior_scores={tuple(x['key']):x for x in trained['scores']}
    folds=[]
    for layout in ('continuation-00','continuation-02'):
        train=[a for a in items if a['e']['key'][0]==layout]
        test=[a for a in items if a['e']['key'][0]!=layout]
        model_path=out/(layout+'.pt');checkpoint=out/(layout+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['model_sha256']!=sha256_file(model_path):
                raise ValueError('checkpoint differs')
            fold=saved['fold']
        else:
            if model_path.exists():raise FileExistsError('incomplete model: '+str(model_path))
            fitted=fit(train);net,mean,std,info=fitted
            torch.save(dict(state=net.state_dict(),mean=mean,std=std,info=info),model_path)
            raw=[measure(a,fitted,radius)[0] for a in train]
            margin=expansion(train,raw)
            fold=dict(training_layout=layout,fit=info,expansion=margin.tolist(),cases=[])
            for a in test:
                key=a['e']['key'];b,metrics=measure(a,fitted,radius)
                b+=margin
                exact=settle(a,np.asarray(a['e']['bounds']),scale,cal)
                if json.loads(json.dumps(dict(key=key,**exact['score'])))!=prior_scores[tuple(key)]:
                    raise ValueError('exact-height control replay differs')
                coarse=settle(a,a['coarse'],scale,cal)
                learned=settle(a,b,scale,cal)
                c=dict(key=key,height=metrics,exact=exact,coarse=coarse,learned=learned)
                fold['cases'].append(c)
                print(key,{m:(c[m]['target_supported'],c[m]['unresolved'],
                    c[m]['score'].get('exact_partition'),c[m]['score'].get('actor_interval125'))
                    for m in ('exact','coarse','learned')},flush=True)
            publish(checkpoint,dict(freeze_sha256=digest,model_sha256=sha256_file(model_path),fold=fold))
        folds.append(fold)
    cases=[c for fold in folds for c in fold['cases']];summary={}
    for m in ('exact','coarse','learned'):
        a=[c[m] for c in cases];scores=[c['score'] for c in a if c['score']['scored']]
        counts={k:{n:sum(s[k][n] for s in scores) for n in ('tp','fp','fn')}
                for k in ('actor_interval125','midpoint500')}
        gate=(len(scores)==6 and all(s['exact_partition'] and
              (s['margin'] is None or s['margin']>pc.COST_TOL) for s in scores)
              and all(x==dict(tp=8,fp=0,fn=0) for x in counts.values()))
        summary[m]=dict(gate=gate,scored=len(scores),scores=counts,
            target_supported=sum(c['target_supported'] for c in a),unresolved=sum(c['unresolved'] for c in a),
            exact_partitions=sum(s['exact_partition'] for s in scores))
    if not summary['exact']['gate']:raise ValueError('exact-height control failed')
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],folds=folds,
        summary=summary,decision='observable_height_capacity_qualified' if summary['learned']['gate']
        else 'observable_height_capacity_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
