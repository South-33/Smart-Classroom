"""Matched continuation fine-tune using historical polygon versus exact raster targets.

Only admitted synthetic training frames enter the optimizer. Whole optical families
are held out; they are consumed development evidence, not independent confirmation.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import polygons2masks_overlap

from pipeline.passage.benchmark import mask_observations as observations
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.raster_supervision import historical_polygon, raster_sample
from pipeline.passage.training.source_binding import sha256_file

HELD=('straight-01','straight-03','continuation-01','continuation-03')
ARMS=('polygon','raster')


def split(cohort):
    train=[s for s in cohort.scenes if s.key[0] not in HELD]
    held=[s for s in cohort.scenes if s.key[0] in HELD]
    if len(train)!=18 or len(held)!=12 or {s.key[0] for s in held}!=set(HELD):
        raise ValueError('split scope differs')
    if {s.layout_sha256 for s in train}&{s.layout_sha256 for s in held}:
        raise ValueError('layout leakage')
    return train,held


def truth_frames(s):
    rows,_=observations.source_rows(s.source.folder,s.source.source_sha256)
    manifest=json.loads((s.source.folder/'render-manifest.json').read_bytes())
    by=defaultdict(list)
    for m in manifest['actor_masks']:by[m['role'],m['source_frame']].append(m)
    return rows,by


def visible_masks(s,frame,by):
    masks=[]
    for m in by[frame['role'],frame['source_frame']]:
        raw=cv2.imread(str(s.source.folder/m['path']),cv2.IMREAD_GRAYSCALE)
        if raw is None or raw.shape!=(240,320) or np.any((raw!=0)&(raw!=255)):
            raise ValueError('invalid visible raster')
        if raw.any():masks.append(raw>0)
    masks=np.array(masks,dtype=bool).reshape(-1,240,320)
    if np.any(masks.sum(axis=0)>1):raise ValueError('overlapping truth')
    return masks


def samples(image,masks):
    r=raster_sample(image,masks)
    polys=[p for m in masks if (p:=historical_polygon(m)) is not None]
    n=len(polys)
    if n:
        label,order=polygons2masks_overlap((640,640),polys,downsample_ratio=4)
        boxes=[]
        for j in order:
            p=polys[int(j)];lo=p.min(axis=0);hi=p.max(axis=0)
            boxes.append([*((lo+hi)/1280),*((hi-lo)/640)])
        if np.any(np.array(boxes)[:,2:]<=0):raise ValueError('degenerate historical box')
    else:
        label=np.zeros((160,160),np.uint8);boxes=[]
    p=dict(img=r['img'],masks=torch.from_numpy(label[None]),cls=torch.zeros((n,1)),
           bboxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),batch_idx=torch.zeros(n),
           sem_masks=torch.zeros((160,160),dtype=torch.uint8))
    return {'polygon':p,'raster':r}


def prepare(train,stride):
    dataset={a:[] for a in ARMS};counts=Counter()
    for s in train:
        rows,by=truth_frames(s)
        for f in rows:
            if f['source_frame']%stride:continue
            image=cv2.imread(str(s.source.folder/f['path']),cv2.IMREAD_COLOR)
            a=samples(image,visible_masks(s,f,by))
            for name,b in a.items():
                dataset[name].append(b);counts[name+'_instances']+=len(b['cls'])
            counts['frames']+=1
        print('prepared',s.key,counts['frames'],flush=True)
    return dataset,dict(counts)


def load_model(path,arm,epochs):
    model=YOLO(str(path)).model.float().cuda().train().requires_grad_(True)
    model.args=get_cfg(overrides={'overlap_mask':arm=='polygon','mask_ratio':4 if arm=='polygon' else 2,
                                  'epochs':epochs})
    model.criterion=model.init_criterion()
    return model


def step(model,optimizer,examples):
    # Collator offsets batch_idx in-place; never mutate reusable sample tensors.
    batch=YOLODataset.collate_fn([{**x,'batch_idx':x['batch_idx'].clone()} for x in examples])
    batch={k:v.cuda() for k,v in batch.items()};batch['img']=batch['img'].float()/255
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        loss,items=model.loss(batch)
        loss=loss.sum()/len(examples)
    if not bool(torch.isfinite(loss)):raise ValueError('nonfinite training loss')
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach().cpu()),grad=float(grad.cpu()))


def train_arm(arm,dataset,f,output,digest):
    path=output/(arm+'.pt');receipt=output/(arm+'-training.json')
    if receipt.exists():
        result=json.loads(receipt.read_bytes())
        if result['freeze_sha256']!=digest or sha256_file(path)!=result['model_sha256']:
            raise ValueError('training checkpoint differs')
        return result
    torch.manual_seed(f['seed']);torch.cuda.manual_seed_all(f['seed'])
    model=load_model(Path(f['model']),arm,f['epochs'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=f['lr'],weight_decay=.0005)
    rng=np.random.default_rng(f['seed']);history=[];steps=0
    start=time.perf_counter()
    for epoch in range(f['epochs']):
        order=rng.permutation(len(dataset));losses=[];gradients=[]
        model.train()
        for i in range(0,len(order),f['batch']):
            inds=order[i:i+f['batch']]
            # Do not silently drop a single-item tail from the fixed image scope.
            if len(inds)==1:raise ValueError('single-item tail; freeze batch scope')
            a=step(model,optimizer,[dataset[int(j)] for j in inds])
            steps+=1;losses.append(a['loss']);gradients.append(a['grad'])
            if steps%50==0:print(arm,'step',steps,'loss',round(float(np.mean(losses[-50:])),4),flush=True)
        model.criterion.update()
        item=dict(epoch=epoch+1,mean_loss=float(np.mean(losses)),
                  mean_grad=float(np.mean(gradients)))
        history.append(item);print(arm,item,flush=True)
    del model.criterion
    model=model.eval().cpu().requires_grad_(False)
    # Export an ordinary Ultralytics checkpoint, not a custom inference route.
    torch.save({'model':model,'train_args':dict(task='segment',imgsz=640)},path)
    torch.cuda.empty_cache()
    result=dict(freeze_sha256=digest,model_path=path.as_posix(),model_sha256=sha256_file(path),
                steps=steps,seconds=time.perf_counter()-start,history=history)
    publish(receipt,result)
    return result


def frame_scores(truth,pred):
    """Disjoint truth, purity >=.8 and IoU >=.5 imply unique possible owner."""
    n=len(truth);m=len(pred)
    area=truth.sum(axis=(1,2))
    match=defaultdict(list);merges=0;impure=0
    for j,p in enumerate(pred):
        overlap=np.count_nonzero(truth&p,axis=(1,2))
        parea=int(p.sum())
        if not parea:raise ValueError('empty predicted mask')
        if n:
            shares=overlap/parea
            ious=overlap/(area+parea-overlap)
            merges+=int(np.count_nonzero(overlap/area>=.5)>=2)
            impure+=int(shares.max()<.8)
            owners=np.flatnonzero((shares>=.8)&(ious>=.5))
            if len(owners)>1:raise ValueError('ambiguous pure match')
            if len(owners):match[int(owners[0])].append(j)
        else:impure+=1
    c=Counter(visible=n,matched=len(match),predicted=m,unmatched=m-len(match),
              duplicates=sum(len(v)-1 for v in match.values()),merges=merges,impure=impure,
              empty_fp=m if not n else 0)
    for i,a in enumerate(area):
        groups=['large' if a>=400 else 'small16' if a>=16 else 'tiny']
        if n>=2 and 16<=a<400:groups.append('multi_small16')
        for g in groups:
            c[g+'_truth']+=1;c[g+'_matched']+=int(i in match)
    return c


def score_scene(s,cohort,trained,output):
    baseline=cohort.observations(s);rows,by=truth_frames(s)
    if rows!=baseline['rows']:raise ValueError('source row parity differs')
    data={'control':baseline};cache={}
    for a,t in trained.items():
        d,_,p=observations.observe_verified(s.source.folder,rows,s.source.source_sha256,
                                           Path(t['model_path']),t['model_sha256'],output/'observations')
        data[a]=d;cache[a]=dict(path=p.as_posix(),sha256=sha256_file(p))
    counts={a:Counter() for a in data}
    for i,f in enumerate(rows):
        truth=visible_masks(s,f,by)
        for a,d in data.items():
            pred=[observations.unpack(m,(240,320)) for m in d['masks'][int(d['offsets'][i]):int(d['offsets'][i+1])]]
            counts[a].update(frame_scores(truth,pred))
    return dict(key=s.key,frames=len(rows),counts={a:dict(v) for a,v in counts.items()},caches=cache)


def summarize(cases):
    out={}
    for name in ('all','dense','dense_negative'):
        subset=[c for c in cases if name=='all' or (c['key'][0].startswith('continuation-') and
                    (name=='dense' or c['key'][1]=='negative'))]
        out[name]={}
        for arm in ('control',*ARMS):
            c=Counter()
            for s in subset:c.update(s['counts'][arm])
            out[name][arm]=dict(c)
    return out


def gates(s):
    a=s['all'];r=a['raster'];c=a['control'];p=a['polygon']
    def misses(x):return x['multi_small16_truth']-x['multi_small16_matched']
    return dict(small_gain_control=misses(r)<=.8*misses(c) and misses(c)-misses(r)>=5,
                small_gain_polygon=misses(r)<=.8*misses(p) and misses(p)-misses(r)>=5,
                large_retention=r['large_matched']>=c['large_matched']-max(2,c['large_truth']//100),
                unmatched=r['unmatched']<=c['unmatched'],
                duplicates=r['duplicates']<=c['duplicates'],
                merges=r['merges']<=c['merges'],
                empty=r['empty_fp']<=c['empty_fp'],
                dense_negative=s['dense_negative']['raster']['unmatched']<=s['dense_negative']['control']['unmatched'])


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):raise ValueError('cohort bindings differ')
    train,held=split(cohort)
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    output=Path(f['result_path']).parent
    dataset,counts=prepare(train,f['stride'])
    if counts['frames']!=f['train_frames']:raise ValueError('training frame scope differs')
    if counts['frames']%f['batch']==1:raise ValueError('single-item tail')
    trained={a:train_arm(a,dataset[a],f,output,digest) for a in ARMS}
    del dataset
    # Only now open held development observations and predictions.
    cases=[]
    for s in held:
        c=score_scene(s,cohort,trained,output);cases.append(c)
        print('held',s.key,c['counts'],flush=True)
    summary=summarize(cases);g=gates(summary)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],train_counts=counts,training=trained,
                train_keys=[s.key for s in train],held_keys=[s.key for s in held],summary=summary,gate=g,cases=cases,
                decision='raster_finetune_pass' if all(g.values()) else 'raster_finetune_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary,gate=g,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

