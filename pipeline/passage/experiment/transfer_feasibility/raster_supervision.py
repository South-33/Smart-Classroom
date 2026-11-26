"""Audit nominal historical polygon supervision against exact visible raster labels.

The audit uses all admitted corrected synthetic camera frames, not selected
misses. The raster smoke uses the installed segmentation criterion unchanged.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import polygons2masks_overlap
from ultralytics.utils.ops import resample_segments

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.training.source_binding import sha256_file


def historical_polygon(mask):
    """Historical min64 and largest simplified contour, serialized at six decimals."""
    if mask.sum()<64:return None
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:return None
    c=max(contours,key=cv2.contourArea)
    if len(c)<3:return None
    p=cv2.approxPolyDP(c,.005*max(cv2.arcLength(c,True),1.),True).reshape(-1,2)
    if len(p)<3:return None
    h,w=mask.shape
    p=np.array([[float(f'{x/w:.6f}'),float(f'{y/h:.6f}')] for x,y in p],np.float32)
    return resample_segments([p])[0]*np.array([640,480],np.float32)+np.array([0,80],np.float32)


def historical_rasters(masks):
    """Nominal 640 square letterbox, library overlap/ratio4; no augmentation."""
    labels=[(i,p) for i,m in enumerate(masks) if (p:=historical_polygon(m)) is not None]
    result=np.zeros_like(masks)
    if not labels:return result,set()
    combined,order=polygons2masks_overlap((640,640),[p for i,p in labels],downsample_ratio=4)
    for k,j in enumerate(order):
        i=labels[int(j)][0]
        result[i]=cv2.resize((combined[20:140]==k+1).astype(np.uint8),(320,240),interpolation=cv2.INTER_NEAREST)>0
    return result,{i for i,p in labels}


def raster_sample(image,masks):
    """Exact disjoint per-instance native raster, padded to model aspect ratio.

    320x240 source -> 640x640 input, masks at 320x320 (ratio2).
    Preserve every nonempty visible instance, including disconnected pixels.
    """
    if image.shape!=(240,320,3) or masks.ndim!=3 or masks.shape[1:]!=(240,320):
        raise ValueError('unexpected native shape')
    if np.any(masks.sum(axis=0)>1):raise ValueError('overlapping visible truth')
    masks=masks[masks.any(axis=(1,2))]
    padded=np.pad(masks,((0,0),(40,40),(0,0)))
    boxes=[]
    for m in padded:
        y,x=np.nonzero(m);x1,x2=x.min(),x.max()+1;y1,y2=y.min(),y.max()+1
        boxes.append([(x1+x2)/640,(y1+y2)/640,(x2-x1)/320,(y2-y1)/320])
    rgb=cv2.copyMakeBorder(cv2.resize(image,(640,480)),80,80,0,0,cv2.BORDER_CONSTANT,value=(114,114,114))
    n=len(boxes)
    return dict(img=torch.from_numpy(np.ascontiguousarray(rgb[:,:,::-1].transpose(2,0,1))),
                masks=torch.from_numpy(padded.astype(np.uint8)),
                cls=torch.zeros((n,1)),bboxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),
                batch_idx=torch.zeros(n),sem_masks=torch.zeros((320,320),dtype=torch.uint8))


def iou(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))


def audit_scene(cohort,s,smoke):
    data=cohort.observations(s);credit=cohort.audit(s,data)
    manifest=json.loads((s.source.folder/'render-manifest.json').read_bytes())
    clock=defaultdict(list)
    for m,v in zip(manifest['actor_masks'],credit['visible'],strict=True):
        clock[m['role'],m['source_frame']].append((m,v))
    stats=defaultdict(Counter);details=[]
    for f,r in enumerate(data['rows']):
        entries=clock[r['role'],r['source_frame']]
        masks=[];names=[]
        for m,v in entries:
            raw=cv2.imread(str(s.source.folder/m['path']),cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape!=(240,320) or np.any((raw!=0)&(raw!=255)) or bool(raw.any())!=v:
                raise ValueError('invalid visible truth')
            if v:masks.append(raw>0);names.append(m['actor_id'])
        masks=np.array(masks,dtype=bool).reshape(-1,240,320)
        if np.any(masks.sum(axis=0)>1):raise ValueError('overlap truth')
        old,labeled=historical_rasters(masks)
        ids=range(int(data['offsets'][f]),int(data['offsets'][f+1]))
        preds=[unpack(data['masks'][i],(240,320)) for i in ids]
        union=np.logical_or.reduce(preds) if preds else np.zeros((240,320),bool)
        stats['frames']['total']+=1
        stats['frames']['empty']+=int(not len(masks))
        stats['frames']['multi']+=int(len(masks)>=2)
        stats['frames']['empty_with_prediction']+=int(not len(masks) and bool(preds))
        if not len(masks) and 'empty' not in smoke:
            smoke['empty']=(s.key,r['role'],r['source_frame'],r['path'],s.source.folder,masks)
        for i,m in enumerate(masks):
            area=int(m.sum());components=int(cv2.connectedComponents(m.astype(np.uint8),connectivity=8)[0]-1)
            bin_='1-15' if area<16 else '16-63' if area<64 else '64-399' if area<400 else '400+'
            major=any(credit['credits'][j][0]==names[i] and credit['credits'][j][1]>=.8 for j in ids)
            good=any(credit['credits'][j][0]==names[i] and credit['credits'][j][1]>=.8 and iou(m,p)>=.5 for j,p in zip(ids,preds))
            old_iou=iou(m,old[i]);coverage=float((m&union).sum()/area)
            c=Counter(visible=1,majority=int(major),good=int(good),old_label=int(i in labeled),
                      old_iou50=int(old_iou>=.5),multi_component=int(components>1),
                      missed_majority=int(not major),missed_majority_label_loss=int(not major and old_iou<.5),
                      missed_quality=int(not good),missed_quality_label_loss=int(not good and old_iou<.5),
                      missed_majority_union_half=int(not major and coverage>=.5))
            for k in ('all',bin_, 'multi_visible' if len(masks)>=2 else 'single_visible',
                      'multi_component' if components>1 else 'single_component'):
                stats[k].update(c)
            if area>=16 and len(masks)>=2:
                stats['deciding_multi_16plus'].update(c)
            if not major:
                details.append(dict(frame=f,actor=names[i],area=area,components=components,visible_actors=len(masks),
                                    old_label=i in labeled,old_iou=old_iou,union_coverage=coverage))
            if s.cohort=='dense' and len(masks)>=2 and 16<=area<400 and components>1 and 'small_multi' not in smoke:
                smoke['small_multi']=(s.key,r['role'],r['source_frame'],r['path'],s.source.folder,masks)
    return dict(key=s.key,stats={k:dict(v) for k,v in stats.items()},missing_majority=details)


def smoke_loss(model_path,frames):
    samples=[];metadata=[]
    for name in ('small_multi','empty'):
        key,role,t,path,folder,masks=frames[name]
        image=cv2.imread(str(folder/path),cv2.IMREAD_COLOR)
        sample=raster_sample(image,masks)
        # Exact raster labels really reach the collator, no polygon conversion.
        assert np.array_equal(sample['masks'].numpy()[:,40:280],masks)
        samples.append(sample)
        metadata.append(dict(key=key,role=role,tick=t,areas=[int(m.sum()) for m in masks]))
    batch=YOLODataset.collate_fn(samples)
    batch={k:v.cuda() for k,v in batch.items()}
    batch['img']=batch['img'].float()/255
    model=YOLO(str(model_path)).model.float().cuda().train().requires_grad_(True)
    model.args=get_cfg(overrides={'overlap_mask':False,'mask_ratio':2})
    model.criterion=model.init_criterion()
    branches={'one2many':model.criterion.one2many,'one2one':model.criterion.one2one} if hasattr(model.criterion,'one2many') else {'single':model.criterion}
    assigned={}
    for name,branch in branches.items():
        original=branch.get_assigned_targets_and_loss
        def capture(preds,batch,original=original,name=name):
            result=original(preds,batch)
            fg,idx,*_=result[0]
            assigned[name]=[sorted(set(int(v) for v in ids[mask].detach().cpu().tolist())) for ids,mask in zip(idx,fg)]
            return result
        branch.get_assigned_targets_and_loss=capture
    loss,items=model.loss(batch)
    loss=loss.sum()
    loss.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    finite=bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in gradients)
    head_grads=[p.grad for p in model.model[-1].parameters() if p.grad is not None]
    nonzero=sum(bool(torch.count_nonzero(g)) for g in head_grads)
    return dict(frames=metadata,loss=float(loss.detach().cpu()),loss_items={k:float(v.cpu()) for k,v in items.items()},
                finite=finite,nonzero_head_gradient_tensors=nonzero,assigned=assigned,
                expected_targets=list(range(len(samples[0]['masks']))),
                all_targets_assigned=all(a[0]==list(range(len(samples[0]['masks']))) and not a[1] for a in assigned.values()),
                native_raster_shape=list(batch['masks'].shape),checkpoint_written=False)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if len(cohort.scenes)!=30 or any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):
        raise ValueError('cohort bindings differ')
    cv2.setNumThreads(1);torch.manual_seed(20261126)
    smoke={};cases=[];summary=defaultdict(Counter)
    for s in cohort.scenes:
        c=audit_scene(cohort,s,smoke);cases.append(c)
        for k,v in c['stats'].items():summary[k].update(v)
        print(s.key,c['stats']['all'],flush=True)
    measured=smoke_loss(Path(f['model']),smoke)
    m=summary['deciding_multi_16plus']
    gates=dict(scope=len(cases)==30 and summary['frames']['total']==5756,
               material=m['missed_majority_label_loss']>=20 and 10*m['missed_majority_label_loss']>=m['missed_majority'],
               raster_loss=measured['finite'] and measured['nonzero_head_gradient_tensors']>0,
               target_assignment=measured['all_targets_assigned'])
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary={k:dict(v) for k,v in summary.items()},
                smoke=measured,gate=gates,cases=cases,
                decision='raster_supervision_qualifies' if all(gates.values()) else 'raster_supervision_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=result['summary'],smoke=measured,gate=gates,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

