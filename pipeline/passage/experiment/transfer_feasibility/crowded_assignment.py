"""Audit stock task-aligned positives on exact frozen inference candidates.

The one-to-one rule is a counterfactual on the deployed one-to-many tensors,
not a replay of the separately trained branch. All truth is synthetic audit only.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import inspect_scene, assert_observation_parity
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import box, best, candidate_scope, decode, quality, xyxy
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import truth_frames, visible_masks
from pipeline.passage.training.source_binding import sha256_file


def grid():
    strides=torch.tensor([8.,16.,32.])
    feats=[torch.empty(1,1,480//int(s),640//int(s)) for s in strides]
    points,step=make_anchors(feats,strides,.5)
    return points*step


def reserve(eligible,owned,metric):
    """Maximum-cardinality unique positives, prefer owned pixels then alignment.

    Augmenting paths allow earlier targets to move rather than starve a neighbor.
    No forced assignment when the stock positive-metric pool is empty.
    """
    order=[]
    for e,o,m in zip(eligible,owned,metric,strict=True):
        ids=np.flatnonzero(e)
        order.append(ids[np.lexsort((ids,-m[ids],-o[ids].astype(int)))].tolist())
    owner={}
    def visit(i,seen):
        for j in order[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in sorted(range(len(order)),key=lambda i:(len(order[i]),i)):
        visit(i,set())
    return {i:j for j,i in owner.items()}


def stock(candidates,truth,points,assigner):
    n=len(truth)
    scores=torch.from_numpy(candidates[:,4:5])[None]
    boxes=torch.from_numpy(xyxy(candidates))[None]
    gt=torch.from_numpy(np.stack([box(m)*2 for m in truth]).astype(np.float32))[None]
    labels=torch.zeros(1,n,1);valid=torch.ones(1,n,1,dtype=torch.bool)
    # Actual installed training assigner, on frozen eval predictions and exact boxes.
    _,_,weights,fg,idx=assigner(scores,boxes,points,labels,gt,valid)
    with torch.no_grad():
        pos,metric,overlap=assigner.get_pos_mask(scores,boxes,labels,gt,points,valid)
        eligible=assigner.select_candidates_in_gts(points,gt,valid)
    return dict(assigned=[np.flatnonzero((fg[0]&(idx[0]==i)).numpy()) for i in range(n)],
                weights=weights[0,:,0].numpy(),pre=pos[0].numpy().astype(bool),
                metric=metric[0].numpy(),overlap=overlap[0].numpy(),eligible=eligible[0].numpy())


def frame_audit(frame,truth,points,assigners):
    normal=[obs.unpack(m,frame.original_hw) for m in frame.masks]
    branches={name:stock(frame.candidates,truth,points,a) for name,a in assigners.items()}
    m=branches['many']
    native=(points.numpy()/2).astype(int)
    owned=truth[:,native[:,1],native[:,0]]
    r=reserve(m['eligible']&(m['metric']>0),owned,m['metric'])
    owned_only=reserve(m['eligible']&(m['metric']>0)&owned,owned,m['metric'])
    candidates=set(r.values())
    for branch in branches.values():
        for ids in branch['assigned']:candidates.update(ids.tolist())
    baseline=[best(t,normal) for t in truth]
    # Same fixed raw subset from prior prototype audit, plus actual stock positives.
    raw_ids={}
    for i,t in enumerate(truth):
        if not baseline[i]['match']:
            ids,_=candidate_scope(frame.candidates,t,box(t))
            raw_ids[i]=ids;candidates.update(ids.tolist())
    ids=np.array(sorted(candidates),dtype=int)
    proto=torch.as_tensor(frame.prototypes,device='cuda')
    decoded=decode(proto,frame.candidates[ids,5:],xyxy(frame.candidates[ids]),frame.input_hw)
    index={j:k for k,j in enumerate(ids)}
    details=[]
    for i,t in enumerate(truth):
        q,p=quality(t,decoded);good=(q>=.5)&(p>=.8)
        def candidate(j):
            k=index[j]
            return dict(id=int(j),score=float(frame.candidates[j,4]),iou=float(q[k]),purity=float(p[k]),match=bool(good[k]),owned=bool(owned[i,j]))
        rec=dict(baseline=baseline[i]['match'],area=int(t.sum()),visible_actors=len(truth),
                 components=int(cv2.connectedComponents(t.astype(np.uint8),connectivity=8)[0]-1),
                 eligible=int(m['eligible'][i].sum()),owned_eligible=int((m['eligible'][i]&owned[i]).sum()),
                 reserve=candidate(r[i]) if i in r else None,owned_reserve=i in owned_only,
                 raw_support=any(good[index[j]] for j in raw_ids.get(i,[])),
                 branches={})
        for name,b in branches.items():
            assigned=b['assigned'][i]
            rec['branches'][name]=dict(positives=len(assigned),positive_weight=int((b['weights'][assigned]>0).sum()),
                weight_max=float(b['weights'][assigned].max()) if len(assigned) else 0.,
                weight_sum=float(b['weights'][assigned].sum()),
                owned=int(owned[i,assigned].sum()),pre=int(b['pre'][i].sum()),
                contested=int((b['pre'][i]&(b['pre'].sum(axis=0)>1)).sum()),
                pure=int(sum(good[index[j]] for j in assigned)),
                best_score=max((float(frame.candidates[j,4]) for j in assigned),default=0.),
                candidates=[candidate(j) for j in assigned])
        details.append(rec)
    # Pure mask matching implies unique possible owner because truth is disjoint.
    return details


def tally(c,rec):
    b=rec['baseline'];m=rec['branches']['many'];one=rec['branches']['one_rule']
    c.update(visible=1,baseline=int(b),missed=int(not b),many_assigned=int(m['positives']>0),
             many_positive_weight=int(m['positive_weight']>0),many_effective=int(m['weight_max']>=.1),
             many_owned=int(m['owned']>0),many_pure=int(m['pure']>0),
             many_contested=int(m['contested']>0),many_starved=int(m['positive_weight']==0),
             one_assigned=int(one['positives']>0),one_effective=int(one['weight_max']>=.1),
             one_pure=int(one['pure']>0),reserve=int(rec['reserve'] is not None),
             owned_reserve=int(rec['owned_reserve']),reserve_pure=int(bool(rec['reserve'] and rec['reserve']['match'])))
    if not b:
        c.update(missed_many_assigned=int(m['positives']>0),missed_many_positive_weight=int(m['positive_weight']>0),
                 missed_many_effective=int(m['weight_max']>=.1),missed_many_owned=int(m['owned']>0),
                 missed_many_pure=int(m['pure']>0),missed_many_contested=int(m['contested']>0),
                 missed_one_assigned=int(one['positives']>0),missed_one_effective=int(one['weight_max']>=.1),
                 missed_one_pure=int(one['pure']>0),missed_reserve=int(rec['reserve'] is not None),
                 missed_owned_reserve=int(rec['owned_reserve']),missed_reserve_pure=int(bool(rec['reserve'] and rec['reserve']['match'])),
                 missed_raw_support=int(rec['raw_support']),
                 missed_starved_rescued=int(m['positive_weight']==0 and rec['reserve'] is not None),
                 missed_pure_outside_many=int(not m['pure'] and rec['raw_support']))


def inspect(cohort,s,f,digest,output,points,assigners):
    checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
    data=cohort.observations(s)
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_bytes())
        if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
            raise ValueError('checkpoint binding differs')
        return saved['case']
    rows,by=truth_frames(s)
    if rows!=data['rows']:raise ValueError('source row parity differs')
    stats={};details=[];frames=0;empty=0;empty_fp=0
    for frame in inspect_scene(s.source.folder,rows,s.source.source_sha256,Path(f['model']),cohort.model_sha256):
        assert_observation_parity(frame,data);frames+=1
        if frame.input_hw!=(480,640) or frame.original_hw!=(240,320) or frame.prototypes.shape!=(32,120,160) or frame.candidates.shape!=(6300,37):
            raise ValueError('inspection geometry differs')
        truth=visible_masks(s,frame.row,by)
        if not len(truth):
            empty+=1;empty_fp+=len(frame.masks);continue
        for i,rec in enumerate(frame_audit(frame,truth,points,assigners)):
            a=rec['area'];multi=rec['visible_actors']>=2
            groups=['all','tiny' if a<16 else 'small16' if a<400 else 'large',
                    'multi' if multi else 'single','disconnected' if rec['components']>1 else 'connected']
            if multi and 16<=a<400:groups.append('multi_small16')
            if multi and a>=16:groups.append('multi_16plus')
            for g in groups:tally(stats.setdefault(g,Counter()),rec)
            if not rec['baseline'] or not rec['branches']['many']['positive_weight']:
                details.append(dict(frame=frame.index,truth_index=i,**rec))
    case=dict(key=s.key,frames=frames,empty=empty,empty_fp=empty_fp,stats={k:dict(v) for k,v in stats.items()},details=details)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=case))
    return case


def summarize(cases):
    out={}
    for scope in ('all','dense','dense_negative'):
        selected=[c for c in cases if scope=='all' or (c['key'][0].startswith('continuation-') and (scope=='dense' or c['key'][1]=='negative'))]
        stats={}
        for c in selected:
            for k,v in c['stats'].items():stats.setdefault(k,Counter()).update(v)
        out[scope]=dict(scenes=len(selected),frames=sum(c['frames'] for c in selected),
                        empty=sum(c['empty'] for c in selected),empty_fp=sum(c['empty_fp'] for c in selected),
                        stats={k:dict(v) for k,v in stats.items()})
    return out


def decide(summary):
    a=summary['all']['stats']['all'];m=summary['all']['stats']['multi_small16']
    if (summary['all']['scenes'],summary['all']['frames'],a['visible'],a['baseline'],m['missed'])!=(30,5756,5764,5555,118):
        raise ValueError('prior capacity parity differs')
    # Decide between absence of useful positives and poor predicted coefficients.
    starved=m['missed']-m['missed_many_positive_weight']
    g=dict(assignment_starvation=4*starved>=m['missed'],
           reservation_recovers=m['missed_starved_rescued']>=10 and 5*m['missed_starved_rescued']>=m['missed'],
           effective_positive_coverage=10*m['missed_many_effective']>=9*m['missed'],
           poor_assigned_masks=2*m['missed_many_pure']<m['missed'])
    decision='prioritize_coverage_assignment' if g['assignment_starvation'] and g['reservation_recovers'] else (
        'prioritize_coefficient_quality' if g['effective_positive_coverage'] and g['poor_assigned_masks'] else 'mixed_assignment_quality_deficit')
    return decision,g


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):raise ValueError('cohort bindings differ')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    points=grid()
    assigners={'many':TaskAlignedAssigner(topk=10,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32]),
               'one_rule':TaskAlignedAssigner(topk=7,topk2=1,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32])}
    output=Path(f['result_path']).parent;cases=[]
    for s in cohort.scenes:
        c=inspect(cohort,s,f,digest,output,points,assigners);cases.append(c)
        print(s.key,c['stats'].get('multi_small16',{}),flush=True)
    summary=summarize(cases);decision,g=decide(summary)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=g,cases=cases,decision=decision)
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary,gate=g,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

