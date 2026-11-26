"""Local candidate-conditioned residual on a frozen detector and prototype basis.

Fit only on synthetic stock positives. Raw support and selected observations
share exactly the original candidate geometry, score and NMS selection.
"""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics import YOLO

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.coefficient_candidate_audit import missed_targets
from pipeline.passage.experiment.transfer_feasibility.coefficient_learning import (
    HW, batch, dataset, read, load, frozen_digest, forward, native_logits, balanced_terms,
)
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import (
    InspectionPredictor, FrameInspection, batch_indices, normal_arrays, assert_observation_parity,
)
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    best, box, candidate_scope, decode, xyxy,
)
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import (
    split, truth_frames, visible_masks, frame_scores,
)
from pipeline.passage.training.source_binding import sha256_file

ARMS = ('anchor', 'local')
LEVELS = ((64,60,80,8),(128,30,40,16),(256,15,20,32))
GRID = 5
WIDTH = 256 + 32 + 8 + 3 + 32*GRID*GRID


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(WIDTH,128), nn.SiLU(), nn.Linear(128,32))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, descriptor, coeff):
        return coeff + self.net(descriptor)


def descriptor(feats, proto, raw, ids, local):
    """Anchor feature and ROI grid in detector coordinates, without truth.

    Layer-normalize the feature groups independently. No actor, layout, time,
    camera role or absolute position input. The predicted box scale and offset
    relative to the candidate anchor are part of the query.
    """
    if tuple(tuple(x.shape) for x in feats)!=tuple((c,h,w) for c,h,w,_ in LEVELS):
        raise ValueError('feature geometry differs')
    if proto.shape!=(32,120,160) or raw.shape!=(6300,37):
        raise ValueError('candidate geometry differs')
    n = len(ids)
    device = raw.device
    features = raw.new_zeros(n,256)
    anchor = raw.new_zeros(n,2)
    stride = raw.new_zeros(n,1)
    level = raw.new_zeros(n,3)
    start = 0
    for k,(c,h,w,s) in enumerate(LEVELS):
        ix = (ids>=start)&(ids<start+h*w)
        j = ids[ix]-start
        features[ix,:c] = F.layer_norm(feats[k].reshape(c,-1)[:,j].T,(c,))
        anchor[ix] = torch.stack(((j%w+.5)*s,(j//w+.5)*s),dim=1)
        stride[ix] = s
        level[ix,k] = 1
        start += h*w
    q = raw[ids]
    wh = q[:,2:4].clamp_min(1)
    offset = (anchor-q[:,:2])/wh
    geom = torch.cat((offset,torch.log(wh/stride),torch.log(wh/raw.new_tensor([640,480])),
                      q[:,4:5],torch.log2(stride/8)),dim=1)
    if local:
        t = (torch.arange(GRID,device=device,dtype=raw.dtype)+.5)/GRID-.5
        y,x = torch.meshgrid(t,t,indexing='ij')
        offsets = torch.stack((x.flatten(),y.flatten()),dim=1)
        points = q[:,None,:2]+wh[:,None]*offsets
        grid = points/raw.new_tensor([640,480])*2-1
        samples = F.grid_sample(proto[None],grid[None],mode='bilinear',
                                padding_mode='border',align_corners=False)[0].permute(1,2,0).reshape(n,-1)
        samples = F.layer_norm(samples,(32*GRID*GRID,))
    else:
        samples = raw.new_zeros(n,32*GRID*GRID)
    return torch.cat((features,F.layer_norm(q[:,5:],(32,)),geom,level,samples),dim=1)


def refined(head, arm, feats, proto, raw, ids):
    if not len(ids):
        return raw.new_empty(0,32)
    return head(descriptor(feats,proto,raw,ids,arm=='local'),raw[ids,5:])


def fit_loss(head, arm, b, out):
    p,proto,fg,ids,_,boxes,raw = out
    terms = []
    for i in range(len(proto)):
        j = torch.where(fg[i])[0]
        if len(j):
            coeff = refined(head,arm,[x[i] for x in p['feats']],proto[i],raw[i].T,j)
            logits,support = native_logits(proto[i],coeff,boxes[i,j])
            terms.extend(balanced_terms(logits,support,b['masks'][b['batch_idx']==i],ids[i,j]))
    return torch.stack(terms).mean() if terms else sum(p.sum()*0 for p in head.parameters())


def frozen_model(path):
    m,c = load(path)
    m.requires_grad_(False)
    return m,c


def train_arm(arm, refs, f, output, digest):
    path = output/(arm+'.pt')
    receipt = output/(arm+'-training.json')
    if receipt.exists():
        r = json.loads(receipt.read_bytes())
        if r['freeze_sha256']!=digest or sha256_file(path)!=r['model_sha256']:
            raise ValueError('training checkpoint differs')
        return r
    model,criterion = frozen_model(f['model'])
    frozen = frozen_digest(model)
    torch.manual_seed(f['seed'])
    head = Residual().cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=f['lr'],weight_decay=.0005)
    rng = np.random.default_rng(f['seed'])
    history = []
    steps = 0
    start = time.perf_counter()
    for _ in range(f['epochs']):
        order = rng.permutation(len(refs))
        values = []
        for i in range(0,len(order),f['batch']):
            b = batch([read(refs[j]) for j in order[i:i+f['batch']]])
            with torch.no_grad():
                out = forward(model,b,criterion)
            opt.zero_grad(set_to_none=True)
            loss = fit_loss(head,arm,b,out)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite residual loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True)
            opt.step()
            values.append((float(loss.detach()),float(grad)))
            steps += 1
            if steps%32==0:
                print(arm,steps,np.mean(values,axis=0).tolist(),flush=True)
        history.append(np.mean(values,axis=0).tolist())
    if frozen_digest(model)!=frozen:
        raise ValueError('original model changed')
    torch.save(head.cpu().state_dict(),path)
    result = dict(freeze_sha256=digest,model_path=path.as_posix(),model_sha256=sha256_file(path),
                  frozen_sha256=frozen,steps=steps,history=history,seconds=time.perf_counter()-start,
                  trainable=sum(p.numel() for p in head.parameters()))
    publish(receipt,result)
    return result


def selected_ids(raw, selected):
    """Recover exact raw candidate indices from pre-mutation stock NMS rows."""
    ids = []
    boxes = xyxy(raw)
    for row in selected:
        matches = np.flatnonzero((raw[:,4]==row[4]) & (raw[:,5:]==row[6:]).all(1) &
                                 (boxes==row[:4]).all(1))
        if len(matches)!=1:
            raise ValueError('stock selected candidate identity is not unique')
        ids.append(int(matches[0]))
    return np.array(ids,dtype=np.int64)


class QueryInspection(InspectionPredictor):
    def postprocess(self,preds,img,orig_imgs):
        p = preds[1]
        p = p.get('one2many',p)
        self.inspection['features'] = tuple(x.detach() for x in p['feats'])
        return super().postprocess(preds,img,orig_imgs)


def inspect(s, rows, model_path, model_sha):
    verified,_ = obs.source_rows(s.source.folder,s.source.source_sha256)
    if verified!=rows or sha256_file(Path(model_path))!=model_sha:
        raise ValueError('inspection binding differs')
    model = YOLO(str(model_path),task='segment')
    capture = {}
    for indices in batch_indices(rows):
        capture.clear()
        results = model.predict(source=[str(s.source.folder/rows[i]['path']) for i in indices],
                                predictor=partial(QueryInspection,inspection=capture),**obs.SETTINGS)
        if capture['input_hw']!=HW:
            raise ValueError('rectangular inference geometry differs')
        if len(results)!=len(indices) or len(capture['candidates'])!=len(indices):
            raise ValueError('inspection frame coverage differs')
        for j,(i,r) in enumerate(zip(indices,results,strict=True)):
            if Path(r.path).resolve()!=(s.source.folder/rows[i]['path']).resolve():
                raise ValueError('inspection frame order differs')
            masks,boxes,confidence = normal_arrays(r)
            frame = FrameInspection(i,rows[i],capture['input_hw'],tuple(r.orig_shape),
                                    capture['prototypes'][j],capture['candidates'][j],capture['selected'][j],
                                    masks,boxes,confidence)
            yield frame,tuple(x[j] for x in capture['features'])


def decode_ids(head,arm,frame,feats,ids):
    with torch.inference_mode():
        proto = torch.as_tensor(frame.prototypes,device='cuda')
        raw = torch.as_tensor(frame.candidates,device='cuda')
        j = torch.as_tensor(ids,device='cuda',dtype=torch.long)
        coeff = refined(head,arm,feats,proto,raw,j).cpu().numpy()
        return decode(proto,coeff,xyxy(frame.candidates[ids]),frame.input_hw)


def preflight(model_path, cohort, refs):
    chosen = {}
    for ref in refs:
        x = read(ref)
        area = x['masks'].sum((1,2))
        if len(area)==0 and 'empty' not in chosen:
            chosen['empty'] = (ref,x)
        if len(area)>=2 and ((area>=16)&(area<400)).any() and 'crowded' not in chosen:
            chosen['crowded'] = (ref,x)
        if len(chosen)==2:
            break
    b = batch([chosen['crowded'][1],chosen['empty'][1]])
    model,criterion = frozen_model(model_path)
    before = frozen_digest(model)
    with torch.no_grad():
        out = forward(model,b,criterion)
    p,proto,fg,_,_,_,raw = out
    j = torch.where(fg[0])[0]
    if not len(j) or fg[1].any():
        raise ValueError('preflight positive scope differs')
    result = {}
    for arm in ARMS:
        torch.manual_seed(20261126)
        head = Residual().cuda()
        coeff = refined(head,arm,[x[0] for x in p['feats']],proto[0],raw[0].T,j)
        if not torch.equal(coeff,raw[0].T[j,5:]):
            raise ValueError('zero residual differs')
        opt = torch.optim.AdamW(head.parameters(),lr=.0002,weight_decay=.0005)
        loss = fit_loss(head,arm,b,out)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True)
        opt.step()
        after = refined(head,arm,[x[0] for x in p['feats']],proto[0],raw[0].T,j)
        if grad<=0 or torch.equal(coeff,after) or frozen_digest(model)!=before:
            raise ValueError('residual gradient or frozen invariance failure')
        result[arm] = dict(loss=float(loss.detach()),grad=float(grad),positive_count=int(len(j)),
                           zero_residual_parity=True,changed_coefficients=True,frozen_sha256=before)
    # Check the exact stock predictor path, including selected identity and native decoding.
    s,f,_ = chosen['crowded'][0]
    rows,_ = truth_frames(s)
    data = cohort.observations(s)
    zero = Residual().cuda().eval()
    for frame,feats in inspect(s,rows,model_path,cohort.model_sha256):
        if frame.row!=f:
            continue
        assert_observation_parity(frame,data)
        ids = selected_ids(frame.candidates,frame.selected)
        masks = decode_ids(zero,'local',frame,feats,ids)
        packed = np.asarray([obs.pack(m) for m in masks if m.any()],dtype=np.uint8).reshape(-1,9600)
        if not np.array_equal(packed,frame.masks):
            raise ValueError('stock predictor zero-residual mask parity differs')
        result['predictor'] = dict(selected=len(ids),observation_parity=True,zero_mask_parity=True,
                                   scene=s.key,frame=frame.index)
        break
    if 'predictor' not in result:
        raise ValueError('missing preflight frame')
    return result


def score_scene(s, cohort, heads, targets, f, output, digest, trained):
    checkpoint = output/'scenes'/s.key[0]/(s.key[1]+'.json')
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        if saved['freeze_sha256']!=digest or saved['training']!=trained:
            raise ValueError('scene checkpoint differs')
        return saved['case']
    rows,by = truth_frames(s)
    data = cohort.observations(s)
    if rows!=data['rows']:
        raise ValueError('source clock differs')
    wanted = defaultdict(list)
    for d in targets:
        wanted[d['frame']].append(d)
    counts = {a:Counter() for a in ('control',*ARMS)}
    details = []
    for frame,feats in inspect(s,rows,f['model'],cohort.model_sha256):
        assert_observation_parity(frame,data)
        truth = visible_masks(s,frame.row,by)
        ids = selected_ids(frame.candidates,frame.selected)
        normal = [obs.unpack(m,frame.original_hw) for m in frame.masks]
        counts['control'].update(frame_scores(truth,normal))
        selected = {}
        for arm,head in heads.items():
            masks = decode_ids(head,arm,frame,feats,ids)
            selected[arm] = [m for m in masks if m.any()]
            counts[arm].update(frame_scores(truth,selected[arm]))
        for d in wanted[frame.index]:
            gt = truth[d['truth_index']]
            if gt.sum()!=d['area'] or len(truth)!=d['visible_actors']:
                raise ValueError('truth scope differs')
            assigned = [c['id'] for c in d['branches']['many']['candidates']]
            scope,_ = candidate_scope(frame.candidates,gt,box(gt))
            raw_ids = np.union1d(assigned,scope).astype(np.int64)
            control = bool(d['branches']['many']['pure'] or d['raw_support'])
            rec = dict(frame=frame.index,truth_index=d['truth_index'],control=control,arms={})
            for arm,head in heads.items():
                raw_masks = decode_ids(head,arm,frame,feats,raw_ids)
                rec['arms'][arm] = dict(raw=best(gt,raw_masks)['match'],
                                       above=best(gt,raw_masks[frame.candidates[raw_ids,4]>.25])['match'],
                                       selected=best(gt,selected[arm])['match'])
            details.append(rec)
    if len(details)!=len(targets):
        raise ValueError('raw target coverage differs')
    c = dict(key=s.key,frames=len(rows),counts={a:dict(v) for a,v in counts.items()},targets=details)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    publish(checkpoint,dict(freeze_sha256=digest,training=trained,case=c))
    return c


def summarize(cases):
    result = {}
    for scope in ('all','dense_negative'):
        subset = [c for c in cases if scope=='all' or (c['key'][0].startswith('continuation-') and c['key'][1]=='negative')]
        result[scope] = {}
        for arm in ('control',*ARMS):
            n = Counter()
            for c in subset:
                n.update(c['counts'][arm])
            result[scope][arm] = dict(n)
    details = [d for c in cases for d in c['targets']]
    result['raw'] = dict(targets=len(details),control=sum(d['control'] for d in details))
    for arm in ARMS:
        result['raw'][arm] = dict(qualifying=sum(d['arms'][arm]['raw'] for d in details),
                                 above=sum(d['arms'][arm]['above'] for d in details),
                                 selected=sum(d['arms'][arm]['selected'] for d in details),
                                 new=sum(d['arms'][arm]['raw'] and not d['control'] for d in details),
                                 lost=sum(d['control'] and not d['arms'][arm]['raw'] for d in details))
    return result


def irreversible(summary, arm, limits):
    c = summary['all'][arm]
    n = summary['dense_negative'][arm]
    raw = summary['raw']
    r = raw[arm]
    return {**{k:c.get(k,0)>limits[k] for k in ('unmatched','duplicates','merges','empty_fp')},
            'dense_negative':n.get('unmatched',0)>limits['dense_negative'],
            'raw_gain':r['qualifying']+40-raw['targets']<23,
            'raw_loss':r['lost']>0}


def gates(summary, arm, limits, complete):
    bad = irreversible(summary,arm,limits)
    r = summary['raw'][arm]
    c = summary['all'][arm]
    return dict(scope=complete and summary['raw']['targets']==40,
                raw_gain=r['qualifying']>=23,raw_no_loss=r['lost']==0,
                small_gain=c.get('multi_small16_matched',0)>=223,
                large_retention=c.get('large_matched',0)>=1477,
                **{k:not bad[k] for k in ('unmatched','duplicates','merges','empty_fp','dense_negative')})


def run(path):
    f = json.loads(path.read_bytes())
    digest = sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:
            raise ValueError('binding differs: '+p)
    cohort = NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):
        raise ValueError('cohort bindings differ')
    train,held = split(cohort)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    refs = dataset(train,f['stride'])
    if len(refs)!=f['train_frames']:
        raise ValueError('training scope differs')
    output = Path(f['result_path']).parent
    trained = {a:train_arm(a,refs,f,output,digest) for a in ARMS}
    if trained['anchor']['frozen_sha256']!=trained['local']['frozen_sha256']:
        raise ValueError('frozen arms differ')
    heads = {}
    for arm,t in trained.items():
        head = Residual().cuda().eval()
        head.load_state_dict(torch.load(t['model_path'],weights_only=True))
        heads[arm] = head
    crowded = json.loads(Path(f['crowded_raw']).read_bytes())
    targets = missed_targets(crowded,{s.key for s in held})
    # Complete the deciding crowded families first. Never open extra held
    # scenes once both arms are mathematically unable to pass.
    order = sorted(held,key=lambda s: (s.key not in targets,held.index(s)))
    cases = []
    for s in order:
        c = score_scene(s,cohort,heads,targets.get(s.key,[]),f,output,digest,trained)
        cases.append(c)
        summary = summarize(cases)
        failed = {a:irreversible(summary,a,f['limits_counts']) for a in ARMS}
        print(s.key,c['counts'],summary['raw'],failed,flush=True)
        if all(any(v.values()) for v in failed.values()):
            break
    complete = len(cases)==len(held)
    gate = {a:gates(summary,a,f['limits_counts'],complete) for a in ARMS}
    passing = [a for a in ARMS if all(gate[a].values())]
    result = dict(freeze_sha256=digest,bindings=f['bindings'],training=trained,
                  planned_scenes=len(held),completed_scenes=len(cases),cases=cases,
                  summary=summary,gate=gate,irreversible=failed,passing=passing,
                  decision='query_coefficient_pass' if passing else
                  'query_coefficient_reject' if complete else 'query_coefficient_reject_early')
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
