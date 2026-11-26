"""Training-only cross-layout test of direct query-to-pixel ownership.

The static residual control and nonlinear spatial residual see identical
sampled native pixels and stock positive assignments. The external held
families are not evaluated by this experiment.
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
from ultralytics.utils.tal import TaskAlignedAssigner

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.coefficient_learning import native_logits
from pipeline.passage.experiment.transfer_feasibility.crowded_assignment import grid, stock
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import (
    InspectionPredictor, FrameInspection, batch_indices, normal_arrays, assert_observation_parity,
)
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.predicted_crop_capacity import bounds, selected_ids
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    best, box, candidate_scope, xyxy,
)
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import (
    split, truth_frames, visible_masks, frame_scores,
)
from pipeline.passage.training.source_binding import sha256_file

ARMS = ('static','spatial')
FOLDS = ('continuation-00','continuation-02')
LEVELS = ((64,60,80,8),(128,30,40,16),(256,15,20,32))
QUERY = 299
PIXEL = 68
GROUP = 32
SAMPLES = 3*GROUP
FIELDS = ('query','pixel','base','label','weight','target_weight')


class OwnershipHead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.query = nn.Sequential(nn.Linear(QUERY,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.coeff = nn.Linear(64,32)
        nn.init.zeros_(self.coeff.weight)
        nn.init.zeros_(self.coeff.bias)
        if arm=='spatial':
            self.pixel = nn.Linear(PIXEL+1,64)
            self.condition = nn.Linear(64,64)
            self.output = nn.Linear(64,1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        elif arm!='static':
            raise ValueError('unknown arm')

    def forward(self, query, pixels, base):
        q = self.query(query)
        change = torch.einsum('bc,bpc->bp',self.coeff(q),pixels[:,:,:32])
        if self.arm=='spatial':
            local = torch.cat((F.layer_norm(pixels[:,:,:32],(32,)),
                               F.layer_norm(pixels[:,:,32:64],(32,)),
                               pixels[:,:,64:],torch.tanh(base[:,:,None]/4)),dim=-1)
            change = change+self.output(F.silu(self.pixel(local)+self.condition(q)[:,None])).squeeze(-1)
        return base+change


def query_vectors(feats,raw,ids):
    if tuple(tuple(x.shape) for x in feats)!=tuple((c,h,w) for c,h,w,_ in LEVELS):
        raise ValueError('feature geometry differs')
    if raw.shape!=(6300,37):
        raise ValueError('candidate geometry differs')
    n = len(ids)
    vectors = raw.new_zeros(n,256)
    anchor = raw.new_zeros(n,2)
    stride = raw.new_zeros(n,1)
    level = raw.new_zeros(n,3)
    start = 0
    for k,(c,h,w,s) in enumerate(LEVELS):
        ix = (ids>=start)&(ids<start+h*w)
        j = ids[ix]-start
        vectors[ix,:c] = F.layer_norm(feats[k].reshape(c,-1)[:,j].T,(c,))
        anchor[ix] = torch.stack(((j%w+.5)*s,(j//w+.5)*s),dim=1)
        stride[ix] = s
        level[ix,k] = 1
        start += h*w
    q = raw[ids]
    wh = q[:,2:4].clamp_min(1)
    geom = torch.cat(((anchor-q[:,:2])/wh,torch.log(wh/stride),
                      torch.log(wh/raw.new_tensor([640,480])),q[:,4:5],torch.log2(stride/8)),dim=1)
    return torch.cat((vectors,F.layer_norm(q[:,5:],(32,)),geom,level),dim=1),anchor,stride


def native_field(proto):
    native = F.interpolate(proto[None],(480,640),mode='bilinear',align_corners=False)[0,:,::2,::2].contiguous()
    contrast = native-F.avg_pool2d(native[None],3,stride=1,padding=1,count_include_pad=False)[0]
    return torch.cat((native,contrast),dim=0)


def pixel_vectors(field,xy,raw_box,anchor,stride):
    # xy is native integer pixel (x,y); stock sampling is at 2*xy.
    p = field[:,xy[:,1],xy[:,0]].T
    xy2 = xy.float()*2
    wh = raw_box[2:4].clamp_min(1)
    return torch.cat((p,(xy2-raw_box[:2])/wh,torch.tanh((xy2-anchor)/stride/4)),dim=1)


def group_sample(truth,owner,crop,rng):
    x1,y1,x2,y2 = crop
    if x2<=x1 or y2<=y1:
        return None
    t = truth[:,y1:y2,x1:x2]
    owned = t[owner] if owner is not None else np.zeros((y2-y1,x2-x1),bool)
    other = t.any(0)&~owned
    groups = (owned,other,~owned&~other)
    present = [bool(g.any()) for g in groups]
    neg = sum(present[1:])
    total = int(present[0])+int(neg>0)
    xy = np.zeros((SAMPLES,2),np.int64)
    label = np.zeros(SAMPLES,np.float32)
    weight = np.zeros(SAMPLES,np.float32)
    for k,g in enumerate(groups):
        ys,xs = np.nonzero(g)
        if not len(xs):
            # Padding addresses a valid crop pixel but has zero loss weight.
            xy[k*GROUP:(k+1)*GROUP] = (x1,y1)
            continue
        inds = rng.choice(len(xs),min(GROUP,len(xs)),replace=False)
        sl = slice(k*GROUP,k*GROUP+len(inds))
        xy[sl] = np.stack((xs[inds]+x1,ys[inds]+y1),axis=1)
        xy[sl.stop:(k+1)*GROUP] = (x1,y1)
        label[sl] = int(k==0)
        weight[sl] = 1/(total*(1 if k==0 else neg)*len(inds))
    if not np.isclose(weight.sum(),1):
        raise ValueError('pixel group weights differ')
    return xy,label,weight


class FeatureInspection(InspectionPredictor):
    def postprocess(self,preds,img,orig_imgs):
        p = preds[1]
        p = p.get('one2many',p)
        self.inspection['features'] = tuple(x.detach() for x in p['feats'])
        return super().postprocess(preds,img,orig_imgs)


def inspect(s,rows,model_path,model_sha):
    verified,_ = obs.source_rows(s.source.folder,s.source.source_sha256)
    if verified!=rows or sha256_file(Path(model_path))!=model_sha:
        raise ValueError('inspection binding differs')
    model = YOLO(str(model_path),task='segment')
    capture = {}
    for indices in batch_indices(rows):
        capture.clear()
        results = model.predict(source=[str(s.source.folder/rows[i]['path']) for i in indices],
                                predictor=partial(FeatureInspection,inspection=capture),**obs.SETTINGS)
        if capture['input_hw']!=(480,640) or len(results)!=len(indices) or len(capture['candidates'])!=len(indices):
            raise ValueError('inspection geometry or coverage differs')
        for j,(i,r) in enumerate(zip(indices,results,strict=True)):
            if Path(r.path).resolve()!=(s.source.folder/rows[i]['path']).resolve():
                raise ValueError('inspection frame order differs')
            masks,boxes,confidence = normal_arrays(r)
            frame = FrameInspection(i,rows[i],capture['input_hw'],tuple(r.orig_shape),
                                    capture['prototypes'][j],capture['candidates'][j],capture['selected'][j],
                                    masks,boxes,confidence)
            yield frame,tuple(x[j] for x in capture['features'])


def geometry(frame,feats,ids):
    proto = torch.as_tensor(frame.prototypes,device='cuda')
    raw = torch.as_tensor(frame.candidates,device='cuda')
    j = torch.as_tensor(ids,device='cuda',dtype=torch.long)
    boxes = xyxy(frame.candidates[ids])
    query,anchor,stride = query_vectors(feats,raw,j)
    logits,support = native_logits(proto,raw[j,5:],torch.as_tensor(boxes,device='cuda'))
    return raw[j],query,anchor,stride,logits,support,native_field(proto),bounds(boxes,frame.original_hw)


def training_samples(frame,feats,truth,points,assigner,rng):
    assigned = stock(frame.candidates,truth,points,assigner)['assigned'] if len(truth) else []
    owner = {int(j):i for i,a in enumerate(assigned) for j in a}
    if len(owner)!=sum(map(len,assigned)):
        raise ValueError('stock positive owner not unique')
    # True null: no visible owned pixel in the actual selected crop.
    selected = selected_ids(frame.candidates,frame.selected)
    selected_bounds = bounds(xyxy(frame.candidates[selected]),frame.original_hw)
    nulls = []
    for j,(x1,y1,x2,y2) in zip(selected,selected_bounds,strict=True):
        if j not in owner and not truth[:,y1:y2,x1:x2].any():
            nulls.append(int(j))
    ids = np.array(sorted(set(owner)|set(nulls)),dtype=np.int64)
    result = {k:[] for k in FIELDS}
    if not len(ids):
        return result
    with torch.inference_mode():
        raw,q,anchor,stride,logits,support,field,crops = geometry(frame,feats,ids)
        for k,j in enumerate(ids):
            i = owner.get(int(j))
            sample = group_sample(truth,i,tuple(map(int,crops[k])),rng)
            if sample is None:
                continue
            xy,label,weight = sample
            pos = torch.as_tensor(xy,device='cuda')
            if not support[k,pos[:,1],pos[:,0]].all():
                raise ValueError('sample outside actual crop')
            pixel = pixel_vectors(field,pos,raw[k],anchor[k],stride[k])
            result['query'].append(q[k].cpu().numpy())
            result['pixel'].append(pixel.cpu().numpy().astype(np.float16))
            result['base'].append(logits[k,pos[:,1],pos[:,0]].cpu().numpy())
            result['label'].append(label)
            result['weight'].append(weight)
            result['target_weight'].append(1/len(assigned[i]) if i is not None else 1/max(1,len(nulls)))
    return result


def arrays(values):
    return {k:np.asarray(values[k],dtype=np.float16 if k=='pixel' else np.float32).reshape(
        (-1,QUERY) if k=='query' else (-1,SAMPLES,PIXEL) if k=='pixel' else
        (-1,) if k=='target_weight' else (-1,SAMPLES)) for k in FIELDS}


def acquire(s,cohort,f,output,digest,prior,seed):
    path = output/'samples'/s.key[0]/(s.key[1]+'.npz')
    receipt = path.with_suffix('.json')
    if receipt.exists():
        d = json.loads(receipt.read_bytes())
        if d['freeze_sha256']!=digest or d['source_sha256']!=s.source.source_sha256 or sha256_file(path)!=d['sha256']:
            raise ValueError('sample checkpoint differs')
        return d
    rows,by = truth_frames(s)
    data = cohort.observations(s)
    points = grid()
    assigner = TaskAlignedAssigner(topk=10,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32])
    rng = np.random.default_rng(seed)
    missed = Counter(d['frame'] for d in prior['details'] if not d['baseline'] and
                     d['visible_actors']>=2 and 16<=d['area']<400)
    values = {k:[] for k in FIELDS}
    counts = Counter()
    baseline = Counter()
    for frame,feats in inspect(s,rows,f['model'],cohort.model_sha256):
        assert_observation_parity(frame,data)
        truth = visible_masks(s,frame.row,by)
        baseline.update(frame_scores(truth,[obs.unpack(m,frame.original_hw) for m in frame.masks]))
        area = truth.sum(axis=(1,2))
        crowded = int(((area>=16)&(area<400)).sum()) if len(truth)>=2 else 0
        base = frame.row['source_frame']%4==0
        counts.update(full_frames=1,full_small=crowded,full_missed=missed[frame.index])
        if base:
            counts.update(stride_frames=1,stride_small=crowded,stride_missed=missed[frame.index])
        if not base and not crowded:
            continue
        counts.update(sampled_frames=1,sampled_small=crowded,sampled_missed=missed[frame.index])
        v = training_samples(frame,feats,truth,points,assigner,rng)
        for k in FIELDS:
            values[k].extend(v[k])
    if counts['sampled_missed']!=counts['full_missed'] or counts['sampled_small']!=counts['full_small']:
        raise ValueError('native hard-target exposure differs')
    a = arrays(values)
    if not all(np.isfinite(x).all() for x in a.values()):
        raise ValueError('nonfinite cached features')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**a)
    tmp.replace(path)
    d = dict(key=s.key,freeze_sha256=digest,source_sha256=s.source.source_sha256,
             path=path.as_posix(),sha256=sha256_file(path),counts=dict(counts),
             baseline=dict(baseline),candidates=len(a['query']))
    publish(receipt,d)
    return d


def load_samples(records):
    by = {k:[] for k in FIELDS}
    for rec in records:
        if sha256_file(Path(rec['path']))!=rec['sha256']:
            raise ValueError('sample digest differs')
        with np.load(rec['path'],allow_pickle=False) as data:
            for k in FIELDS:
                by[k].append(data[k])
    return {k:np.concatenate(v,axis=0) for k,v in by.items()}


def loss_for(head,b):
    logits = head(b['query'],b['pixel'],b['base'])
    loss = (F.binary_cross_entropy_with_logits(logits,b['label'],reduction='none')*b['weight']).sum(1)
    return (loss*b['target_weight']).sum()/b['target_weight'].sum()


def train(arm,fold,samples,f,output,digest):
    path = output/'models'/fold/(arm+'.pt')
    receipt = path.with_suffix('.json')
    if receipt.exists():
        d = json.loads(receipt.read_bytes())
        if d['freeze_sha256']!=digest or sha256_file(path)!=d['sha256']:
            raise ValueError('trained model checkpoint differs')
        return d
    torch.manual_seed(f['seed'])
    head = OwnershipHead(arm).cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=f['lr'],weight_decay=.0005)
    rng = np.random.default_rng(f['seed'])
    n = len(samples['query'])
    history = []
    steps = 0
    start = time.perf_counter()
    for epoch in range(f['epochs']):
        order = rng.permutation(n)
        values = []
        for i in range(0,n,f['batch']):
            inds = order[i:i+f['batch']]
            b = {k:torch.as_tensor(v[inds],device='cuda').float() for k,v in samples.items()}
            opt.zero_grad(set_to_none=True)
            loss = loss_for(head,b)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite pixel loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True)
            opt.step()
            values.append((float(loss.detach()),float(grad)))
            steps += 1
        history.append(np.mean(values,axis=0).tolist())
        print(fold,arm,epoch+1,history[-1],flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(head.cpu().state_dict(),path)
    d = dict(freeze_sha256=digest,path=path.as_posix(),sha256=sha256_file(path),
             steps=steps,candidates=n,history=history,seconds=time.perf_counter()-start)
    publish(receipt,d)
    return d


def predict(heads,frame,feats,ids):
    result = {a:{} for a in heads}
    if not len(ids):
        return result
    with torch.inference_mode():
        raw,q,anchor,stride,logits,support,field,crops = geometry(frame,feats,ids)
        for k,j in enumerate(ids):
            x1,y1,x2,y2 = map(int,crops[k])
            masks = {a:np.zeros(frame.original_hw,bool) for a in heads}
            if x2>x1 and y2>y1:
                y,x = torch.meshgrid(torch.arange(y1,y2,device='cuda'),torch.arange(x1,x2,device='cuda'),indexing='ij')
                xy = torch.stack((x.flatten(),y.flatten()),dim=1)
                base = logits[k,y,x].reshape(1,-1)
                pixel = pixel_vectors(field,xy,raw[k],anchor[k],stride[k])[None]
                if not support[k,y,x].all():
                    raise ValueError('prediction crop support differs')
                for a,head in heads.items():
                    pred = torch.cat([head(q[k:k+1],pixel[:,i:i+4096],base[:,i:i+4096])
                                      for i in range(0,base.shape[1],4096)],dim=1)
                    masks[a][y1:y2,x1:x2] = pred.reshape(y2-y1,x2-x1).gt(0).cpu().numpy()
            for a in heads:
                result[a][int(j)] = masks[a]
    return result


def scene_eval(s,cohort,heads,f,output,digest,prior,trained):
    path = output/'scenes'/s.key[0]/(s.key[1]+'.json')
    if path.exists():
        d = json.loads(path.read_bytes())
        if d['freeze_sha256']!=digest or d['training']!=trained:
            raise ValueError('validation checkpoint differs')
        return d['case']
    rows,by = truth_frames(s)
    data = cohort.observations(s)
    wanted = defaultdict(list)
    for d in prior['details']:
        if not d['baseline'] and d['visible_actors']>=2 and 16<=d['area']<400:
            wanted[d['frame']].append(d)
    counts = {a:Counter() for a in ('control',*ARMS)}
    raw_stats = {a:Counter() for a in ('control',*ARMS)}
    for frame,feats in inspect(s,rows,f['model'],cohort.model_sha256):
        assert_observation_parity(frame,data)
        truth = visible_masks(s,frame.row,by)
        selected = selected_ids(frame.candidates,frame.selected)
        targets = {}
        for d in wanted[frame.index]:
            i = d['truth_index']
            if truth[i].sum()!=d['area'] or len(truth)!=d['visible_actors']:
                raise ValueError('miss scope differs')
            assigned = [c['id'] for c in d['branches']['many']['candidates']]
            scope,_ = candidate_scope(frame.candidates,truth[i],box(truth[i]))
            targets[i] = (np.union1d(assigned,scope).astype(np.int64),bool(d['branches']['many']['pure'] or d['raw_support']))
        ids = np.array(sorted(set(selected.tolist())|{int(j) for scope,_ in targets.values() for j in scope}),dtype=np.int64)
        normal = [obs.unpack(m,frame.original_hw) for m in frame.masks]
        counts['control'].update(frame_scores(truth,normal))
        pred = predict(heads,frame,feats,ids)
        for a in ARMS:
            masks = [pred[a][int(j)] for j in selected if pred[a][int(j)].any()]
            counts[a].update(frame_scores(truth,masks))
        for i,(scope,base) in targets.items():
            raw_stats['control'].update(targets=1,qualifying=int(base))
            for a in ARMS:
                good = best(truth[i],[pred[a][int(j)] for j in scope])['match']
                raw_stats[a].update(targets=1,qualifying=int(good),new=int(good and not base),lost=int(base and not good))
    if raw_stats['control']['targets']!=sum(map(len,wanted.values())):
        raise ValueError('miss target coverage differs')
    c = dict(key=s.key,frames=len(rows),counts={a:dict(v) for a,v in counts.items()},
             raw={a:dict(v) for a,v in raw_stats.items()})
    path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,dict(freeze_sha256=digest,training=trained,case=c))
    return c


def summarize(cases):
    out = {}
    for a in ('control',*ARMS):
        c = Counter();raw = Counter();negative = Counter()
        for s in cases:
            c.update(s['counts'][a]);raw.update(s['raw'][a])
            if s['key'][1]=='negative':
                negative.update(s['counts'][a])
        out[a] = dict(counts=dict(c),raw=dict(raw),negative=dict(negative))
    return out


def gates(summary,arm):
    c = summary['control'];a = summary[arm]
    t = c['counts']['multi_small16_truth']
    misses = t-c['counts']['multi_small16_matched']
    r = t-a['counts']['multi_small16_matched']
    return dict(small_gain=r<=.8*misses and misses-r>=5,
                raw_gain=a['raw']['qualifying']-c['raw']['qualifying']>=max(3,(misses+4)//5),
                large_retention=a['counts']['large_matched']>=c['counts']['large_matched']-max(2,c['counts']['large_truth']//100),
                **{k:a['counts'][k]<=c['counts'][k] for k in ('unmatched','duplicates','merges','empty_fp')},
                dense_negative=a['negative']['unmatched']<=c['negative']['unmatched'])


def irreversible(summary,arm,limits,negative_limit):
    a = summary[arm]
    return {**{k:a['counts'].get(k,0)>limits[k] for k in ('unmatched','duplicates','merges','empty_fp')},
            'dense_negative':a['negative'].get('unmatched',0)>negative_limit}


def preflight(cohort,scenes,f):
    points = grid()
    assigner = TaskAlignedAssigner(topk=10,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32])
    for s in scenes:
        rows,by = truth_frames(s)
        data = cohort.observations(s)
        for frame,feats in inspect(s,rows,f['model'],cohort.model_sha256):
            truth = visible_masks(s,frame.row,by)
            area = truth.sum(axis=(1,2))
            if len(truth)<2 or not ((area>=16)&(area<400)).any():
                continue
            assert_observation_parity(frame,data)
            v = arrays(training_samples(frame,feats,truth,points,assigner,np.random.default_rng(f['seed'])))
            if not len(v['query']):
                continue
            selected = selected_ids(frame.candidates,frame.selected)
            heads = {a:OwnershipHead(a).cuda() for a in ARMS}
            p = predict(heads,frame,feats,selected)
            result = {}
            for a,h in heads.items():
                packed = np.asarray([obs.pack(p[a][int(j)]) for j in selected if p[a][int(j)].any()],np.uint8).reshape(-1,9600)
                if not np.array_equal(packed,frame.masks):
                    raise ValueError('zero residual predictor parity differs')
                b = {k:torch.as_tensor(x,device='cuda').float() for k,x in v.items()}
                opt = torch.optim.AdamW(h.parameters(),lr=.0005,weight_decay=.0005)
                loss = loss_for(h,b);loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(h.parameters(),10.,error_if_nonfinite=True)
                if grad<=0:
                    raise ValueError('missing ownership gradient')
                opt.step()
                opt.zero_grad(set_to_none=True)
                loss_for(h,b).backward()
                if not h.query[0].weight.grad.abs().sum()>0 or (a=='spatial' and not h.pixel.weight.grad.abs().sum()>0):
                    raise ValueError('missing conditioned gradient after initial step')
                result[a] = dict(loss=float(loss.detach()),grad=float(grad),zero_mask_parity=True,
                                 conditioned_gradient=True)
            return dict(key=s.key,frame=frame.index,candidates=len(v['query']),results=result)
    raise ValueError('missing crowded training preflight')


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
    scenes,_ = split(cohort)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    prior = {tuple(c['key']):c for c in json.loads(Path(f['crowded_raw']).read_bytes())['cases']}
    output = Path(f['result_path']).parent
    records = []
    counts = Counter()
    for i,s in enumerate(scenes):
        r = acquire(s,cohort,f,output,digest,prior[s.key],f['seed']+i)
        records.append(r)
        counts.update(r['counts'])
        print('cached',s.key,r['candidates'],r['counts'],flush=True)
    if (counts['full_frames'],counts['full_missed'],counts['full_small'],
        counts['stride_frames'],counts['stride_missed'],counts['stride_small'])!=(3940,78,418,1012,24,107):
        raise ValueError('training exposure parity differs')
    folds = []
    eligible = set(ARMS)
    for fold in FOLDS:
        fit = [r for r in records if r['key'][0]!=fold]
        samples = load_samples(fit)
        trained = {a:train(a,fold,samples,f,output,digest) for a in ARMS}
        del samples
        heads = {}
        for a,t in trained.items():
            head = OwnershipHead(a).cuda().eval()
            head.load_state_dict(torch.load(t['path'],weights_only=True))
            heads[a] = head
        cases = []
        limits = Counter()
        negative_limit = 0
        for rec in records:
            if rec['key'][0]==fold:
                limits.update(rec['baseline'])
                if rec['key'][1]=='negative':
                    negative_limit += rec['baseline']['unmatched']
        for s in scenes:
            if s.key[0]!=fold:
                continue
            c = scene_eval(s,cohort,heads,f,output,digest,prior[s.key],trained)
            cases.append(c)
            print('fold',fold,s.key,c['counts'],c['raw'],flush=True)
            summary = summarize(cases)
            failed = {a:irreversible(summary,a,limits,negative_limit) for a in ARMS}
            if all(a not in eligible or any(failed[a].values()) for a in ARMS):
                break
        summary = summarize(cases)
        complete = len(cases)==sum(s.key[0]==fold for s in scenes)
        if complete and summary['control']['counts']!=dict(limits):
            raise ValueError('fold baseline differs')
        gate = {a:dict(scope=complete,**(gates(summary,a) if complete else
                                      {k:not v for k,v in failed[a].items()})) for a in ARMS}
        eligible &= {a for a in ARMS if all(gate[a].values())}
        folds.append(dict(fold=fold,training_keys=[r['key'] for r in fit],training=trained,
                          cases=cases,summary=summary,gate=gate,complete=complete,irreversible=failed))
        if not eligible:
            break
    selected = None
    if eligible and len(folds)==len(FOLDS):
        if len(eligible)==1:
            selected = next(iter(eligible))
        else:
            gain = sum(x['summary']['spatial']['counts']['multi_small16_matched']-
                       x['summary']['static']['counts']['multi_small16_matched'] for x in folds)
            selected = 'spatial' if gain>=5 else 'static'
    result = dict(freeze_sha256=digest,bindings=f['bindings'],exposure=dict(counts),sample_caches=records,
                  folds=folds,passing=sorted(eligible),completed_folds=len(folds),
                  selected=selected,decision='spatial_ownership_qualifies' if selected else 'spatial_ownership_reject')
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(exposure=result['exposure'],folds=[dict(fold=x['fold'],summary=x['summary'],gate=x['gate']) for x in folds],
                          passing=result['passing'],decision=result['decision']),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
