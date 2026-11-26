"""Confidence-only supervision for the original detector's actual native masks.

The original candidate scope and detached mask quality are fixed before either
score arm trains. Unknown, uninspected candidate masks are not negative labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.utils.tal import TaskAlignedAssigner

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.coefficient_learning import (
    HW, batch, dataset, frozen_digest, load, read, gates, summarize,
)
from pipeline.passage.experiment.transfer_feasibility.crowded_assignment import grid, stock
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    box, candidate_scope, decode, quality, xyxy,
)
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import score_scene, split
from pipeline.passage.training.source_binding import sha256_file


def unique_quality_targets(truth, masks, candidates, scores):
    """Label exactly one qualifying candidate per truth; duplicates are negative."""
    n = len(candidates)
    group = np.zeros(n,np.uint8)
    values = np.zeros(n,np.float32)
    for t in truth:
        iou,purity = quality(t,masks)
        good = np.flatnonzero((iou>=.5)&(purity>=.8))
        if not len(good):
            continue
        if np.any(group[good]):
            raise ValueError('multiple possible owners for a qualifying mask')
        group[good] = 2
        winner = good[np.lexsort((candidates[good],-scores[good],-purity[good],-iou[good]))[0]]
        group[winner] = 1
        values[winner] = iou[winner]
    return group,values


def target(raw, proto, truth, points, assigner):
    """Supervise stock positives, geometric/score scope, and hard/null negatives."""
    weights = np.zeros(len(raw),np.float32)
    if len(truth):
        assigned = stock(raw,truth,points,assigner)
        weights = assigned['weights']
        selected = set(np.flatnonzero(weights>0).tolist())
        for ids in assigned['assigned']:
            selected.update(ids.tolist())
        for t in truth:
            ids,_ = candidate_scope(raw,t,box(t))
            selected.update(ids.tolist())
    else:
        selected = set()
    selected.update(np.flatnonzero(raw[:,4]>.25).tolist())
    selected.update(np.argsort(-raw[:,4],kind='stable')[:32].tolist())
    ids = np.asarray(sorted(selected),dtype=np.int64)
    if len(truth):
        masks = np.concatenate([decode(proto,raw[j,5:],xyxy(raw[j]),HW)
                                for j in np.array_split(ids,max(1,(len(ids)+31)//32))])
        groups,values = unique_quality_targets(truth,masks,ids,raw[ids,4])
    else:
        groups = np.zeros(len(ids),np.uint8)
        values = np.zeros(len(ids),np.float32)
    pos = np.flatnonzero(weights>0)
    return dict(ids=ids.tolist(),groups=groups.tolist(),values=values.tolist(),
                stock_ids=pos.tolist(),stock_values=weights[pos].tolist())


def load_score(path):
    model,_ = load(path)
    model.requires_grad_(False)
    for layer in model.model[-1].cv3.modules():
        if isinstance(layer,torch.nn.Conv2d):
            layer.requires_grad_(True)
    return model


def forward(model,b):
    (raw,proto),branches = model(b['img'])
    p = branches['one2many'] if 'one2many' in branches else branches
    if raw.shape[1:]!=(37,6300) or proto.shape[1:]!=(32,120,160):
        raise ValueError('inference geometry differs')
    return raw,proto,p


def score_loss(logits, labels, arm):
    if arm=='stock':
        y = torch.zeros_like(logits)
        for i,t in enumerate(labels):
            y[i,t['stock_ids']] = torch.tensor(t['stock_values'],device=logits.device)
        return F.binary_cross_entropy_with_logits(logits,y,reduction='sum')/y.sum().clamp_min(1)
    if arm!='balanced':
        raise ValueError('unknown objective')
    terms = []
    for i,t in enumerate(labels):
        groups = torch.tensor(t['groups'],device=logits.device)
        values = torch.tensor(t['values'],device=logits.device)
        loss = F.binary_cross_entropy_with_logits(logits[i,t['ids']],values,reduction='none')
        pos = loss[groups==1]
        neg = [loss[groups==g].mean() for g in (0,2) if (groups==g).any()]
        groups_loss = ([pos.mean()] if len(pos) else []) + ([torch.stack(neg).mean()] if neg else [])
        terms.append(torch.stack(groups_loss).mean())
    return torch.stack(terms).mean()


def labels_for(model, examples, points, assigner):
    with torch.no_grad():
        raw,proto,_ = forward(model,batch(examples))
    return [target(r.detach().T.contiguous().cpu().numpy(),p.detach(),x['masks'].numpy().astype(bool),points,assigner)
            for r,p,x in zip(raw,proto,examples,strict=True)]


def step(model, optimizer, examples, labels, arm):
    optimizer.zero_grad(set_to_none=True)
    _,_,p = forward(model,batch(examples))
    loss = score_loss(p['scores'][:,0],labels,arm)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite score loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()),float(norm)


def preflight(path, refs):
    chosen = {}
    for ref in refs:
        x = read(ref)
        area = x['masks'].sum((1,2))
        if len(area)==0 and 'empty' not in chosen:
            chosen['empty'] = x
        if len(area)>=2 and ((area>=16)&(area<400)).any() and 'crowded' not in chosen:
            chosen['crowded'] = x
        if len(chosen)==2:
            break
    examples = [chosen['crowded'],chosen['empty']]
    b = batch(examples)
    original = load_score(path)
    points = grid()
    assigner = TaskAlignedAssigner(topk=10,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32])
    labels = labels_for(original,examples,points,assigner)
    counts = [dict(Counter(t['groups'])) for t in labels]
    if not counts[0].get(1) or not counts[0].get(2) or set(counts[1])!={0}:
        raise ValueError('preflight lacks required quality groups')
    del original
    result = {}
    for arm in ('stock','balanced'):
        model = load_score(path)
        frozen = frozen_digest(model)
        with torch.no_grad():
            before,proto,p = forward(model,b)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0002,weight_decay=.0005)
        loss,grad = step(model,opt,examples,labels,arm)
        with torch.no_grad():
            after,proto2,p2 = forward(model,b)
        unchanged = (torch.equal(before[:,:4],after[:,:4]) and torch.equal(before[:,5:],after[:,5:]) and
                     torch.equal(proto,proto2) and all(torch.equal(a,b) for a,b in zip(p['feats'],p2['feats'],strict=True)))
        changed = not torch.equal(before[:,4],after[:,4])
        if not unchanged or not changed or frozen_digest(model)!=frozen or grad<=0:
            raise ValueError('score gradient/frozen invariance failure')
        result[arm] = dict(loss=loss,grad=grad,groups=counts,frozen_sha256=frozen,
                           geometry_and_masks_unchanged=unchanged,scores_changed=changed)
        del model,opt,before,after,proto,proto2,p,p2
    return result


def acquire(refs, f, output, digest):
    model = load_score(f['model'])
    model.requires_grad_(False)
    points = grid()
    assigner = TaskAlignedAssigner(topk=10,num_classes=1,alpha=.5,beta=6.,stride=[8,16,32])
    labels = []
    caches = []
    for key in dict.fromkeys(ref[0].key for ref in refs):
        subset = [ref for ref in refs if ref[0].key==key]
        checkpoint = output/'labels'/key[0]/(key[1]+'.json')
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=subset[0][0].source.source_sha256 or len(saved['labels'])!=len(subset):
                raise ValueError('score label checkpoint differs')
            rows = saved['labels']
        else:
            rows = []
            for i in range(0,len(subset),f['batch']):
                rows.extend(labels_for(model,[read(ref) for ref in subset[i:i+f['batch']]],points,assigner))
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            publish(checkpoint,dict(freeze_sha256=digest,source_sha256=subset[0][0].source.source_sha256,labels=rows))
        labels.extend(rows)
        caches.append(dict(path=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        print('quality labels',key,len(rows),flush=True)
    del model
    return labels,caches


def train(arm, refs, labels, f, output, digest):
    path = output/(arm+'.pt')
    receipt = output/(arm+'-training.json')
    if receipt.exists():
        r = json.loads(receipt.read_bytes())
        if r['freeze_sha256']!=digest or r['model_sha256']!=sha256_file(path):
            raise ValueError('score checkpoint differs')
        return r
    model = load_score(f['model'])
    frozen = frozen_digest(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=f['lr'],weight_decay=.0005)
    rng = np.random.default_rng(f['seed'])
    start = time.perf_counter()
    history = []
    steps = 0
    for _ in range(f['epochs']):
        order = rng.permutation(len(refs))
        values = []
        for i in range(0,len(order),f['batch']):
            inds = order[i:i+f['batch']]
            values.append(step(model,optimizer,[read(refs[j]) for j in inds],[labels[j] for j in inds],arm))
            steps += 1
            if steps%32==0:
                print('score',arm,steps,np.mean(values,axis=0).tolist(),flush=True)
        history.append(np.mean(values,axis=0).tolist())
    if frozen_digest(model)!=frozen:
        raise ValueError('frozen score arm tensors changed')
    torch.save({'model':model.cpu().eval().requires_grad_(False),'train_args':dict(task='segment',imgsz=640)},path)
    r = dict(freeze_sha256=digest,model_path=path.as_posix(),model_sha256=sha256_file(path),
             steps=steps,history=history,frozen_sha256=frozen,seconds=time.perf_counter()-start)
    publish(receipt,r)
    return r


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
    train_scenes,held = split(cohort)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    refs = dataset(train_scenes,f['stride'])
    if len(refs)!=f['train_frames']:
        raise ValueError('training scope differs')
    output = Path(f['result_path']).parent
    labels,caches = acquire(refs,f,output,digest)
    trained = {a:train(a,refs,labels,f,output,digest) for a in ('stock','balanced')}
    if trained['stock']['frozen_sha256']!=trained['balanced']['frozen_sha256']:
        raise ValueError('frozen score arms differ')
    cases = []
    for s in held:
        checkpoint = output/'scenes'/s.key[0]/(s.key[1]+'.json')
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['training']!=trained:
                raise ValueError('held checkpoint differs')
            c = saved['case']
            for v in c['caches'].values():
                if sha256_file(Path(v['path']))!=v['sha256']:
                    raise ValueError('held cache differs')
        else:
            c = score_scene(s,cohort,trained,output)
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            publish(checkpoint,dict(freeze_sha256=digest,training=trained,case=c))
        cases.append(c)
        print('held score',s.key,c['counts'],flush=True)
    summary = summarize(cases)
    gate = gates(summary)
    result = dict(freeze_sha256=digest,bindings=f['bindings'],training=trained,train_keys=[s.key for s in train_scenes],
                  held_keys=[s.key for s in held],label_caches=caches,cases=cases,summary=summary,gate=gate,
                  label_groups=dict(Counter(g for t in labels for g in t['groups'])),
                  decision='mask_quality_score_pass' if all(gate.values()) else 'mask_quality_score_reject')
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
