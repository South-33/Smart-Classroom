"""Matched coefficient-only ablation on the deployed one-to-many branch."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.ops import crop_mask, process_mask, xywh2xyxy

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import split, truth_frames, visible_masks, score_scene
from pipeline.passage.experiment.transfer_feasibility.raster_supervision import raster_sample
from pipeline.passage.training.source_binding import sha256_file

ARMS = ('stock', 'balanced')
HW = (480, 640)


def sample(image, masks):
    r = raster_sample(image, masks)
    # Remove the square adapter's letterbox; reconstruct exact normalized y/height.
    r['img'] = r['img'][:, 80:560].contiguous()
    r['masks'] = r['masks'][:, 40:280].contiguous()
    r['bboxes'][:, 1] = (r['bboxes'][:, 1] * 640 - 80) / 480
    r['bboxes'][:, 3] *= 640 / 480
    return r


def batch(examples, device='cuda'):
    return dict(img=torch.stack([x['img'] for x in examples]).to(device).float()/255,
                masks=torch.cat([x['masks'] for x in examples]).to(device),
                cls=torch.cat([x['cls'] for x in examples]).to(device),
                bboxes=torch.cat([x['bboxes'] for x in examples]).to(device),
                batch_idx=torch.cat([torch.full((len(x['cls']),), i) for i,x in enumerate(examples)]).to(device))


def load(path):
    model = YOLO(str(path)).model.float().cuda().eval().requires_grad_(False)
    head = model.model[-1]
    head.end2end = False
    for layer in head.cv4.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.requires_grad_(True)
    model.args = get_cfg(overrides={'overlap_mask': False, 'mask_ratio': 2})
    return model, v8SegmentationLoss(model, tal_topk=10)


def frozen_digest(model):
    trainable = {n for n,p in model.named_parameters() if p.requires_grad}
    h = hashlib.sha256()
    for n,t in model.state_dict().items():
        if n not in trainable:
            h.update(n.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def forward(model, b, criterion):
    (raw, proto), branches = model(b['img'])
    p = branches['one2many'] if 'one2many' in branches else branches
    if raw.shape[1:] != (37,6300) or proto.shape[1:] != (32,120,160):
        raise ValueError('unexpected rectangular inference geometry')
    with torch.no_grad():
        (fg, ids, gtbox, _, _), _, _ = criterion.get_assigned_targets_and_loss(p,b)
        boxes = xywh2xyxy(raw[:,:4].transpose(1,2))
    return p, proto, fg, ids, gtbox, boxes, raw


def native_logits(proto, coeff, boxes):
    """Stock upsample-then-crop logits, sampled at native even coordinates."""
    low = (coeff @ proto.flatten(1)).reshape(-1,*proto.shape[-2:])
    logits = F.interpolate(low[None],HW,mode='bilinear',align_corners=False)[0, :, ::2, ::2]
    # Same inclusive lower/exclusive upper convention as stock GPU crop.
    support = crop_mask(torch.ones_like(logits,dtype=torch.bool), boxes/2)
    return logits, support


def balanced_terms(logits, support, truth, ids):
    """Equal target weight; equal positive and negative pixel group means.

    Only pixels inside the fixed predicted crop are controllable. The competing
    owner's pixels receive an explicit loss group, not generic background weight.
    """
    owned = truth[ids].bool()
    other = truth.any(0) & ~owned
    pixel = F.binary_cross_entropy_with_logits(logits,owned.float(),reduction='none')
    groups = torch.stack((support & owned,support & other,support & ~owned & ~other))
    count = groups.sum(dim=(-1,-2))
    mean = (pixel[None]*groups).sum(dim=(-1,-2))/count.clamp_min(1)
    # Balance foreground against the mean of present negative groups.
    neg = mean[1:].sum(0)/(count[1:]>0).sum(0).clamp_min(1)
    present = (count[0]>0).float() + (count[1:].sum(0)>0).float()
    per_candidate = (mean[0]+neg)/present.clamp_min(1)
    return [per_candidate[ids==i].mean() for i in ids.unique()]


def objective(arm, b, out, criterion):
    p,proto,fg,ids,gtbox,boxes,_ = out
    coeff = p['mask_coefficient'].transpose(1,2)
    if not fg.any():
        return coeff.sum()*0
    if arm == 'stock':
        return criterion.calculate_segmentation_loss(
            fg,b['masks'].float(),ids,gtbox,b['batch_idx'],
            F.interpolate(proto,(240,320),mode='bilinear',align_corners=False),
            coeff,torch.tensor(HW,device=proto.device))
    if arm != 'balanced':
        raise ValueError('unknown objective')
    terms = []
    for i in range(len(proto)):
        if fg[i].any():
            logits,support = native_logits(proto[i],coeff[i,fg[i]],boxes[i,fg[i]])
            terms.extend(balanced_terms(logits,support,b['masks'][b['batch_idx']==i],ids[i,fg[i]]))
    return torch.stack(terms).mean()


def update(model, criterion, optimizer, examples, arm):
    b = batch(examples)
    optimizer.zero_grad(set_to_none=True)
    out = forward(model,b,criterion)
    loss = objective(arm,b,out,criterion)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()),float(norm)


def dataset(scenes, stride):
    refs = []
    for s in scenes:
        rows,by = truth_frames(s)
        refs.extend((s,f,by) for f in rows if f['source_frame']%stride==0)
    return refs


def read(ref):
    s,f,by = ref
    return sample(cv2.imread(str(s.source.folder/f['path']),cv2.IMREAD_COLOR),visible_masks(s,f,by))


def preflight(model_path, refs):
    # First training-only crowded small-instance frame and first empty frame.
    chosen = {}
    for ref in refs:
        x = read(ref)
        areas = x['masks'].sum((1,2))
        if len(areas)==0 and 'empty' not in chosen:
            chosen['empty'] = x
        if len(areas)>=2 and ((areas>=16)&(areas<400)).any() and 'crowded' not in chosen:
            chosen['crowded'] = x
        if len(chosen)==2:
            break
    b = batch([chosen['crowded'],chosen['empty']])
    result = {}
    reference = None
    for arm in ARMS:
        model,criterion = load(model_path)
        frozen = frozen_digest(model)
        before = forward(model,b,criterion)
        p,proto,fg,ids,_,boxes,raw = before
        def snapshot(out):
            p,proto,fg,ids,gtbox,boxes,raw = out
            return [x.detach().clone() for x in (*p['feats'],proto,fg,ids,gtbox,boxes,raw[:,:5])]
        fixed = snapshot(before)
        if reference is None:
            reference = fixed
        elif not all(torch.equal(x,y) for x,y in zip(reference,fixed,strict=True)):
            raise ValueError('initial geometry/assignment differs between arms')
        if not fg[0].any() or fg[1].any():
            raise ValueError('preflight positives missing or present in empty frame')
        coeff = p['mask_coefficient'].transpose(1,2)[0,fg[0]]
        logits,support = native_logits(proto[0],coeff,boxes[0,fg[0]])
        decoded = process_mask(proto[0],coeff,boxes[0,fg[0]],HW,upsample=True)[:,::2,::2].bool()
        if not torch.equal((logits>0)&support,decoded):
            raise ValueError('native decoder parity differs')
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0002,weight_decay=.0005)
        loss,grad = update(model,criterion,optimizer,[chosen['crowded'],chosen['empty']],arm)
        with torch.no_grad():
            after = forward(model,b,criterion)
        unchanged = all(torch.equal(x,y) for x,y in zip(fixed,snapshot(after),strict=True))
        changed = not torch.equal(before[-1][:,5:],after[-1][:,5:])
        if not unchanged or not changed or grad<=0 or frozen_digest(model)!=frozen:
            raise ValueError('coefficient gradient/frozen invariance failure')
        result[arm] = dict(loss=loss,grad=grad,positives=fg.sum(1).tolist(),frozen_sha256=frozen,
                           feature_geometry_unchanged=unchanged,coefficients_changed=changed,decoder_parity=True)
        del model,criterion,before,after,p,proto,fg,ids,boxes,raw,coeff,logits,support,decoded,optimizer
    return result


def train_arm(arm, refs, f, output, digest):
    path = output/(arm+'.pt')
    receipt = output/(arm+'-training.json')
    if receipt.exists():
        r = json.loads(receipt.read_bytes())
        if r['freeze_sha256']!=digest or r['model_sha256']!=sha256_file(path):
            raise ValueError('arm checkpoint differs')
        return r
    model,criterion = load(f['model'])
    frozen = frozen_digest(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=f['lr'],weight_decay=.0005)
    rng = np.random.default_rng(f['seed'])
    steps = 0
    history = []
    start = time.perf_counter()
    for epoch in range(f['epochs']):
        order = rng.permutation(len(refs))
        values = []
        for i in range(0,len(order),f['batch']):
            values.append(update(model,criterion,optimizer,[read(refs[j]) for j in order[i:i+f['batch']]],arm))
            steps += 1
            if steps%32==0:
                print(arm,steps,np.mean(values,axis=0).tolist(),flush=True)
        history.append(np.mean(values,axis=0).tolist())
    if frozen_digest(model)!=frozen:
        raise ValueError('frozen tensors changed')
    torch.save({'model':model.cpu().eval().requires_grad_(False),'train_args':dict(task='segment',imgsz=640)},path)
    r = dict(freeze_sha256=digest,model_path=path.as_posix(),model_sha256=sha256_file(path),
             steps=steps,history=history,frozen_sha256=frozen,seconds=time.perf_counter()-start)
    publish(receipt,r)
    return r


def summarize(cases):
    result = {}
    for scope in ('all','dense_negative'):
        subset = [c for c in cases if scope=='all' or (c['key'][0].startswith('continuation-') and c['key'][1]=='negative')]
        result[scope] = {}
        for arm in ('control',*ARMS):
            counts = Counter()
            for c in subset:
                counts.update(c['counts'][arm])
            result[scope][arm] = dict(counts)
    return result


def gates(summary):
    a = summary['all']
    c,p,r = (a[x] for x in ('control','stock','balanced'))
    def misses(x):
        return x['multi_small16_truth']-x['multi_small16_matched']
    return dict(small_gain_control=misses(r)<=.8*misses(c) and misses(c)-misses(r)>=5,
                small_gain_stock=misses(r)<=.8*misses(p) and misses(p)-misses(r)>=5,
                large_retention=r['large_matched']>=c['large_matched']-max(2,c['large_truth']//100),
                **{k:r[k]<=c[k] for k in ('unmatched','duplicates','merges','empty_fp')},
                dense_negative=summary['dense_negative']['balanced']['unmatched']<=summary['dense_negative']['control']['unmatched'])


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
        raise ValueError('training frame scope differs')
    output = Path(f['result_path']).parent
    trained = {a:train_arm(a,refs,f,output,digest) for a in ARMS}
    if trained['stock']['frozen_sha256']!=trained['balanced']['frozen_sha256']:
        raise ValueError('frozen arm tensors differ')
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
        print('held',s.key,c['counts'],flush=True)
    summary = summarize(cases)
    gate = gates(summary)
    result = dict(freeze_sha256=digest,bindings=f['bindings'],training=trained,train_keys=[s.key for s in train],
                  held_keys=[s.key for s in held],cases=cases,summary=summary,gate=gate,
                  decision='coefficient_pass' if all(gate.values()) else 'coefficient_reject')
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
