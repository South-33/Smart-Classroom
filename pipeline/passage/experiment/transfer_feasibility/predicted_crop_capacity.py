"""Exclusive mask-capacity witnesses on actual frozen detector crops.

Ideal native owned pixels within each crop give a geometry upper bound.
Existing and fitted coefficients give feasible witnesses, not a proof of
infeasibility. All fits use synthetic truth and are diagnostic only.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.coefficient_candidate_audit import missed_targets
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import (
    inspect_scene, assert_observation_parity,
)
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    box, candidate_scope, crop_features, decode, fit_coefficients, quality, xyxy,
)
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import (
    split, truth_frames, visible_masks,
)
from pipeline.passage.training.source_binding import sha256_file


def selected_ids(raw, selected):
    """Exact original indices for stock pre-mutation NMS rows."""
    ids = []
    boxes = xyxy(raw)
    for row in selected:
        matches = np.flatnonzero((raw[:,4]==row[4]) & (raw[:,5:]==row[6:]).all(1) &
                                 (boxes==row[:4]).all(1))
        if len(matches)!=1:
            raise ValueError('stock selected candidate identity is not unique')
        ids.append(int(matches[0]))
    return np.array(ids,dtype=np.int64)


def bounds(boxes, shape):
    """Native even-pixel support of stock crop after 2x input upsampling."""
    h,w = shape
    b = np.ceil(np.asarray(boxes)/2).astype(np.int64)
    b[:,::2] = b[:,::2].clip(0,w)
    b[:,1::2] = b[:,1::2].clip(0,h)
    return b


def coverage(mask, crops):
    integral = np.pad(mask.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
    x1,y1,x2,y2 = crops.T
    return integral[y2,x2]-integral[y1,x2]-integral[y2,x1]+integral[y1,x1]


def allocate(edges, mandatory, targets, allowed):
    """Maximum distinct target allocation with all current matches protected."""
    allowed = set(allowed)
    adj = {i:sorted(set(edges[i])&allowed) for i in (*mandatory,*targets)}
    owner = {}
    def visit(i,seen):
        for j in adj[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):
                owner[j] = i
                return True
        return False
    for i in sorted(mandatory,key=lambda i:(len(adj[i]),i)):
        if not visit(i,set()):
            raise ValueError('cannot preserve a currently matched instance')
    for i in sorted(targets,key=lambda i:(len(adj[i]),i)):
        visit(i,set())
    return {i:j for j,i in owner.items()}


def count_targets(allocation, targets):
    return sum(i in allocation for i in targets)


def fit_crop(proto, proto_cpu, truth, raw_box, crop):
    """Fit on actual predicted support, verify the native stock decoder."""
    x1,y1,x2,y2 = crop
    y = truth[y1:y2,x1:x2].reshape(-1)
    if not y.any() or 2*y.sum()<truth.sum():
        raise ValueError('fit requested for insufficient crop')
    x = crop_features(proto_cpu,crop)
    history = []
    for weight in (1.,4.):
        coeff,solver = fit_coefficients(x,y,weight)
        mask = decode(proto,coeff[None],raw_box[None],(480,640))
        iou,purity = quality(truth,mask)
        rec = dict(weight=weight,iou=float(iou[0]),purity=float(purity[0]),
                   status=solver['status'],steps=solver['steps'])
        history.append(rec)
        if iou[0]>=.5 and purity[0]>=.8:
            return coeff,history
    return None,history


def frame_audit(frame,truth,records):
    targets = sorted(d['truth_index'] for d in records)
    if len(set(targets))!=len(records):
        raise ValueError('duplicate missed target')
    raw = frame.candidates
    selected = selected_ids(raw,frame.selected)
    selected_set = set(selected.tolist())
    scope_by_target = {}
    for d in records:
        i = d['truth_index']
        t = truth[i]
        if t.sum()!=d['area'] or len(truth)!=d['visible_actors']:
            raise ValueError('visible truth scope differs')
        assigned = [c['id'] for c in d['branches']['many']['candidates']]
        scoped,_ = candidate_scope(raw,t,box(t))
        scope_by_target[i] = (assigned,scoped)
    raw_set = selected_set | {int(j) for a,b in scope_by_target.values() for j in (*a,*b)}
    ids = np.array(sorted(raw_set),dtype=np.int64)
    index = {int(j):k for k,j in enumerate(ids)}
    boxes = xyxy(raw[ids])
    crops = bounds(boxes,frame.original_hw)
    proto = torch.as_tensor(frame.prototypes,device='cuda')
    masks = np.concatenate([decode(proto,raw[ids[k:k+32],5:],boxes[k:k+32],frame.input_hw)
                            for k in range(0,len(ids),32)])
    packed = np.asarray([obs.pack(masks[index[int(j)]]) for j in selected
                         if masks[index[int(j)]].any()],dtype=np.uint8).reshape(-1,9600)
    if not np.array_equal(packed,frame.masks):
        raise ValueError('selected native decode parity differs')
    mandatory = []
    existing = {}
    geometry = {}
    ious = {}
    prior_support = 0
    for i,t in enumerate(truth):
        q,p = quality(t,masks)
        good = (q>=.5)&(p>=.8)
        current = any(good[index[j]] for j in selected_set)
        if i in targets and current:
            raise ValueError('original target is no longer missed')
        if current:
            mandatory.append(i)
        if i not in targets and not current:
            continue
        existing[i] = set(ids[good].tolist())
        geometry[i] = set(ids[2*coverage(t,crops)>=t.sum()].tolist())
        if not existing[i]<=geometry[i]:
            raise ValueError('mask outside predicted crop')
        ious[i] = q
        if i in targets:
            d = next(d for d in records if d['truth_index']==i)
            a,b = scope_by_target[i]
            if sum(j in existing[i] for j in a)!=d['branches']['many']['pure'] or (
                    any(j in existing[i] for j in b)!=d['raw_support']):
                raise ValueError('original raw audit parity differs')
            prior_support += bool(existing[i] & set((*a,*b)))
    # Distinct selected and scoped raw resources. Mandatory current matches
    # are kept even if their candidate changes under the privileged oracle.
    geom = {k:allocate(geometry,mandatory,targets,a)
            for k,a in (('selected',selected_set),('raw',raw_set))}
    initial = {k:allocate(existing,mandatory,targets,a)
               for k,a in (('selected',selected_set),('raw',raw_set))}
    if count_targets(initial['selected'],targets):
        raise ValueError('original selected allocation contradicts miss scope')
    witness = {i:set(v) for i,v in existing.items()}
    groups = {}
    for i in (*targets,*mandatory):
        groups[i] = defaultdict(set)
        for j in geometry[i]:
            groups[i][tuple(map(int,crops[index[j]]))].add(j)
    fits = []
    tried = set()
    def search(allowed, upper):
        # Start with original coefficients. For equal native crops the same
        # coefficient gives the same native mask, independent of anchor ID.
        for i,g in groups.items():
            for crop,js in g.items():
                if js&witness[i]:
                    witness[i].update(js)
        cur = allocate(witness,mandatory,targets,allowed)
        candidates = [(i,crop,js) for i,g in groups.items() for crop,js in g.items()
                      if js&allowed and not js&witness[i]]
        candidates.sort(key=lambda z:(z[0] not in targets,
                                      -max(ious[z[0]][index[j]] for j in z[2]&allowed),
                                      (z[1][2]-z[1][0])*(z[1][3]-z[1][1]),z[0],z[1]))
        for i,crop,js in candidates:
            if count_targets(cur,targets)==upper:
                break
            if (i,crop) in tried:
                continue
            tried.add((i,crop))
            j = min(js&allowed)
            coeff,history = fit_crop(proto,frame.prototypes,truth[i],boxes[index[j]],crop)
            fits.append(dict(truth_index=i,crop=list(crop),candidates=sorted(js),
                             representative=j,history=history,
                             coeff=coeff.tolist() if coeff is not None else None))
            if coeff is not None:
                witness[i].update(js)
                cur = allocate(witness,mandatory,targets,allowed)
        return cur
    # Save the selected-only witness before raw fits; raw fits may reveal
    # another feasible selected allocation, so recompute selected at the end.
    search(selected_set,count_targets(geom['selected'],targets))
    raw_fit = search(raw_set,count_targets(geom['raw'],targets))
    selected_fit = allocate(witness,mandatory,targets,selected_set)
    counts = dict(targets=len(targets),mandatory=len(mandatory),prior_raw_support=prior_support,
                  selected_candidates=len(selected),raw_candidates=len(raw_set),fits=len(fits),
                  successful_fits=sum(r['coeff'] is not None for r in fits),
                  selected_upper=count_targets(geom['selected'],targets),
                  raw_upper=count_targets(geom['raw'],targets),
                  raw_original=count_targets(initial['raw'],targets),
                  selected_witness=count_targets(selected_fit,targets),
                  raw_witness=count_targets(raw_fit,targets))
    return dict(frame=frame.index,targets=targets,mandatory=mandatory,counts=counts,
                selected_ids=selected.tolist(),raw_ids=ids.tolist(),
                geometry={i:sorted(v) for i,v in geometry.items()},
                existing={i:sorted(v) for i,v in existing.items()},
                witness={i:sorted(v) for i,v in witness.items()},
                allocations=dict(geometry=geom,original=initial,fitted=dict(raw=raw_fit,selected=selected_fit)),
                fits=fits)


def inspect(cohort,s,targets,f,digest,output):
    checkpoint = output/'scenes'/s.key[0]/(s.key[1]+'.json')
    if checkpoint.exists():
        d = json.loads(checkpoint.read_bytes())
        if d['freeze_sha256']!=digest or d['source_sha256']!=s.source.source_sha256:
            raise ValueError('checkpoint binding differs')
        return d['case']
    data = cohort.observations(s)
    rows,by = truth_frames(s)
    if rows!=data['rows']:
        raise ValueError('source rows differ')
    wanted = defaultdict(list)
    for d in targets:
        wanted[d['frame']].append(d)
    details = []
    counts = Counter()
    for frame in inspect_scene(s.source.folder,rows,s.source.source_sha256,Path(f['model']),cohort.model_sha256):
        if frame.index not in wanted:
            continue
        assert_observation_parity(frame,data)
        if frame.input_hw!=(480,640) or frame.original_hw!=(240,320):
            raise ValueError('geometry differs')
        truth = visible_masks(s,frame.row,by)
        d = frame_audit(frame,truth,wanted[frame.index])
        details.append(d)
        counts.update(d['counts'])
    if {d['frame'] for d in details}!=set(wanted) or counts['targets']!=len(targets):
        raise ValueError('missing target frame')
    case = dict(key=s.key,counts=dict(counts),details=details)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=case))
    return case


def decide(counts):
    if counts['targets']!=40 or counts['prior_raw_support']!=14:
        raise ValueError('prior target/support scope differs')
    g = dict(raw_geometry=counts['raw_upper']>=23,raw_witness=counts['raw_witness']>=23,
             selected_geometry=counts['selected_upper']>=12,selected_witness=counts['selected_witness']>=12)
    if not g['raw_geometry']:
        decision = 'change_candidate_geometry'
    elif not g['raw_witness']:
        decision = 'actual_crop_witness_insufficient'
    elif not g['selected_geometry']:
        decision = 'change_candidate_selection'
    elif not g['selected_witness']:
        decision = 'selected_crop_witness_insufficient'
    else:
        decision = 'actual_crop_capacity_supports_new_mask_mechanism'
    return decision,g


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
    _,held = split(cohort)
    crowded = json.loads(Path(f['crowded_raw']).read_bytes())
    targets = missed_targets(crowded,{s.key for s in held})
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    output = Path(f['result_path']).parent
    cases = []
    counts = Counter()
    for s in held:
        if s.key not in targets:
            continue
        c = inspect(cohort,s,targets[s.key],f,digest,output)
        cases.append(c)
        counts.update(c['counts'])
        print(s.key,c['counts'],flush=True)
    decision,g = decide(counts)
    result = dict(freeze_sha256=digest,bindings=f['bindings'],summary=dict(counts),gate=g,cases=cases,decision=decision)
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(summary=result['summary'],gate=g,decision=decision),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
