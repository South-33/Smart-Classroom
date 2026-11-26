"""Diagnose raw coefficient gains on the fixed original held crowded misses.

Same original positive ids and geometry, exact stock inference batches. This
miss-only diagnostic cannot qualify a model or estimate general recall.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import (
    inspect_scene, assert_observation_parity,
)
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    best, box, candidate_scope, decode, quality, xyxy,
)
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import split, truth_frames, visible_masks
from pipeline.passage.training.source_binding import sha256_file

ARMS = ('control','stock','balanced')


def missed_targets(crowded, held_keys):
    result = {}
    for c in crowded['cases']:
        key = tuple(c['key'])
        if key not in held_keys:
            continue
        selected = [d for d in c['details'] if not d['baseline'] and
                    d['visible_actors']>=2 and 16<=d['area']<400]
        if selected:
            result[key] = selected
    if sum(map(len,result.values()))!=40:
        raise ValueError('held original small crowded miss scope differs')
    return result


def measure(iou,purity,scores,assigned,raw_scope):
    good = (iou>=.5)&(purity>=.8)
    high = scores>.25
    return dict(assigned_qualifying=int((good&assigned).sum()),
                assigned_above=int((good&assigned&high).sum()),
                assigned_bad_above=int((~good&assigned&high).sum()),
                scope_qualifying=int((good&raw_scope).sum()),
                scope_above=int((good&raw_scope&high).sum()),
                any_qualifying=int(good.any()),any_above=int((good&high).any()),
                best_iou=float(iou.max()) if len(iou) else 0.)


def frame_digest(frame):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(frame.candidates[:,:5]).tobytes())
    h.update(np.ascontiguousarray(frame.prototypes).tobytes())
    return h.hexdigest()


def analyze_scene(s, cohort, targets, trained, trained_case, f, output, digest):
    checkpoint = output/'scenes'/s.key[0]/(s.key[1]+'.json')
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_bytes())
        if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
            raise ValueError('audit checkpoint differs')
        return saved['case']
    rows,by = truth_frames(s)
    data = {'control':cohort.observations(s)}
    models = {'control':dict(model_path=f['model'],model_sha256=cohort.model_sha256),**trained}
    for arm in ARMS[1:]:
        t = trained[arm]
        cache = trained_case['caches'][arm]
        d,hit,path = obs.observe_verified(s.source.folder,rows,s.source.source_sha256,Path(t['model_path']),
                                          t['model_sha256'],Path(cache['path']).parent)
        if not hit or path.resolve()!=Path(cache['path']).resolve() or sha256_file(path)!=cache['sha256']:
            raise ValueError('trained observation cache differs')
        data[arm] = d
    if data['control']['rows']!=rows:
        raise ValueError('source clock differs')
    wanted = defaultdict(list)
    for d in targets:
        wanted[d['frame']].append(d)
    geometry = {}
    details = {(d['frame'],d['truth_index']):dict(frame=d['frame'],truth_index=d['truth_index'],area=d['area'],arms={})
               for d in targets}
    for arm in ARMS:
        t = models[arm]
        seen = set()
        for frame in inspect_scene(s.source.folder,rows,s.source.source_sha256,Path(t['model_path']),t['model_sha256']):
            if frame.index not in wanted:
                continue
            assert_observation_parity(frame,data[arm])
            h = frame_digest(frame)
            if arm=='control':
                geometry[frame.index] = h
            elif geometry[frame.index]!=h:
                raise ValueError('frozen raw geometry, scores or prototype bytes differ')
            seen.add(frame.index)
            truth = visible_masks(s,frame.row,by)
            normal = [obs.unpack(m,frame.original_hw) for m in frame.masks]
            for d in wanted[frame.index]:
                gt = truth[d['truth_index']]
                if gt.sum()!=d['area'] or len(truth)!=d['visible_actors']:
                    raise ValueError('target visible raster differs')
                assigned = [c['id'] for c in d['branches']['many']['candidates']]
                scope,_ = candidate_scope(frame.candidates,gt,box(gt))
                ids = np.union1d(assigned,scope).astype(np.int64)
                masks = decode(torch.as_tensor(frame.prototypes,device='cuda'),frame.candidates[ids,5:],
                               xyxy(frame.candidates[ids]),frame.input_hw)
                iou,purity = quality(gt,masks)
                m = measure(iou,purity,frame.candidates[ids,4],np.isin(ids,assigned),np.isin(ids,scope))
                m['selected'] = best(gt,normal)['match']
                if arm=='control':
                    if (m['selected'] or m['assigned_qualifying']!=d['branches']['many']['pure'] or
                        bool(m['scope_qualifying'])!=d['raw_support']):
                        raise ValueError('prior raw candidate audit differs')
                details[frame.index,d['truth_index']]['arms'][arm] = m
        if seen!=set(wanted):
            raise ValueError('missing target inspection frames')
    case = dict(key=s.key,targets=list(details.values()),frames=len(wanted))
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=case))
    return case


def summarize(cases):
    targets = [t for c in cases for t in c['targets']]
    summary = {}
    for arm in ARMS:
        counts = Counter()
        for t in targets:
            m = t['arms'][arm]
            counts.update(targets=1,selected=int(m['selected']))
            for k in ('assigned_qualifying','assigned_above','assigned_bad_above','scope_qualifying','scope_above'):
                counts[k+'_targets'] += int(m[k]>0)
                counts[k+'_candidates'] += m[k]
            for k in ('any_qualifying','any_above'):
                counts[k+'_targets'] += m[k]
        summary[arm] = dict(counts)
    for arm in ARMS[1:]:
        for k in ('assigned_qualifying','scope_qualifying','any_qualifying','any_above'):
            summary[arm][k+'_new'] = sum(t['arms'][arm][k]>0 and not t['arms']['control'][k] for t in targets)
            summary[arm][k+'_lost'] = sum(not t['arms'][arm][k] and t['arms']['control'][k]>0 for t in targets)
    return summary


def decision(summary):
    c,s,b = (summary[x] for x in ARMS)
    # Either matched arm may have a material raw gain hidden by fixed ranking.
    g = dict(stock_raw_gain=s['any_qualifying_targets']>=c['any_qualifying_targets']+8,
             stock_no_loss=s['any_qualifying_lost']==0,
             balanced_raw_gain=b['any_qualifying_targets']>=c['any_qualifying_targets']+8,
             balanced_no_loss=b['any_qualifying_lost']==0,
             balanced_gain_stock=b['any_qualifying_targets']>=s['any_qualifying_targets']+5)
    material = (g['stock_raw_gain'] and g['stock_no_loss']) or (g['balanced_raw_gain'] and g['balanced_no_loss'])
    return ('raw_coefficient_gain_ranking_limited' if material else 'change_query_conditioned_coefficients'),g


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
    coefficient = json.loads(Path(f['coefficient_raw']).read_bytes())
    targets = missed_targets(crowded,{s.key for s in held})
    trained_cases = {tuple(c['key']):c for c in coefficient['cases']}
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    output = Path(f['result_path']).parent
    cases = []
    for s in held:
        if s.key not in targets:
            continue
        c = analyze_scene(s,cohort,targets[s.key],coefficient['training'],trained_cases[s.key],f,output,digest)
        cases.append(c)
        print(s.key,len(c['targets']),flush=True)
    summary = summarize(cases)
    name,g = decision(summary)
    result = dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=g,cases=cases,decision=name)
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(summary=summary,gate=g,decision=name),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
