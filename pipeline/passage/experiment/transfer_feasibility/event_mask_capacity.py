"""Measure event capacity of exclusive actual-crop mask witnesses.

All alternatives use synthetic truth. Preserve every original >=.8 credited
row, even when it fails the stricter instance IoU gate. No anonymous selector
or event decoder is trained by this audit.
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
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import (
    inspect_scene, assert_observation_parity,
)
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import (
    observation_index, owner_groups, local_paths, native_candidates, role_controls,
)
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import (
    oracle_rows, evaluate,
)
from pipeline.passage.experiment.transfer_feasibility.observable_history import (
    anonymous, exact_extent, evaluate as history_evaluate,
)
from pipeline.passage.experiment.transfer_feasibility.predicted_crop_capacity import (
    allocate, bounds, frame_audit, selected_ids,
)
from pipeline.passage.experiment.transfer_feasibility.prototype_capacity import (
    decode, quality, xyxy,
)
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import truth_frames, visible_masks
from pipeline.passage.training.source_binding import sha256_file


ARMS = ('control', 'raw_stock', 'selected_fit', 'raw_fit')


def alternatives(record, names, protected):
    """Never reuse a protected stock candidate, or assign a candidate twice."""
    targets = [i for i in record['targets'] if names[i] not in protected.values()]
    out = {}
    for arm,edges,ids in (
            ('raw_stock','existing','raw_ids'),
            ('selected_fit','witness','selected_ids'),
            ('raw_fit','witness','raw_ids')):
        allowed = set(record[ids])-set(protected)
        graph = {i:record[edges][str(i)] for i in targets}
        out[arm] = allocate(graph,[],targets,allowed)
    return out


def witness_mask(frame, record, target, candidate, truth, proto):
    raw = frame.candidates
    b = xyxy(raw[[candidate]])
    crop = bounds(b,frame.original_hw)[0].tolist()
    candidates = [raw[candidate,5:]]
    # The previous audit transfers coefficients only across equal native crops.
    for j in record['existing'][str(target)]:
        if bounds(xyxy(raw[[j]]),frame.original_hw)[0].tolist()==crop:
            candidates.append(raw[j,5:])
    for fit in record['fits']:
        if fit['truth_index']==target and candidate in fit['candidates'] and fit['coeff'] is not None:
            candidates.append(fit['coeff'])
    for c in candidates:
        mask = decode(proto,np.asarray(c,np.float32)[None],b,frame.input_hw)
        iou,purity = quality(truth,mask)
        if iou[0]>=.5 and purity[0]>=.8:
            box = np.clip(b[0]/2,0,np.array([320,240,320,240]))
            return (obs.pack(mask[0]),box.astype(np.float32),float(raw[candidate,4]),
                    float(purity[0])),float(iou[0])
    raise ValueError('allocated witness fails stock actual-crop decoder')


def recover(frame, record, truth, names, credits, data):
    # JSON round-trip gives a common key contract for reused and new records.
    record = json.loads(json.dumps(record))
    if record['frame']!=frame.index or len(names)!=len(truth):
        raise ValueError('target/actor clock differs')
    proto = torch.as_tensor(frame.prototypes,device='cuda')
    raw = frame.candidates
    selected = selected_ids(raw,frame.selected)
    if selected.tolist()!=record['selected_ids']:
        raise ValueError('stock selected identity differs')
    masks = decode(proto,raw[selected,5:],xyxy(raw[selected]),frame.input_hw)
    kept = [int(j) for j,m in zip(selected,masks,strict=True) if m.any()]
    packed = np.asarray([obs.pack(m) for m in masks if m.any()],np.uint8).reshape(-1,9600)
    if not np.array_equal(packed,frame.masks):
        raise ValueError('stock selected masks differ')
    a,b = map(int,data['offsets'][frame.index:frame.index+2])
    row_for = dict(zip(kept,range(a,b),strict=True))
    protected = {j:credits[k][0] for j,k in row_for.items()
                 if credits[k][0] is not None and credits[k][1]>=.8}
    assignments = alternatives(record,names,protected)
    out = {}
    for arm,allocation in assignments.items():
        additions = []
        for i,j in allocation.items():
            if j in protected:
                raise ValueError('protected resource reused')
            if arm=='raw_stock' and j not in record['existing'][str(i)]:
                raise ValueError('stock arm uses fitted mask')
            (mask,box,score,purity),iou = witness_mask(frame,record,i,j,truth[i],proto)
            additions.append(dict(candidate=j,replace=row_for.get(j),mask=mask,box=box,
                                  confidence=score,credit=(names[i],purity),iou=iou))
        out[arm] = additions
    return out,dict(targets=len(record['targets']),already_credited=sum(
        names[i] in protected.values() for i in record['targets']),
        **{arm:len(a) for arm,a in out.items()})


def augmented(data, credits, edits):
    """Replace only uncredited selected resources; append distinct raw resources."""
    masks=[];boxes=[];scores=[];owners=[];offsets=[0]
    for i,(a,b) in enumerate(zip(data['offsets'],data['offsets'][1:])):
        changes = edits.get(i,[])
        replace = {c['replace']:c for c in changes if c['replace'] is not None}
        if len(replace)!=sum(c['replace'] is not None for c in changes):
            raise ValueError('duplicate replacement')
        if not set(replace)<=set(range(a,b)):
            raise ValueError('replacement outside frame')
        def append(c):
            masks.append(c['mask']);boxes.append(c['box']);scores.append(c['confidence']);owners.append(c['credit'])
        for j in range(a,b):
            if j in replace:
                if credits[j][0] is not None and credits[j][1]>=.8:
                    raise ValueError('protected original observation lost')
                append(replace[j])
            else:
                masks.append(data['masks'][j]);boxes.append(data['boxes'][j])
                scores.append(data['confidence'][j]);owners.append(credits[j])
        for c in changes:
            if c['replace'] is None:
                append(c)
        offsets.append(len(masks))
    result = dict(data,masks=np.asarray(masks,np.uint8).reshape(-1,9600),
                  boxes=np.asarray(boxes,np.float32).reshape(-1,4),
                  confidence=np.asarray(scores,np.float32),offsets=np.asarray(offsets,np.int64))
    return result,owners


def gap_audit(rows, exact, credits, geometry, gap, dt):
    lo,hi=gap['break_']['ticks']
    ticks=sorted(r['frame_index'] for r in rows
                 if r['camera_role']==gap['role'] and credits[r['index']][0]==gap['owner']
                 and credits[r['index']][1]>=.8 and lo<=r['frame_index']<=hi)
    ticks=sorted(set(ticks))
    if not ticks or ticks[0]!=lo or ticks[-1]!=hi:
        raise ValueError('original gap endpoints lost')
    def connected(groups):
        return any(rows[g[0]]['camera_role']==gap['role'] and credits[g[0]][0]==gap['owner']
                   and rows[g[0]]['frame_index']<=lo and rows[g[-1]]['frame_index']>=hi for g in groups)
    return dict(ticks=ticks,max_gap_ms=max((b-a)*dt for a,b in zip(ticks,ticks[1:])),
                short_connected=connected(exact),geometry_connected=connected(geometry))


def event_audit(data,credits,truth,actors,visible,gap,dt):
    rows = observation_index(data,1000/dt)
    _,graph,extents,edge_counts = anonymous(data,rows,dt)
    exact = owner_groups(rows,credits,data)
    short,_,_=oracle_rows(exact,graph,125,rows,False)
    # Use the existing geometric edge criterion, but retain only same-owner
    # edges. This is a privileged necessary link test, not learned grouping.
    from pipeline.passage.experiment.transfer_feasibility.motion_groups import cost
    from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import chains
    masks = [[obs.unpack(m,tuple(data['shape']))] for m in data['masks']]
    boxes = [[b] for b in data['boxes']]
    times = [r['frame_index']*dt for r in rows]
    links = [(i,j) for g in short for i,j in zip(g,g[1:])
             if cost([(i,0)],j,0,boxes,masks,times)<.85]
    geometry = chains([i for g in short for i in g],links)
    local = local_paths(short,rows)
    extent,known=exact_extent(rows,exact,credits)
    hist = history_evaluate(local,native_candidates(local,dt),extents,extent,known,credits,truth,dt)
    credited=defaultdict(lambda:defaultdict(set))
    for r,(a,s) in zip(rows,credits,strict=True):
        if a is not None and s>=.8:
            if r['camera_role'] not in visible[a][r['frame_index']]:
                raise ValueError('credit without owned pixels')
            credited[a][r['frame_index']].add(r['camera_role'])
    return dict(short=evaluate(short,rows,credits,truth,dt),
                geometric_short=evaluate(geometry,rows,credits,truth,dt),
                history=hist['arms'],edges=edge_counts,
                controls=role_controls(actors,visible,credited,truth,dt),
                gap=gap_audit(rows,short,credits,geometry,gap,dt) if gap else None)


def inspect(cohort,s,records,cached,prior,actors,gap,f,digest,output):
    checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
    if checkpoint.exists():
        d=json.loads(checkpoint.read_bytes())
        if d['freeze_sha256']!=digest or d['source_sha256']!=s.source.source_sha256:
            raise ValueError('checkpoint binding differs')
        return d['case']
    data=cohort.observations(s)
    credit=cohort.audit(s,data)
    credits=credit['credits']
    rows,by=truth_frames(s)
    manifest=json.loads((s.source.folder/'render-manifest.json').read_bytes())
    if rows!=data['rows']:
        raise ValueError('source clock differs')
    names=defaultdict(list);visible=defaultdict(lambda:defaultdict(set))
    for m,v in zip(manifest['actor_masks'],credit['visible'],strict=True):
        if v:
            names[m['role'],m['source_frame']].append(m['actor_id'])
            visible[m['actor_id']][m['source_frame']].add(m['role'])
    targets=defaultdict(list)
    for d in records:
        targets[d['frame']].append(d)
    reused={d['frame']:d for d in cached} if cached is not None else None
    if reused is not None and set(reused)!=set(targets):
        raise ValueError('cached target clock differs')
    edits={a:{} for a in ARMS[1:]}
    counts=Counter();details=[]
    for frame in inspect_scene(s.source.folder,rows,s.source.source_sha256,Path(f['model']),cohort.model_sha256):
        if frame.index not in targets:
            continue
        assert_observation_parity(frame,data)
        truth=visible_masks(s,frame.row,by)
        record=frame_audit(frame,truth,targets[frame.index]) if reused is None else reused[frame.index]
        if sorted(d['truth_index'] for d in targets[frame.index])!=record['targets']:
            raise ValueError('fixed original targets differ')
        nn=names[frame.row['role'],frame.row['source_frame']]
        changes,c=recover(frame,record,truth,nn,credits,data)
        counts.update(c)
        for a,v in changes.items():
            edits[a][frame.index]=v
        details.append(dict(frame=frame.index,counts=c,additions={
            a:[{k:v for k,v in x.items() if k not in ('mask','box')} for x in changes[a]]
            for a in changes}))
    if counts['targets']!=len(records) or len(details)!=len(targets):
        raise ValueError('target extent differs')
    truth=cohort.truth(s);dt=1000/s.source.fps
    arms={'control':event_audit(data,credits,truth,actors,visible,gap,dt)}
    for arm in ARMS[1:]:
        new,owners=augmented(data,credits,edits[arm])
        arms[arm]=event_audit(new,owners,truth,actors,visible,gap,dt)
    original=prior['arms']['row_125']
    if any(arms['control']['short'][k]!=original[k] for k in ('matched','maximum_all','proposals')):
        raise ValueError('original short graph parity differs')
    if arms['control']['controls']!=prior['controls']:
        raise ValueError('original role/root controls differ')
    case=dict(key=s.key,frames=len(rows),counts=dict(counts),reused=reused is not None,
              details=details,arms=arms)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=case))
    return case


def summarize(cases):
    out={}
    for arm in ARMS:
        r={}
        for scope in ('all','negative','positive','counterflow'):
            subset=[c for c in cases if scope=='all' or c['key'][1]==scope]
            a=[c['arms'][arm] for c in subset]
            r[scope]={k:{m:sum(x[k][m] for x in a) for m in ('matched','maximum_all','extra_all')}
                      for k in ('short','geometric_short')}
            r[scope]['history']={h:{m:sum(x['history'][h][m] for x in a) for m in ('matched','maximum_all')}
                                 for h in ('all_125','all_300','exact_history')}
            r[scope]['controls']={k:{m:sum(v['arms'][k]['score'][m] for x in a for v in x['controls'])
                                    for m in ('tp','fp','fn')} for k in ('credited_role','credited_root')}
        r['gaps']=[dict(key=c['key'],**c['arms'][arm]['gap']) for c in cases if c['arms'][arm]['gap']]
        r['retains_truths']=all(set(c['arms']['control']['short']['matched_truth'])<=
                                set(c['arms'][arm]['short']['matched_truth']) for c in cases)
        out[arm]=r
    return out


def gates(summary,arm):
    a=summary[arm];base=summary['control']
    return dict(gap_clock=len(a['gaps'])==2 and all(g['short_connected'] for g in a['gaps']),
                gap_geometry=len(a['gaps'])==2 and all(g['geometry_connected'] for g in a['gaps']),
                negative_capacity=a['negative']['short']['maximum_all']<=base['negative']['short']['maximum_all']-2,
                retain_truths=a['retains_truths'],
                short_excess=a['all']['short']['extra_all']<=base['all']['short']['extra_all']-2,
                role_retention=a['all']['controls']['credited_role']['tp']>=base['all']['controls']['credited_role']['tp'],
                root_retention=a['all']['controls']['credited_root']['tp']==16)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:
            raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):
        raise ValueError('cohort bindings differ')
    def load(k):return json.loads(Path(f[k]).read_bytes())
    crowded={tuple(c['key']):c for c in load('crowded_raw')['cases']}
    cached={tuple(c['key']):c['details'] for c in load('crop_raw')['cases']}
    prior={tuple(c['key']):c for c in load('dense_raw')['sources']}
    gap={tuple(c['key']):c for c in load('gap_raw')['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if len(scenes)!=12 or set(prior)!={s.key for s in scenes} or len(gap)!=2 or len(cached)!=6:
        raise ValueError('dense scope differs')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    output=Path(f['result_path']).parent;cases=[];counts=Counter()
    for s in scenes:
        records=[d for d in crowded[s.key]['details'] if not d['baseline'] and
                 d['visible_actors']>=2 and 16<=d['area']<400]
        actors=json.loads(Path(specs[s.key]).read_bytes())['actors']
        c=inspect(cohort,s,records,cached.get(s.key),prior[s.key],actors,gap.get(s.key),f,digest,output)
        cases.append(c);counts.update(c['counts'])
        print(s.key,c['counts'],{a:(v['short']['matched'],v['short']['maximum_all'],v['gap']) for a,v in c['arms'].items()},flush=True)
    if counts['targets']!=108 or sum(c['frames'] for c in cases)!=2072:
        raise ValueError('dense target/frame extent differs')
    summary=summarize(cases);gate={a:gates(summary,a) for a in ARMS[1:]}
    passing=[a for a,g in gate.items() if all(g.values())]
    result=dict(freeze_sha256=digest,bindings=f['bindings'],counts=dict(counts),
                summary=summary,gate=gate,passing=passing,cases=cases,
                decision='event_mask_capacity_pass' if passing else 'event_mask_capacity_reject')
    publish(Path(f['result_path']),result)
    print(json.dumps(dict(counts=result['counts'],summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
