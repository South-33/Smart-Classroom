"""Full-episode ankle-ray support diagnostic on consumed synthetic scenes.

Use the production pose runner with oracle visible-mask boxes and ownership.
No fit, face features, exact roots in inference, or real prediction access.
The stationary projected ankle is a proxy, not measured plantar contact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.detection.prepare import prepare_detector_frame_for_shape
from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.mask_scope import ROLES, validate_mask_scope
from pipeline.passage.experiment.temporal_transfer_state.probe import ray
from pipeline.passage.experiment.transfer_feasibility.probe import RADIUS
from pipeline.passage.training.source_binding import sha256_file
from pipeline.pose.yolo_pose_frame import YoloPoseFrameRunner, match_pose_to_tracks


P = Path('pipeline/passage')
FAMILIES = ('train-04', 'train-07', 'train-11', 'train-23', 'train-27', 'train-31')
ARMS = ('positive', 'retreat', 'counterflow')
TARGETS = ('first', 'second')
LEGS = ((13, 15), (14, 16))
CONFIDENCE = .25
ANKLE_HEIGHTS = (0., .25)
ROOT_REACH = .65
PIXEL_ERROR = 2.
STATIONARY_RADIUS = .10


def load(path, digest):
    path = Path(path)
    if sha256_file(path) != digest:
        raise ValueError(f'input digest differs: {path}')
    return json.loads(path.read_bytes())


def ankle_interval(camera, shape, point):
    """Conservative signed-axis interval conditional on low ankle height."""
    height, width = shape
    x, y = point
    origin = np.asarray(camera['origin'])
    ends = []
    for dx in (-PIXEL_ERROR, PIXEL_ERROR):
        for dy in (-PIXEL_ERROR, PIXEL_ERROR):
            d = ray(camera, (x+dx+.5)/width, (y+dy+.5)/height, height/width)
            if d[2] >= -1e-8:
                return None
            for z in ANKLE_HEIGHTS:
                t = (z-origin[2])/d[2]
                if t <= 0:
                    return None
                ends.append(origin[:2]+t*d[:2])
    center_ray = ray(camera, (x+.5)/width, (y+.5)/height, height/width)
    midpoint = origin[:2]-origin[2]/center_ray[2]*center_ray[:2]
    values = np.asarray(ends)[:, 1]
    return dict(lo=float(values.min()-ROOT_REACH), hi=float(values.max()+ROOT_REACH),
                floor_xy=midpoint.tolist())


def visible_leg(points, mask, leg):
    points = np.asarray(points, dtype=float)
    if points.shape != (17,3) or not np.isfinite(points).all():
        raise ValueError('invalid pose output')
    h,w = mask.shape
    for k in leg:
        x,y,confidence = points[k]
        ix,iy = np.rint([x,y]).astype(int)
        if not (confidence>=CONFIDENCE and PIXEL_ERROR<ix<w-1-PIXEL_ERROR
                and PIXEL_ERROR<iy<h-1-PIXEL_ERROR and mask[iy,ix]):
            return False
    return np.linalg.norm(points[leg[0],:2]-points[leg[1],:2])>=2.


def stationary(samples, times):
    """Retain only consecutive three-frame low-motion projected ankle runs."""
    kept=set()
    for i in range(1,len(samples)-1):
        seq=samples[i-1:i+2]
        if any(s is None for s in seq) or not np.allclose(np.diff(times[i-1:i+2]),125.,rtol=0,atol=1e-6):
            continue
        p=np.asarray([s['floor_xy'] for s in seq])
        if np.linalg.norm(p[:,None,:]-p[None,:,:],axis=2).max()<=STATIONARY_RADIUS:
            kept.update((i-1,i,i+1))
    return kept


def classify(intervals):
    """Intersect root intervals; contradictory observations are not anchors."""
    if not intervals:
        return dict(lo=None,hi=None,side=None,conflict=False)
    lo=max(s['lo'] for s in intervals); hi=min(s['hi'] for s in intervals)
    conflict=lo>hi
    side=None if conflict else 'inside' if lo>=RADIUS else 'outside' if hi<=-RADIUS else None
    return dict(lo=lo,hi=hi,side=side,conflict=conflict)


def score_actor(samples, times, roots, events):
    """Audit containment and ordered signed-side capacity; not settled events."""
    arms={}
    for mode in ('all_supported','stationary'):
        allowed={k:set(range(len(times))) if mode=='all_supported' else stationary(v,times)
                 for k,v in samples.items()}
        rows=[]
        for i,root in enumerate(roots):
            evidence=[v[i] for k,v in samples.items() if i in allowed[k] and v[i] is not None]
            result=classify(evidence)
            valid=not result['conflict'] and (not evidence or result['lo']<=root<=result['hi'])
            rows.append(dict(timestamp_ms=times[i],root_y_m=float(root),evidence=len(evidence),valid=bool(valid),**result))
        anchors=[(r['timestamp_ms'],r['side']) for r in rows if r['side'] is not None]
        seq=[v for j,v in enumerate(anchors) if j==0 or v[1]!=anchors[j-1][1]]
        predicted=[dict(direction='entry' if b[1]=='inside' else 'exit',before_ms=a[0],after_ms=b[0])
                   for a,b in zip(seq,seq[1:])]
        # The anchors constrain order only. No use of truth in anchor formation.
        # Bracket each physical crossing by last old-side and first new-side anchor.
        for e in predicted:
            before='outside' if e['direction']=='entry' else 'inside'
            e['before_ms']=max(t for t,side in anchors if side==before and t<e['after_ms'])
        matched=(len(events)==len(predicted) and all(
            a['direction']==b['direction'] and a['before_ms']<=b['timestamp_ms']<=a['after_ms']
            for a,b in zip(predicted,events)))
        retreat_anchor=bool(anchors) if not events else True
        wrong=sum((r['side']=='inside' and r['root_y_m']<RADIUS) or
                  (r['side']=='outside' and r['root_y_m']>-RADIUS) for r in rows)
        arms[mode]=dict(rows=rows,anchors=len(anchors),wrong_anchors=wrong,
                        conflicts=sum(r['conflict'] for r in rows),
                        invalid_intervals=sum(not r['valid'] for r in rows),
                        supported_ticks=sum(r['evidence']>0 for r in rows),
                        transitions=predicted,qualified=bool(matched and retreat_anchor and not wrong
                        and all(r['valid'] for r in rows)))
    return arms


def inputs(freeze):
    files=freeze['bindings']['files']
    plan=load(freeze['plan'],files[freeze['plan']])
    acquisition=load(freeze['acquisition'],files[freeze['acquisition']])
    if acquisition['plan_sha256']!=files[freeze['plan']]:
        raise ValueError('plan lineage differs')
    keys={(g,a) for g in FAMILIES for a in ARMS}
    selected=[r for r in plan['rows'] if r['split']=='train' and (r['group'],r['arm']) in keys]
    sources={(r['group'],r['arm']):r for r in acquisition['rows'] if r['split']=='train'}
    if len(selected)!=len(keys) or {(r['group'],r['arm']) for r in selected}!=keys:
        raise ValueError('incomplete training selection')
    pairs=[]
    for row in selected:
        source=sources[row['group'],row['arm']]
        if source['source']['spec_sha256']!=row['spec_sha256']:
            raise ValueError('source spec differs')
        spec=load(row['spec_path'],row['spec_sha256'])
        folder=Path(spec['output_dir'])
        manifest=json.loads((folder/'render-manifest.json').read_bytes())
        if manifest['spec_sha256']!=row['spec_sha256']:
            raise ValueError('render spec differs')
        required={(a['actor_id'],s['source_frame'],role) for a in spec['actors']
                  for s in a['trajectory']['samples'] if s['actor_present'] for role in ROLES}
        scheduled={(r['actor_id'],r['source_frame'],r['role']) for r in manifest['actor_masks']}
        paths=validate_mask_scope(spec,manifest,scheduled,required)
        frames,_=source_rows(folder,source['source']['source_sha256'])
        n=manifest['source_frames']
        if {(r['role'],r['source_frame']) for r in frames}!={(role,i) for role in ROLES for i in range(n)}:
            raise ValueError('RGB frame coverage differs')
        pairs.append((row,spec,folder,manifest,paths,frames))
    return pairs


def measure(pair,runner,detector_shape):
    row,spec,folder,manifest,paths,frames=pair
    n=manifest['source_frames']; shape=(spec['height'],spec['width'])
    times=[s['timestamp_ms'] for s in manifest['samples']]
    if len(times)!=n or not np.allclose(np.diff(times),125.,rtol=0,atol=1e-6):
        raise ValueError('native clock differs')
    names=[a['actor_id'] for a in spec['actors']]
    samples={a:{(role,k):[None]*n for role in ROLES for k in range(2)} for a in TARGETS}
    counts=dict(frames=0,visible_targets=0,matched_targets=0,visible_legs=0,projectable_legs=0)
    for offset in range(0,len(frames),2):
        batch=frames[offset:offset+2]
        images=[]
        for r in batch:
            im=cv2.imread(str(folder/r['path']))
            if im is None or im.shape[:2]!=shape:
                raise ValueError('invalid RGB')
            images.append(prepare_detector_frame_for_shape(im,detector_shape))
        detections,*_=runner.infer_frames(images)
        for frame,detection in zip(batch,detections,strict=True):
            role,tick=frame['role'],frame['source_frame']
            boxes={}; masks={}
            for k,a in enumerate(names):
                im=cv2.imread(str(folder/paths[a,tick,role]),cv2.IMREAD_GRAYSCALE)
                if im is None or im.shape!=shape:
                    raise ValueError('invalid mask')
                mask=im>0
                yy,xx=np.nonzero(mask)
                if len(xx):
                    boxes[k]=(float(xx.min()),float(yy.min()),float(xx.max()+1),float(yy.max()+1))
                    masks[k]=mask
            # All visible actors participate, including background people.
            matched=match_pose_to_tracks(detection,boxes,detector_shape=detector_shape,original_shape=shape)
            counts['frames']+=1
            for a in TARGETS:
                k=names.index(a)
                counts['visible_targets']+=int(k in boxes)
                if k not in matched:
                    continue
                counts['matched_targets']+=1
                points=np.asarray(matched[k],dtype=float)
                for j,leg in enumerate(LEGS):
                    if not visible_leg(points,masks[k],leg):
                        continue
                    counts['visible_legs']+=1
                    v=ankle_interval(spec['cameras'][role],shape,points[leg[1],:2])
                    if v is not None:
                        counts['projectable_legs']+=1
                        samples[a][role,j][tick]=v
    result=[]
    for a in TARGETS:
        s=next(a0['trajectory']['samples'] for a0 in spec['actors'] if a0['actor_id']==a)
        roots=np.array([v['position_m'][1] for v in s])
        rendered=np.array([next(v['root_m'][1] for v in tick['actors'] if v['actor_id']==a) for tick in manifest['samples']])
        if not np.allclose(roots,rendered,atol=1e-6,rtol=0):
            raise ValueError('physical root differs')
        events=[e for e in row['events'] if e['actor_id']==a]
        result.append(dict(actor=a,events=events,arms=score_actor(samples[a],times,roots,events),
                           legs=[dict(role=k[0],leg=k[1],samples=v) for k,v in samples[a].items()]))
    return dict(key=[row['group'],row['arm']],counts=counts,actors=result)


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes()); files=f['bindings']['files']
    for path,digest in files.items():
        if sha256_file(Path(path))!=digest:
            raise ValueError('frozen input differs: '+path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper binding differs')
    pairs=inputs(f)
    config=load(f['production_config'],files[f['production_config']])['model']
    model=Path(f['model'])
    if model.resolve()!=(Path(f['production_config']).parent/config['topdown_pose_model']).resolve():
        raise ValueError('model differs from production pose config')
    width,height=config['topdown_pose_input']
    cv2.setNumThreads(1)
    runner=YoloPoseFrameRunner(model,input_size=(width,height))
    try:
        cases=[]
        for pair in pairs:
            c=measure(pair,runner,(height,width))
            cases.append(c)
            print('measured',c['key'],flush=True)
    finally:
        runner.close()
    summary={}
    for mode in ('all_supported','stationary'):
        actors=[a for c in cases for a in c['actors']]
        values=[a['arms'][mode] for a in actors]
        families=[g for g in FAMILIES if all(a['arms'][mode]['qualified'] for c in cases if c['key'][0]==g for a in c['actors'])]
        summary[mode]=dict(families=families,qualified_crossing_actors=sum(bool(a['events']) and a['arms'][mode]['qualified'] for a in actors),
                           qualified_retreat_actors=sum(not a['events'] and a['arms'][mode]['qualified'] for a in actors),
                           **{k:sum(v[k] for v in values) for k in ('supported_ticks','anchors','wrong_anchors','conflicts','invalid_intervals')})
    s=summary['stationary']
    passed=len(s['families'])>=4 and s['wrong_anchors']==s['invalid_intervals']==0
    payload=dict(freeze_sha256=hashlib.sha256(freeze_path.read_bytes()).hexdigest(),bindings=f['bindings'],
                 decision='foot_anchor_gate_passed' if passed else 'foot_anchor_gate_failed',summary=summary,
                 counts={k:sum(c['counts'][k] for c in cases) for k in cases[0]['counts']},cases=cases)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,counts=payload['counts']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
