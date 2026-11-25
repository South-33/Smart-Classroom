"""Confirm optimistic nominal-camera support using actual visible mesh masks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random

from pipeline.passage.benchmark.mask_scope import ROLES, validate_mask_scope
from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.joint_diverse_curriculum import acquire, plan
from pipeline.passage.experiment.transfer_feasibility import edge_geometry_capacity as geometry
from pipeline.passage.experiment.transfer_feasibility.edge_visibility_preflight import measure_actor
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import bound_bytes
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.matched_curriculum_preflight import physical_events
from pipeline.passage.training.rendered_observation import (
    active_camera_payload, discover_blender, _run_blender, sampled_actor_trajectory_on_clock,
    slice_owned_world_render_spec,
)


P=Path('pipeline/passage')
OUT=P/'experiment/transfer_feasibility/output/edge-mesh-confirmation-v1'
RECEIPT=P/'benchmark/receipts/transfer-edge-geometry-capacity-v2-result-20261125.json'
FPS=15.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')


def background(group,meta):
    i=int(group.split('-')[-1]); rng=random.Random(meta['seed'])
    if plan.camera_settings(rng,i,'train')!=meta['camera']:
        raise ValueError('camera seed differs')
    # Consume exactly the original plan's draws preceding nuisance(). Full
    # original trajectories are verified below, including every nuisance actor.
    rng.uniform(4600,6400); rng.uniform(1.96,2.10); rng.uniform(2.62,2.77); rng.randrange(2)
    rng.uniform(1.35,1.88); rng.uniform(1.35,1.88); rng.uniform(.9,1.5); rng.uniform(.9,1.5)
    return plan.nuisance(rng,i%5)


def band_keys(spec):
    return {(a['actor_id'],s['source_frame'],role) for a in spec['actors'] if a['actor_id'] in ('first','second')
            for s in a['trajectory']['samples'] if s['actor_present'] and abs(s['position_m'][1])<=.25 for role in ROLES}


def same_events(actual, expected, offset_ms=0.):
    """Match actor/direction before time; simultaneous events may reorder."""
    key=lambda e:(e['actor_id'],e['direction'],e['timestamp_ms'])
    return len(actual)==len(expected) and all(
        key(a)[:2]==key(b)[:2] and abs(a['timestamp_ms']+offset_ms-b['timestamp_ms'])<=1
        for a,b in zip(sorted(actual,key=key),sorted(expected,key=key),strict=True))


def prepare():
    prior=json.loads(RECEIPT.read_bytes()); f=json.loads(bound_bytes(Path(prior['freeze_path']),prior['freeze_sha256']))
    for path,digest in f['bindings']['files'].items(): bound_bytes(Path(path),digest)
    raw=json.loads(bound_bytes(Path(prior['result_path']),prior['result_sha256']))
    if raw['decision']!='render_confirmation_warranted' or raw['freeze_sha256']!=prior['freeze_sha256']:
        raise ValueError('prior gate differs')
    source=json.loads(Path(f['plan']).read_bytes()); nominal=active_camera_payload()
    if nominal!=f['nominal_cameras']: raise ValueError('nominal optics changed')
    by={(r['group'],r['arm']):r for r in source['rows'] if r['split']=='train'}
    scene,_=reference_classroom(); door=(scene.doorway_min_x,scene.doorway_max_x)
    rows=[]; prepared=[]
    for g in sorted({r['key'][0] for r in raw['cases']}):
        meta=source['metadata'][g]; nuisance=background(g,meta)
        for arm,targets in geometry.reconstruct(g,meta).items():
            row=by[g,arm]; old=json.loads(bound_bytes(Path(row['spec_path']),row['spec_sha256'])); actors=(*targets,*nuisance)
            if [a.actor_id for a in actors]!=[a['actor_id'] for a in old['actors']]: raise ValueError('actor order differs')
            spec=copy.deepcopy(old); spec['fps']=FPS; spec['cameras']=nominal
            for a,v,original in zip(actors,spec['actors'],old['actors'],strict=True):
                geometry.verify_path(a,original)
                v['trajectory']=sampled_actor_trajectory_on_clock(a,fps=FPS,duration_seconds=spec['duration_seconds'])
            native=physical_events(spec,door)
            if not same_events(native,row['events']):
                raise ValueError('native physical events differ')
            keys=band_keys(spec); ticks={k[1] for k in keys}
            if not ticks: raise ValueError('no deciding ticks')
            # Keep one context tick on either side, and every frame in between.
            start=max(0,min(ticks)-1); end=min(round(FPS*spec['duration_seconds']),max(ticks)+1)
            folder=OUT/g/arm; sliced=slice_owned_world_render_spec(spec,output_dir=folder/'render',world_start_ms=start*1000/FPS,world_end_ms=end*1000/FPS)
            if sliced['diagnostic_window']['world_source_frame_first']!=start or sliced['diagnostic_window']['world_source_frame_last']!=end or band_keys(sliced)!={(a,t-start,role) for a,t,role in keys}:
                raise ValueError('deciding band slice differs')
            events=physical_events(sliced,door)
            if not same_events(events,native,start*1000/FPS):
                raise ValueError('window omitted physical event')
            # Also require the previous geometry audit's entire near-plane tick census.
            prev=next(c for c in raw['cases'] if c['key']==[g,arm])
            required={(a['actor'],s['tick'],role) for a in prev['arms']['nominal_15'] for s in a['samples'] for role in ROLES}
            if keys!=required: raise ValueError('geometry band schedule differs')
            path=folder/'render-spec.json'; prepared.append((path,sliced))
            rows.append(dict(key=[g,arm],spec_path=path.as_posix(),original_spec_sha256=row['spec_sha256'],events=events,world_events=native,world_first=start,world_last=end,required=sorted(band_keys(sliced)),frames=end-start+1,actors=len(actors)))
    if len(rows)!=18: raise ValueError('expected 18 matched scenes')
    for row,(path,spec) in zip(rows,prepared,strict=True):
        write(path,spec); row['spec_sha256']=sha(path)
    write(OUT/'plan.json',dict(prior_receipt_sha256=sha(RECEIPT),nominal_cameras=nominal,rows=rows))
    print('prepared',len(rows),'windows',sum(r['frames'] for r in rows),'paired frames',sum(r['frames']*r['actors']*2 for r in rows),'masks',sha(OUT/'plan.json'))


def run(freeze_path):
    raw=freeze_path.read_bytes(); f=json.loads(raw); freeze_sha=hashlib.sha256(raw).hexdigest()
    for path,digest in f['bindings']['files'].items(): bound_bytes(Path(path),digest)
    rows=json.loads(Path(f['plan']).read_bytes())['rows']; blender=discover_blender()
    if str(blender.resolve())!=f['blender_path']: raise ValueError('renderer path differs')
    prepared=[]
    for row in rows:
        path=Path(row['spec_path']); spec=json.loads(bound_bytes(path,row['spec_sha256']))
        required=set(map(tuple,row['required']))
        if band_keys(spec)!=required: raise ValueError('frozen measurement schedule differs')
        prepared.append((row,path,spec,required))
    cases=[]; hashes={}
    for row,path,spec,required in prepared:
        folder=Path(spec['output_dir']); checkpoint=path.parent/'result.json'
        binding=dict(freeze_sha256=freeze_sha,spec_sha256=row['spec_sha256']); manifest_path=folder/'render-manifest.json'
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint binding differs')
            source_rows(folder,saved['case']['source_sha256'])
        else:
            if not manifest_path.exists(): _run_blender(blender,path)
            manifest=json.loads(manifest_path.read_bytes())
            # Include bracketing samples as required by the existing measurement
            # helper, even if a bracket lies just outside the band.
            events={e['actor_id']:e for e in row['events']}; schedule=set(required)
            for a in spec['actors']:
                if a['actor_id'] not in ('first','second'): continue
                if a['actor_id'] in events:
                    t=events[a['actor_id']]['timestamp_ms']*FPS/1000
                    if abs(t-round(t))<1e-7: t=round(t)
                    brackets={math.floor(t),math.ceil(t)}
                else:
                    brackets={min(a['trajectory']['samples'],key=lambda s:(abs(s['position_m'][1]),s['source_frame']))['source_frame']}
                schedule.update((a['actor_id'],t,role) for t in brackets for role in ROLES)
            paths=validate_mask_scope(spec,manifest,schedule,required)
            truth=acquire.validate_physical(row,spec,manifest); masks=validate_visible_actor_masks(folder,manifest); masks.pop('visible_boxes')
            digest=acquire.source_digest(folder,manifest); source_rows(folder,digest)
            actors=[measure_actor(a,events.get(a['actor_id']),FPS,folder,paths,(spec['height'],spec['width']),set()) for a in spec['actors'] if a['actor_id'] in ('first','second')]
            case=dict(key=row['key'],spec_sha256=row['spec_sha256'],source_sha256=digest,physical=truth,masks=masks,actors=actors,render_seconds=manifest['total_seconds'])
            saved=dict(binding=binding,case=case); write(checkpoint,saved)
        cases.append(saved['case']); hashes[checkpoint.as_posix()]=sha(checkpoint)
        print('verified',row['key'],[(a['actor'],a['support']['visible_ticks'],a['support']['adjacent_same_edge']) for a in saved['case']['actors']],flush=True)
    groups=sorted({c['key'][0] for c in cases}); families=[dict(group=g,qualified=all(a['support']['adjacent_same_edge'] for c in cases if c['key'][0]==g for a in c['actors'])) for g in groups]
    summary={}
    for arm in ('positive','retreat','counterflow'):
        for cross in (True,False):
            v=[a['support'] for c in cases if c['key'][1]==arm for a in c['actors'] if (a['event'] is not None)==cross]
            if v: summary[f'{arm}_{"cross" if cross else "retreat"}']=dict(actors=len(v),**{k:sum(a[k] for a in v) for k in ('band_ticks','visible_ticks','both_views_ticks','adjacent_same_edge')})
    n=sum(g['qualified'] for g in families)
    write(Path(f['result_path']),dict(freeze_sha256=freeze_sha,bindings=f['bindings'],decision='owned_mask_support_passed' if n>=4 else 'owned_mask_support_failed',qualified_families=n,families=families,summary=summary,cases=cases,checkpoint_hashes=hashes))
    print(json.dumps(dict(qualified=n,summary=summary),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); group=parser.add_mutually_exclusive_group(required=True); group.add_argument('--prepare',action='store_true'); group.add_argument('--freeze',type=Path); args=parser.parse_args()
    if args.prepare: prepare()
    else: run(args.freeze)
