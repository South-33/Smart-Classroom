"""Measure real rendered owned-mask support near the doorway before any fit.

This is a privileged synthetic source preflight, not a detector or counter.
The near-plane band, event centers and actor ownership are audit-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import bound_bytes


ROLES = ('inside', 'outside')
BAND_M = .25


def mask_stats(mask):
    if mask.ndim != 2 or not np.isin(mask, (0, 255)).all():
        raise ValueError('expected binary visible-actor mask')
    return dict(area=int(np.count_nonzero(mask)), left=int(np.count_nonzero(mask[:, 0])),
                right=int(np.count_nonzero(mask[:, -1])))


def support(rows, brackets):
    by = {(r['tick'], r['role']): r for r in rows}
    if len(by) != len(rows):
        raise ValueError('duplicate mask sample')
    ticks = sorted({r['tick'] for r in rows if r['in_band']})
    if any((t, role) not in by for t in set(ticks) | set(brackets) for role in ROLES):
        raise ValueError('incomplete paired mask samples')
    def visible(t):
        return any(by[t, role]['area'] for role in ROLES)
    def edge(t, role, side):
        return by[t, role][side] > 0
    return dict(band_ticks=len(ticks), visible_ticks=sum(visible(t) for t in ticks),
                both_views_ticks=sum(all(by[t, role]['area'] > 0 for role in ROLES) for t in ticks),
                bracket_ticks=list(brackets), bracket_visible=sum(visible(t) for t in brackets),
                edge_ticks=sum(any(edge(t, role, side) for role in ROLES for side in ('left','right')) for t in ticks),
                adjacent_same_edge=any(t+1 in ticks and edge(t, role, side) and edge(t+1, role, side)
                                       for t in ticks for role in ROLES for side in ('left','right')))


def measure_actor(actor, event, fps, folder, masks, size, extra_ticks):
    samples = actor['trajectory']['samples']
    present = [r for r in samples if r['actor_present']]
    if not present or any(r['source_frame'] != i for i, r in enumerate(samples)):
        raise ValueError('invalid source trajectory')
    if event is None:
        nearest = min(present, key=lambda r: (abs(r['position_m'][1]), r['source_frame']))
        brackets = [nearest['source_frame']]
        center_ms = nearest['timestamp_ms']
    else:
        tick = event['timestamp_ms'] * fps / 1000
        if abs(tick-round(tick)) < 1e-7:
            tick = round(tick)
        brackets = sorted({math.floor(tick), math.ceil(tick)})
        center_ms = event['timestamp_ms']
    band = {r['source_frame'] for r in present if abs(r['position_m'][1]) <= BAND_M}
    rows = []
    for t in sorted(band | set(brackets) | extra_ticks):
        if not 0 <= t < len(samples) or not samples[t]['actor_present']:
            raise ValueError('requested absent/out-of-range actor sample')
        for role in ROLES:
            path = masks[actor['actor_id'], t, role]
            mask = cv2.imread(str(folder/path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != size:
                raise ValueError(f'invalid mask shape: {path}')
            rows.append(dict(tick=t, role=role, y_m=samples[t]['position_m'][1], in_band=t in band,
                             **mask_stats(mask)))
    return dict(actor=actor['actor_id'], event=event, center_ms=center_ms,
                min_abs_y_m=min(abs(r['position_m'][1]) for r in present),
                support=support(rows, brackets), samples=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--freeze',type=Path,required=True)
    args=parser.parse_args(); raw=args.freeze.read_bytes(); f=json.loads(raw)
    for path,digest in f['bindings']['files'].items():
        bound_bytes(Path(path),digest)
    def load(k):
        return json.loads(bound_bytes(Path(f[k]),f['bindings']['files'][f[k]]))
    plan=load('plan'); acquired=load('acquisition'); audit=load('gap_visibility')
    if acquired['plan_sha256']!=f['bindings']['files'][f['plan']]:
        raise ValueError('acquisition plan mismatch')
    plan_rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    source={(r['group'],r['arm']):r for r in acquired['rows'] if r['split']=='train'}
    old={tuple(c['key']):c for c in audit['cases']}
    groups={key[0] for key in old if key[1]=='counterflow'}
    scope={(g,arm) for g in groups for arm in ('positive','retreat','counterflow')} | {k for k in old if k[1]=='negative'}
    if len(groups)!=6 or len(scope)!=23 or set(map(tuple,f['cases']))!=scope:
        raise ValueError('frozen deciding scope differs')
    rows=[]; replay={'true_counterflow':0,'wrong_negative':0}
    for key in sorted(scope):
        row=plan_rows[key]; a=source[key]['source']; spec=json.loads(bound_bytes(Path(row['spec_path']),row['spec_sha256']))
        if spec['fps']!=8 or a['spec_sha256']!=row['spec_sha256']:
            raise ValueError('source plan binding differs')
        folder=Path(spec['output_dir']); _,digest=source_rows(folder,a['source_sha256'])
        manifest=json.loads((folder/'render-manifest.json').read_bytes())
        masks={(r['actor_id'],r['source_frame'],r['role']):Path(r['path']) for r in manifest['actor_masks']}
        if len(masks)!=len(manifest['actor_masks']) or manifest['spec_sha256']!=row['spec_sha256']:
            raise ValueError('mask timeline or spec binding differs')
        previous=old.get(key); extra={}
        if previous:
            if previous['source_sha256']!=digest:
                raise ValueError('prior visibility source mismatch')
            for e in previous['edges']:
                for t in e['ticks']:
                    extra.setdefault(t['actor'],set()).add(t['tick'])
        events={e['actor_id']:e for e in row['events']}
        if len(events)!=len(row['events']):
            raise ValueError('unexpected multiple crossings in consumed source')
        actors=[measure_actor(actor,events.get(actor['actor_id']),spec['fps'],folder,masks,
                              (spec['height'],spec['width']),extra.get(actor['actor_id'],set()))
                for actor in spec['actors'] if actor['actor_id'] in ('first','second')]
        targets={a['actor'] for a in actors}
        replay_only=[measure_actor(actor,events.get(actor['actor_id']),spec['fps'],folder,masks,
                                   (spec['height'],spec['width']),extra[actor['actor_id']])
                     for actor in spec['actors'] if actor['actor_id'] in set(extra)-targets]
        if targets!={'first','second'} or not set(extra)<=targets|{a['actor'] for a in replay_only}:
            raise ValueError('target actor coverage differs')
        census={(a['actor'],r['tick'],r['role']):r['area'] for a in actors+replay_only for r in a['samples']}
        if previous:
            for e in previous['edges']:
                for t in e['ticks']:
                    areas={role:census[t['actor'],t['tick'],role] for role in ROLES if census[t['actor'],t['tick'],role]}
                    if areas!=t['owned_area_pixels']:
                        raise ValueError('prior gap pixel audit differs')
                    replay['true_counterflow' if key[1]=='counterflow' else 'wrong_negative']+=1
        rows.append(dict(key=key,source_sha256=digest,spec_sha256=row['spec_sha256'],
                         cameras=spec['cameras'],actors=actors,replay_only=replay_only))
        print('verified',key,[(a['actor'],a['support']) for a in actors],flush=True)
    if replay!={'true_counterflow':84,'wrong_negative':132}:
        raise ValueError(f'prior gap census differs: {replay}')
    by={tuple(r['key']):r for r in rows}; families=[]
    for g in sorted(groups):
        arms={arm: {a['actor']: a['support'] for a in by[g,arm]['actors']} for arm in ('positive','retreat','counterflow')}
        # Both targets require a same-edge adjacent pair in each arm. This is
        # deliberately a source-capacity screen, not an event discriminator.
        enough=all(a['adjacent_same_edge'] for values in arms.values() for a in values.values())
        families.append(dict(group=g,arms=arms,qualified=enough))
    summary={}
    for arm in ('positive','retreat','counterflow','negative'):
        values=[a for r in rows if r['key'][1]==arm for a in r['actors']]
        for event_type in ('cross','retreat'):
            selected=[a['support'] for a in values if (a['event'] is not None)==(event_type=='cross')]
            if selected:
                summary[f'{arm}_{event_type}']=dict(actors=len(selected),band_ticks=sum(a['band_ticks'] for a in selected),
                    visible_ticks=sum(a['visible_ticks'] for a in selected),both_views_ticks=sum(a['both_views_ticks'] for a in selected),
                    any_visible=sum(a['visible_ticks']>0 for a in selected),
                    bracket_any=sum(a['bracket_visible']>0 for a in selected),
                    adjacent_same_edge=sum(a['adjacent_same_edge'] for a in selected))
    qualified=sum(family['qualified'] for family in families)
    payload=dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],replayed_gap_ticks=replay,
                 decision='fixture_supports_motion_trial' if qualified>=4 else 'fixture_insufficient_edge_support',
                 qualified_families=qualified,families=families,summary=summary,cases=rows)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(qualified=qualified,summary=summary),indent=2))


if __name__=='__main__':
    main()
