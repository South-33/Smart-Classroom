"""Separate detector box, visible mask and missing-row effects on continuity.

Exact synthetic ownership is a diagnostic control, never a runtime feature.
All graph costs and anonymous groups are formed before ownership scoring.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import pack, unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.event_mask_capacity import gap_audit
from pipeline.passage.experiment.transfer_feasibility.motion_groups import motion_groups
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import (
    observation_index, owner_groups, local_paths, native_candidates, role_controls,
)
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import (
    chains, oracle_rows, evaluate, owner,
)
from pipeline.passage.experiment.transfer_feasibility.observable_history import (
    exact_extent, evaluate as history_evaluate,
)
from pipeline.passage.experiment.transfer_feasibility.short_mask_graph import packed_costs, histories
from pipeline.passage.training.source_binding import sha256_file


ARMS=('original','tight','credited_tight','credited_exact','visible_exact')


def tight_box(mask):
    y,x=np.nonzero(mask)
    if not len(x):
        raise ValueError('empty mask resource')
    return np.array([x.min(),y.min(),x.max()+1,y.max()+1],np.float32)


def make_data(data, frames):
    masks=[];boxes=[];scores=[];credit=[];offsets=[0]
    for frame in frames:
        for mask,box,score,own in frame:
            masks.append(mask);boxes.append(box);scores.append(score);credit.append(own)
        offsets.append(len(masks))
    if len(frames)!=len(data['rows']):
        raise ValueError('frame extent differs')
    return dict(data,masks=np.asarray(masks,np.uint8).reshape(-1,data['masks'].shape[1]),
                boxes=np.asarray(boxes,np.float32).reshape(-1,4),
                confidence=np.asarray(scores,np.float32),offsets=np.asarray(offsets,np.int64)),credit


def variants(scene,data,credit):
    rows=observation_index(data,scene.source.fps)
    canonical={i for g in owner_groups(rows,credit['credits'],data) for i in g}
    manifest=json.loads((scene.source.folder/'render-manifest.json').read_bytes())
    by=defaultdict(list)
    for m,v in zip(manifest['actor_masks'],credit['visible'],strict=True):
        if v:by[m['role'],m['source_frame']].append(m)
    frames={a:[] for a in ARMS[1:]}
    visible=defaultdict(lambda:defaultdict(set))
    for k,r in enumerate(data['rows']):
        exact={}
        occupancy=np.zeros(tuple(data['shape']),bool)
        for m in by[r['role'],r['source_frame']]:
            raw=cv2.imread(str(scene.source.folder/m['path']),cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape!=occupancy.shape or np.any((raw!=0)&(raw!=255)):
                raise ValueError('invalid owned mask')
            mask=raw>0
            a=m['actor_id']
            if a in exact or not mask.any() or np.any(occupancy&mask):
                raise ValueError('visible ownership differs')
            occupancy|=mask
            exact[a]=(pack(mask),tight_box(mask),1.,(a,1.))
            visible[a][r['source_frame']].add(r['role'])
        tight=[];selected=[];replaced=[]
        for i in range(*map(int,data['offsets'][k:k+2])):
            c=credit['credits'][i]
            mask=data['masks'][i]
            row=(mask,tight_box(unpack(mask,tuple(data['shape']))),data['confidence'][i],c)
            tight.append(row)
            if i in canonical:
                selected.append(row)
                replaced.append(exact[c[0]])
        frames['tight'].append(tight)
        frames['credited_tight'].append(selected)
        frames['credited_exact'].append(replaced)
        frames['visible_exact'].append(list(exact.values()))
    arms={'original':(data,credit['credits'])}
    arms.update({a:make_data(data,v) for a,v in frames.items()})
    return arms,visible


def link_census(rows,costs,credits,exact):
    desired={(i,j) for g in exact for i,j in zip(g,g[1:])}
    names=[owner(c) for c in credits]
    result={}
    for h in (125,300):
        n=Counter()
        valid={(i,j) for (i,j),(gap,c) in costs.items() if gap<=h and c<.85}
        desired_short={e for e in desired if e in costs and costs[e][0]<=h}
        for i,j in desired_short:
            n['desired']+=1
            n['desired_accepted']+=int((i,j) in valid)
        incoming=defaultdict(list);outgoing=defaultdict(list)
        for i,j in valid:
            a,b=names[i],names[j]
            label='unknown' if a is None or b is None else 'same' if a==b else 'different'
            n[label]+=1
            incoming[j].append(i);outgoing[i].append(j)
        n['desired_with_wrong_competitor']=sum(any(names[k]!=names[i] for k in incoming[j]+outgoing[i])
                                               for i,j in desired_short&valid)
        n['desired_missing_clock']=len(desired)-len(desired_short)
        result[str(h)]=dict(n)
    return result


def gap_routes(rows,credits,costs,gap,dt):
    if gap is None:return None
    lo,hi=gap['break_']['ticks'];a=gap['owner'];role=gap['role']
    src=[r['index'] for r in rows if r['camera_role']==role and r['frame_index']==lo and owner(credits[r['index']])==a]
    dst=[r['index'] for r in rows if r['camera_role']==role and r['frame_index']==hi and owner(credits[r['index']])==a]
    if not src or not dst:raise ValueError('gap endpoints missing')
    result={}
    for h in (125,300):
        edges={e for e,(g,c) in costs.items() if g<=h and c<.85}
        pure={e for e in edges if all(owner(credits[i])==a for i in e)}
        def connects(ee):
            available=set(src)
            outgoing=defaultdict(list)
            for i,j in ee:outgoing[i].append(j)
            for i in range(len(rows)):
                if i in available:available.update(outgoing[i])
            return bool(available.intersection(dst))
        result[str(h)]=dict(pure_route=connects(pure),any_route=connects(edges))
    return result


def audit(data,credits,truth,actors,visible,gap,dt):
    rows=observation_index(data,1000/dt)
    costs=packed_costs(data,rows,dt)
    groups=motion_groups(data)
    extents,edge_counts=histories(rows,costs,groups)
    graph={e:g for e,(g,_) in costs.items()}
    exact=owner_groups(rows,credits,data)
    short,_,_=oracle_rows(exact,graph,125,rows,False)
    links=[(i,j) for g in short for i,j in zip(g,g[1:]) if costs[i,j][1]<.85]
    geometry=chains([i for g in short for i in g],links)
    local=local_paths(short,rows);extent,known=exact_extent(rows,exact,credits)
    history=history_evaluate(local,native_candidates(local,dt),extents,extent,known,credits,truth,dt)
    credited=defaultdict(lambda:defaultdict(set))
    for r,c in zip(rows,credits,strict=True):
        a=owner(c)
        if a is not None:
            if r['camera_role'] not in visible[a][r['frame_index']]:raise ValueError('credit without visibility')
            credited[a][r['frame_index']].add(r['camera_role'])
    return dict(rows=len(rows),links=link_census(rows,costs,credits,exact),edges=edge_counts,
                anonymous=evaluate(groups,rows,credits,truth,dt),
                short=evaluate(short,rows,credits,truth,dt),
                geometric_short=evaluate(geometry,rows,credits,truth,dt),
                history=history['arms'],
                controls=role_controls(actors,visible,credited,truth,dt),
                gap=gap_audit(rows,short,credits,geometry,gap,dt) if gap else None,
                routes=gap_routes(rows,credits,costs,gap,dt))


def summarize(cases):
    result={}
    for arm in ARMS:
        r={}
        for scope in ('all','negative','positive','counterflow'):
            a=[c['arms'][arm] for c in cases if scope=='all' or c['key'][1]==scope]
            s={k:{m:sum(x[k][m] for x in a) for m in ('matched','maximum_all','extra_all','paths')}
                  for k in ('anonymous','short','geometric_short')}
            s['rows']=sum(x['rows'] for x in a)
            s['links']={}
            for h in ('125','300'):
                n=Counter()
                for x in a:n.update(x['links'][h])
                s['links'][h]=dict(n)
            s['history']={h:{m:sum(x['history'][h][m] for x in a) for m in ('matched','maximum_all')}
                          for h in ('all_125','all_300','exact_history')}
            s['controls']={k:{m:sum(v['arms'][k]['score'][m] for x in a for v in x['controls'])
                              for m in ('tp','fp','fn')} for k in ('credited_role','credited_root')}
            r[scope]=s
        r['gaps']=[dict(key=c['key'],**c['arms'][arm]['gap'],routes=c['arms'][arm]['routes'])
                   for c in cases if c['arms'][arm]['gap']]
        r['retains_truths']=all(set(c['arms']['original']['short']['matched_truth'])<=
                                set(c['arms'][arm]['geometric_short']['matched_truth']) for c in cases)
        result[arm]=r
    return result


def qualify(summary):
    gates={}
    for a in ARMS[1:]:
        r=summary[a];base=summary['original']
        gates[a]=dict(pure_gap_routes=all(g['routes']['125']['pure_route'] for g in r['gaps']),
                      preserve_crossings=r['retains_truths'],
                      negative_geometry=r['negative']['geometric_short']['maximum_all']<=base['negative']['geometric_short']['maximum_all']-2,
                      geometry_excess=r['all']['geometric_short']['extra_all']<=base['all']['geometric_short']['extra_all']-2)
    return gates


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):raise ValueError('cohort bindings differ')
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior={tuple(c['key']):c for c in load('prior_raw')['cases']}
    gap={tuple(c['key']):c for c in load('gap_raw')['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if len(scenes)!=12 or set(prior)!={s.key for s in scenes} or len(gap)!=2:raise ValueError('scope differs')
    output=Path(f['result_path']).parent
    cv2.setNumThreads(1);cases=[]
    for s in scenes:
        checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:raise ValueError('checkpoint differs')
            c=saved['case']
        else:
            data=cohort.observations(s);credit=cohort.audit(s,data)
            arms,visible=variants(s,data,credit)
            actors=json.loads(Path(specs[s.key]).read_bytes())['actors']
            values={a:audit(d,cr,cohort.truth(s),actors,visible,gap.get(s.key),1000/s.source.fps)
                    for a,(d,cr) in arms.items()}
            base=prior[s.key]['arms']['control']
            for k in ('short','geometric_short','history','edges','controls','gap'):
                if values['original'][k]!=base[k]:raise ValueError('original event parity differs: '+k)
            if values['credited_tight']['rows']!=values['credited_exact']['rows']:raise ValueError('paired support differs')
            c=dict(key=s.key,frames=len(data['rows']),arms=values)
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=c))
        cases.append(c)
        print(s.key,{a:(v['geometric_short']['matched'],v['geometric_short']['maximum_all'],v['routes']) for a,v in c['arms'].items()},flush=True)
    if sum(c['frames'] for c in cases)!=2072:raise ValueError('clock extent differs')
    summary=summarize(cases);gate=qualify(summary)
    passed=[a for a,g in gate.items() if all(g.values())]
    decision='visible_geometry_pass' if passed else 'visible_geometry_reject'
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,passing=passed,cases=cases,decision=decision))
    print(json.dumps(dict(gate=gate,passing=passed,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
