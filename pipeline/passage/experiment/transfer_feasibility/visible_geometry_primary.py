"""Finish only the deciding geometry metrics after two secondary overflows.

The first nine scene checkpoints remain immutable. No aggregate anonymous
capacity is claimed: that secondary diagnostic is incomplete.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


def audit(data,credits,truth,actors,visible,gap,dt):
    rows=v.observation_index(data,1000/dt)
    costs=v.packed_costs(data,rows,dt)
    groups=v.motion_groups(data)
    extents,edge_counts=v.histories(rows,costs,groups)
    graph={e:g for e,(g,_) in costs.items()}
    exact=v.owner_groups(rows,credits,data)
    short,_,_=v.oracle_rows(exact,graph,125,rows,False)
    links=[(i,j) for g in short for i,j in zip(g,g[1:]) if costs[i,j][1]<.85]
    geometry=v.chains([i for g in short for i in g],links)
    local=v.local_paths(short,rows);extent,known=v.exact_extent(rows,exact,credits)
    history=v.history_evaluate(local,v.native_candidates(local,dt),extents,extent,known,credits,truth,dt)
    credited=defaultdict(lambda:defaultdict(set))
    for r,c in zip(rows,credits,strict=True):
        a=v.owner(c)
        if a is not None:
            if r['camera_role'] not in visible[a][r['frame_index']]:raise ValueError('credit without visibility')
            credited[a][r['frame_index']].add(r['camera_role'])
    return dict(rows=len(rows),links=v.link_census(rows,costs,credits,exact),edges=edge_counts,
                short=v.evaluate(short,rows,credits,truth,dt),
                geometric_short=v.evaluate(geometry,rows,credits,truth,dt),
                history=history['arms'],controls=v.role_controls(actors,visible,credited,truth,dt),
                gap=v.gap_audit(rows,short,credits,geometry,gap,dt) if gap else None,
                routes=v.gap_routes(rows,credits,costs,gap,dt))


def summarize(cases):
    result={}
    for arm in v.ARMS:
        r={}
        for scope in ('all','negative','positive','counterflow'):
            a=[c['arms'][arm] for c in cases if scope=='all' or c['key'][1]==scope]
            s={k:{m:sum(x[k][m] for x in a) for m in ('matched','maximum_all','extra_all','paths')}
                  for k in ('short','geometric_short')}
            s['rows']=sum(x['rows'] for x in a)
            s['links']={}
            for h in ('125','300'):
                n=Counter()
                for x in a:n.update(x['links'][h])
                s['links'][h]=dict(n)
            s['history']={h:{m:sum(x['history'][h][m] for x in a) for m in ('matched','maximum_all')}
                          for h in ('all_125','all_300','exact_history')}
            s['controls']={k:{m:sum(w['arms'][k]['score'][m] for x in a for w in x['controls'])
                              for m in ('tp','fp','fn')} for k in ('credited_role','credited_root')}
            r[scope]=s
        r['gaps']=[dict(key=c['key'],**c['arms'][arm]['gap'],routes=c['arms'][arm]['routes'])
                   for c in cases if c['arms'][arm]['gap']]
        r['retains_truths']=all(set(c['arms']['original']['short']['matched_truth'])<=
                                set(c['arms'][arm]['geometric_short']['matched_truth']) for c in cases)
        result[arm]=r
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    original=load('original_freeze')
    for k in ('cohort','prior_raw','gap_raw','scope','target','gate'):
        if f[k]!=original[k]:raise ValueError('original scientific contract differs: '+k)
    for p,h in original['bindings']['files'].items():
        if f['bindings']['files'].get(p)!=h:raise ValueError('original input differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    prior={tuple(c['key']):c for c in load('prior_raw')['cases']}
    gap={tuple(c['key']):c for c in load('gap_raw')['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in load('cohort')['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if len(scenes)!=12 or set(prior)!={s.key for s in scenes} or len(gap)!=2:raise ValueError('scope differs')
    saved_cases={}
    for p in f['reused_checkpoints']:
        saved=json.loads(Path(p).read_bytes())
        if p not in f['bindings']['files'] or saved['freeze_sha256']!=sha256_file(Path(f['original_freeze'])):
            raise ValueError('unbound original checkpoint')
        key=tuple(saved['case']['key'])
        if key in saved_cases:raise ValueError('duplicate checkpoint')
        saved_cases[key]=saved
    if len(saved_cases)!=9:raise ValueError('expected nine completed original scenes')
    output=Path(f['result_path']).parent
    cv2.setNumThreads(1);cases=[];parity_checked=False
    for s in scenes:
        checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
        if s.key in saved_cases:
            saved=saved_cases[s.key]
            if saved['source_sha256']!=s.source.source_sha256:raise ValueError('source differs')
            c=saved['case']
            if s.key==('continuation-00','negative'):
                data=cohort.observations(s);credit=cohort.audit(s,data)
                arms,visible=v.variants(s,data,credit)
                actors=json.loads(Path(specs[s.key]).read_bytes())['actors']
                for a,(d,cr) in arms.items():
                    new=audit(d,cr,cohort.truth(s),actors,visible,gap.get(s.key),1000/s.source.fps)
                    if new!={k:x for k,x in c['arms'][a].items() if k!='anonymous'}:
                        raise ValueError('primary parity differs')
                parity_checked=True
        elif checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
                raise ValueError('primary checkpoint differs')
            c=saved['case']
        else:
            data=cohort.observations(s);credit=cohort.audit(s,data)
            arms,visible=v.variants(s,data,credit)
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
        print(s.key,'reused' if s.key in saved_cases else 'completed',
              {a:(x['geometric_short']['matched'],x['geometric_short']['maximum_all']) for a,x in c['arms'].items()},flush=True)
    if not parity_checked or sum(c['frames'] for c in cases)!=2072:raise ValueError('clock/parity extent differs')
    # Check aggregate equality on the entire available original subset.
    old=v.summarize([s['case'] for s in saved_cases.values()])
    for arm in old:
        for scope in ('all','negative','positive','counterflow'):
            old[arm][scope].pop('anonymous')
    if summarize([s['case'] for s in saved_cases.values()])!=old:
        raise ValueError('primary summary parity differs')
    summary=summarize(cases);gate=v.qualify(summary)
    passed=[a for a,g in gate.items() if all(g.values())]
    decision='visible_geometry_pass' if passed else 'visible_geometry_reject'
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,
            gate=gate,passing=passed,cases=cases,decision=decision,reused_scenes=len(saved_cases),
            primary_parity=True,anonymous_coverage=dict(scored=9,total=12,aggregate=False)))
    print(json.dumps(dict(gate=gate,passing=passed,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
