"""Complete the original visible geometry audit with exact path matching.

No change to observation variants, ownership, proposals, history or gates.
Compare every original metric on all nine previously completed scenes.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import audit_paths, continuation_options
from pipeline.passage.experiment.transfer_feasibility.path_capacity_matching import maximum_path_capacity
from pipeline.passage.training.source_binding import sha256_file


def capacity(groups,rows,credits,truth,dt):
    local=v.local_paths(groups,rows)
    proposals=v.native_candidates(local,dt)
    audit=audit_paths(local,proposals,continuation_options(local,proposals,dt),credits,truth,dt)
    owners=audit['owners']
    same=[p for p in proposals if owners[p.source] is not None and owners[p.source]==owners[p.destination]]
    ma=maximum_path_capacity(proposals);ms=maximum_path_capacity(same)
    if not ma['maximum']>=ms['maximum']>=audit['matched']:
        raise ValueError('capacity ordering differs')
    mixed=sum(len({v.owner(credits[i]) for i in g}-{None})>1 for g in groups)
    result=dict(paths=len(local),mixed_paths=mixed,rows=sum(len(g) for g in groups),
                proposals=len(proposals),matched=audit['matched'],matched_truth=audit['matched_truth'],
                maximum_all=ma['maximum'],maximum_same_owner=ms['maximum'],
                extra_all=ma['maximum']-audit['matched'],extra_same_owner=ms['maximum']-audit['matched'],
                misses=audit['misses'])
    return result,dict(all=ma,same_owner=ms)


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
    caps={};witnesses={}
    for name,gg in [('anonymous',groups),('short',short),('geometric_short',geometry)]:
        caps[name],witnesses[name]=capacity(gg,rows,credits,truth,dt)
    return dict(rows=len(rows),links=v.link_census(rows,costs,credits,exact),edges=edge_counts,**caps,
                history=history['arms'],controls=v.role_controls(actors,visible,credited,truth,dt),
                gap=v.gap_audit(rows,short,credits,geometry,gap,dt) if gap else None,
                routes=v.gap_routes(rows,credits,costs,gap,dt)),witnesses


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
    original_sha=sha256_file(Path(f['original_freeze']))
    for p in f['reused_checkpoints']:
        saved=json.loads(Path(p).read_bytes())
        if p not in f['bindings']['files'] or saved['freeze_sha256']!=original_sha:
            raise ValueError('unbound original checkpoint')
        key=tuple(saved['case']['key'])
        if key in saved_cases:raise ValueError('duplicate checkpoint')
        saved_cases[key]=saved
    if len(saved_cases)!=9:raise ValueError('expected nine completed original scenes')
    output=Path(f['result_path']).parent
    cv2.setNumThreads(1);cases=[];checked=0;max_states=0
    for s in scenes:
        checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
                raise ValueError('matching checkpoint differs')
            c=saved['case']
        else:
            data=cohort.observations(s);credit=cohort.audit(s,data)
            arms,visible=v.variants(s,data,credit)
            actors=json.loads(Path(specs[s.key]).read_bytes())['actors']
            values={};witnesses={}
            for a,(d,cr) in arms.items():
                values[a],witnesses[a]=audit(d,cr,cohort.truth(s),actors,visible,gap.get(s.key),1000/s.source.fps)
            base=prior[s.key]['arms']['control']
            for k in ('short','geometric_short','history','edges','controls','gap'):
                if values['original'][k]!=base[k]:raise ValueError('original event parity differs: '+k)
            if values['credited_tight']['rows']!=values['credited_exact']['rows']:raise ValueError('paired support differs')
            c=dict(key=s.key,frames=len(data['rows']),arms=values,matching_witnesses=witnesses)
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=c))
        if s.key in saved_cases:
            old=saved_cases[s.key]
            if old['source_sha256']!=s.source.source_sha256 or json.loads(json.dumps(
                    {k:x for k,x in c.items() if k!='matching_witnesses'}))!=old['case']:
                raise ValueError('all-arm original checkpoint parity differs: '+str(s.key))
            checked+=1
        max_states=max(max_states,max(w['states'] for a in c['matching_witnesses'].values()
                                     for cap in a.values() for w in cap.values()))
        cases.append(c)
        print(s.key,'parity' if s.key in saved_cases else 'completed',
              {a:(x['geometric_short']['matched'],x['geometric_short']['maximum_all']) for a,x in c['arms'].items()},flush=True)
    if checked!=9 or sum(c['frames'] for c in cases)!=2072:raise ValueError('clock/parity extent differs')
    summary=v.summarize(cases);gate=v.qualify(summary)
    passed=[a for a,g in gate.items() if all(g.values())]
    decision='visible_geometry_pass' if passed else 'visible_geometry_reject'
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,
            gate=gate,passing=passed,cases=cases,decision=decision,original_scene_parity=checked,
            matching_max_states=max_states))
    print(json.dumps(dict(gate=gate,passing=passed,decision=decision,matching_max_states=max_states),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
