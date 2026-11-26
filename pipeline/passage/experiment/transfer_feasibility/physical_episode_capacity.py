"""Privileged physical-side capacity on fixed pure local material paths.

Root side is sampled only at observed resources. It is synthetic supervision,
not a runtime feature. No candidate uses the event truth to define its span.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import audit_paths, continuation_options
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import chains
from pipeline.passage.experiment.transfer_feasibility.path_capacity_matching import maximum_path_capacity
from pipeline.passage.training.source_binding import sha256_file


ARMS=('role','anchor_side','local_side','joint_side','joint_same_owner')


def observed_states(rows,credits,actors):
    samples={a['actor_id']:a['trajectory']['samples'] for a in actors}
    states=[]
    for r,c in zip(rows,credits,strict=True):
        a=v.owner(c)
        if a is None:raise ValueError('expected exact visible ownership')
        s=samples[a][r['frame_index']]
        if not s['actor_present']:raise ValueError('absent actor observation')
        states.append('inside' if s['position_m'][1]>0 else 'outside')
    return states


def episode(ids,side,rows):
    # The LocalPath role is a physical side here, not a camera role.
    rr=tuple(rows[i] for i in ids)
    return LocalPath(side,'physical_side',rr,tuple(ids))


def local_episodes(groups,states,rows):
    out=[]
    for g in groups:
        run=[]
        for i in g:
            if run and states[i]!=states[run[-1]]:
                out.append(episode(run,states[run[-1]],rows));run=[]
            run.append(i)
        if run:out.append(episode(run,states[run[-1]],rows))
    if sorted(i for p in out for i in p.resources)!=list(range(len(rows))):
        raise ValueError('local episode coverage differs')
    return out


def joint_episodes(rows,credits,states):
    """Exact-owner same-side union, only across observed ticks.

    Two cameras observing one actor at the same tick are one episode state.
    Collapse duplicate-view rows to a deterministic representative and count
    the discarded rows explicitly; this is a stronger privileged control.
    """
    by=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        by[credits[i][0]][r['frame_index']].append(i)
    out=[];duplicates=[]
    for ticks in by.values():
        run=[]
        for _,ids in sorted(ticks.items()):
            if len({states[i] for i in ids})!=1:raise ValueError('inconsistent physical side')
            i=min(ids)
            duplicates.extend(j for j in ids if j!=i)
            if run and states[i]!=states[run[-1]]:
                out.append(episode(run,states[run[-1]],rows));run=[]
            run.append(i)
        if run:out.append(episode(run,states[run[-1]],rows))
    if sorted([i for p in out for i in p.resources]+duplicates)!=list(range(len(rows))):
        raise ValueError('joint observed-state coverage differs')
    return out,duplicates


def pure_owner(p,credits):
    names={v.owner(credits[i]) for i in p.resources}
    return next(iter(names)) if len(names)==1 and None not in names else None


def anchor_consistent(p,states):
    a,b=p.anchors
    return (states[a],states[b])==(('outside','inside') if p.direction=='entry' else ('inside','outside'))


def score(local,proposals,credits,truth,dt,states):
    audit=audit_paths(local,proposals,continuation_options(local,proposals,dt),credits,truth,dt)
    owners=audit['owners']
    same=[p for p in proposals if owners[p.source] is not None and owners[p.source]==owners[p.destination]]
    maximum=maximum_path_capacity(proposals);ms=maximum_path_capacity(same)
    if maximum['maximum']<ms['maximum'] or ms['maximum']<audit['matched']:raise ValueError('capacity ordering differs')
    # Separate valid physical anchor side, wrong pairing, and same-owner
    # proposals not matched to the frozen physical interval. Never filter on truth.
    census=Counter()
    details=[]
    for i,p in enumerate(proposals):
        q=audit['candidates'][i]
        same_owner=owners[p.source] is not None and owners[p.source]==owners[p.destination]
        label='eligible' if q['eligible'] else 'same_owner_noneligible' if same_owner else 'different_owner'
        consistent=anchor_consistent(p,states)
        census[label]+=1;census[label+('_side_consistent' if consistent else '_side_inconsistent')]+=1
        details.append(dict(index=i,source=p.source,destination=p.destination,direction=p.direction,
                            lo_ms=p.lo_ms,hi_ms=p.hi_ms,anchors=list(p.anchors),
                            anchor_states=[states[k] for k in p.anchors],label=label))
    return dict(paths=len(local),proposals=len(proposals),matched=audit['matched'],matched_truth=audit['matched_truth'],
                maximum_all=maximum['maximum'],maximum_same_owner=ms['maximum'],extra_all=maximum['maximum']-audit['matched'],
                census=dict(census),details=details,witness=maximum,same_owner_witness=ms,
                local_resources=[list(p.resources) for p in local])


def audit(data,credits,actors,truth,selected_edges,prior,dt):
    rows=v.observation_index(data,1000/dt)
    groups=chains(range(len(rows)),[tuple(e) for e in selected_edges])
    if any(len({credits[i][0] for i in g})!=1 for g in groups):
        raise ValueError('expected pure exact material paths')
    states=observed_states(rows,credits,actors)
    role=v.local_paths(groups,rows);p=v.native_candidates(role,dt)
    local=local_episodes(groups,states,rows);joint,duplicates=joint_episodes(rows,credits,states)
    joint_proposals=v.native_candidates(joint,dt)
    same=[q for q in joint_proposals if pure_owner(joint[q.source],credits)==pure_owner(joint[q.destination],credits)]
    arms={'role':(role,p),'anchor_side':(role,[q for q in p if anchor_consistent(q,states)]),
          'local_side':(local,v.native_candidates(local,dt)),
          'joint_side':(joint,joint_proposals),'joint_same_owner':(joint,same)}
    values={a:score(ll,pp,credits,truth,dt,states) for a,(ll,pp) in arms.items()}
    for k in ('matched','maximum_all','maximum_same_owner','matched_truth','paths','proposals'):
        if values['role'][k]!=prior[k]:raise ValueError('material capacity parity differs: '+k)
    return dict(arms=values,duplicate_view_rows=len(duplicates),rows=len(rows))


def summarize(cases):
    result={}
    for arm in ARMS:
        result[arm]={}
        for scope in ('all','negative','positive','counterflow'):
            a=[c['arms'][arm] for c in cases if scope=='all' or c['key'][1]==scope]
            counts=Counter()
            for x in a:counts.update(x['census'])
            result[arm][scope]=dict(**{k:sum(x[k] for x in a) for k in ('paths','proposals','matched','maximum_all','maximum_same_owner','extra_all')},census=dict(counts))
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    prior=json.loads(Path(f['material_raw']).read_bytes())
    by={tuple(c['key']):c for c in prior['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if len(scenes)!=12 or set(by)!={s.key for s in scenes}:raise ValueError('scope differs')
    cases=[]
    for s in scenes:
        data=cohort.observations(s);credit=cohort.audit(s,data)
        variants,_=v.variants(s,data,credit);d,cr=variants['visible_exact']
        actors=json.loads(Path(specs[s.key]).read_bytes())['actors']
        base=by[s.key]['arms']['visible_exact']['material']
        c=dict(key=s.key,frames=len(data['rows']),**audit(d,cr,actors,cohort.truth(s),base['selected_edges'],base['selected'],1000/s.source.fps))
        cases.append(c)
        print(s.key,{a:(x['matched'],x['maximum_all']) for a,x in c['arms'].items()},flush=True)
    if sum(c['frames'] for c in cases)!=2072:raise ValueError('clock extent differs')
    summary=summarize(cases)
    gates={}
    for a in ARMS[1:]:
        r=summary[a]
        gates[a]=dict(all_truth=r['all']['matched']==16,negative_zero=r['negative']['maximum_all']==0,
                      excess_at_most_one=r['all']['extra_all']<=1,
                      retain_previous_truths=all(set(c['arms']['role']['matched_truth'])<=set(c['arms'][a]['matched_truth']) for c in cases))
    passing=[a for a,g in gates.items() if all(g.values())]
    decision=('local_physical_side_qualified' if 'local_side' in passing or 'anchor_side' in passing else
              'joint_physical_episode_required' if 'joint_side' in passing or 'joint_same_owner' in passing else
              'physical_side_capacity_insufficient')
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gates,
            passing=passing,decision=decision,cases=cases))
    print(json.dumps(dict(gate=gates,passing=passing,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
