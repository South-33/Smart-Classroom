"""Resource-exclusive interval capacity on corrected native mask clocks.

Anonymous grouping and proposal generation precede synthetic credit. Exact
owner/visible/root controls are diagnostic, never deployable event outputs.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pipeline.passage.benchmark.verified_mask_scene import frozen_credit
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import Candidate, LocalPath, allocate
from pipeline.passage.experiment.transfer_feasibility.motion_groups import motion_groups
from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import intervals, compare
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def observation_index(data, fps):
    """Original mask resource IDs; verify complete native clock, including empties."""
    dt=1000/fps
    rows=[]
    for role in ('inside','outside'):
        frames=[(i,r) for i,r in enumerate(data['rows']) if r['role']==role]
        if not frames or [r['source_frame'] for _,r in frames]!=list(range(len(frames))):
            raise ValueError('incomplete source clock')
        for i,r in frames:
            t=r['source_frame']
            if abs(float(r['timestamp_ms'])-t*dt)>1e-6:
                raise ValueError('source timestamp differs')
            for j in range(int(data['offsets'][i]),int(data['offsets'][i+1])):
                rows.append(dict(index=j,camera_role=role,frame_index=t))
    if [r['index'] for r in rows]!=list(range(len(data['masks']))):
        raise ValueError('observation resource order differs')
    return rows


def local_paths(groups, rows, fragments=False):
    """Retain whole causal groups and optionally observed contiguous runs."""
    result=[];seen=set()
    def append(g,kind):
        ids=tuple(g)
        if not ids or ids in seen:return
        rr=tuple(rows[i] for i in ids)
        roles={r['camera_role'] for r in rr}
        ticks=[r['frame_index'] for r in rr]
        if len(roles)!=1 or ticks!=sorted(set(ticks)):
            raise ValueError('invalid local path')
        seen.add(ids);result.append(LocalPath(roles.pop(),kind,rr,ids))
    for g in groups:
        append(g,'group')
        if fragments:
            runs=[]
            for i in g:
                if not runs or rows[i]['frame_index']!=rows[runs[-1][-1]]['frame_index']+1:
                    runs.append([])
                runs[-1].append(i)
            for run in runs:append(run,'contiguous')
    return tuple(result)


def native_candidates(local, dt):
    """Reuse historical exclusive interval semantics at the declared clock.

    intervals() returns 125ms-scaled ticks; convert back to integer ticks
    before constructing native timestamps. The width ceiling stays 4000ms.
    """
    times=[{r['frame_index']:rid for r,rid in zip(p.rows,p.resources,strict=True)} for p in local]
    result=[]
    for i,a in enumerate(local):
        if a.role!='inside':continue
        for j,b in enumerate(local):
            if b.role!='outside':continue
            hist=defaultdict(set)
            for k in (i,j):
                for t in times[k]:hist[t].add(local[k].role)
            for interval in intervals(hist):
                lo,hi=(int(interval[k]/125) for k in ('lo_ms','hi_ms'))
                if (hi-lo)*dt>4000:continue
                direction=interval['direction']
                src,dst=(j,i) if direction=='entry' else (i,j)
                anchors=times[src][lo],times[dst][hi]
                capacity=frozenset([('loss',r) for r in local[src].resources]+
                                   [('birth',r) for r in local[dst].resources]+
                                   [('anchor',r) for r in anchors])
                result.append(Candidate(src,dst,direction,lo*dt,hi*dt,anchors,capacity))
    return result


def continuation_options(local, proposals, dt):
    """Same-side, chronologically disjoint endpoint alternatives.

    A generous 4s temporal envelope, not a physical compatibility decision.
    Also retain the possibility of leaving either endpoint unexplained.
    """
    by_role=defaultdict(list)
    for i,p in enumerate(local):by_role[p.role].append(i)
    out=[]
    for p in proposals:
        opts=[]
        for is_source in (True,False):
            idx=p.source if is_source else p.destination
            a=local[idx]
            tick=round((p.lo_ms if is_source else p.hi_ms)/dt)
            for j in by_role[a.role]:
                b=local[j]
                if j==idx or not set(a.resources).isdisjoint(b.resources):continue
                first=b.rows[0]['frame_index'];last=b.rows[-1]['frame_index']
                gap=(first-tick if is_source else tick-last)*dt
                if 0<gap<=4000:
                    opts.append(dict(endpoint='source' if is_source else 'destination',path=j,gap_ms=gap))
        out.append(opts)
    return out


def owner_groups(rows, credits, data):
    """Exact credited partition; duplicate same-owner/tick masks choose best share/confidence."""
    by=defaultdict(dict)
    for r,(actor,share) in zip(rows,credits,strict=True):
        if actor is None or share<.8:continue
        i=r['index'];key=(r['camera_role'],actor);t=r['frame_index']
        rank=(share,float(data['confidence'][i]),-i)
        if t not in by[key] or rank>by[key][t][0]:by[key][t]=(rank,i)
    return [[v[1] for _,v in sorted(g.items())] for g in by.values()]


def audit_paths(local, proposals, continuations, credits, truth, dt):
    owners=[]
    for path in local:
        counts=Counter(credits[i][0] for i in path.resources if credits[i][1]>=.8 and credits[i][0] is not None)
        owner,n=counts.most_common(1)[0] if counts else (None,0)
        owners.append(owner if n>=.8*len(path.resources) else None)
    edges={};causes={}
    for i,e in enumerate(truth):
        owned={p.role for p,a in zip(local,owners,strict=True) if a==e['actor_id']}
        direction=[j for j,p in enumerate(proposals) if p.direction==e['direction'] and
                   owners[p.source]==owners[p.destination]==e['actor_id']]
        # The historical tolerance is 125ms (two native ticks); fixed physical
        # tolerance avoids confounding clock and timing rule.
        edges[i]=sorted((j for j in direction if proposals[j].lo_ms-125<=e['timestamp_ms']<=proposals[j].hi_ms+125),
                        key=lambda j:(proposals[j].hi_ms-proposals[j].lo_ms,j))
        causes[i]='missing_credited_local_path' if len(owned)!=2 else 'no_directional_interval' if not direction else 'interval_misses_truth_time' if not edges[i] else 'resource_conflict'
    matched=allocate(edges,proposals)
    eligible={j for js in edges.values() for j in js}
    # Same-side alternatives are deliberately not hard vetoes.
    return dict(paths=len(local),unassigned_paths=sum(o is None for o in owners),
                proposals=len(proposals),eligible_proposals=len(eligible),
                proposals_with_continuation=sum(bool(x) for x in continuations),
                eligible_with_continuation=sum(bool(continuations[j]) for j in eligible),
                eligible_truths=sum(bool(js) for js in edges.values()),
                matched=len(matched),matched_truth=sorted(matched),
                misses=[dict(truth=i,cause=causes[i]) for i in edges if i not in matched],
                assignments=[dict(truth=i,proposal=j,direction=proposals[j].direction,
                                  lo_ms=proposals[j].lo_ms,hi_ms=proposals[j].hi_ms,
                                  anchors=proposals[j].anchors) for i,j in sorted(matched.items())],
                owners=owners,
                candidates=[dict(source=p.source,destination=p.destination,direction=p.direction,
                                 lo_ms=p.lo_ms,hi_ms=p.hi_ms,anchors=p.anchors,
                                 eligible=j in eligible,continuations=continuations[j]) for j,p in enumerate(proposals)],
                local_resources=[list(p.resources) for p in local])


def clock_intervals(hist, dt):
    return [dict(p,lo_ms=p['lo_ms']/125*dt,hi_ms=p['hi_ms']/125*dt) for p in intervals(hist)]


def role_controls(actors, visible, credited, truth, dt):
    out=[]
    for a in actors:
        name=a['actor_id'];target=[e for e in truth if e['actor_id']==name]
        samples=a['trajectory']['samples']; arms={}
        for label,hist in (('visible',visible[name]),('credited',credited[name])):
            root={t:{'inside' if samples[t]['position_m'][1]>0 else 'outside'} for t,roles in hist.items()
                  if roles and samples[t]['actor_present']}
            for suffix,states in (('role',hist),('root',root)):
                candidates=clock_intervals(states,dt)
                arms[label+'_'+suffix]=dict(intervals=candidates,score=compare(target,candidates,125))
        out.append(dict(actor=name,truth=target,arms=arms))
    return out


def inspect(source,row,f):
    data=motion_source.read(source,row,f['model_sha256'],f['producer_sha256'])
    dt=1000/source.fps;rows=observation_index(data,source.fps)
    groups=motion_groups(data)
    if sorted(i for g in groups for i in g)!=list(range(len(rows))):
        raise ValueError('anonymous partition differs')
    prepared={}
    for arm,fragments in (('group',False),('combined',True)):
        local=local_paths(groups,rows,fragments)
        proposals=native_candidates(local,dt)
        prepared[arm]=(local,proposals,continuation_options(local,proposals,dt))
    # Truth and ownership opened only after both anonymous candidate sets.
    credit=frozen_credit(Path(row['audit_path']),row['audit_sha256'],data,row['observation_sha256'])
    credits=credit['credits']
    spec=bound_json(row['spec_path'],row['spec_sha256'])
    manifest=json.loads((source.folder/'render-manifest.json').read_bytes())
    truth=row['events']
    if len(manifest['actor_masks'])!=len(credit['visible']):raise ValueError('mask clock differs')
    visible=defaultdict(lambda:defaultdict(set));credited=defaultdict(lambda:defaultdict(set))
    for m,v in zip(manifest['actor_masks'],credit['visible'],strict=True):
        if v:visible[m['actor_id']][m['source_frame']].add(m['role'])
    for r,(a,s) in zip(rows,credits,strict=True):
        if a is not None and s>=.8:
            if r['camera_role'] not in visible[a][r['frame_index']]:raise ValueError('credit lacks visibility')
            credited[a][r['frame_index']].add(r['camera_role'])
    exact=local_paths(owner_groups(rows,credits,data),rows,True)
    proposals=native_candidates(exact,dt)
    prepared['exact_owner']=(exact,proposals,continuation_options(exact,proposals,dt))
    arms={name:audit_paths(*args,credits,truth,dt) for name,args in prepared.items()}
    if arms['combined']['matched']<arms['group']['matched']:raise ValueError('combined capacity regressed')
    return dict(key=row['key'],truth=truth,clock_ms=dt,frames=len(data['rows']),observations=len(rows),
                empty_frames=int(sum(a==b for a,b in zip(data['offsets'],data['offsets'][1:]))),
                arms=arms,controls=role_controls(spec['actors'],visible,credited,truth,dt))


def summarize(cases):
    summary={}
    for scope in ('straight','straight_close','straight_negative','historical','historical_retreat','historical_counterflow'):
        subset=[c for c in cases if (c['key'][0].startswith('straight-') if scope.startswith('straight') else c['key'][0].startswith('train-'))
                and (not scope.endswith('_close') or c['key'][1]=='positive')
                and (not scope.endswith('_negative') or c['key'][1]=='negative')
                and (not scope.endswith('_retreat') or c['key'][1]=='retreat')
                and (not scope.endswith('_counterflow') or c['key'][1]=='counterflow')]
        result=dict(scenes=len(subset),truths=sum(len(c['truth']) for c in subset),
                    frames=sum(c['frames'] for c in subset),empty_frames=sum(c['empty_frames'] for c in subset))
        for arm in ('group','combined','exact_owner'):
            rr=[c['arms'][arm] for c in subset]
            result[arm]={k:sum(r[k] for r in rr) for k in ('paths','proposals','eligible_proposals','proposals_with_continuation','eligible_with_continuation','eligible_truths','matched')}
            result[arm]['misses']=dict(Counter(m['cause'] for r in rr for m in r['misses']))
        for arm in ('visible_role','credited_role','visible_root','credited_root'):
            rr=[a['arms'][arm]['score'] for c in subset for a in c['controls']]
            result[arm]={k:sum(r[k] for r in rr) for k in ('tp','fp','fn')}
        summary[scope]=result
    return summary


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    parent=load('straight_source');observed=load('straight_observation')
    by={tuple(r['key']):r for r in observed['sources']}
    if set(by)!={tuple(r['key']) for r in parent['sources']}:raise ValueError('straight scope differs')
    rows=[{**by[tuple(r['key'])],**r} for r in parent['sources']]
    historical=load('historical_source')['corrected_sources']
    for r in historical:
        # Frozen original physical truth is represented by the validated rendered
        # root events. Its <=.001ms parity to authored truth was already checked.
        rows.append({**r,'events':r['physical']['rendered_events']})
    sources=motion_source.require_motion_sources(rows)
    if len(rows)!=18 or any(s.fps!=16 for s in sources.values()):raise ValueError('native source scope differs')
    cases=[]
    for row in rows:
        c=inspect(sources[tuple(row['key'])],row,f);cases.append(c)
        print(c['key'],len(c['truth']),{k:v['matched'] for k,v in c['arms'].items()},flush=True)
    s=summarize(cases);a=s['straight'];b=s['straight_close']
    if (a['scenes'],a['truths'],b['truths'],s['straight_negative']['scenes'])!=(12,12,8,4):
        raise ValueError('extent differs')
    gate=dict(exact_owner=a['exact_owner']['matched']>=10 and b['exact_owner']['matched']>=7,
              anonymous=a['combined']['matched']>=max(9,a['exact_owner']['matched']-1)
                     and b['combined']['matched']>=max(6,b['exact_owner']['matched']-1))
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=s,gate=gate,cases=cases,
                decision='native_interval_capacity_pass' if all(gate.values()) else 'native_interval_capacity_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(raw)
    print(json.dumps(dict(summary=s,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

