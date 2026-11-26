"""Acquire qualified native sources and audit local continuation capacity.

Observation caches remain anonymous; credit is opened only after the anonymous
partition and temporal graph exist. No fitted link scores or event decoder.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pipeline.passage.benchmark import mask_observations, mask_audit_evidence
from pipeline.passage.benchmark.verified_mask_scene import frozen_credit
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.motion_groups import motion_groups
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import (
    observation_index, owner_groups, role_controls,
)
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import (
    temporal_graph, oracle_rows, evaluate, owner,
)
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def audit(source,row,data,credit_path,credit_sha):
    dt=1000/source.fps;rows=observation_index(data,source.fps)
    groups=motion_groups(data)
    if sorted(i for g in groups for i in g)!=list(range(len(rows))):
        raise ValueError('anonymous partition differs')
    graph=temporal_graph(rows,dt)
    credit=frozen_credit(credit_path,credit_sha,data,row['observation_sha256'])
    credits=credit['credits']
    spec=bound_json(row['spec_path'],row['spec_sha256'])
    manifest=json.loads((source.folder/'render-manifest.json').read_bytes())
    if len(manifest['actor_masks'])!=len(credit['visible']):raise ValueError('mask clock differs')
    visible=defaultdict(lambda:defaultdict(set));credited=defaultdict(lambda:defaultdict(set))
    for m,v in zip(manifest['actor_masks'],credit['visible'],strict=True):
        if v:visible[m['actor_id']][m['source_frame']].add(m['role'])
    for r,(a,s) in zip(rows,credits,strict=True):
        if a is not None and s>=.8:
            if r['camera_role'] not in visible[a][r['frame_index']]:raise ValueError('credit lacks visibility')
            credited[a][r['frame_index']].add(r['camera_role'])
    controls=role_controls(spec['actors'],visible,credited,row['events'],dt)
    exact=owner_groups(rows,credits,data)
    kept={i for g in exact for i in g}
    dropped=Counter('duplicate' if owner(credits[r['index']]) is not None else 'uncredited'
                    for r in rows if r['index'] not in kept)
    arms={'original':evaluate(groups,rows,credits,row['events'],dt),
          'exact_owner':evaluate(exact,rows,credits,row['events'],dt)}
    desired=[(i,j) for g in exact for i,j in zip(g,g[1:])]
    incoming=defaultdict(list);outgoing=defaultdict(list)
    for (i,j),gap in graph.items():
        outgoing[i].append((j,gap));incoming[j].append((i,gap))
    census={}
    for horizon in (125,300,4000):
        partition,links,wanted=oracle_rows(exact,graph,horizon,rows,False)
        if wanted!=desired:raise ValueError('link target differs')
        name='row_'+str(horizon)
        arms[name]=evaluate(partition,rows,credits,row['events'],dt)
        n=Counter()
        for i,j in desired:
            if graph.get((i,j),float('inf'))>horizon:
                n['missing']+=1;continue
            n['available']+=1
            neighbors=[k for k,g in incoming[j]+outgoing[i] if g<=horizon]
            n['competing_wrong_or_unknown']+=int(any(owner(credits[k])!=owner(credits[i]) for k in neighbors))
        census[str(horizon)]=dict(candidate_edges=sum(g<=horizon for g in graph.values()),**n)
    retained,_,_=oracle_rows(exact,graph,125,rows,True)
    arms['row_125_keep_null']=evaluate(retained,rows,credits,row['events'],dt)
    return dict(controls=controls,arms=arms,links=census,desired_links=len(desired),discarded=dict(dropped))


def acquire(source,row,f,digest,output):
    path=output.joinpath(*row['key'],'checkpoint.json')
    if path.exists():
        saved=json.loads(path.read_bytes())
        if saved['freeze_sha256']!=digest or saved['source_sha256']!=row['source_sha256']:
            raise ValueError('checkpoint source differs')
        result=saved['case']
        # Recheck both cached byte bindings and original source even on resume.
        data=motion_source.read(source,result,f['model_sha256'],f['producer_sha256'])
        frozen_credit(Path(result['audit_path']),result['audit_sha256'],data,result['observation_sha256'])
        return result
    data,_,obs=mask_observations.observe(source.folder,Path(f['model_path']),source.source_sha256,f['model_sha256'])
    if data['binding']['producer_sha256']!=f['producer_sha256']:raise ValueError('producer differs')
    obs_sha=sha256_file(obs)
    _,_,credit=mask_audit_evidence.evidence(source.folder,source.source_sha256,obs,obs_sha,f['model_sha256'])
    credit_sha=sha256_file(credit)
    result=dict(row,observation_path=obs.resolve().relative_to(Path.cwd()).as_posix(),observation_sha256=obs_sha,
                audit_path=credit.resolve().relative_to(Path.cwd()).as_posix(),audit_sha256=credit_sha,
                frames=len(data['rows']),mask_rows=len(data['masks']))
    result.update(audit(source,result,data,credit,credit_sha))
    path.parent.mkdir(parents=True,exist_ok=True)
    publish(path,dict(freeze_sha256=digest,source_sha256=source.source_sha256,case=result))
    return result


def summarize(cases):
    result={}
    for scope in ('all','positive','counterflow','negative'):
        selected=[c for c in cases if scope=='all' or c['key'][1]==scope]
        s=dict(scenes=len(selected),truths=sum(len(c['events']) for c in selected),
               frames=sum(c['frames'] for c in selected),mask_rows=sum(c['mask_rows'] for c in selected),
               arms={},controls={},links={},discarded={})
        for arm in cases[0]['arms']:
            s['arms'][arm]={k:sum(c['arms'][arm][k] for c in selected) for k in
                            ('paths','mixed_paths','rows','proposals','matched','maximum_all','maximum_same_owner','extra_all','extra_same_owner')}
        for arm in ('visible_role','credited_role','visible_root','credited_root'):
            s['controls'][arm]={k:sum(a['arms'][arm]['score'][k] for c in selected for a in c['controls']) for k in ('tp','fp','fn')}
        for h in ('125','300','4000'):
            n=Counter()
            for c in selected:n.update(c['links'][h])
            s['links'][h]=dict(n)
        n=Counter()
        for c in selected:n.update(c['discarded'])
        s['discarded']=dict(n)
        s['desired_links']=sum(c['desired_links'] for c in selected)
        result[scope]=s
    return result


def gates(summary):
    all_=summary['all'];short=all_['arms']['row_125'];exact=all_['arms']['exact_owner']
    return dict(scope=all_['scenes']==12 and all_['truths']==16 and all_['frames']==2072,
                visible_parity=all_['controls']['visible_role']==dict(tp=15,fp=1,fn=1),
                credited_capacity=summary['positive']['controls']['credited_root']['tp']>=7 and
                    summary['counterflow']['controls']['credited_root']['tp']>=6,
                short_capacity=all(summary[k]['arms']['row_125']['matched']>=summary[k]['arms']['exact_owner']['matched']
                                   for k in ('positive','counterflow')) and short['matched']>=14,
                short_excess=short['extra_same_owner']<=1 and short['extra_all']<=2,
                negative=summary['negative']['arms']['row_125']['maximum_all']==0,
                exact_capacity=exact['matched']>=14)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    parent=bound_json(f['source_receipt'],f['bindings']['files'][f['source_receipt']])
    if parent['decision']!='continuation_training_source_pass' or not all(parent['gate'].values()):
        raise ValueError('source not qualified')
    rows=parent['sources'];sources=motion_source.require_motion_sources(rows)
    if len(sources)!=12 or any(s.fps!=16 for s in sources.values()):raise ValueError('source scope differs')
    output=Path(f['result_path']).parent
    cases=[]
    for row in rows:
        print('acquire',row['key'],flush=True)
        case=acquire(sources[tuple(row['key'])],row,f,digest,output);cases.append(case)
        print(row['key'],case['mask_rows'],{a:(v['matched'],v['maximum_all']) for a,v in case['arms'].items()},flush=True)
    summary=summarize(cases);gate=gates(summary)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,sources=cases,
                decision='dense_native_graph_pass' if all(gate.values()) else 'dense_native_graph_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

