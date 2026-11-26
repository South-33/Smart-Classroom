"""Same-camera prompt correspondence through anonymous detector interruptions.

Direct single-prompt queries, not recurrent video tracking. All candidate
scope, links and proposed masks are computed before reading synthetic credit.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import pack, unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import observable_history as history
from pipeline.passage.experiment.transfer_feasibility.local_mask_correspondence import LocalObserver, iou
from pipeline.passage.experiment.transfer_feasibility.motion_groups import motion_groups
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import observation_index, owner_groups, local_paths, native_candidates
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import temporal_graph, oracle_rows
from pipeline.passage.training.source_binding import sha256_file


def scope(groups, rows):
    by=defaultdict(list)
    for r in rows:
        by[r['camera_role'],r['frame_index']].append(r['index'])
    endpoints={(a[-1],b[0]) for a in groups for b in groups
               if rows[a[-1]]['camera_role']==rows[b[0]]['camera_role']
               and 0<rows[b[0]]['frame_index']-rows[a[-1]]['frame_index']<=16}
    # All competing detector masks at both endpoint clocks, even non-endpoints.
    pairs=set()
    for i,j in endpoints:
        a,b=rows[i],rows[j];role=a['camera_role']
        pairs.update((x,y) for x in by[role,a['frame_index']] for y in by[role,b['frame_index']])
    return endpoints,pairs


def select(endpoints,scores,rows):
    fw=defaultdict(list);bw=defaultdict(list)
    for (i,j),v in scores.items():
        fw[i,rows[j]['frame_index']].append((v,j))
        bw[j,rows[i]['frame_index']].append((v,i))
    def best(options,idx):
        ranked=sorted(options,reverse=True)
        return ranked[0][1]==idx and (len(ranked)==1 or ranked[0][0]>ranked[1][0])
    return {(i,j) for i,j in endpoints if scores[i,j]>.5
            and best(fw[i,rows[j]['frame_index']],j)
            and best(bw[j,rows[i]['frame_index']],i)}


def similarity(a,b):
    return 2*a*b/(a+b) if a+b else 0.


def recover_mask(a,b,existing):
    if iou(a,b)<=.5:return None
    mask=a&b
    if not mask.any() or any(iou(mask,m)>.5 for m in existing):return None
    return mask


def measure(observer,folder,data,rows,endpoints,pairs):
    shape=tuple(data['shape']);masks=[unpack(m,shape) for m in data['masks']]
    frames=np.repeat(np.arange(len(data['rows'])),np.diff(data['offsets'])).tolist()
    by_clock={(r['role'],r['source_frame']):f for f,r in enumerate(data['rows'])}
    images={};queries={};prompts={}
    def image(f):
        if f not in images:
            m=cv2.imread(str(folder/data['rows'][f]['path']),cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape!=shape:raise ValueError('invalid query image')
            images[f]=m
        return images[f]
    def query(requests):
        directed=defaultdict(set)
        for i,f in requests:
            if (i,f) not in queries:directed[i].add(f)
        try:
            for i,fs in sorted(directed.items()):
                m,p=observer.prompt(image(frames[i]),masks[i])
                prompts[i]=dict(iou=iou(m,masks[i]),presence=p)
                for f in sorted(fs):
                    if data['rows'][f]['role']!=rows[i]['camera_role']:raise ValueError('cross-camera query')
                    queries[i,f]=observer.query(image(f))
                observer.reset()
        finally:observer.reset()
    query({(i,frames[j]) for i,j in pairs}|{(j,frames[i]) for i,j in pairs})
    scores={};records=[]
    for i,j in sorted(pairs):
        a,pa=queries[i,frames[j]];b,pb=queries[j,frames[i]]
        fw=iou(a,masks[j]);bw=iou(b,masks[i])
        scores[i,j]=similarity(fw,bw)
        records.append(dict(edge=[i,j],endpoint=(i,j) in endpoints,forward=fw,backward=bw,
                            score=scores[i,j],presence=[pa,pb]))
    selected=select(endpoints,scores,rows)
    gaps={(i,j):[by_clock[rows[i]['camera_role'],t] for t in range(rows[i]['frame_index']+1,rows[j]['frame_index'])]
          for i,j in selected}
    query({(k,f) for (i,j),fs in gaps.items() for k in (i,j) for f in fs})
    proposed=[]
    for (i,j),fs in sorted(gaps.items()):
        for f in fs:
            a,pa=queries[i,f];b,pb=queries[j,f]
            m=recover_mask(a,b,masks[int(data['offsets'][f]):int(data['offsets'][f+1])])
            if m is not None:proposed.append(((i,j),f,m))
    return selected,records,proposed,queries,prompts


def audit_masks(folder,data,rows,endpoints,selected,proposed,credit):
    # Audit only: original frozen majority credit and visible actor masks.
    credits=credit['credits']
    frames=np.repeat(np.arange(len(data['rows'])),np.diff(data['offsets'])).tolist()
    by_clock={(r['role'],r['source_frame']):f for f,r in enumerate(data['rows'])}
    def owner(i):
        a,s=credits[i];return a if s>=.8 else None
    def same(i,j):
        return owner(i) is not None and owner(i)==owner(j)
    known={(frames[i],owner(i)) for i in range(len(rows)) if owner(i) is not None}
    manifest=json.loads((folder/'render-manifest.json').read_bytes())
    paths={(by_clock[m['role'],m['source_frame']],m['actor_id']):folder/m['path'] for m in manifest['actor_masks']}
    if len(paths)!=len(manifest['actor_masks']):raise ValueError('duplicate owned mask')
    visible={key for key,v in zip(paths,credit['visible'],strict=True) if v}
    targets=set()
    for i,j in endpoints:
        if not same(i,j):continue
        for t in range(rows[i]['frame_index']+1,rows[j]['frame_index']):
            f=by_clock[rows[i]['camera_role'],t];key=(f,owner(i))
            if key in visible and key not in known:targets.add(key)
    cache={}
    def owned(key):
        if key not in cache:
            m=cv2.imread(str(paths[key]),cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape!=tuple(data['shape']):raise ValueError('invalid owned mask')
            cache[key]=m>0
        return cache[key]
    found=set();counts=Counter();details=[]
    for (i,j),f,m in proposed:
        a=owner(i)
        key=(f,a)
        # Credit an added mask only if both anchors are the same actor and the
        # mask is genuinely new, visible, sufficiently complete and pure.
        overlap=iou(m,owned(key)) if key in visible else 0.
        share=float(np.count_nonzero(m&owned(key))/np.count_nonzero(m)) if key in visible else 0.
        good=same(i,j) and key in targets and overlap>=.5 and share>=.8
        kind='recovered' if good else 'wrong_or_unknown_pair' if not same(i,j) else 'not_visible' if key not in visible else 'already_detected' if key in known else 'poor_mask'
        counts[kind]+=1
        if good:found.add(key)
        details.append(dict(edge=[i,j],frame=f,area=int(m.sum()),owned_iou=overlap,share=share,kind=kind))
    pairs=Counter('same' if same(i,j) else 'different' if owner(i) is not None and owner(j) is not None else 'unknown' for i,j in endpoints)
    selected_counts=Counter('same' if same(i,j) else 'different' if owner(i) is not None and owner(j) is not None else 'unknown' for i,j in selected)
    return dict(endpoint_labels=dict(pairs),selected_labels=dict(selected_counts),missing_visible_ticks=len(targets),
                recovered_visible_ticks=len(found),proposed_masks=dict(counts),mask_details=details,
                targets=sorted(targets),recovered=sorted(found),
                labels=[dict(edge=[i,j],same_owner=same(i,j),known=owner(i) is not None and owner(j) is not None) for i,j in sorted(endpoints)])


def inspect(cohort,s,observer,output,digest):
    checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
    data=cohort.observations(s)
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_bytes())
        if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256 or sha256_file(Path(saved['query_path']))!=saved['query_sha256']:
            raise ValueError('checkpoint binding differs')
        cohort.audit(s,data)
        return saved['case']
    rows=observation_index(data,16);groups=motion_groups(data)
    endpoints,pairs=scope(groups,rows)
    selected,records,proposed,queries,prompts=measure(observer,s.source.folder,data,rows,endpoints,pairs)
    causal={(i,j) for g in groups for i,j in zip(g,g[1:])}
    extents={'causal':history.reach(rows,causal),'prompt':history.reach(rows,causal|selected)}
    original=local_paths(groups,rows);original_proposals=native_candidates(original,62.5)
    # No credit or owned pixels before this point.
    credit=cohort.audit(s,data);truth=cohort.truth(s);credits=credit['credits']
    audit=audit_masks(s.source.folder,data,rows,endpoints,selected,proposed,credit)
    exact=owner_groups(rows,credits,data);extent,known=history.exact_extent(rows,exact,credits)
    short,_,_=oracle_rows(exact,temporal_graph(rows,62.5),125,rows,False);short=local_paths(short,rows)
    # Conditional perfect endpoint classification is a scope ceiling.
    exact_links={tuple(r['edge']) for r in audit['labels'] if r['same_owner']}
    extents['exact_endpoint']=history.reach(rows,causal|exact_links)
    partitions={'original':history.evaluate(original,original_proposals,extents,extent,known,credits,truth,62.5),
                'short_oracle':history.evaluate(short,native_candidates(short,62.5),extents,extent,known,credits,truth,62.5)}
    case=dict(key=s.key,truths=len(truth),endpoints=len(endpoints),pairs=len(pairs),selected=sorted(selected),
              endpoint_scores=records,prompts=prompts,queries=len(queries),audit=audit,partitions=partitions)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    path=checkpoint.with_suffix('.npz')
    keys=sorted(queries);shape=tuple(data['shape'])
    with path.open('wb') as h:
        np.savez_compressed(h,keys=np.array(keys,dtype=np.int64).reshape(-1,2),
                            masks=np.array([pack(queries[k][0]) for k in keys],dtype=np.uint8).reshape(len(keys),-1) if keys else np.empty((0,(shape[0]*shape[1]+7)//8),np.uint8),
                            presence=np.array([queries[k][1] for k in keys]),shape=shape)
    case.update(query_path=path.as_posix(),query_sha256=sha256_file(path))
    publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,query_path=path.as_posix(),
                            query_sha256=case['query_sha256'],case=case))
    return case


def summarize(cases):
    out={}
    for name in ('all','dense','dense_negative','earlier'):
        selected=[c for c in cases if name=='all' or (name=='dense' and c['key'][0].startswith('continuation-'))
                  or (name=='dense_negative' and c['key'][0].startswith('continuation-') and c['key'][1]=='negative')
                  or (name=='earlier' and not c['key'][0].startswith('continuation-'))]
        s={k:sum(c[k] for c in selected) for k in ('truths','endpoints','pairs','queries')}
        s['scenes']=len(selected)
        for k in ('endpoint_labels','selected_labels','proposed_masks'):
            n=Counter()
            for c in selected:n.update(c['audit'][k])
            s[k]=dict(n)
        for k in ('missing_visible_ticks','recovered_visible_ticks'):s[k]=sum(c['audit'][k] for c in selected)
        s['partitions']={}
        for part in ('original','short_oracle'):
            pp=[c['partitions'][part] for c in selected]
            s['partitions'][part]={'base':{k:sum(x['base'][k] for x in pp) for k in ('matched','maximum_all','proposals')}}
            for arm in ('causal','prompt','exact_endpoint','exact_history'):
                n=Counter()
                for x in pp:n.update(x['arms'][arm]['census'])
                s['partitions'][part][arm]=dict(matched=sum(x['arms'][arm]['matched'] for x in pp),
                                               maximum_all=sum(x['arms'][arm]['maximum_all'] for x in pp),census=dict(n))
        out[name]=s
    return out


def gate(summary):
    a=summary['all'];d=summary['dense_negative'];p=a['partitions']['short_oracle']['prompt'];base=a['partitions']['short_oracle']['base']
    labels=a['selected_labels'];m=a['proposed_masks'];good=m.get('recovered',0);total=sum(m.values())
    return dict(scope=a['scenes']==30 and a['endpoints']==328 and a['truths']==38,
                mask_recovery=a['missing_visible_ticks']>0 and 2*a['recovered_visible_ticks']>=a['missing_visible_ticks'],
                mask_precision=total>0 and 10*good>=9*total,
                wrong_links=labels.get('different',0)+labels.get('unknown',0)==0,
                conflict_recall=p['census'].get('tp',0)>=28,
                retain_capacity=p['matched']==base['matched'] and p['census'].get('eligible_flag',0)==0
                    and a['partitions']['original']['prompt']['matched']==a['partitions']['original']['base']['matched'],
                negative=d['partitions']['short_oracle']['prompt']['maximum_all']==0)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if len(cohort.scenes)!=30 or any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):
        raise ValueError('cohort bindings differ')
    prior={tuple(c['key']):c['partitions'] for c in json.loads(Path(f['prior_result']).read_bytes())['cases']}
    if set(prior)!={s.key for s in cohort.scenes}:raise ValueError('prior scope differs')
    cv2.setNumThreads(1);observer=LocalObserver(Path(f['model']))
    output=Path(f['result_path']).parent
    cases=[]
    for s in cohort.scenes:
        c=inspect(cohort,s,observer,output,digest);cases.append(c)
        for name,p in c['partitions'].items():
            if p['base']!=prior[s.key][name]['base'] or p['arms']['causal']!=prior[s.key][name]['arms']['causal']:
                raise ValueError('prior capacity parity differs')
        print(s.key,c['endpoints'],c['pairs'],c['queries'],c['audit']['selected_labels'],
              c['audit']['missing_visible_ticks'],c['audit']['recovered_visible_ticks'],flush=True)
    summary=summarize(cases);g=gate(summary)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=g,cases=cases,
                decision='prompt_interruption_pass' if all(g.values()) else 'prompt_interruption_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary,gate=g,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

