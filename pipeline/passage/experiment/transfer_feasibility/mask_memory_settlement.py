"""Frozen scoped mask-memory association, with privileged settlement for diagnosis."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_observations, mask_state_rows, verified_mask_scene
from pipeline.passage.experiment.transfer_feasibility import local_pair_evidence, local_pair_model, mask_memory_scope, spatial_continuation
from pipeline.passage.experiment.transfer_feasibility.audit_mask_correspondence import similarity
from pipeline.passage.experiment.transfer_feasibility.local_mask_correspondence import LocalObserver, iou


def measure(observer, scene, folder, data, scope):
    """Compute every scoped edge without using credit or selected true links."""
    frame_by_mask=np.repeat(np.arange(len(data['rows'])),np.diff(data['offsets']))
    if len(frame_by_mask)!=len(scene.area):
        raise ValueError('observation count differs')
    shape=tuple(data['shape']); masks={}; frames={}; directed=defaultdict(set)
    for i,j in sorted(scope):
        r=scene.by_edge[i,j]; gap=int(scene.pairs[r,2]); a,b=map(int,frame_by_mask[[i,j]])
        ra,rb=data['rows'][a],data['rows'][b]
        if gap not in (1,2) or ra['role']!=rb['role'] or rb['source_frame']-ra['source_frame']!=gap:
            raise ValueError('pair alignment differs')
        for q,offset in ((i,0),(j,18)):
            if q not in masks:
                masks[q]=mask_observations.unpack(data['masks'][q],shape); frames[q]=int(frame_by_mask[q])
            if int(masks[q].sum())!=scene.area[q] or not np.array_equal(mask_state_rows.mask_feature(masks[q]).numpy(),scene.features[r,offset:offset+18]):
                raise ValueError('mask geometry differs')
        directed[i].add(b); directed[j].add(a)
    images={}
    for f in sorted(set(frames.values())):
        image=cv2.imread(str(folder/data['rows'][f]['path']),cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape!=shape:
            raise ValueError('invalid frame')
        images[f]=image
    queries={}; prompts={}
    try:
        for i,fs in sorted(directed.items()):
            m,p=observer.prompt(images[frames[i]],masks[i]); prompts[i]=dict(iou=iou(m,masks[i]),presence=p)
            for f in sorted(fs):
                queries[i,f]=observer.query(images[f])
            observer.reset()
    finally:
        observer.reset()
    rows=[]
    for i,j in sorted(scope):
        a,pa=queries[i,frames[j]]; b,pb=queries[j,frames[i]]
        fw=iou(a,masks[j]); bw=iou(b,masks[i])
        rows.append(dict(edge=[i,j],forward=fw,backward=bw,score=similarity(fw,bw),presence=[pa,pb]))
    return dict(rows=rows,prompts=prompts,directed_queries=len(queries))


def assign(scene,fixed,scope,rows):
    scores={tuple(r['edge']):r['score'] for r in rows}
    if len(scores)!=len(rows) or set(scores)!=scope or not all(0<=s<=1 for s in scores.values()):
        raise ValueError('scope score coverage differs')
    kept=sorted(scene.retained); remap={i:k for k,i in enumerate(kept)}
    # A majority of union in harmonic bidirectional overlap. No fitted cutoff.
    costs={(remap[i],remap[j]):1-s for (i,j),s in scores.items() if s>.5}
    selected={(kept[i],kept[j]) for i,j in spatial_continuation.assign(kept,costs)}
    return mask_memory_scope.groups_from_edges(kept,fixed|selected),selected


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--freeze',type=Path,required=True); args=parser.parse_args()
    raw=args.freeze.read_bytes(); f=json.loads(raw); bound=local_pair_evidence.bound_bytes
    for path,sha in f['bindings']['files'].items():
        bound(Path(path),sha)
    def load(k):
        return json.loads(bound(Path(f[k]),f['bindings']['files'][f[k]]))
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acquisition={(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    old={tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    held=load('held_result'); held_cases={tuple(c['key']):c for c in held['cases']}
    scoped=load('scope_result'); scopes={tuple(c['key']):c for c in scoped['cases']}
    if scoped['decision']!='scope_qualifies' or set(scopes)!=set(held_cases) or len(scopes)!=26 or not set(scopes)<=set(plan) or set(plan)!=set(acquisition):
        raise ValueError('held scope differs')
    producer=load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    cache=out.parent/'scenes'; cache.mkdir(exist_ok=True); freeze_sha=hashlib.sha256(raw).hexdigest()
    observer=LocalObserver(Path(f['model'])); cv2.setNumThreads(1); cases=[]; hashes={}
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if key not in scopes:
            continue
        c=held_cases[key]; obs=old[key]['observations']; temporal=scene.pairs[:,2]>0
        with np.load(Path(c['logits_path']),allow_pickle=False) as z:
            bound(Path(c['logits_path']),c['logits_sha256'])
            if str(z['freeze'].item())!=held['freeze_sha256'] or not np.array_equal(z['pairs'],scene.pairs[temporal]):
                raise ValueError('logit binding differs')
            logits=z['pair']
        baseline=local_pair_model.fixed_duplicate_partition(scene,obs,logits)
        selected=mask_memory_scope.selected_edges(baseline)
        fixed,scope=mask_memory_scope.open_slots(mask_memory_scope.temporal_edges(scene),selected)
        prior=scopes[key]
        if selected!=set(map(tuple,c['selections']['pair'])) or fixed!=set(map(tuple,prior['fixed'])) or scope!=set(map(tuple,prior['scope'])):
            raise ValueError('observable scope replay differs')
        row,a=plan[key],acquisition[key]; spec=json.loads(bound(Path(row['spec_path']),row['spec_sha256']))
        roots={actor['actor_id']:[s['position_m'][:2] for s in actor['trajectory']['samples']] for actor in spec['actors']}
        def score(groups):
            return local_pair_model.score_groups(groups,obs,roots,row['events'])['results']['root_joint']['score']
        if score(baseline)!=prior['baseline']:
            raise ValueError('settlement replay differs')
        folder=Path(spec['output_dir']); data=verified_mask_scene.observations(folder,a['source']['source_sha256'],Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer)
        checkpoint=cache/('-'.join(key)+'.json'); binding=dict(freeze_sha256=freeze_sha,source_sha256=a['source']['source_sha256'],observation_sha256=a['observation_sha256'])
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['binding']!=binding or tuple(saved['case']['key'])!=key:
                raise ValueError('checkpoint binding differs')
        else:
            evidence=measure(observer,scene,folder,data,scope)
            if len(evidence['prompts'])!=prior['scoped_cost']['prompts'] or evidence['directed_queries']!=prior['scoped_cost']['directed_queries']:
                raise ValueError('query coverage differs')
            groups,chosen=assign(scene,fixed,scope,evidence['rows'])
            scores={tuple(r['edge']):r['score'] for r in evidence['rows']}
            true={e for e in scope if scene.labels[scene.by_edge[e]]==1}; eligible={e for e,v in scores.items() if v>.5}
            # Privileged positive-only control diagnoses remaining eligibility versus false competition.
            true_rows=[dict(r,score=r['score'] if tuple(r['edge']) in true else 0.) for r in evidence['rows']]
            oracle,_=assign(scene,fixed,scope,true_rows)
            result=dict(key=key,baseline=prior['baseline'],scoped_exact=prior['scoped_exact'],candidate=score(groups),eligible_true_only=score(oracle),
                        selected=sorted(chosen),fixed=sorted(fixed),true_candidates=len(true),true_eligible=len(true&eligible),wrong_eligible=len(eligible-true),wrong_selected=len(chosen-true),**evidence)
            saved=dict(binding=binding,case=result); temp=checkpoint.with_suffix('.tmp'); temp.write_text(json.dumps(saved,allow_nan=False)+'\n',encoding='utf-8',newline='\n'); temp.replace(checkpoint)
        cases.append(saved['case']); hashes[checkpoint.as_posix()]=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        print('scored',len(cases),'of',len(scopes),flush=True)
    summary={}
    for part in ('focus','counterflow','all'):
        cs=[c for c in cases if part=='all' or (c['key'][1]=='counterflow')==(part=='counterflow')]
        summary[part]={mode:{k:sum(c[mode][k] for c in cs) for k in ('tp','fp','fn')} for mode in ('baseline','scoped_exact','candidate','eligible_true_only')}
        summary[part].update({k:sum(c[k] for c in cs) for k in ('true_candidates','true_eligible','wrong_eligible','wrong_selected','directed_queries')})
        summary[part].update(pairs=sum(len(c['rows']) for c in cs),prompts=sum(len(c['prompts']) for c in cs))
    s=summary
    if (len(cases),s['all']['pairs'],s['all']['prompts'],s['all']['directed_queries'])!=(26,1191,455,1167):
        raise ValueError('complete scope coverage differs')
    checks=dict(focus=s['focus']['candidate']['tp']>=23 and s['focus']['candidate']['fp']==0,
                counterflow=s['counterflow']['candidate']['tp']>=13 and s['counterflow']['candidate']['fp']==0)
    payload=dict(freeze_sha256=freeze_sha,bindings=f['bindings'],decision='gate_passed' if all(checks.values()) else 'gate_failed',checks=checks,summary=s,cases=cases,checkpoint_hashes=hashes)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(checks=checks,summary=s),indent=2))


if __name__=='__main__':
    main()
