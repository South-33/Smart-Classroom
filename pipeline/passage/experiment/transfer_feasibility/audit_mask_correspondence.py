"""Measure frozen local mask-memory correspondence without a counter fit."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_observations, mask_state_rows, verified_mask_scene
from pipeline.passage.experiment.transfer_feasibility import local_pair_evidence
from pipeline.passage.experiment.transfer_feasibility.local_mask_correspondence import LocalObserver, iou


def similarity(a, b):
    return 2*a*b/(a+b) if a+b else 0.


def rank(wrong, correct):
    d = correct['score'] - wrong['score']
    return 'correct' if d > 1e-8 else 'wrong' if d < -1e-8 else 'tie'


def edges(case):
    for row in case['errors']:
        yield tuple(row['edge']), False
        for alt in row['alternatives']:
            yield tuple(alt['edge']), True
        if row['control'] is not None:
            yield tuple(row['control']['edge']), True
    for row in case['rejected_exact_links']:
        yield tuple(row['edge']), True
        for other in row['competitors']:
            yield tuple(other['edge']), False


def audit_scene(observer, scene, folder, data, prior):
    pairs = dict(edges(prior))
    frame_by_mask = np.repeat(np.arange(len(data['rows'])), np.diff(data['offsets']))
    if len(frame_by_mask) != len(scene.area):
        raise ValueError('mask coverage differs')
    masks, frames, directed = {}, {}, defaultdict(set)
    shape = tuple(data['shape'])
    for (i,j), true in edges(prior):
        row = scene.by_edge[i,j]
        gap = int(scene.pairs[row,2])
        if (pairs[i,j] != true or (scene.labels[row] == 1) != true
                or not {i,j} <= scene.retained or gap not in (1,2)):
            raise ValueError('frozen pair scope differs')
        a,b = [data['rows'][frame_by_mask[q]] for q in (i,j)]
        if a['role'] != b['role'] or b['source_frame']-a['source_frame'] != gap:
            raise ValueError('pair frame alignment differs')
        for q, offset in ((i,0),(j,18)):
            if q not in masks:
                masks[q] = mask_observations.unpack(data['masks'][q],shape)
                if int(masks[q].sum()) != scene.area[q]:
                    raise ValueError('mask area differs')
                frames[q] = int(frame_by_mask[q])
            if not np.array_equal(mask_state_rows.mask_feature(masks[q]).numpy(),scene.features[row,offset:offset+18]):
                raise ValueError('cached mask geometry differs')
        directed[i].add(frames[j]); directed[j].add(frames[i])
    images = {}
    for f in sorted(set(frames.values())):
        image = cv2.imread(str(folder/data['rows'][f]['path']),cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != shape:
            raise ValueError('invalid source image')
        images[f] = image
    # All predictions use only the prompt mask and image sequence. The truth
    # masks are read after predictions and only to measure ownership support.
    predicted, prompt = {}, {}
    try:
        for i, queries in sorted(directed.items()):
            mask, presence = observer.prompt(images[frames[i]], masks[i])
            prompt[i] = dict(iou=iou(mask,masks[i]),presence=presence)
            for f in sorted(queries):
                mask, presence = observer.query(images[f])
                predicted[i,f] = (mask,presence)
            observer.reset()
    finally:
        observer.reset()
    manifest = json.loads((folder/'render-manifest.json').read_bytes())
    lookup = {(data['rows'][f]['role'],data['rows'][f]['source_frame']):f for f in images}
    truth = defaultdict(dict)
    for row in manifest['actor_masks']:
        f = lookup.get((row['role'],row['source_frame']))
        if f is not None:
            raw = cv2.imread(str(folder/row['path']),cv2.IMREAD_GRAYSCALE)
            if raw is None or raw.shape != shape:
                raise ValueError('invalid owned mask')
            truth[f][row['actor_id']] = raw > 0
    owners = {}
    for i,m in masks.items():
        share,owner = max((int((m&t).sum())/int(m.sum()),a) for a,t in truth[frames[i]].items())
        owners[i] = owner if share >= .5 else None
    def direction(i,j):
        propagated,presence = predicted[i,frames[j]]
        owned = truth[frames[j]].get(owners[i])
        return dict(iou=iou(propagated,masks[j]),presence=presence,area=int(propagated.sum()),
                    owned_visible=None if owned is None else bool(owned.any()),
                    owned_iou=None if owned is None else iou(propagated,owned))
    values = {}
    for (i,j),true in pairs.items():
        if true and (owners[i] is None or owners[i] != owners[j]):
            raise ValueError('true pair actor credit differs')
        forward,backward = direction(i,j),direction(j,i)
        values[i,j] = dict(score=similarity(forward['iou'],backward['iou']),forward=forward,backward=backward)
    def value(row):
        return values[tuple(row['edge'])]
    errors = []
    for row in prior['errors']:
        w = value(row)
        alternatives = [dict(edge=a['edge'],features=value(a),prior=a['prior'],
                             comparison=rank(w,value(a))) for a in row['alternatives']]
        c = row['control']
        errors.append(dict(edge=row['edge'],features=w,alternatives=alternatives,
                           control=None if c is None else dict(edge=c['edge'],features=value(c),comparison=rank(w,value(c)))))
    rejected = [dict(edge=r['edge'],features=value(r),competitors=[dict(edge=c['edge'],features=value(c),
                comparison=rank(value(c),value(r))) for c in r['competitors']]) for r in prior['rejected_exact_links']]
    return dict(key=scene.key,errors=errors,rejected_exact_links=rejected,measured_pairs=len(values),
                prompts=prompt,directed_queries=len(predicted))


def summarize(cases):
    summary = {}
    for scope in ('focus','counterflow','all'):
        selected = [c for c in cases if scope=='all' or (c['key'][1]=='counterflow')==(scope=='counterflow')]
        errors = [e for c in selected for e in c['errors']]
        alternatives = [e for e in errors if e['alternatives']]
        controls = [e['control'] for e in errors if e['control'] is not None]
        rejected = [r for c in selected for r in c['rejected_exact_links']]
        nonwins = [e for e in alternatives if not any(a['prior']['raw_residual']=='correct' for a in e['alternatives'])]
        def wins(e):
            return any(a['comparison']=='correct' for a in e['alternatives'])
        summary[scope] = dict(scenes=len(selected),errors=len(errors),alternatives=len(alternatives),
            matched_controls=len(controls),raw_context_nonwins=len(nonwins),rejected_exact_links=len(rejected),
            measured_pairs=sum(c['measured_pairs'] for c in selected),
            prompts=sum(len(c['prompts']) for c in selected),directed_queries=sum(c['directed_queries'] for c in selected),
            alternative_wins=sum(wins(e) for e in alternatives),
            all_alternatives_win=sum(all(a['comparison']=='correct' for a in e['alternatives']) for e in alternatives),
            raw_context_nonwins_recovered=sum(wins(e) for e in nonwins),matched=dict(Counter(c['comparison'] for c in controls)),
            rejected_beats_all_positive_wrong=sum(bool(r['competitors']) and all(a['comparison']=='correct' for a in r['competitors']) for r in rejected),
            alternatives_with_bidirectional_overlap=sum(any(a['features']['score']>0 for a in e['alternatives']) for e in alternatives),
            alternatives_with_bidirectional_owned_overlap=sum(any(all((a['features'][d]['owned_iou'] or 0)>0 for d in ('forward','backward')) for a in e['alternatives']) for e in alternatives))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    args = parser.parse_args()
    raw = args.freeze.read_bytes(); f = json.loads(raw)
    bound = local_pair_evidence.bound_bytes
    for path,sha in f['bindings']['files'].items():
        bound(Path(path),sha)
    def load(k):
        return json.loads(bound(Path(f[k]),f['bindings']['files'][f[k]]))
    plan = {(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acquisition = {(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    prior = {tuple(r['key']):r for r in load('transport_result')['cases']}
    if len(plan)!=104 or set(plan)!=set(acquisition) or len(prior)!=66 or not set(prior)<=set(plan):
        raise ValueError('source scope differs')
    producer = load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    if load('smoke_result')['decision']!='smoke_passed':
        raise ValueError('technical smoke did not pass')
    out = Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    cache = out.parent/'scenes'; cache.mkdir(exist_ok=True)
    freeze_sha = hashlib.sha256(raw).hexdigest()
    observer = LocalObserver(Path(f['model'])); cv2.setNumThreads(1)
    cases, hashes = [], {}
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key = scene.key
        if key not in prior:
            continue
        row,a = plan[key],acquisition[key]
        spec = json.loads(bound(Path(row['spec_path']),row['spec_sha256']))
        folder = Path(spec['output_dir'])
        data = verified_mask_scene.observations(folder,a['source']['source_sha256'],Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer)
        checkpoint = cache/('-'.join(key)+'.json')
        binding = dict(freeze_sha256=freeze_sha,source_sha256=a['source']['source_sha256'],observation_sha256=a['observation_sha256'])
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_bytes())
            if saved['binding'] != binding or tuple(saved['case']['key']) != key:
                raise ValueError('checkpoint binding differs')
        else:
            saved = dict(binding=binding,case=audit_scene(observer,scene,folder,data,prior[key]))
            temp = checkpoint.with_suffix('.tmp')
            temp.write_text(json.dumps(saved,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
            temp.replace(checkpoint)
        cases.append(saved['case']); hashes[checkpoint.as_posix()] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if len(cases)%8==0:
            print('audited',len(cases),flush=True)
    s = summarize(cases)
    if (s['all']['scenes'],s['all']['errors'],s['focus']['alternatives'],s['counterflow']['alternatives'],s['focus']['raw_context_nonwins'],s['all']['measured_pairs']) != (66,73,37,17,9,275):
        raise ValueError('frozen error census differs')
    checks = dict(focus=s['focus']['alternative_wins']>=30,counterflow=s['counterflow']['alternative_wins']>=13,
                  context=s['focus']['raw_context_nonwins_recovered']>=5,controls=s['focus']['matched'].get('correct',0)>=35)
    payload = dict(freeze_sha256=freeze_sha,bindings=f['bindings'],checkpoint_hashes=hashes,
                   decision='gate_passed' if all(checks.values()) else 'gate_failed',checks=checks,summary=s,cases=cases)
    encoded = json.dumps(payload,indent=2,allow_nan=False)+'\n'
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(encoded)
    print(json.dumps(dict(checks=checks,summary=s),indent=2))


if __name__=='__main__':
    main()
