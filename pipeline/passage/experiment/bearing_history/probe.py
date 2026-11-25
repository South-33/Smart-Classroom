"""Optimistic anonymous bearing-history compatibility on consumed training runs."""
import json
from pathlib import Path

import cv2
import lap
import numpy as np

from pipeline.passage.benchmark.mask_audit_evidence import evidence
from pipeline.passage.benchmark.mask_observations import read_cache, unpack
from pipeline.passage.experiment.joint_diverse_curriculum import acquire, compare, compact_control
from pipeline.passage.experiment.temporal_transfer_state.probe import ray
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.source_binding import sha256_file as digest

P = acquire.P
OUT = P / 'experiment/bearing_history/output/remainder-v2'
FREEZE = P / 'benchmark/receipts/bearing-history-v2-freeze-20261125.json'
RESULT = OUT / 'result.json'
ROLES = ('inside', 'outside')
WINDOW = 12  # 1.5 s of native ticks at each end


def observation(mask, camera, tick):
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    top = ys <= ys.min() + .25 * (ys.max() - ys.min())
    u, v = (np.median(xs[top])+.5)/w, (np.median(ys[top])+.5)/h
    direction = ray(camera, u, v, h/w)[:2]
    direction /= np.linalg.norm(direction)
    clipped = xs.min()==0 or xs.max()==w-1 or ys.min()==0
    return (tick*.125, *camera['origin'][:2], *direction, bool(clipped))


def fit_path(left, right, doorway, unclipped):
    """Fit one constant-X, linear-Y path to both horizontal ray histories.

    The residual is perpendicular ray distance, not actor or height similarity.
    The shared physical doorway interval is the only positional prior.
    """
    sides = [[r for r in side if not unclipped or not r[-1]] for side in (left,right)]
    if min(map(len,sides))<3:
        return None
    a,b = sides
    t,ox,oy,dx,dy,_ = np.asarray(a+b).T
    t -= (a[-1][0]+b[0][0])/2
    mat = np.column_stack((dy,-dx,-dx*t))
    rhs = dy*ox-dx*oy
    if np.linalg.matrix_rank(mat)<3:
        return None
    x,y,v = np.linalg.lstsq(mat,rhs,rcond=None)[0]
    bounded = np.clip(x,*doorway)
    if bounded!=x:
        x=bounded
        y,v = np.linalg.lstsq(mat[:,1:],rhs-mat[:,0]*x,rcond=None)[0]
    forward = dx*(x-ox)+dy*(y+v*t-oy)
    if np.any(forward<=0):
        return None
    residual = mat@np.array([x,y,v])-rhs
    return dict(rms_m=float(np.sqrt(np.mean(residual**2))),x_m=float(x),
                y_mid_m=float(y),vy_mps=float(v),support=list(map(len,sides)))


def assign(n, costs):
    # Maximum cardinality, then minimum total physical residual. No truth input.
    cap = (n+1)*(1+max(costs.values(),default=0.))
    matrix = np.full((n,2*n),2*cap)
    matrix[:,n:] = cap
    for (i,j), cost in costs.items():
        matrix[i,j] = cost
    _,right,_ = lap.lapjv(matrix,extend_cost=True)
    return {(i,int(j)) for i,j in enumerate(right) if (i,int(j)) in costs}


def load_histories(row, acquired, expected_cache, records):
    spec = acquire.read_bound(Path(row['spec_path']),row['spec_sha256'])
    folder = Path(spec['output_dir']); path = Path(acquired['observation_path'])
    credit,_,cache = evidence(folder,acquired['source']['source_sha256'],path,
                              acquired['observation_sha256'],acquired['model_sha256'])
    if digest(cache)!=expected_cache:
        raise ValueError('prior actor-credit cache differs')
    manifest = json.loads((folder/'render-manifest.json').read_bytes())
    frames = [r for role in ROLES for r in sorted((r for r in manifest['images'] if r['role']==role),
                                                 key=lambda r:r['source_frame'])]
    with np.load(path,allow_pickle=False) as f:
        binding=json.loads(str(f['binding'].item()))
    data = read_cache(path,binding,frames)
    truth = {(r['actor_id'],r['role'],r['source_frame']):r['path'] for r in manifest['actor_masks']}
    best = {}
    for k,frame in enumerate(frames):
        for j in range(data['offsets'][k],data['offsets'][k+1]):
            actor,share=credit['credits'][j]
            if actor is None or share<.5: continue
            key=(actor,frame['role'],frame['source_frame'])
            rank=(share,float(data['confidence'][j]))
            if key not in best or rank>best[key][0]: best[key]=(rank,j)
    histories = []
    for (role,start,end),actor,_ in records:
        camera=spec['cameras'][ROLES[role]]
        found={k[2] for k in best if k[:2]==(actor,ROLES[role])}
        # Match prior ideal-run exclusive bounds before using richer observations.
        exclusive={t for t in found if (actor,ROLES[1-role],t) not in best}
        if start not in exclusive or end not in exclusive:
            raise ValueError('prior run bounds differ')
        hist={m:[] for m in ('predicted','owned')}
        for t in sorted(found):
            if not start<=t<=end or (t-start>=WINDOW and end-t>=WINDOW): continue
            key=(actor,ROLES[role],t)
            masks={'predicted':unpack(data['masks'][best[key][1]],tuple(data['shape'])),
                   'owned':cv2.imread(str(folder/truth[key]),cv2.IMREAD_GRAYSCALE)>0}
            for name,mask in masks.items():
                obs=observation(mask,camera,t)
                if obs is not None: hist[name].append(obs)
        histories.append(hist)
    return histories


def score_events(records,links,events):
    predicted=[('entry' if records[j][0][0]==0 else 'exit',125*(records[i][0][2]+records[j][0][1])/2)
               for i,j in links]
    tp=sum(compact_control.match([e['timestamp_ms'] for e in events if e['direction']==d],
           [t for k,t in predicted if k==d],-500,500) for d in ('entry','exit'))
    return dict(tp=tp,fp=len(predicted)-tp,fn=len(events)-tp)


def evaluate(scene,histories,doorway,events):
    records=scene['records']; oracle={tuple(e) for e in scene['oracle']}
    result={}
    for mode in ('predicted',):
        for unclipped in (False,):
            rows=[]; costs={}
            for i,j in scene['candidates']:
                end=records[i][0][2]*.125; start=records[j][0][1]*.125
                left=[r for r in histories[i][mode] if r[0]>end-WINDOW*.125]
                right=[r for r in histories[j][mode] if r[0]<start+WINDOW*.125]
                fit=fit_path(left,right,doorway,unclipped)
                rows.append(dict(edge=[i,j],fit=fit))
                if fit is not None: costs[i,j]=fit['rms_m']
            selected=assign(len(records),costs)
            result[f'{mode}_{"unclipped" if unclipped else "all"}']=dict(
                rows=rows,selected=sorted(selected),oracle_available=len(oracle&costs.keys()),
                correct=len(oracle&selected),wrong=len(selected-oracle),missing=len(oracle-selected),
                **score_events(records,selected,events))
    return result


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    freeze=json.loads(FREEZE.read_bytes())
    if digest(Path(__file__))!=freeze['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,h in freeze['bindings']['files'].items():
        if digest(Path(path))!=h: raise ValueError(f'input drift: {path}')
    c=json.loads(compare.FREEZE.read_bytes())['bindings']
    af=acquire.read_bound(acquire.FREEZE,c['acquisition_freeze_sha256'])
    r=acquire.read_bound(acquire.RECEIPT,af['bindings']['plan_receipt_sha256'])
    plan=acquire.read_bound(Path(r['plan_path']),r['plan_sha256'])
    acquisition=acquire.read_bound(compare.ACQUISITION,c['acquisition_sha256'])
    acquired=compare.index_acquisition(plan,r,acquisition)
    old_receipt=json.loads(Path(freeze['prior_result_receipt']).read_bytes())
    prior=acquire.read_bound(Path(old_receipt['result_path']),old_receipt['result_sha256'])
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    scene,_=reference_classroom(); doorway=(scene.doorway_min_x,scene.doorway_max_x)
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    excluded={tuple(k) for k in freeze['excluded_cases']}
    cases={tuple(k) for k in freeze['cases']}
    if cases&excluded or cases|excluded!=set(rows) or len(cases)!=99:
        raise ValueError('remainder membership differs')
    for key in freeze['cases']:
        key=tuple(key); s=next(s for s in prior['scenes'] if (s['group'],s['arm'])==key)
        checkpoint=OUT/('-'.join(key)+'.json')
        binding=dict(freeze_sha256=digest(FREEZE),key=list(key))
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['binding']!=binding: raise ValueError('checkpoint binding differs')
        else:
            hist=load_histories(rows[key],acquired[key],prior['cache_hashes']['/'.join(key)],s['records'])
            saved=dict(binding=binding,oracle=s['oracle'],history=hist,results=evaluate(s,hist,doorway,rows[key]['events']),
                       baseline=s['score']['assignment'],oracle_score=s['score']['oracle'])
            acquire.publish(checkpoint,saved)
        results.append(saved)
        print(key,{k:{x:v[x] for x in ('correct','wrong','missing','oracle_available')} for k,v in saved['results'].items()},flush=True)
    summary={k:{x:sum(s['results'][k][x] for s in results) for x in ('correct','wrong','missing','oracle_available','tp','fp','fn')} for k in results[0]['results']}
    baseline={x:sum(s['baseline'][x] for s in results) for x in ('tp','fp','fn','correct_links','wrong_links','missing_oracle_links')}
    summary['predicted_all']['exact_scenes']=sum(s['results']['predicted_all']['fp']==s['results']['predicted_all']['fn']==0 for s in results)
    summary['predicted_all']['standalone_negative_fp']=sum(s['results']['predicted_all']['fp'] for s in results if s['binding']['key'][1]=='negative')
    baseline['exact_scenes']=sum(s['baseline']['fp']==s['baseline']['fn']==0 for s in results)
    baseline['standalone_negative_fp']=sum(s['baseline']['fp'] for s in results if s['binding']['key'][1]=='negative')
    s=summary['predicted_all']
    passed=(s['correct']>=baseline['correct_links'] and s['wrong']<=baseline['wrong_links'] and s['missing']<=baseline['missing_oracle_links'] and s['tp']>=baseline['tp'] and s['fp']<=baseline['fp'] and s['fn']<=baseline['fn'] and s['exact_scenes']>=baseline['exact_scenes'] and s['standalone_negative_fp']<=baseline['standalone_negative_fp'])
    acquire.publish(RESULT,dict(decision='remainder_gate_passed' if passed else 'remainder_gate_failed',summary=summary,baseline=baseline,doorway=doorway,cases=results,bindings=freeze['bindings']))
    print(summary,flush=True)


if __name__=='__main__': main()
