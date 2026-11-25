"""Anonymous mask transport: compare fine silhouettes and pixel motion.

Motion uses only adjacent same-camera grayscale frames, not appearance
descriptors or cross-camera matching. Actor credit is audit-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_observations, mask_state_rows, verified_mask_scene
from pipeline.passage.experiment.transfer_feasibility import local_context_audit, local_pair_evidence


def silhouette(mask):
    ys,xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('empty observed mask')
    crop = mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    return cv2.resize(crop.astype(np.float32),(64,64),interpolation=cv2.INTER_AREA)


def silhouette_similarity(a,b):
    """Soft IoU of fine box-aligned occupancy, not absolute image position."""
    return float(np.minimum(a,b).sum()/max(float(np.maximum(a,b).sum()),1e-8))


def clip_edges(mask):
    return [bool(v.any()) for v in (mask[0],mask[-1],mask[:,0],mask[:,-1])]


def transport_points(mask, forward, backward):
    """Map visible pixels and mark those with cycle-consistent motion.

    Fractions later use the original visible pixel count: leaving the image
    or lacking reliable motion does not become affirmative evidence.
    """
    y,x = np.nonzero(mask)
    h,w = mask.shape
    uv = forward[y,x]
    u,v = x.astype(np.float32)+uv[:,0],y.astype(np.float32)+uv[:,1]
    inside = (u>=0)&(u<=w-1)&(v>=0)&(v<=h-1)
    # remap destination samples in a single row; chunk to stay below OpenCV's
    # signed-short remap dimension limit even for a nearly full-frame mask.
    reverse = np.empty_like(uv)
    for start in range(0,len(x),16000):
        sl = slice(start,start+16000)
        reverse[sl] = cv2.remap(backward,u[sl][None,:],v[sl][None,:],cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)[0]
    residual = np.linalg.norm(uv+reverse,axis=1)
    valid = inside & (residual<=1.5+0.05*np.linalg.norm(uv,axis=1))
    return np.rint(v[valid]).astype(np.intp),np.rint(u[valid]).astype(np.intp),len(x),int(inside.sum())


def membership(points, target):
    y,x,total,inside = points
    hits = int(target[y,x].sum())
    return dict(hit=hits/total,cycle_support=len(x)/total,in_bounds=inside/total,
                conditional_hit=hits/len(x) if len(x) else None)


def transport_similarity(a,b):
    """Require motion-supported visible correspondence in both directions."""
    return 2*a['hit']*b['hit']/max(a['hit']+b['hit'],1e-8)


class SceneMotion:
    def __init__(self, folder, data, scene):
        self.folder,self.data,self.scene = folder,data,scene
        self.shape = tuple(data['shape'])
        self.frame = np.repeat(np.arange(len(data['rows'])),np.diff(data['offsets']))
        if len(self.frame)!=len(scene.area):
            raise ValueError('observation index coverage differs')
        self.masks,self.shapes,self.points,self.flows,self.gray = {},{},{},{},{}
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def mask(self,i):
        if i not in self.masks:
            m = mask_observations.unpack(self.data['masks'][i],self.shape)
            if int(m.sum())!=int(self.scene.area[i]):
                raise ValueError('cached mask area differs')
            self.masks[i]=m
            self.shapes[i]=silhouette(m)
        return self.masks[i]

    def image(self,k):
        if k not in self.gray:
            image=cv2.imread(str(self.folder/self.data['rows'][k]['path']),cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape!=self.shape:
                raise ValueError('invalid source image')
            self.gray[k]=image
        return self.gray[k]

    def motion(self,i,j):
        if (i,j) not in self.flows:
            self.flows[i,j]=self.dis.calc(self.image(i),self.image(j),None)
        return self.flows[i,j]

    def mapped(self,i,k):
        if (i,k) not in self.points:
            f=int(self.frame[i])
            self.points[i,k]=transport_points(self.mask(i),self.motion(f,k),self.motion(k,f))
        return self.points[i,k]

    def features(self,r):
        i,j,g=self.scene.pairs[r].tolist()
        f,k=int(self.frame[i]),int(self.frame[j]); a,b=self.data['rows'][f],self.data['rows'][k]
        if a['role']!=b['role'] or b['source_frame']-a['source_frame']!=g or g not in (1,2):
            raise ValueError('cached pair frame alignment differs')
        ma,mb=self.mask(i),self.mask(j)
        for m,feat in [(ma,self.scene.features[r,:18]),(mb,self.scene.features[r,18:36])]:
            if not np.array_equal(mask_state_rows.mask_feature(m).numpy(),feat):
                raise ValueError('cached mask geometry differs')
        fw=membership(self.mapped(i,k),mb); bw=membership(self.mapped(j,f),ma)
        return dict(silhouette=silhouette_similarity(self.shapes[i],self.shapes[j]),
                    transport=transport_similarity(fw,bw),forward=fw,backward=bw,
                    source_clip=clip_edges(ma),target_clip=clip_edges(mb))


def rank(wrong,correct,metric):
    d=correct[metric]-wrong[metric]
    return 'correct' if d>1e-8 else 'wrong' if d < -1e-8 else 'tie'


def audit_scene(scene, motion, errors, held):
    values={}
    def measure(edge):
        r=scene.by_edge[tuple(edge)]
        if r not in values:
            values[r]=motion.features(r)
        return values[r]
    rows=[]
    for e in errors:
        w=measure(e['edge']); alternatives=[]
        for a in e['alternatives']:
            c=measure(a['edge'])
            alternatives.append(dict(edge=a['edge'],features=c,prior=a['comparison'],
                                     comparison={m:rank(w,c,m) for m in ('silhouette','transport')}))
        control=None
        if e['control'] is not None:
            c=measure(e['control']['edge'])
            control=dict(edge=e['control']['edge'],features=c,comparison={m:rank(w,c,m) for m in ('silhouette','transport')})
        rows.append(dict(edge=e['edge'],features=w,alternatives=alternatives,control=control))
    rejected=[]
    if held is not None:
        path=Path(held['logits_path'])
        local_pair_evidence.bound_bytes(path,held['logits_sha256'])
        with np.load(path,allow_pickle=False) as z:
            temporal=scene.pairs[:,2]>0
            if not np.array_equal(z['pairs'],scene.pairs[temporal]):
                raise ValueError('held temporal pair alignment differs')
            logits=dict(zip(map(tuple,z['pairs'][:,:2].tolist()),map(float,z['pair']),strict=True))
        exact=local_context_audit.exact_retained(scene)
        for group in exact:
            for i,j in zip(group,group[1:]):
                if logits[i,j]>=0:
                    continue
                r=scene.by_edge[i,j]; c=measure((i,j)); competitors=[]
                for k in scene.neighborhood(r):
                    a,b,g=scene.pairs[k].tolist()
                    if g and (a==i or b==j) and a in scene.retained and b in scene.retained and scene.labels[k]!=1 and logits[a,b]>=0:
                        w=measure((a,b))
                        competitors.append(dict(edge=[a,b],logit=logits[a,b],features=w,comparison={m:rank(w,c,m) for m in ('silhouette','transport')}))
                rejected.append(dict(edge=[i,j],logit=logits[i,j],features=c,competitors=competitors))
    return dict(key=scene.key,errors=rows,rejected_exact_links=rejected,measured_pairs=len(values),directed_flows=len(motion.flows))


def summary(cases):
    result={}
    for scope in ('focus','counterflow','all'):
        cs=[c for c in cases if scope=='all' or (c['key'][1]=='counterflow')==(scope=='counterflow')]
        rows=[r for c in cs for r in c['errors']]; alternatives=[r for r in rows if r['alternatives']]
        rejected=[r for c in cs for r in c['rejected_exact_links']]
        s=dict(scenes=len(cs),errors=len(rows),alternatives=len(alternatives),matched_controls=sum(r['control'] is not None for r in rows),
               raw_context_nonwins=sum(not any(a['prior']['raw_residual']=='correct' for a in r['alternatives']) for r in alternatives),
               rejected_exact_links=len(rejected),rejected_with_positive_wrong_competitor=sum(bool(r['competitors']) for r in rejected),
               measured_pairs=sum(c['measured_pairs'] for c in cs),directed_flows=sum(c['directed_flows'] for c in cs))
        for m in ('silhouette','transport'):
            def wins(r): return any(a['comparison'][m]=='correct' for a in r['alternatives'])
            s[m]=dict(alternative_wins=sum(wins(r) for r in alternatives),
                      all_alternatives_win=sum(all(a['comparison'][m]=='correct' for a in r['alternatives']) for r in alternatives),
                      raw_context_nonwins_recovered=sum(wins(r) and not any(a['prior']['raw_residual']=='correct' for a in r['alternatives']) for r in alternatives),
                      matched=dict(Counter(r['control']['comparison'][m] for r in rows if r['control'] is not None)),
                      rejected_beats_all_positive_wrong=sum(bool(r['competitors']) and all(a['comparison'][m]=='correct' for a in r['competitors']) for r in rejected))
        result[scope]=s
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--freeze',type=Path,required=True); args=p.parse_args()
    f=json.loads(args.freeze.read_bytes()); bound=local_pair_evidence.bound_bytes
    bound(Path(__file__),f['bindings']['helper_sha256'])
    for path,sha in f['bindings']['files'].items(): bound(Path(path),sha)
    def load(key): return json.loads(bound(Path(f[key]),f['bindings']['files'][f[key]]))
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acquisition={(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    errors={tuple(c['key']):c['errors'] for c in load('context_result')['cases']}
    held={tuple(c['key']):c for c in load('held_result')['cases']}
    if len(plan)!=104 or set(plan)!=set(acquisition) or set(plan)!=set(errors) or len(held)!=26 or not set(held)<=set(plan):
        raise ValueError('source scope differs')
    producer=load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    cv2.setNumThreads(1)
    cases=[]
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if not errors[key] and key not in held: continue
        row=plan[key]; a=acquisition[key]
        spec=json.loads(bound(Path(row['spec_path']),row['spec_sha256']))
        folder=Path(spec['output_dir'])
        data=verified_mask_scene.observations(folder,a['source']['source_sha256'],Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer)
        motion=SceneMotion(folder,data,scene)
        cases.append(audit_scene(scene,motion,errors[key],held.get(key)))
        if len(cases)%8==0: print('audited',len(cases),flush=True)
    s=summary(cases)
    if s['all']['errors']!=73 or s['focus']['alternatives']!=37 or s['counterflow']['alternatives']!=17 or s['focus']['raw_context_nonwins']!=9:
        raise ValueError('frozen error census differs')
    gate={m:(s['focus'][m]['alternative_wins']>=30 and s['counterflow'][m]['alternative_wins']>=13 and s['focus'][m]['raw_context_nonwins_recovered']>=5 and s['focus'][m]['matched'].get('correct',0)>=35) for m in ('silhouette','transport')}
    payload=dict(freeze_sha256=hashlib.sha256(args.freeze.read_bytes()).hexdigest(),bindings=f['bindings'],decision='gate_passed' if any(gate.values()) else 'gate_failed',gate=gate,summary=s,cases=cases)
    tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8',newline='\n'); tmp.replace(out)
    print(json.dumps(dict(gate=gate,summary=s),indent=2))


if __name__=='__main__': main()
