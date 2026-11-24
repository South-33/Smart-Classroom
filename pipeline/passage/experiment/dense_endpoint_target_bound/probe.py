"""Representability audit for track-free camera-local endpoint mass."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from pipeline.passage.benchmark.endpoint_fragment_inputs import read_bound_json, frozen_observations
from pipeline.passage.benchmark.mask_state_rows import observation_rows
from pipeline.passage.training.source_binding import sha256_file

P=Path("pipeline/passage")
B=P/"benchmark/receipts"
OUT=P/"experiment/dense_endpoint_target_bound/output/v1.json"

def match(src,dst):
    owner={}
    def assign(i,seen):
        for j in sorted(range(len(dst)),key=lambda j:(abs(dst[j]-src[i]),dst[j])):
            if j in seen or not -300<=dst[j]-src[i]<=3000:continue
            seen.add(j)
            if j not in owner or assign(owner[j],seen):
                owner[j]=i;return True
        return False
    for i in range(len(src)):assign(i,set())
    return len(owner)

def count(ends):
    return {d:match(ends[(src,1)],ends[(dst,2)])
            for d,src,dst in (("entry","outside","inside"),("exit","inside","outside"))}

def main():
    ref=B/"mask-endpoint-ownership-bound-v1-result-20261125.json"
    broad=B/"broad-single-mask-state-bound-v1-result-20261125.json"
    receipt=json.loads(ref.read_text())
    prior=json.loads(broad.read_text())
    evidence=read_bound_json(Path(receipt["result_path"]),receipt["result_sha256"])
    source=subprocess.check_output(["git","show","801a7fd658f71c420e17399bb584884c918ad4b6:pipeline/passage/benchmark/receipts/temporal-peer-curriculum-v3-source-20261111.json"])
    assert hashlib.sha256(source).hexdigest()==prior["curriculum_source_sha256"]
    truth={a["scene"]:a["truth_events"] for g in json.loads(source)["groups"] for a in g["arms"].values()}
    cache={sha256_file(f):f for f in (P/"benchmark/output/mask-observations").glob("*.npz")}
    results=[]
    for s in evidence["rows"]:
        scene=s["scene"]
        h=prior["cache_sha256"][scene]
        ph=receipt["partition_sha256"][scene]
        assert ph==s["partition_sha256"]
        data,groups=frozen_observations(cache[h],h,Path(s["partition_path"]),ph)
        rows=observation_rows(data)
        assert groups==s["arms"]["runtime"]["groups"]
        credits=s["credits"]
        assert len(credits)==len(rows)
        by=defaultdict(list)
        for i,(actor,share) in enumerate(credits):
            if actor is not None and share>=.5:
                by[(rows[i]["role"],actor,rows[i]["timestamp_ms"])].append(i)
        targets=np.zeros((len(rows),2),dtype=np.float64)
        ends=defaultdict(list)
        naive=defaultdict(list)
        target_rows=[]
        lookup={}
        for items in s["arms"]["oracle_split"]["owner_targets"].values():
            assert len(items)==1
            (role,actor),label,index=items[0]
            assert label in (1,2)
            time=rows[index]["timestamp_ms"]
            indices=by[(role,actor,time)]
            assert index in indices
            assert (role,actor) not in lookup
            lookup[(role,actor)]=(label,time)
            # Preserve all mask rows; each credited duplicate shares unit mass.
            for i in indices:
                assert not targets[i].any()
                targets[i,label-1]=1/len(indices)
            ends[(role,label)].append(time)
            naive[(role,label)].extend([time]*len(indices))
            target_rows.append(dict(role=role,actor=actor,label=label,time=time,owner_index=index,indices=indices))
        expected=set()
        physical=[]
        for ev in truth[scene]:
            src,dst=("outside","inside") if ev["direction"]=="entry" else ("inside","outside")
            actor=ev["actor_id"]
            a,t0=lookup[(src,actor)]
            b,t1=lookup[(dst,actor)]
            assert (a,b)==(1,2)
            expected.update(((src,actor),(dst,actor)))
            physical.append(dict(direction=ev["direction"],actor=actor,truth_ms=ev["timestamp_ms"],
                                 source_ms=t0,destination_ms=t1,source_offset_ms=t0-ev["timestamp_ms"],
                                 destination_offset_ms=t1-ev["timestamp_ms"],gap_ms=t1-t0,
                                 midpoint_offset_ms=(t0+t1)/2-ev["timestamp_ms"]))
        assert expected==set(lookup)
        mass=defaultdict(float)
        for row,y in zip(rows,targets,strict=True):
            for k,v in enumerate(y):
                if v:mass[(row["role"],k+1,row["timestamp_ms"])]+=v
        decoded=defaultdict(list)
        binary=defaultdict(list)
        for (role,label,time),v in mass.items():
            n=round(v)
            assert abs(v-n)<1e-8 and n>0
            decoded[(role,label)].extend([time]*n)
            binary[(role,label)].append(time)
        assert {k:sorted(v) for k,v in decoded.items()}=={k:sorted(v) for k,v in ends.items()}
        counts=dict(unit_mass=count(decoded),binary_timestamp=count(binary),all_duplicates_positive=count(naive))
        # Coarser count fields retain multiplicity, unlike binary eventness.
        for width in (250,500,1000):
            for collapse in (False,True):
                quant=defaultdict(list)
                for k,values in ends.items():
                    q=[(int(t//width)+.5)*width for t in values]
                    quant[k]=sorted(set(q)) if collapse else q
                counts[f"{'binary' if collapse else 'mass'}_{width}ms"]=count(quant)
        stats=dict(observations=len(rows),positive_masks=int(np.count_nonzero(targets.sum(1))),
                   endpoint_units=len(target_rows),duplicate_endpoint_masks=int(np.count_nonzero(targets.sum(1)))-len(target_rows),
                   duplicate_credited_rows=sum(len(v)-1 for v in by.values()),
                   simultaneous_same_class_units=sum(max(0,round(v)-1) for v in mass.values()),
                   actor_pair_window_misses=sum(not -300<=x["gap_ms"]<=3000 for x in physical))
        results.append(dict(scene=scene,family=s["family"],truth=s["truth"],counts=counts,stats=stats,
                            targets=target_rows,physical=physical))
    assert len(results)==96 and len({r["scene"] for r in results})==96
    def summary(rs,arm):
        return dict(exact=sum(r["counts"][arm]==r["truth"] for r in rs),
                    fp=sum(max(0,r["counts"][arm][d]-r["truth"][d]) for r in rs for d in ("entry","exit")),
                    fn=sum(max(0,r["truth"][d]-r["counts"][arm][d]) for r in rs for d in ("entry","exit")))
    report={a:summary(results,a) for a in results[0]["counts"]}
    stats=Counter()
    for r in results:stats.update(r["stats"])
    assert stats["endpoint_units"]==320 and stats["observations"]==20781
    assert report["unit_mass"]==dict(exact=96,fp=0,fn=0)
    physical=[v for r in results for v in r["physical"]]
    offsets={k:np.quantile([v[k] for v in physical],[0,.05,.5,.95,1]).tolist()
             for k in ("source_offset_ms","destination_offset_ms","gap_ms","midpoint_offset_ms")}
    result=dict(scope="96 consumed synthetic scenes; oracle target representability, not learned predictions or settled events",
                endpoint_receipt_sha256=sha256_file(ref),observation_receipt_sha256=sha256_file(broad),
                source_sha256=hashlib.sha256(source).hexdigest(),summary=report,stats=dict(stats),
                physical_offset_quantiles_ms=offsets,rows=results)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("summary","stats","physical_offset_quantiles_ms")},indent=2),flush=True)

if __name__=="__main__":
    main()
