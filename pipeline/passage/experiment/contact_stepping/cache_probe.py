"""One-scene workflow trial: bind exact replay, then compare cache-only queries."""
import json
from pathlib import Path
import subprocess
import time

from pipeline.passage.experiment.contact_stepping.joint_probe import evaluate
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/surface-cache-v1'
FREEZE=P/'benchmark/receipts/surface-cache-workflow-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def main():
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']
    assert not RESULT.exists() and h(Path(__file__))==b['helper_sha256']
    for path,digest in b['files'].items(): assert h(Path(path))==digest,path
    c=f['case']; spec=read_bound(Path(c['spec_path']),c['spec_sha256']); old=read_bound(Path(f['prior_result_path']),f['prior_result_sha256'])
    base=[str(discover_blender()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(__file__).with_name('surface_cache.py')),'--']
    def run(label,args):
        start=time.perf_counter()
        with (OUT/f'{label}.log').open('xb') as log: subprocess.run(base+args,stdout=log,stderr=subprocess.STDOUT,check=True)
        return time.perf_counter()-start
    cache=OUT/'geometry'; capture=run('capture',['capture','--spec',c['spec_path'],'--output',str(cache)])
    result=evaluate(cache,c,spec); previous=old['cases'][c['name']]
    # Render manifests include execution timing; compare the actual geometry
    # outcome and all bound contact/boundary evidence, not wall-clock bytes.
    assert {k:v for k,v in result.items() if k!='manifest_sha256'}=={k:v for k,v in previous.items() if k!='manifest_sha256'}, 'frozen geometry outcome differs'
    boundary=cache/'boundaries.json'; assert h(boundary)==previous['boundary_sha256']
    timings=[]; reports=[]
    for i in range(2):
        output=OUT/f'query-{i+1}.json'; timings.append(run(f'query-{i+1}',['query','--cache',str(cache),'--boundaries',str(boundary),'--output',str(output)])); reports.append(json.loads(output.read_bytes()))
    assert {k:v for k,v in reports[0].items() if k!='query_seconds'}=={k:v for k,v in reports[1].items() if k!='query_seconds'}
    assert [(r['tick'],r['pairs']) for r in reports[0]['overlaps']]==[(r['tick'],r['pairs']) for r in previous['surface_overlap_ticks']]
    files={p.name:dict(sha256=h(p),bytes=p.stat().st_size) for p in cache.glob('surface-*.npz')}; assert len(files)==2
    result=dict(bindings=b,decision='accept_surface_cache_workflow' if max(timings)<capture*.5 else 'retain_attribution_without_speed_claim',capture_seconds=capture,query_wall_seconds=timings,query_compute_seconds=[r['query_seconds'] for r in reports],cache_files=files,geometry_result_exact=True,boundary_sha256=h(boundary),queries=[dict(path=(OUT/f'query-{i+1}.json').as_posix(),sha256=h(OUT/f'query-{i+1}.json')) for i in range(2)],diagnostics=reports[0])
    publish(RESULT,result); print(json.dumps({k:v for k,v in result.items() if k!='bindings'},indent=2),flush=True)


if __name__=='__main__': main()
