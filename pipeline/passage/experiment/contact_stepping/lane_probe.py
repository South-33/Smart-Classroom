"""Bound cache-only lane feasibility screen."""
import json
from pathlib import Path
import subprocess

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/lane-spacing-v1'
FREEZE=P/'benchmark/receipts/contact-lane-spacing-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def main():
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']; assert not RESULT.exists() and h(Path(__file__))==b['helper_sha256']
    for p,d in b['files'].items(): assert h(Path(p))==d,p
    raw=OUT/'query.json'
    with (OUT/'blender.log').open('xb') as log:
        subprocess.run([str(discover_blender()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(__file__).with_name('lane_spacing.py')),'--','--freeze',str(FREEZE),'--output',str(raw)],stdout=log,stderr=subprocess.STDOUT,check=True)
    r=json.loads(raw.read_bytes()); assert r['baseline']['actor_overlap_ticks']==[dict(tick=25,pairs=116),dict(tick=37,pairs=161)]
    assert r['baseline']['ticks']==r['shifted']['ticks']==89
    accepted=not r['shifted']['actor_overlap_ticks'] and not r['shifted']['scenery_overlap_rows']
    publish(RESULT,dict(bindings=b,query_sha256=h(raw),results=r,decision='lane_shift_feasible_in_cached_screen' if accepted else 'reject_lane_shift_in_cached_screen'))
    for k,v in r.items(): print(k,'actor',v['actor_overlap_ticks'],'scenery rows',len(v['scenery_overlap_rows']),flush=True)


if __name__=='__main__': main()
