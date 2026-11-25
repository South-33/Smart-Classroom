"""Acquire the remaining consumed synthetic detector timelines once.

Reuse the original production replay and immutable geometry/credit checks.
Each scene is an atomic checkpoint; the result is published only after the
entire preselected complement, including standalone negatives, qualifies.
"""
import argparse
import json
from pathlib import Path
import time

from pipeline.passage.benchmark.mask_observations import source_rows
from pipeline.passage.benchmark.track_audit_snapshot import audit_credit
from pipeline.passage.experiment.transfer_feasibility.detector_evidence import align_frames
from pipeline.passage.experiment.transfer_feasibility.missing_role_perception import canonical_geometry, raw_rows
from pipeline.passage.experiment.transfer_feasibility.p065_rendered_control import digest_source, publish
from pipeline.passage.experiment.transfer_feasibility.production_cohort import ProductionCohort, bound_json
from pipeline.passage.training import rendered_observation as rendered
from pipeline.passage.training.source_binding import sha256_file


def complement(scenes, prior_keys, selected):
    keys = {s.key for s in scenes}
    if not prior_keys <= keys or selected != keys-prior_keys:
        raise ValueError('acquisition complement differs')
    return tuple(s for s in scenes if s.key in selected)


def run(path):
    f = json.loads(path.read_bytes())
    digest = sha256_file(path)
    if sha256_file(Path(__file__)) != f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p, h in f['bindings']['files'].items():
        if sha256_file(Path(p)) != h:
            raise ValueError('bound file differs: '+p)
    production, *artifacts = rendered._model_paths()

    def verify_runtime():
        if digest_source() != f['runtime_source_sha256'] or [sha256_file(p) for p in artifacts] != f['artifact_sha256']:
            raise ValueError('runtime/model differs')

    verify_runtime()
    cohort = ProductionCohort(f['manifest'], f['manifest_sha256'])
    plan = {(r['group'],r['arm']):r for r in bound_json(f['plan'],f['bindings']['files'][f['plan']])['rows']
            if r['split']=='train'}
    parent = bound_json(f['parent_freeze'], f['bindings']['files'][f['parent_freeze']])
    selected = {tuple(k) for k in f['keys']}
    scenes = complement(cohort.scenes, {tuple(k) for k in parent['keys']}, selected)
    if len(scenes)!=86 or sum(not s.targets for s in scenes)!=8:
        raise ValueError('acquisition extent differs')
    cases = []
    for scene in scenes:
        start = time.perf_counter()
        source = cohort.audit(scene)
        original = scene.observations()
        binding = dict(freeze_sha256=digest,key=list(scene.key),source_sha256=source['binding']['source_sha256'],
                       tape_sha256=scene.tape_sha256)
        checkpoint = Path(f['output'])/('-'.join(scene.key)+'.json')
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_bytes())
            if saved['binding']!=binding:
                raise ValueError('checkpoint provenance differs')
        else:
            row = plan[scene.key]
            spec_path = Path(row['spec_path'])
            spec = bound_json(spec_path,row['spec_sha256'])
            folder = Path(spec['output_dir'])
            source_rows(folder,binding['source_sha256'])
            manifest = json.loads((folder/'render-manifest.json').read_bytes())
            if manifest['spec_sha256']!=row['spec_sha256'] or manifest['fps']!=8 or manifest['source_frames']!=89:
                raise ValueError('source clock differs')
            tape, stats = rendered._production_tape(output_dir=folder,manifest=manifest,production=production)
            if tape.camera_samples!=original.camera_samples or canonical_geometry(tape)!=canonical_geometry(original):
                raise ValueError('tracked geometry/continuity differs: '+str(scene.key))
            if audit_credit(tape.observations,source['boxes'])!=source['credits']:
                raise ValueError('tracked credit differs: '+str(scene.key))
            raw = raw_rows(stats)
            # Only retain the detector seam; all tracked evidence is already bound.
            compact = dict(roles={role:dict(raw_detector_timeline=stats['roles'][role]['raw_detector_timeline'])
                                  for role in ('inside','outside')})
            saved = dict(binding=binding,raw=raw,stats=compact,seconds=time.perf_counter()-start)
            publish(checkpoint,saved)
        timelines = {role:saved['stats']['roles'][role]['raw_detector_timeline'] for role in ('inside','outside')}
        align_frames(original,timelines,saved['raw'])
        cases.append(dict(**saved,checkpoint_path=checkpoint.as_posix(),checkpoint_sha256=sha256_file(checkpoint)))
        print(f'{len(cases)}/{len(scenes)} {"/".join(scene.key)} rows={len(saved["raw"])} seconds={saved["seconds"]:.2f}',flush=True)
    verify_runtime()
    summary = dict(scenes=len(cases),standalone_negatives=sum(not s.targets for s in scenes),
                   raw_rows=sum(len(c['raw']) for c in cases),ticks=178*len(cases),
                   case_seconds=sum(c['seconds'] for c in cases))
    result = dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,cases=cases,
                  decision='detector_acquisition_qualified')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',type=Path,required=True)
    run(p.parse_args().freeze)
