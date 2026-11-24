"""Regenerate the five deciding synthetic sources under the corrected renderer."""
import json
from pathlib import Path

from pipeline.passage.experiment.curved_return_qualification.probe import render_one
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound, source_digest
from pipeline.passage.experiment.one_view_arrival.probe import compare_sources
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output/corrected-v1'
FREEZE = P/'benchmark/receipts/corrected-motion-controls-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def summarize_pixels(rows):
    pixels=sum(r['pixels'] for r in rows)
    if not pixels:
        raise ValueError('empty comparison')
    return dict(rows=len(rows),changed_rows=sum(r['changed_pixels']>0 for r in rows),
        changed_pixels=sum(r['changed_pixels'] for r in rows),pixels=pixels,
        max_abs=max(r['max_abs'] for r in rows),
        mean_abs=sum(r['mean_abs']*r['pixels'] for r in rows)/pixels)


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    b=f['bindings']
    if sha256_file(Path(__file__))!=b['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in b['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    results={}
    folders={}
    manifests={}
    for row in f['cases']:
        name=row['arm']
        spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
        folder=Path(spec['output_dir'])
        if not folder.resolve().is_relative_to(OUT.resolve()):
            raise ValueError('render path is not in new output owner')
        checkpoint=Path(row['spec_path']).parent/'qualified.json'
        print('render or verify',name,flush=True)
        if checkpoint.exists():
            result=json.loads(checkpoint.read_bytes())
            if result['spec_sha256']!=row['spec_sha256']:
                raise ValueError('checkpoint spec differs')
        else:
            result=dict(**render_one(row,discover_blender()),spec_sha256=row['spec_sha256'])
            publish(checkpoint,result)
        manifest=json.loads((folder/'render-manifest.json').read_bytes())
        if manifest['spec_sha256']!=row['spec_sha256'] or any(a['animation_phase_evaluation']!='direct_action_sampled_bone_basis_on_world_frame' for a in manifest['actors']):
            raise ValueError('wrong corrected source identity')
        if source_digest(folder,manifest)!=result['source_sha256'] or sha256_file(Path(result['review_path']))!=result['review_sha256']:
            raise ValueError('checkpoint source or review drift')
        results[name]=result
        folders[name]=folder
        manifests[name]=manifest
        print(name,result['source_sha256'],result['physical'],flush=True)
    paired=('crossing','already-inside')
    rows=compare_sources([folders[n] for n in paired],[manifests[n] for n in paired])
    masks=rows['actor_masks']
    target=[r for r in masks if r['actor_id']=='first']
    summary=dict(rgb=summarize_pixels(rows['images']),all_masks=summarize_pixels(masks),
        target_masks=summarize_pixels(target),other_masks=summarize_pixels([r for r in masks if r['actor_id']!='first']),
        prejoin_rgb=summarize_pixels([r for r in rows['images'] if r['source_frame']<47]),
        postjoin_rgb=summarize_pixels([r for r in rows['images'] if r['source_frame']>=47]),
        postjoin_target_masks=summarize_pixels([r for r in target if r['source_frame']>=47]))
    publish(RESULT,dict(bindings=b,summary=summary,rendered=results,pixel_rows=rows,
        decision='await_corrected_visual_source_qualification'))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
