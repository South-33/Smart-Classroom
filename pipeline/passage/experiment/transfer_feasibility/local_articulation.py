"""Frozen local continuation audit of fresh production pose observations.

No appearance, face, persistent identity, fit or real footage. Synthetic
visible-actor masks are used only to audit optimistic joint availability.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.detection.prepare import detector_to_original_points, prepare_detector_frame_for_shape
from pipeline.passage.benchmark import mask_observations, mask_state_rows, verified_mask_scene
from pipeline.passage.experiment.transfer_feasibility import local_pair_evidence
from pipeline.pose.yolo_pose_frame import YoloPoseFrameRunner, match_pose_to_tracks


# Anatomical upper-body segments only. No face or anthropometric descriptor.
SEGMENTS = ((5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (6, 8), (7, 9), (8, 10))
METRICS = ('angle', 'displacement')
CONFIDENCE = .25


def visible_points(points, mask):
    points = np.asarray(points, dtype=float)
    if points.shape != (17, 3) or not np.isfinite(points).all():
        raise ValueError('invalid pose points')
    h, w = mask.shape
    x, y = points[:, :2].T
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    # Restored coordinates on the border may have been clipped by the runner.
    valid = (points[:, 2] >= CONFIDENCE) & (ix > 0) & (ix < w-1) & (iy > 0) & (iy < h-1)
    valid[~np.isin(np.arange(17), range(5, 13))] = False
    valid[valid] &= mask[iy[valid], ix[valid]]
    return valid


def segments(points, valid):
    return {k for k, (a, b) in enumerate(SEGMENTS)
            if valid[a] and valid[b] and np.linalg.norm(points[b, :2]-points[a, :2]) >= 2.}


def measure_pair(a, b, gap, height):
    """Angles and point travel per tick, on common visible segments only."""
    if a is None or b is None:
        return {}
    pa, sa = a; pb, sb = b
    result = {}
    for k in sorted(sa & sb):
        i, j = SEGMENTS[k]
        va, vb = pa[j, :2]-pa[i, :2], pb[j, :2]-pb[i, :2]
        cosine = np.clip(np.dot(va, vb)/(np.linalg.norm(va)*np.linalg.norm(vb)), -1., 1.)
        result[k] = dict(angle=float(np.arccos(cosine)/gap),
                         displacement=float(np.linalg.norm(pb[[i,j], :2]-pa[[i,j], :2], axis=1).mean()/(gap*height)))
    return result


def compare(wrong, correct):
    common = sorted(wrong.keys() & correct.keys())
    result = {}
    for metric in METRICS:
        if not common:
            result[metric] = 'unavailable'
            continue
        a, b = (np.mean([row[k][metric] for k in common]) for row in (wrong, correct))
        result[metric] = 'correct' if b < a-1e-8 else 'wrong' if a < b-1e-8 else 'tie'
    return result


def edges(case):
    for row in case['errors']:
        yield tuple(row['edge']), False
        for alt in row['alternatives']:
            yield tuple(alt['edge']), True
        if row['control'] is not None:
            yield tuple(row['control']['edge']), True
    for row in case['rejected_exact_links']:
        yield tuple(row['edge']), True
        for competitor in row['competitors']:
            yield tuple(competitor['edge']), False


def capture_scene(runner, folder, data, scene, prior, detector_shape):
    indexed = dict(edges(prior))
    for edge, true in edges(prior):
        row = scene.by_edge[edge]
        if ((scene.labels[row] == 1) != true or not scene.pairs[row, 2]
                or not set(edge) <= scene.retained or indexed[edge] != true):
            raise ValueError('audit pair scope differs')
    frame_by_mask = np.repeat(np.arange(len(data['rows'])), np.diff(data['offsets']))
    if len(frame_by_mask) != len(scene.area):
        raise ValueError('mask coverage differs')
    ids = {i for e in indexed for i in e}
    frame_ids = sorted({int(frame_by_mask[i]) for i in ids})
    manifest = json.loads((folder/'render-manifest.json').read_bytes())
    truth_rows = defaultdict(list)
    for row in manifest['actor_masks']:
        truth_rows[row['role'], row['source_frame']].append(row)
    shape = tuple(data['shape'])
    observed, oracle, details = {}, {}, {}
    frame_records = []
    for offset in range(0, len(frame_ids), 2):
        frames = frame_ids[offset:offset+2]
        images = []
        for f in frames:
            im = cv2.imread(str(folder/data['rows'][f]['path']))
            if im is None or im.shape[:2] != shape:
                raise ValueError('invalid source frame')
            images.append(prepare_detector_frame_for_shape(im, detector_shape))
        detections, *_ = runner.infer_frames(images)
        for f, detections in zip(frames, detections, strict=True):
            frame = data['rows'][f]
            lo, hi = map(int, data['offsets'][f:f+2])
            boxes = {i: tuple(map(float, data['boxes'][i])) for i in range(lo, hi) if i in scene.retained}
            matched = match_pose_to_tracks(detections, boxes, detector_shape=detector_shape, original_shape=shape)
            candidates = detector_to_original_points(detections.keypoints, detector_shape, shape)
            truth = {}
            for r in truth_rows[frame['role'], frame['source_frame']]:
                mask = cv2.imread(str(folder/r['path']), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != shape:
                    raise ValueError('invalid truth mask')
                truth[r['actor_id']] = mask > 0
            if not truth:
                raise ValueError('missing truth masks')
            frame_records.append(dict(frame=f, role=frame['role'], source_frame=frame['source_frame'],
                                      candidates=len(candidates), retained_masks=len(boxes), matched=len(matched)))
            for i in sorted(ids.intersection(boxes)):
                mask = mask_observations.unpack(data['masks'][i], shape)
                if int(mask.sum()) != scene.area[i]:
                    raise ValueError('mask area differs')
                # Verify the exact pair cache endpoint geometry independently.
                feat = mask_state_rows.mask_feature(mask).numpy()
                for edge in indexed:
                    if i in edge:
                        start = 0 if i == edge[0] else 18
                        if not np.array_equal(feat, scene.features[scene.by_edge[edge], start:start+18]):
                            raise ValueError('pair geometry differs')
                share, owner = max((int((mask & m).sum())/int(mask.sum()), a) for a, m in truth.items())
                if share < .5:
                    owner = None
                available = set()
                if owner is not None:
                    for points in candidates:
                        available |= segments(points, visible_points(points, truth[owner]))
                oracle[i] = available
                observed[i] = None
                confirmed = set()
                if i in matched:
                    points = np.asarray(matched[i], dtype=float)
                    supported = segments(points, visible_points(points, mask))
                    observed[i] = (points, supported)
                    if owner is not None:
                        confirmed = supported & segments(points, visible_points(points, truth[owner]))
                details[i] = dict(matched=i in matched, owner=owner, share=share, oracle_segments=sorted(available),
                                  observed_segments=sorted(observed[i][1]) if observed[i] is not None else [],
                                  confirmed_segments=sorted(confirmed),
                                  upper_body_points=observed[i][0][5:13].tolist() if observed[i] is not None else None)
    if set(observed) != ids:
        raise ValueError('endpoint coverage differs')
    values = {}
    for (i, j), true in indexed.items():
        f, k = frame_by_mask[[i, j]]
        a, b = data['rows'][f], data['rows'][k]
        gap = int(scene.pairs[scene.by_edge[i,j], 2])
        if a['role'] != b['role'] or b['source_frame']-a['source_frame'] != gap:
            raise ValueError('pair frame alignment differs')
        if true and (details[i]['owner'] is None or details[i]['owner'] != details[j]['owner']):
            raise ValueError('true pair credit differs')
        height = max(1., *(float(data['boxes'][q,3]-data['boxes'][q,1]) for q in (i,j)))
        values[i,j] = dict(measurement=measure_pair(observed[i], observed[j], gap, height),
                           oracle_segments=sorted(oracle[i] & oracle[j]),
                           confirmed_segments=sorted(set(details[i]['confirmed_segments']) & set(details[j]['confirmed_segments'])))
    def value(row):
        return values[tuple(row['edge'])]
    def rank(wrong, correct):
        return compare(value(wrong)['measurement'], value(correct)['measurement'])
    errors = [dict(edge=r['edge'], evidence=value(r), alternatives=[dict(edge=a['edge'], evidence=value(a),
              prior=a['prior'], comparison=rank(r,a)) for a in r['alternatives']],
              control=None if r['control'] is None else dict(edge=r['control']['edge'],
              evidence=value(r['control']), comparison=rank(r,r['control']))) for r in prior['errors']]
    rejected = [dict(edge=r['edge'], evidence=value(r), competitors=[dict(edge=a['edge'],
                evidence=value(a), comparison=rank(a,r)) for a in r['competitors']]) for r in prior['rejected_exact_links']]
    return dict(key=scene.key, errors=errors, rejected_exact_links=rejected, frames=frame_records,
                endpoints=details, measured_pairs=len(values))


def summarize(cases):
    summary = {}
    for scope in ('focus', 'counterflow', 'all'):
        selected = [c for c in cases if scope == 'all' or (c['key'][1]=='counterflow') == (scope=='counterflow')]
        errors = [e for c in selected for e in c['errors']]
        alt = [e for e in errors if e['alternatives']]
        controls = [e['control'] for e in errors if e['control'] is not None]
        rejected = [r for c in selected for r in c['rejected_exact_links']]
        nonwins = [e for e in alt if not any(a['prior']['raw_residual']=='correct' for a in e['alternatives'])]
        result = dict(scenes=len(selected), errors=len(errors), alternatives=len(alt), matched_controls=len(controls),
                      raw_context_nonwins=len(nonwins), rejected_exact_links=len(rejected),
                      rejected_with_positive_wrong_competitor=sum(bool(r['competitors']) for r in rejected),
                      measured_pairs=sum(c['measured_pairs'] for c in selected),
                      inferred_frames=sum(len(c['frames']) for c in selected))
        for availability in ('oracle_segments','confirmed_segments','measurement'):
            result[availability] = dict(alternative_bearing_errors=sum(any(a['evidence'][availability] for a in e['alternatives']) for e in alt),
                                        context_nonwins=sum(any(a['evidence'][availability] for a in e['alternatives']) for e in nonwins),
                                        controls=sum(bool(c['evidence'][availability]) for c in controls),
                                        rejected_links=sum(bool(r['evidence'][availability]) for r in rejected))
        for metric in METRICS:
            wins = lambda e: any(a['comparison'][metric]=='correct' for a in e['alternatives'])
            result[metric] = dict(alternative_wins=sum(wins(e) for e in alt),
                                  raw_context_nonwins_recovered=sum(wins(e) for e in nonwins),
                                  matched=dict(Counter(c['comparison'][metric] for c in controls)),
                                  rejected_beats_all_positive_wrong=sum(bool(r['competitors']) and all(a['comparison'][metric]=='correct' for a in r['competitors']) for r in rejected))
        summary[scope] = result
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    args = parser.parse_args()
    f = json.loads(args.freeze.read_bytes()); bound = local_pair_evidence.bound_bytes
    for path, sha in f['bindings']['files'].items():
        bound(Path(path), sha)
    def load(k):
        return json.loads(bound(Path(f[k]), f['bindings']['files'][f[k]]))
    plan = {(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acquisition = {(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    prior = {tuple(r['key']):r for r in load('transport_result')['cases']}
    if len(plan)!=104 or set(plan)!=set(acquisition) or len(prior)!=66 or not set(prior)<=set(plan):
        raise ValueError('frozen source scope differs')
    producer = load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    config = load('production_config')['model']
    width, height = config['topdown_pose_input']
    model = Path(f['model'])
    if model.resolve() != (Path(f['production_config']).parent/config['topdown_pose_model']).resolve():
        raise ValueError('pose source differs from production config')
    cv2.setNumThreads(1)
    runner = YoloPoseFrameRunner(model, input_size=(width,height))
    output = Path(f['result_path']); output.parent.mkdir(parents=True,exist_ok=True)
    checkpoints = output.parent/'scenes'; checkpoints.mkdir(exist_ok=True)
    freeze_sha = hashlib.sha256(args.freeze.read_bytes()).hexdigest()
    cases = []
    checkpoint_hashes = {}
    try:
        for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
            key = scene.key
            if key not in prior:
                continue
            row, a = plan[key], acquisition[key]
            spec = json.loads(bound(Path(row['spec_path']), row['spec_sha256']))
            folder = Path(spec['output_dir'])
            data = verified_mask_scene.observations(folder,a['source']['source_sha256'],Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer)
            checkpoint = checkpoints/('-'.join(key)+'.json')
            binding = dict(freeze_sha256=freeze_sha, source_sha256=a['source']['source_sha256'],
                           observation_sha256=a['observation_sha256'])
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_bytes())
                if saved['binding'] != binding or tuple(saved['case']['key']) != key:
                    raise ValueError('checkpoint binding differs')
            else:
                saved = dict(binding=binding,case=capture_scene(runner,folder,data,scene,prior[key],(height,width)))
                temp = checkpoint.with_suffix('.tmp')
                temp.write_text(json.dumps(saved,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
                temp.replace(checkpoint)
            cases.append(saved['case'])
            checkpoint_hashes[checkpoint.as_posix()] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if len(cases)%8 == 0:
                print('audited',len(cases),flush=True)
    finally:
        runner.close()
    s = summarize(cases)
    if (s['all']['scenes'],s['all']['errors'],s['focus']['alternatives'],s['counterflow']['alternatives'],s['focus']['raw_context_nonwins'],s['all']['measured_pairs']) != (66,73,37,17,9,275):
        raise ValueError('frozen error census differs')
    support_gate = (s['focus']['confirmed_segments']['alternative_bearing_errors']>=30
                    and s['counterflow']['confirmed_segments']['alternative_bearing_errors']>=13
                    and s['focus']['confirmed_segments']['context_nonwins']>=5
                    and s['focus']['confirmed_segments']['controls']>=35)
    gate = {m: (support_gate and s['focus'][m]['alternative_wins']>=30 and s['counterflow'][m]['alternative_wins']>=13
                and s['focus'][m]['raw_context_nonwins_recovered']>=5 and s['focus'][m]['matched'].get('correct',0)>=35) for m in METRICS}
    payload = dict(freeze_sha256=freeze_sha, bindings=f['bindings'], checkpoint_hashes=checkpoint_hashes,
                   decision='gate_passed' if any(gate.values()) else 'gate_failed',gate=gate,support_gate=support_gate,summary=s,cases=cases)
    encoded = json.dumps(payload,indent=2,allow_nan=False)+'\n'
    with output.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(encoded)
    print(json.dumps(dict(gate=gate,support_gate=support_gate,summary=s),indent=2))


if __name__ == '__main__':
    main()
