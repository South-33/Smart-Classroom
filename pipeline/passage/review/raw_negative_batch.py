"""Preflight or verify bounded negative truth from independent raw clip reviews.

This is a read-only receipt builder, not a reviewer or save command. The
coordinator must explicitly decide negative and deferred spans before saving.
Never open observation contents, predictions or annotated media here.
"""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path

from pipeline.passage.review import independent_video, raw_video
from pipeline.passage.review.blind_negative_batch import read, require
from pipeline.passage.training.source_binding import sha256_file


def partition(decisions, total, reported, unclear=()):
    """Every tick is either explicitly accepted or deferred, never both."""
    covered = set()
    for a, b in reported:
        require(type(a) is int and type(b) is int and 0 <= a <= b < total,
                'invalid independent range')
        covered.update(range(a, b+1))
    for a,b in unclear:
        require(type(a) is int and type(b) is int and 0 <= a <= b < total,
                'invalid independent uncertainty range')
        covered.difference_update(range(a,b+1))
    accepted, deferred = [], []
    cursor = 0
    for row in decisions:
        a, b = row['start_frame'], row['end_frame']
        require(type(a) is int and type(b) is int and a == cursor and a <= b < total,
                'decisions must partition the complete source in order')
        if row.get('truth') == 'no_crossing' and not row.get('action'):
            require(a < b and all(t in covered for t in range(a, b+1)),
                    'negative interval exceeds independently reported coverage')
            accepted.append([a, b])
        elif row.get('action') == 'defer' and not row.get('truth'):
            require(bool(row.get('reason')) and bool(row.get('notes')), 'unexplained deferral')
            deferred.append([a, b])
        else:
            raise ValueError('positive or other decision needs separate adjudication')
        cursor = b+1
    require(cursor == total and accepted, 'incomplete or empty negative decision partition')
    return accepted, deferred


def interval_evidence(intervals, accepted, clock, fps, media):
    require(len(intervals) == len(accepted), 'saved interval count differs')
    for row, (a,b) in zip(intervals, accepted, strict=True):
        timing = row['details']['review_timing']
        require(timing == dict(input_clock='source_frames', media=media,
                               source_start_frame=a, source_end_frame=b,
                               recorded_start_at=clock[a]['recorded_at'], recorded_end_at=clock[b]['recorded_at']),
                'saved source timing differs')
        require(abs(row['start_seconds']-a/fps)<=1e-6 and abs(row['end_seconds']-(b+1)/fps)<=1e-6,
                'saved media time differs')
    return source_intervals(accepted, clock, fps)


def source_intervals(accepted, clock, fps):
    """Check the recorded clock before saving or verifying a truth label."""
    times = [datetime.fromisoformat(r['recorded_at']) for r in clock]
    require(all(x.tzinfo is not None for x in times), 'source timestamps need timezone')
    result = []
    for a,b in accepted:
        gaps = [(times[i+1]-times[i]).total_seconds()*1000 for i in range(a,b)]
        require(min(gaps)>=0 and 0<max(gaps)<=500, 'accepted timestamp gap not eligible')
        result.append(dict(bounds=[a,b], canonical_media_seconds=(b-a+1)/fps,
                           endpoint_media_span_seconds=(b-a)/fps,
                           recorded_timestamp_span_seconds=(times[b]-times[a]).total_seconds(),
                           max_timestamp_gap_ms=max(gaps)))
    return result


def verify(raw_dir, review_dir, geometry_path, diagnostic, diagnostic_sha256, decisions_path, manifest_path=None):
    root = Path.cwd().resolve()
    raw_dir, review_dir = raw_dir.resolve(), review_dir.resolve()
    bindings = {}

    def bind(path, expected=None):
        path = Path(path).resolve()
        name = path.relative_to(root).as_posix()
        digest = bindings.get(name)
        if digest is None:
            digest = sha256_file(path)
            bindings[name] = digest
        require(expected is None or digest == expected, 'binding differs: '+name)
        return digest

    def canonical(path):
        require(b'\r\n' not in path.read_bytes(), 'saved JSON must use LF')
        bind(path)
        return read(path)

    source_path, clock_path = raw_dir/'source.json', raw_dir/'source-clock.json'
    source = read(source_path)
    session = source['session']; total = source['source_frames']; fps = source['source_fps']
    require(source['kind']=='passage_raw_review_preparation' and source['pixel_parity'] is True
            and type(total) is int and total>1 and math.isfinite(fps) and fps>=10,
            'raw review preparation not qualified')
    source_dir = Path(source['sources']['manifest.json']['path']).parent
    require(source_dir.name==session and raw_video._source_bindings(source_dir)==source['sources'],
            'source files differ from verified raw preparation')
    for item in source['sources'].values():
        bind(item['path'],item['sha256'])
    raw_video._check_coverage(source['clips'],total)
    bind(clock_path,source['clock_sha256']); clock=read(clock_path)
    require([r['frame'] for r in clock]==list(range(total)), 'source clock extent differs')
    cadence=source['source_cadence']; elapsed=cadence['elapsed_seconds']
    require(cadence['verified'] is True and math.isfinite(elapsed) and elapsed>0 and
            set(cadence['cameras'])=={'A','B'} and all(c['verified'] is True and
            c['distinct_source_frames']==total and c['measured_fps']>=10 and
            0<=c['max_source_gap_ms']<=min(500,elapsed*1000) for c in cadence['cameras'].values()),
            'source cadence not eligible')
    geom=read(geometry_path); bind(geometry_path)
    freeze_path=Path(geom['freeze_path']); bind(freeze_path,geom['freeze_sha256'])
    selected=[r for r in read(freeze_path)['selected'] if r['session_id']==session]
    geometry=[r for r in geom['sessions'] if r['session_id']==session]
    require(len(selected)==len(geometry)==1, 'session not uniquely frozen')
    g=geometry[0]
    require(g['state']=='classroom_present_at_all_samples' and g['inside_geometry']==['classroom_present']*3
            and g['source_frames']==selected[0]['paired_samples']==total and
            selected[0]['validation_audit'] is True and selected[0]['timing_integrity'] is True,
            'source or geometry not qualified')
    bind(g['sheet_path'],g['sheet_sha256']); bind(source_dir/'manifest.json',g['manifest_sha256'])
    bind(diagnostic,diagnostic_sha256)
    require(session not in {r['session_id'] for r in read(diagnostic)['sessions']},'diagnostic overlap')
    # Reconstruct the raw preparer's manifest, then verify the completed trace.
    template_path=Path(source['config']['template']['path']); bind(template_path,source['config']['template']['sha256'])
    template=read(template_path); bind(template['schema']['path'],template['schema']['sha256'])
    template['schema']=raw_video._binding(Path(template['schema']['path']))
    raw_manifest=raw_dir/'manifest.json'; expected=raw_video._review_manifest(template,raw_dir,bind(source_path),
                            source['clock_sha256'],source['clips'],session)
    require(read(raw_manifest)==expected,'raw review manifest differs from preparation')
    manifest_digest=bind(raw_manifest)
    reported, calls, unclear = [], [], []
    for case,clip in zip(expected['cases'],source['clips'],strict=True):
        bind(case['video']['path'],clip['sha256']); folder=review_dir/case['id']
        receipt=independent_video.verify_case(folder,case,manifest_digest,template['schema']['sha256'])
        v=receipt['review']; a,b=v['first_frame_observed'],v['last_frame_observed']; lo,hi=clip['bounds']
        require(v['reviewed_all'] is True and v['view_quality']=='usable' and not v['crossings']
                and type(a) is int and type(b) is int and lo<=a<=b<=hi,'independent review requires adjudication')
        for span in v['unclear']:
            u,w=span['start_frame'],span['end_frame']
            require(type(u) is int and type(w) is int and lo<=u<=w<=hi, 'uncertainty exceeds clip extent')
            unclear.append([u,w])
        reported.append([a,b]); calls.append(receipt['trajectory']['video_view_calls'])
        for name in ('receipt.json','invocation.json','events.ndjson','stderr.log'):
            bind(folder/name)
    context=raw_dir/'boundary-context.json'
    if context.exists():
        bind(context)
        for row in read(context):
            t=row['tick']; matches=[c for c in source['clips'] if c['bounds'][0]<=t<=c['bounds'][1]]
            require(bool(matches) and all(c['frame_sha256'][t-c['bounds'][0]]==row['pixel_sha256'] for c in matches),
                    'context frame digest differs')
        for path in sorted(raw_dir.glob('*context*.png')): bind(path)
    bind(decisions_path); decisions=read(decisions_path)['sessions']
    require(len(decisions)==1 and decisions[0]['session_id']==session,'save decision membership differs')
    d=decisions[0]; media=d.get('media')
    if manifest_path is not None or 'media' in d or 'reviewed_media' in d:
        require(isinstance(media,str) and bool(media) and d.get('reviewed_media')==[media],
                'expected single canonical save clip')
    accepted,deferred=partition(d['decisions'],total,reported,unclear)
    if manifest_path is None:
        return dict(kind='passage_raw_negative_preflight', ready_for_canonical_mapping=True,
                    limits='Read-only pre-save evidence check; no truth saved, no media mapping or heldout membership verified.',
                    session=session,source_frames=total,source_cadence=cadence,
                    reported_ranges=reported,accepted_bounds=accepted,deferred_bounds=deferred,
                    intervals=source_intervals(accepted,clock,fps),bindings=bindings)
    rows=canonical(manifest_path)['sessions']
    require(len(rows)==1 and rows[0]['session_id']==session and rows[0]['split']=='heldout' and
            rows[0]['aggregate_metrics'] is True,'saved heldout membership differs')
    row=rows[0]; truth_path=Path(row['ground_truth']); truth=canonical(truth_path)
    require(truth['session_id']==session and not truth['events'] and
            truth['review']['candidate_output_opened_before_truth'] is False and
            truth['review']['selection_integrity']=='candidate_blind_navigation','truth provenance differs')
    require(truth['audit_capture']['source_cadence']==cadence and
            truth['audit_capture']['timing_index_sha256']==source['sources']['timing.jsonl']['sha256'],
            'saved source clock differs')
    for role,name in [('inside','camera_a.mp4'),('outside','camera_b.mp4')]:
        require(truth['source_videos'][role]==dict(fps=fps,frames=total,sha256=source['sources'][name]['sha256']),
                'saved source video differs')
    intervals=interval_evidence(truth['hard_negative_intervals'],accepted,clock,fps,media)
    obs=Path(row['trace_dir']); saved=obs.parent
    bind(saved/'frozen_truth.json',bind(truth_path)); bind(saved/'review.json'); saved_review=read(saved/'review.json')
    actual=[(x['start_seconds'],x['end_seconds']) for x in saved_review['deferred_intervals']]
    require(actual==[(round(a/fps,6),round((b+1)/fps,6)) for a,b in deferred], 'saved deferred coverage differs')
    observation_sha256={name:bind(obs/name) for name in ('camera_A.samples.jsonl.gz','camera_B.samples.jsonl.gz','report.json')}
    totals=dict(sessions=1,truth_crossings=0,confirmed_attended_days=0,promotion_hard_negative_seconds=0)
    for k in ('canonical_media_seconds','endpoint_media_span_seconds','recorded_timestamp_span_seconds'):
        totals['labeled_media_seconds' if k=='canonical_media_seconds' else k]=sum(x[k] for x in intervals)
    return dict(bindings=bindings,manifest_path=manifest_path.as_posix(),manifest_sha256=bind(manifest_path),
                diagnostic_manifest_sha256=diagnostic_sha256,session=session,source_frames=total,
                source_elapsed_seconds=elapsed,source_timestamp_span_seconds=source['recorded_timestamp_span_seconds'],
                source_cadence=cadence,truth_path=truth_path.as_posix(),truth_sha256=bind(truth_path),
                observation_sha256=observation_sha256,source_hashes=truth['source_videos'],intervals=intervals,
                deferred_bounds=deferred,review=dict(manifest_sha256=manifest_digest,reported_ranges=reported,
                native_video_calls=calls,zero_forbidden_calls=True,reviewed_all_reported=True),totals=totals)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('raw-dir','review-dir','geometry','diagnostic','decisions'):
        p.add_argument('--'+name,type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest',type=Path,help='Verify a saved heldout manifest.')
    mode.add_argument('--preflight',action='store_true',help='Validate evidence and explicit frame decisions before canonical package pull/save.')
    p.add_argument('--diagnostic-sha256',required=True)
    a=p.parse_args()
    print(json.dumps(verify(a.raw_dir,a.review_dir,a.geometry,a.diagnostic,a.diagnostic_sha256,a.decisions,a.manifest),indent=2))


if __name__=='__main__': main()
