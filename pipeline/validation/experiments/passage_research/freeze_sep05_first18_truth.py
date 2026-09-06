import json, pathlib, hashlib, datetime as dt
ROOT=pathlib.Path('output/experiments/passage_research'); media=ROOT/'sep05_fresh_real_holdout_v1_media'
plan=json.loads((ROOT/'sep05_fresh_real_holdout_v1_plan.json').read_text(encoding='utf-8-sig'))
gids=plan['selection']['event_group_ids']; bg=set(plan['selection']['background_session_ids'])
by_group={g:[] for g in gids}
for d in media.iterdir():
    if not d.is_dir() or not (d/'manifest.json').is_file(): continue
    m=json.loads((d/'manifest.json').read_text(encoding='utf-8-sig'))
    gid=(m.get('metadata') or {}).get('event_group_id')
    if gid in by_group:
        by_group[gid].append((m['started_at'],m['finished_at'],d.name))
for g in by_group: by_group[g].sort()
neg=[]
# G01 excluded because production passage metadata was accidentally exposed.
# G08 has one true crossing; mark only clearly pre-crossing sessions as negatives.
for idx,g in enumerate(gids,1):
    if idx==1: continue
    if idx==8:
        cutoff=dt.datetime.fromisoformat('2026-09-05T09:08:20+00:00')
        for s,e,sid in by_group[g]:
            if dt.datetime.fromisoformat(e)<cutoff:
                neg.append({'session_id':sid,'event_group_id':g,'challenge':'inside_only_or_outside_only_non_crossing','review_note':'blind A/B review shows no cross-camera continuation in this pre-crossing segment'})
    else:
        challenge='crowded_outside_passby' if idx in {9,10,11,12} else 'noncrossing'
        for s,e,sid in by_group[g]:
            neg.append({'session_id':sid,'event_group_id':g,'challenge':challenge,'review_note':'blind synchronized A/B review shows no same-actor continuation across the doorway'})
for sid in sorted(bg):
    neg.append({'session_id':sid,'event_group_id':None,'challenge':'fixed_background_negative','review_note':'blind video review shows no person crossing; motion-screen peaks were lighting/exposure changes'})
truth={
 'schema_version':2,
 'truth_id':'sep05_real_holdout_first18_truth_v1',
 'frozen_before_candidate_replay':True,
 'frozen_local_date':'2026-09-06',
 'review_source':'camera_a.mp4 + camera_b.mp4 + timing.jsonl only; candidate output was not generated or viewed before freeze',
 'review_protocol':{
   'first_pass':'video-only motion screening followed by synchronized A/B context sheets',
   'second_pass':'frame-level G08 transition audit, G01 boundary audit, and exposure-recovered raw A review for G09-G12; fixed backgrounds reviewed separately',
   'candidate_blind':True,
   'production_passage_blind_except_excluded_unit':True,
   'production_metadata_exception':'G01 was excluded because one manifest inspection accidentally exposed production linked-event metadata before the blind review rule was tightened.'
 },
 'crossings':[
   {
    'truth_id':'sep05-g08-exit-1','actor':'g08_actor_1','direction':'exit',
    'time_window_local':'2026-09-05T16:08:26.8+07:00/2026-09-05T16:08:28.3+07:00',
    'anchor_session_id':'20260905_160827_e620b1e6','event_group_id':gids[7],
    'peak_people':1,'easy_or_crowded':'easy','review_confidence':'high',
    'review_note':'black-shirted actor is inside A before the doorway transition, becomes visible on B while disappearing from A, then continues outside'
   }
 ],
 'noncrossing_targets':neg,
 'excluded':[
   {'event_group_id':gids[0],'reason':'protocol contamination: production linked-event metadata was accidentally viewed for one session before the truth review was completed; group excluded from acceptance scoring'}
 ],
 'coverage':{
   'reviewed_event_groups':18,'scored_event_groups':17,'reviewed_background_sessions':6,
   'truth_crossings':1,'entries':0,'exits':1,'easy_entries':0,'easy_exits':1,
   'crowded_positive_crossings':0,'crowded_negative_groups':4,
   'easy_entries_required_satisfied':False,'crowded_cases_present':True,
   'acceptance_coverage_complete':False,
   'reason':'the frozen first-18 selection contains no independently verified entry crossing'
 }
}
p=ROOT/'sep05_real_holdout_first18_truth_v1.json'; p.write_text(json.dumps(truth,indent=2)+'\n',encoding='utf-8')
h=hashlib.sha256(p.read_bytes()).hexdigest(); print(p); print('sha256',h); print('crossings',len(truth['crossings']),'neg targets',len(neg),'excluded',truth['excluded'])
