import json,pathlib,hashlib
ROOT=pathlib.Path('output/experiments/passage_research')
first=json.loads((ROOT/'sep05_real_holdout_first18_truth_v1.json').read_text())
parent=json.loads((ROOT/'sep05_fresh_real_holdout_v1_plan.json').read_text(encoding='utf-8-sig'))
# Observable first-stage event groups: G02-G12. G01 excluded by metadata contamination. G13+ camera A obscured.
valid_gids=set(parent['selection']['event_group_ids'][1:12])
valid_bg=set(parent['selection']['background_session_ids'][:4])
neg=[x for x in first['noncrossing_targets'] if (x.get('event_group_id') in valid_gids) or (x.get('session_id') in valid_bg)]
assessment={
 'schema_version':1,
 'assessment_id':'sep05_v20_full_window_observability_v1',
 'created_before_any_sep05_v20_scoring':True,
 'candidate_sha256':'fdd086b966e70cf3a143c51b8d923b25ad464a110a81146ea272d2763b96461e',
 'parent_holdout_sha256':'921364c33fa4753f3569c0ff0b41eca7a1a094c1b774122819e543c73542b969',
 'extension_plan_sha256':'22cc8fb36a5462ac260c1f66465d0b476a2b6e240f0dd6b3b65177afe1dd134a',
 'first18_truth_sha256':'132149808c3aa4cabd1fa66ad49043b112ae087bfcd0fb81d2b4616749c35b27',
 'camera_a_observability':{
   'G01_G08':'normal view',
   'G09_G12':'strongly underexposed but room geometry and person absence remain recoverable from raw frames',
   'G13_G38':'physically obscured / zero useful scene edge content; cross-camera truth impossible',
   'quantitative_signature_after_failure':'representative A frames G13-G38 have mean about 19/255, std about 2.4-2.9, and Canny edge fraction 0.0',
   'visual_audit_files':['output/experiments/passage_research/sep05_blind_review_sheets/first18_A_visibility.jpg','output/experiments/passage_research/sep05_extension_blind_review_sheets/all_groups_A_visibility.jpg']
 },
 'excluded_from_acceptance':[
   {'event_group':'G01','reason':'production linked-event metadata was accidentally exposed before blind truth review completed'},
   {'event_groups':'G13-G38','reason':'camera A physically obscured; actor correspondence and cross-camera negatives are not observable'},
   {'background_sessions':parent['selection']['background_session_ids'][4:],'reason':'camera A physically obscured during these fixed background intervals'}
 ],
 'observable_truth':{
   'crossings':first['crossings'],
   'noncrossing_targets':neg,
   'crossing_count':len(first['crossings']),
   'entry_count':sum(x['direction']=='entry' for x in first['crossings']),
   'exit_count':sum(x['direction']=='exit' for x in first['crossings']),
   'negative_target_count':len(neg)
 },
 'acceptance_coverage':{
   'easy_entry_required':True,
   'easy_entry_observed':False,
   'crowded_cases_observed':True,
   'sufficient_for_acceptance':False,
   'verdict':'inconclusive_holdout',
   'reason':'the only verified crossing in observable Sep-5 footage is one easy exit; no entry is independently observable before camera A becomes obscured'
 },
 'candidate_scoring_policy':'Do not score V20 on Sep-5 for acceptance. Preserve candidate blindness and move to a new camera-observable holdout.'
}
p=ROOT/'sep05_v20_full_window_observability_v1.json';p.write_text(json.dumps(assessment,indent=2)+'\n',encoding='utf-8');print(p);print('sha256',hashlib.sha256(p.read_bytes()).hexdigest());print('observable negatives',len(neg))
