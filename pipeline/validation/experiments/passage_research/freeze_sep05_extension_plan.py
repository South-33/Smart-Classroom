import json, pathlib, hashlib
ROOT=pathlib.Path('output/experiments/passage_research')
sel=json.loads((ROOT/'sep05_extension_remote_selection.json').read_text(encoding='utf-8-sig'))
plan={
  'schema_version':1,
  'plan_id':'sep05_v20_full_window_extension_v1',
  'created_local_date':'2026-09-06',
  'created_before_any_sep05_v20_scoring':True,
  'purpose':'Complete candidate-blind installed-camera truth coverage for the original Sep-5 three-hour window after the preregistered first 18 event groups proved insufficient to satisfy the required easy-entry coverage.',
  'parent_holdout':{
    'path':'output/experiments/passage_research/sep05_fresh_real_holdout_v1_plan.json',
    'sha256':'921364c33fa4753f3569c0ff0b41eca7a1a094c1b774122819e543c73542b969',
    'window_local':'2026-09-05T16:00:00+07:00/2026-09-05T19:00:00+07:00'
  },
  'frozen_candidate':{
    'path':'output/experiments/passage_research/candidate_first_fragment_proxy_v20_frozen.json',
    'sha256':'fdd086b966e70cf3a143c51b8d923b25ad464a110a81146ea272d2763b96461e',
    'candidate_id':'passage_personvit_first_fragment_proxy_v20',
    'may_not_change_from_sep05_results':True
  },
  'first18_truth':{
    'path':'output/experiments/passage_research/sep05_real_holdout_first18_truth_v1.json',
    'sha256':'132149808c3aa4cabd1fa66ad49043b112ae087bfcd0fb81d2b4616749c35b27',
    'acceptance_coverage_complete':False,
    'observed_coverage_gap':'no independently verified entry crossing in first 18 groups'
  },
  'extension_selection':{
    'source_path':'output/experiments/passage_research/sep05_extension_remote_selection.json',
    'source_sha256':'724965f08bc6855470239482d23a128530c314e1d67db5ed9353d00dbd05e6ab',
    'rule':'Include every remaining non-null event_group_id in the same frozen three-hour window after the original first 18 groups, in chronological order, and include every saved session belonging to each group. Review all selected groups regardless of when entries, exits, crowded cases, or negatives are found.',
    'event_group_count':len(sel['groups']),
    'session_count':sum(len(g['sessions']) for g in sel['groups']),
    'event_group_ids':[g['event_group_id'] for g in sel['groups']],
    'session_ids':[s['session_id'] for g in sel['groups'] for s in g['sessions']],
    'selection_must_not_use':['V20 output','production passage result/status/direction','production identity labels','manual knowledge of crossing direction or positivity']
  },
  'combined_window_coverage':{
    'event_groups_total':38,
    'event_groups_first_stage':18,
    'event_groups_extension':20,
    'ordinary_background_sessions_already_frozen':6,
    'extension_stopping_rule':'none; all 20 groups must be reviewed'
  },
  'truth_protocol':{
    'candidate_blind':True,
    'review_inputs':['camera_a.mp4','camera_b.mp4','timing.jsonl'],
    'manifest_passage_metadata_forbidden':True,
    'anonymous_actor_labels':True,
    'crossing_fields':['actor','direction','time_window_local','easy_or_crowded','review_confidence'],
    'pure_negative_groups_or_sessions_must_be_explicit':True,
    'combined_truth_must_be_frozen_and_sha256_recorded_before_v20_replay':True,
    'second_review_pass_required_for_ambiguous_actor_or_direction':True
  },
  'acceptance':{
    'recall_min':0.80,
    'precision_min':0.98,
    'wrong_person_events_max':0,
    'wrong_direction_events_max':0,
    'easy_entry_required':True,
    'crowded_case_required':True,
    'if_full_window_contains_no_easy_entry':'holdout is coverage-inconclusive and cannot authorize production change',
    'if_truth_coverage_is_sufficient':'score frozen V20 exactly once before any interpretation-driven modification'
  },
  'replay_geometry_reference':{
    'path':'output/experiments/passage_research/sep04_real_pilot_v1_plan.json',
    'sha256':'5c17cede57399ac22516fe09deb33a74dbc773caf593a93ef0db5e8029d27236',
    'use':'installed-camera geometry and pre-existing replay clock/fidelity constants only; Sep-5 acceptance thresholds come from this extension/parent holdout'
  },
  'policy_after_scoring':'A failure is evidence against frozen V20 or against holdout coverage. Do not tune V20 on Sep-5. A pass with sufficient truth coverage may advance to production integration/Jetson qualification, not silently change production.'
}
p=ROOT/'sep05_v20_full_window_extension_plan.json'; p.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
print(p); print('sha256',hashlib.sha256(p.read_bytes()).hexdigest()); print('groups',plan['extension_selection']['event_group_count'],'sessions',plan['extension_selection']['session_count'])
