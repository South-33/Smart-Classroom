"""Frozen V30 base parameters inherited by the production V32 profile.

Generated from the frozen Sep-6 V30 candidate before production promotion.
Keep operational paths/config outside this profile; these are detector semantics.
"""

from __future__ import annotations

V30_CANDIDATE_ID = 'passage_personvit_v30_ignore_preexisting_active_arrival_dev'
V30_MODEL_SHA256 = '2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23'
V30_PROFILE = {'local_appearance': {'model': 'PersonViT-S/16 S-ain-aug',
                      'model_path': 'output/soma_personvit/personvit_vits16_ain_unified_aug_n.onnx',
                      'model_sha256': '2349528f4c97d519a80f99ff4d8950993de7f2e37801d4c3bc8a445448b37d23',
                      'match_threshold': 0.65,
                      'continuation_threshold': 0.6,
                      'minimum_margin': 0.04,
                      'stitch_window_ms': 1600.0,
                      'raw_trust_gap_ms': 0.0,
                      'gallery_size': 5,
                      'gallery_top_k': 0,
                      'gallery_novelty_similarity': 0.9995,
                      'semantics': 'camera-local PersonViT stabilization sits above raw SFSORT '
                                   'IDs; raw IDs remain tracker outputs but are not trusted as '
                                   'durable local person identity'},
 'endpoint_detector': {'kind': 'geometry_or_state_specific_endpoint_envelope',
                       'history_window_ms': 1000.0,
                       'minimum_observations': 3,
                       'missing_after_ms': 220.0,
                       'geometry_fallback': 'geometry_calibration(cameras, scene) handoff zones '
                                            'from frozen V1',
                       'emerge_any_role': {'minimum_max_box_height': 0.6,
                                           'minimum_max_foot_y': 0.95},
                       'inside_approach': {'minimum_max_box_height': 0.6,
                                           'minimum_max_foot_y': 0.95},
                       'outside_approach': {'minimum_max_box_height': 0.4,
                                            'minimum_max_foot_y': 0.95,
                                            'minimum_max_center_x': 0.5},
                       'semantics': 'an endpoint may qualify either through the frozen geometry '
                                    'handoff zone or the real-derived one-second state-specific '
                                    'envelope'},
 'passage_pairing': {'maximum_transition_ms': 2600.0,
                     'minimum_transition_ms': 0.0,
                     'maximum_lateral_delta': 0.35,
                     'minimum_confidence': 0.7,
                     'pending_ttl_ms': 4000.0,
                     'personvit_match_threshold': 0.5,
                     'personvit_top_k': 5,
                     'appearance_weight': 3.0,
                     'decision_delay_ms': 400.0,
                     'reject_active_source': True,
                     'defer_better_active_arrival': True,
                     'defer_semantics': 'A better active arrival may veto an entry only if its raw '
                                        'lineage was not already present on the destination camera '
                                        'before the selected source approach timestamp.',
                     'ignore_same_raw_lineage_active_arrival': True,
                     'same_raw_lineage_semantics': 'active-arrival veto ignores only a better '
                                                   'active V8 stable fragment that is currently '
                                                   'bound to the same camera-local production raw '
                                                   'SFSORT ID as the delayed arrival; all '
                                                   'different-raw competitors retain the frozen '
                                                   'veto',
                     'ignore_preexisting_active_arrival_for_entry': True},
 'appearance_gallery': {'source_history_ms': 10000.0,
                        'source_semantics': 'retain causally available sparse PersonViT embeddings '
                                            'for up to ten seconds before endpoint disappearance',
                        'arrival_semantics': 'use only PersonViT embeddings available by arrival '
                                             'capture time plus the fixed 400 ms decision hold',
                        'score': 'mean of top five pairwise cosine similarities',
                        'novelty_similarity': 0.9995},
 'local_turnover_suppression': {'enabled': True,
                                'resurrected_local_id_required': True,
                                'generation_gap_rule': 'a new generation begins only after an '
                                                       'observation gap greater than '
                                                       'endpoint_detector.missing_after_ms',
                                'prior_state': 'approach_handoff',
                                'current_state': 'emerge_handoff',
                                'same_camera_required': True,
                                'different_local_track_required': True,
                                'maximum_gap_ms': 220.0,
                                'appearance_threshold': 0.5,
                                'semantics': 'suppress a resurfaced stable local ID as duplicate '
                                             'turnover only when a different same-camera local '
                                             'track approached within the existing retirement '
                                             'window and their galleries also pass the existing '
                                             'passage appearance gate'},
 'source_continuity': {'enabled': True,
                       'kind': 'raw_endpoint_proxy_to_v8_stable_source_fragments_plus_turnover_arrival_timing',
                       'emit_state': 'raw approach plus auxiliary emergence remapped to current V8 '
                                     'stable ID',
                       'emit_emergence': True,
                       'emergence_use_stable_id': True,
                       'raw_id_scope': 'camera-local raw SFSORT lineage supplies endpoint '
                                       'retirement timing/geometry only; source and arrival '
                                       'appearance remain separate V8 stable-ID galleries',
                       'stable_endpoints_unchanged_and_retained': True,
                       'suppress_stable_fragment_approach_while_same_raw_active': True,
                       'replace_same_raw_retirement_source': True,
                       'arrival_appearance_gallery': 'V8 stable PersonViT local ID only',
                       'endpoint_parameters': 'reuse frozen V8 endpoint envelope, minimum '
                                              'observations, and 220 ms retirement unchanged',
                       'pairing_parameters': 'reuse frozen V8 0.50 PersonViT gate, top-five score, '
                                             '400 ms arrival hold, and active-arrival veto '
                                             'unchanged',
                       'new_numeric_thresholds': 0,
                       'development_reason': 'V11 proves raw arrival identity/gallery is unsafe; '
                                             'V12 lets raw continuity recover only startup timing '
                                             'while stable PersonViT identity still owns arrival '
                                             'correspondence',
                       'emit_approach': True,
                       'require_single_active_source_lifetime': True,
                       'suppress_stable_source_while_raw_active': True,
                       'timing_require_same_lineage_turnover_at_release': True,
                       'timing_drop_if_stable_same_endpoint': True,
                       'source_isolation_history_ms': 10000.0,
                       'source_eligibility': 'same V18 lifetime and 10-second camera-isolation '
                                             'gate; admitted raw retirement is cloned onto each V8 '
                                             'stable fragment observed in that raw lineage during '
                                             'the existing 10-second source-history window',
                       'arrival_timing_eligibility': 'auxiliary raw startup timing is mapped to '
                                                     'the V8 stable arrival ID, dropped when an '
                                                     'identical V8 stable endpoint exists, and '
                                                     'otherwise released only when same-raw '
                                                     'stable-ID turnover is visible after the '
                                                     'frozen 400 ms hold',
                       'proxy_source_to_stable_fragments': True,
                       'source_fragment_history_ms': 10000.0,
                       'source_identity_semantics': 'raw retirement endpoint is attached only to '
                                                    'the first V8 stable fragment observed in that '
                                                    'raw lineage; later stable fragments are '
                                                    'treated as possible raw-ID switches and never '
                                                    'inherit the endpoint',
                       'proxy_first_stable_fragment_only': True,
                       'v21_change': 'never emit a stable-fragment approach while its underlying '
                                     'raw SFSORT lineage is still active, including contested raw '
                                     'lifetimes with multiple stable PersonViT fragments; no new '
                                     'numeric thresholds',
                       'suppress_stable_source_while_raw_active_even_if_contested': False},
 'physical_entry_gate': {'model': {'feature_names': ['base_cost',
                                                     'gap_s',
                                                     'source_selected_toward_edge_widths',
                                                     'source_selected_toward_step_fraction',
                                                     'source_selected_motion_is_stable',
                                                     'source_stable_span_s',
                                                     'source_raw_span_s',
                                                     'source_endpoint_aspect',
                                                     'source_confidence',
                                                     'arrival_confidence'],
                                   'weights': [0.429679063851643,
                                               0.40608196440985433,
                                               0.40608196440985417,
                                               0.9069382160156684,
                                               -0.047466018694442946,
                                               -0.23663992620366558,
                                               -0.23487469845032896,
                                               0.06005251387399915,
                                               -0.18280083057748517,
                                               0.19376572769125658,
                                               0.03572275096708909],
                                   'mean': [0.6012820512820509,
                                            0.9133333333333329,
                                            0.16021960599446258,
                                            0.57415819810716,
                                            0.7823529411764706,
                                            0.48666666666666636,
                                            0.5764705882352927,
                                            0.36865717039141893,
                                            0.9124113289760343,
                                            0.8556496732026141],
                                   'scale': [0.19653178822550516,
                                             0.5109826493863137,
                                             0.27227039889341875,
                                             0.15528407973831268,
                                             0.41264611546577884,
                                             0.20167274338600272,
                                             0.07632464706323373,
                                             0.2186874340768635,
                                             0.025472595618125593,
                                             0.024439795922260397],
                                   'l2': 10.0,
                                   'threshold': 0.6428425378339905,
                                   'fit_rows': 170,
                                   'calibration_rows': 36,
                                   'calibration': {'threshold': 0.6428425378339905,
                                                   'tp': 16,
                                                   'fp': 0,
                                                   'tn': 7,
                                                   'fn': 13,
                                                   'precision': 1.0,
                                                   'recall': 0.5517241379310345,
                                                   'f1': 0.7111111111111111},
                                   'fusion': {'physical_threshold': 0.2860973752762606,
                                              'appearance_threshold': 0.4677097797393799,
                                              'tp': 27,
                                              'fp': 0,
                                              'tn': 7,
                                              'fn': 2,
                                              'recall': 0.9310344827586207}},
                         'threshold': 0.15,
                         'appearance_threshold': 0.4677097797393799,
                         'minimum_transition_ms': 200,
                         'maximum_transition_ms': 3000,
                         'lineage_pair_dedup_ms': 500,
                         'lineage_source_repeat_ms': 50,
                         'lineage_source_similarity_threshold': 0.5},
 'physical_exit_gate': {'gate_id': 'development_physical_exit_gate_v1',
                        'model': {'feature_names': ['base_cost',
                                                    'gap_s',
                                                    'source_selected_toward_edge_widths',
                                                    'source_selected_toward_step_fraction',
                                                    'source_selected_motion_is_stable',
                                                    'source_stable_span_s',
                                                    'source_raw_span_s',
                                                    'source_endpoint_aspect',
                                                    'source_confidence',
                                                    'arrival_confidence'],
                                  'weights': [1.1570679325517526,
                                              0.8233725809340009,
                                              0.8233725809339995,
                                              2.3863366661207,
                                              2.8157613679898392,
                                              -0.0820914972346463,
                                              -0.36278707325997595,
                                              0.22469780591415858,
                                              1.7444516413695232,
                                              1.2491369118299478,
                                              0.5561252321913832],
                                  'mean': [0.6486096063560851,
                                           1.0363849765258217,
                                           0.48278634686460997,
                                           0.7473966013734025,
                                           0.795774647887324,
                                           0.5180751173708921,
                                           0.5983568075117365,
                                           0.4959741325142522,
                                           0.9253917579551383,
                                           0.8409170579029738],
                                  'scale': [0.24955120298879266,
                                            0.6488331277708609,
                                            0.46197120502259265,
                                            0.19731931379511494,
                                            0.40313441637638553,
                                            0.16241637980624996,
                                            0.012712952736198138,
                                            0.3234860804405734,
                                            0.027285717001491273,
                                            0.022875402638166953],
                                  'l2': 0.01,
                                  'threshold': 0.06676155540274224,
                                  'fit_rows': 142,
                                  'calibration_rows': 27,
                                  'calibration': {'threshold': 0.06676155540274224,
                                                  'tp': 20,
                                                  'fp': 0,
                                                  'tn': 7,
                                                  'fn': 0,
                                                  'precision': 1.0,
                                                  'recall': 1.0,
                                                  'f1': 1.0},
                                  'fusion': {'physical_threshold': 0.9129141798583622,
                                             'appearance_threshold': -1.0,
                                             'tp': 20,
                                             'fp': 0,
                                             'tn': 7,
                                             'fn': 0,
                                             'recall': 1.0}},
                        'threshold': 0.2,
                        'source_gate_sha256': '6940fbb4de537297fbcb8003690d226b985f7e4bfcc3639f84fddc974748eb62',
                        'direction': 'exit',
                        'appearance_floor_override_for_exit': True,
                        'lineage_overlap_dedup_source_similarity_threshold': 0.5}}
