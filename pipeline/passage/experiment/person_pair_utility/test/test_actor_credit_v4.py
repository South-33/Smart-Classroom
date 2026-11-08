"""The corrected fresh train selector cannot silently drop all close doubles."""

from __future__ import annotations

from typing import get_args

from pipeline.passage.experiment.person_pair_utility import actor_credit_v3 as v3
from pipeline.passage.experiment.person_pair_utility import actor_credit_v4 as v4
from pipeline.passage.training.crowded_worlds import CrowdPattern


def test_new_local_physical_pattern_is_a_real_generator_pattern():
    assert v3.PROTOCOL['local_select_predata_pattern'] not in get_args(CrowdPattern)
    assert v4.PROTOCOL['local_select_predata_pattern'] == 'local_double_exit'
    assert v4.PROTOCOL['local_select_predata_pattern'] in get_args(CrowdPattern)
    assert v4.PROTOCOL['local_generator_world_count'] % 6 == 0
    assert v4.PROTOCOL['local_generator_world_count'] // 6 >= 100


def test_v4_uses_new_seeds_and_correct_pretraining_contract():
    assert v4.PROTOCOL['local_seed'] != v3.PROTOCOL['local_seed']
    assert v4.PROTOCOL['multi_seed'] != v3.PROTOCOL['multi_seed']
    assert v4.CONTRACT.training_world_prefix == v4.PREFIX
    assert v4.PROTOCOL['pretraining_gate']['min_actor_correct_close_double_worlds'] == 4
    assert v4.PROTOCOL['model_training_if_gate_fails'] == 'forbidden'
    assert v4.PROTOCOL['independent_generated'] is False
    assert v4.PROTOCOL['validation_generated'] is False
