"""Replay the qualified schedule through the full-body inspection worker."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import bpy


_spec=importlib.util.spec_from_file_location('contact_trial',Path(__file__).with_name('renderer_trial.py'))
trial=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(trial)
_build_actor=trial._build_actor
_actor_mask_outputs=trial._actor_mask_outputs
_root_position=trial._root_position


def _render_multi_actor(raw,spec):
    config=spec['renderer']['contact_schedule']; schedule=Path(config['path']).read_bytes()
    neutral=Path(config['neutral_path']).read_bytes()
    assert hashlib.sha256(schedule).hexdigest()==config['sha256']
    assert hashlib.sha256(neutral).hexdigest()==config['neutral_sha256']
    offsets=json.loads(neutral)['offsets']; rows,bounds=json.loads(schedule)['schedule']
    def planned(samples,actual_offsets):
        assert len(samples)==len(rows)
        assert all(math.dist(offsets[n],actual_offsets[n])<1e-5 for n in offsets)
        return rows,bounds
    trial._plan=planned; trial.bpy=bpy; trial._build_actor=_build_actor
    trial._actor_mask_outputs=_actor_mask_outputs
    return trial._render_multi_actor(raw,spec)
