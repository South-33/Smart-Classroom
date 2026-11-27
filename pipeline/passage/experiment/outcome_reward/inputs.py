"""Input and replay contracts shared by the active event-reward experiment."""
import json
from pathlib import Path
import platform

import torch

from pipeline.passage.benchmark.settlement_trace import read_tape
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import TruthEvent
from pipeline.passage.training.matched_curriculum_preflight import layout_digest, _physical_digest
from pipeline.runtime.jetson_performance import is_jetson


def prepare_examples(cases):
    examples, frames, steps = [], [], []
    for case in cases:
        family, arm = case['binding']['key']
        world = family+'/'+arm
        tape = read_tape(Path(case['tape_path']), case['tape_sha256'])
        collector = training._FeatureCollector()
        replay_runtime_tape(collector, tape, flush_ms=0)
        ticks = torch.tensor([f.timestamp_ms for f in collector.frames], dtype=torch.float64)
        meta = torch.stack([f.camera_meta for f in collector.frames])
        truth = tuple(TruthEvent(world, family, r['actor_id'], r['direction'], r['timestamp_ms'])
                      for r in case['truth'])
        labels, supervision = training._supervision_for(ticks, meta, truth,
                                                       policy=training.DEFAULT_SUPERVISION_POLICY)
        example = training.SceneCrossingExample(
            world, family, ticks, torch.stack([f.people for f in collector.frames]),
            torch.stack([f.people_mask for f in collector.frames]), meta, labels, supervision,
            truth, frozenset(t.key for t in truth),
            torch.stack([f.lifecycle_events for f in collector.frames]),
            tuple(collector.endpoint_edges))
        examples.append(example)
        ff = training._calibration_frames(example)
        frames.append(ff)
        steps.append(training._calibration_support_steps(example, ff))
    return examples, frames, steps


def audit_roles(sources, final_rows):
    registries={kind:{} for kind in ('layout','physical','spec')};group_roles={}
    for row in [*sources,*[{**r,'role':'final_test'} for r in final_rows]]:
        if group_roles.setdefault(row['group'],row['role'])!=row['role']:
            raise ValueError('physical family crosses data roles')
        spec=json.loads(Path(row['spec_path']).read_bytes())
        if sha256_file(Path(row['spec_path']))!=row['spec_sha256']:
            raise ValueError('source spec changed')
        for kind,digest in [('layout',layout_digest(spec)),('physical',_physical_digest(spec)),
                            ('spec',row['spec_sha256'])]:
            roles=registries[kind].setdefault(digest,set());roles.add(row['role'])
            if len(roles)>1:raise ValueError('source crosses data roles: '+kind)
    return {kind:len(items) for kind,items in registries.items()}


def input_mask(model,exclusions):
    """Keep declared input exclusions explicit as architectures change."""
    parameters=dict(model.named_parameters())
    if set(exclusions)-set(parameters):raise ValueError('excluded parameter is missing')
    masks=[]
    for name,p in parameters.items():
        mask=torch.ones_like(p)
        if name in exclusions:
            start,end=exclusions[name]
            if p.ndim!=2 or not 0<=start<end<=p.shape[1]:raise ValueError('invalid excluded columns')
            if p[:,start:end].count_nonzero():raise ValueError('excluded input weights are nonzero')
            mask[:,start:end]=0
        masks.append(mask.flatten())
    return torch.cat(masks)


def laptop_device(expected):
    """Require the explicitly frozen local CUDA hardware, without CPU fallback."""
    if is_jetson() or platform.system() != 'Windows' or not torch.cuda.is_available():
        raise RuntimeError('this experiment requires the Windows laptop CUDA device')
    actual = dict(system=platform.system(), machine=platform.machine(),
                  device=torch.cuda.get_device_name(0),
                  vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    if actual != expected:
        raise RuntimeError('laptop hardware/software differs from the frozen receipt')
    return torch.device('cuda:0'), actual


def publish(path, payload):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')
    temp.replace(path)

