"""Synthetic-only V58 history-set adapter with event-level source preservation.

P065 stays the exact epoch-zero function. Only the anonymous history-set query and
projection are trainable. On target positive worlds, P065 is preserved at every
timestep except the existing heatmap support around observable exit truths that
P065 itself missed. Target no-truth controls use one-sided nonincrease
preservation; broad families retain full P065 preservation. No real labels are
used by this experiment.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt'
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/history-set-selective-preservation-v1-freeze-20261106.json'
RECOVERY_FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/history-set-selective-preservation-v1-recovery-freeze-20261106.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/history-set-selective-preservation-v1-result-20261106.json'
RUN_STATE = ROOT / 'pipeline/passage/benchmark/receipts/history-set-selective-preservation-v1-run-state-20261106.json'
SELECTED_STATE = ROOT / 'pipeline/passage/output/tmp/history-set-selective-preservation-v1-selected-20261106.pt'
BRANCH = ROOT / 'pipeline/passage/output/tmp/history-set-selective-preservation-v1-20261106.pt'

DEBUG_SEED = 2026123020
PROTOCOL = {
    'train_seed': 2026123021,
    'validation_seed': 2026123022,
    'independent_dev_seed': 2026123023,
    'model_seed': 2026123024,
    'epochs': 10,
    'batch_size': 4,
    'learning_rate': 2e-4,
    'weight_decay': 1e-4,
    'source_preservation_weight': 0.25,
    'training_device': 'cuda',
    'history_lags_steps': [1, 4, 8, 16, 32],
    'history_slots_per_lag': 2,
    'source_fps': [15.0, 20.0, 30.0],
    'decoder_policy': 'exact_P065_thresholds_and_peak_prominence',
    'train': {'scale': .01, 'multi_crossing': 32, 'continuous_stream': 12, 'local_multiplicity': 48, 'handoff_robustness': 0, 'dense_crowd': 192, 'tangential_edge_transfer': 16},
    'validation': {'scale': .005, 'multi_crossing': 16, 'continuous_stream': 6, 'local_multiplicity': 24, 'handoff_robustness': 0, 'dense_crowd': 96, 'tangential_edge_transfer': 8},
    'independent_dev': {'scale': .005, 'multi_crossing': 16, 'continuous_stream': 6, 'local_multiplicity': 24, 'handoff_robustness': 0, 'dense_crowd': 96, 'tangential_edge_transfer': 8},
}
POPULATION_GATE = {
    'train_free_observable_exit_misses_min': 20,
    'train_dense_free_observable_exit_misses_min': 12,
    'train_sequential_exit_free_observable_exit_misses_min': 4,
}
ACCEPTANCE = {
    'overall_error_reduction_min': 2,
    'dense_error_reduction_min': 2,
    'dense_tp_gain_min': 1,
    'sequential_exit_tp_gain_min': 1,
    'overall_precision_regression_max': 0.0,
    'overall_recall_regression_max': 0.0,
    'dense_fp_increase_max': 1,
    'local_error_increase_max': 1,
    'multi_error_increase_max': 1,
    'duplicate_increase_max': 0,
    'sequential_exit_duplicate_increase_max': 0,
    'sequential_exit_fp_increase_max': 0,
    'wrong_direction_increase_max': 0,
}
TARGET_FAMILIES = frozenset({'dense_crowd', 'local_multiplicity', 'multi_crossing'})
SOURCE_PATHS = (
    'pipeline/passage/scene_crossing.py', 'pipeline/passage/features.py', 'pipeline/passage/settlement.py',
    'pipeline/passage/training/crowded_worlds.py', 'pipeline/passage/training/curriculum.py',
    'pipeline/passage/training/physical_worlds.py',
    'pipeline/passage/training/runtime_replay.py', 'pipeline/passage/training/runtime_tape.py',
    'pipeline/passage/training/scene_crossing.py', 'pipeline/passage/training/synthetic.py',
    'pipeline/passage/training/train.py', 'pipeline/tracking/tracktrack.yaml',
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + '\n', encoding='utf-8')
    json.loads(tmp.read_text(encoding='utf-8'))
    tmp.replace(path)


def _source_hashes() -> dict[str, str]:
    return {p: sha256_file(ROOT / p) for p in SOURCE_PATHS}


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {'schema_version': 1, 'kind': 'passage_history_set_selective_preservation_v1_run_state', 'date': '2026-11-06', 'stage': stage, 'helper_sha256': sha256_file(Path(__file__)), **{k: int(v) for k, v in PROTOCOL.items() if k.endswith('seed')}, **extra})


def _source_model():
    model, metadata, digest = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(model, live.SceneCrossingDirectionalModel):
        raise TypeError('V58 requires directional P065')
    return model, metadata, digest


def _candidate_model(source: live.SceneCrossingDirectionalModel, seed: int):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))
    model = live.SceneCrossingHistorySetDirectionalModel(
        history_lags_steps=tuple(PROTOCOL['history_lags_steps']),
        history_slots_per_lag=int(PROTOCOL['history_slots_per_lag']),
    )
    load = model.load_state_dict(source.state_dict(), strict=False)
    expected = {'history_set.queries', 'history_camera.weight'}
    if set(load.missing_keys) != expected or load.unexpected_keys:
        raise RuntimeError(f'unexpected P065->history load: missing={load.missing_keys} unexpected={load.unexpected_keys}')
    for parameter in model.parameters(): parameter.requires_grad_(False)
    for parameter in model.history_set.parameters(): parameter.requires_grad_(True)
    for parameter in model.history_camera.parameters(): parameter.requires_grad_(True)
    return model


def _trainable_digest(model) -> str:
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad: continue
        h.update(name.encode())
        h.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _build_examples(split: str, seed: int, config: Mapping[str, Any]):
    return training.build_examples(
        split=split, scale=float(config['scale']), seed=int(seed),
        multi_crossing=int(config['multi_crossing']), continuous_stream=int(config['continuous_stream']),
        local_multiplicity=int(config['local_multiplicity']), handoff_robustness=int(config['handoff_robustness']),
        dense_crowd=int(config['dense_crowd']), tangential_edge_transfer=int(config['tangential_edge_transfer']),
        source_fps_values=tuple(float(v) for v in PROTOCOL['source_fps']),
        dataset_workers=recommended_dataset_workers(), supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _counts(config: Mapping[str, Any]):
    counts = DEFAULT_COUNTS.scaled(float(config['scale']))
    for name in ('multi_crossing', 'continuous_stream', 'local_multiplicity', 'handoff_robustness', 'dense_crowd', 'tangential_edge_transfer'):
        value = int(config[name])
        if value: counts = replace(counts, **{name: value})
    return counts


def _pattern_map(split: str, seed: int, config: Mapping[str, Any]) -> dict[str, str]:
    items = build_curriculum(split=split, counts=_counts(config), base_seed=int(seed))
    return {str(item.world.world_id): str(getattr(item.world, 'pattern', item.family)) for item in items}


@torch.inference_mode()
def _selective_training_examples(source, examples, pattern_by_world, *, thresholds, prominence, device):
    logits_rows = training._logits_for_examples(source.to(device), examples, device=device)
    output = []
    stats = {'target_positive_worlds': 0, 'target_negative_worlds': 0, 'free_observable_exit_misses': 0, 'dense_free_observable_exit_misses': 0, 'sequential_exit_free_observable_exit_misses': 0, 'free_timesteps': 0}
    exit_index = live.DIRECTIONS.index('exit')
    for example, logits in zip(examples, logits_rows, strict=True):
        if example.family not in TARGET_FAMILIES:
            output.append(example)
            continue
        length = len(example.timestamps_ms)
        if not example.truth_events:
            stats['target_negative_worlds'] += 1
            mode = torch.full((length,), training.SOURCE_PRESERVATION_NOINCREASE, dtype=torch.uint8)
            output.append(replace(example, source_preservation_mode=mode))
            continue
        stats['target_positive_worlds'] += 1
        events = training._events_for_logits(example, logits, thresholds=thresholds, peak_prominence=prominence)
        _pairs, _matched_events, matched_truth = _match_events_to_truth(events, example.truth_events, event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS)
        mode = torch.full((length,), training.SOURCE_PRESERVATION_FULL, dtype=torch.uint8)
        supervision = torch.zeros_like(example.event_supervision_mask)
        pattern = pattern_by_world.get(example.world_id, '')
        for truth_index, truth in enumerate(example.truth_events):
            if truth_index in matched_truth or truth.direction != 'exit' or truth.key not in example.observable_event_keys:
                continue
            center = float(truth.timestamp_ms) + float(live.DECISION_DELAY_MS)
            free = (example.timestamps_ms - center).abs() <= float(training.EVENT_HEATMAP_RADIUS_MS) + 1e-9
            if not bool(free.any().item()):
                continue
            if not bool((example.event_labels[free, exit_index, :] > 0).any().item()):
                continue
            mode[free] = training.SOURCE_PRESERVATION_NONE
            supervision[free, exit_index, :] = example.event_supervision_mask[free, exit_index, :]
            stats['free_observable_exit_misses'] += 1
            if example.family == 'dense_crowd': stats['dense_free_observable_exit_misses'] += 1
            if pattern == 'dense_sequential_exit': stats['sequential_exit_free_observable_exit_misses'] += 1
        stats['free_timesteps'] += int((mode == training.SOURCE_PRESERVATION_NONE).sum().item())
        output.append(replace(example, event_supervision_mask=supervision, source_preservation_mode=mode))
    return output, stats


def _compact(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {'confusion': dict(metrics['confusion']), 'precision': float(metrics['precision']), 'recall': float(metrics['recall']), 'f1': float(metrics['f1']), 'duplicates': int(metrics['duplicates']), 'wrong_direction': int(metrics['wrong_direction']), 'by_family': {f: dict(r) for f, r in (metrics.get('by_family') or {}).items() if f in {'dense_crowd','local_multiplicity','multi_crossing','tangential_edge_transfer'}}}


def _eval_bundle(model, examples, pattern_by_world, *, thresholds, prominence, device):
    overall = _compact(training.evaluate(model, examples, thresholds=thresholds, peak_prominence=prominence, device=device))
    seq = [e for e in examples if pattern_by_world.get(e.world_id) == 'dense_sequential_exit']
    if not seq: raise RuntimeError('dev population has no dense_sequential_exit worlds')
    sequential = _compact(training.evaluate(model, seq, thresholds=thresholds, peak_prominence=prominence, device=device))
    return {'overall': overall, 'sequential_exit': sequential, 'sequential_exit_worlds': len(seq)}


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = (metrics.get('by_family') or {}).get(family) or {}
    return int(row.get('fp',0)) + int(row.get('fn',0))


def _selection_key(model, examples, pattern_by_world, *, thresholds, prominence, device):
    bundle = _eval_bundle(model, examples, pattern_by_world, thresholds=thresholds, prominence=prominence, device=device)
    m = bundle['overall']; seq = bundle['sequential_exit']; dense = (m.get('by_family') or {}).get('dense_crowd') or {}; c=m['confusion']; sc=seq['confusion']
    return (float(seq['duplicates']), -float(sc['tp']), float(dense.get('fn',0)), float(int(dense.get('fp',0))+int(dense.get('fn',0))), float(int(c['fp'])+int(c['fn'])), float(c['fp']), float(m['wrong_direction']), float(m['duplicates']), -float(m['f1']))


def _accept(base_bundle, cand_bundle):
    b=base_bundle['overall']; c=cand_bundle['overall']; sb=base_bundle['sequential_exit']; sc=cand_bundle['sequential_exit']; bc=b['confusion']; cc=c['confusion']; sbc=sb['confusion']; scc=sc['confusion']; db=(b.get('by_family') or {}).get('dense_crowd') or {}; dc=(c.get('by_family') or {}).get('dense_crowd') or {}
    checks = {
        'overall_error_reduction': int(bc['fp'])+int(bc['fn'])-int(cc['fp'])-int(cc['fn']) >= ACCEPTANCE['overall_error_reduction_min'],
        'dense_error_reduction': int(db.get('fp',0))+int(db.get('fn',0))-int(dc.get('fp',0))-int(dc.get('fn',0)) >= ACCEPTANCE['dense_error_reduction_min'],
        'dense_tp_gain': int(dc.get('tp',0)) >= int(db.get('tp',0))+ACCEPTANCE['dense_tp_gain_min'],
        'sequential_exit_tp_gain': int(scc['tp']) >= int(sbc['tp'])+ACCEPTANCE['sequential_exit_tp_gain_min'],
        'overall_precision': float(c['precision']) >= float(b['precision'])-ACCEPTANCE['overall_precision_regression_max'],
        'overall_recall': float(c['recall']) >= float(b['recall'])-ACCEPTANCE['overall_recall_regression_max'],
        'dense_fp': int(dc.get('fp',0)) <= int(db.get('fp',0))+ACCEPTANCE['dense_fp_increase_max'],
        'local_error': _family_error(c,'local_multiplicity') <= _family_error(b,'local_multiplicity')+ACCEPTANCE['local_error_increase_max'],
        'multi_error': _family_error(c,'multi_crossing') <= _family_error(b,'multi_crossing')+ACCEPTANCE['multi_error_increase_max'],
        'duplicates': int(c['duplicates']) <= int(b['duplicates'])+ACCEPTANCE['duplicate_increase_max'],
        'sequential_exit_duplicates': int(sc['duplicates']) <= int(sb['duplicates'])+ACCEPTANCE['sequential_exit_duplicate_increase_max'],
        'sequential_exit_fp': int(scc['fp']) <= int(sbc['fp'])+ACCEPTANCE['sequential_exit_fp_increase_max'],
        'wrong_direction': int(c['wrong_direction']) <= int(b['wrong_direction'])+ACCEPTANCE['wrong_direction_increase_max'],
    }
    return {'pass': all(checks.values()), 'checks': checks}


def _technical_smoke():
    if not torch.cuda.is_available(): raise RuntimeError('V58 smoke requires CUDA')
    device=torch.device('cuda'); source,meta,_=_source_model(); model=_candidate_model(source,DEBUG_SEED).to(device).eval()
    g=torch.Generator().manual_seed(DEBUG_SEED+1); people=torch.randn(2,40,len(live.CAMERA_ROLES),live.MAX_PEOPLE,live.PERSON_DIM,generator=g).to(device); mask=(torch.rand(2,40,len(live.CAMERA_ROLES),live.MAX_PEOPLE,generator=g)>.35).to(device); camera=torch.randn(2,40,len(live.CAMERA_ROLES),live.CAMERA_META_DIM,generator=g).to(device)
    with torch.inference_mode():
        baseline=source.to(device)(people,mask,camera); initial=model(people,mask,camera); epoch0=float((baseline-initial).abs().max().item())
        model.history_camera.weight.normal_(0,.025); active=model(people,mask,camera); active_delta=float((active[...,1,:]-baseline[...,1,:]).abs().max().item())
        active_entry_error=float((active[...,0,:]-baseline[...,0,:]).abs().max().item())
        zero_columns=[i for i in range(source.exit_expert.person[0].weight.shape[1]) if float(source.exit_expert.person[0].weight[:,i].abs().max().item())==0.0]
        altered=people.clone();altered[...,zero_columns]=torch.randn(altered[...,zero_columns].shape,generator=g).to(device)*20.0
        excluded_error=float((active[...,1,:]-model(altered,mask,camera)[...,1,:]).abs().max().item())
        perm_people=people.clone();perm_mask=mask.clone();pg=torch.Generator().manual_seed(DEBUG_SEED+2)
        for b in range(2):
            for t in range(40):
                for cam in range(len(live.CAMERA_ROLES)):
                    order=torch.randperm(live.MAX_PEOPLE,generator=pg).to(device);perm_people[b,t,cam]=people[b,t,cam,order];perm_mask[b,t,cam]=mask[b,t,cam,order]
        perm=float((active-model(perm_people,perm_mask,camera)).abs().max().item())
        future=people.clone();future[:,20:]=torch.randn(future[:,20:].shape,generator=g).to(device)*20;causal=float((active[:,:20]-model(future,mask,camera)[:,:20]).abs().max().item())
    first=_candidate_model(_source_model()[0],DEBUG_SEED); torch.randn(1000); second=_candidate_model(_source_model()[0],DEBUG_SEED)
    digest_equal=_trainable_digest(first)==_trainable_digest(second)
    trainable=[n for n,p in first.named_parameters() if p.requires_grad]
    if epoch0>1e-6 or active_delta<=1e-5 or active_entry_error>1e-6 or excluded_error>1e-6 or perm>4e-6 or causal>1e-6 or not digest_equal or trainable!=['history_set.queries','history_camera.weight']:
        raise RuntimeError(f'V58 smoke failed epoch0={epoch0} active={active_delta} entry={active_entry_error} excluded={excluded_error} perm={perm} causal={causal} deterministic={digest_equal} trainable={trainable}')
    return {'epoch0_max_abs_error_vs_P065':epoch0,'active_history_path_max_abs_delta':active_delta,'active_entry_max_abs_error_vs_P065':active_entry_error,'excluded_exit_input_max_abs_error':excluded_error,'exit_zero_columns':zero_columns,'person_permutation_max_abs_error':perm,'future_causality_max_abs_error':causal,'same_seed_trainable_digest_equal_after_rng_consumption':digest_equal,'trainable_parameter_names':trainable,'trainable_parameters':sum(p.numel() for p in first.parameters() if p.requires_grad),'thresholds':meta['thresholds']}


def freeze():
    if any(p.exists() for p in (FREEZE,RESULT,RUN_STATE,SELECTED_STATE,BRANCH)): raise RuntimeError('V58 artifacts already exist')
    source,meta,digest=_source_model(); payload={'schema_version':1,'kind':'passage_history_set_selective_preservation_v1_freeze','date':'2026-11-06','status':'frozen_before_fresh_synthetic_generation','question':'Can event-level source preservation keep P065 peak topology around already-detected crossings while anonymous history sets recover only synthetic observable exit misses?','protocol':PROTOCOL,'population_gate':POPULATION_GATE,'synthetic_acceptance':ACCEPTANCE,'source_p065':{'path':str(SOURCE.relative_to(ROOT)),'sha256':digest},'architecture':'Production-compatible SceneCrossingHistorySetDirectionalModel; only history_set.queries and history_camera.weight trainable; P065 entry/current exit path frozen.','selective_preservation':'Target positive worlds: full P065 preservation except existing +/-225ms heatmap support around observable P065-missed exit target centers; focal supervision only in those free windows. Target no-truth controls: full negative focal supervision plus one-sided nonincrease preservation. Broad families: ordinary full P065 preservation.','selection_contract':'Epoch zero eligible. Validation key prioritizes dense_sequential_exit duplicates, then sequential TP, dense FN/error, overall error/FP, direction/duplicate counts and F1.','decoder_contract':'Exact P065 thresholds and prominence; no calibration.','identity_policy':'Anonymous fixed-lag camera-local history sets only; no track IDs, ReID, names or cross-camera identity.','technical_smoke':_technical_smoke(),'owner_sources':_source_hashes(),'reviewed_real_used':False,'production_action':'none_P065_retained','helper_sha256':sha256_file(Path(__file__)),'source_thresholds':meta['thresholds'],'source_peak_prominence':float(meta['architecture']['peak_prominence'])}
    _write_json(FREEZE,payload); return payload


def _require_freeze():
    f=json.loads(FREEZE.read_text(encoding='utf-8'))
    current_helper = sha256_file(Path(__file__))
    if f.get('helper_sha256') != current_helper:
        if not RECOVERY_FREEZE.is_file():
            raise RuntimeError('V58 helper changed after freeze without a frozen execution recovery')
        recovery = json.loads(RECOVERY_FREEZE.read_text(encoding='utf-8'))
        if (
            recovery.get('helper_sha256') != current_helper
            or recovery.get('original_freeze_sha256') != sha256_file(FREEZE)
            or recovery.get('owner_sources') != _source_hashes()
        ):
            raise RuntimeError('V58 recovery freeze binding changed')
    if f.get('owner_sources')!=_source_hashes() or f.get('source_p065',{}).get('sha256')!=sha256_file(SOURCE): raise RuntimeError('V58 freeze binding changed')
    return f


def run():
    frozen=_require_freeze()
    if any(p.exists() for p in (RESULT,RUN_STATE,SELECTED_STATE,BRANCH)): raise RuntimeError('V58 fresh artifacts already exist')
    if not torch.cuda.is_available(): raise RuntimeError('V58 requires CUDA')
    device=torch.device('cuda')
    with exclusive_heavy_job(ROOT,action='history-set-selective-preservation-v1'):
        _write_state('building_train'); train=_build_examples('history-set-selective-preservation-v1-train',PROTOCOL['train_seed'],PROTOCOL['train'])
        _write_state('building_validation',train_worlds=len(train)); validation=_build_examples('history-set-selective-preservation-v1-validation',PROTOCOL['validation_seed'],PROTOCOL['validation'])
        source,meta,digest=_source_model(); thresholds=tuple(tuple(float(v) for v in row) for row in meta['thresholds']); prominence=float(meta['architecture']['peak_prominence'])
        train_patterns=_pattern_map('history-set-selective-preservation-v1-train',PROTOCOL['train_seed'],PROTOCOL['train']); val_patterns=_pattern_map('history-set-selective-preservation-v1-validation',PROTOCOL['validation_seed'],PROTOCOL['validation'])
        train_fit,stats=_selective_training_examples(source,train,train_patterns,thresholds=thresholds,prominence=prominence,device=device)
        failed=[]
        for gate_key, minimum in POPULATION_GATE.items():
            stat_key = gate_key.removeprefix('train_').removesuffix('_min')
            if int(stats[stat_key]) < int(minimum):
                failed.append(gate_key)
        if failed: raise RuntimeError(f'V58 frozen adaptation population gate failed {failed}: {stats}')
        source2,_,_= _source_model(); model=_candidate_model(source2,PROTOCOL['model_seed']); trainable=[n for n,p in model.named_parameters() if p.requires_grad]
        _write_state('training',train_worlds=len(train),validation_worlds=len(validation),adaptation_stats=stats,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        model,selected_epoch,selected_loss,history=training.train_model(train_fit,validation,model_seed=PROTOCOL['model_seed'],epochs=PROTOCOL['epochs'],batch_size=PROTOCOL['batch_size'],learning_rate=PROTOCOL['learning_rate'],device=device,initial_model=model,source_preservation_weight=PROTOCOL['source_preservation_weight'],selection_key_fn=lambda candidate:_selection_key(candidate,validation,val_patterns,thresholds=thresholds,prominence=prominence,device=device))
        selected_key=list(_selection_key(model,validation,val_patterns,thresholds=thresholds,prominence=prominence,device=device)); state={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n in {'history_set.queries','history_camera.weight'}}
        SELECTED_STATE.parent.mkdir(parents=True,exist_ok=True); torch.save({'kind':'history_set_selective_preservation_v1_selected_state','source_p065_sha256':digest,'protocol':PROTOCOL,'selected_epoch':int(selected_epoch),'selected_validation_loss':float(selected_loss),'selected_validation_runtime_key':selected_key,'state_dict':state,'helper_sha256':sha256_file(Path(__file__))},SELECTED_STATE); selected_sha=sha256_file(SELECTED_STATE)
        _write_state('building_independent_dev',selected_epoch=int(selected_epoch),selected_state_sha256=selected_sha,selected_validation_runtime_key=selected_key)
        independent=_build_examples('history-set-selective-preservation-v1-independent-dev',PROTOCOL['independent_dev_seed'],PROTOCOL['independent_dev']); dev_patterns=_pattern_map('history-set-selective-preservation-v1-independent-dev',PROTOCOL['independent_dev_seed'],PROTOCOL['independent_dev'])
        base,_,bsha=_source_model();
        if bsha!=digest: raise RuntimeError('P065 changed before V58 independent dev')
        baseline=_eval_bundle(base.to(device),independent,dev_patterns,thresholds=thresholds,prominence=prominence,device=device); candidate=_eval_bundle(model,independent,dev_patterns,thresholds=thresholds,prominence=prominence,device=device); acceptance=_accept(baseline,candidate)
        if acceptance['pass']: torch.save({'kind':'history_set_selective_preservation_v1_branch','source_p065_sha256':digest,'protocol':PROTOCOL,'selected_epoch':int(selected_epoch),'selected_state_sha256':selected_sha,'state_dict':state},BRANCH)
        result={'schema_version':1,'kind':'passage_history_set_selective_preservation_v1_result','date':'2026-11-06','decision':'freeze_exact_runtime_before_any_new_review' if acceptance['pass'] else 'reject_before_reviewed_real','selected_epoch':int(selected_epoch),'selected_validation_loss':float(selected_loss),'selected_validation_runtime_key':selected_key,'history':history,'adaptation_stats':stats,'independent_dev_baseline':baseline,'independent_dev_candidate':candidate,'synthetic_acceptance':acceptance,'technical_smoke':frozen['technical_smoke'],'trainable_parameter_names':trainable,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'selected_state':{'path':str(SELECTED_STATE.relative_to(ROOT)),'sha256':selected_sha},'branch':None if not acceptance['pass'] else {'path':str(BRANCH.relative_to(ROOT)),'sha256':sha256_file(BRANCH)},'reviewed_real_used':False,'production_action':'none_P065_retained','seed_disposition':'train/validation/independent-dev/model seeds consumed; do not reuse','helper_sha256':sha256_file(Path(__file__))}
        _write_json(RESULT,result); _write_state('completed',decision=result['decision'],selected_epoch=int(selected_epoch)); return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--freeze',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.smoke: print(json.dumps(_technical_smoke(),indent=2,sort_keys=True));return
    if args.freeze: print(json.dumps(freeze(),indent=2,sort_keys=True));return
    r=run();print(json.dumps({'decision':r['decision'],'selected_epoch':r['selected_epoch'],'synthetic_acceptance':r['synthetic_acceptance'],'result':str(RESULT)},indent=2,sort_keys=True))

if __name__=='__main__': main()
