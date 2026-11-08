"""Training-only trial: causal graph evidence and exactly-one event allocation.

The v4 actor-credit manifest has 69 positive *pairs*, but some are alternative
proposals for one real person-event. Here, a positive training *set* consists
of all proposals credited to that physical actor in that synthetic scene.
The objective rewards exactly ONE selected proposal per event. Scene, source,
and destination context uses only runtime-causal pair features, never labels.

The exact offline assignment considers the entire scene, so it is an
optimistic architectural feasibility screen, NOT a deployable causal runtime.
If the internal zero-new-FP screen passes, a future frozen trial must first
implement and verify bounded online event-time buffering, then assess real
blind footage. None of this touches P065 or the Jetson.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage.experiment.harness.person_credit_gate import audit_person_credit_rows
from pipeline.passage.experiment.person_pair_utility import (
    actor_credit_ranker as previous, actor_credit_v4 as v4, audit, fit, probe,
)
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = probe.ROOT
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-event-allocator-v1-freeze-20261108.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/person-pair-event-allocator-v1-result-20261108.json'

PROTOCOL = {
    'population': 'previously_frozen_v4_synthetic_training_only_no_new_validation',
    'truth': 'actor_correct_offline_event_groups_not_independent_pair_positive_labels',
    'source_features': list(fit.FEATURE_NAMES),
    'graph_neighbors': 'within_scene_same_source_same_destination_and_all_scene_candidates',
    'graph_causality': 'neighbor_pair_first_available_ms_at_or_before_query_pair_first_available_ms',
    'graph_encoder': '32_hidden_shared_candidate_embed_and_source_destination_scene_mean_context',
    'graph_heads': 'joint_person_match_and_conditional_missing_exit',
    'event_objective': 'log_probability_exactly_one_candidate_per_true_actor_scene_event',
    'null_option': 'zero_events_is_legal_and_all_negative_events_penalized',
    'person_objective': 'BCE_with_known_actor_only_train_fold_balanced_weight',
    'negative_objective': 'mean_negative_log1m_joint_probability_all_eligible_nonpositive',
    'loss_terms': {'actor_match': 1.0, 'per_event_exact_one': 2.0, 'negative_abstain': 1.0},
    'training_folds': 'same_physical_world_grouping_as_v4_pair_ranker_trained_only_no_fresh_heldout_claim',
    'seeds': [2026141901, 2026141902, 2026141903],
    'steps': 650,
    'learning_rate': 0.003,
    'weight_decay': 0.01,
    'feature_normalization': 'training_fold_mean_std_min_1e-4_clip_6',
    'selection_threshold': 'strictly_above_maximum_eligible_non_event_training_score_plus_1e-6',
    'assignment': 'exact_maximum_score_margin_source_destination_bipartite_matching_with_null',
    'assignment_scope': 'optimistic_offline_whole_scene_not_yet_streaming_causal',
    'event_evaluation': 'one_true_positive_per_world_actor_extra_selecting_an_alternative_again_is_duplicate_FP',
    'negative_selection_allowance': 0,
    'min_unique_actor_events_per_seed': 3,
    'min_distinct_actor_event_physical_worlds_per_seed': 3,
    'min_close_double_actor_events_per_seed': 1,
    'min_passing_seeds': 2,
    'no_checkpoint_or_production_changes': True,
    'validation_generated': False,
    'independent_generated': False,
}


def _sources() -> dict[str, Path]:
    return {
        'runner': Path(__file__),
        'trained_pair_ranker': Path(previous.__file__),
        'training_freeze': v4.FREEZE,
        'training_result': v4.RESULT,
        'training_pairs': v4.DATA,
        'offline_actor_credit': v4.CREDIT,
        'actor_credit_gate': ROOT / 'pipeline/passage/experiment/harness/person_credit_gate.py',
        'pair_features': Path(fit.__file__),
        'physical_grouping': Path(audit.__file__),
        'p065_checkpoint': ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt',
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists() or RESULT.exists():
        raise RuntimeError('event allocator already frozen or run')
    previous_receipt = json.loads(v4.RESULT.read_text(encoding='utf-8'))
    if previous_receipt['gate']['qualified_for_training'] is not True:
        raise RuntimeError('v4 actor-credit training population does not qualify')
    payload = {
        'schema_version': 1, 'kind': 'passage_person_pair_event_allocator_v1_freeze',
        'date': '2026-11-08', 'protocol': PROTOCOL,
        'question': ('Does training an explicitly event-level null-or-one '
                     'assignment in the presence of competing physical pair '
                     'proposals remove wrong/duplicate exits without losing '
                     'the close double crossing?'),
        'sources': {name: sha256_file(path) for name, path in _sources().items()},
        'decision_gate': 'reject_if_any_false_pair_or_duplicate_in_training_grouped_screen',
        'production_action': 'none_P065_retained',
    }
    probe._write(FREEZE, payload)
    return payload


def _verify() -> None:
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['protocol'] != PROTOCOL or any(
        frozen['sources'].get(name) != sha256_file(path)
        for name, path in _sources().items()
    ):
        raise RuntimeError('event allocator code, protocol, or bound training data changed')


def _key(row: Mapping[str, Any]) -> tuple[str, int, int]:
    return row['world_id'], int(row['source_edge_id']), int(row['destination_edge_id'])


def event_groups(rows: Sequence[Mapping[str, Any]], credits: Sequence[Mapping[str, Any]]
                 ) -> tuple[dict[tuple[str, str], tuple[int, ...]], list[bool]]:
    """Offline set labels; physical actor IDs are NEVER model inputs."""
    by_pair = {_key(row): i for i, row in enumerate(rows)}
    if len(by_pair) != len(rows):
        raise ValueError('duplicate training pair')
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    label = [False] * len(rows)
    for entry in credits:
        key = _key(entry)
        i = by_pair.get(key)
        if i is None or label[i]:
            raise ValueError('invented or repeated offline positive pair')
        src, dst, actor = (entry['source_actor_id'], entry['destination_actor_id'],
                           entry['matched_truth_actor_id'])
        if src is None or src != dst or src != actor:
            continue
        if rows[i]['p065_source_consumed'] or rows[i]['p065_destination_consumed']:
            raise RuntimeError('actor-positive pair is not causally eligible')
        label[i] = True
        grouped[(key[0], actor)].append(i)
    return {key: tuple(value) for key, value in sorted(grouped.items())}, label


class PrefixGraph:
    """Sparse prefix-only adjacency keyed by runtime source/dest edge IDs."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], device: torch.device):
        links: dict[str, tuple[list[int], list[int]]] = {
            name: ([], []) for name in ('src', 'dst', 'scene')
        }
        by_scene: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            by_scene[str(row['world_id'])].append(i)
        for indices in by_scene.values():
            for i in indices:
                row = rows[i]
                for j in indices:
                    neighbor = rows[j]
                    # All graph messages are from proposals already available.
                    if float(neighbor['first_available_ms']) > float(row['first_available_ms']) + 1e-8:
                        continue
                    links['scene'][0].append(i)
                    links['scene'][1].append(j)
                    if row['source_edge_id'] == neighbor['source_edge_id']:
                        links['src'][0].append(i)
                        links['src'][1].append(j)
                    if row['destination_edge_id'] == neighbor['destination_edge_id']:
                        links['dst'][0].append(i)
                        links['dst'][1].append(j)
        self.n = len(rows)
        self.links = {}
        for name, (dest, source) in links.items():
            target = torch.tensor(dest, dtype=torch.long, device=device)
            origin = torch.tensor(source, dtype=torch.long, device=device)
            count = torch.bincount(target, minlength=self.n).clamp_min(1)
            self.links[name] = (target, origin, count.to(dtype=torch.float32))

    def mean(self, values: torch.Tensor, name: str) -> torch.Tensor:
        target, source, counts = self.links[name]
        output = torch.zeros_like(values)
        output.index_add_(0, target, values[source])
        return output / counts[:, None]


class EventGraph(nn.Module):
    """Permutation-invariant contextual causal proposals with two heads."""

    def __init__(self, n_features: int, width: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, width), nn.GELU())
        self.relation = nn.Sequential(nn.Linear(4 * width, width), nn.GELU())
        self.person = nn.Linear(width, 1)
        self.extra_event = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, graph: PrefixGraph
                ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        context = torch.cat((
            h,
            graph.mean(h, 'src') - h,
            graph.mean(h, 'dst') - h,
            graph.mean(h, 'scene') - h,
        ), dim=-1)
        hidden = self.relation(context)
        return self.person(hidden).flatten(), self.extra_event(hidden).flatten()


def joint_log_probability(person: torch.Tensor, event: torch.Tensor
                          ) -> tuple[torch.Tensor, torch.Tensor]:
    log_p = F.logsigmoid(person) + F.logsigmoid(event)
    log_not = torch.log1p(-log_p.exp().clamp(max=1.0 - 1e-7))
    return log_p, log_not


def exactly_one_event_loss(log_p: torch.Tensor, log_not: torch.Tensor,
                           indices: Sequence[int]) -> torch.Tensor:
    """Negative log P(exactly one alternative chosen for this physical event)."""
    if not indices:
        raise ValueError('empty real-person event bag')
    idx = torch.tensor(indices, dtype=torch.long, device=log_p.device)
    return -(log_not[idx].sum() + torch.logsumexp(log_p[idx] - log_not[idx], dim=0))


def max_weight_assignment(rows: Sequence[Mapping[str, Any]],
                          scores: Sequence[tuple[int, float]],
                          threshold: float) -> list[int]:
    """Exact maximum-margin bipartite matching. Skipping any edge has weight 0.

    This screen is whole-scene *optimistic*; online buffering is required for
    a deployable event-time solver. No physical actor labels appear here.
    """
    by_src: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    destinations: set[int] = set()
    for index, score in scores:
        if score <= threshold:
            continue
        row = rows[index]
        source = int(row['source_edge_id'])
        destination = int(row['destination_edge_id'])
        by_src[source].append((destination, index, score - threshold))
        destinations.add(destination)
    if not by_src:
        return []
    if len(destinations) > 18:
        raise ValueError('too many simultaneous destination candidates for bounded exact solver')
    source_ids = sorted(by_src)
    dest_bit = {dest: i for i, dest in enumerate(sorted(destinations))}
    for values in by_src.values():
        values.sort(key=lambda v: (-v[2], v[0], v[1]))

    @lru_cache(None)
    def best(index: int, used: int) -> tuple[float, tuple[int, ...]]:
        if index == len(source_ids):
            return 0.0, ()
        result = best(index + 1, used)  # explicit unmatched option
        for dest, row_index, weight in by_src[source_ids[index]]:
            bit = 1 << dest_bit[dest]
            if used & bit:
                continue
            child_weight, child_rows = best(index + 1, used | bit)
            candidate = (weight + child_weight, (row_index,) + child_rows)
            if candidate[0] > result[0] + 1e-10 or (
                abs(candidate[0] - result[0]) <= 1e-10
                and tuple(sorted(candidate[1])) < tuple(sorted(result[1]))
            ):
                result = candidate
        return result

    return sorted(best(0, 0)[1])


def score_events(rows: Sequence[Mapping[str, Any]],
                 selected: Sequence[int],
                 event_for_pair: Mapping[tuple[str, int, int], tuple[str, str]],
                 ) -> dict[str, Any]:
    """One real TP per scene-person event. Second selected support is a duplicate."""
    seen: set[tuple[str, str]] = set()
    true_indices: list[int] = []
    false_indices: list[int] = []
    duplicate_indices: list[int] = []
    for i in selected:
        credit = event_for_pair.get(_key(rows[i]))
        if credit is None:
            false_indices.append(i)
        elif credit in seen:
            duplicate_indices.append(i)
            false_indices.append(i)
        else:
            seen.add(credit)
            true_indices.append(i)
    return {
        'matched_unique_person_events': len(true_indices),
        'false_or_duplicate_selections': len(false_indices),
        'duplicate_same_person_events': len(duplicate_indices),
        'matched_close_double_events': sum(
            rows[i]['family'].startswith('echo_local_double_exit_')
            for i in true_indices
        ),
        'matched_distinct_physical_worlds': len({
            audit.physical_world_id(rows[i]['world_id']) for i in true_indices
        }),
    }


def _fold(rows, x, identity, eligible_mask, grouping,
          events: Mapping[tuple[str, str], tuple[int, ...]],
          event_for_pair, folds, seed, holdout) -> dict[str, Any]:
    train = torch.tensor([i for i, r in enumerate(rows)
                          if folds[audit.physical_world_id(r['world_id'])] != holdout],
                         dtype=torch.long, device=x.device)
    held = torch.tensor([i for i, r in enumerate(rows)
                         if folds[audit.physical_world_id(r['world_id'])] == holdout],
                        dtype=torch.long, device=x.device)
    if not len(train) or not len(held):
        raise RuntimeError('empty grouped fold')
    mean, std = x[train].mean(0), x[train].std(0).clamp_min(1e-4)
    scaled = ((x - mean) / std).clamp(-6.0, 6.0)
    tr_events = [indices for (scene, _actor), indices in events.items()
                 if folds[audit.physical_world_id(scene)] != holdout]
    if not tr_events:
        raise RuntimeError('no real event bags in training fold')
    positives = {i for group in tr_events for i in group}
    neg_train = train[torch.tensor([
        i not in positives and eligible_mask[i] for i in train.tolist()
    ], dtype=torch.bool, device=x.device)]
    person_train = train[identity[train] >= 0]
    positive_person_count = int((identity[person_train] == 1).sum())
    if not len(neg_train) or not positive_person_count or positive_person_count >= len(person_train):
        raise RuntimeError('event/identity train fold lacks counterexamples')
    graph = grouping
    torch.manual_seed(seed + holdout)
    network = EventGraph(x.shape[1]).to(x.device)
    optimizer = torch.optim.Adam(network.parameters(), lr=PROTOCOL['learning_rate'],
                                 weight_decay=PROTOCOL['weight_decay'])
    loss_person = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([
        (len(person_train) - positive_person_count) / positive_person_count,
    ], device=x.device))
    for _ in range(PROTOCOL['steps']):
        optimizer.zero_grad()
        p_logit, u_logit = network(scaled, graph)
        logp, log_not = joint_log_probability(p_logit, u_logit)
        actor_loss = loss_person(p_logit[person_train], identity[person_train])
        event_loss = torch.stack([
            exactly_one_event_loss(logp, log_not, alternative_indices)
            for alternative_indices in tr_events
        ]).mean()
        negative_loss = -log_not[neg_train].mean()
        loss = (
            PROTOCOL['loss_terms']['actor_match'] * actor_loss
            + PROTOCOL['loss_terms']['per_event_exact_one'] * event_loss
            + PROTOCOL['loss_terms']['negative_abstain'] * negative_loss
        )
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite structured event objective')
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        p_logit, u_logit = network(scaled, graph)
        scores = (F.logsigmoid(p_logit) + F.logsigmoid(u_logit)).exp()
    boundary = float(scores[neg_train].max()) + 1e-6
    by_scene: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i in held.tolist():
        if eligible_mask[i]:
            by_scene[rows[i]['world_id']].append((i, float(scores[i])))
    selected = []
    for proposals in by_scene.values():
        selected.extend(max_weight_assignment(rows, proposals, boundary))
    evaluated = score_events(rows, selected, event_for_pair)
    return {
        'fold': holdout,
        'train_pairs': len(train), 'heldout_pairs': len(held),
        'train_event_bags': len(tr_events),
        'eligible_heldout_rows': sum(len(x) for x in by_scene.values()),
        'selected_proposals': len(selected),
        'threshold_train_only': boundary,
        **evaluated,
    }


def _screen(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = ('matched_unique_person_events', 'false_or_duplicate_selections',
            'duplicate_same_person_events', 'matched_close_double_events',
            'matched_distinct_physical_worlds')
    total = {key: sum(int(row[key]) for row in outcomes) for key in keys}
    total['pass'] = (
        total['false_or_duplicate_selections'] <= PROTOCOL['negative_selection_allowance']
        and total['matched_unique_person_events'] >= PROTOCOL['min_unique_actor_events_per_seed']
        and total['matched_distinct_physical_worlds'] >= PROTOCOL['min_distinct_actor_event_physical_worlds_per_seed']
        and total['matched_close_double_events'] >= PROTOCOL['min_close_double_actor_events_per_seed']
    )
    return total


def run() -> dict[str, Any]:
    _verify()
    if RESULT.exists():
        raise RuntimeError('event allocator already evaluated')
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action='person-pair-event-allocator-v1'):
        torch.set_num_threads(1)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        data = json.loads(v4.DATA.read_text(encoding='utf-8'))
        manifest = json.loads(v4.CREDIT.read_text(encoding='utf-8'))
        receipt = json.loads(v4.RESULT.read_text(encoding='utf-8'))
        if (data.get('train_only') is not True or manifest.get('train_only') is not True
                or data['freeze_sha256'] != sha256_file(v4.FREEZE)
                or manifest['freeze_sha256'] != sha256_file(v4.FREEZE)):
            raise RuntimeError('unbound actor credit training inputs')
        rows = data['rows']
        gate, labels = audit_person_credit_rows(rows, manifest['credit_rows'],
                                                contract=v4.CONTRACT)
        if gate != receipt['gate'] or not gate['qualified_for_training']:
            raise RuntimeError('actor-credit training gate does not reproduce')
        groups, derived_labels = event_groups(rows, manifest['credit_rows'])
        if derived_labels != labels:
            raise RuntimeError('event groups do not cover exactly the verified actor labels')
        event_for_pair: dict[tuple[str, int, int], tuple[str, str]] = {
            _key(rows[i]): event
            for event, indices in groups.items() for i in indices
        }
        x = torch.tensor([fit.causal_features(row) for row in rows],
                         dtype=torch.float32, device=device)
        identity = torch.tensor([
            1.0 if row['ownership'] == 'same_actor' else
            0.0 if row['ownership'] == 'different_actors' else -1.0
            for row in rows
        ], device=device)
        eligible = torch.tensor([previous.eligible(row) for row in rows],
                                dtype=torch.bool, device=device)
        folds = previous.grouped_folds(rows, labels)
        graph = PrefixGraph(rows, device=device)
        stats = {
            'verified_pair_alternatives': sum(len(indices) for indices in groups.values()),
            'distinct_scene_actor_events': len(groups),
            'distinct_physical_actor_events': len({
                (audit.physical_world_id(world), actor) for world, actor in groups
            }),
            'event_bags_with_alternative_positive_pairs': sum(len(indices) > 1 for indices in groups.values()),
            'max_alternatives_per_event': max(map(len, groups.values())),
            'cases_with_event_credit': len({world for world, _actor in groups}),
        }
        evaluations = []
        for seed in PROTOCOL['seeds']:
            folds_outcome = []
            for holdout in range(previous.PROTOCOL['folds']):
                outcome = _fold(rows, x, identity, eligible, graph, groups,
                                event_for_pair, folds, seed, holdout)
                folds_outcome.append(outcome)
                print(json.dumps({'phase': 'event_allocator_fold', 'seed': seed,
                                  'device': device.type, **outcome}), flush=True)
            summary = _screen(folds_outcome)
            evaluations.append({'seed': seed, 'folds': folds_outcome, 'summary': summary})
            print(json.dumps({'phase': 'event_allocator_seed',
                              'seed': seed, **summary}), flush=True)
        passing = sum(row['summary']['pass'] for row in evaluations)
        output = {
            'schema_version': 1, 'kind': 'passage_person_pair_event_allocator_v1_result',
            'date': '2026-11-08', 'freeze_sha256': sha256_file(FREEZE),
            'training_data_sha256': sha256_file(v4.DATA),
            'offline_credit_sha256': sha256_file(v4.CREDIT),
            'event_level_training_truth': stats,
            'v4_actor_credit_qualification': gate['counts'],
            'evaluations': evaluations,
            'passing_seeds': passing,
            'training_device': device.type,
            'decision': ('eligible_to_build_bounded_causal_allocator_before_new_validation'
                         if passing >= PROTOCOL['min_passing_seeds'] else
                         'reject_event_allocator_before_any_fresh_validation'),
            'limitation': ('Frozen consumed TRAIN folds; optimistic whole-scene '
                           'assignment is NOT real-time causal. No checkpoint, '
                           'independent, validation or blind real footage used.'),
            'validation_generated': False, 'independent_generated': False,
            'production_action': 'none_P065_retained',
        }
        probe._write(RESULT, output)
        _verify()
        return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2), flush=True)
