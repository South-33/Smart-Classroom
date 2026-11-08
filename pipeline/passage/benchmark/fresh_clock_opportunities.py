"""Read-only, candidate-blind ledger check for the frozen real-school cohort.

The recorder writes two rows for a successful audit: an independently timed
``recording_eligible`` row and a later ``recording_started`` outcome. The
original due time is recovered from the *first* row's UTC observation and its
monotonic lateness; final outcome timestamps must not silently move the sample.

An opportunity is NOT a reviewed recording. This program never promotes an
unverified session to footage, truth, a no-crossing interval, or model accuracy.
It accounts for all 1,440 preselected clock minutes, including unavailable and
not-yet-observed periods, without reading Passage predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.benchmark import fresh_clock_cohort as cohort


INITIAL_DISPOSITIONS = frozenset({
    'recording_eligible', 'input_unavailable', 'input_unknown',
    'recorder_unavailable', 'schedule_not_durable', 'deadline_late',
})
OUTCOME_DISPOSITIONS = frozenset({'recording_started', 'recording_start_failed'})
LOCAL_TZ = timezone(timedelta(hours=7))


def _utc(value: str) -> datetime:
    timestamp = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError('recorder opportunity needs an offset-aware observed_at_utc')
    return timestamp.astimezone(timezone.utc)


def parse_opportunity_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Fail closed on inconsistent, overwritten or detached recorder outcomes."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, Mapping) or row.get('schema_version') != 1:
            raise ValueError('invalid opportunity row schema')
        opportunity_id = str(row.get('opportunity_id') or '').strip()
        disposition = str(row.get('disposition') or '')
        if not opportunity_id or disposition not in INITIAL_DISPOSITIONS | OUTCOME_DISPOSITIONS:
            raise ValueError('unknown opportunity id or disposition')
        grouped[opportunity_id].append(row)
    output = []
    for opportunity_id, entries in sorted(grouped.items()):
        starts = [r for r in entries if r['disposition'] in INITIAL_DISPOSITIONS]
        outcomes = [r for r in entries if r['disposition'] in OUTCOME_DISPOSITIONS]
        if len(starts) != 1 or len(outcomes) > 1:
            raise ValueError(f'non-unique initial/opportunity outcome: {opportunity_id}')
        initial = starts[0]
        initial_state = str(initial['disposition'])
        if outcomes and initial_state != 'recording_eligible':
            raise ValueError(f'outcome for ineligible audit: {opportunity_id}')
        final = str(outcomes[0]['disposition']) if outcomes else initial_state
        session_id = str(outcomes[0].get('session_id') or '').strip() if outcomes else ''
        if final == 'recording_started' and not session_id:
            raise ValueError(f'recording_started without session id: {opportunity_id}')
        if final != 'recording_started' and session_id:
            raise ValueError(f'session claimed without recording start: {opportunity_id}')
        scheduled_mono = float(initial['scheduled_monotonic_seconds'])
        lateness = float(initial['lateness_seconds'])
        if not 0.0 <= lateness < 86400.0:
            raise ValueError(f'invalid audit lateness: {opportunity_id}')
        due_utc = _utc(initial['observed_at_utc']) - timedelta(seconds=lateness)
        for outcome in outcomes:
            if (str(outcome.get('boot_id')) != str(initial.get('boot_id'))
                    or float(outcome['scheduled_monotonic_seconds']) != scheduled_mono
                    or float(outcome['lateness_seconds']) != lateness):
                raise ValueError(f'outcome changed scheduled audit identity: {opportunity_id}')
            if _utc(outcome['observed_at_utc']) < _utc(initial['observed_at_utc']):
                raise ValueError(f'outcome predates initial audit: {opportunity_id}')
        output.append({
            'opportunity_id': opportunity_id,
            'scheduled_utc': due_utc.isoformat(timespec='milliseconds'),
            'scheduled_local': due_utc.astimezone(LOCAL_TZ).isoformat(timespec='milliseconds'),
            'final_disposition': final,
            'session_id': session_id or None,
            'source_signal': initial.get('input'),
            'runtime_binding': initial.get('runtime_binding'),
        })
    return output


def build_report(opportunities: Sequence[Mapping[str, Any]], *, as_of: datetime) -> dict[str, Any]:
    cohort.verify()
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError('as_of must be offset-aware')
    now = as_of.astimezone(LOCAL_TZ)
    slots = cohort.selected_clock_minutes()
    by_minute: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    out_of_scope = 0
    for opportunity in opportunities:
        local = datetime.fromisoformat(str(opportunity['scheduled_local']))
        minute = local.replace(second=0, microsecond=0).isoformat(timespec='seconds')
        if minute in slots:
            by_minute[minute].append(opportunity)
        else:
            out_of_scope += 1
    minutes = []
    for minute in slots:
        start = datetime.fromisoformat(minute)
        rows = by_minute.get(minute, [])
        if start >= now:
            status = 'future_not_due'
        elif not rows:
            status = 'no_opportunity_start_recorded'
        elif any(row['final_disposition'] == 'recording_started' for row in rows):
            status = 'audit_started_media_not_verified'
        elif any(row['final_disposition'] == 'recording_eligible' for row in rows):
            status = 'audit_eligible_outcome_missing'
        else:
            status = 'audit_opportunity_not_recorded'
        minutes.append({
            'local_minute': minute, 'status': status,
            'opportunity_ids': sorted(str(row['opportunity_id']) for row in rows),
        })
    recorded = [row for row in opportunities if row['final_disposition'] == 'recording_started']
    return {
        'schema_version': 1, 'kind': 'passage_fresh_clock_opportunity_integrity',
        'as_of': as_of.isoformat(),
        'clock_sha256': cohort._slot_digest(slots),
        'selected_clock_minutes': len(slots),
        'minute_status_counts': dict(sorted(Counter(row['status'] for row in minutes).items())),
        'opportunity_dispositions': dict(sorted(Counter(
            row['final_disposition'] for row in opportunities).items())),
        'out_of_scope_opportunities': out_of_scope,
        'audit_started_session_ids_pending_media_verification': sorted(set(
            str(row['session_id']) for row in recorded)),
        'minutes': minutes,
        'human_reviewed_crossings': None,
        'real_precision_or_recall_allowed': False,
        'decision': 'opportunity_ledger_only_media_quality_and_blind_truth_not_verified',
        'production_action': 'none_P065_retained',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opportunities', type=Path, required=True,
                        help='Local copy of recorder validation_audit_opportunities.jsonl')
    parser.add_argument('--as-of', help='UTC or local offset-aware ISO timestamp; default current UTC')
    parser.add_argument('--output', type=Path, help='Optional local JSON report path')
    args = parser.parse_args()
    # No remote calls and no model or recording import: this command cannot
    # change the collection population or expose prediction-based selections.
    data = args.opportunities.read_bytes()
    rows = [json.loads(line) for line in data.decode('utf-8').splitlines() if line.strip()]
    as_of = _utc(args.as_of) if args.as_of else datetime.now(timezone.utc)
    report = build_report(parse_opportunity_rows(rows), as_of=as_of)
    report['opportunity_ledger_sha256'] = hashlib.sha256(data).hexdigest()
    payload = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'minutes'},
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
