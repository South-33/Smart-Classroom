"""Clock opportunity audit must not turn absent footage into negative truth."""

from __future__ import annotations

from datetime import datetime

import pytest

from pipeline.passage.benchmark import fresh_clock_opportunities as opportunities


def initial(opportunity_id='boot:123', *, disposition='recording_eligible'):
    return {
        'schema_version': 1, 'opportunity_id': opportunity_id,
        'observed_at_utc': '2026-11-10T01:30:01.500+00:00',
        'scheduled_monotonic_seconds': 123.0, 'lateness_seconds': 1.5,
        'boot_id': 'boot', 'disposition': disposition,
        'input': {'camera': 'A', 'usable': True},
        'runtime_binding': {'checkpoint': 'P065'},
    }


def result(*, disposition='recording_started', session_id='session-a'):
    row = initial()
    row['observed_at_utc'] = '2026-11-10T01:30:05.000+00:00'
    row['disposition'] = disposition
    if session_id:
        row['session_id'] = session_id
    return row


def test_first_row_not_later_outcome_sets_frozen_local_opportunity_time():
    parsed = opportunities.parse_opportunity_rows([initial(), result()])
    assert len(parsed) == 1
    assert parsed[0]['scheduled_local'] == '2026-11-10T08:30:00.000+07:00'
    assert parsed[0]['session_id'] == 'session-a'
    assert parsed[0]['final_disposition'] == 'recording_started'


def test_covers_all_frozen_clock_cells_with_no_truth_inference():
    parsed = opportunities.parse_opportunity_rows([initial(), result()])
    report = opportunities.build_report(
        parsed, as_of=datetime.fromisoformat('2026-11-10T08:31:00+07:00'))
    assert report['selected_clock_minutes'] == 1440
    assert len(report['minutes']) == 1440
    assert sum(report['minute_status_counts'].values()) == 1440
    minute = next(row for row in report['minutes']
                  if row['local_minute'].startswith('2026-11-10T08:30:00'))
    assert minute['status'] == 'audit_started_media_not_verified'
    first = next(row for row in report['minutes']
                 if row['local_minute'].startswith('2026-11-10T08:00:00'))
    assert first['status'] == 'no_opportunity_start_recorded'
    assert report['real_precision_or_recall_allowed'] is False
    assert report['human_reviewed_crossings'] is None


def test_independent_future_clock_rows_cannot_be_marked_missing():
    report = opportunities.build_report([], as_of=datetime.fromisoformat('2026-11-08T13:30:00+07:00'))
    assert report['minute_status_counts'] == {'future_not_due': 1440}


def test_eligible_but_no_outcome_is_not_recording_or_no_crossing():
    parsed = opportunities.parse_opportunity_rows([initial()])
    report = opportunities.build_report(
        parsed, as_of=datetime.fromisoformat('2026-11-10T08:31:00+07:00'))
    assert report['minute_status_counts']['audit_eligible_outcome_missing'] == 1
    assert not report['audit_started_session_ids_pending_media_verification']


@pytest.mark.parametrize('rows', [
    [initial(), initial()],
    [result()],
    [initial(), result(), result(disposition='recording_start_failed', session_id='')],
    [initial(disposition='input_unknown'), result()],
    [initial(), result(session_id='')],
    [initial(disposition='random_status')],
])
def test_malformed_and_conflicting_ledger_records_fail_closed(rows):
    with pytest.raises(ValueError):
        opportunities.parse_opportunity_rows(rows)


def test_input_unavailable_is_not_mislabeled_as_recorded():
    rows = opportunities.parse_opportunity_rows([initial(disposition='input_unavailable')])
    report = opportunities.build_report(rows, as_of=datetime.fromisoformat('2026-11-10T08:31:00+07:00'))
    assert report['opportunity_dispositions'] == {'input_unavailable': 1}
    assert report['minute_status_counts']['audit_opportunity_not_recorded'] == 1
