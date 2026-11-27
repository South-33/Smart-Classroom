import pytest

from pipeline.passage.review.raw_negative_batch import interval_evidence, partition, source_intervals


def negative(a,b):
    return dict(truth='no_crossing',start_frame=a,end_frame=b)


def defer(a,b):
    return dict(action='defer',reason='insufficient_evidence',notes='boundary',start_frame=a,end_frame=b)


def test_partition_merges_overlapping_review_coverage_without_double_counting():
    decisions=[defer(0,0),negative(1,8),defer(9,10)]
    assert partition(decisions,11,[(1,5),(4,10)],[(9,10)])==([[1,8]],[[0,0],[9,10]])


@pytest.mark.parametrize('decisions,reported,unclear',[
    ([negative(0,8),defer(9,10)],[(1,10)],[]),
    ([defer(0,0),negative(1,8),defer(9,10)],[(1,4),(6,10)],[]),
    ([defer(0,0),negative(1,8),defer(9,10)],[(1,5),(4,10)],[(5,5)]),
    ([defer(0,0),negative(1,8),defer(8,10)],[(1,10)],[]),
    ([defer(0,0),negative(1,8)],[(1,10)],[]),
    ([defer(0,0),dict(truth='entry',start_frame=1,end_frame=8),defer(9,10)],[(1,10)],[]),
])
def test_partition_rejects_unsupported_or_incomplete_truth(decisions,reported,unclear):
    with pytest.raises(ValueError):
        partition(decisions,11,reported,unclear)


def test_interval_evidence_preserves_distinct_media_and_recorded_clocks():
    clock=[dict(frame=i,recorded_at=f'2026-11-26T10:00:00.{i*90:03d}+07:00') for i in range(4)]
    timing=dict(input_clock='source_frames',media='clip.mp4',source_start_frame=1,source_end_frame=3,
                recorded_start_at=clock[1]['recorded_at'],recorded_end_at=clock[3]['recorded_at'])
    row=dict(start_seconds=.1,end_seconds=.4,details=dict(review_timing=timing))
    r,=interval_evidence([row],[[1,3]],clock,10,'clip.mp4')
    assert r['canonical_media_seconds']==.3 and r['endpoint_media_span_seconds']==.2
    assert r['recorded_timestamp_span_seconds']==.18
    timing['recorded_end_at']=clock[2]['recorded_at']
    with pytest.raises(ValueError,match='source timing'):
        interval_evidence([row],[[1,3]],clock,10,'clip.mp4')


def test_source_interval_preflight_rejects_clock_gap_before_storage():
    clock=[dict(frame=i,recorded_at=t) for i,t in enumerate([
        '2026-11-26T10:00:00.000+07:00','2026-11-26T10:00:00.090+07:00',
        '2026-11-26T10:00:00.700+07:00'])]
    assert source_intervals([[0,1]],clock,10)[0]['recorded_timestamp_span_seconds']==.09
    with pytest.raises(ValueError,match='timestamp gap'):
        source_intervals([[0,2]],clock,10)
