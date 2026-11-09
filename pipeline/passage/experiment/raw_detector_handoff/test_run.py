from pipeline.passage.experiment.raw_detector_handoff.run import (
    raw_person_proposals, reviewed_no_crossing_frames,
)


def _sample(*, available=True, usable=True, confidence=0.09):
    return {
        'A': {
            'recording_available': available,
            'detector_signal': {'usable': usable},
            'detections': [[0, 8, 720, 1080, confidence, 0],
                           [20, 10, 140, 80, 0.9, 2]],
        },
        'tracks': {'A': {'frame_size': [1920, 1080], 'tracks': []}},
    }


def test_low_confidence_raw_person_is_observable_without_tracker():
    value = raw_person_proposals(_sample(), 'A')
    assert len(value) == 1
    assert value[0]['confidence'] == 0.09
    assert value[0]['touches_frame_edge']


def test_unavailable_detector_is_unknown_not_a_negative():
    assert not raw_person_proposals(_sample(available=False), 'A')
    assert not raw_person_proposals(_sample(usable=False), 'A')


def test_only_explicit_visual_no_crossing_intervals_are_negatives():
    truth = {
        'events': [],
        'hard_negative_intervals': [
            {'details': {'review_timing': {
                'source_start_frame': 30, 'source_end_frame': 33,
            }}},
            {'details': {'review_timing': {
                'source_start_frame': 81, 'source_end_frame': 82,
            }}},
        ],
    }
    assert reviewed_no_crossing_frames(truth) == {30, 31, 32, 33, 81, 82}
    assert reviewed_no_crossing_frames({'events': [{'direction': 'entry'}],
                                         **{'hard_negative_intervals': truth['hard_negative_intervals']}}) == set()
    assert reviewed_no_crossing_frames({'events': []}) == set()
