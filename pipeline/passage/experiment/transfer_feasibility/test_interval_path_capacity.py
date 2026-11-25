from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorFrame
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import (
    Candidate, LocalPath, allocate, candidates, paths, paths_with_frames,
)
from pipeline.passage.experiment.transfer_feasibility.weak_episodes import local_episodes
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape


def row(tick, role='inside', box=(0,0,10,10)):
    return dict(camera_role=role,frame_index=tick,bbox=list(box),confidence=.2)


def test_backed_detector_resource_alias_and_unambiguous_track_extension():
    tape=RuntimeTape(tuple(dict(row(t),slot_id='A',local_track_id=4) for t in (1,2,3)))
    frames=[DetectorFrame(CameraSample('A','inside',125.*t,t),(row(t),)) for t in range(3)]
    original,combined=paths(tape,frames,local_episodes(tape,frames))
    assert len(original)==1 and original[0].resources==(0,1,2)
    # Detector path contains the same backed resource, not a second row.
    assert combined[1].resources[1]==0
    assert len(set(combined[1].resources))==3
    assert combined[2].kind=='extended_track'
    assert combined[2].resources==(3,0,1,2)


def test_mixed_backing_does_not_merge_confirmed_tracks():
    tape=RuntimeTape((dict(row(0),slot_id='A',local_track_id=4),
                      dict(row(2),slot_id='A',local_track_id=9)))
    frames=[DetectorFrame(CameraSample('A','inside',125.*t,t),(row(t),)) for t in range(3)]
    original,combined=paths(tape,frames,local_episodes(tape,frames))
    assert len(original)==2 and len(combined)==3
    assert combined[-1].kind=='detector' and combined[-1].resources==(0,2,1)


def test_resource_frames_keep_unconfirmed_duplicates_and_empty_ticks():
    tape=RuntimeTape((dict(row(0),slot_id='A',local_track_id=4),))
    raw=(row(0,box=(1,0,11,10)),row(0,box=(1,0,11,10)))
    frames=[DetectorFrame(CameraSample('A','inside',0.,0),raw),
            DetectorFrame(CameraSample('A','inside',125.,1),())]
    original,combined,indexed=paths_with_frames(tape,frames,local_episodes(tape,frames))
    assert original==combined and len(combined)==1
    assert indexed[0].raw==((0,raw[0]),(1,raw[1]))
    assert indexed[0].tracked==((0,tape.observations[0]),)
    assert indexed[0].raw[0][1]['bbox']!=indexed[0].tracked[0][1]['bbox']
    assert indexed[1].sample==frames[1].sample and indexed[1].raw==indexed[1].tracked==()


def test_intervals_handle_overlap_and_gap_without_near_event_anchors():
    a=LocalPath('outside','track',tuple(row(t,'outside') for t in (0,1,2)),(0,1,2))
    b=LocalPath('inside','detector',tuple(row(t) for t in (1,2,3)),(3,4,5))
    p,=candidates((a,b))
    assert (p.direction,p.lo_ms,p.hi_ms,p.anchors)==('entry',0,375,(0,5))
    c=LocalPath('inside','detector',(row(8),row(9)),(6,7))
    p,=candidates((a,c))
    assert (p.lo_ms,p.hi_ms)==(250,1000)


def test_exact_allocation_avoids_shared_capacity_but_allows_distinct_return_anchors():
    def p(cap):
        return Candidate(0,1,'entry',0,125,(0,1),frozenset(cap))
    proposals=[p({('loss',1),('anchor',1)}),p({('loss',1),('anchor',2)}),
               p({('birth',1),('anchor',3)}),p({('loss',4),('anchor',4)})]
    chosen=allocate({0:[0,3],1:[1],2:[2]},proposals)
    assert chosen=={1:1,2:2,0:3}
    assert len(allocate({0:[0],1:[1]},proposals))==1
