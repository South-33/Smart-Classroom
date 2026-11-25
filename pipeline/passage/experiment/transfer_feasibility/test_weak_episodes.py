from pipeline.passage.experiment.transfer_feasibility.detector_evidence import DetectorFrame
from pipeline.passage.experiment.transfer_feasibility.weak_episodes import local_episodes, diagnose
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape


def frame(tick, boxes, role='inside'):
    return DetectorFrame(CameraSample(role,role,tick*125.,tick),tuple(
        dict(camera_role=role,frame_index=tick,bbox=b,confidence=.1) for b in boxes))


def test_persistence_and_exclusive_duplicate_resources():
    box = [0,0,10,10]
    frames = [frame(0,[box,box]),frame(1,[]),frame(2,[box,box]),frame(3,[box,box]),
              frame(7,[box]),frame(7,[box],'outside')]
    episodes = local_episodes(RuntimeTape(()),frames)
    assert [e['confirmed_tick'] for e in episodes]==[3,3,None,None]
    resources = [tuple(r) for e in episodes for r in e['resources']]
    assert len(resources)==len(set(resources))==8


def test_whole_episode_credit_does_not_split_owner_switch():
    box = [0,0,10,10]
    frames = [frame(i,[box]) for i in range(4)]
    e = local_episodes(RuntimeTape(()),frames)
    boxes = [dict(role='inside',source_frame=i,actor_id='a' if i<2 else 'b',bbox=box) for i in range(4)]
    _, counts, detail = diagnose(RuntimeTape(()),e,dict(credits=[],boxes=boxes),[])
    assert counts['unassigned_persistent']==1 and counts['mixed_persistent']==1
    assert detail[0]['owner'] is None
