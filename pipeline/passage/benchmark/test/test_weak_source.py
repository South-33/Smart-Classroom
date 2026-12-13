from types import SimpleNamespace

from pipeline.passage.benchmark.weak_source import _Camera, _Probe
from pipeline.runtime.types import PersonTrack


def _track(tid, left=0):
    return PersonTrack(tid, (left, 0, left + 100, 200), .8)


def test_repeated_low_boxes_are_evidence_but_never_duplicate_a_track():
    camera = _Camera()
    weak = [120, 0, 220, 200, .2]
    limb = [0, 50, 30, 150, .2]
    for i in range(4):
        extra = camera.observe(i * 100, i, [weak, limb, weak], [_track(1)])
        assert len(extra) == 1 and extra[0].track_id < 0
        if i < 3:
            assert not camera.stable
    key = extra[0].track_id
    assert camera.stable == {key} and camera.distinct(key, 1)
    # A new burst after disappearance has to earn its own support.
    next_person, = camera.observe(600, 6, [weak], [])
    assert next_person.track_id not in camera.stable


def test_nonoverlapping_track_fragments_are_not_a_second_person():
    camera = _Camera()
    for frame in range(6):
        tid = 1 if frame < 3 else 2
        camera.observe(frame * 100, frame, [], [_track(tid)])
    assert not camera.distinct(2)
    camera.observe(600, 6, [], [_track(1), _track(2, 200)])
    assert not camera.distinct(2)
    camera.observe(700, 7, [], [_track(1), _track(2, 200)])
    assert camera.distinct(2)


def test_independent_evidence_needs_continuous_observed_time():
    camera = _Camera()
    for t in range(0, 2100, 100):
        if not 700 <= t <= 1100:
            camera.observe(t, t, [], [_track(1)] if t <= 600 else [])
    assert not camera.consistent(0., 1400., (1,), arrival=False)


def test_distant_passers_and_persistent_seats_do_not_look_like_a_return():
    for person in ("distant", "persistent", "returning"):
        camera = _Camera()
        for t in range(0, 2100, 100):
            tracks = [_track(1)] if t <= 600 else []
            if person == "persistent":
                tracks.append(_track(3, 20))
            elif t >= 1400:
                tracks.append(_track(2, 20 if person == "returning" else 400))
            camera.observe(t, t, [], tracks)
        assert camera.consistent(0., 1400., (1,), arrival=False) is (person != "returning")


def test_person_already_in_room_cannot_supply_second_arrival():
    camera = _Camera()
    for t in range(0, 1400, 100):
        tracks = [_track(4)] + ([_track(3, 150)] if t >= 900 else [])
        camera.observe(t, t, [], tracks)
    assert camera.distinct(3)
    assert not camera.distinct(3, born_after=600.)


def test_bilateral_retreats_and_claimed_arrivals_block_a_count():
    src = SimpleNamespace(camera_role="outside", anchor_ms=600., track_id=-1, endpoint_id="s")
    dst = SimpleNamespace(camera_role="inside", anchor_ms=1500., track_id=2, endpoint_id="d")
    primary = dict(
        direction="entry", timestamp_ms=1050., evidence_ids=["a", "b"],
        source=dict(track_id=1, evidence_timestamp_ms=600.),
        arrival=dict(track_id=3, evidence_timestamp_ms=1500.),
    )
    probe = object.__new__(_Probe)
    probe.base = SimpleNamespace(_events=[primary])
    probe.added = []
    for turn in (True, False):
        origin, destination = _Camera(), _Camera()
        probe.cameras = {"outside": origin, "inside": destination}
        for t in range(0, 2200, 100):
            origin.observe(t, t, [[120, 0, 220, 200, .2]] if t <= 600 else [],
                           [_track(1)] if t <= 600 else [])
            returning = [_track(4)] if turn and t <= 600 else []
            destination.observe(t, t, [], [_track(2), _track(3, 200)] if t >= 1500 else returning)
        assert probe._independent(src, dst, "entry", 1050., 2100.) is (not turn)
    primary["evidence_ids"].append("d")
    assert not probe._independent(src, dst, "entry", 1050., 2100.)
