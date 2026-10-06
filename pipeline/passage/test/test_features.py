import numpy as np

from pipeline.passage.features import scene_people_features
from pipeline.production.types import PersonTrack


def test_batch_features_keep_missing_pose_clipping_and_association_semantics():
    tracks = (
        PersonTrack(track_id=1, bbox=(100, 200, 300, 600), confidence=.8,
                    pose_keypoints=((200, 400, .9), None, (900, -200, 0)),
                    association_stage="low", association_cost=2, association_margin=-2,
                    association_reciprocal=False),
        PersonTrack(track_id=2, bbox=(400, 400, 400, 400), confidence=1),
    )
    rows = scene_people_features(tracks, (1000, 1000))
    assert rows.shape == (2, 68) and rows.dtype == np.float32
    np.testing.assert_allclose(rows[0, :7], [.2, .4, .2, .4, .08, .25, .8])
    np.testing.assert_allclose(rows[0, 7:10], [.5, .5, .9])
    assert not rows[0, 10:58].any() and not rows[1, 7:58].any()
    np.testing.assert_array_equal(rows[0, 58:], [0, 0, 1, 1, 1.5, 1, -1, 1, 0, 1])
    assert scene_people_features((), (1000, 1000)).shape == (0, 68)
