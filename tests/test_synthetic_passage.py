from tools.synthetic_passage import SyntheticEpisodeFactory
from tools.train_passage_motion import load_episode_samples, load_samples, split_episodes


def _states(episode: dict, slot_id: str, actor_id: str) -> set[str]:
    return {
        str(track["motion_state"])
        for frame in episode["streams"][slot_id]
        for track in frame["tracks"]
        if track["actor_id"] == actor_id
    }


def test_entry_episode_contains_complementary_two_camera_evidence() -> None:
    episode = SyntheticEpisodeFactory(seed=3).episode(0, scenario="entry")

    assert "approach_handoff" in _states(episode, "B", "actor-0")
    assert "emerge_handoff" in _states(episode, "A", "actor-0")
    assert episode["expected_events"] == [{"actor_id": "actor-0", "direction": "entry"}]


def test_exit_episode_reverses_the_camera_evidence() -> None:
    episode = SyntheticEpisodeFactory(seed=5).episode(0, scenario="exit")

    assert "approach_handoff" in _states(episode, "A", "actor-0")
    assert "emerge_handoff" in _states(episode, "B", "actor-0")


def test_generated_streams_preserve_independent_capture_timing() -> None:
    episode = SyntheticEpisodeFactory(seed=11).episode(0, scenario="entry")
    first_a = episode["streams"]["A"][0]
    first_b = episode["streams"]["B"][0]

    assert first_a["captured_at_ms"] != first_b["captured_at_ms"]
    assert first_a["published_at_ms"] > first_a["captured_at_ms"]


def test_synthetic_episodes_produce_model_ready_temporal_windows() -> None:
    features, labels = load_samples(
        [SyntheticEpisodeFactory(seed=13).episode(0, scenario="entry")]
    )

    assert features.ndim == 3
    assert features.shape[2] == 15
    assert len(features) == len(labels)


def test_edge_and_near_camera_scenarios_remain_camera_projected_negatives() -> None:
    factory = SyntheticEpisodeFactory(seed=31)
    edge = factory.episode(0, scenario="edge_pass_by")
    near = factory.episode(1, scenario="near_camera")

    for episode in (edge, near):
        assert episode["expected_events"] == []
        observed = [
            track
            for stream in episode["streams"].values()
            for frame in stream
            for track in frame["tracks"]
            if track["actor_id"] == "actor-0"
        ]
        assert observed
        assert all("bbox" in track and "pose_keypoints" in track for track in observed)


def test_queued_entries_include_delayed_second_person() -> None:
    episode = SyntheticEpisodeFactory(seed=37).episode(0, scenario="queue_entry")

    assert {"actor-0", "actor-1"}.issubset(
        {event["actor_id"] for event in episode["expected_events"]}
    )


def test_episode_split_never_leaks_temporal_windows_between_partitions() -> None:
    factory = SyntheticEpisodeFactory(seed=41)
    samples = load_episode_samples(
        [factory.episode(index, scenario="entry") for index in range(8)]
    )

    partitions = split_episodes(samples, seed=91)
    ids = {
        name: {episode.episode_id for episode in episodes}
        for name, episodes in partitions.items()
    }

    assert ids["train"].isdisjoint(ids["validation"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["validation"].isdisjoint(ids["test"])
    assert set().union(*ids.values()) == {episode.episode_id for episode in samples}
