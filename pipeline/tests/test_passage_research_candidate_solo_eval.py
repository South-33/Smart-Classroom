from pipeline.validation.experiments.passage_research.candidate_solo_eval import _solo_worlds


def test_solo_slice_generation_is_deterministic_and_separates_modes() -> None:
    crossings = _solo_worlds(count=6, split="solo_cross_test", mode="crossings")
    negatives = _solo_worlds(count=6, split="solo_negative_test", mode="noncrossings")

    assert [world.actors[0].scenario for world in crossings] == [
        "entry",
        "exit",
        "entry",
        "exit",
        "entry",
        "exit",
    ]
    assert [world.actors[0].scenario for world in negatives] == [
        "hall_passby",
        "hall_retreat",
        "inside_passby",
        "hall_passby",
        "hall_retreat",
        "inside_passby",
    ]
    assert all(len(world.actors) == 1 for world in crossings + negatives)
    assert _solo_worlds(count=6, split="solo_cross_test", mode="crossings") == crossings
