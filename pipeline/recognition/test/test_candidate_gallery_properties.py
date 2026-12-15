from __future__ import annotations

import random

from pipeline.recognition.candidate_gallery import ReviewAction, replay_review_topology


def test_replay_review_topology_preserves_partition_and_cannot_link_invariants() -> None:
    rng = random.Random(20261216)
    action_types = ("link", "split", "cannot_link", "allow_link", "bogus")

    for trial in range(200):
        ids = ["y", "z", "a", "split:1:y", *[f"e{i}" for i in range(rng.randint(1, 5))]]
        all_candidates = ids + ["stale_x"]
        actions: list[ReviewAction] = []
        for step in range(rng.randint(5, 30)):
            act = rng.choice(action_types)
            first = rng.choice(all_candidates)
            other = None if (act == "split" or rng.random() < 0.1) else rng.choice(all_candidates)
            seq = rng.choice([0, 1, 2, step])
            actions.append(
                ReviewAction(
                    sequence=seq,
                    created_at=float(step),
                    action=act,
                    encounter_id=first,
                    other_encounter_id=other,
                )
            )

        result = replay_review_topology(ids, actions)
        profiles = result["profiles"]
        cannot_link_pairs = {frozenset(pair) for pair in result["cannot_link_pairs"]}
        graph = result["encounter_graph"]
        replay = result["action_replay"]

        flattened = [member for members in profiles for member in members]
        assert len(flattened) == len(set(flattened)), f"trial {trial}: duplicate member across profiles"
        assert set(flattened) == set(ids), f"trial {trial}: partition lost members"
        for members in profiles:
            assert len(members) >= 1
            for idx, first in enumerate(members):
                for second in members[idx + 1 :]:
                    assert frozenset((first, second)) not in cannot_link_pairs

        assert set(graph.keys()) == set(ids)
        for members in profiles:
            pids = {graph[member]["profile_id"] for member in members}
            assert len(pids) == 1
            for member in members:
                assert graph[member]["profile_size"] == len(members)
                expected_cl = sum(member in pair for pair in cannot_link_pairs)
                assert graph[member]["cannot_link_count"] == expected_cl

        assert replay["actions"] == len(actions)
        assert replay["applied"] + replay["stale"] + replay["invalid"] == replay["actions"]
