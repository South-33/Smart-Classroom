from pipeline.passage.experiment.transfer_feasibility.mask_memory_scope import groups_from_edges, open_slots


def test_unmatched_endpoint_releases_competing_selected_link():
    selected={(0,2),(2,4),(4,6)}
    candidates=selected|{(1,2),(0,3),(2,5)}
    fixed,scope=open_slots(candidates,selected)
    assert fixed=={(4,6)}
    assert scope==candidates-fixed


def test_groups_keep_fixed_capacity_and_singletons():
    assert groups_from_edges({0,1,2,3},{(0,2)})==[[0,2],[1],[3]]
