from pipeline.passage.experiment.transfer_feasibility.corroborated_local_runs import corroborate


def edge(i, j, gap=62.5, measured=False):
    return dict(edge=[i, j], gap_ms=gap, value={} if measured else None, fraction=[.8, .8])


def test_unsupported_join_requires_tight_evidence():
    r = edge(0, 1)
    assert corroborate([r], set()) == ([], [(0, 1)])
    assert corroborate([r], {(0, 1)}) == ([r], [])


def test_positive_flow_does_not_require_tight_geometry():
    r = edge(0, 1, measured=True)
    assert corroborate([r], set()) == ([r], [])


def test_rejection_does_not_promote_farther_or_competing_link():
    assert corroborate([edge(0, 1), edge(0, 2, 125, True)], {(0, 2)}) == ([], [(0, 1)])
    assert corroborate([edge(0, 1), edge(0, 2)], {(0, 1)}) == ([], [])
