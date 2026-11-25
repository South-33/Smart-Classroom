from pipeline.passage.experiment.transfer_feasibility.expanded_proposal_audit import decompose


def test_count_shortage_bounds_keep_direction_and_existing_matches():
    truth=[dict(direction=d) for d in ("entry","entry","exit")]
    proposals=[dict(direction=d) for d in ("entry","exit","exit")]
    events=[dict(direction="entry")]
    entry,exit=decompose(truth,proposals,events,[0],[1,2],[1])
    assert entry["proposal_shortage"]==1
    assert entry["original_witness_proposal_shortage_lower"]==1
    assert entry["close_witness_proposal_shortage_lower"]==1
    assert exit["proposal_shortage"]==0 and exit["settlement_count_shortage"]==1
    assert exit["original_witness_proposal_shortage_lower"]==0


def test_partition_separates_settlement_count_from_settled_matching():
    truth=[dict(direction="entry")]*3
    proposal=[dict(direction="entry")]*2
    events=[dict(direction="entry")]
    entry=decompose(truth,proposal,events,[],[0,1],[0])[0]
    assert (entry["proposal_shortage"],entry["settlement_count_shortage"],entry["settled_match_shortage"])==(1,1,1)
    assert entry["original_witness_proposal_shortage_lower"]==0
