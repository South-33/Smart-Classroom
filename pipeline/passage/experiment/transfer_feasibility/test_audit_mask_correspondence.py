from pipeline.passage.experiment.transfer_feasibility.audit_mask_correspondence import rank, similarity, summarize


def test_bidirectional_similarity_requires_both_directions():
    assert similarity(1.,0.)==0.
    assert similarity(.5,.5)==.5
    assert similarity(.5,1.)==similarity(1.,.5)
    assert rank({'score':0.},{'score':0.})=='tie'


def test_unavailable_correspondence_is_not_a_win():
    absent = {'score':0.,'forward':{'owned_iou':0.},'backward':{'owned_iou':0.}}
    case = dict(key=['train-00','positive'],errors=[dict(alternatives=[dict(features=absent,comparison='tie',
        prior={'raw_residual':'wrong'})],control=dict(comparison='tie'))],rejected_exact_links=[],
        measured_pairs=1,prompts={},directed_queries=1)
    s = summarize([case])['focus']
    assert s['alternative_wins']==s['raw_context_nonwins_recovered']==0
    assert s['matched']=={'tie':1}
    assert s['alternatives_with_bidirectional_owned_overlap']==0
