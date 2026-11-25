from pipeline.passage.experiment.transfer_feasibility.residual_visibility import exclusive_events, score, histories_from_masks


def test_role_history_skips_dual_and_empty_ticks_without_forcing_a_crossing():
    rows=[(0,"outside"),(1,"inside"),(1,"outside"),(3,"outside"),(4,"inside"),(5,"inside")]
    assert exclusive_events(rows)==[dict(direction="entry",timestamp_ms=437.5,gap_ms=125)]
    assert exclusive_events(rows[:4])==[]


def test_two_simultaneous_events_do_not_merge_with_privileged_actor_history():
    events=[dict(actor_id=a,direction="entry",timestamp_ms=62.5) for a in ("a","b")]
    h={a:[(0,"outside"),(1,"inside")] for a in ("a","b")}
    assert score(h,events,["a","b"])["tp"]==2
    h["b"].append((2,"outside"))
    assert score(h,events,["a","b"])["fp"]==1


def test_retained_mask_scope_and_threshold_preserve_original_indices():
    frames=[dict(source_frame=0,role="outside"),dict(source_frame=1,role="inside")]
    credits=[("a",.7),("b",1.),("a",.99)]
    assert histories_from_masks(frames,[0,2,3],credits,{0,2},.5)=={"a":[(0,"outside"),(1,"inside")]}
    assert histories_from_masks(frames,[0,2,3],credits,None,.98)=={"b":[(0,"outside")],"a":[(1,"inside")]}
