from pipeline.passage.experiment.transfer_feasibility.physical_phase_bound import windows,phases


def test_windows_need_endpoint_and_three_ticks():
    y=[.1*t for t in range(9)]
    assert windows([0,4],y)==[]
    assert windows([0,2,4],y)==[dict(start=0,end=4,dy=.4,sign=1)]
    assert windows([0,2,5],y)==[]


def test_phases_do_not_assign_motion_direction_by_camera_role():
    y=[-.4,-.3,-.2,-.1,0.,.1,.2,.3,.4]
    obs={'inside':{0,2,4},'outside':{4,6,8}}
    assert phases(obs,y,500,1,False)['expected']
    assert not phases(obs,y,500,1,True)['expected']
    y[5:]=[-.1,-.2,-.3,-.4]
    result=phases(obs,y,500,1,True)
    assert result['expected'] and not result['same_direction']
