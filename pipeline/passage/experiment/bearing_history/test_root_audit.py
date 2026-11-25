from pipeline.passage.experiment.bearing_history.root_audit import replace


def test_replacement_keeps_supported_tick_and_camera():
    scene={'records':[[[0,0,0],'a',0]]}
    hist=[{'predicted':[[0.,3.,0.,-1.,0.,True]]}]
    spec={'actors':[{'actor_id':'a','trajectory':{'samples':[
        {'source_frame':0,'timestamp_ms':0.,'position_m':[2.,0.,0.],'actor_present':True}]}}],
        'cameras':{'inside':{'origin':[3.,0.,1.]}}}
    exact,angles=replace(scene,hist,spec)
    assert exact==hist
    assert angles==[{'clipped':True,'angle_deg':0.}]
