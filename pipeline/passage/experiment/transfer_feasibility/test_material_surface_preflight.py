from pipeline.passage.experiment.transfer_feasibility.material_surface_preflight import route


def pair(a,b,forward,backward,pixels=50):
    return dict(first=a,last=b,actors={'a':{
        'forward':dict(common=forward,source_pixels=pixels),
        'backward':dict(common=backward,source_pixels=pixels)}})


def test_material_route_uses_mutual_support_and_skips_bad_middle():
    pairs=[pair(0,1,20,20),pair(1,2,25,1),pair(0,2,12,12),pair(2,3,20,20)]
    assert route(pairs,'a',0,3,10,.2)
    assert not route(pairs,'a',0,3,15,.2)
    assert route(pairs,'a',0,3,1,0)
    assert not route([pair(0,1,30,0),pair(1,2,30,30)],'a',0,2,1,0)
