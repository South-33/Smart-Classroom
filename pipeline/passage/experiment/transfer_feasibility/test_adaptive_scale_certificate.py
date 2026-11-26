from pipeline.passage.experiment.transfer_feasibility.adaptive_scale_certificate import candidates, cells


def test_refine_overlapping_cover_without_truth():
    result=dict(paths=[dict(path=[0],motion_cost=0.,motion_lower=0.),
                       dict(path=[1],motion_cost=0.,motion_lower=0.),
                       dict(path=[0,1],motion_cost=2.,motion_lower=0.)],
                partitions=[dict(paths=[[0],[1]],links=0,motion_cost=0.,motion_lower=0.,clock_seconds=0.),
                            dict(paths=[[0,1]],links=1,motion_cost=2.,motion_lower=0.,clock_seconds=0.)])
    cal=dict(variance=1.,mean_gap=1.,reward=1.)
    assert candidates(result,cal,set())==[(0,1)]
    assert candidates(result,cal,{(0,1)})==[]
    result['partitions'][1]['motion_lower']=1.1
    assert candidates(result,cal,set())==[]


def test_refinement_cells_cover_original_intervals():
    assert cells([(2,3),(5,6)])==[(i,i+1) for i in (*range(8,12),*range(20,24))]
    a=cells([(0,256)])
    assert a[0][0]==0 and a[-1][1]==1024
    assert all(x[1]==y[0] for x,y in zip(a,a[1:]))
