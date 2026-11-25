import numpy as np

from pipeline.passage.experiment.contact_stepping.newbee_support_bound import lower_surface


def test_nonpenetration_constrains_all_support_queries():
    p=np.array([[0.,0.,.1],[0.,0.,.2]])
    q=np.array([[1.,0.,0.,0.],[1.,0.,0.,0.]])
    result=lower_surface(p,q,[0,1],[(None,None)]*3)
    np.testing.assert_allclose(result['heights'],[-.01,.09],atol=1e-8)


def test_rotation_changes_supported_point():
    p=np.array([[0.,0.,.05],[0.,0.,.05]])
    q=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.]])
    result=lower_surface(p,q,[0,1],[(-.1,.1)]*3)
    np.testing.assert_allclose(result['heights'],[-.01,-.01],atol=1e-8)
    assert not np.allclose(result['witnesses'][0],result['witnesses'][1])


def test_no_feasible_local_point():
    result=lower_surface(np.array([[0.,0.,-.2]]),np.array([[1.,0.,0.,0.]]),[0],[(-.1,.1)]*3)
    assert result is None
