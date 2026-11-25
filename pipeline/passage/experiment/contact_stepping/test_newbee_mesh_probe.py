import numpy as np

from pipeline.passage.experiment.contact_stepping.newbee_mesh_probe import floor_check


def test_floor_support_and_penetration():
    z=np.zeros(10); feet=np.zeros((10,2)); supported=np.ones_like(feet,dtype=bool)
    assert floor_check(z,feet,supported)['native_floor']['passes']
    feet[:,0]=.05
    result=floor_check(z,feet,supported)
    assert not result['native_floor']['passes']
    assert not result['permissive_floor']['passes']
    assert result['necessary_floor_lower_m']>result['penetration_floor_upper_m']


def test_floor_correction_is_diagnostic_only():
    feet=np.full((20,2),.05); z=np.full(20,.05); supported=np.ones_like(feet,dtype=bool)
    result=floor_check(z,feet,supported)
    assert not result['native_floor']['passes'] and result['permissive_floor']['passes']


def test_sustained_hover_gate_not_just_percentage():
    feet=np.zeros((100,2)); feet[10:17,1]=.05
    result=floor_check(np.zeros(100),feet,np.ones_like(feet,dtype=bool))
    assert result['native_floor']['contact_ticks']==[100,93]
    assert not result['native_floor']['passes']
