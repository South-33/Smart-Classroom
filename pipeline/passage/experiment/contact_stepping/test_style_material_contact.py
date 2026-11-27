import numpy as np

from pipeline.passage.experiment.contact_stepping.style_material_contact import contact_metrics


def test_support_requires_shared_stationary_material_ids():
    t=np.arange(61)/60
    a=np.zeros((61,2,3)); b=a.copy(); b[:,:,2]=.1
    assert contact_metrics({'l':a,'r':b},t)['passed']
    assert not contact_metrics({'l':a,'r':b},t,idle=True)['passed']
    a[:,:,0]=t[:,None]*.3
    r=contact_metrics({'l':a,'r':b},t)
    assert r['supported_ticks']==61 and r['continuous_intervals']==0 and not r['passed']
    a[:,:,0]=0; a[20:27,:,2]=.05
    r=contact_metrics({'l':a,'r':b},t)
    assert r['longest_unsupported_ticks']==7 and not r['passed']


def test_switching_material_ids_is_not_continuity():
    t=np.arange(61)/60;a=np.zeros((61,2,3));a[::2,0,2]=.1;a[1::2,1,2]=.1
    r=contact_metrics({'l':a,'r':a},t)
    assert r['supported_ticks']==61 and r['continuous_intervals']==0
    assert not r['passed']
