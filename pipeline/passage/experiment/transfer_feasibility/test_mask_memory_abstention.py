import numpy as np

from pipeline.passage.experiment.transfer_feasibility.mask_memory_abstention import family_weights, features, fit, predict


def test_class_and_family_mass_do_not_depend_on_pair_count():
    y=np.array([0,0,0,1,1,1]); family=np.array(['a','a','b','a','b','b'])
    assert np.allclose(family_weights(y,family),[.125,.125,.25,.25,.125,.125])


def test_presence_normalized_by_its_own_anchor():
    row=dict(edge=[0,1],score=.9,presence=[.1,.2])
    prompts={'0':{'presence':.4},'1':{'presence':.2}}
    assert np.allclose(features(row,prompts,-2),[.9,-2,.1,.25])
    prompts['0']['presence']=0.
    assert features(row,prompts,-2)[-1]==0.


def test_regularized_fit_separates_toy_training_data():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    y=np.array([0,0,1,1]); family=np.array(['a','b','a','b'])
    m=fit(x,y,family)
    assert (predict(m,x)>0).tolist()==[False,False,True,True]
    assert m['max_gradient']<1e-5
