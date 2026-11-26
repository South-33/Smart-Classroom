from types import SimpleNamespace

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import pack
from pipeline.passage.experiment.transfer_feasibility.continuity_training_evidence import motion
from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS


def test_region_scaled_motion_does_not_use_exact_root_depth(tmp_path):
    rng=np.random.default_rng(12)
    a=rng.integers(0,256,(120,160),dtype=np.uint8)
    b=np.roll(a,2,axis=1)
    assert cv2.imwrite(str(tmp_path/'a.png'),a)
    assert cv2.imwrite(str(tmp_path/'b.png'),b)
    mask=np.zeros_like(a,bool);mask[30:90,40:100]=True
    data=dict(shape=a.shape,masks=[pack(mask),pack(np.roll(mask,2,axis=1))],
              rows=[dict(role='inside',source_frame=i,path=p) for i,p in enumerate(('a.png','b.png'))])
    rows=[dict(camera_role='inside',frame_index=i) for i in range(2)]
    camera=dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.)
    scene=SimpleNamespace(source=SimpleNamespace(folder=tmp_path))
    bounds=np.stack([np.array([0.,2.])@NORMALS.T+.2]*2)
    first,_=motion(scene,data,rows,[[0,1]],{0:np.array([0.,2.]),1:np.array([.05,2.])},
                   bounds,{'inside':camera})
    second,_=motion(scene,data,rows,[[0,1]],{0:np.array([0.,4.]),1:np.array([.1,4.])},
                    bounds,{'inside':camera})
    assert first[0]['flow_region_depth'] is not None
    assert first[0]['flow_region_depth']==second[0]['flow_region_depth']
    assert first[0]['flow_depth']!=second[0]['flow_depth']
