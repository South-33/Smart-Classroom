import copy
import json
import struct

import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.native_clip_skin import attach, split
from pipeline.passage.experiment.contact_stepping.style_landmark_audit import landmarks


def glb(doc, data):
    raw=json.dumps(doc,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4)
    return struct.pack('<4sIIII',b'glTF',2,28+len(raw)+len(data),len(raw),0x4e4f534a)+raw+struct.pack('<II',len(data),0x004e4942)+data


def test_attach_preserves_both_buffers_and_rejects_changed_static_transform():
    nodes=[dict(name=str(i),children=[i+1]) if i<65 else dict(name=str(i)) for i in range(66)]
    body=dict(nodes=copy.deepcopy(nodes),skins=[dict(joints=list(range(66)))],meshes=[{}],buffers=[dict(byteLength=4)],bufferViews=[dict(buffer=0,byteLength=4)],accessors=[dict(bufferView=0)])
    clip=dict(nodes=copy.deepcopy(nodes),buffers=[dict(byteLength=4)],bufferViews=[dict(buffer=0,byteLength=4)],accessors=[dict(bufferView=0)],animations=[dict(channels=[dict(target=dict(node=i,path='rotation'),sampler=0) for i in range(66)],samplers=[dict(input=0,output=0)])])
    doc,data=split(attach(glb(body,b'body'),glb(clip,b'clip')))
    assert data==b'bodyclip' and doc['skins']==body['skins'] and doc['meshes']==body['meshes']
    assert doc['animations'][0]['samplers']==[dict(input=1,output=1)]
    assert doc['bufferViews'][1]['byteOffset']==4 and doc['accessors'][1]['bufferView']==1
    clip['nodes'][1]['translation']=[1,0,0]
    with pytest.raises(ValueError,match='unanimated joint transform'):
        attach(glb(body,b'body'),glb(clip,b'clip'))


def test_scaled_parent_transforms_preserved_at_native_clock(tmp_path):
    clock=np.array([0,1/30],dtype='<f4');rot=np.array([[0,0,0,1]]*2,dtype='<f4');data=clock.tobytes()+rot.tobytes()
    doc=dict(nodes=[dict(name='parent',scale=[2,3,4],children=[1]),dict(name='child',translation=[1,2,3])],buffers=[dict(byteLength=len(data))],bufferViews=[dict(buffer=0,byteLength=8),dict(buffer=0,byteOffset=8,byteLength=32)],accessors=[dict(bufferView=0,componentType=5126,type='SCALAR',count=2),dict(bufferView=1,componentType=5126,type='VEC4',count=2)],animations=[dict(channels=[dict(target=dict(node=0,path='rotation'),sampler=0)],samplers=[dict(input=0,output=1)])])
    path=tmp_path/'source.glb';path.write_bytes(glb(doc,data))
    _,r=landmarks(path,['child'],0,1,native_fps=30,static_scale=True)
    np.testing.assert_array_equal(r['child'],[[2,-12,6],[2,-12,6]])
    with pytest.raises(ValueError,match='unexpected node transform'):
        landmarks(path,['child'],0,1,native_fps=30)
