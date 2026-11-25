import hashlib
import json

import pytest

from pipeline.passage.benchmark.track_audit_snapshot import audit_credit,read_snapshot
from pipeline.passage.training.source_binding import sha256_file


def test_credit_is_unique_and_preserves_observation_order():
    obs=[dict(camera_role="inside",frame_index=i,bbox=[0,0,10,10]) for i in (1,0,2)]
    boxes=[dict(role="inside",source_frame=i,actor_id=a,bbox=b)
           for i,a,b in [(0,"a",[0,0,10,10]),(0,"b",[0,0,10,10]),
                         (1,"a",[0,0,10,10]),(1,"b",None),(2,"a",[20,20,30,30])]]
    assert audit_credit(obs,boxes)==["a",None,None]
    with pytest.raises(ValueError,match="duplicate"):
        audit_credit(obs,boxes+[boxes[0]])


def test_snapshot_is_bound_to_exact_tape_and_receipt(tmp_path):
    tape=tmp_path/"tape.json"
    tape.write_text(json.dumps(dict(schema_version=1,observations=[],boundaries=[],censored_births=[],
                    camera_samples=[dict(slot_id="A",camera_role="inside",frame_index=0,timestamp_ms=0)])))
    binding=dict(tape_sha256=sha256_file(tape),source_sha256="source",spec_sha256="spec")
    p=tmp_path/"snapshot.json"
    payload=dict(schema_version=1,binding=binding,boxes=[],credits=[])
    p.write_text(json.dumps(payload))
    h=sha256_file(p)
    assert read_snapshot(p,tape,expected_sha256=h,binding=binding)[1]==payload
    with pytest.raises(ValueError,match="provenance"):
        read_snapshot(p,tape,expected_sha256=h,binding=dict(binding,spec_sha256="other"))
    with pytest.raises(ValueError,match="digest"):
        read_snapshot(p,tape,expected_sha256="bad",binding=binding)
    original=tape.read_bytes()
    tape.write_bytes(original+b" ")
    with pytest.raises(ValueError,match="tape hash"):
        read_snapshot(p,tape,expected_sha256=h,binding=binding)
    tape.write_bytes(original)
    payload["credits"]=[None]
    raw=json.dumps(payload).encode()
    p.write_bytes(raw)
    with pytest.raises(ValueError,match="credit extent"):
        read_snapshot(p,tape,expected_sha256=hashlib.sha256(raw).hexdigest(),binding=binding)
