from collections import defaultdict
from types import SimpleNamespace

from pipeline.passage.benchmark.support_query_trace import capture_support_queries
from pipeline.passage.scene_crossing import SceneCrossingRuntime


def test_trace_retains_original_result_and_actual_inventory_filters():
    runtime = SimpleNamespace(
        _support_roles=lambda d: (0,1),
        _support_departure_edges=[[(1,1000.,1),(2,-100000.,1),(3,1100.,1)],[]],
        _support_arrival_edges=[[],[(4,1200.,1)]],
        _masked_replacement_departure_edges=[[],[]],
        _consumed_support_edge_count=[defaultdict(int,{3:1}),defaultdict(int,{3:1})],
        _source_support_motion_compatible=lambda **kw: True,
        _support_role_quantization_compatible=lambda **kw: True,
    )
    args=dict(direction='exit',evidence_timestamp_ms=1200.,confidence=.8,now_ms=1500.)
    original=SceneCrossingRuntime._cross_camera_support_pair
    expected=original(runtime,**args)
    with capture_support_queries() as trace:
        assert SceneCrossingRuntime._cross_camera_support_pair(runtime,**args)==expected
        runtime._support_arrival_edges[1].clear()
        assert SceneCrossingRuntime._cross_camera_support_pair(runtime,**args) is None
    assert SceneCrossingRuntime._cross_camera_support_pair is original
    assert expected==(1000.,1,1200.,4)
    query=trace['queries'][0]
    assert query['inventories'][0]['outside_window']==1
    assert query['inventories'][0]['exhausted_capacity']==1
    assert query['inventories'][0]['available']==[[1000.,1]]
    assert trace['queries'][1]['inventories'][1]['total']==0
