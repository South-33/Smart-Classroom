"""Windows, ownership and missing evidence must keep their measured meaning."""
import json
import sqlite3
from contextlib import closing
import pytest
from jetson.benchmark.system_trace import inspect, query


def test_trace_window_clips_intervals_and_keeps_clock_scope_and_loss_warnings(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"cpu_bounds_ns": [1_000_000_000, 1_050_000_000]}))
    (tmp_path / "hardware.jsonl").write_text('\n'.join(json.dumps(row) for row in (
        {'wall_ns':10_010_000_000,'gpu_load_raw':250,'clocks':{'gpu_clock_hz':816000000}},
        {'wall_ns':10_040_000_000,'gpu_load_raw':999},
    )))
    (tmp_path / "kernel.jsonl").write_text(json.dumps({'__REALTIME_TIMESTAMP':'10010000','PRIORITY':'3','MESSAGE':'regops failed'})+'\n')
    with closing(sqlite3.connect(tmp_path / "cpu.sqlite")) as db:
        db.executescript('''
            create table process(upid integer,pid integer,name text);
            insert into process values(1,77,'application'),(2,88,'application');
            create table thread(utid integer,tid integer,upid integer,name text,is_idle integer);
            insert into thread values(1,101,1,'worker-A',0),(2,102,2,'worker-B',0),(0,0,0,'idle',1);
            create table sched(ts integer,dur integer,cpu integer,utid integer);
            insert into sched values(990000000,20000000,0,1),(1010000000,10000000,0,2),
                                    (1020000000,20000000,0,1),(1000000000,-1,1,1);
            create table thread_state(ts integer,dur integer,utid integer,state text,waker_utid integer);
            insert into thread_state values(1010000000,10000000,1,'R',2);
            create table counter(ts integer,track_id integer,value real);
            insert into counter values(1010000000,4,8192),(1040000000,4,16384);
            create table track(id integer,name text,dimension_arg_set_id integer);
            insert into track values(4,'mem.rss',8);
            create table args(arg_set_id integer,key text,int_value integer);
            insert into args values(8,'upid',1);
            create table stats(name text,severity text,value integer,description text);
            insert into stats values('ftrace_cpu_overrun_end','error',9,'Lost events');
            create table clock_snapshot(ts integer,clock_name text,clock_value integer);
            insert into clock_snapshot values(1000000000,'REALTIME',10000000000);
        ''')
    with closing(sqlite3.connect(tmp_path / "device.sqlite")) as db:
        db.executescript('''
            create table DIAGNOSTIC_EVENT(severity integer,text text);
            insert into DIAGNOSTIC_EVENT values(2,'CUDA coverage incomplete');
            create table TARGET_INFO_SESSION_START_TIME(utcEpochNs integer);
            insert into TARGET_INFO_SESSION_START_TIME values(10010000000);
            create table ANALYSIS_DETAILS(duration integer);
            insert into ANALYSIS_DETAILS values(20000000);
            create table PROCESSES(globalPid integer,pid integer);
            insert into PROCESSES values(1291845632,77);
            create table StringIds(id integer,value text);
            insert into StringIds values(3,'kernel');
            create table CUPTI_ACTIVITY_KIND_KERNEL(start integer,end integer,globalPid integer,shortName integer);
            insert into CUPTI_ACTIVITY_KIND_KERNEL values(0,20000000,1291845632,3);
        ''')
    result = inspect(tmp_path, start=0.005, seconds=0.025)
    assert [(row['pid'], row['running_ms']) for row in result['cpu_processes']] == [(77, 15.0), (88, 10.0)]
    assert result['cpu_cores'] == [{'cpu': 0, 'running_ms': 25.0}]
    assert result['thread_states'][0]['state'] == 'R'
    assert result['thread_states'][0]['waker_tid'] == 102
    assert result['cpu_warnings'][0]['value'] == 9
    assert result['gpu_warnings'][0]['text'] == 'CUDA coverage incomplete'
    assert result['hardware_samples']['gpu_load_raw']['mean'] == 250
    assert result['hardware_samples']['gpu_load_raw']['samples'] == 1
    assert result['kernel_warnings'] == [{'message':'regops failed','count':1}]
    assert result['memory_counters'][0]['max_value'] == 8192
    assert result['cuda_calls']['CUPTI_ACTIVITY_KIND_KERNEL'][0]['summed_interval_ms'] == 20
    assert result['gpu_capture_window_seconds'] == [0.01, 0.03]
    filtered = inspect(tmp_path, start=0.005, seconds=0.025, pid=77)
    assert [row['pid'] for row in filtered['cpu_processes']] == [77]
    with pytest.raises(ValueError, match='outside'):
        inspect(tmp_path, start=0.1)
    with pytest.raises(ValueError, match='positive'):
        inspect(tmp_path, seconds=float('nan'))
    (tmp_path/'device.sqlite').unlink()
    cpu_only = inspect(tmp_path, start=0.005, seconds=0.025)
    assert cpu_only['cpu_processes'] == result['cpu_processes']
    assert cpu_only['cuda_calls'] == {}
    assert 'Missing GPU details are not zero work' in cpu_only['gpu_limits']
    raw = query(tmp_path/'cpu.sqlite', 'select pid,name from process order by pid', limit=1)
    assert raw['columns'] == ['pid', 'name']
    assert raw['rows'] == [[77, 'application']] and raw['truncated']
    with pytest.raises(sqlite3.OperationalError, match='readonly'):
        query(tmp_path/'cpu.sqlite', 'delete from process')
